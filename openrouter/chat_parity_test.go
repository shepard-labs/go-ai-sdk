package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"
)

func boolPtr(v bool) *bool { return &v }
func intPtr(v int) *int    { return &v }

func TestMergeProviderRouting(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		configured []any
		runtime    any
		hasRuntime bool
		want       map[string]any
		wantOK     bool
	}{
		{
			name:   "no sources",
			wantOK: false,
		},
		{
			name: "precedence and shallow merge across typed and map sources",
			configured: []any{
				&ProviderRouting{
					Order:          []string{"openai", "azure"},
					AllowFallbacks: boolPtr(true),
					MaxPrice:       &MaxPrice{Prompt: 1.0, Completion: 2.0},
				},
				map[string]any{
					"order": []string{"anthropic"},
					"sort":  "latency",
				},
				map[string]any{
					"zdr":       true,
					"max_price": map[string]any{"prompt": 0.5},
				},
			},
			runtime: map[string]any{
				"sort": "price",
			},
			hasRuntime: true,
			want: map[string]any{
				"order":           []string{"anthropic"},
				"allow_fallbacks": true,
				"sort":            "price",
				"zdr":             true,
				"max_price":       map[string]any{"prompt": 0.5},
			},
			wantOK: true,
		},
		{
			name: "typed embedding and image routing structs",
			configured: []any{
				&EmbeddingProviderRouting{Only: []string{"openai"}, Sort: ProviderSortThroughput},
				&ImageProviderRouting{Sort: ProviderSortPrice},
			},
			want: map[string]any{
				"only": []any{"openai"},
				"sort": "price",
			},
			wantOK: true,
		},
		{
			name: "explicit nil runtime clears configured routing",
			configured: []any{
				&ProviderRouting{Order: []string{"openai"}},
				map[string]any{"zdr": true},
			},
			runtime:    nil,
			hasRuntime: true,
			wantOK:     false,
		},
		{
			name: "typed nil pointer runtime clears configured routing",
			configured: []any{
				&ProviderRouting{Order: []string{"openai"}},
			},
			runtime:    (*ProviderRouting)(nil),
			hasRuntime: true,
			wantOK:     false,
		},
		{
			name: "non-object sources ignored safely",
			configured: []any{
				"invalid",
				123,
				true,
				[]string{"openai"},
				time.Now(),
				(*ProviderRouting)(nil),
				map[string]any{"sort": "latency"},
			},
			runtime:    []string{"ignored-slice"},
			hasRuntime: true,
			want:       map[string]any{"sort": "latency"},
			wantOK:     true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := mergeProviderRouting(tc.configured, tc.runtime, tc.hasRuntime)
			if ok != tc.wantOK {
				t.Fatalf("ok = %v, want %v (got = %#v)", ok, tc.wantOK, got)
			}
			if !tc.wantOK {
				return
			}
			gotJSON, _ := json.Marshal(got)
			wantJSON, _ := json.Marshal(tc.want)
			if string(gotJSON) != string(wantJSON) {
				t.Fatalf("merged = %s, want %s", gotJSON, wantJSON)
			}
		})
	}
}

func TestProviderRoutingInChatAndCompletionRequests(t *testing.T) {
	t.Parallel()

	t.Run("chat merges routing and runtime null deletes provider key", func(t *testing.T) {
		var captured []map[string]any
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			captured = append(captured, body)
			return jsonResp(200, `{"id":"c1","model":"m","provider":"p","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`), nil
		}}
		p := CreateOpenRouter(ProviderSettings{
			Fetch:     f,
			ExtraBody: map[string]any{"provider": map[string]any{"sort": "throughput", "order": []string{"a"}}},
		})
		model := p.Chat("m", ChatOptions{
			Provider:  &ProviderRouting{AllowFallbacks: boolPtr(false), Order: []string{"settings"}},
			ExtraBody: map[string]any{"provider": map[string]any{"zdr": true}},
		})
		msg := []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}

		if _, err := model.DoGenerate(context.Background(), GenerateOptions{
			Messages:        msg,
			ProviderOptions: ProviderOptions{"openrouter": {"provider": map[string]any{"sort": "price"}}},
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := model.DoGenerate(context.Background(), GenerateOptions{
			Messages:        msg,
			ProviderOptions: ProviderOptions{"openrouter": {"provider": nil}},
		}); err != nil {
			t.Fatal(err)
		}

		gotProvider, ok := captured[0]["provider"].(map[string]any)
		if !ok {
			t.Fatalf("expected merged provider map, got %#v", captured[0]["provider"])
		}
		if gotProvider["allow_fallbacks"] != false || gotProvider["zdr"] != true || gotProvider["sort"] != "price" {
			t.Fatalf("unexpected merged provider: %#v", gotProvider)
		}
		if order, _ := gotProvider["order"].([]any); len(order) != 1 || order[0] != "a" {
			t.Fatalf("provider.extraBody should override settings.Provider order, got %#v", gotProvider["order"])
		}
		if _, exists := captured[1]["provider"]; exists {
			t.Fatalf("expected runtime provider: nil to remove provider key, got %#v", captured[1]["provider"])
		}
	})

	t.Run("completion merges routing and strips non-object provider", func(t *testing.T) {
		var captured map[string]any
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			captured = body
			return jsonResp(200, `{"id":"cmpl","model":"m","provider":"p","choices":[{"text":"ok","finish_reason":"stop"}]}`), nil
		}}
		p := CreateOpenRouter(ProviderSettings{
			Fetch:     f,
			ExtraBody: map[string]any{"provider": map[string]any{"sort": "latency"}},
		})
		model := p.Completion("m", CompletionOptions{
			ExtraBody: map[string]any{"provider": map[string]any{"zdr": true}},
		})
		_, err := model.DoGenerate(context.Background(), GenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openrouter": {"provider": map[string]any{"order": []string{"fast"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		gotProvider, ok := captured["provider"].(map[string]any)
		if !ok || gotProvider["sort"] != "latency" || gotProvider["zdr"] != true {
			t.Fatalf("unexpected completion provider routing: %#v", captured["provider"])
		}
	})
}

func TestMergeOpenRouterOptionsExcluding(t *testing.T) {
	t.Parallel()

	dst := map[string]any{"model": "keep-model", "input": "keep-input"}
	opts := ProviderOptions{
		"openrouter": {
			"model":        "override-blocked",
			"input":        "override-blocked",
			"provider":     map[string]any{"sort": "price"},
			"cacheControl": CacheControl{Type: "ephemeral"},
			"custom":       "ok",
		},
	}
	mergeOpenRouterOptionsExcluding(dst, opts, "model", "input", "provider")

	if dst["model"] != "keep-model" || dst["input"] != "keep-input" {
		t.Fatalf("excluded keys were overwritten: %#v", dst)
	}
	if _, exists := dst["provider"]; exists {
		t.Fatalf("excluded provider key leaked: %#v", dst)
	}
	if _, exists := dst["cacheControl"]; exists {
		t.Fatalf("cacheControl was not normalized: %#v", dst)
	}
	if _, exists := dst["cache_control"]; !exists {
		t.Fatalf("cache_control missing after normalization: %#v", dst)
	}
	if dst["custom"] != "ok" {
		t.Fatalf("custom key missing: %#v", dst)
	}
}

func TestProviderHTTPHelpersAndSettings(t *testing.T) {
	t.Parallel()

	t.Run("decisionsBaseURL derivation and provider methods", func(t *testing.T) {
		cases := []struct {
			settings ProviderSettings
			want     string
		}{
			{ProviderSettings{}, "https://openrouter.ai/api/alpha"},
			{ProviderSettings{BaseURL: "https://proxy.example/api/v1/"}, "https://proxy.example/api/alpha"},
			{ProviderSettings{BaseURL: "https://proxy.example/custom"}, ""},
			{ProviderSettings{BaseURL: "https://proxy.example/custom", DecisionsBaseURL: "https://decisions.example/alpha///"}, "https://decisions.example/alpha"},
		}
		for _, tc := range cases {
			p := CreateOpenRouter(tc.settings).(*openRouterProvider)
			if p.decisionsBaseURL != tc.want {
				t.Fatalf("settings=%+v: decisionsBaseURL = %q, want %q", tc.settings, p.decisionsBaseURL, tc.want)
			}
		}

		p := CreateOpenRouter(ProviderSettings{})
		img := p.ImageModel("img-m")
		if img.MaxImagesPerCall() != 10 {
			t.Fatalf("MaxImagesPerCall = %d, want 10", img.MaxImagesPerCall())
		}
		if img.SupportsFileInputs() == nil || !*img.SupportsFileInputs() {
			t.Fatalf("SupportsFileInputs = %v, want *true", img.SupportsFileInputs())
		}
		if img.SupportsMaskInputs() == nil || *img.SupportsMaskInputs() {
			t.Fatalf("SupportsMaskInputs = %v, want *false", img.SupportsMaskInputs())
		}
		if p.EmbeddingModel("emb-m").ModelID() != "emb-m" {
			t.Fatal("EmbeddingModel alias failed")
		}
		if ReasoningEffortMax != "max" {
			t.Fatalf("ReasoningEffortMax = %q, want max", ReasoningEffortMax)
		}
		_ = EmbedOptions{Values: []string{"a"}, Dimensions: intPtr(256)}
		_ = ImageData{Base64: "abc", URL: "https://example.com/img.png", MediaType: "image/png", ExpiresAt: 1700000000}
	})

	t.Run("postJSONURL and doRawAttempts binary and retry", func(t *testing.T) {
		binaryPayload := []byte{0x00, 0xff, 0x49, 0x44, 0x33, 0x04}
		attempts := 0
		var gotURL string
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			gotURL = req.URL.String()
			if req.URL.Path == "/alpha/decisions" {
				return jsonResp(200, `{"id":"dec_1"}`), nil
			}
			attempts++
			if attempts == 1 {
				return jsonResp(503, `{"error":{"message":"Provider returned error","metadata":{"provider_name":"UpstreamAudio","raw":"temporary overload"}}}`), nil
			}
			return &http.Response{
				StatusCode: 200,
				Header:     http.Header{"Content-Type": {"audio/mpeg"}},
				Body:       io.NopCloser(strings.NewReader(string(binaryPayload))),
			}, nil
		}}
		p := CreateOpenRouter(ProviderSettings{
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: 2 * time.Millisecond},
		}).(*openRouterProvider)

		var out map[string]any
		_, _, err := p.postJSONURL(context.Background(), "https://custom.host/alpha/decisions", map[string]any{"q": "ok"}, nil, &out)
		if err != nil {
			t.Fatalf("postJSONURL error = %v", err)
		}
		if gotURL != "https://custom.host/alpha/decisions" || out["id"] != "dec_1" {
			t.Fatalf("postJSONURL gotURL=%q out=%#v", gotURL, out)
		}

		raw, hdr, err := p.doRawAttempts(context.Background(), http.MethodPost, "https://custom.host/v1/audio/speech", []byte(`{"input":"hi"}`), "application/json", nil, 1)
		if err != nil {
			t.Fatalf("doRawAttempts error = %v", err)
		}
		if attempts != 2 {
			t.Fatalf("attempts = %d, want 2", attempts)
		}
		if hdr.Get("Content-Type") != "audio/mpeg" || string(raw) != string(binaryPayload) {
			t.Fatalf("doRawAttempts got hdr=%q raw=%x", hdr.Get("Content-Type"), raw)
		}

		// Verify non-retryable 400 parses API error cleanly without retry
		fErr := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(400, `{"error":{"code":400,"message":"Provider returned error","metadata":{"provider_name":"TTS","raw":"{\"error\":{\"message\":\"invalid voice\"}}"}}}`), nil
		}}
		pErr := CreateOpenRouter(ProviderSettings{Fetch: fErr}).(*openRouterProvider)
		_, _, err = pErr.doRawAttempts(context.Background(), http.MethodPost, "https://custom.host/v1/audio/speech", []byte(`{}`), "application/json", nil, 2)
		var apiErr *APICallError
		if !errors.As(err, &apiErr) {
			t.Fatalf("expected APICallError, got %T: %v", err, err)
		}
		if apiErr.StatusCode != 400 || apiErr.Retryable || apiErr.Message != "[TTS] invalid voice" {
			t.Fatalf("unexpected apiErr: %+v", apiErr)
		}
	})
}

func TestChatChoiceLevelError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		choiceError string
		wantMsg     string
		wantCode    any
	}{
		{
			name:        "metadata provider_name and nested JSON raw error",
			choiceError: `{"code":502,"message":"Provider returned error","metadata":{"provider_name":"OpenAI","raw":"{\"error\":{\"message\":\"upstream overloaded\"}}"}}`,
			wantMsg:     "[OpenAI] upstream overloaded",
			wantCode:    float64(502),
		},
		{
			name:        "metadata provider_name and plain string raw",
			choiceError: `{"code":"provider_error","message":"Provider returned error","metadata":{"provider_name":"Vertex","raw":"quota exceeded"}}`,
			wantMsg:     "[Vertex] quota exceeded",
			wantCode:    "provider_error",
		},
		{
			name:        "metadata object raw detail",
			choiceError: `{"code":500,"message":"Provider returned error","metadata":{"provider_name":"Bedrock","raw":{"detail":"model unavailable"}}}`,
			wantMsg:     "[Bedrock] model unavailable",
			wantCode:    float64(500),
		},
		{
			name:        "plain error without metadata",
			choiceError: `{"code":500,"message":"internal failure"}`,
			wantMsg:     "internal failure",
			wantCode:    float64(500),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rawResp := `{"id":"c1","model":"m","provider":"p","choices":[{"message":{"content":"partial"},"finish_reason":"error","error":` + tc.choiceError + `}]}`
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(200, rawResp), nil
			}}
			_, err := CreateOpenRouter(ProviderSettings{Fetch: f}).Chat("m").DoGenerate(context.Background(), GenerateOptions{
				Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			})
			var apiErr *APICallError
			if !errors.As(err, &apiErr) {
				t.Fatalf("expected *APICallError, got %T: %v", err, err)
			}
			if apiErr.StatusCode != 200 {
				t.Fatalf("StatusCode = %d, want 200", apiErr.StatusCode)
			}
			if apiErr.Retryable {
				t.Fatal("choice-level error should not be retryable")
			}
			if apiErr.Message != tc.wantMsg {
				t.Fatalf("Message = %q, want %q", apiErr.Message, tc.wantMsg)
			}
			if !reflect.DeepEqual(apiErr.Code, tc.wantCode) {
				t.Fatalf("Code = %#v, want %#v", apiErr.Code, tc.wantCode)
			}
			if string(apiErr.Body) != rawResp {
				t.Fatalf("Body = %q, want full raw response", string(apiErr.Body))
			}
		})
	}
}

func TestFinishReasonErrorPreservedWithToolCalls(t *testing.T) {
	t.Parallel()

	if got := mapFinishReason("error", true, true); got != FinishReasonError {
		t.Fatalf("mapFinishReason(error, true, true) = %q, want error", got)
	}
	if got := mapFinishReason("error", true, false); got != FinishReasonError {
		t.Fatalf("mapFinishReason(error, true, false) = %q, want error", got)
	}

	t.Run("chat DoGenerate error finish reason with tool calls", func(t *testing.T) {
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"id":"c1","model":"m","provider":"p","choices":[{"message":{"content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"go\"}"}}]},"finish_reason":"error"}]}`), nil
		}}
		res, err := CreateOpenRouter(ProviderSettings{Fetch: f}).Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.FinishReason != FinishReasonError {
			t.Fatalf("FinishReason = %q, want error", res.FinishReason)
		}
	})

	t.Run("chat DoStream error finish reason with tool calls", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"c1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"go\"}"}}]}}]}`,
			`data: {"id":"c1","model":"m","choices":[{"delta":{},"finish_reason":"error"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return sseResp(sse), nil
		}}
		stream, err := CreateOpenRouter(ProviderSettings{Fetch: f}).Chat("m").DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var finish FinishReason
		var sawToolCall bool
		for p := range stream.Stream {
			switch v := p.(type) {
			case StreamToolCall:
				sawToolCall = true
			case StreamFinish:
				finish = v.FinishReason
			}
		}
		if !sawToolCall {
			t.Fatal("expected complete tool call to be emitted")
		}
		if finish != FinishReasonError {
			t.Fatalf("stream FinishReason = %q, want error", finish)
		}
	})

	t.Run("completion DoGenerate and DoStream map error finish reason", func(t *testing.T) {
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			if body["stream"] == true {
				return sseResp("data: {\"id\":\"cmpl\",\"choices\":[{\"text\":\"hi\",\"finish_reason\":\"error\"}]}\n\ndata: [DONE]\n\n"), nil
			}
			return jsonResp(200, `{"id":"cmpl","model":"m","choices":[{"text":"hi","finish_reason":"error"}]}`), nil
		}}
		m := CreateOpenRouter(ProviderSettings{Fetch: f}).Completion("m")
		gen, err := m.DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
		if err != nil {
			t.Fatal(err)
		}
		if gen.FinishReason != FinishReasonError {
			t.Fatalf("completion DoGenerate FinishReason = %q, want error", gen.FinishReason)
		}
		sr, err := m.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		var finish FinishReason
		for p := range sr.Stream {
			if fin, ok := p.(StreamFinish); ok {
				finish = fin.FinishReason
			}
		}
		if finish != FinishReasonError {
			t.Fatalf("completion DoStream FinishReason = %q, want error", finish)
		}
	})
}

func TestResolveReasoningChatAndCompletion(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		callReasoning   ReasoningEffort
		modelReasoning  *ReasoningOptions
		providerOptions ProviderOptions
		wantReasoning   map[string]any
	}{
		{
			name:          "call-level effort replaces max_tokens while preserving enabled and exclude",
			callReasoning: ReasoningEffortMax,
			modelReasoning: &ReasoningOptions{
				Enabled:   boolPtr(true),
				Exclude:   boolPtr(true),
				MaxTokens: intPtr(4096),
			},
			wantReasoning: map[string]any{"enabled": true, "exclude": true, "effort": "max"},
		},
		{
			name:           "call-level none sends effort none",
			callReasoning:  ReasoningEffortNone,
			modelReasoning: &ReasoningOptions{Effort: ReasoningEffortHigh, Exclude: boolPtr(false)},
			wantReasoning:  map[string]any{"exclude": false, "effort": "none"},
		},
		{
			name:           "provider-default preserves model reasoning",
			callReasoning:  ReasoningEffortProviderDefault,
			modelReasoning: &ReasoningOptions{MaxTokens: intPtr(2048)},
			wantReasoning:  map[string]any{"max_tokens": float64(2048)},
		},
		{
			name:            "reasoning_effort conflict ignores call-level reasoning",
			callReasoning:   ReasoningEffortHigh,
			modelReasoning:  &ReasoningOptions{MaxTokens: intPtr(1024)},
			providerOptions: ProviderOptions{"openrouter": {"reasoning_effort": "low"}},
			wantReasoning:   map[string]any{"max_tokens": float64(1024)},
		},
		{
			name:            "providerOptions.openrouter.reasoning overrides call-level reasoning",
			callReasoning:   ReasoningEffortLow,
			modelReasoning:  &ReasoningOptions{Enabled: boolPtr(true)},
			providerOptions: ProviderOptions{"openrouter": {"reasoning": map[string]any{"effort": "xhigh"}}},
			wantReasoning:   map[string]any{"effort": "xhigh"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var chatBody, completionBody map[string]any
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				if strings.HasSuffix(req.URL.Path, "/chat/completions") {
					chatBody = body
					return jsonResp(200, `{"id":"c","model":"m","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`), nil
				}
				completionBody = body
				return jsonResp(200, `{"id":"c","model":"m","choices":[{"text":"ok","finish_reason":"stop"}]}`), nil
			}}
			p := CreateOpenRouter(ProviderSettings{Fetch: f})
			opts := GenerateOptions{
				Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
				Reasoning:       tc.callReasoning,
				ProviderOptions: tc.providerOptions,
			}
			if _, err := p.Chat("m", ChatOptions{Reasoning: tc.modelReasoning}).DoGenerate(context.Background(), opts); err != nil {
				t.Fatal(err)
			}
			if _, err := p.Completion("m", CompletionOptions{Reasoning: tc.modelReasoning}).DoGenerate(context.Background(), opts); err != nil {
				t.Fatal(err)
			}
			for label, body := range map[string]map[string]any{"chat": chatBody, "completion": completionBody} {
				got, _ := body["reasoning"].(map[string]any)
				if !reflect.DeepEqual(got, tc.wantReasoning) {
					t.Fatalf("%s reasoning = %#v, want %#v", label, got, tc.wantReasoning)
				}
			}
		})
	}
}

func TestUsageIsByokAcrossChatAndCompletion(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		usageJSON string
		want      *bool
	}{
		{"true", `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"is_byok":true}`, boolPtr(true)},
		{"false", `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"is_byok":false}`, boolPtr(false)},
		{"omitted", `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}`, nil},
	}

	assertByok := func(t *testing.T, label string, md ProviderMetadata, want *bool) {
		t.Helper()
		or := md["openrouter"].(map[string]any)
		acc := or["usage"].(OpenRouterUsageAccounting)
		if want == nil {
			if acc.IsByok != nil {
				t.Fatalf("%s: IsByok = %v, want nil", label, *acc.IsByok)
			}
			return
		}
		if acc.IsByok == nil || *acc.IsByok != *want {
			t.Fatalf("%s: IsByok = %v, want %v", label, acc.IsByok, *want)
		}
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				isStream, _ := body["stream"].(bool)
				if strings.HasSuffix(req.URL.Path, "/chat/completions") {
					if isStream {
						return sseResp("data: {\"id\":\"c\",\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":" + tc.usageJSON + "}\n\ndata: [DONE]\n\n"), nil
					}
					return jsonResp(200, `{"id":"c","model":"m","provider":"p","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":`+tc.usageJSON+`}`), nil
				}
				if isStream {
					return sseResp("data: {\"id\":\"c\",\"choices\":[{\"text\":\"ok\",\"finish_reason\":\"stop\"}],\"usage\":" + tc.usageJSON + "}\n\ndata: [DONE]\n\n"), nil
				}
				return jsonResp(200, `{"id":"c","model":"m","provider":"p","choices":[{"text":"ok","finish_reason":"stop"}],"usage":`+tc.usageJSON+`}`), nil
			}}
			p := CreateOpenRouter(ProviderSettings{Fetch: f})
			opts := GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}}

			chatGen, err := p.Chat("m").DoGenerate(context.Background(), opts)
			if err != nil {
				t.Fatal(err)
			}
			assertByok(t, "chat.DoGenerate", chatGen.ProviderMetadata, tc.want)

			chatStream, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: opts})
			if err != nil {
				t.Fatal(err)
			}
			for part := range chatStream.Stream {
				if fin, ok := part.(StreamFinish); ok {
					assertByok(t, "chat.DoStream", fin.ProviderMetadata, tc.want)
				}
			}

			cmplGen, err := p.Completion("m").DoGenerate(context.Background(), opts)
			if err != nil {
				t.Fatal(err)
			}
			assertByok(t, "completion.DoGenerate", cmplGen.ProviderMetadata, tc.want)

			cmplStream, err := p.Completion("m").DoStream(context.Background(), StreamOptions{GenerateOptions: opts})
			if err != nil {
				t.Fatal(err)
			}
			for part := range cmplStream.Stream {
				if fin, ok := part.(StreamFinish); ok {
					assertByok(t, "completion.DoStream", fin.ProviderMetadata, tc.want)
				}
			}
		})
	}
}

func collectChatStream(t *testing.T, sse string) []StreamPart {
	t.Helper()
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		return sseResp(sse), nil
	}}
	idSeq := 0
	p := CreateOpenRouter(ProviderSettings{
		Fetch: f,
		GenerateID: func() string {
			idSeq++
			return "gen-" + string(rune('0'+idSeq))
		},
	})
	sr, err := p.Chat("m").DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
	})
	if err != nil {
		t.Fatalf("DoStream error = %v", err)
	}
	var parts []StreamPart
	for part := range sr.Stream {
		parts = append(parts, part)
	}
	return parts
}

func TestChatStreamToolCallAccumulationFinalizationAndTruncation(t *testing.T) {
	t.Parallel()

	t.Run("multi-chunk accumulation, duplicate resend guard, and flush finalization", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"plan","signature":"sig1"}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"NYC\"}"}}]}}]}`,
			// Duplicate resend of the full complete JSON container must be ignored:
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"NYC\"}"}}]}}]}`,
			// Second parallel tool call with empty arguments -> synthesized "{}":
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"ping","arguments":""}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":7,"total_tokens":12}}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"

		parts := collectChatStream(t, sse)
		if _, ok := parts[0].(StreamStart); !ok {
			t.Fatalf("first part = %T, want StreamStart", parts[0])
		}

		var toolDeltas []StreamToolInputDelta
		var toolEnds []StreamToolInputEnd
		var toolCalls []StreamToolCall
		var fin StreamFinish
		for _, p := range parts {
			switch v := p.(type) {
			case StreamToolInputDelta:
				toolDeltas = append(toolDeltas, v)
			case StreamToolInputEnd:
				toolEnds = append(toolEnds, v)
			case StreamToolCall:
				toolCalls = append(toolCalls, v)
			case StreamFinish:
				fin = v
			}
		}

		// call_1 should have 2 deltas (duplicate resend ignored), call_2 should have 1 synthesized "{}" delta at flush
		if len(toolDeltas) != 3 {
			t.Fatalf("toolDeltas = %#v, want 3", toolDeltas)
		}
		if toolDeltas[0].Delta != `{"city":` || toolDeltas[1].Delta != `"NYC"}` || toolDeltas[2].Delta != `{}` {
			t.Fatalf("unexpected toolDeltas: %#v", toolDeltas)
		}
		if len(toolEnds) != 2 || len(toolCalls) != 2 {
			t.Fatalf("toolEnds=%d toolCalls=%d, want 2 and 2", len(toolEnds), len(toolCalls))
		}
		if !reflect.DeepEqual(toolCalls[0].Input, map[string]any{"city": "NYC"}) {
			t.Fatalf("call_1 input = %#v", toolCalls[0].Input)
		}
		if !reflect.DeepEqual(toolCalls[1].Input, map[string]any{}) {
			t.Fatalf("call_2 input = %#v", toolCalls[1].Input)
		}
		// reasoning_details attached only to first tool call
		if toolCalls[0].ProviderMetadata == nil {
			t.Fatal("expected reasoning_details metadata on first tool call")
		}
		if toolCalls[1].ProviderMetadata != nil {
			t.Fatalf("expected nil ProviderMetadata on second tool call, got %#v", toolCalls[1].ProviderMetadata)
		}
		if fin.FinishReason != FinishReasonToolCalls {
			t.Fatalf("finishReason = %q, want tool-calls", fin.FinishReason)
		}
	})

	t.Run("invalid JSON forwarded as-is on completed stream (#574)", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"edit","arguments":"{}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":", \"extra\": 1}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"

		parts := collectChatStream(t, sse)
		var gotCall *StreamToolCall
		for _, p := range parts {
			if tc, ok := p.(StreamToolCall); ok {
				gotCall = &tc
			}
		}
		if gotCall == nil {
			t.Fatal("expected StreamToolCall")
		}
		if gotCall.Input != `{}, "extra": 1}` {
			t.Fatalf("expected raw invalid JSON preserved, got %#v", gotCall.Input)
		}
	})

	t.Run("truncated stream without finish_reason or usage emits error and closes open input", func(t *testing.T) {
		sse := `data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}]}}]}` + "\n\n"
		parts := collectChatStream(t, sse)

		var sawErr bool
		var sawEnd bool
		var sawCall bool
		var finish FinishReason
		for _, p := range parts {
			switch v := p.(type) {
			case StreamError:
				var inv InvalidResponseDataError
				if errors.As(v.Err, &inv) {
					sawErr = true
				}
			case StreamToolInputEnd:
				sawEnd = true
			case StreamToolCall:
				sawCall = true
			case StreamFinish:
				finish = v.FinishReason
			}
		}
		if !sawErr {
			t.Fatalf("expected InvalidResponseDataError StreamError, parts=%#v", parts)
		}
		if !sawEnd {
			t.Fatal("expected open tool input to be closed with StreamToolInputEnd")
		}
		if sawCall {
			t.Fatal("expected truncated tool call NOT to be emitted as StreamToolCall")
		}
		if finish != FinishReasonError {
			t.Fatalf("finish = %q, want error", finish)
		}
	})

	t.Run("truncated stream with empty arguments and no finish/usage does not synthesize empty object", func(t *testing.T) {
		sse := `data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"ping","arguments":""}}]}}]}` + "\n\n"
		parts := collectChatStream(t, sse)

		var sawErr, sawCall bool
		var finish FinishReason
		for _, p := range parts {
			switch v := p.(type) {
			case StreamError:
				sawErr = true
			case StreamToolCall:
				sawCall = true
			case StreamFinish:
				finish = v.FinishReason
			}
		}
		if !sawErr || sawCall || finish != FinishReasonError {
			t.Fatalf("sawErr=%v sawCall=%v finish=%q", sawErr, sawCall, finish)
		}
	})

	t.Run("length finish reason drops incomplete tool call and closes input without StreamError", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{},"finish_reason":"length"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		parts := collectChatStream(t, sse)

		var sawErr, sawEnd, sawCall bool
		var finish FinishReason
		for _, p := range parts {
			switch v := p.(type) {
			case StreamError:
				sawErr = true
			case StreamToolInputEnd:
				sawEnd = true
			case StreamToolCall:
				sawCall = true
			case StreamFinish:
				finish = v.FinishReason
			}
		}
		if sawErr || !sawEnd || sawCall || finish != FinishReasonLength {
			t.Fatalf("sawErr=%v sawEnd=%v sawCall=%v finish=%q", sawErr, sawEnd, sawCall, finish)
		}
	})

	t.Run("reused index with distinct ID and unindexed separate calls", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"fn","arguments":"{\"n\":1}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_b","type":"function","function":{"name":"fn","arguments":"{\"n\":2}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"type":"function","function":{"name":"fn","arguments":"{\"n\":3}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		parts := collectChatStream(t, sse)

		var calls []StreamToolCall
		for _, p := range parts {
			if tc, ok := p.(StreamToolCall); ok {
				calls = append(calls, tc)
			}
		}
		if len(calls) != 3 {
			t.Fatalf("expected 3 separate tool calls, got %d: %#v", len(calls), calls)
		}
		if calls[0].ToolCallID != "call_a" || calls[1].ToolCallID != "call_b" || calls[2].ToolCallID == "" {
			t.Fatalf("unexpected tool call IDs: %#v", calls)
		}
	})

	t.Run("hasToolCalls inferred across entire stream when finish_reason omitted", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"r1","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"ping","arguments":"{}"}}]}}]}`,
			`data: {"id":"r1","model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		parts := collectChatStream(t, sse)
		var finish FinishReason
		for _, p := range parts {
			if fin, ok := p.(StreamFinish); ok {
				finish = fin.FinishReason
			}
		}
		if finish != FinishReasonToolCalls {
			t.Fatalf("finish = %q, want tool-calls", finish)
		}
	})
}

func TestChatStreamReasoningDetailsAccumulation(t *testing.T) {
	t.Parallel()

	sse := strings.Join([]string{
		// Block 1: text deltas merged, format/id preserved, closed by signature
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"step 1 ","format":"anthropic-claude-v1","id":"rd-1"}]}}]}`,
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"done","format":"","id":"","signature":"sig-1"}]}}]}`,
		// Block 2: new text block because previous block has signature
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"step 2","format":"anthropic-claude-v1","id":"rd-2"}]}}]}`,
		// Block 3: consecutive summary deltas merged
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.summary","summary":"sum A ","format":"openai-responses-v1"}]}}]}`,
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.summary","summary":"sum B","format":""}]}}]}`,
		// Block 4 & 5: encrypted blocks stay discrete
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"enc1","id":"e1"}]}}]}`,
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"enc2","id":"e2"}]}}]}`,
		// Text starts -> closes reasoning with accumulated details
		`data: {"id":"r1","model":"m","choices":[{"delta":{"content":"final answer"}}]}`,
		// Late signature-only delta after text started -> accumulated for finish, does not start new reasoning block
		`data: {"id":"r1","model":"m","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"","signature":"sig-late"}]}}]}`,
		`data: {"id":"r1","model":"m","choices":[{"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"

	parts := collectChatStream(t, sse)

	var reasoningStarts int
	var reasoningEndDetails []ReasoningDetail
	var finishDetails []ReasoningDetail
	for _, p := range parts {
		switch v := p.(type) {
		case StreamReasoningStart:
			reasoningStarts++
		case StreamReasoningEnd:
			reasoningEndDetails = v.ProviderMetadata["openrouter"].(map[string]any)["reasoning_details"].([]ReasoningDetail)
		case StreamFinish:
			finishDetails = v.ProviderMetadata["openrouter"].(map[string]any)["reasoning_details"].([]ReasoningDetail)
		}
	}

	if reasoningStarts != 1 {
		t.Fatalf("reasoningStarts = %d, want 1 (late delta must not open second block)", reasoningStarts)
	}
	if len(reasoningEndDetails) != 5 {
		t.Fatalf("reasoningEndDetails len = %d, want 5: %#v", len(reasoningEndDetails), reasoningEndDetails)
	}
	if reasoningEndDetails[0].Text != "step 1 done" || reasoningEndDetails[0].Signature != "sig-1" || reasoningEndDetails[0].Format != "anthropic-claude-v1" || reasoningEndDetails[0].ID != "rd-1" {
		t.Fatalf("block 0 = %+v", reasoningEndDetails[0])
	}
	if reasoningEndDetails[1].Text != "step 2" || reasoningEndDetails[1].Signature != "" {
		t.Fatalf("block 1 = %+v", reasoningEndDetails[1])
	}
	if reasoningEndDetails[2].Summary != "sum A sum B" || reasoningEndDetails[2].Format != "openai-responses-v1" {
		t.Fatalf("block 2 = %+v", reasoningEndDetails[2])
	}
	if reasoningEndDetails[3].Data != "enc1" || reasoningEndDetails[4].Data != "enc2" {
		t.Fatalf("encrypted blocks = %+v %+v", reasoningEndDetails[3], reasoningEndDetails[4])
	}
	// Late delta arrived after encrypted block, so it's appended as block 6 in finish metadata
	if len(finishDetails) != 6 || finishDetails[5].Signature != "sig-late" {
		t.Fatalf("finishDetails = %#v", finishDetails)
	}
}

func TestChatMessagesAndToolsParity(t *testing.T) {
	t.Parallel()

	t.Run("tool-only assistant message serializes explicit content null", func(t *testing.T) {
		msgs, err := convertChatMessages([]Message{
			AssistantMessage{
				Content: []AssistantContent{
					ToolCallContent{ToolCallID: "call_1", ToolName: "search", Input: map[string]any{"q": "go"}},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		raw, err := json.Marshal(msgs[0])
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(raw), `"content":null`) {
			t.Fatalf("expected explicit content:null, got %s", raw)
		}
	})

	t.Run("assistant text part-level cacheControl emits structured content array", func(t *testing.T) {
		msgs, err := convertChatMessages([]Message{
			AssistantMessage{
				Content: []AssistantContent{
					TextContent{Text: "first"},
					TextContent{
						Text: "cached",
						ProviderOptions: ProviderOptions{
							"openrouter": {"cacheControl": CacheControl{Type: "ephemeral", TTL: "1h"}},
						},
					},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts, ok := msgs[0].Content.([]apiPart)
		if !ok || len(parts) != 2 {
			t.Fatalf("expected []apiPart of len 2, got %#v", msgs[0].Content)
		}
		if parts[0].CacheControl != nil {
			t.Fatalf("first part should not have cache_control: %+v", parts[0])
		}
		if parts[1].CacheControl == nil || parts[1].CacheControl.Type != "ephemeral" || parts[1].CacheControl.TTL != "1h" {
			t.Fatalf("second part cache_control = %+v", parts[1].CacheControl)
		}
	})

	t.Run("imageDetail and videoProcessing on user and tool-result parts", func(t *testing.T) {
		msgs, err := convertChatMessages([]Message{
			UserMessage{
				Content: []UserContent{
					FileContent{
						Data:            "https://example.com/a.png",
						MediaType:       "image/png",
						ProviderOptions: ProviderOptions{"openrouter": {"imageDetail": "high"}},
					},
					FileContent{
						Data:            "https://example.com/a.mp4",
						MediaType:       "video/mp4",
						ProviderOptions: ProviderOptions{"openrouter": {"videoProcessing": "agentic"}},
					},
					FileContent{
						Data:            "https://example.com/b.png",
						MediaType:       "image/png",
						ProviderOptions: ProviderOptions{"openrouter": {"imageDetail": "bogus"}},
					},
				},
			},
			ToolMessage{
				Content: []ToolContent{
					ToolResultContent{
						ToolCallID: "call_1",
						ToolName:   "capture",
						Output: []UserContent{
							FileContent{
								Data:            "https://example.com/tool.jpg",
								MediaType:       "image/jpeg",
								ProviderOptions: ProviderOptions{"openrouter": {"imageDetail": "low"}},
							},
							FileContent{
								Data:            "https://example.com/tool.mp4",
								MediaType:       "video/mp4",
								ProviderOptions: ProviderOptions{"openrouter": {"videoProcessing": "static"}},
							},
						},
					},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		userParts := msgs[0].Content.([]apiPart)
		if userParts[0].ImageURL == nil || userParts[0].ImageURL.Detail != "high" {
			t.Fatalf("user image detail = %+v", userParts[0].ImageURL)
		}
		if userParts[1].VideoURL == nil || userParts[1].VideoURL.Processing != "agentic" {
			t.Fatalf("user video processing = %+v", userParts[1].VideoURL)
		}
		if userParts[2].ImageURL == nil || userParts[2].ImageURL.Detail != "" {
			t.Fatalf("invalid imageDetail should be omitted: %+v", userParts[2].ImageURL)
		}

		toolParts := msgs[1].Content.([]apiPart)
		if toolParts[0].ImageURL == nil || toolParts[0].ImageURL.Detail != "low" {
			t.Fatalf("tool image detail = %+v", toolParts[0].ImageURL)
		}
		if toolParts[1].VideoURL == nil || toolParts[1].VideoURL.Processing != "static" {
			t.Fatalf("tool video processing = %+v", toolParts[1].VideoURL)
		}
	})

	t.Run("dataURLParts edge cases", func(t *testing.T) {
		cases := []struct {
			url       string
			fallback  string
			wantMedia string
			wantData  string
		}{
			{"data:image/png;charset=utf-8;base64,QUFB", "image/jpeg", "image/png", "QUFB"},
			{"data:;base64,QUFB", "image/jpeg", "image/jpeg", "QUFB"},
			{"data:text/plain;charset=utf-8,hello", "application/octet-stream", "text/plain", "data:text/plain;charset=utf-8,hello"},
			{"data:image/png;base64,", "image/jpeg", "image/png", "data:image/png;base64,"},
			{"data:image/png;base64", "image/jpeg", "image/png", "data:image/png;base64"},
			{"QUFB", "image/jpeg", "image/jpeg", "QUFB"},
			{"https://example.com/a.png", "image/jpeg", "image/jpeg", "https://example.com/a.png"},
		}
		for _, tc := range cases {
			media, data := dataURLParts(tc.url, tc.fallback)
			if media != tc.wantMedia || data != tc.wantData {
				t.Fatalf("dataURLParts(%q) = (%q, %q), want (%q, %q)", tc.url, media, data, tc.wantMedia, tc.wantData)
			}
		}
	})

	t.Run("mapTool strict and cache_control with ttl", func(t *testing.T) {
		mapped, err := mapTool(Tool{
			Name:        "get_weather",
			Description: "fetch weather",
			InputSchema: map[string]any{"type": "object"},
			Strict:      boolPtr(true),
			ProviderOptions: ProviderMetadata{
				"openrouter": map[string]any{
					"cacheControl": map[string]any{"type": "ephemeral", "ttl": "5m"},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		fn := mapped["function"].(map[string]any)
		if fn["strict"] != true {
			t.Fatalf("function.strict = %#v, want true", fn["strict"])
		}
		cc, ok := mapped["cache_control"].(*CacheControl)
		if !ok || cc.Type != "ephemeral" || cc.TTL != "5m" {
			t.Fatalf("tool cache_control = %#v", mapped["cache_control"])
		}

		mappedNoStrict, err := mapTool(Tool{Name: "simple"})
		if err != nil {
			t.Fatal(err)
		}
		if _, exists := mappedNoStrict["function"].(map[string]any)["strict"]; exists {
			t.Fatal("strict should be omitted when nil")
		}
	})
}

func TestCompletionStreamLifecycleAndToolChoiceValidation(t *testing.T) {
	t.Parallel()

	t.Run("StreamTextStart emitted once and matching StreamTextEnd emitted at flush", func(t *testing.T) {
		sse := strings.Join([]string{
			`data: {"id":"cmpl-1","choices":[{"text":"hello "}]}`,
			`data: {"id":"cmpl-1","choices":[{"text":"world"}]}`,
			`data: {"id":"cmpl-1","choices":[{"text":"","finish_reason":"stop"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return sseResp(sse), nil
		}}
		sr, err := CreateOpenRouter(ProviderSettings{Fetch: f}).Completion("m").DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var parts []StreamPart
		for p := range sr.Stream {
			parts = append(parts, p)
		}
		if _, ok := parts[0].(StreamStart); !ok {
			t.Fatalf("first part = %T, want StreamStart", parts[0])
		}
		var starts []StreamTextStart
		var deltas []StreamTextDelta
		var ends []StreamTextEnd
		for _, p := range parts {
			switch v := p.(type) {
			case StreamTextStart:
				starts = append(starts, v)
			case StreamTextDelta:
				deltas = append(deltas, v)
			case StreamTextEnd:
				ends = append(ends, v)
			}
		}
		if len(starts) != 1 || len(ends) != 1 || starts[0].ID != "cmpl-1" || ends[0].ID != "cmpl-1" {
			t.Fatalf("starts=%#v ends=%#v", starts, ends)
		}
		if len(deltas) != 2 || deltas[0].Delta != "hello " || deltas[1].Delta != "world" {
			t.Fatalf("deltas=%#v", deltas)
		}
	})

	t.Run("no text chunks emits neither StreamTextStart nor StreamTextEnd", func(t *testing.T) {
		sse := "data: {\"id\":\"cmpl-2\",\"choices\":[{\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return sseResp(sse), nil
		}}
		sr, err := CreateOpenRouter(ProviderSettings{Fetch: f}).Completion("m").DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		for p := range sr.Stream {
			switch p.(type) {
			case StreamTextStart, StreamTextEnd:
				t.Fatalf("unexpected text lifecycle part without text: %#v", p)
			}
		}
	})

	t.Run("ToolChoice validation allows empty/auto/none and rejects required/tool", func(t *testing.T) {
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"id":"c","model":"m","choices":[{"text":"ok","finish_reason":"stop"}]}`), nil
		}}
		model := CreateOpenRouter(ProviderSettings{Fetch: f}).Completion("m")
		msg := []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}

		for _, allowed := range []ToolChoice{{}, {Type: "auto"}, {Type: "none"}} {
			if _, err := model.DoGenerate(context.Background(), GenerateOptions{Messages: msg, ToolChoice: allowed}); err != nil {
				t.Fatalf("ToolChoice %+v should be allowed, got error: %v", allowed, err)
			}
		}
		for _, rejected := range []ToolChoice{{Type: "required"}, {Type: "tool", ToolName: "fn"}} {
			_, err := model.DoGenerate(context.Background(), GenerateOptions{Messages: msg, ToolChoice: rejected})
			var unsupported UnsupportedFunctionalityError
			if !errors.As(err, &unsupported) {
				t.Fatalf("ToolChoice %+v expected UnsupportedFunctionalityError, got %T: %v", rejected, err, err)
			}
		}
	})
}
