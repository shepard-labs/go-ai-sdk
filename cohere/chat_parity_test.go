package cohere

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
)

func TestChatNewProviderOptions(t *testing.T) {
	t.Run("wires all new options in DoGenerate and DoStream", func(t *testing.T) {
		streamBody := strings.Join([]string{
			`data: {"type":"message-start","id":"msg-1"}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"COMPLETE","usage":{"tokens":{"input_tokens":1,"output_tokens":1}}}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"resp-1","message":{"role":"assistant","content":[{"type":"text","text":"ok"}]},"finish_reason":"COMPLETE"}`),
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(streamBody))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		opts := GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{
				"cohere": {
					"safetyMode":      "STRICT",
					"citationOptions": map[string]any{"mode": "ACCURATE"},
					"strictTools":     true,
					"logprobs":        true,
					"priority":        42,
				},
			},
		}

		if _, err := p.LanguageModel(ModelCommandAPlus052026).DoGenerate(t.Context(), opts); err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		res, err := p.LanguageModel(ModelCommandAPlus052026).DoStream(t.Context(), StreamOptions{GenerateOptions: opts})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		for range res.Stream {
		}

		for i, raw := range fetch.bodies {
			body := decodeBody(t, raw)
			if body["safety_mode"] != "STRICT" {
				t.Fatalf("call %d: safety_mode = %#v, want STRICT", i, body["safety_mode"])
			}
			co, ok := body["citation_options"].(map[string]any)
			if !ok || co["mode"] != "ACCURATE" {
				t.Fatalf("call %d: citation_options = %#v, want {mode:ACCURATE}", i, body["citation_options"])
			}
			if body["strict_tools"] != true {
				t.Fatalf("call %d: strict_tools = %#v, want true", i, body["strict_tools"])
			}
			if body["logprobs"] != true {
				t.Fatalf("call %d: logprobs = %#v, want true", i, body["logprobs"])
			}
			if body["priority"] != float64(42) {
				t.Fatalf("call %d: priority = %#v, want 42", i, body["priority"])
			}
		}
	})

	t.Run("omits unset options and handles zero values", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"resp-1","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
			jsonResp(200, `{"id":"resp-2","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{}); err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		unsetBody := decodeBody(t, fetch.bodies[0])
		for _, k := range []string{"safety_mode", "citation_options", "strict_tools", "logprobs", "priority", "thinking"} {
			if _, ok := unsetBody[k]; ok {
				t.Fatalf("expected %q to be omitted, got %#v", k, unsetBody[k])
			}
		}

		if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{
			ProviderOptions: ProviderOptions{
				"cohere": {
					"citationOptions": &CohereCitationOptions{},
					"strictTools":     false,
					"logprobs":        false,
					"priority":        0,
				},
			},
		}); err != nil {
			t.Fatalf("DoGenerate with zero values failed: %v", err)
		}
		zeroBody := decodeBody(t, fetch.bodies[1])
		co, ok := zeroBody["citation_options"].(map[string]any)
		if !ok || len(co) != 0 {
			t.Fatalf("citation_options = %#v, want empty object", zeroBody["citation_options"])
		}
		if zeroBody["strict_tools"] != false || zeroBody["logprobs"] != false || zeroBody["priority"] != float64(0) {
			t.Fatalf("zero-value options not sent: %#v", zeroBody)
		}
	})
}

func TestChatTopLevelReasoningAndPrecedence(t *testing.T) {
	models := []string{
		ModelCommandAReasoning082025, // reasoning supported
		ModelCommandA032025,          // non-reasoning listed model
		"custom-unlisted-command",    // unknown model
	}

	budgetCases := []struct {
		reasoning string
		wantType  string
		wantBudg  int
	}{
		{"minimal", "enabled", 1024},
		{"low", "enabled", 3277},
		{"medium", "enabled", 9830},
		{"high", "enabled", 19661},
		{"xhigh", "enabled", 29491},
		{"max", "enabled", 31130},
	}

	for _, modelID := range models {
		t.Run(modelID, func(t *testing.T) {
			for _, tc := range budgetCases {
				fetch := &mockFetcher{responses: []*http.Response{
					jsonResp(200, `{"id":"r","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
				}}
				p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
				res, err := p.LanguageModel(modelID).DoGenerate(t.Context(), GenerateOptions{Reasoning: tc.reasoning})
				if err != nil {
					t.Fatalf("reasoning=%q failed: %v", tc.reasoning, err)
				}
				if len(res.Warnings) != 0 {
					t.Fatalf("reasoning=%q unexpected warnings: %#v", tc.reasoning, res.Warnings)
				}
				body := decodeBody(t, fetch.bodies[0])
				th, ok := body["thinking"].(map[string]any)
				if !ok {
					t.Fatalf("reasoning=%q missing thinking in body: %#v", tc.reasoning, body)
				}
				if th["type"] != tc.wantType || th["token_budget"] != float64(tc.wantBudg) {
					t.Fatalf("reasoning=%q thinking=%#v, want type=%s token_budget=%d", tc.reasoning, th, tc.wantType, tc.wantBudg)
				}
			}

			// reasoning: "none" -> {type: "disabled"} without token_budget
			fetchNone := &mockFetcher{responses: []*http.Response{
				jsonResp(200, `{"id":"r","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
			}}
			pNone := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetchNone, Retry: &RetryOptions{MaxRetries: 0}})
			resNone, err := pNone.LanguageModel(modelID).DoGenerate(t.Context(), GenerateOptions{Reasoning: "none"})
			if err != nil {
				t.Fatalf("reasoning=none failed: %v", err)
			}
			if len(resNone.Warnings) != 0 {
				t.Fatalf("reasoning=none unexpected warnings: %#v", resNone.Warnings)
			}
			bodyNone := decodeBody(t, fetchNone.bodies[0])
			thNone, ok := bodyNone["thinking"].(map[string]any)
			if !ok || thNone["type"] != "disabled" || len(thNone) != 1 {
				t.Fatalf("reasoning=none thinking=%#v, want {type:disabled}", thNone)
			}

			// reasoning: "" and "provider-default" -> omit thinking
			for _, def := range []string{"", "provider-default"} {
				fetchDef := &mockFetcher{responses: []*http.Response{
					jsonResp(200, `{"id":"r","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
				}}
				pDef := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetchDef, Retry: &RetryOptions{MaxRetries: 0}})
				if _, err := pDef.LanguageModel(modelID).DoGenerate(t.Context(), GenerateOptions{Reasoning: def}); err != nil {
					t.Fatalf("reasoning=%q failed: %v", def, err)
				}
				bodyDef := decodeBody(t, fetchDef.bodies[0])
				if _, exists := bodyDef["thinking"]; exists {
					t.Fatalf("reasoning=%q should omit thinking, got %#v", def, bodyDef["thinking"])
				}
			}
		})
	}

	t.Run("providerOptions.cohere.thinking wins over top-level Reasoning", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"r1","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
			jsonResp(200, `{"id":"r2","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		// Explicit type: enabled beats reasoning: none
		if _, err := p.LanguageModel(ModelCommandAReasoning082025).DoGenerate(t.Context(), GenerateOptions{
			Reasoning: "none",
			ProviderOptions: ProviderOptions{
				"cohere": {"thinking": map[string]any{"type": "enabled"}},
			},
		}); err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		b1 := decodeBody(t, fetch.bodies[0])
		th1 := b1["thinking"].(map[string]any)
		if th1["type"] != "enabled" {
			t.Fatalf("thinking = %#v, want type=enabled", th1)
		}
		if _, hasBudget := th1["token_budget"]; hasBudget {
			t.Fatalf("thinking should not have token_budget when omitted in providerOptions: %#v", th1)
		}

		// Omitted type defaults to enabled and preserves tokenBudget, winning over reasoning: none
		if _, err := p.LanguageModel(ModelCommandAReasoning082025).DoGenerate(t.Context(), GenerateOptions{
			Reasoning: "none",
			ProviderOptions: ProviderOptions{
				"cohere": {"thinking": &CohereThinkingOptions{TokenBudget: new(2048)}},
			},
		}); err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		b2 := decodeBody(t, fetch.bodies[1])
		th2 := b2["thinking"].(map[string]any)
		if th2["type"] != "enabled" || th2["token_budget"] != float64(2048) {
			t.Fatalf("thinking = %#v, want type=enabled token_budget=2048", th2)
		}
	})

	t.Run("unsupported reasoning string emits warning and omits thinking", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"r","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandAReasoning082025).DoGenerate(t.Context(), GenerateOptions{Reasoning: "ultra"})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		body := decodeBody(t, fetch.bodies[0])
		if _, exists := body["thinking"]; exists {
			t.Fatalf("unexpected thinking in body: %#v", body["thinking"])
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Type != "unsupported" || res.Warnings[0].Feature != "reasoning" {
			t.Fatalf("warnings = %#v, want 1 unsupported reasoning warning", res.Warnings)
		}
	})
}

func TestChatUsageCachedAndReasoningTokens(t *testing.T) {
	t.Run("computes cached_tokens, reasoning_tokens, and preserves raw usage", func(t *testing.T) {
		rawResp := `{
			"id": "resp-usage",
			"message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "step"}, {"type": "text", "text": "42"}]},
			"finish_reason": "COMPLETE",
			"usage": {
				"billed_units": {"input_tokens": 16, "output_tokens": 79, "search_units": 2, "classifications": 1, "extra_billed": true},
				"tokens": {"input_tokens": 1402, "output_tokens": 84, "reasoning_tokens": 72, "extra_tokens": "yes"},
				"cached_tokens": 402,
				"extra_top": 123
			}
		}`
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, rawResp)}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandAReasoning082025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		if res.Usage.InputTokens.Total == nil || *res.Usage.InputTokens.Total != 1402 ||
			res.Usage.InputTokens.CacheRead == nil || *res.Usage.InputTokens.CacheRead != 402 ||
			res.Usage.InputTokens.NoCache == nil || *res.Usage.InputTokens.NoCache != 1000 ||
			res.Usage.InputTokens.CacheWrite != nil {
			t.Fatalf("unexpected input usage: %#v", res.Usage.InputTokens)
		}
		if res.Usage.OutputTokens.Total == nil || *res.Usage.OutputTokens.Total != 84 ||
			res.Usage.OutputTokens.Reasoning == nil || *res.Usage.OutputTokens.Reasoning != 72 ||
			res.Usage.OutputTokens.Text == nil || *res.Usage.OutputTokens.Text != 12 {
			t.Fatalf("unexpected output usage: %#v", res.Usage.OutputTokens)
		}
		rawMap := decodeBody(t, res.Usage.Raw)
		if rawMap["extra_top"] != float64(123) {
			t.Fatalf("raw usage did not preserve extra_top: %#v", rawMap)
		}
		if rawMap["tokens"].(map[string]any)["extra_tokens"] != "yes" {
			t.Fatalf("raw usage did not preserve nested extra_tokens: %#v", rawMap)
		}
	})

	t.Run("missing usage, empty usage, billed_units-only, and clamped reasoning tokens", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"u1","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
			jsonResp(200, `{"id":"u2","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE","usage":{}}`),
			jsonResp(200, `{"id":"u3","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE","usage":{"billed_units":{"input_tokens":12,"output_tokens":7}}}`),
			jsonResp(200, `{"id":"u4","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE","usage":{"tokens":{"input_tokens":10,"output_tokens":5,"reasoning_tokens":8,"cached_tokens":3}}}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		r1, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("u1 failed: %v", err)
		}
		if r1.Usage.Raw != nil || r1.Usage.InputTokens.Total != nil || r1.Usage.OutputTokens.Total != nil || r1.ProviderMetadata != nil {
			t.Fatalf("u1 unexpected usage/meta: usage=%#v meta=%#v", r1.Usage, r1.ProviderMetadata)
		}

		r2, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("u2 failed: %v", err)
		}
		if string(r2.Usage.Raw) != "{}" || r2.Usage.InputTokens.Total != nil || r2.Usage.OutputTokens.Total != nil || r2.ProviderMetadata != nil {
			t.Fatalf("u2 unexpected usage/meta: usage=%#v meta=%#v", r2.Usage, r2.ProviderMetadata)
		}

		r3, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("u3 failed: %v", err)
		}
		if r3.Usage.InputTokens.Total != nil || r3.Usage.OutputTokens.Total != nil {
			t.Fatalf("u3 must not fall back to billed_units: %#v", r3.Usage)
		}
		cohereMeta := r3.ProviderMetadata["cohere"].(map[string]any)
		bu := cohereMeta["billedUnits"].(CohereBilledUnits)
		if *bu.InputTokens != 12 || *bu.OutputTokens != 7 || bu.SearchUnits != nil || bu.Classifications != nil {
			t.Fatalf("u3 billedUnits = %#v", bu)
		}

		r4, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("u4 failed: %v", err)
		}
		if *r4.Usage.InputTokens.NoCache != 7 || *r4.Usage.InputTokens.CacheRead != 3 {
			t.Fatalf("u4 tokens.cached_tokens fallback failed: %#v", r4.Usage.InputTokens)
		}
		if *r4.Usage.OutputTokens.Text != 0 || *r4.Usage.OutputTokens.Reasoning != 8 {
			t.Fatalf("u4 reasoning clamp failed: %#v", r4.Usage.OutputTokens)
		}
	})
}

func TestChatProviderMetadataAndResponseID(t *testing.T) {
	t.Run("DoGenerate extracts billedUnits, logprobs, and prefers id over generation_id", func(t *testing.T) {
		body := `{
			"id": "v2-id",
			"generation_id": "v1-gen-id",
			"message": {"role": "assistant", "content": [{"type": "text", "text": "San Francisco"}]},
			"finish_reason": "COMPLETE",
			"usage": {
				"billed_units": {"input_tokens": 3, "output_tokens": 8, "search_units": 1, "classifications": 4},
				"tokens": {"input_tokens": 100, "output_tokens": 8}
			},
			"logprobs": [
				{"text": "San", "token_ids": [20119], "logprobs": [-0.0022]},
				{"text": " Francisco", "token_ids": [9182], "logprobs": [-0.0001]}
			]
		}`
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, body),
			jsonResp(200, `{"generation_id":"legacy-only","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE","usage":{"billed_units":{}}}`),
			jsonResp(200, `{"message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE"}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		r1, err := p.LanguageModel(ModelCommandAPlus052026).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("r1 failed: %v", err)
		}
		if r1.Response.ID != "v2-id" {
			t.Fatalf("Response.ID = %q, want v2-id", r1.Response.ID)
		}
		cm := r1.ProviderMetadata["cohere"].(map[string]any)
		bu := cm["billedUnits"].(CohereBilledUnits)
		if *bu.InputTokens != 3 || *bu.OutputTokens != 8 || *bu.SearchUnits != 1 || *bu.Classifications != 4 {
			t.Fatalf("billedUnits = %#v", bu)
		}
		lps := cm["logprobs"].([]CohereLogprob)
		if len(lps) != 2 || *lps[0].Text != "San" || !reflect.DeepEqual(lps[0].TokenIDs, []int{20119}) || !reflect.DeepEqual(lps[1].Logprobs, []float64{-0.0001}) {
			t.Fatalf("logprobs = %#v", lps)
		}

		// Legacy generation_id fallback and empty billed_units -> nil ProviderMetadata
		r2, err := p.LanguageModel(ModelCommandAPlus052026).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("r2 failed: %v", err)
		}
		if r2.Response.ID != "legacy-only" || r2.ProviderMetadata != nil {
			t.Fatalf("r2 id=%q meta=%#v", r2.Response.ID, r2.ProviderMetadata)
		}

		// Neither id nor generation_id
		r3, err := p.LanguageModel(ModelCommandAPlus052026).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("r3 failed: %v", err)
		}
		if r3.Response.ID != "" {
			t.Fatalf("r3 id=%q, want empty", r3.Response.ID)
		}
	})

	t.Run("DoStream collects logprobs across reasoning+text and billedUnits in finish", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"message-start","id":"stream-v2-id"}`,
			``,
			`data: {"type":"content-start","index":0,"delta":{"message":{"content":{"type":"thinking","thinking":""}}}}`,
			``,
			`data: {"type":"content-delta","index":0,"delta":{"message":{"content":{"thinking":"think"}}},"logprobs":{"text":"think","token_ids":[10],"logprobs":[-0.5]}}`,
			``,
			`data: {"type":"content-end","index":0}`,
			``,
			`data: {"type":"content-start","index":1,"delta":{"message":{"content":{"type":"text","text":""}}}}`,
			``,
			`data: {"type":"content-delta","index":1,"delta":{"message":{"content":{"text":"ans"}}},"logprobs":{"text":"ans","token_ids":[20],"logprobs":[-0.1]}}`,
			``,
			`data: {"type":"content-end","index":1}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"COMPLETE","usage":{"billed_units":{"input_tokens":14,"output_tokens":32},"tokens":{"input_tokens":39,"output_tokens":36,"reasoning_tokens":31},"cached_tokens":9}}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{"X-Test": {"ok"}}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandAPlus052026).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}

		// Reading res.Response concurrently while streaming must be race-free.
		if res.Response.Headers.Get("X-Test") != "ok" {
			t.Fatalf("response header = %q, want ok", res.Response.Headers.Get("X-Test"))
		}

		var gotRespID string
		var finish StreamFinish
		var gotFinish bool
		for part := range res.Stream {
			_ = res.Response.ID
			_ = res.Response.ProviderMetadata
			switch p := part.(type) {
			case StreamResponseMetadata:
				gotRespID = p.ID
			case StreamFinish:
				finish = p
				gotFinish = true
			}
		}
		if !gotFinish {
			t.Fatal("missing StreamFinish")
		}
		if gotRespID != "stream-v2-id" {
			t.Fatalf("StreamResponseMetadata.ID = %q, want stream-v2-id", gotRespID)
		}
		if *finish.Usage.InputTokens.Total != 39 || *finish.Usage.InputTokens.CacheRead != 9 || *finish.Usage.InputTokens.NoCache != 30 {
			t.Fatalf("stream input usage = %#v", finish.Usage.InputTokens)
		}
		if *finish.Usage.OutputTokens.Total != 36 || *finish.Usage.OutputTokens.Reasoning != 31 || *finish.Usage.OutputTokens.Text != 5 {
			t.Fatalf("stream output usage = %#v", finish.Usage.OutputTokens)
		}
		cm, ok := finish.ProviderMetadata["cohere"].(map[string]any)
		if !ok {
			t.Fatalf("StreamFinish missing cohere metadata: %#v", finish.ProviderMetadata)
		}
		bu := cm["billedUnits"].(CohereBilledUnits)
		if *bu.InputTokens != 14 || *bu.OutputTokens != 32 {
			t.Fatalf("StreamFinish billedUnits = %#v", bu)
		}
		lps := cm["logprobs"].([]CohereLogprob)
		if len(lps) != 2 || *lps[0].Text != "think" || *lps[1].Text != "ans" {
			t.Fatalf("StreamFinish logprobs = %#v", lps)
		}
	})
}

func TestChatCitationsNonStreamingAndStreaming(t *testing.T) {
	t.Run("DoGenerate handles partial, untitled, tool-only, mixed citations and fallback IDs", func(t *testing.T) {
		respJSON := `{
			"id": "cit-1",
			"message": {
				"role": "assistant",
				"content": [{"type": "text", "text": "Marrowdale is coastal."}],
				"citations": [
					{
						"start": 0,
						"end": 10,
						"text": "Marrowdale",
						"type": "TEXT_CONTENT",
						"sources": [
							{"type": "tool", "id": "call_1:0", "tool_output": {"city": "Marrowdale"}},
							{"type": "document", "id": "doc:0", "document": {"id": "doc:0", "title": "zephyria.txt", "text": "Capital is Marrowdale", "author": "Ada"}}
						]
					},
					{
						"sources": [{"type": "document", "document": {"text": "untitled body"}}]
					},
					{
						"start": 11,
						"end": 22,
						"text": "is coastal.",
						"sources": [{"type": "tool", "id": "call_2:0", "tool_output": {"coastal": true}}]
					}
				]
			},
			"finish_reason": "COMPLETE"
		}`
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, respJSON)}}
		// GenerateID intentionally nil to test fallback ID generation.
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		// Expect 1 text + 2 document sources (tool-only citation skipped).
		if len(res.Content) != 3 {
			t.Fatalf("content len = %d, want 3: %#v", len(res.Content), res.Content)
		}
		s1 := res.Content[1].(SourceContent)
		if s1.SourceType != "document" || s1.MediaType != "text/plain" || s1.Title != "zephyria.txt" || s1.ID == "" {
			t.Fatalf("s1 = %#v", s1)
		}
		m1 := s1.ProviderMetadata["cohere"].(map[string]any)
		if m1["start"] != 0 || m1["end"] != 10 || m1["text"] != "Marrowdale" || m1["citationType"] != "TEXT_CONTENT" {
			t.Fatalf("s1 metadata = %#v", m1)
		}
		srcs1 := m1["sources"].([]CohereCitationSource)
		if len(srcs1) != 2 || srcs1[0].ToolOutput["city"] != "Marrowdale" || srcs1[1].Document["author"] != "Ada" {
			t.Fatalf("s1 sources = %#v", srcs1)
		}

		s2 := res.Content[2].(SourceContent)
		if s2.Title != "Document" || s2.ID == "" || s2.ID == s1.ID {
			t.Fatalf("s2 = %#v (s1.ID=%q)", s2, s1.ID)
		}
		m2 := s2.ProviderMetadata["cohere"].(map[string]any)
		for _, absent := range []string{"start", "end", "text", "citationType"} {
			if _, ok := m2[absent]; ok {
				t.Fatalf("partial citation should omit %q: %#v", absent, m2)
			}
		}
	})

	t.Run("DoStream handles single-object, array, empty, tool-only citation-start and citation-end", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"message-start","id":"cit-stream"}`,
			``,
			`data: {"type":"content-start","index":0,"delta":{"message":{"content":{"type":"text","text":""}}}}`,
			``,
			`data: {"type":"content-delta","index":0,"delta":{"message":{"content":{"text":"Marrowdale"}}}}`,
			``,
			`data: {"type":"citation-start","index":0,"delta":{"message":{"citations":{"start":0,"end":10,"text":"Marrowdale","sources":[{"type":"document","id":"doc:0","document":{"id":"doc:0","title":"zephyria.txt","text":"fact"}}],"type":"TEXT_CONTENT"}}}}`,
			``,
			`data: {"type":"citation-end","index":0}`,
			``,
			`data: {"type":"citation-start","index":1,"delta":{"message":{"citations":[{"sources":[{"type":"document","document":{}}]},{"sources":[{"type":"tool","tool_output":{"k":"v"}}]}]}}}`,
			``,
			`data: {"type":"citation-start","index":2,"delta":{"message":{"citations":null}}}`,
			``,
			`data: {"type":"citation-start"}`,
			``,
			`data: {"type":"content-end","index":0}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		nextID := 0
		ids := []string{"req", "src-1", "src-2"}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, GenerateID: func() string {
			id := ids[nextID]
			nextID++
			return id
		}, Retry: &RetryOptions{MaxRetries: 0}})

		res, err := p.LanguageModel(ModelCommandA032025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		var sources []SourceContent
		for part := range res.Stream {
			if se, ok := part.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", se.Err)
			}
			if s, ok := part.(StreamSource); ok {
				sources = append(sources, s.SourceContent)
			}
		}
		if len(sources) != 2 {
			t.Fatalf("sources len = %d, want 2: %#v", len(sources), sources)
		}
		if sources[0].ID != "src-1" || sources[0].Title != "zephyria.txt" {
			t.Fatalf("sources[0] = %#v", sources[0])
		}
		if sources[1].ID != "src-2" || sources[1].Title != "Document" {
			t.Fatalf("sources[1] = %#v", sources[1])
		}
	})
}

func TestChatStreamEventsAndStateMachine(t *testing.T) {
	t.Run("tracks multi-block and interleaved reasoning+text by index, tool-plan-delta, debug, null tool args", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"message-start","generation_id":"legacy-stream-id"}`,
			``,
			`data: {"type":"debug","prompt":"redacted"}`,
			``,
			`data: {"type":"tool-plan-delta","delta":{"message":{"tool_plan":"I will check the time."}}}`,
			``,
			`data: {"type":"content-start","index":0,"delta":{"message":{"content":{"type":"thinking","thinking":""}}}}`,
			``,
			`data: {"type":"content-start","index":1,"delta":{"message":{"content":{"type":"text","text":""}}}}`,
			``,
			`data: {"type":"content-delta","index":0,"delta":{"message":{"content":{"thinking":"hmm"}}}}`,
			``,
			`data: {"type":"content-delta","index":1,"delta":{"message":{"content":{"text":"hello"}}}}`,
			``,
			`data: {"type":"content-end","index":1}`,
			``,
			`data: {"type":"content-end","index":0}`,
			``,
			`data: {"type":"tool-call-start","delta":{"message":{"tool_calls":{"id":"tc-null","type":"function","function":{"name":"now","arguments":""}}}}}`,
			``,
			`data: {"type":"tool-call-delta","delta":{"message":{"tool_calls":{"function":{"arguments":"null"}}}}}`,
			``,
			`data: {"type":"tool-call-end"}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"TOOL_CALL"}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandAReasoning082025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}

		var got []string
		var toolInput string
		for part := range res.Stream {
			switch p := part.(type) {
			case StreamResponseMetadata:
				got = append(got, "meta:"+p.ID)
			case StreamReasoningStart:
				got = append(got, "r-start:"+p.ID)
			case StreamReasoningDelta:
				got = append(got, "r-delta:"+p.ID+":"+p.Text)
			case StreamReasoningEnd:
				got = append(got, "r-end:"+p.ID)
			case StreamTextStart:
				got = append(got, "t-start:"+p.ID)
			case StreamTextDelta:
				got = append(got, "t-delta:"+p.ID+":"+p.Text)
			case StreamTextEnd:
				got = append(got, "t-end:"+p.ID)
			case StreamToolCall:
				toolInput = string(p.Input)
				got = append(got, "tool:"+p.ToolCallID)
			case StreamFinish:
				got = append(got, "finish:"+p.FinishReason.Unified)
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		want := []string{
			"meta:legacy-stream-id",
			"r-start:0",
			"t-start:1",
			"r-delta:0:hmm",
			"t-delta:1:hello",
			"t-end:1",
			"r-end:0",
			"tool:tc-null",
			"finish:tool-calls",
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("stream sequence = %v, want %v", got, want)
		}
		if toolInput != "{}" {
			t.Fatalf("null streamed tool input = %q, want {}", toolInput)
		}
	})

	t.Run("invalid streamed tool-call JSON emits StreamError instead of empty object", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"type":"tool-call-start","delta":{"message":{"tool_calls":{"id":"tc-bad","type":"function","function":{"name":"lookup","arguments":"{\"id\":"}}}}}`,
			``,
			`data: {"type":"tool-call-end"}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"TOOL_CALL"}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		var sawToolCall, sawInputEnd, sawErr bool
		for part := range res.Stream {
			switch p := part.(type) {
			case StreamToolInputEnd:
				sawInputEnd = p.ID == "tc-bad"
			case StreamToolCall:
				sawToolCall = true
			case StreamError:
				if _, ok := p.Err.(InvalidResponseDataError); ok {
					sawErr = true
				}
			}
		}
		if !sawInputEnd || !sawErr || sawToolCall {
			t.Fatalf("sawInputEnd=%v sawErr=%v sawToolCall=%v", sawInputEnd, sawErr, sawToolCall)
		}
	})

	t.Run("SSE lines larger than 64 KiB are parsed without truncation", func(t *testing.T) {
		bigText := strings.Repeat("a", 80*1024)
		stream := strings.Join([]string{
			`data: {"type":"citation-start","index":0,"delta":{"message":{"citations":{"start":0,"end":5,"text":"hello","sources":[{"type":"document","id":"doc:big","document":{"title":"big.txt","text":"` + bigText + `"}}]}}}}`,
			``,
			`data: {"type":"message-end","delta":{"finish_reason":"COMPLETE"}}`,
			``,
		}, "\n")
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		var sources []SourceContent
		var finish FinishReason
		for part := range res.Stream {
			switch p := part.(type) {
			case StreamSource:
				sources = append(sources, p.SourceContent)
			case StreamFinish:
				finish = p.FinishReason
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		if len(sources) != 1 || sources[0].Title != "big.txt" || finish.Unified != "stop" {
			t.Fatalf("sources=%d finish=%#v", len(sources), finish)
		}
	})

	t.Run("mid-stream read error emits StreamError and error finish reason", func(t *testing.T) {
		pr, pw := io.Pipe()
		go func() {
			_, _ = pw.Write([]byte("data: {\"type\":\"message-start\",\"id\":\"m-err\"}\n\n"))
			_ = pw.CloseWithError(io.ErrUnexpectedEOF)
		}()
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: pr},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		var sawErr bool
		var finish FinishReason
		for part := range res.Stream {
			switch p := part.(type) {
			case StreamError:
				sawErr = true
			case StreamFinish:
				finish = p.FinishReason
			}
		}
		if !sawErr || finish.Unified != "error" {
			t.Fatalf("sawErr=%v finish=%#v, want sawErr=true unified=error", sawErr, finish)
		}
	})

	t.Run("interrupted finish reason when stream ends without message-end", func(t *testing.T) {
		stream := "data: {\"type\":\"message-start\",\"id\":\"m1\"}\n\n"
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))},
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		var finish FinishReason
		for part := range res.Stream {
			if f, ok := part.(StreamFinish); ok {
				finish = f.FinishReason
			}
		}
		if finish.Unified != "interrupted" {
			t.Fatalf("finish = %#v, want unified=interrupted", finish)
		}
	})

	t.Run("context cancellation unblocks body read and closes stream without StreamFinish", func(t *testing.T) {
		pr, pw := io.Pipe()
		defer pw.Close()
		fetch := &mockFetcher{responses: []*http.Response{
			{StatusCode: 200, Header: http.Header{}, Body: pr},
		}}
		ctx, cancel := context.WithCancel(t.Context())
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.LanguageModel(ModelCommandA032025).DoStream(ctx, StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream failed: %v", err)
		}
		// Read StreamStart then cancel without closing pr manually; AfterFunc must unblock Read.
		<-res.Stream
		cancel()
		for part := range res.Stream {
			if _, ok := part.(StreamFinish); ok {
				t.Fatal("canceled stream must not emit spurious StreamFinish")
			}
		}
	})
}

func TestPromptConversionEdgeCases(t *testing.T) {
	t.Run("assistant tool argument serialization and tool result outputs", func(t *testing.T) {
		prompt, err := convertToCohereChatPrompt([]Message{
			AssistantMessage{Content: []AssistantContent{
				TextContent{Text: "ignored when tool calls present"},
				ReasoningContent{Text: "hidden thought"},
				ToolCallContent{ToolCallID: "c1", ToolName: "validJSON", Input: json.RawMessage(`{"query":"cohere","limit":5}`)},
				ToolCallContent{ToolCallID: "c2", ToolName: "malformed", Input: json.RawMessage(`{"query":`)},
				ToolCallContent{ToolCallID: "c3", ToolName: "empty", Input: nil},
			}},
			AssistantMessage{Content: []AssistantContent{
				ReasoningContent{Text: "thought"},
				TextContent{Text: "final answer"},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{ToolCallID: "c1", Output: ToolResultOutput{Type: "text", Value: "plain"}},
				ToolResultContent{ToolCallID: "c2", Output: ToolResultOutput{Type: "error-text", Value: "boom"}},
				ToolResultContent{ToolCallID: "c3", Output: ToolResultOutput{Type: "execution-denied"}},
				ToolResultContent{ToolCallID: "c4", Output: ToolResultOutput{Type: "execution-denied", Reason: "policy blocked"}},
				ToolResultContent{ToolCallID: "c5", Output: ToolResultOutput{Type: "content", Value: []map[string]any{{"type": "text", "text": "part"}}}},
				ToolResultContent{ToolCallID: "c6", Output: ToolResultOutput{Type: "error-json", Value: map[string]any{"code": 500}}},
				ToolResultContent{ToolCallID: "c7", Output: ToolResultOutput{Type: "tool-approval-response", Value: true}},
			}},
		})
		if err != nil {
			t.Fatalf("convertToCohereChatPrompt failed: %v", err)
		}

		calls := prompt.Messages[0]["tool_calls"].([]map[string]any)
		if calls[0]["function"].(map[string]any)["arguments"] != `{"query":"cohere","limit":5}` {
			t.Fatalf("valid JSON args = %#v", calls[0])
		}
		if calls[1]["function"].(map[string]any)["arguments"] != `"{\"query\":"` {
			t.Fatalf("malformed JSON args = %#v", calls[1])
		}
		if calls[2]["function"].(map[string]any)["arguments"] != `{}` {
			t.Fatalf("empty args = %#v", calls[2])
		}

		if prompt.Messages[1]["content"] != "final answer" {
			t.Fatalf("assistant text msg = %#v", prompt.Messages[1])
		}

		// Expect 6 tool messages (tool-approval-response skipped).
		toolMsgs := prompt.Messages[2:]
		if len(toolMsgs) != 6 {
			t.Fatalf("tool messages len = %d, want 6: %#v", len(toolMsgs), toolMsgs)
		}
		wantContents := []string{
			"plain",
			"boom",
			"Tool call execution denied.",
			"policy blocked",
			`[{"text":"part","type":"text"}]`,
			`{"code":500}`,
		}
		for i, want := range wantContents {
			if toolMsgs[i]["content"] != want {
				t.Fatalf("toolMsgs[%d].content = %#v, want %q", i, toolMsgs[i]["content"], want)
			}
		}
	})

	t.Run("user image media types, url value, and document handling", func(t *testing.T) {
		u, _ := url.Parse("https://example.com/pic.webp")
		prompt, err := convertToCohereChatPrompt([]Message{
			UserMessage{Content: []UserContent{
				TextContent{Text: ""},
				TextContent{Text: "look"},
				FileContent{Data: *u, MediaType: "IMAGE/WEBP"},
				FileContent{Data: []byte("abc"), MediaType: "image/*"},
				FileContent{Data: []byte(`{"a":1}`), MediaType: "application/json; charset=utf-8"},
				FileContent{Data: "raw string doc", MediaType: "text/markdown", Filename: "notes.md"},
			}},
		})
		if err != nil {
			t.Fatalf("convertToCohereChatPrompt failed: %v", err)
		}
		parts := prompt.Messages[0]["content"].([]map[string]any)
		if len(parts) != 3 {
			t.Fatalf("expected 3 non-empty parts (text + 2 images), got %#v", parts)
		}
		if parts[1]["image_url"].(map[string]any)["url"] != "https://example.com/pic.webp" {
			t.Fatalf("url.URL value image = %#v", parts[1])
		}
		if parts[2]["image_url"].(map[string]any)["url"] != "data:image/jpeg;base64,YWJj" {
			t.Fatalf("image/* data url = %#v", parts[2])
		}
		if len(prompt.Documents) != 2 {
			t.Fatalf("documents len = %d, want 2", len(prompt.Documents))
		}
		if _, hasTitle := prompt.Documents[0].Data["title"]; hasTitle || prompt.Documents[0].Data["text"] != `{"a":1}` {
			t.Fatalf("untitled json doc = %#v", prompt.Documents[0])
		}
		if prompt.Documents[1].Data["title"] != "notes.md" || prompt.Documents[1].Data["text"] != "raw string doc" {
			t.Fatalf("string doc = %#v", prompt.Documents[1])
		}

		// File URL document must return UnsupportedFunctionalityError
		_, err = convertToCohereChatPrompt([]Message{
			UserMessage{Content: []UserContent{FileContent{Data: u, MediaType: "text/plain"}}},
		})
		if unsupported, ok := errors.AsType[UnsupportedFunctionalityError](err); !ok || unsupported.Functionality != "File URL data" {
			t.Fatalf("expected File URL data UnsupportedFunctionalityError, got %v", err)
		}
	})
}
