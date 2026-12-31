package openaicompatible

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestChatGenerateRejectsEmptyChoices(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{response(200, `{"id":"resp-empty","created":1710000000,"model":"gpt","choices":[]}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	_, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	})
	var invalidErr InvalidResponseDataError
	if !errors.As(err, &invalidErr) {
		t.Fatalf("err = %#v, want InvalidResponseDataError", err)
	}
	if invalidErr.Message != "Response did not contain any choices." {
		t.Fatalf("message = %q, want %q", invalidErr.Message, "Response did not contain any choices.")
	}
}

func TestChatGenerateRefusalSurfacingAndFinishReason(t *testing.T) {
	t.Run("refusal only maps stop to content-filter", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"content":null,"refusal":"I cannot help with that."},"finish_reason":"stop"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(result.Content) != 1 {
			t.Fatalf("content = %#v, want 1 part", result.Content)
		}
		if got := result.Content[0].(TextContent).Text; got != "I cannot help with that." {
			t.Fatalf("text = %q, want refusal text", got)
		}
		wantFinish := FinishReason{Unified: "content-filter", Raw: "stop"}
		if result.FinishReason != wantFinish {
			t.Fatalf("finishReason = %#v, want %#v", result.FinishReason, wantFinish)
		}
	})

	t.Run("preserves reasoning, content, refusal, and tool calls in order", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"content":"partial","refusal":"cannot continue","reasoning_content":"checking policy","tool_calls":[{"id":"tc-1","function":{"name":"log","arguments":"{}"}}]},"finish_reason":"stop"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(result.Content) != 4 {
			t.Fatalf("content = %#v, want 4 parts", result.Content)
		}
		if result.Content[0].(ReasoningContent).Text != "checking policy" ||
			result.Content[1].(TextContent).Text != "partial" ||
			result.Content[2].(TextContent).Text != "cannot continue" ||
			result.Content[3].(ToolCallContent).ToolCallID != "tc-1" {
			t.Fatalf("content order = %#v", result.Content)
		}
		if result.FinishReason != (FinishReason{Unified: "content-filter", Raw: "stop"}) {
			t.Fatalf("finishReason = %#v", result.FinishReason)
		}
	})

	t.Run("non-stop finish reason with refusal preserves original finish reason", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"refusal":"cut off"},"finish_reason":"length"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if result.FinishReason != (FinishReason{Unified: "length", Raw: "length"}) {
			t.Fatalf("finishReason = %#v, want length", result.FinishReason)
		}
	})

	for name, rawRefusal := range map[string]string{
		"boolean false": `false`,
		"null":          `null`,
		"number":        `123`,
		"object":        `{"reason":"none"}`,
		"empty string":  `""`,
	} {
		t.Run("tolerates non-string or empty refusal "+name, func(t *testing.T) {
			f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"content":"ok","refusal":`+rawRefusal+`},"finish_reason":"stop"}]}`)}}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
			result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			if len(result.Content) != 1 || result.Content[0].(TextContent).Text != "ok" {
				t.Fatalf("content = %#v, want single ok text", result.Content)
			}
			if result.FinishReason != (FinishReason{Unified: "stop", Raw: "stop"}) {
				t.Fatalf("finishReason = %#v, want stop", result.FinishReason)
			}
		})
	}
}

func TestChatGenerateEmptyToolCallIDsReceiveDistinctGeneratedIDs(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"tool_calls":[{"id":"","function":{"name":"a","arguments":"{}"}},{"id":"","function":{"name":"b","arguments":"{}"}},{"id":"explicit","function":{"name":"c","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if len(result.Content) != 3 {
		t.Fatalf("content = %#v, want 3 tool calls", result.Content)
	}
	id0 := result.Content[0].(ToolCallContent).ToolCallID
	id1 := result.Content[1].(ToolCallContent).ToolCallID
	id2 := result.Content[2].(ToolCallContent).ToolCallID
	if id0 == "" || id1 == "" {
		t.Fatalf("generated tool call IDs must be non-empty: %q, %q", id0, id1)
	}
	if id0 == id1 {
		t.Fatalf("parallel empty tool call IDs collided: %q", id0)
	}
	if id2 != "explicit" {
		t.Fatalf("explicit tool call ID = %q, want explicit", id2)
	}

	t.Run("whitespace-only and colliding GenerateID tool call IDs are trimmed and deduplicated", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"tool_calls":[{"id":"   "},{"id":"\t\n"},{"id":"  fixed  "}]},"finish_reason":"tool_calls"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL:    "https://example.test",
			Name:       "acme",
			Fetch:      f,
			GenerateID: func() string { return "fixed" },
			Retry:      &RetryOptions{MaxRetries: 0},
		})
		result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(result.Content) != 3 {
			t.Fatalf("content = %#v, want 3 tool calls", result.Content)
		}
		seen := map[string]bool{}
		for i, item := range result.Content {
			id := item.(ToolCallContent).ToolCallID
			if strings.TrimSpace(id) == "" {
				t.Fatalf("tool call %d got blank ID %q", i, id)
			}
			if seen[id] {
				t.Fatalf("duplicate tool call ID %q across %#v", id, result.Content)
			}
			seen[id] = true
		}
		if got := result.Content[2].(ToolCallContent).ToolCallID; got != "fixed" {
			t.Fatalf("explicit trimmed tool call ID = %q, want fixed", got)
		}
	})
}

func TestChatReasoningAndVerbosityAndTransforms(t *testing.T) {
	t.Run("forwards all top-level ReasoningEffort levels when MapReasoning is unset", func(t *testing.T) {
		for _, effort := range []ReasoningEffort{
			ReasoningNone, ReasoningMinimal, ReasoningLow, ReasoningMedium, ReasoningHigh, ReasoningXHigh, ReasoningMax,
		} {
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
			model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
			prepared, err := model.PrepareRequest(GenerateOptions{
				Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
				Reasoning: effort,
			})
			if err != nil {
				t.Fatalf("PrepareRequest(%q) error = %v", effort, err)
			}
			if prepared.Body["reasoning_effort"] != string(effort) {
				t.Fatalf("reasoning_effort = %#v, want %q", prepared.Body["reasoning_effort"], effort)
			}
		}
	})

	t.Run("ReasoningProviderDefault omits reasoning_effort", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: ReasoningProviderDefault,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, exists := prepared.Body["reasoning_effort"]; exists {
			t.Fatalf("reasoning_effort should be omitted for provider-default: %#v", prepared.Body)
		}
	})

	t.Run("MapReasoning transforms reasoning and emits warnings", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			MapReasoning: func(r ReasoningEffort, warnings *[]Warning) string {
				if r == ReasoningMax {
					*warnings = append(*warnings, Warning{Type: "unsupported", Feature: "reasoning", Details: "clamped to high"})
					return "high"
				}
				if r == ReasoningNone {
					*warnings = append(*warnings, Warning{Type: "unsupported", Feature: "reasoning", Details: "omitted"})
					return ""
				}
				return string(r)
			},
		})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)

		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: ReasoningMax,
		})
		if err != nil {
			t.Fatal(err)
		}
		if prepared.Body["reasoning_effort"] != "high" {
			t.Fatalf("reasoning_effort = %#v, want high", prepared.Body["reasoning_effort"])
		}
		if len(prepared.Warnings) != 1 || prepared.Warnings[0].Details != "clamped to high" {
			t.Fatalf("warnings = %#v", prepared.Warnings)
		}

		omitted, err := model.PrepareRequest(GenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: ReasoningNone,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, exists := omitted.Body["reasoning_effort"]; exists {
			t.Fatalf("reasoning_effort should be omitted when MapReasoning returns empty: %#v", omitted.Body)
		}
		if len(omitted.Warnings) != 1 || omitted.Warnings[0].Details != "omitted" {
			t.Fatalf("warnings = %#v", omitted.Warnings)
		}
	})

	t.Run("explicit reasoningEffort null overrides top-level Reasoning and raw passthrough", func(t *testing.T) {
		mapCalled := false
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			MapReasoning: func(r ReasoningEffort, warnings *[]Warning) string {
				mapCalled = true
				return string(r)
			},
		})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: ReasoningHigh,
			ProviderOptions: ProviderOptions{
				"acme": {"reasoningEffort": nil, "reasoning_effort": "medium"},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if mapCalled {
			t.Fatal("MapReasoning should not be called when reasoningEffort is explicitly present")
		}
		val, exists := prepared.Body["reasoning_effort"]
		if !exists || val != nil {
			t.Fatalf("reasoning_effort = (%#v, %v), want (nil, true)", val, exists)
		}
		raw, err := json.Marshal(prepared.Body)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(raw), `"reasoning_effort":null`) {
			t.Fatalf("serialized body missing explicit null: %s", raw)
		}
	})

	t.Run("explicit reasoningEffort string overrides top-level Reasoning without calling MapReasoning", func(t *testing.T) {
		mapCalled := false
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			MapReasoning: func(r ReasoningEffort, warnings *[]Warning) string {
				mapCalled = true
				return "mapped"
			},
		})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning:       ReasoningHigh,
			ProviderOptions: ProviderOptions{"acme": {"reasoningEffort": "low"}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if mapCalled {
			t.Fatal("MapReasoning should not be called when reasoningEffort string is provided")
		}
		if prepared.Body["reasoning_effort"] != "low" {
			t.Fatalf("reasoning_effort = %#v, want low", prepared.Body["reasoning_effort"])
		}
	})

	t.Run("reasoningEffort sentinel, empty fallthrough, raw precedence, and pointer types", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)

		// ReasoningProviderDefault in ProviderOptions must never leak onto the wire.
		defaultEffort := ReasoningProviderDefault
		defaultStr := string(ReasoningProviderDefault)
		for name, val := range map[string]any{
			"ReasoningProviderDefault":  ReasoningProviderDefault,
			"*ReasoningProviderDefault": &defaultEffort,
			"string provider-default":   defaultStr,
			"*string provider-default":  &defaultStr,
		} {
			t.Run("omits "+name, func(t *testing.T) {
				prepared, err := model.PrepareRequest(GenerateOptions{
					Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
					ProviderOptions: ProviderOptions{"acme": {"reasoningEffort": val}},
				})
				if err != nil {
					t.Fatal(err)
				}
				if _, exists := prepared.Body["reasoning_effort"]; exists {
					t.Fatalf("reasoning_effort should not leak for %s: %#v", name, prepared.Body)
				}
			})
		}

		// Empty string, nil *string, nil *ReasoningEffort, and ReasoningProviderDefault fall through to opts.Reasoning.
		emptyStr := ""
		for name, val := range map[string]any{
			"empty string":             "",
			"empty *string":            &emptyStr,
			"nil *string":              (*string)(nil),
			"nil *ReasoningEffort":     (*ReasoningEffort)(nil),
			"ReasoningProviderDefault": ReasoningProviderDefault,
		} {
			t.Run("fallthrough "+name, func(t *testing.T) {
				prepared, err := model.PrepareRequest(GenerateOptions{
					Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
					Reasoning:       ReasoningHigh,
					ProviderOptions: ProviderOptions{"acme": {"reasoningEffort": val}},
				})
				if err != nil {
					t.Fatal(err)
				}
				if prepared.Body["reasoning_effort"] != "high" {
					t.Fatalf("reasoning_effort = %#v, want high", prepared.Body["reasoning_effort"])
				}
			})
		}

		// Explicit raw reasoning_effort in ProviderOptions is not clobbered by top-level opts.Reasoning.
		preparedRaw, err := model.PrepareRequest(GenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning:       ReasoningHigh,
			ProviderOptions: ProviderOptions{"acme": {"reasoning_effort": "medium"}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if preparedRaw.Body["reasoning_effort"] != "medium" {
			t.Fatalf("reasoning_effort = %#v, want medium", preparedRaw.Body["reasoning_effort"])
		}

		// *string and *ReasoningEffort values override top-level Reasoning without calling MapReasoning.
		lowStr := "low"
		minEffort := ReasoningMinimal
		for name, tc := range map[string]struct {
			val  any
			want string
		}{
			"*string":          {val: &lowStr, want: "low"},
			"*ReasoningEffort": {val: &minEffort, want: "minimal"},
		} {
			t.Run(name, func(t *testing.T) {
				mapCalled := false
				pm := CreateOpenAICompatible(ProviderSettings{
					BaseURL: "https://example.test",
					Name:    "acme",
					MapReasoning: func(r ReasoningEffort, warnings *[]Warning) string {
						mapCalled = true
						return "mapped"
					},
				}).Chat("m").(*OpenAICompatibleChatLanguageModel)
				prepared, err := pm.PrepareRequest(GenerateOptions{
					Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
					Reasoning:       ReasoningHigh,
					ProviderOptions: ProviderOptions{"acme": {"reasoningEffort": tc.val}},
				})
				if err != nil {
					t.Fatal(err)
				}
				if mapCalled {
					t.Fatalf("MapReasoning should not be called for %s", name)
				}
				if prepared.Body["reasoning_effort"] != tc.want {
					t.Fatalf("reasoning_effort = %#v, want %q", prepared.Body["reasoning_effort"], tc.want)
				}
			})
		}
	})

	t.Run("preserves raw reasoning_effort null and raw verbosity passthrough when unset", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{
				"acme": {"reasoning_effort": nil, "verbosity": "medium"},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if val, exists := prepared.Body["reasoning_effort"]; !exists || val != nil {
			t.Fatalf("reasoning_effort = (%#v, %v), want (nil, true)", val, exists)
		}
		if prepared.Body["verbosity"] != "medium" {
			t.Fatalf("verbosity = %#v, want medium", prepared.Body["verbosity"])
		}

		// textVerbosity takes precedence over raw verbosity passthrough.
		preferred, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{
				"acme": {"verbosity": "medium", "textVerbosity": "high"},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		if preferred.Body["verbosity"] != "high" {
			t.Fatalf("verbosity = %#v, want high", preferred.Body["verbosity"])
		}
	})

	t.Run("TransformRequestBodyWithWarnings takes precedence over TransformRequestBody", func(t *testing.T) {
		legacyCalled := false
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
			TransformRequestBody: func(body map[string]any) map[string]any {
				legacyCalled = true
				body["legacy"] = true
				return body
			},
			TransformRequestBodyWithWarnings: func(body map[string]any, warnings *[]Warning) map[string]any {
				body["transformed_with_warnings"] = true
				*warnings = append(*warnings, Warning{Type: "other", Message: "transform warning"})
				return body
			},
		})
		result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if legacyCalled {
			t.Fatal("legacy TransformRequestBody should not be called when TransformRequestBodyWithWarnings is set")
		}
		body := decodeRequestBody(t, result.Request.Body)
		if body["transformed_with_warnings"] != true {
			t.Fatalf("body = %#v", body)
		}
		if len(result.Warnings) != 1 || result.Warnings[0].Message != "transform warning" {
			t.Fatalf("warnings = %#v", result.Warnings)
		}
	})
}

func TestChatMultimodalFileParity(t *testing.T) {
	videoURL, _ := url.Parse("https://example.test/clip.mp4")

	t.Run("video_url supports URL, bytes, base64 string, and video wildcard", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		b64 := base64.StdEncoding.EncodeToString([]byte("vid-str"))
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{
				FileContent{MediaType: "video/mp4", Data: videoURL},
				FileContent{MediaType: "video/mp4", Data: []byte("vid-bytes")},
				FileContent{MediaType: "video/webm", Data: b64},
				FileContent{MediaType: "video/*", Data: []byte("vid-any")},
			}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts := prepared.Body["messages"].([]map[string]any)[0]["content"].([]map[string]any)
		wantURLs := []string{
			videoURL.String(),
			"data:video/mp4;base64," + base64.StdEncoding.EncodeToString([]byte("vid-bytes")),
			"data:video/webm;base64," + b64,
			"data:video/mp4;base64," + base64.StdEncoding.EncodeToString([]byte("vid-any")),
		}
		for i, want := range wantURLs {
			if parts[i]["type"] != "video_url" {
				t.Fatalf("part[%d] type = %#v, want video_url", i, parts[i]["type"])
			}
			got := parts[i]["video_url"].(map[string]any)["url"]
			if got != want {
				t.Fatalf("part[%d] url = %#v, want %q", i, got, want)
			}
		}
	})

	t.Run("FileReference emits file_id regardless of mediaType and errors when missing", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme-provider"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		refPtr := &FileReference{Reference: map[string]string{"acme-provider": "file-img-2"}}
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{
				FileContent{MediaType: "application/pdf", Data: FileReference{Reference: map[string]string{"acme-provider": "file-pdf-1"}}},
				FileContent{MediaType: "image/png", Data: refPtr},
			}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts := prepared.Body["messages"].([]map[string]any)[0]["content"].([]map[string]any)
		if parts[0]["type"] != "file" || parts[0]["file"].(map[string]any)["file_id"] != "file-pdf-1" {
			t.Fatalf("part[0] = %#v", parts[0])
		}
		if parts[1]["type"] != "file" || parts[1]["file"].(map[string]any)["file_id"] != "file-img-2" {
			t.Fatalf("part[1] = %#v", parts[1])
		}

		_, err = model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{
				FileContent{MediaType: "application/pdf", Data: FileReference{Reference: map[string]string{"other": "file-9"}}},
			}}},
		})
		var refErr NoSuchProviderReferenceError
		if !errors.As(err, &refErr) || refErr.Provider != "acme-provider" {
			t.Fatalf("err = %#v, want NoSuchProviderReferenceError for acme-provider", err)
		}
	})

	t.Run("InlineTextData emits text for text/* and errors otherwise", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		ptrText := &InlineTextData{Text: "col1,col2"}
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{
				FileContent{MediaType: "text/plain", Data: InlineTextData{Text: "raw utf8"}},
				FileContent{MediaType: "text/csv", Data: ptrText},
			}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts := prepared.Body["messages"].([]map[string]any)[0]["content"].([]map[string]any)
		if parts[0]["type"] != "text" || parts[0]["text"] != "raw utf8" {
			t.Fatalf("part[0] = %#v", parts[0])
		}
		if parts[1]["type"] != "text" || parts[1]["text"] != "col1,col2" {
			t.Fatalf("part[1] = %#v", parts[1])
		}

		_, err = model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{
				FileContent{MediaType: "application/pdf", Data: InlineTextData{Text: "not text"}},
			}}},
		})
		var unsup UnsupportedFunctionalityError
		if !errors.As(err, &unsup) || unsup.Functionality != "text file parts" {
			t.Fatalf("err = %#v, want UnsupportedFunctionalityError(text file parts)", err)
		}
	})

	t.Run("typed nil *FileReference and *InlineTextData return InvalidPromptError", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		for name, file := range map[string]FileContent{
			"nil *FileReference":  {MediaType: "application/pdf", Data: (*FileReference)(nil)},
			"nil *InlineTextData": {MediaType: "text/plain", Data: (*InlineTextData)(nil)},
		} {
			t.Run(name, func(t *testing.T) {
				_, err := model.PrepareRequest(GenerateOptions{
					Messages: []Message{UserMessage{Content: []UserContent{file}}},
				})
				var promptErr InvalidPromptError
				if !errors.As(err, &promptErr) || promptErr.Message != "unsupported file data type <nil>" {
					t.Fatalf("err = %#v, want InvalidPromptError(unsupported file data type <nil>)", err)
				}
			})
		}
	})

	t.Run("single *TextContent user message uses single-string fast path and rejects nil", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
		prepared, err := model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{&TextContent{Text: "hello ptr"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		gotContent := prepared.Body["messages"].([]map[string]any)[0]["content"]
		if gotContent != "hello ptr" {
			t.Fatalf("content = %#v, want string \"hello ptr\"", gotContent)
		}

		_, err = model.PrepareRequest(GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{(*TextContent)(nil)}}},
		})
		var promptErr InvalidPromptError
		if !errors.As(err, &promptErr) {
			t.Fatalf("err = %#v, want InvalidPromptError for nil *TextContent", err)
		}
	})

	t.Run("SupportsMultiPartToolContent toggles structured vs JSON-string tool content", func(t *testing.T) {
		imgURL, _ := url.Parse("https://example.test/out.png")
		toolMsg := ToolMessage{Content: []ToolContent{
			ToolResultContent{
				ToolCallID: "tc-1",
				Output: ToolResultOutput{
					Type: "content",
					Value: []UserContent{
						TextContent{Text: "screenshot"},
						FileContent{MediaType: "image/png", Data: imgURL},
						FileContent{MediaType: "video/mp4", Data: videoURL},
						FileContent{MediaType: "application/pdf", Data: FileReference{Reference: map[string]string{"acme": "file-42"}}},
					},
				},
			},
		}}

		// Default (false): JSON-marshaled string.
		pDefault := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
		defaultReq, err := pDefault.Chat("m").(*OpenAICompatibleChatLanguageModel).PrepareRequest(GenerateOptions{Messages: []Message{toolMsg}})
		if err != nil {
			t.Fatal(err)
		}
		defaultContent := defaultReq.Body["messages"].([]map[string]any)[0]["content"]
		if _, ok := defaultContent.(string); !ok {
			t.Fatalf("default tool content type = %T, want string", defaultContent)
		}

		// Enabled (true): structured array of converted content parts.
		pMulti := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", SupportsMultiPartToolContent: true})
		multiModel := pMulti.Chat("m").(*OpenAICompatibleChatLanguageModel)
		multiReq, err := multiModel.PrepareRequest(GenerateOptions{Messages: []Message{toolMsg}})
		if err != nil {
			t.Fatal(err)
		}
		parts, ok := multiReq.Body["messages"].([]map[string]any)[0]["content"].([]map[string]any)
		if !ok || len(parts) != 4 {
			t.Fatalf("multi tool content = %#v, want 4 structured parts", multiReq.Body["messages"].([]map[string]any)[0]["content"])
		}
		if parts[0]["type"] != "text" || parts[0]["text"] != "screenshot" ||
			parts[1]["type"] != "image_url" || parts[1]["image_url"].(map[string]any)["url"] != imgURL.String() ||
			parts[2]["type"] != "video_url" || parts[2]["video_url"].(map[string]any)["url"] != videoURL.String() ||
			parts[3]["type"] != "file" || parts[3]["file"].(map[string]any)["file_id"] != "file-42" {
			t.Fatalf("structured parts = %#v", parts)
		}

		// Also supports []TextContent, []*TextContent, []FileContent, []*FileContent, and []any.
		for name, val := range map[string]any{
			"[]TextContent":  []TextContent{{Text: "a"}},
			"[]*TextContent": []*TextContent{{Text: "a-ptr"}},
			"[]FileContent":  []FileContent{{MediaType: "image/png", Data: imgURL}},
			"[]*FileContent": []*FileContent{{MediaType: "image/png", Data: imgURL}},
			"[]any":          []any{TextContent{Text: "b"}, &FileContent{MediaType: "video/mp4", Data: videoURL}},
		} {
			t.Run(name, func(t *testing.T) {
				req, err := multiModel.PrepareRequest(GenerateOptions{Messages: []Message{
					ToolMessage{Content: []ToolContent{ToolResultContent{ToolCallID: "tc", Output: ToolResultOutput{Type: "content", Value: val}}}},
				}})
				if err != nil {
					t.Fatalf("PrepareRequest error = %v", err)
				}
				gotParts, ok := req.Body["messages"].([]map[string]any)[0]["content"].([]map[string]any)
				if !ok || len(gotParts) == 0 {
					t.Fatalf("parts = %#v", req.Body["messages"].([]map[string]any)[0]["content"])
				}
			})
		}

		// Nil elements in []*TextContent and []*FileContent return InvalidPromptError.
		for name, val := range map[string]any{
			"nil in []*TextContent": []*TextContent{nil},
			"nil in []*FileContent": []*FileContent{nil},
		} {
			t.Run(name, func(t *testing.T) {
				_, err := multiModel.PrepareRequest(GenerateOptions{Messages: []Message{
					ToolMessage{Content: []ToolContent{ToolResultContent{ToolCallID: "tc", Output: ToolResultOutput{Type: "content", Value: val}}}},
				}})
				var promptErr InvalidPromptError
				if !errors.As(err, &promptErr) {
					t.Fatalf("err = %#v, want InvalidPromptError", err)
				}
			})
		}

		// Unsupported slice type returns InvalidPromptError.
		_, err = multiModel.PrepareRequest(GenerateOptions{Messages: []Message{
			ToolMessage{Content: []ToolContent{ToolResultContent{ToolCallID: "tc", Output: ToolResultOutput{Type: "content", Value: 123}}}},
		}})
		var promptErr InvalidPromptError
		if !errors.As(err, &promptErr) {
			t.Fatalf("err = %#v, want InvalidPromptError", err)
		}
	})
}

func TestResponseMetadataCreatedZeroYieldsNilTimestamp(t *testing.T) {
	zero := int64(0)
	metaZero := responseMetadata("id-1", "m", &zero, nil, []byte(`{}`))
	if metaZero.Timestamp != nil {
		t.Fatalf("Timestamp = %v, want nil for created=0", metaZero.Timestamp)
	}

	nonZero := int64(1710000000)
	metaValid := responseMetadata("id-2", "m", &nonZero, nil, []byte(`{}`))
	if metaValid.Timestamp == nil || !metaValid.Timestamp.Equal(time.Unix(nonZero, 0)) {
		t.Fatalf("Timestamp = %v, want %v", metaValid.Timestamp, time.Unix(nonZero, 0))
	}

	// End-to-end via DoGenerate with created: 0.
	f := &recordingFetcher{responses: []*http.Response{response(200, `{"id":"r","created":0,"model":"m","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}})
	if err != nil {
		t.Fatal(err)
	}
	if result.Response.Timestamp != nil {
		t.Fatalf("result.Response.Timestamp = %v, want nil for created=0", result.Response.Timestamp)
	}
}

func TestChatModelPrepareRequestAndConvertResponse(t *testing.T) {
	rawResp := `{"id":"resp-9","created":1710000000,"model":"served-m","choices":[{"message":{"reasoning_content":"think","content":"answer","tool_calls":[{"id":"tc-1","function":{"name":"f","arguments":"{\"a\":1}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":3}}`
	f := &recordingFetcher{responses: []*http.Response{response(200, rawResp)}}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://example.test",
		Name:    "acme",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
		TransformRequestBodyWithWarnings: func(body map[string]any, warnings *[]Warning) map[string]any {
			body["custom_flag"] = true
			*warnings = append(*warnings, Warning{Type: "other", Message: "from-transform"})
			return body
		},
	})
	model := p.Chat("m").(*OpenAICompatibleChatLanguageModel)
	topK := 4
	opts := GenerateOptions{
		Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}},
		TopK:            &topK,
		Reasoning:       ReasoningMedium,
		ProviderOptions: ProviderOptions{"acme": {"extra": "val"}},
	}

	// PrepareRequest makes no HTTP call.
	prepared, err := model.PrepareRequest(opts)
	if err != nil {
		t.Fatalf("PrepareRequest error = %v", err)
	}
	if f.calls != 0 {
		t.Fatalf("PrepareRequest called fetcher %d times", f.calls)
	}

	// ConvertResponse makes no HTTP call and produces a valid GenerateResult without headers or request body.
	converted, err := model.ConvertResponse([]byte(rawResp), opts.ProviderOptions)
	if err != nil {
		t.Fatalf("ConvertResponse error = %v", err)
	}
	if f.calls != 0 {
		t.Fatalf("ConvertResponse called fetcher %d times", f.calls)
	}
	if len(converted.Request.Body) != 0 || len(converted.Request.FormFields) != 0 {
		t.Fatalf("ConvertResponse Request = %#v, want empty RequestMetadata", converted.Request)
	}
	if len(converted.Response.Headers) != 0 {
		t.Fatalf("ConvertResponse Headers = %#v, want empty", converted.Response.Headers)
	}

	// DoGenerate should produce identical request body, warnings, and parsed response fields.
	generated, err := model.DoGenerate(context.Background(), opts)
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	preparedBytes, err := json.Marshal(prepared.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(decodeRequestBody(t, preparedBytes), decodeRequestBody(t, generated.Request.Body)) {
		t.Fatalf("PrepareRequest body != DoGenerate request body:\nprepared=%s\ngenerated=%s", preparedBytes, generated.Request.Body)
	}
	if !reflect.DeepEqual(prepared.Warnings, generated.Warnings) {
		t.Fatalf("PrepareRequest warnings %#v != DoGenerate warnings %#v", prepared.Warnings, generated.Warnings)
	}
	if !reflect.DeepEqual(converted.Content, generated.Content) ||
		converted.FinishReason != generated.FinishReason ||
		!reflect.DeepEqual(converted.Usage, generated.Usage) ||
		!reflect.DeepEqual(converted.ProviderMetadata, generated.ProviderMetadata) ||
		converted.Response.ID != generated.Response.ID ||
		converted.Response.ModelID != generated.Response.ModelID ||
		!converted.Response.Timestamp.Equal(*generated.Response.Timestamp) {
		t.Fatalf("ConvertResponse != DoGenerate:\nconverted=%#v\ngenerated=%#v", converted, generated)
	}

	// Provider creation error propagates from PrepareRequest and ConvertResponse.
	badProvider := CreateOpenAICompatible(ProviderSettings{Name: "acme"})
	badModel := badProvider.Chat("m").(*OpenAICompatibleChatLanguageModel)
	if _, err := badModel.PrepareRequest(opts); !errors.Is(err, ErrMissingBaseURL) {
		t.Fatalf("bad PrepareRequest err = %v, want ErrMissingBaseURL", err)
	}
	if _, err := badModel.ConvertResponse([]byte(rawResp), nil); !errors.Is(err, ErrMissingBaseURL) {
		t.Fatalf("bad ConvertResponse err = %v, want ErrMissingBaseURL", err)
	}

	// ConvertResponse rejects invalid JSON and empty choices.
	if _, err := model.ConvertResponse([]byte(`not json`), nil); !errors.As(err, new(InvalidResponseDataError)) {
		t.Fatalf("invalid JSON err = %#v, want InvalidResponseDataError", err)
	}
	if _, err := model.ConvertResponse([]byte(`{"choices":[]}`), nil); !errors.As(err, new(InvalidResponseDataError)) {
		t.Fatalf("empty choices err = %#v, want InvalidResponseDataError", err)
	}
}
