package openai

import (
	"context"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

func findChatWarning(warnings []Warning, typ, feature string) bool {
	for _, w := range warnings {
		if w.Type == typ && w.Feature == feature {
			return true
		}
	}
	return false
}

func TestChatReasoningEffortUnsupportedOmittedWithWarning(t *testing.T) {
	cases := []struct {
		model  string
		effort string
	}{
		{"gpt-5.5", "minimal"},    // gpt-5.5 supports none/low/medium/high/xhigh
		{"gpt-5.1", "xhigh"},      // gpt-5.1 supports none/low/medium/high
		{"gpt-6-astra", "none"},   // gpt-6-astra does not support disabling reasoning
		{"gpt-5", "bogus-effort"}, // unknown value
	}
	for _, tc := range cases {
		t.Run(tc.model+"_"+tc.effort, func(t *testing.T) {
			m := &openaiChatLanguageModel{modelID: tc.model}
			cfg, err := m.buildChatRequest(GenerateOptions{
				ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffort": tc.effort}},
			})
			if err != nil {
				t.Fatalf("buildChatRequest: %v", err)
			}
			if _, has := cfg.Body["reasoning_effort"]; has {
				t.Errorf("reasoning_effort should be omitted, got %v", cfg.Body["reasoning_effort"])
			}
			if !findChatWarning(cfg.Warnings, "unsupported", "reasoningEffort") {
				t.Errorf("expected unsupported reasoningEffort warning, got %+v", cfg.Warnings)
			}
		})
	}
}

func TestChatReasoningEffortMaxMapsToLowerWithWarning(t *testing.T) {
	for _, model := range []string{"gpt-5.6", "gpt-6-sol"} {
		t.Run(model, func(t *testing.T) {
			m := &openaiChatLanguageModel{modelID: model}
			cfg, err := m.buildChatRequest(GenerateOptions{
				ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffort": "max"}},
			})
			if err != nil {
				t.Fatalf("buildChatRequest: %v", err)
			}
			if cfg.Body["reasoning_effort"] != "xhigh" {
				t.Errorf("reasoning_effort = %v, want xhigh", cfg.Body["reasoning_effort"])
			}
			if !findChatWarning(cfg.Warnings, "compatibility", "reasoning") {
				t.Errorf("expected compatibility reasoning warning, got %+v", cfg.Warnings)
			}
		})
	}
}

func TestChatReasoningEffortSupportedAndUnknownPassthrough(t *testing.T) {
	cases := []struct {
		model  string
		effort string
	}{
		{"gpt-5.5", "high"},  // in SupportedReasoningEfforts
		{"o3", "high"},       // in SupportedReasoningEfforts
		{"gpt-4o", "medium"}, // non-reasoning / unknown effort list: passthrough
	}
	for _, tc := range cases {
		t.Run(tc.model, func(t *testing.T) {
			m := &openaiChatLanguageModel{modelID: tc.model}
			cfg, err := m.buildChatRequest(GenerateOptions{
				ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffort": tc.effort}},
			})
			if err != nil {
				t.Fatalf("buildChatRequest: %v", err)
			}
			if cfg.Body["reasoning_effort"] != tc.effort {
				t.Errorf("reasoning_effort = %v, want %s", cfg.Body["reasoning_effort"], tc.effort)
			}
			if findChatWarning(cfg.Warnings, "unsupported", "reasoningEffort") || findChatWarning(cfg.Warnings, "compatibility", "reasoning") {
				t.Errorf("unexpected reasoning warnings: %+v", cfg.Warnings)
			}
		})
	}
}

func TestChatFunctionToolsWithReasoningCompatibility(t *testing.T) {
	fnTool := openaicompatible.Tool{Type: "function", Name: "get_weather", InputSchema: map[string]any{"type": "object"}}

	t.Run("forces none and warns when effort unset", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-5.6"}
		cfg, err := m.buildChatRequest(GenerateOptions{Tools: []openaicompatible.Tool{fnTool}})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if cfg.Body["reasoning_effort"] != "none" {
			t.Errorf("reasoning_effort = %v, want none", cfg.Body["reasoning_effort"])
		}
		if !findChatWarning(cfg.Warnings, "compatibility", "reasoning") {
			t.Errorf("expected compatibility reasoning warning, got %+v", cfg.Warnings)
		}
	})

	t.Run("provider reasoningEffort wins", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-5.6"}
		cfg, err := m.buildChatRequest(GenerateOptions{
			Tools:           []openaicompatible.Tool{fnTool},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffort": "low"}},
		})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if cfg.Body["reasoning_effort"] != "low" {
			t.Errorf("reasoning_effort = %v, want low", cfg.Body["reasoning_effort"])
		}
		if findChatWarning(cfg.Warnings, "compatibility", "reasoning") {
			t.Errorf("unexpected reasoning compatibility warning: %+v", cfg.Warnings)
		}
	})

	t.Run("provider tools do not trigger none", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-5.6"}
		cfg, err := m.buildChatRequest(GenerateOptions{
			Tools: []openaicompatible.Tool{{Type: "provider", ID: "openai.webSearch"}},
		})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if _, has := cfg.Body["reasoning_effort"]; has {
			t.Errorf("reasoning_effort should not be set for provider-only tools: %v", cfg.Body["reasoning_effort"])
		}
	})

	t.Run("models supporting tools with reasoning are unchanged", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-5.2"}
		cfg, err := m.buildChatRequest(GenerateOptions{Tools: []openaicompatible.Tool{fnTool}})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if _, has := cfg.Body["reasoning_effort"]; has {
			t.Errorf("reasoning_effort should not be forced on gpt-5.2: %v", cfg.Body["reasoning_effort"])
		}
		if findChatWarning(cfg.Warnings, "compatibility", "reasoning") {
			t.Errorf("unexpected reasoning compatibility warning: %+v", cfg.Warnings)
		}
	})
}

func TestChatReasoningSummaryWarning(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "o3"}
	cfg, err := m.buildChatRequest(GenerateOptions{
		ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningSummary": "detailed"}},
	})
	if err != nil {
		t.Fatalf("buildChatRequest: %v", err)
	}
	if !findChatWarning(cfg.Warnings, "unsupported", "reasoningSummary") {
		t.Errorf("expected unsupported reasoningSummary warning, got %+v", cfg.Warnings)
	}
	for _, w := range cfg.Warnings {
		if w.Feature == "reasoningSummary" && !strings.Contains(w.Message+w.Details, "Responses API") {
			t.Errorf("warning text should mention Responses API: %+v", w)
		}
	}
}

func TestChatPromptCacheRetentionGPT6(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "gpt-6-sol"}
	cfg, err := m.buildChatRequest(GenerateOptions{
		ProviderOptions: ProviderOptions{"openai": map[string]any{"promptCacheRetention": "24h"}},
	})
	if err != nil {
		t.Fatalf("buildChatRequest: %v", err)
	}
	if _, has := cfg.Body["prompt_cache_retention"]; has {
		t.Errorf("prompt_cache_retention should be omitted on GPT-6: %v", cfg.Body["prompt_cache_retention"])
	}
	found := false
	for _, w := range cfg.Warnings {
		if w.Type == "unsupported" && w.Feature == "promptCacheRetention" {
			found = true
			msg := w.Message + w.Details
			if !strings.Contains(msg, "promptCacheRetention is not supported by GPT-6 and later models; use promptCacheOptions instead") {
				t.Errorf("unexpected warning text: %+v", w)
			}
		}
	}
	if !found {
		t.Errorf("expected unsupported promptCacheRetention warning, got %+v", cfg.Warnings)
	}
}

func TestChatGPT6LogprobsStripped(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "gpt-6-astra"}
	cfg, err := m.buildChatRequest(GenerateOptions{
		ProviderOptions: ProviderOptions{"openai": map[string]any{"logprobs": 5}},
	})
	if err != nil {
		t.Fatalf("buildChatRequest: %v", err)
	}
	if _, has := cfg.Body["logprobs"]; has {
		t.Errorf("logprobs should be omitted on GPT-6 reasoning model")
	}
	if _, has := cfg.Body["top_logprobs"]; has {
		t.Errorf("top_logprobs should be omitted on GPT-6 reasoning model")
	}
	found := false
	for _, w := range cfg.Warnings {
		if w.Message == "logprobs is not supported on reasoning models" {
			found = true
		}
	}
	if !found {
		t.Errorf("expected reasoning logprobs warning, got %+v", cfg.Warnings)
	}
}

func TestChatResponseFormatNormalizesSchema(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "gpt-4o"}
	schema := map[string]any{
		"allOf": []any{map[string]any{"$ref": "#/$defs/Root"}},
		"$defs": map[string]any{
			"Root": map[string]any{
				"type":          "object",
				"propertyNames": map[string]any{"type": "string"},
				"pattern":       "^(?=.*a).*$",
				"properties": map[string]any{
					"items": map[string]any{
						"type":  "array",
						"items": map[string]any{"allOf": []any{map[string]any{"$ref": "#/$defs/Item"}}},
					},
				},
			},
			"Item": map[string]any{"type": "object"},
		},
	}
	cfg, err := m.buildChatRequest(GenerateOptions{
		StructuredOutput: &StructuredOutput{Name: "Thing", Schema: schema},
	})
	if err != nil {
		t.Fatalf("buildChatRequest: %v", err)
	}
	rf := cfg.Body["response_format"].(map[string]any)
	js := rf["json_schema"].(map[string]any)
	if js["name"] != "Thing" || js["strict"] != true {
		t.Errorf("unexpected json_schema metadata: %v", js)
	}
	gotSchema := js["schema"].(map[string]any)
	if _, has := gotSchema["allOf"]; has {
		t.Errorf("root allOf should be expanded: %v", gotSchema)
	}
	if _, has := gotSchema["propertyNames"]; has {
		t.Errorf("propertyNames should be removed: %v", gotSchema)
	}
	if _, has := gotSchema["pattern"]; has {
		t.Errorf("lookaround pattern should be removed: %v", gotSchema)
	}
	props := gotSchema["properties"].(map[string]any)
	itemsProp := props["items"].(map[string]any)
	itemItems := itemsProp["items"].(map[string]any)
	if itemItems["$ref"] != "#/$defs/Item" {
		if _, hasAllOf := itemItems["allOf"]; hasAllOf {
			t.Errorf("nested singleton allOf should become $ref: %v", itemItems)
		} else {
			t.Errorf("expected $ref on item items: %v", itemItems)
		}
	}
	if !findChatWarning(cfg.Warnings, "compatibility", "JSON Schema propertyNames") ||
		!findChatWarning(cfg.Warnings, "compatibility", "JSON Schema pattern with regex lookaround") {
		t.Errorf("expected normalization warnings, got %+v", cfg.Warnings)
	}
	// Input schema must not be mutated.
	if _, ok := schema["propertyNames"]; !ok {
		if _, ok := schema["allOf"]; !ok {
			t.Errorf("input schema was mutated: %v", schema)
		}
	}

	// ResponseFormat JSON schema + strictJsonSchema=false path.
	cfg2, err := m.buildChatRequest(GenerateOptions{
		ResponseFormat:  &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object", "propertyNames": map[string]any{"type": "string"}}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"strictJsonSchema": false}},
	})
	if err != nil {
		t.Fatalf("buildChatRequest ResponseFormat: %v", err)
	}
	js2 := cfg2.Body["response_format"].(map[string]any)["json_schema"].(map[string]any)
	if js2["strict"] != false {
		t.Errorf("strictJsonSchema=false should set strict:false, got %v", js2["strict"])
	}
	if _, has := js2["schema"].(map[string]any)["propertyNames"]; has {
		t.Errorf("ResponseFormat schema propertyNames should be removed")
	}
}

func TestNormalizeOpenAIJSONSchemaNullPropertyNames(t *testing.T) {
	in := map[string]any{
		"type":          "object",
		"propertyNames": nil,
	}
	outAny, warnings, err := normalizeOpenAIJSONSchema(in)
	if err != nil {
		t.Fatalf("normalizeOpenAIJSONSchema: %v", err)
	}
	if len(warnings) != 0 {
		t.Errorf("expected no warnings for null propertyNames, got %+v", warnings)
	}
	out := outAny.(map[string]any)
	if _, has := out["propertyNames"]; has {
		t.Errorf("null propertyNames key should still be removed: %v", out)
	}
	if !reflect.DeepEqual(in, map[string]any{"type": "object", "propertyNames": nil}) {
		t.Errorf("input mutated: %v", in)
	}
}

func TestChatBufferedAudioTranscript(t *testing.T) {
	respBody := `{
		"id":"chat-audio-1",
		"created":1,
		"model":"gpt-4o-audio-preview",
		"choices":[{
			"message":{"role":"assistant","content":null,"audio":{"id":"audio-1","data":"AAAA","transcript":"spoken hello"}},
			"finish_reason":"stop"
		}],
		"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
	}`
	f := &recordingFetcher{responses: []*http.Response{response(200, respBody)}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	res, err := p.Chat("gpt-4o-audio-preview").DoGenerate(context.Background(), GenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	if len(res.Content) != 1 {
		t.Fatalf("expected 1 content part, got %d: %#v", len(res.Content), res.Content)
	}
	tc, ok := res.Content[0].(TextContent)
	if !ok || tc.Text != "spoken hello" {
		t.Errorf("expected audio transcript TextContent, got %#v", res.Content[0])
	}
}
