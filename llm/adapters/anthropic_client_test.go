package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/anthropic"
	"github.com/shepard-labs/go-ai-sdk/llm"
)

func TestREQADAPTER001_GoAISDKImportOnlyInAdapter(t *testing.T) {
	var offenders []string
	err := filepath.WalkDir("..", func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() {
			return nil
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if strings.Contains(string(data), "github.com/shepard-labs/go-ai-sdk/anthropic") && !strings.HasPrefix(path, filepath.Join("..", "adapters")) {
			offenders = append(offenders, path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk llm: %v", err)
	}
	if len(offenders) > 0 {
		t.Fatalf("anthropic imports outside llm/adapters: %v", offenders)
	}
}

type fakeAnthropicModel struct {
	modelID       string
	generateCalls int
	lastOptions   anthropic.GenerateOptions
	result        *anthropic.GenerateResult
	stream        *anthropic.StreamResult
	err           error
}

func (f *fakeAnthropicModel) ModelID() string {
	if f.modelID != "" {
		return f.modelID
	}
	return "fake"
}
func (f *fakeAnthropicModel) Provider() string                         { return "fake" }
func (f *fakeAnthropicModel) SupportURLs() map[string][]*regexp.Regexp { return nil }
func (f *fakeAnthropicModel) DoGenerate(ctx context.Context, opts anthropic.GenerateOptions) (*anthropic.GenerateResult, error) {
	f.generateCalls++
	f.lastOptions = opts
	return f.result, f.err
}
func (f *fakeAnthropicModel) DoStream(ctx context.Context, opts anthropic.StreamOptions) (*anthropic.StreamResult, error) {
	return f.stream, f.err
}

func TestREQADAPTER002_APICallError429529Unwrapped(t *testing.T) {
	for _, status := range []int{http.StatusTooManyRequests, 529} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			want := &anthropic.APICallError{Status: status, Message: "retry"}
			client := NewAnthropicAdapter(&fakeAnthropicModel{err: want})
			_, err := client.Generate(context.Background(), GenerateOptions{})
			var got *anthropic.APICallError
			if !errors.As(err, &got) || got != want {
				t.Fatalf("error = %v, want original APICallError", err)
			}
		})
	}
}

func TestREQADAPTER003_UnknownFinishReasonMapsToError(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReason("new")}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if result.FinishReason.Unified != FinishReasonError {
		t.Fatalf("finish = %q, want %q", result.FinishReason.Unified, FinishReasonError)
	}
}

func TestREQADAPTER003_UnknownRoleReturnsError(t *testing.T) {
	_, err := NewAnthropicAdapter(&fakeAnthropicModel{}).Generate(context.Background(), GenerateOptions{Messages: []Message{{Role: "system"}}})
	if err == nil {
		t.Fatal("Generate error = nil, want unknown role error")
	}
}

func TestREQADAPTER004_GeneratorFuncSatisfiesClient(t *testing.T) {
	var _ Client = GeneratorFunc(func(context.Context, GenerateOptions) (*GenerateResult, error) { return nil, nil })
}

func TestREQADAPTER_SystemMessageConversion(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{System: "system"})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	message, ok := model.lastOptions.Messages[0].(anthropic.SystemMessage)
	if !ok || message.Content != "system" {
		t.Fatalf("first message = %#v, want SystemMessage", model.lastOptions.Messages[0])
	}
}

func TestREQADAPTER_UserAndAssistantMessageConversion(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{Messages: []Message{
		{Role: "user", Content: []Content{TextContent{Text: "hello"}}},
		{Role: "assistant", Content: []Content{TextContent{Text: "hi"}}},
	}})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if _, ok := model.lastOptions.Messages[0].(anthropic.UserMessage); !ok {
		t.Fatalf("message 0 = %#v, want UserMessage", model.lastOptions.Messages[0])
	}
	if _, ok := model.lastOptions.Messages[1].(anthropic.AssistantMessage); !ok {
		t.Fatalf("message 1 = %#v, want AssistantMessage", model.lastOptions.Messages[1])
	}
}

func TestREQADAPTER_ToolUseAndToolResultConversion(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonToolCalls, Content: []anthropic.Content{
		anthropic.TextContent{Text: "use"},
		anthropic.ToolCallContent{ToolCallID: "call", ToolName: "tool", Input: []byte(`{"x":1}`)},
	}}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{Messages: []Message{
		{Role: "assistant", Content: []Content{ToolUseContent{ID: "call", Name: "tool", Input: []byte(`{"x":1}`)}}},
		{Role: "user", Content: []Content{ToolResultContent{ToolUseID: "call", Text: "ok", IsError: true}}},
	}})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	assistant := model.lastOptions.Messages[0].(anthropic.AssistantMessage)
	if tool, ok := assistant.Content[0].(anthropic.ToolCallContent); !ok || tool.ToolCallID != "call" || tool.ToolName != "tool" {
		t.Fatalf("assistant content = %#v, want ToolCallContent", assistant.Content[0])
	}
	user := model.lastOptions.Messages[1].(anthropic.UserMessage)
	if tool, ok := user.Content[0].(anthropic.ToolResultContent); !ok || tool.ToolCallID != "call" || !tool.IsError {
		t.Fatalf("user content = %#v, want ToolResultContent", user.Content[0])
	}
	if len(result.Content) != 2 || result.FinishReason.Unified != FinishReasonToolCalls {
		t.Fatalf("result = %#v", result)
	}
}

func TestREQADAPTER_ToolSchemaConversion(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{Tools: []Tool{{Name: "tool", Description: "desc", InputSchema: []byte(`{"type":"object"}`)}}})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	schema, ok := model.lastOptions.Tools[0].InputSchema.(map[string]any)
	if !ok || schema["type"] != "object" {
		t.Fatalf("schema = %#v, want decoded map", model.lastOptions.Tools[0].InputSchema)
	}
}

func TestAnthropicToolChoiceMapping(t *testing.T) {
	cases := []struct {
		name     string
		choice   ToolChoice
		wantType string
		wantName string
	}{
		{"auto", ToolChoice{Type: llm.ToolChoiceAuto}, "auto", ""},
		{"required", ToolChoice{Type: llm.ToolChoiceRequired}, "any", ""},
		{"tool", ToolChoice{Type: llm.ToolChoiceTool, ToolName: "lookup"}, "tool", "lookup"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
			_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{ToolChoice: tc.choice})
			if err != nil {
				t.Fatalf("Generate error = %v", err)
			}
			if model.lastOptions.ToolChoice == nil {
				t.Fatalf("ToolChoice = nil, want %q", tc.wantType)
			}
			if model.lastOptions.ToolChoice.Type != tc.wantType || model.lastOptions.ToolChoice.Name != tc.wantName {
				t.Fatalf("ToolChoice = %#v, want type %q name %q", model.lastOptions.ToolChoice, tc.wantType, tc.wantName)
			}
		})
	}
}

func TestAnthropicToolChoiceNoneUnsupported(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{ToolChoice: ToolChoice{Type: llm.ToolChoiceNone}})
	var ufe *llm.UnsupportedFeatureError
	if !errors.As(err, &ufe) || ufe.Feature != "tool_choice_none" {
		t.Fatalf("error = %v, want UnsupportedFeatureError(tool_choice_none)", err)
	}
}

func TestAnthropicResponseFormatUnsupportedError(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{ResponseFormat: &ResponseFormat{Type: llm.ResponseFormatJSONObject}})
	var ufe *llm.UnsupportedFeatureError
	if !errors.As(err, &ufe) || ufe.Feature != "response_format" {
		t.Fatalf("error = %v, want UnsupportedFeatureError(response_format)", err)
	}
}

func TestAnthropicUnsupportedFeatureWarnPolicy(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{
		ResponseFormat:           &ResponseFormat{Type: llm.ResponseFormatJSONObject},
		UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
	})
	if err != nil {
		t.Fatalf("Generate error = %v, want nil under warn policy", err)
	}
	if len(result.Warnings) == 0 || result.Warnings[0].Provider != "anthropic" {
		t.Fatalf("warnings = %#v, want anthropic unsupported warning", result.Warnings)
	}
}

func TestAnthropicNeutralReasoningMapsToSDKReasoning(t *testing.T) {
	budget := 4096
	cases := []struct {
		name      string
		reasoning *llm.ReasoningOptions
		want      *anthropic.ReasoningOptions
	}{
		{"nil", nil, nil},
		{"empty", &llm.ReasoningOptions{}, nil},
		{"none", &llm.ReasoningOptions{Effort: llm.ReasoningNone}, &anthropic.ReasoningOptions{Effort: anthropic.ReasoningNone}},
		{"high", &llm.ReasoningOptions{Effort: llm.ReasoningHigh}, &anthropic.ReasoningOptions{Effort: anthropic.ReasoningHigh}},
		{"xhigh", &llm.ReasoningOptions{Effort: llm.ReasoningXHigh}, &anthropic.ReasoningOptions{Effort: anthropic.ReasoningXHigh}},
		{"exact_budget", &llm.ReasoningOptions{BudgetTokens: &budget}, &anthropic.ReasoningOptions{BudgetTokens: &budget}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
			result, err := NewAnthropicAdapter(model).Generate(t.Context(), GenerateOptions{Reasoning: tc.reasoning})
			if err != nil {
				t.Fatalf("Generate error = %v", err)
			}
			if model.lastOptions.Thinking != nil {
				t.Fatalf("Thinking = %#v, want nil (adapter must not pre-compute ThinkingConfig)", model.lastOptions.Thinking)
			}
			if !reflect.DeepEqual(model.lastOptions.Reasoning, tc.want) {
				t.Fatalf("Reasoning = %#v, want %#v", model.lastOptions.Reasoning, tc.want)
			}
			if len(result.Warnings) != 0 {
				t.Fatalf("warnings = %#v, want none for supported reasoning", result.Warnings)
			}
		})
	}
}

type anthropicFetchFunc func(*http.Request) (*http.Response, error)

func (f anthropicFetchFunc) Do(req *http.Request) (*http.Response, error) { return f(req) }

type anthropicWireRequest struct {
	MaxTokens int `json:"max_tokens"`
	Thinking  *struct {
		Type         string `json:"type"`
		BudgetTokens int    `json:"budget_tokens"`
	} `json:"thinking"`
	OutputConfig *struct {
		Effort string `json:"effort"`
	} `json:"output_config"`
}

type anthropicRequestCapture struct {
	bodies [][]byte
}

func (c *anthropicRequestCapture) fetcher() anthropic.Fetcher {
	return anthropicFetchFunc(func(req *http.Request) (*http.Response, error) {
		body, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		c.bodies = append(c.bodies, body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body: io.NopCloser(strings.NewReader(
				`{"id":"msg_1","model":"test","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":3}}`,
			)),
			Request: req,
		}, nil
	})
}

func (c *anthropicRequestCapture) lastRequest(t *testing.T) anthropicWireRequest {
	t.Helper()
	if len(c.bodies) == 0 {
		t.Fatal("no Anthropic HTTP requests captured")
	}
	var wire anthropicWireRequest
	if err := json.Unmarshal(c.bodies[len(c.bodies)-1], &wire); err != nil {
		t.Fatalf("decode captured Anthropic request: %v", err)
	}
	return wire
}

func TestAnthropicAdapterReasoningUsesProviderCapabilities(t *testing.T) {
	budget := 4096
	cases := []struct {
		name             string
		modelID          string
		reasoning        *llm.ReasoningOptions
		maxTokens        int
		wantEffort       string
		wantThinkingType string
		wantBudgetTokens int
		wantMaxTokens    int
		wantCompatWarn   bool
	}{
		{
			name:             "effort and xhigh on xhigh-capable model",
			modelID:          "claude-sonnet-5-5",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningXHigh},
			wantEffort:       "xhigh",
			wantThinkingType: "adaptive",
		},
		{
			name:             "effort on adaptive model",
			modelID:          "claude-sonnet-4-6",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningHigh},
			wantEffort:       "high",
			wantThinkingType: "adaptive",
		},
		{
			name:             "xhigh rounds down to high on non-xhigh model",
			modelID:          "claude-sonnet-4-6",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningXHigh},
			wantEffort:       "high",
			wantThinkingType: "adaptive",
			wantCompatWarn:   true,
		},
		{
			// Upstream does not default anthropicOptions.effort; reasoning none
			// falling back to between_tools emits no effort unless set by caller.
			name:             "none becomes between_tools when thinking cannot be disabled",
			modelID:          "claude-sonnet-5-5",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningNone},
			wantEffort:       "",
			wantThinkingType: "between_tools",
			wantCompatWarn:   true,
		},
		{
			name:             "none becomes disabled when model can disable thinking",
			modelID:          "claude-sonnet-4-5",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningNone},
			wantEffort:       "",
			wantThinkingType: "disabled",
		},
		{
			name:             "budget model derives budget from capabilities not fixed table",
			modelID:          "claude-sonnet-4-5",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningHigh},
			wantEffort:       "",
			wantThinkingType: "enabled",
			wantBudgetTokens: 38400, // 60% of claude-sonnet-4-5's 64000 max output tokens, not hardcoded 8192
		},
		{
			name:             "exact budget passes through provider",
			modelID:          "claude-sonnet-4-5",
			reasoning:        &llm.ReasoningOptions{BudgetTokens: &budget},
			maxTokens:        8000,
			wantEffort:       "",
			wantThinkingType: "enabled",
			wantBudgetTokens: 4096,
			wantMaxTokens:    12096,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			capture := &anthropicRequestCapture{}
			provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: capture.fetcher()})
			client := NewAnthropicAdapter(provider.Model(tc.modelID))
			result, err := client.Generate(t.Context(), GenerateOptions{
				MaxTokens: tc.maxTokens,
				Reasoning: tc.reasoning,
			})
			if err != nil {
				t.Fatalf("Generate error = %v", err)
			}
			wire := capture.lastRequest(t)
			gotEffort := ""
			if wire.OutputConfig != nil {
				gotEffort = wire.OutputConfig.Effort
			}
			if gotEffort != tc.wantEffort {
				t.Fatalf("wire output_config.effort = %q, want %q (body %s)", gotEffort, tc.wantEffort, capture.bodies[0])
			}
			if tc.wantEffort == "" && wire.OutputConfig != nil {
				t.Fatalf("wire output_config present, want omitted when effort is unset (body %s)", capture.bodies[len(capture.bodies)-1])
			}
			gotType, gotBudget := "", 0
			if wire.Thinking != nil {
				gotType, gotBudget = wire.Thinking.Type, wire.Thinking.BudgetTokens
			}
			if gotType != tc.wantThinkingType || gotBudget != tc.wantBudgetTokens {
				t.Fatalf("wire thinking = (%q, budget %d), want (%q, budget %d)", gotType, gotBudget, tc.wantThinkingType, tc.wantBudgetTokens)
			}
			if tc.wantMaxTokens > 0 && wire.MaxTokens != tc.wantMaxTokens {
				t.Fatalf("wire max_tokens = %d, want %d", wire.MaxTokens, tc.wantMaxTokens)
			}
			compatWarn := false
			for _, w := range result.Warnings {
				if w.Provider == "anthropic" && w.Code == "compatibility" {
					compatWarn = true
				}
			}
			if compatWarn != tc.wantCompatWarn {
				t.Fatalf("compatibility warning present = %v, want %v (warnings = %#v)", compatWarn, tc.wantCompatWarn, result.Warnings)
			}
		})
	}
}

func TestAnthropicAdapterExplicitThinkingOverridesReasoning(t *testing.T) {
	sdkOpts, warnings, err := toAnthropicOptions(GenerateOptions{
		MaxTokens: 16000,
		Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningNone},
	})
	if err != nil {
		t.Fatalf("toAnthropicOptions error = %v", err)
	}
	if len(warnings) != 0 {
		t.Fatalf("toAnthropicOptions warnings = %#v, want none", warnings)
	}
	if sdkOpts.Thinking != nil {
		t.Fatalf("sdkOpts.Thinking = %#v, want nil so adapter never overwrites explicit thinking", sdkOpts.Thinking)
	}
	if sdkOpts.Reasoning == nil || sdkOpts.Reasoning.Effort != anthropic.ReasoningNone {
		t.Fatalf("sdkOpts.Reasoning = %#v, want Effort %q", sdkOpts.Reasoning, anthropic.ReasoningNone)
	}

	// With both set on the provider options, the provider's Thinking > Reasoning
	// precedence must hold. claude-sonnet-4-5 supports both budget thinking and
	// disabling thinking, so capability fallbacks do not rewrite either.
	capture := &anthropicRequestCapture{}
	provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: capture.fetcher()})
	model := provider.Model("claude-sonnet-4-5")

	// Control: Reasoning alone (none) disables thinking on this model.
	if _, err := model.DoGenerate(t.Context(), sdkOpts); err != nil {
		t.Fatalf("control DoGenerate error = %v", err)
	}
	if control := capture.lastRequest(t); control.Thinking == nil || control.Thinking.Type != "disabled" {
		t.Fatalf("control wire thinking = %#v, want disabled for Reasoning none alone", control.Thinking)
	}

	sdkOpts.Thinking = &anthropic.ThinkingConfig{Type: anthropic.ThinkingTypeEnabled, BudgetTokens: 2048}
	if _, err := model.DoGenerate(t.Context(), sdkOpts); err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	wire := capture.lastRequest(t)
	if wire.Thinking == nil || wire.Thinking.Type != "enabled" || wire.Thinking.BudgetTokens != 2048 {
		t.Fatalf("wire thinking = %#v, want explicit enabled thinking with budget 2048", wire.Thinking)
	}
	if wire.MaxTokens != 16000+2048 {
		t.Fatalf("wire max_tokens = %d, want %d", wire.MaxTokens, 16000+2048)
	}

	// Reverse direction: explicit disabled thinking beats high-effort budget reasoning.
	sdkOpts.Reasoning = &anthropic.ReasoningOptions{Effort: anthropic.ReasoningHigh}
	sdkOpts.Thinking = &anthropic.ThinkingConfig{Type: anthropic.ThinkingTypeDisabled}
	if _, err := model.DoGenerate(t.Context(), sdkOpts); err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if wire := capture.lastRequest(t); wire.Thinking == nil || wire.Thinking.Type != "disabled" {
		t.Fatalf("wire thinking = %#v, want explicit disabled thinking to beat Reasoning high", wire.Thinking)
	}
}

func TestAnthropicStreamPingDroppedExplicitly(t *testing.T) {
	t.Run("mapAnthropicStreamPart returns nil for StreamPing", func(t *testing.T) {
		if got := mapAnthropicStreamPart(anthropic.StreamPing{}); len(got) != 0 {
			t.Fatalf("mapAnthropicStreamPart(StreamPing) = %#v, want empty", got)
		}
	})

	t.Run("adapter Stream drops StreamPing without polluting content or finish", func(t *testing.T) {
		model := &streamableFakeAnthropicModel{parts: []anthropic.StreamPart{
			anthropic.StreamPing{},
			anthropic.StreamTextStart{},
			anthropic.StreamPing{},
			anthropic.StreamTextDelta{Text: "hello"},
			anthropic.StreamPing{},
			anthropic.StreamTextEnd{},
			anthropic.StreamPing{},
			anthropic.StreamFinish{
				FinishReason: anthropic.FinishReasonStop,
				Usage: anthropic.Usage{
					InputTokens:  anthropic.TokenUsage{Total: 5},
					OutputTokens: anthropic.TokenUsage{Total: 3},
				},
			},
		}}
		ch, err := NewAnthropicAdapter(model).Stream(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}
		var got []StreamPart
		for p := range ch {
			got = append(got, p)
		}
		want := []StreamPart{
			StreamTextStart{},
			StreamTextDelta{Text: "hello"},
			StreamTextEnd{},
			StreamFinish{
				FinishReason: FinishReason{Unified: FinishReasonStop, Raw: "stop"},
				Usage:        Usage{InputTokens: 5, OutputTokens: 3},
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("stream parts =\n%#v\nwant\n%#v", got, want)
		}
	})

	t.Run("adapter Stream drops real provider pings when model opts into IncludePings", func(t *testing.T) {
		event := func(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }
		sse := event("ping", `{"type":"ping"}`) +
			event("message_start", `{"message":{"id":"msg_1","model":"claude-sonnet-4-6","usage":{"input_tokens":5}}}`) +
			event("ping", `{"type":"ping"}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"hello"}}`) +
			event("content_block_stop", `{"index":0}`) +
			event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`) +
			event("ping", `{"type":"ping"}`) +
			event("message_stop", `{}`)

		provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{
			APIKey: "test-key",
			Fetch: anthropicFetchFunc(func(req *http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       io.NopCloser(strings.NewReader(sse)),
					Request:    req,
				}, nil
			}),
		})
		model := provider.Model("claude-sonnet-4-6", anthropic.ModelOptions{IncludePings: true})

		// Verify the underlying provider really emits StreamPing for this stream.
		rawResult, err := model.DoStream(t.Context(), anthropic.StreamOptions{})
		if err != nil {
			t.Fatalf("provider DoStream error = %v", err)
		}
		rawPings := 0
		for p := range rawResult.Parts {
			if _, ok := p.(anthropic.StreamPing); ok {
				rawPings++
			}
		}
		if rawPings != 3 {
			t.Fatalf("provider StreamPing count = %d, want 3", rawPings)
		}

		ch, err := NewAnthropicAdapter(model).Stream(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("adapter Stream error = %v", err)
		}
		var text strings.Builder
		textDeltas, finishes := 0, 0
		for p := range ch {
			switch part := p.(type) {
			case StreamMetadata, StreamTextStart, StreamTextEnd:
			case StreamTextDelta:
				textDeltas++
				text.WriteString(part.Text)
			case StreamFinish:
				finishes++
				if part.FinishReason.Unified != FinishReasonStop {
					t.Fatalf("finish reason = %q, want %q", part.FinishReason.Unified, FinishReasonStop)
				}
				if part.Usage.InputTokens != 5 || part.Usage.OutputTokens != 3 {
					t.Fatalf("finish usage = %#v, want 5/3", part.Usage)
				}
			default:
				t.Fatalf("unexpected neutral stream part: %#v", p)
			}
		}
		if textDeltas != 1 || text.String() != "hello" || finishes != 1 {
			t.Fatalf("text = %q (%d deltas), finishes = %d; want one %q delta and one finish", text.String(), textDeltas, finishes, "hello")
		}
	})
}

func TestAnthropicNeutralReasoningValidation(t *testing.T) {
	budget := 1
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop}}
	_, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningNone, BudgetTokens: &budget}})
	var ufe *llm.UnsupportedFeatureError
	if !errors.As(err, &ufe) || ufe.Feature != "reasoning_budget" {
		t.Fatalf("error = %v, want UnsupportedFeatureError(reasoning_budget)", err)
	}
}

func TestAnthropicResponseMetadata(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{
		FinishReason:    anthropic.FinishReasonStop,
		MessageMetadata: anthropic.MessageMetadata{"id": "msg_123", "model": "claude-x"},
	}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if result.Response.ID != "msg_123" || result.Response.ModelID != "claude-x" {
		t.Fatalf("response metadata = %#v", result.Response)
	}
}

func TestAnthropicWarningsPropagate(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{
		FinishReason: anthropic.FinishReasonStop,
		Warnings:     []anthropic.Warning{{Type: "x", Message: "heads up"}},
	}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if len(result.Warnings) != 1 || result.Warnings[0].Message != "heads up" || result.Warnings[0].Provider != "anthropic" {
		t.Fatalf("warnings = %#v", result.Warnings)
	}
}

func TestREQADAPTER_UsageConversion(t *testing.T) {
	model := &fakeAnthropicModel{result: &anthropic.GenerateResult{FinishReason: anthropic.FinishReasonStop, Usage: anthropic.Usage{InputTokens: anthropic.TokenUsage{Total: 7}, OutputTokens: anthropic.TokenUsage{Total: 11}}}}
	result, err := NewAnthropicAdapter(model).Generate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if result.Usage.InputTokens != 7 || result.Usage.OutputTokens != 11 {
		t.Fatalf("usage = %#v, want 7/11", result.Usage)
	}
}

func TestAnthropicModelAliasesNewVersions(t *testing.T) {
	if AnthropicModelClaudeFable52 != anthropic.ModelID("claude-fable-5-2") {
		t.Fatalf("AnthropicModelClaudeFable52 = %q", AnthropicModelClaudeFable52)
	}
	if AnthropicModelClaudeOpus56 != anthropic.ModelID("claude-opus-5-6") {
		t.Fatalf("AnthropicModelClaudeOpus56 = %q", AnthropicModelClaudeOpus56)
	}
	if AnthropicModelClaudeSonnet56 != anthropic.ModelID("claude-sonnet-5-6") {
		t.Fatalf("AnthropicModelClaudeSonnet56 = %q", AnthropicModelClaudeSonnet56)
	}
}

func TestAnthropicWarnReasoningOmitsInvalidFields(t *testing.T) {
	cases := []struct {
		name             string
		reasoning        *llm.ReasoningOptions
		wantSDKReasoning *anthropic.ReasoningOptions
		wantWarnSubstr   string
		wantThinkingType string
		wantEffort       string
	}{
		{
			name:             "negative budget omitted",
			reasoning:        &llm.ReasoningOptions{BudgetTokens: new(-10)},
			wantSDKReasoning: nil,
			wantWarnSubstr:   "budgetTokens must be non-negative",
			wantThinkingType: "",
			wantEffort:       "",
		},
		{
			name:             "unknown effort omitted",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningEffort("bogus")},
			wantSDKReasoning: nil,
			wantWarnSubstr:   `unknown reasoning effort "bogus"`,
			wantThinkingType: "",
			wantEffort:       "",
		},
		{
			name:             "high effort with zero budget keeps effort only",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningHigh, BudgetTokens: new(0)},
			wantSDKReasoning: &anthropic.ReasoningOptions{Effort: anthropic.ReasoningHigh},
			wantWarnSubstr:   "budgetTokens of 0 is omitted",
			wantThinkingType: "adaptive",
			wantEffort:       "high",
		},
		{
			name:             "none effort drops positive budget",
			reasoning:        &llm.ReasoningOptions{Effort: llm.ReasoningNone, BudgetTokens: new(4096)},
			wantSDKReasoning: &anthropic.ReasoningOptions{Effort: anthropic.ReasoningNone},
			wantWarnSubstr:   "budgetTokens cannot be positive when reasoning effort is none",
			wantThinkingType: "disabled",
			wantEffort:       "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sdkOpts, optWarnings, err := toAnthropicOptions(GenerateOptions{
				Reasoning:                tc.reasoning,
				UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
			})
			if err != nil {
				t.Fatalf("toAnthropicOptions error = %v, want nil under warn policy", err)
			}
			if !reflect.DeepEqual(sdkOpts.Reasoning, tc.wantSDKReasoning) {
				t.Fatalf("sdkOpts.Reasoning = %#v, want %#v", sdkOpts.Reasoning, tc.wantSDKReasoning)
			}
			if len(optWarnings) == 0 {
				t.Fatalf("toAnthropicOptions warnings = empty, want warning for %s", tc.name)
			}

			capture := &anthropicRequestCapture{}
			provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: capture.fetcher()})
			client := NewAnthropicAdapter(provider.Model("claude-sonnet-4-6"))
			result, err := client.Generate(t.Context(), GenerateOptions{
				Messages:                 []Message{{Role: "user", Content: []Content{TextContent{Text: "hi"}}}},
				MaxTokens:                4096,
				Reasoning:                tc.reasoning,
				UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
			})
			if err != nil {
				t.Fatalf("Generate error = %v, want no hard error under warn policy", err)
			}
			foundWarn := false
			for _, w := range result.Warnings {
				if w.Provider != "anthropic" {
					t.Fatalf("warning provider = %q, want anthropic (warnings = %#v)", w.Provider, result.Warnings)
				}
				if strings.Contains(w.Message, tc.wantWarnSubstr) {
					foundWarn = true
				}
			}
			if !foundWarn {
				t.Fatalf("warnings = %#v, want one containing %q", result.Warnings, tc.wantWarnSubstr)
			}

			rawBody := capture.bodies[len(capture.bodies)-1]
			if strings.Contains(string(rawBody), "budget_tokens") {
				t.Fatalf("wire request contains budget_tokens, want omitted: %s", rawBody)
			}
			wire := capture.lastRequest(t)
			gotThinkingType := ""
			if wire.Thinking != nil {
				gotThinkingType = wire.Thinking.Type
			}
			if gotThinkingType != tc.wantThinkingType {
				t.Fatalf("wire thinking.type = %q, want %q (body %s)", gotThinkingType, tc.wantThinkingType, rawBody)
			}
			gotEffort := ""
			if wire.OutputConfig != nil {
				gotEffort = wire.OutputConfig.Effort
			}
			if gotEffort != tc.wantEffort {
				t.Fatalf("wire output_config.effort = %q, want %q (body %s)", gotEffort, tc.wantEffort, rawBody)
			}
		})
	}
}

func anthropicSSEFetcher(sse string) anthropic.Fetcher {
	return anthropicFetchFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader(sse)),
			Request:    req,
		}, nil
	})
}

func anthropicTextSSE() string {
	event := func(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }
	return event("message_start", `{"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-6","usage":{"input_tokens":5,"output_tokens":1}}}`) +
		event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`) +
		event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}`) +
		event("content_block_stop", `{"type":"content_block_stop","index":0}`) +
		event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`) +
		event("message_stop", `{"type":"message_stop"}`)
}

func TestAnthropicAdapterStreamEmitsWarnings(t *testing.T) {
	provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: anthropicSSEFetcher(anthropicTextSSE())})
	client := NewAnthropicAdapter(provider.Model("claude-sonnet-4-6"))

	assertWarningsAndNoRaw := func(t *testing.T, parts []StreamPart, wantCode, wantSubstr string) {
		t.Helper()
		found := false
		for _, p := range parts {
			switch part := p.(type) {
			case StreamWarning:
				if part.Warning.Provider != "anthropic" {
					t.Fatalf("StreamWarning provider = %q, want anthropic", part.Warning.Provider)
				}
				if part.Warning.Code == wantCode && strings.Contains(part.Warning.Message, wantSubstr) {
					found = true
				}
			case StreamRaw:
				t.Fatalf("unexpected StreamRaw part in neutral stream: %#v (bytes %d)", part, len(part.Bytes))
			}
		}
		if !found {
			t.Fatalf("parts = %#v, want StreamWarning with code=%q and message containing %q", parts, wantCode, wantSubstr)
		}
	}

	t.Run("provider warning from StreamRaw warning event", func(t *testing.T) {
		ch, err := client.Stream(t.Context(), GenerateOptions{
			Messages:  []Message{{Role: "user", Content: []Content{TextContent{Text: "hi"}}}},
			Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningXHigh},
		})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}
		parts := drainParts(ch)
		assertWarningsAndNoRaw(t, parts, "compatibility", `reasoning "xhigh"`)

		// Also verify CollectStream aggregates provider warnings.
		ch2, err := client.Stream(t.Context(), GenerateOptions{
			Messages:  []Message{{Role: "user", Content: []Content{TextContent{Text: "hi"}}}},
			Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningXHigh},
		})
		if err != nil {
			t.Fatalf("second Stream error = %v", err)
		}
		result, err := llm.CollectStream(t.Context(), ch2)
		if err != nil {
			t.Fatalf("CollectStream error = %v", err)
		}
		found := false
		for _, w := range result.Warnings {
			if w.Code == "compatibility" && w.Provider == "anthropic" && strings.Contains(w.Message, `reasoning "xhigh"`) {
				found = true
			}
		}
		if !found {
			t.Fatalf("CollectStream warnings = %#v, want provider compatibility warning", result.Warnings)
		}
	})

	t.Run("adapter warning from toAnthropicOptions under warn policy", func(t *testing.T) {
		ch, err := client.Stream(t.Context(), GenerateOptions{
			Messages:                 []Message{{Role: "user", Content: []Content{TextContent{Text: "hi"}}}},
			Headers:                  map[string]string{"X-Custom": "1"},
			ResponseFormat:           &ResponseFormat{Type: llm.ResponseFormatJSONObject},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}
		parts := drainParts(ch)
		if len(parts) == 0 {
			t.Fatal("stream emitted no parts")
		}
		if _, ok := parts[0].(StreamWarning); !ok {
			t.Fatalf("first part = %#v, want leading adapter StreamWarning", parts[0])
		}
		assertWarningsAndNoRaw(t, parts, "unsupported_feature", "custom_headers")
		assertWarningsAndNoRaw(t, parts, "unsupported_feature", "response_format")

		ch2, err := client.Stream(t.Context(), GenerateOptions{
			Messages:                 []Message{{Role: "user", Content: []Content{TextContent{Text: "hi"}}}},
			Headers:                  map[string]string{"X-Custom": "1"},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("second Stream error = %v", err)
		}
		result, err := llm.CollectStream(t.Context(), ch2)
		if err != nil {
			t.Fatalf("CollectStream error = %v", err)
		}
		if len(result.Warnings) != 1 || result.Warnings[0].Code != "unsupported_feature" || result.Warnings[0].Provider != "anthropic" {
			t.Fatalf("CollectStream warnings = %#v, want one anthropic unsupported_feature warning", result.Warnings)
		}
	})
}

func assertToolInputJSONEqual(t *testing.T, got json.RawMessage, want string) {
	t.Helper()
	var gotVal, wantVal any
	if err := json.Unmarshal(got, &gotVal); err != nil {
		t.Fatalf("tool input %q is not valid JSON: %v", got, err)
	}
	if err := json.Unmarshal([]byte(want), &wantVal); err != nil {
		t.Fatalf("test want JSON %q invalid: %v", want, err)
	}
	if !reflect.DeepEqual(gotVal, wantVal) {
		t.Fatalf("tool input = %s, want %s", got, want)
	}
}

func TestAnthropicAdapterStreamToolCallFromRealProvider(t *testing.T) {
	event := func(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }

	t.Run("content_block start delta stop uses real ToolCallID and single End", func(t *testing.T) {
		sse := event("message_start", `{"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-6","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}`) +
			event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"weather","input":{}}}`) +
			event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`) +
			event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"SF\"}"}}`) +
			event("content_block_stop", `{"type":"content_block_stop","index":0}`) +
			event("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_2","name":"weather","input":{}}}`) +
			event("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"NYC\"}"}}`) +
			event("content_block_stop", `{"type":"content_block_stop","index":1}`) +
			event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}`) +
			event("message_stop", `{"type":"message_stop"}`)

		provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: anthropicSSEFetcher(sse)})
		client := NewAnthropicAdapter(provider.Model("claude-sonnet-4-6"))

		ch, err := client.Stream(t.Context(), GenerateOptions{Messages: []Message{{Role: "user", Content: []Content{TextContent{Text: "weather"}}}}})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}
		parts := drainParts(ch)

		endsByID := map[string][]StreamToolInputEnd{}
		startsByID := map[string]int{}
		for _, p := range parts {
			switch part := p.(type) {
			case StreamToolCallStart:
				startsByID[part.ID]++
			case StreamToolInputEnd:
				endsByID[part.ID] = append(endsByID[part.ID], part)
			}
		}
		if len(endsByID) != 2 || len(endsByID["toolu_1"]) != 1 || len(endsByID["toolu_2"]) != 1 {
			t.Fatalf("StreamToolInputEnd parts = %#v, want exactly one per real ToolCallID (toolu_1, toolu_2)", endsByID)
		}
		if startsByID["toolu_1"] != 1 || startsByID["toolu_2"] != 1 || len(startsByID) != 2 {
			t.Fatalf("StreamToolCallStart counts = %#v, want one each for toolu_1 and toolu_2", startsByID)
		}
		assertToolInputJSONEqual(t, endsByID["toolu_1"][0].Input, `{"city":"SF"}`)
		assertToolInputJSONEqual(t, endsByID["toolu_2"][0].Input, `{"city":"NYC"}`)

		ch2, err := client.Stream(t.Context(), GenerateOptions{Messages: []Message{{Role: "user", Content: []Content{TextContent{Text: "weather"}}}}})
		if err != nil {
			t.Fatalf("second Stream error = %v", err)
		}
		result, err := llm.CollectStream(t.Context(), ch2)
		if err != nil {
			t.Fatalf("CollectStream error = %v", err)
		}
		if len(result.Content) != 2 {
			t.Fatalf("collected content = %#v, want 2 ToolUseContent", result.Content)
		}
		tu1, ok := result.Content[0].(ToolUseContent)
		if !ok || tu1.ID != "toolu_1" || tu1.Name != "weather" {
			t.Fatalf("content 0 = %#v, want ToolUseContent{ID: toolu_1, Name: weather}", result.Content[0])
		}
		assertToolInputJSONEqual(t, tu1.Input, `{"city":"SF"}`)
		tu2, ok := result.Content[1].(ToolUseContent)
		if !ok || tu2.ID != "toolu_2" || tu2.Name != "weather" {
			t.Fatalf("content 1 = %#v, want ToolUseContent{ID: toolu_2, Name: weather}", result.Content[1])
		}
		assertToolInputJSONEqual(t, tu2.Input, `{"city":"NYC"}`)
		if result.FinishReason.Unified != FinishReasonToolCalls {
			t.Fatalf("finish reason = %q, want tool-calls", result.FinishReason.Unified)
		}
	})

	t.Run("message_start embedded tool_use emits single End with real ID", func(t *testing.T) {
		sse := event("message_start", `{"type":"message_start","message":{"id":"msg_2","model":"claude-sonnet-4-6","content":[{"type":"tool_use","id":"toolu_9","name":"weather","input":{"city":"SF"}}],"usage":{"input_tokens":10,"output_tokens":5}}}`) +
			event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}`) +
			event("message_stop", `{"type":"message_stop"}`)

		provider := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "test-key", Fetch: anthropicSSEFetcher(sse)})
		client := NewAnthropicAdapter(provider.Model("claude-sonnet-4-6"))

		ch, err := client.Stream(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}
		parts := drainParts(ch)
		endCount := 0
		for _, p := range parts {
			if end, ok := p.(StreamToolInputEnd); ok {
				endCount++
				if end.ID != "toolu_9" {
					t.Fatalf("StreamToolInputEnd ID = %q, want toolu_9", end.ID)
				}
				assertToolInputJSONEqual(t, end.Input, `{"city":"SF"}`)
			}
		}
		if endCount != 1 {
			t.Fatalf("StreamToolInputEnd count = %d, want 1 (parts = %#v)", endCount, parts)
		}

		ch2, err := client.Stream(t.Context(), GenerateOptions{})
		if err != nil {
			t.Fatalf("second Stream error = %v", err)
		}
		result, err := llm.CollectStream(t.Context(), ch2)
		if err != nil {
			t.Fatalf("CollectStream error = %v", err)
		}
		if len(result.Content) != 1 {
			t.Fatalf("collected content = %#v, want 1 ToolUseContent", result.Content)
		}
		tu, ok := result.Content[0].(ToolUseContent)
		if !ok || tu.ID != "toolu_9" || tu.Name != "weather" {
			t.Fatalf("content 0 = %#v, want ToolUseContent{ID: toolu_9, Name: weather}", result.Content[0])
		}
		assertToolInputJSONEqual(t, tu.Input, `{"city":"SF"}`)
	})
}

func TestAnthropicStreamMapperUsesFinalToolsetInput(t *testing.T) {
	// Mirrors anthropic content_block_stop emission for a toolset member:
	// rewritten delta carrying "action", then End{ID: blockIndex}, then StreamToolCall.
	providerParts := []anthropic.StreamPart{
		anthropic.StreamToolInputStart{ID: "0", ToolName: "screenshot"},
		anthropic.StreamToolInputDelta{ID: "0", Delta: anthropic.InputJSONDelta{PartialJSON: `{"coordinate":[1,2],"action":"left_click"}`}},
		anthropic.StreamToolInputEnd{ID: "0"},
		anthropic.StreamToolCall{ToolCallContent: anthropic.ToolCallContent{
			ToolCallID:  "toolu_ts",
			ToolName:    "screenshot",
			Input:       json.RawMessage(`{"coordinate":[1,2],"action":"left_click"}`),
			ToolsetName: "computer",
		}},
		anthropic.StreamFinish{FinishReason: anthropic.FinishReasonToolCalls},
	}

	var mapper anthropicStreamMapper
	in := make(chan StreamPart, len(providerParts))
	for _, part := range providerParts {
		for _, mapped := range mapper.mapPart(part) {
			in <- mapped
		}
	}
	close(in)

	result, err := llm.CollectStream(t.Context(), in)
	if err != nil {
		t.Fatalf("CollectStream error = %v", err)
	}
	if len(result.Content) != 1 {
		t.Fatalf("content = %#v, want one ToolUseContent", result.Content)
	}
	tu, ok := result.Content[0].(ToolUseContent)
	if !ok || tu.ID != "toolu_ts" || tu.Name != "screenshot" {
		t.Fatalf("tool use = %#v, want ID toolu_ts name screenshot", result.Content[0])
	}
	assertToolInputJSONEqual(t, tu.Input, `{"coordinate":[1,2],"action":"left_click"}`)
}

func TestFromAnthropicFinishReasonOtherAndInterrupted(t *testing.T) {
	cases := []struct {
		name string
		in   anthropic.FinishReason
		want FinishReason
	}{
		{"other", anthropic.FinishReasonOther, FinishReason{Unified: FinishReasonOther, Raw: "other"}},
		{"compaction stop reason", anthropic.FinishReasonFromStopReason("compaction"), FinishReason{Unified: FinishReasonOther, Raw: string(anthropic.FinishReasonFromStopReason("compaction"))}},
		{"interrupted", anthropic.FinishReasonInterrupted, FinishReason{Unified: FinishReasonOther, Raw: "interrupted"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := fromAnthropicFinishReason(tc.in)
			if got != tc.want {
				t.Fatalf("fromAnthropicFinishReason(%q) = %#v, want %#v", tc.in, got, tc.want)
			}
			if got.Unified == FinishReasonError {
				t.Fatalf("fromAnthropicFinishReason(%q) mapped to FinishReasonError", tc.in)
			}
		})
	}
}
