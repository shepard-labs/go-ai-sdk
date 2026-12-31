package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"testing"
	"testing/synctest"
	"time"

	"github.com/shepard-labs/go-ai-sdk/llm"
	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

type fakeOpenAICompatibleModel struct {
	modelID       string
	generateCalls int
	lastOptions   openaicompatible.GenerateOptions
	result        *openaicompatible.GenerateResult
	stream        *openaicompatible.StreamResult
	err           error
}

func (f *fakeOpenAICompatibleModel) ModelID() string {
	if f.modelID != "" {
		return f.modelID
	}
	return "fake"
}
func (f *fakeOpenAICompatibleModel) Provider() string                         { return "fake" }
func (f *fakeOpenAICompatibleModel) SupportURLs() map[string][]*regexp.Regexp { return nil }
func (f *fakeOpenAICompatibleModel) DoGenerate(ctx context.Context, opts openaicompatible.GenerateOptions) (*openaicompatible.GenerateResult, error) {
	f.generateCalls++
	f.lastOptions = opts
	return f.result, f.err
}
func (f *fakeOpenAICompatibleModel) DoStream(ctx context.Context, opts openaicompatible.StreamOptions) (*openaicompatible.StreamResult, error) {
	f.lastOptions = opts.GenerateOptions
	return f.stream, f.err
}

func intPtr(v int) *int { return &v }

func TestOpenAICompatibleSystemAndMaxTokens(t *testing.T) {
	model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
	_, err := NewOpenAICompatibleAdapter(model).Generate(context.Background(), GenerateOptions{System: "sys", MaxTokens: 64})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	sys, ok := model.lastOptions.Messages[0].(openaicompatible.SystemMessage)
	if !ok || sys.Content != "sys" {
		t.Fatalf("message 0 = %#v, want SystemMessage", model.lastOptions.Messages[0])
	}
	if model.lastOptions.MaxOutputTokens == nil || *model.lastOptions.MaxOutputTokens != 64 {
		t.Fatalf("max output tokens = %v, want 64", model.lastOptions.MaxOutputTokens)
	}
}

func TestOpenAICompatibleToolResultBecomesToolMessage(t *testing.T) {
	model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
	_, err := NewOpenAICompatibleAdapter(model).Generate(context.Background(), GenerateOptions{Messages: []Message{
		{Role: "assistant", Content: []Content{ToolUseContent{ID: "call", Name: "tool", Input: json.RawMessage(`{"x":1}`)}}},
		{Role: "user", Content: []Content{
			TextContent{Text: "here"},
			ToolResultContent{ToolUseID: "call", Text: "boom", IsError: true},
		}},
	}})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	assistant, ok := model.lastOptions.Messages[0].(openaicompatible.AssistantMessage)
	if !ok {
		t.Fatalf("message 0 = %#v, want AssistantMessage", model.lastOptions.Messages[0])
	}
	if call, ok := assistant.Content[0].(openaicompatible.ToolCallContent); !ok || call.ToolCallID != "call" {
		t.Fatalf("assistant content = %#v, want ToolCallContent", assistant.Content[0])
	}
	if _, ok := model.lastOptions.Messages[1].(openaicompatible.UserMessage); !ok {
		t.Fatalf("message 1 = %#v, want UserMessage", model.lastOptions.Messages[1])
	}
	toolMsg, ok := model.lastOptions.Messages[2].(openaicompatible.ToolMessage)
	if !ok {
		t.Fatalf("message 2 = %#v, want ToolMessage", model.lastOptions.Messages[2])
	}
	result, ok := toolMsg.Content[0].(openaicompatible.ToolResultContent)
	if !ok || result.ToolCallID != "call" || result.Output.Type != "error-text" || result.Output.Value != "boom" {
		t.Fatalf("tool result = %#v", toolMsg.Content[0])
	}
}

func TestOpenAICompatibleResultAndUsage(t *testing.T) {
	model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{
		FinishReason: openaicompatible.FinishReason{Unified: "tool-calls"},
		Content: []openaicompatible.Content{
			openaicompatible.TextContent{Text: "hi"},
			openaicompatible.ToolCallContent{ToolCallID: "id", ToolName: "t", Input: json.RawMessage(`{}`)},
		},
		Usage: openaicompatible.Usage{InputTokens: openaicompatible.TokenCounts{Total: intPtr(5)}, OutputTokens: openaicompatible.OutputTokenCounts{Total: intPtr(9)}},
	}}
	result, err := NewOpenAICompatibleAdapter(model).Generate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if result.FinishReason.Unified != FinishReasonToolCalls {
		t.Fatalf("finish = %q", result.FinishReason)
	}
	if len(result.Content) != 2 {
		t.Fatalf("content = %#v", result.Content)
	}
	if _, ok := result.Content[1].(ToolUseContent); !ok {
		t.Fatalf("content 1 = %#v, want ToolUseContent", result.Content[1])
	}
	if result.Usage.InputTokens != 5 || result.Usage.OutputTokens != 9 {
		t.Fatalf("usage = %#v, want 5/9", result.Usage)
	}
}

func TestOpenAICompatibleToolSchemaConversion(t *testing.T) {
	model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
	_, err := NewOpenAICompatibleAdapter(model).Generate(context.Background(), GenerateOptions{Tools: []Tool{{Name: "t", Description: "d", InputSchema: json.RawMessage(`{"type":"object"}`)}}})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	tool := model.lastOptions.Tools[0]
	if tool.Name != "t" || tool.Type != "function" {
		t.Fatalf("tool = %#v", tool)
	}
	schema, ok := tool.InputSchema.(map[string]any)
	if !ok || schema["type"] != "object" {
		t.Fatalf("schema = %#v", tool.InputSchema)
	}
}

func TestOpenAICompatibleUnknownRoleErrors(t *testing.T) {
	_, err := NewOpenAICompatibleAdapter(&fakeOpenAICompatibleModel{}).Generate(context.Background(), GenerateOptions{Messages: []Message{{Role: "system"}}})
	if err == nil {
		t.Fatal("Generate error = nil, want unknown role error")
	}
}

func TestOpenAICompatibleNewFieldsWiring(t *testing.T) {
	ts := time.Now()
	model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{
		FinishReason: openaicompatible.FinishReason{Unified: "stop"},
		Warnings:     []openaicompatible.Warning{{Type: "x", Message: "warn"}},
		Response:     openaicompatible.ResponseMetadata{ID: "resp_1", ModelID: "m1", Timestamp: &ts, Headers: http.Header{"X-Req": []string{"abc"}}},
	}}
	schema := json.RawMessage(`{"type":"object"}`)
	result, err := NewOpenAICompatibleAdapter(model).Generate(context.Background(), GenerateOptions{
		ToolChoice:      ToolChoice{Type: llm.ToolChoiceRequired},
		ResponseFormat:  &ResponseFormat{Type: llm.ResponseFormatJSONSchema, Name: "out", JSONSchema: schema},
		ProviderOptions: llm.ProviderOptions{"openaicompatible": {"k": "v"}},
		Headers:         map[string]string{"X-Test": "1"},
	})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if model.lastOptions.ToolChoice == nil || model.lastOptions.ToolChoice.Type != "required" {
		t.Fatalf("tool choice = %#v", model.lastOptions.ToolChoice)
	}
	if model.lastOptions.ResponseFormat == nil || model.lastOptions.ResponseFormat.Type != "json" || model.lastOptions.ResponseFormat.Name != "out" {
		t.Fatalf("response format = %#v", model.lastOptions.ResponseFormat)
	}
	if model.lastOptions.ResponseFormat.Schema == nil {
		t.Fatalf("response format schema not forwarded")
	}
	if model.lastOptions.ProviderOptions["openaicompatible"]["k"] != "v" {
		t.Fatalf("provider options = %#v", model.lastOptions.ProviderOptions)
	}
	if model.lastOptions.Headers.Get("X-Test") != "1" {
		t.Fatalf("headers = %#v", model.lastOptions.Headers)
	}
	if result.Response.ID != "resp_1" || result.Response.ModelID != "m1" || result.Response.Headers["X-Req"] != "abc" {
		t.Fatalf("response metadata = %#v", result.Response)
	}
	if len(result.Warnings) == 0 || result.Warnings[len(result.Warnings)-1].Message != "warn" {
		t.Fatalf("warnings = %#v", result.Warnings)
	}
}

func TestNewOpenAICompatibleClientRequiresBaseURL(t *testing.T) {
	_, err := NewOpenAICompatibleClient(OpenAICompatibleSettings{Name: "x"}, "model")
	if err == nil {
		t.Fatal("expected error for missing BaseURL")
	}
}

func TestOpenAICompatibleCapabilitiesReportsReasoning(t *testing.T) {
	adapter := NewOpenAICompatibleAdapter(&fakeOpenAICompatibleModel{modelID: "qwen-3"}).(*OpenAICompatibleAdapter)
	if !adapter.Capabilities().Reasoning {
		t.Fatal("Capabilities().Reasoning = false, want true")
	}
	if !adapter.CapabilitiesForModel("deepseek-r1").Reasoning {
		t.Fatal("CapabilitiesForModel().Reasoning = false, want true")
	}
}

func TestOpenAICompatibleNeutralReasoningForwarding(t *testing.T) {
	cases := []struct {
		name   string
		effort llm.ReasoningEffort
		want   openaicompatible.ReasoningEffort
	}{
		{"none", llm.ReasoningNone, openaicompatible.ReasoningNone},
		{"minimal", llm.ReasoningMinimal, openaicompatible.ReasoningMinimal},
		{"low", llm.ReasoningLow, openaicompatible.ReasoningLow},
		{"medium", llm.ReasoningMedium, openaicompatible.ReasoningMedium},
		{"high", llm.ReasoningHigh, openaicompatible.ReasoningHigh},
		{"xhigh", llm.ReasoningXHigh, openaicompatible.ReasoningXHigh},
		{"max", llm.ReasoningEffort(openaicompatible.ReasoningMax), openaicompatible.ReasoningMax},
		{"provider-default", llm.ReasoningEffort(openaicompatible.ReasoningProviderDefault), openaicompatible.ReasoningProviderDefault},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
			res, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
				Reasoning: &llm.ReasoningOptions{Effort: tc.effort},
			})
			if err != nil {
				t.Fatalf("Generate error = %v", err)
			}
			if model.lastOptions.Reasoning != tc.want {
				t.Fatalf("Reasoning = %q, want %q", model.lastOptions.Reasoning, tc.want)
			}
			if len(res.Warnings) != 0 {
				t.Fatalf("warnings = %#v, want none", res.Warnings)
			}
		})
	}
}

func TestOpenAICompatibleNeutralReasoningBudgetPolicy(t *testing.T) {
	t.Run("positive budget errors under default policy", func(t *testing.T) {
		model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
		_, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
			Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningMedium, BudgetTokens: new(512)},
		})
		ufe, ok := errors.AsType[*llm.UnsupportedFeatureError](err)
		if !ok || ufe.Provider != "openaicompatible" || ufe.Feature != "reasoning_budget" {
			t.Fatalf("error = %v, want UnsupportedFeatureError(openaicompatible, reasoning_budget)", err)
		}
	})

	t.Run("positive budget warns under warn policy and still forwards effort", func(t *testing.T) {
		model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
		res, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
			Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningMedium, BudgetTokens: new(512)},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("Generate error = %v", err)
		}
		if model.lastOptions.Reasoning != openaicompatible.ReasoningMedium {
			t.Fatalf("Reasoning = %q, want medium", model.lastOptions.Reasoning)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Code != "reasoning_budget_unsupported" || res.Warnings[0].Provider != "openaicompatible" {
			t.Fatalf("warnings = %#v, want 1 reasoning_budget_unsupported warning", res.Warnings)
		}
	})

	t.Run("none with positive budget emits single warning under warn policy", func(t *testing.T) {
		model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
		res, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
			Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningNone, BudgetTokens: new(256)},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("Generate error = %v", err)
		}
		if model.lastOptions.Reasoning != openaicompatible.ReasoningNone {
			t.Fatalf("Reasoning = %q, want none", model.lastOptions.Reasoning)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Provider != "openaicompatible" {
			t.Fatalf("warnings = %#v, want exactly 1 warning", res.Warnings)
		}
	})

	t.Run("unknown effort errors by default and warns without forwarding under warn policy", func(t *testing.T) {
		model := &fakeOpenAICompatibleModel{result: &openaicompatible.GenerateResult{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}}
		_, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
			Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningEffort("turbo")},
		})
		if ufe, ok := errors.AsType[*llm.UnsupportedFeatureError](err); !ok || ufe.Feature != "reasoning_effort" {
			t.Fatalf("error = %v, want UnsupportedFeatureError(reasoning_effort)", err)
		}

		res, err := NewOpenAICompatibleAdapter(model).Generate(t.Context(), GenerateOptions{
			Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningEffort("turbo")},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("Generate error = %v", err)
		}
		if model.lastOptions.Reasoning != "" {
			t.Fatalf("Reasoning = %q, want empty for unknown effort", model.lastOptions.Reasoning)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Code != "unsupported_feature" {
			t.Fatalf("warnings = %#v, want unsupported_feature warning", res.Warnings)
		}
	})
}

func TestOpenAICompatibleStreamForwardsReasoningAndPreflightWarnings(t *testing.T) {
	upstream := make(chan openaicompatible.StreamPart, 2)
	upstream <- openaicompatible.StreamTextDelta{ID: "t1", Text: "hello"}
	upstream <- openaicompatible.StreamFinish{FinishReason: openaicompatible.FinishReason{Unified: "stop"}}
	close(upstream)

	model := &fakeOpenAICompatibleModel{
		stream: &openaicompatible.StreamResult{Stream: upstream, Parts: upstream},
	}
	ch, err := NewOpenAICompatibleAdapter(model).Stream(t.Context(), GenerateOptions{
		Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningXHigh, BudgetTokens: new(1024)},
		UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
	})
	if err != nil {
		t.Fatalf("Stream error = %v", err)
	}
	if model.lastOptions.Reasoning != openaicompatible.ReasoningXHigh {
		t.Fatalf("DoStream Reasoning = %q, want xhigh", model.lastOptions.Reasoning)
	}
	var got []StreamPart
	for part := range ch {
		got = append(got, part)
	}
	if len(got) != 3 {
		t.Fatalf("stream parts = %#v, want 3 parts (warning, text delta, finish)", got)
	}
	warnPart, ok := got[0].(StreamWarning)
	if !ok || warnPart.Warning.Code != "reasoning_budget_unsupported" || warnPart.Warning.Provider != "openaicompatible" {
		t.Fatalf("part[0] = %#v, want StreamWarning(reasoning_budget_unsupported)", got[0])
	}
	if delta, ok := got[1].(StreamTextDelta); !ok || delta.Text != "hello" {
		t.Fatalf("part[1] = %#v, want StreamTextDelta(hello)", got[1])
	}
	if _, ok := got[2].(StreamFinish); !ok {
		t.Fatalf("part[2] = %#v, want StreamFinish", got[2])
	}
}

func TestOpenAICompatibleStreamContextCancellation(t *testing.T) {
	t.Run("pre-flight warnings with already-canceled ctx emits StreamError and closes out", func(t *testing.T) {
		upstream := make(chan openaicompatible.StreamPart)
		model := &fakeOpenAICompatibleModel{
			stream: &openaicompatible.StreamResult{Stream: upstream, Parts: upstream},
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		ch, err := NewOpenAICompatibleAdapter(model).Stream(ctx, GenerateOptions{
			Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningXHigh, BudgetTokens: new(1024)},
			UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		})
		if err != nil {
			t.Fatalf("Stream error = %v", err)
		}

		var got []StreamPart
		for part := range ch {
			got = append(got, part)
		}
		if len(got) == 0 {
			t.Fatal("received 0 parts, want StreamError(context.Canceled)")
		}
		last, ok := got[len(got)-1].(StreamError)
		if !ok || !errors.Is(last.Err, context.Canceled) {
			t.Fatalf("parts = %#v, want last part StreamError(context.Canceled)", got)
		}
	})

	t.Run("pre-flight warnings with canceled ctx without consumer reading does not deadlock or leak", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			upstream := make(chan openaicompatible.StreamPart)
			model := &fakeOpenAICompatibleModel{
				stream: &openaicompatible.StreamResult{Stream: upstream, Parts: upstream},
			}
			ctx, cancel := context.WithCancel(t.Context())

			_, err := NewOpenAICompatibleAdapter(model).Stream(ctx, GenerateOptions{
				Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningXHigh, BudgetTokens: new(1024)},
				UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
			})
			if err != nil {
				t.Fatalf("Stream error = %v", err)
			}
			// Wait for the adapter goroutine to fill the 1-slot buffer with the pre-flight warning and block.
			synctest.Wait()
			// Cancel without ever reading from the returned channel.
			cancel()
			// synctest.Test fails if the adapter goroutine deadlocks or leaks on return.
			synctest.Wait()
		})
	})

	t.Run("multi-part mapping with canceled ctx without consumer reading does not deadlock or leak", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			upstream := make(chan openaicompatible.StreamPart, 1)
			upstream <- openaicompatible.StreamStart{
				Warnings: []openaicompatible.Warning{
					{Type: "w1", Message: "first"},
					{Type: "w2", Message: "second"},
				},
			}
			model := &fakeOpenAICompatibleModel{
				stream: &openaicompatible.StreamResult{Stream: upstream, Parts: upstream},
			}
			ctx, cancel := context.WithCancel(t.Context())

			_, err := NewOpenAICompatibleAdapter(model).Stream(ctx, GenerateOptions{})
			if err != nil {
				t.Fatalf("Stream error = %v", err)
			}
			// Wait until the goroutine sends the first mapped warning into the 1-slot buffer and blocks on the second.
			synctest.Wait()
			cancel()
			// synctest.Test fails if the adapter goroutine deadlocks or leaks on return.
			synctest.Wait()
		})
	})
}
