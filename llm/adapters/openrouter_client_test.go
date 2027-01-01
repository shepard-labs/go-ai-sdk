package adapters

import (
	"context"
	"reflect"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/llm"
	openrouter "github.com/shepard-labs/go-ai-sdk/openrouter"
)

func TestOpenRouterAdapterStreamDeduplicatesToolCallAfterInputEnd(t *testing.T) {
	model := &streamableFakeOpenRouterModel{parts: []openrouter.StreamPart{
		openrouter.StreamStart{Warnings: []openrouter.Warning{{Type: "unsupported", Message: "ignored option"}}},
		openrouter.StreamToolInputStart{ID: "call_1", ToolName: "lookup"},
		openrouter.StreamToolInputDelta{ID: "call_1", Delta: `{"q":"go"}`},
		openrouter.StreamToolInputEnd{ID: "call_1"},
		openrouter.StreamToolCall{ToolCallContent: openrouter.ToolCallContent{
			ToolCallID: "call_1",
			ToolName:   "lookup",
			Input:      map[string]any{"q": "go"},
		}},
		openrouter.StreamFinish{
			FinishReason: openrouter.FinishReasonError,
			Usage:        openrouter.Usage{InputTokens: 2, OutputTokens: 3, TotalTokens: 5},
		},
	}}

	ch, err := NewOpenRouterAdapter(model).Stream(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Stream error = %v", err)
	}
	res, err := llm.CollectStream(context.Background(), ch)
	if err != nil {
		t.Fatalf("CollectStream error = %v", err)
	}
	if len(res.Warnings) != 1 || res.Warnings[0].Message != "ignored option" {
		t.Fatalf("warnings = %#v", res.Warnings)
	}
	wantContent := []Content{
		ToolUseContent{ID: "call_1", Name: "lookup", Input: []byte(`{"q":"go"}`)},
	}
	if !reflect.DeepEqual(res.Content, wantContent) {
		t.Fatalf("content = %#v, want %#v", res.Content, wantContent)
	}
	if res.FinishReason.Unified != FinishReasonError || res.FinishReason.Raw != "error" {
		t.Fatalf("finishReason = %+v, want error", res.FinishReason)
	}
}

func TestOpenRouterAdapterStreamStopsOnErrorWithoutDeadlock(t *testing.T) {
	streamErr := &openrouter.APICallError{StatusCode: 500, Message: "boom"}
	model := &streamableFakeOpenRouterModel{parts: []openrouter.StreamPart{
		openrouter.StreamTextStart{ID: "t1"},
		openrouter.StreamTextDelta{ID: "t1", Delta: "partial"},
		openrouter.StreamError{Err: streamErr},
		// Trailing parts emitted by openrouter after StreamError must not deadlock
		// or violate the single-terminal-part contract.
		openrouter.StreamTextEnd{ID: "t1"},
		openrouter.StreamFinish{FinishReason: openrouter.FinishReasonError},
	}}

	ch, err := NewOpenRouterAdapter(model).Stream(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatalf("Stream error = %v", err)
	}
	res, err := llm.CollectStream(context.Background(), ch)
	if err == nil || err.Error() != streamErr.Error() {
		t.Fatalf("CollectStream err = %v, want %v", err, streamErr)
	}
	if res == nil || len(res.Content) != 1 {
		t.Fatalf("partial content = %#v, want partial text", res)
	}
	// Channel must close promptly after StreamError (no trailing StreamFinish).
	for extra := range ch {
		t.Fatalf("unexpected trailing stream part after StreamError: %#v", extra)
	}
}

func TestOpenRouterAdapterForwardsReasoningAndToolStrict(t *testing.T) {
	model := &fakeOpenRouterModel{result: &openrouter.GenerateResult{
		FinishReason: openrouter.FinishReasonStop,
	}}
	strict := true
	_, err := NewOpenRouterAdapter(model).Generate(context.Background(), GenerateOptions{
		Reasoning: &llm.ReasoningOptions{Effort: llm.ReasoningHigh},
		Tools: []Tool{{
			Name:        "search",
			Description: "Search",
			InputSchema: []byte(`{"type":"object"}`),
			Strict:      &strict,
		}},
	})
	if err != nil {
		t.Fatalf("Generate error = %v", err)
	}
	if model.lastOptions.Reasoning != openrouter.ReasoningEffortHigh {
		t.Fatalf("Reasoning = %q, want %q", model.lastOptions.Reasoning, openrouter.ReasoningEffortHigh)
	}
	if len(model.lastOptions.Tools) != 1 || model.lastOptions.Tools[0].Strict == nil || !*model.lastOptions.Tools[0].Strict {
		t.Fatalf("Tools = %#v, want Strict=true", model.lastOptions.Tools)
	}

	budget := 512
	res, err := NewOpenRouterAdapter(model).Generate(context.Background(), GenerateOptions{
		UnsupportedFeaturePolicy: llm.UnsupportedFeaturePolicyWarn,
		Reasoning:                &llm.ReasoningOptions{Effort: llm.ReasoningMedium, BudgetTokens: &budget},
	})
	if err != nil {
		t.Fatalf("Generate with warn policy error = %v", err)
	}
	if len(res.Warnings) == 0 || res.Warnings[0].Code != "reasoning_budget_unsupported" {
		t.Fatalf("warnings = %#v, want reasoning_budget_unsupported", res.Warnings)
	}
}
