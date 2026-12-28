package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
)

// runResponsesStreamSSE drives a list of raw SSE event JSON bodies
// through processResponsesEvent with the given per-stream store value
// and returns the resulting StreamParts in order.
func runResponsesStreamSSE(t *testing.T, m *openaiResponsesModel, store *bool, events []string) []StreamPart {
	t.Helper()
	parts := make(chan StreamPart, 128)
	sresp := &StreamResponse{}
	state := newResponsesStreamState()
	state.store = store
	for _, raw := range events {
		var ev responsesStreamEvent
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		m.processResponsesEvent(parts, sresp, state, ev)
	}
	close(parts)
	var out []StreamPart
	for p := range parts {
		out = append(out, p)
	}
	return out
}

// TestResponsesSummaryPartDoneConcludesImmediatelyStoreTrue verifies
// that with store=true, a reasoning_summary_part.done event emits a
// StreamReasoningEnd for that part.
func TestResponsesSummaryPartDoneConcludesImmediatelyStoreTrue(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-4o"}
	events := []string{
		`{"type":"response.output_item.added","item":{"type":"reasoning","id":"r1"}}`,
		`{"type":"response.reasoning_summary_text.delta","item_id":"r1","summary_index":0,"delta":"hmm"}`,
		`{"type":"response.reasoning_summary_part.done","item_id":"r1","summary_index":0}`,
	}
	parts := runResponsesStreamSSE(t, m, boolPtr(true), events)
	endCount := 0
	for _, p := range parts {
		if e, ok := p.(StreamReasoningEnd); ok && e.ID == "r1" {
			endCount++
		}
	}
	if endCount != 1 {
		t.Errorf("expected 1 StreamReasoningEnd, got %d", endCount)
	}
}

// TestResponsesSummaryPartDoneDeferredStoreFalse verifies that with
// store=false, the done event sets can-conclude (does not emit End).
// End is emitted when the next summary part starts (or on item done).
func TestResponsesSummaryPartDoneDeferredStoreFalse(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-4o"}
	events := []string{
		`{"type":"response.output_item.added","item":{"type":"reasoning","id":"r1"}}`,
		`{"type":"response.reasoning_summary_text.delta","item_id":"r1","summary_index":0,"delta":"thinking"}`,
		`{"type":"response.reasoning_summary_part.done","item_id":"r1","summary_index":0}`,
		`{"type":"response.reasoning_summary_part.added","summary_index":1,"item_id":"r1"}`,
	}
	parts := runResponsesStreamSSE(t, m, boolPtr(false), events)
	found := false
	for _, p := range parts {
		if e, ok := p.(StreamReasoningEnd); ok && e.ID == "r1" {
			found = true
		}
	}
	if !found {
		t.Errorf("expected deferred StreamReasoningEnd after part 1 added, got: %v", parts)
	}
}

// TestResponsesSummaryPartAddedConcludesAllCanConclude verifies that
// concludeCanConcludeReasoning flushes outstanding can-conclude parts.
func TestResponsesSummaryPartAddedConcludesAllCanConclude(t *testing.T) {
	state := newResponsesStreamState()
	parts := make(chan StreamPart, 64)
	concludeCanConcludeReasoning(parts, state) // no-op
	state.reasoning["r1"] = &responsesReasonAccum{id: "r1", canConclude: true}
	state.reasoning["r2"] = &responsesReasonAccum{id: "r2", canConclude: true}
	concludeCanConcludeReasoning(parts, state)
	close(parts)
	ended := map[string]bool{}
	for p := range parts {
		if e, ok := p.(StreamReasoningEnd); ok {
			ended[e.ID] = true
		}
	}
	if !ended["r1"] || !ended["r2"] {
		t.Errorf("expected both r1 and r2 to be ended, got: %v", ended)
	}
}

// TestResponsesItemDoneConcludesReasoning verifies that the
// output_item.done for a reasoning item emits a StreamReasoningEnd.
func TestResponsesItemDoneConcludesReasoning(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-4o"}
	events := []string{
		`{"type":"response.output_item.added","item":{"type":"reasoning","id":"r1"}}`,
		`{"type":"response.output_item.done","item":{"type":"reasoning","id":"r1"}}`,
	}
	parts := runResponsesStreamSSE(t, m, boolPtr(true), events)
	found := false
	for _, p := range parts {
		if e, ok := p.(StreamReasoningEnd); ok && e.ID == "r1" {
			found = true
		}
	}
	if !found {
		t.Errorf("expected StreamReasoningEnd on output_item.done, got: %v", parts)
	}
}

// TestResponsesDoStreamCapturesStore verifies that DoStream does not store
// per-call state on the shared model (m.store stays nil) and passes Store
// per stream through opts.
func TestResponsesDoStreamCapturesStore(t *testing.T) {
	sseBody := "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\ndata: [DONE]\n\n"
	f := &recordingFetcher{responses: []*http.Response{
		response(200, sseBody),
		response(200, sseBody),
	}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	m := p.Responses("gpt-4o").(*openaiResponsesModel)
	if m.store != nil {
		t.Fatalf("store should be nil on model before DoStream, got: %v", *m.store)
	}
	storeFalse := false
	res, err := m.DoStream(context.Background(), ResponsesStreamOptions{
		ResponsesGenerateOptions: ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Store:    &storeFalse,
		},
	})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	for range res.Stream {
	}
	if m.store != nil {
		t.Errorf("DoStream must not mutate model.store (shared race): %v", *m.store)
	}
}
