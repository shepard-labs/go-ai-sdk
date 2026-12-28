package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
)

// collectStreamParts drains a channel of StreamPart into a slice.
func collectStreamParts(ch <-chan StreamPart) []StreamPart {
	var out []StreamPart
	for p := range ch {
		out = append(out, p)
	}
	return out
}

// runReviewResponsesSSE runs a full runResponsesStream over sseBody and
// returns the emitted StreamParts.
func runReviewResponsesSSE(t *testing.T, opts ResponsesStreamOptions, sseBody string) []StreamPart {
	t.Helper()
	m := &openaiResponsesModel{modelID: "gpt-5"}
	parts := make(chan StreamPart, 512)
	go m.runResponsesStream(context.Background(), makeStreamResp(sseBody), parts, &StreamResponse{}, nil, opts)
	return collectStreamParts(parts)
}

// drainChanNonBlocking collects buffered items currently in ch without blocking.
func drainChanNonBlocking(ch chan StreamPart) []StreamPart {
	var out []StreamPart
	for {
		select {
		case p := <-ch:
			out = append(out, p)
		default:
			return out
		}
	}
}

func sseLines(events ...string) string {
	var b strings.Builder
	for _, e := range events {
		b.WriteString("data: ")
		b.WriteString(e)
		b.WriteString("\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

func countStreamParts[T StreamPart](parts []StreamPart) []T {
	var out []T
	for _, p := range parts {
		if v, ok := p.(T); ok {
			out = append(out, v)
		}
	}
	return out
}

// 1. Lifecycle events are no-ops and never latch StreamError.
func TestResponsesStreamLifecycleEventsAreNoOp(t *testing.T) {
	lifecycle := []string{
		"response.in_progress",
		"response.queued",
		"response.content_part.added",
		"response.content_part.done",
		"response.output_text.done",
		"response.reasoning_summary_text.done",
		"response.function_call_arguments.done",
		"response.custom_tool_call_input.done",
		"response.web_search_call.in_progress",
		"response.web_search_call.searching",
		"response.web_search_call.completed",
		"response.file_search_call.in_progress",
		"response.file_search_call.searching",
		"response.file_search_call.completed",
		"response.code_interpreter_call.in_progress",
		"response.code_interpreter_call.interpreting",
		"response.code_interpreter_call.completed",
		"response.image_generation_call.in_progress",
		"response.image_generation_call.generating",
		"response.image_generation_call.completed",
		"response.mcp_call.in_progress",
		"response.mcp_call.completed",
		"response.mcp_call.failed",
		"response.mcp_call_arguments.delta",
		"response.mcp_call_arguments.done",
		"response.mcp_list_tools.in_progress",
		"response.mcp_list_tools.completed",
		"response.mcp_list_tools.failed",
		"response.shell_call.in_progress",
		"response.shell_call.completed",
		"response.apply_patch_call.in_progress",
		"response.apply_patch_call.completed",
		"response.tool_search_call.in_progress",
		"response.tool_search_call.completed",
	}
	events := []string{
		`{"type":"response.created","response":{"id":"r1","model":"gpt-5"}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1"}}`,
		`{"type":"response.output_text.delta","item_id":"m1","delta":"hello"}`,
	}
	for _, typ := range lifecycle {
		events = append(events, `{"type":"`+typ+`","output_index":0,"item_id":"m1","delta":"ignored"}`)
	}
	events = append(events,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1"}}`,
		`{"type":"response.completed","response":{"id":"r1","status":"completed","output":[]}}`,
	)
	parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(events...))
	if errs := countStreamParts[StreamError](parts); len(errs) != 0 {
		t.Fatalf("lifecycle events produced StreamError parts: %+v", errs)
	}
	finishes := countStreamParts[StreamFinish](parts)
	if len(finishes) != 1 || finishes[0].FinishReason.Unified != "stop" {
		t.Fatalf("StreamFinish = %+v, want 1 stop finish", finishes)
	}
}

func TestResponsesStreamCodeInterpreterCodeDoneClosesInput(t *testing.T) {
	events := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"code_interpreter_call","id":"ci_1","container_id":"cnt_1"}}`,
		`{"type":"response.code_interpreter_call_code.delta","output_index":0,"item_id":"ci_1","delta":"print("}`,
		`{"type":"response.code_interpreter_call_code.done","output_index":0,"item_id":"ci_1","code":"print(1)"}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"code_interpreter_call","id":"ci_1","code":"print(1)"}}`,
		`{"type":"response.completed","response":{"id":"r1","status":"completed"}}`,
	}
	parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(events...))
	calls := countStreamParts[StreamToolCall](parts)
	if len(calls) != 1 {
		t.Fatalf("expected exactly 1 StreamToolCall (no duplicate from output_item.done), got %d: %+v", len(calls), calls)
	}
	tc := calls[0].ToolCallContent
	if tc.ToolName != "code_interpreter" || !tc.ProviderExecuted {
		t.Errorf("ToolName=%q ProviderExecuted=%v, want code_interpreter providerExecuted", tc.ToolName, tc.ProviderExecuted)
	}
	var in map[string]any
	if err := json.Unmarshal(tc.Input, &in); err != nil {
		t.Fatalf("CI tool input is not valid JSON: %v (%s)", err, tc.Input)
	}
	if in["code"] != "print(1)" || in["containerId"] != "cnt_1" {
		t.Errorf("CI input map = %#v, want code/containerId", in)
	}
	ends := countStreamParts[StreamToolInputEnd](parts)
	if len(ends) != 1 {
		t.Errorf("expected exactly 1 StreamToolInputEnd, got %d", len(ends))
	}
}

// 2. Concurrent DoStream on the same model with different Store values is race-free
// and each stream observes its own store setting.
type concurrentSSEFetcher struct {
	sseFn func(storeFalse bool) string
}

func (f *concurrentSSEFetcher) Do(req *http.Request) (*http.Response, error) {
	raw, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		return nil, fmt.Errorf("fetcher decode body failed (%q): %w", string(raw), err)
	}
	storeBool, _ := body["store"].(bool)
	storeFalse := !storeBool
	resp := response(200, f.sseFn(storeFalse))
	resp.Header.Set("Content-Type", "text/event-stream")
	return resp, nil
}

func TestResponsesConcurrentDoStreamStoreRace(t *testing.T) {
	const n = 24
	fetcher := &concurrentSSEFetcher{sseFn: func(storeFalse bool) string {
		itemID := "r_true"
		if storeFalse {
			itemID = "r_false"
		}
		return sseLines(
			fmt.Sprintf(`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":%q}}`, itemID),
			fmt.Sprintf(`{"type":"response.reasoning_summary_part.done","item_id":%q,"summary_index":0}`, itemID),
			fmt.Sprintf(`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":%q}}`, itemID),
			`{"type":"response.completed","response":{"id":"r","status":"completed"}}`,
		)
	}}
	p := newOpenAIForTest(fetcher, "https://example.test/v1")
	m := p.Responses("gpt-5").(*openaiResponsesModel)

	var wg sync.WaitGroup
	errCh := make(chan error, n)
	for i := 0; i < n; i++ {
		wg.Go(func() {
			storeFalseVal := i%2 == 0
			res, err := m.DoStream(context.Background(), ResponsesStreamOptions{
				ResponsesGenerateOptions: ResponsesGenerateOptions{
					Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
					Store:    boolPtr(!storeFalseVal),
				},
			})
			if err != nil {
				errCh <- fmt.Errorf("DoStream error: %w", err)
				return
			}
			wantStoreFalse := storeFalseVal
			var ends []StreamReasoningEnd
			for part := range res.Stream {
				switch v := part.(type) {
				case StreamReasoningEnd:
					ends = append(ends, v)
				case StreamError:
					errCh <- fmt.Errorf("unexpected StreamError: %v", v.Err)
					return
				}
			}
			if len(ends) != 1 {
				errCh <- fmt.Errorf("expected 1 StreamReasoningEnd, got %d: %+v", len(ends), ends)
				return
			}
			om, _ := ends[0].ProviderMetadata["openai"].(map[string]any)
			if wantStoreFalse {
				if om["itemId"] != "r_false" {
					errCh <- fmt.Errorf("store=false stream observed wrong item metadata: %#v", om)
					return
				}
			} else {
				if om["itemId"] != "r_true" {
					errCh <- fmt.Errorf("store=true stream observed wrong item metadata: %#v", om)
					return
				}
			}
			errCh <- nil
		})
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatal(err)
		}
	}
	if m.store != nil {
		t.Errorf("m.store must not be written by DoStream: %v", *m.store)
	}
}

func TestResponsesConcurrentDoStreamDistinctStoreBehavior(t *testing.T) {
	// store=false defers reasoning end to output_item.done so reasoningEncryptedContent
	// from output_item.done is attached; store=true concludes at summary_part.done.
	fetcher := &concurrentSSEFetcher{sseFn: func(storeFalse bool) string {
		if storeFalse {
			return sseLines(
				`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"r_false"}}`,
				`{"type":"response.reasoning_summary_part.done","item_id":"r_false","summary_index":0}`,
				`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"r_false","encrypted_content":"ENC_FALSE"}}`,
				`{"type":"response.completed","response":{"status":"completed"}}`,
			)
		}
		return sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"r_true"}}`,
			`{"type":"response.reasoning_summary_part.done","item_id":"r_true","summary_index":0}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"r_true","encrypted_content":"ENC_TRUE"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		)
	}}
	p := newOpenAIForTest(fetcher, "https://example.test/v1")
	m := p.Responses("gpt-5").(*openaiResponsesModel)

	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Go(func() {
			storeFalseVal := i%2 == 0
			res, err := m.DoStream(context.Background(), ResponsesStreamOptions{
				ResponsesGenerateOptions: ResponsesGenerateOptions{Store: boolPtr(!storeFalseVal)},
			})
			if err != nil {
				t.Error(err)
				return
			}
			parts := collectStreamParts(res.Stream)
			ends := countStreamParts[StreamReasoningEnd](parts)
			if len(ends) != 1 {
				t.Errorf("expected exactly 1 StreamReasoningEnd, got %d", len(ends))
				return
			}
			om, _ := ends[0].ProviderMetadata["openai"].(map[string]any)
			enc, _ := om["reasoningEncryptedContent"].(string)
			if !storeFalseVal && enc != "" {
				t.Errorf("store=true should conclude at summary_part.done without deferred encrypted content, got %q", enc)
			}
			if storeFalseVal && enc != "ENC_FALSE" {
				t.Errorf("store=false should attach encrypted content from output_item.done, got %q (item=%v)", enc, om["itemId"])
			}
		})
	}
	wg.Wait()
}

// SSE transport error must emit StreamError and return immediately without
// closing accumulators into fake tool calls or emitting StreamFinish.
type failingStreamBody struct {
	r *strings.Reader
}

func (b *failingStreamBody) Read(p []byte) (int, error) {
	n, err := b.r.Read(p)
	if err == io.EOF {
		return n, errors.New("simulated SSE transport failure")
	}
	return n, err
}

func (b *failingStreamBody) Close() error { return nil }

func TestResponsesStreamTransportErrorNoFakeToolCallOrFinish(t *testing.T) {
	sse := "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"f\"}}\n\n" +
		"data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"{\\\"x\\\":\"}\n\n"
	resp := &httpStreamResponse{
		Headers: http.Header{},
		Body:    &failingStreamBody{r: strings.NewReader(sse)},
	}
	m := &openaiResponsesModel{modelID: "gpt-5"}
	partsCh := make(chan StreamPart, 64)
	go m.runResponsesStream(context.Background(), resp, partsCh, &StreamResponse{}, nil, ResponsesStreamOptions{})
	parts := collectStreamParts(partsCh)

	if errs := countStreamParts[StreamError](parts); len(errs) == 0 {
		t.Fatalf("expected StreamError on transport failure, got parts: %+v", parts)
	}
	if calls := countStreamParts[StreamToolCall](parts); len(calls) != 0 {
		t.Fatalf("partial tool input must not close into a fake StreamToolCall on transport failure: %+v", calls)
	}
	if fins := countStreamParts[StreamFinish](parts); len(fins) != 0 {
		t.Fatalf("StreamFinish must not be emitted after SSE transport failure: %+v", fins)
	}

	// Also context cancellation must not emit StreamFinish or close fake tool calls.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	partsCh2 := make(chan StreamPart, 64)
	resp2 := makeStreamResp(sse)
	go m.runResponsesStream(ctx, resp2, partsCh2, &StreamResponse{}, nil, ResponsesStreamOptions{})
	parts2 := collectStreamParts(partsCh2)
	if fins := countStreamParts[StreamFinish](parts2); len(fins) != 0 {
		t.Fatalf("cancelled stream must not emit StreamFinish: %+v", fins)
	}
	if calls := countStreamParts[StreamToolCall](parts2); len(calls) != 0 {
		t.Fatalf("cancelled stream must not emit StreamToolCall from open accumulators: %+v", calls)
	}
}

// 3. Stream call_id vs item.id separation.
func TestResponsesStreamCallIDvsItemID(t *testing.T) {
	t.Run("function_call with call_id", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_item_1","call_id":"call_abc","name":"get_weather"}}`,
			`{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_item_1","delta":"{\"a\":1}"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_item_1","call_id":"call_abc","name":"get_weather","arguments":"{\"a\":1}"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		starts := countStreamParts[StreamToolInputStart](parts)
		deltas := countStreamParts[StreamToolInputDelta](parts)
		ends := countStreamParts[StreamToolInputEnd](parts)
		calls := countStreamParts[StreamToolCall](parts)
		if len(starts) != 1 || len(deltas) != 1 || len(ends) != 1 || len(calls) != 1 {
			t.Fatalf("part counts start=%d delta=%d end=%d call=%d", len(starts), len(deltas), len(ends), len(calls))
		}
		if starts[0].ID != "call_abc" || deltas[0].ID != "call_abc" || ends[0].ID != "call_abc" || calls[0].ToolCallID != "call_abc" {
			t.Errorf("IDs should all be call_id: start=%q delta=%q end=%q call=%q", starts[0].ID, deltas[0].ID, ends[0].ID, calls[0].ToolCallID)
		}
		om, _ := calls[0].ProviderMetadata["openai"].(map[string]any)
		if om["itemId"] != "fc_item_1" {
			t.Errorf("itemId metadata = %v, want fc_item_1", om["itemId"])
		}
	})

	t.Run("function_call without call_id falls back to id", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_only","name":"f"}}`,
			`{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_only","delta":"{}"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_only","name":"f","arguments":"{}"}}`,
		))
		starts := countStreamParts[StreamToolInputStart](parts)
		ends := countStreamParts[StreamToolInputEnd](parts)
		calls := countStreamParts[StreamToolCall](parts)
		if len(starts) != 1 || starts[0].ID != "fc_only" || len(ends) != 1 || ends[0].ID != "fc_only" || len(calls) != 1 || calls[0].ToolCallID != "fc_only" {
			t.Fatalf("fallback IDs wrong: %+v %+v %+v", starts, ends, calls)
		}
	})

	t.Run("custom_tool_call with call_id", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"custom_tool_call","id":"ct_item_1","call_id":"call_ct1","name":"my_custom"}}`,
			`{"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"ct_item_1","delta":"raw { input"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","id":"ct_item_1","call_id":"call_ct1","name":"my_custom","input":"raw { input"}}`,
		))
		calls := countStreamParts[StreamToolCall](parts)
		if len(calls) != 1 {
			t.Fatalf("calls = %d", len(calls))
		}
		if calls[0].ToolCallID != "call_ct1" {
			t.Errorf("ToolCallID = %q, want call_ct1", calls[0].ToolCallID)
		}
		om, _ := calls[0].ProviderMetadata["openai"].(map[string]any)
		if om["itemId"] != "ct_item_1" {
			t.Errorf("itemId = %v, want ct_item_1", om["itemId"])
		}
	})
}

// 4 (stream). custom_tool_call stream done encoding.
func TestResponsesStreamCustomToolCallDoneInputEncoding(t *testing.T) {
	t.Run("raw non-JSON string from item input", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"custom_tool_call","id":"ct1","call_id":"c_ct1","name":"patch_tool"}}`,
			`{"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"ct1","delta":"*** Begin Patch\n"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","id":"ct1","call_id":"c_ct1","name":"patch_tool","input":"*** Begin Patch\n"}}`,
		))
		if errs := countStreamParts[StreamError](parts); len(errs) != 0 {
			t.Fatalf("custom tool non-JSON string must not emit StreamError: %+v", errs)
		}
		calls := countStreamParts[StreamToolCall](parts)
		if len(calls) != 1 {
			t.Fatalf("calls = %d", len(calls))
		}
		var s string
		if err := json.Unmarshal(calls[0].Input, &s); err != nil || s != "*** Begin Patch\n" {
			t.Errorf("Input = %s, want JSON-encoded raw string (err=%v)", calls[0].Input, err)
		}
	})

	t.Run("empty custom input becomes JSON empty string not object", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.done","item":{"type":"custom_tool_call","id":"ct_empty","call_id":"c_empty","name":"my_custom","input":""}}`,
		))
		calls := countStreamParts[StreamToolCall](parts)
		if len(calls) != 1 || string(calls[0].Input) != `""` {
			t.Fatalf("empty custom input = %+v, want Input %s", calls, `""`)
		}
		if errs := countStreamParts[StreamError](parts); len(errs) != 0 {
			t.Fatalf("unexpected StreamError for empty custom input: %+v", errs)
		}
	})
}

// 6. Provider-executed streaming items: ProviderExecuted, canonical names, SourceContent.
func TestResponsesStreamProviderExecutedItems(t *testing.T) {
	parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"web_search_call","id":"ws_1"}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q","sources":[{"type":"url","url":"https://s.example/a","title":"A"}]}}}`,
		`{"type":"response.output_item.added","output_index":1,"item":{"type":"file_search_call","id":"fs_1"}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"file_search_call","id":"fs_1","results":[{"file_id":"f_1","filename":"doc.txt"}]}}`,
		`{"type":"response.output_item.added","output_index":2,"item":{"type":"image_generation_call","id":"ig_1"}}`,
		`{"type":"response.output_item.done","output_index":2,"item":{"type":"image_generation_call","id":"ig_1","result":"AAAA"}}`,
		`{"type":"response.output_item.added","output_index":3,"item":{"type":"mcp_call","id":"mcp_1","name":"lookup","server_label":"srv","arguments":"{}"}}`,
		`{"type":"response.output_item.done","output_index":3,"item":{"type":"mcp_call","id":"mcp_1","name":"lookup","server_label":"srv","arguments":"{}"}}`,
		`{"type":"response.completed","response":{"status":"completed"}}`,
	))
	if errs := countStreamParts[StreamError](parts); len(errs) != 0 {
		t.Fatalf("StreamError on provider items: %+v", errs)
	}
	wantNames := map[string]bool{
		"web_search": false, "file_search": false, "image_generation": false, "mcp": false,
	}
	for _, c := range countStreamParts[StreamToolCall](parts) {
		if !c.ProviderExecuted {
			t.Errorf("tool call %s/%s missing ProviderExecuted", c.ToolName, c.ToolCallID)
		}
		if _, ok := wantNames[c.ToolName]; !ok {
			t.Errorf("unexpected ToolName %q (should be canonical without _call)", c.ToolName)
		} else {
			wantNames[c.ToolName] = true
		}
	}
	for name, seen := range wantNames {
		if !seen {
			t.Errorf("missing provider tool call %q", name)
		}
	}
	sources := countStreamParts[SourceContent](parts)
	var sawURL, sawDoc bool
	for _, s := range sources {
		if s.SourceType == "url" && s.URL == "https://s.example/a" {
			sawURL = true
		}
		if s.SourceType == "document" && s.ID == "f_1" && s.Title == "doc.txt" {
			sawDoc = true
		}
	}
	if !sawURL || !sawDoc {
		t.Errorf("expected retrieval SourceContent for web and file search, got %+v", sources)
	}
}

// 7 (stream). tool_search stream handling.
func TestResponsesStreamToolSearchShapes(t *testing.T) {
	parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"tool_search_call","id":"ts_srv_1","call_id":null,"execution":"server","arguments":{"query":"weather"}}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"tool_search_call","id":"ts_cli_item","call_id":"call_ts_cli","execution":"client","arguments":"{\"query\":\"x\"}"}}`,
	))
	calls := countStreamParts[StreamToolCall](parts)
	if len(calls) != 2 {
		t.Fatalf("calls = %d", len(calls))
	}
	c0 := calls[0]
	if c0.ToolCallID != "ts_srv_1" || !c0.ProviderExecuted || c0.ToolName != "tool_search" {
		t.Errorf("server tool_search call = ID %q ProviderExecuted %v name %q", c0.ToolCallID, c0.ProviderExecuted, c0.ToolName)
	}
	var in0 map[string]any
	if err := json.Unmarshal(c0.Input, &in0); err != nil || in0["query"] != "weather" {
		t.Errorf("server tool_search input = %s (err=%v)", c0.Input, err)
	}
	c1 := calls[1]
	if c1.ToolCallID != "call_ts_cli" || c1.ProviderExecuted {
		t.Errorf("client tool_search call = ID %q ProviderExecuted %v", c1.ToolCallID, c1.ProviderExecuted)
	}
	var in1 map[string]any
	if err := json.Unmarshal(c1.Input, &in1); err != nil || in1["query"] != "x" {
		t.Errorf("client tool_search input = %s (err=%v)", c1.Input, err)
	}
}

// 12 (stream). Finish reasons, failed, error events, interrupted initial state.
func TestResponsesStreamFinishReasonsIncompleteDetailsAndErrors(t *testing.T) {
	t.Run("initial interrupted finish on EOF without response.completed", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_text.delta","item_id":"m1","delta":"partial"}`,
		))
		fins := countStreamParts[StreamFinish](parts)
		if len(fins) != 1 || fins[0].FinishReason.Unified != "interrupted" {
			t.Fatalf("finish = %+v, want interrupted", fins)
		}
	})

	t.Run("incomplete_details reasons map", func(t *testing.T) {
		cases := []struct {
			name    string
			item    string
			reason  string
			wantUni string
		}{
			{"max tokens with tool call", `{"type":"function_call","id":"fc","call_id":"c1","name":"f","arguments":"{}"}`, "max_output_tokens", "length"},
			{"content filter reason", "", "content_filter", "content-filter"},
			{"empty reason with tool call", `{"type":"function_call","id":"fc","call_id":"c1","name":"f","arguments":"{}"}`, "", "tool-calls"},
			{"other reason no tool call", "", "other_detail", "other"},
			{"other reason with tool call", `{"type":"function_call","id":"fc","call_id":"c1","name":"f","arguments":"{}"}`, "other_detail", "tool-calls"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var events []string
				if tc.item != "" {
					events = append(events, `{"type":"response.output_item.done","item":`+tc.item+`}`)
				}
				inc := `null`
				if tc.reason != "" {
					b, _ := json.Marshal(map[string]any{"reason": tc.reason})
					inc = string(b)
				}
				events = append(events, `{"type":"response.completed","response":{"status":"incomplete","incomplete_details":`+inc+`}}`)
				parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(events...))
				fins := countStreamParts[StreamFinish](parts)
				if len(fins) != 1 || fins[0].FinishReason.Unified != tc.wantUni {
					t.Fatalf("finish = %+v, want %s", fins, tc.wantUni)
				}
			})
		}
	})

	t.Run("computer_call with call_id is client tool call", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.done","item":{"type":"computer_call","id":"cc_1","call_id":"cc_call_1","status":"completed"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		fins := countStreamParts[StreamFinish](parts)
		if len(fins) != 1 || fins[0].FinishReason.Unified != "tool-calls" {
			t.Fatalf("computer_call client finish = %+v, want tool-calls", fins)
		}
	})

	t.Run("response.failed emits StreamError, usage, latches error finish", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.failed","response":{"id":"r_fail","status":"failed","error":{"message":"server exploded","type":"server_error"},"usage":{"input_tokens":12,"output_tokens":3}}}`,
			`{"type":"response.completed","response":{"id":"r_fail","status":"completed"}}`,
		))
		errs := countStreamParts[StreamError](parts)
		if len(errs) != 1 || errs[0].Err == nil {
			t.Fatalf("expected 1 StreamError on response.failed, got %+v", errs)
		}
		fins := countStreamParts[StreamFinish](parts)
		if len(fins) != 1 || fins[0].FinishReason.Unified != "error" || fins[0].FinishReason.Raw != "error" {
			t.Fatalf("finish after response.failed + completed = %+v, want {error error}", fins)
		}
		if fins[0].Usage.InputTokens.Total == nil || *fins[0].Usage.InputTokens.Total != 12 {
			t.Errorf("usage not captured on response.failed: %+v", fins[0].Usage)
		}
	})

	t.Run("SSE error event latches errorFinishReason over later completed", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"error","error":{"message":"forbidden","type":"permission_error","code":"forbidden"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		fins := countStreamParts[StreamFinish](parts)
		if len(fins) != 1 || fins[0].FinishReason != errorFinishReason() {
			t.Fatalf("finish = %+v, want %v", fins, errorFinishReason())
		}
	})
}

// 17. Reasoning streaming: no duplicate StreamReasoningEnd and item-scoped deferred flush.
func TestResponsesStreamReasoningNoDuplicateEndAndScopedFlush(t *testing.T) {
	t.Run("store=true summary_part.done then item.done emits one End", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{
			ResponsesGenerateOptions: ResponsesGenerateOptions{Store: boolPtr(true)},
		}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"r1"}}`,
			`{"type":"response.reasoning_summary_part.done","output_index":0,"item_id":"r1","summary_index":0}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"r1"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		ends := countStreamParts[StreamReasoningEnd](parts)
		if len(ends) != 1 {
			t.Fatalf("expected 1 StreamReasoningEnd, got %d: %+v", len(ends), ends)
		}
	})

	t.Run("store=true summary_part.done only then EOF emits one End", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{
			ResponsesGenerateOptions: ResponsesGenerateOptions{Store: boolPtr(true)},
		}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"r1"}}`,
			`{"type":"response.reasoning_summary_part.done","output_index":0,"item_id":"r1","summary_index":0}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		ends := countStreamParts[StreamReasoningEnd](parts)
		if len(ends) != 1 {
			t.Fatalf("EOF cleanup must not re-emit concluded reasoning End, got %d", len(ends))
		}
	})

	t.Run("store=false summary_part.added flush scoped to current item", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-5"}
		partsCh := make(chan StreamPart, 64)
		state := newResponsesStreamState()
		state.store = boolPtr(false)
		sresp := &StreamResponse{}
		feed := func(raw string) {
			var ev responsesStreamEvent
			if err := json.Unmarshal([]byte(raw), &ev); err != nil {
				t.Fatal(err)
			}
			m.processResponsesEvent(partsCh, sresp, state, ev)
		}
		feed(`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rA"}}`)
		feed(`{"type":"response.reasoning_summary_part.done","output_index":0,"item_id":"rA","summary_index":0}`)
		feed(`{"type":"response.output_item.added","output_index":1,"item":{"type":"reasoning","id":"rB"}}`)
		feed(`{"type":"response.reasoning_summary_part.done","output_index":1,"item_id":"rB","summary_index":0}`)
		// New summary part on rA only: must flush rA's deferred part, not rB's.
		feed(`{"type":"response.reasoning_summary_part.added","output_index":0,"item_id":"rA","summary_index":1}`)

		ends := countStreamParts[StreamReasoningEnd](drainChanNonBlocking(partsCh))
		if len(ends) != 1 || ends[0].ID != "rA" {
			t.Fatalf("scoped flush emitted wrong ends at summary_part.added: %+v (want only rA)", ends)
		}
		if len(state.reasoning) != 1 {
			t.Fatalf("rB reasoning accumulator should remain open after rA-only flush, state=%v", state.reasoning)
		}

		// rB finishes later with encrypted content -> exactly 1 End for rB with its metadata.
		feed(`{"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rB","encrypted_content":"ENC_B"}}`)
		// rA item.done must NOT emit a second End for rA.
		feed(`{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rA"}}`)
		ends = countStreamParts[StreamReasoningEnd](drainChanNonBlocking(partsCh))
		if len(ends) != 1 || ends[0].ID != "rB" {
			t.Fatalf("later Ends = %+v, want exactly 1 End for rB", ends)
		}
		om, _ := ends[0].ProviderMetadata["openai"].(map[string]any)
		if om["reasoningEncryptedContent"] != "ENC_B" {
			t.Errorf("rB End missing encrypted content metadata: %#v", om)
		}
	})
}

// 23. partial_image_b64 + apply_patch diff.done handling.
func TestResponsesStreamPartialImageB64AndApplyPatchDiffDone(t *testing.T) {
	t.Run("partial_image_b64 preferred with result fallback", func(t *testing.T) {
		parts := driveResponsesEvents(t, &openaiResponsesModel{modelID: "gpt-5"}, []string{
			`{"type":"response.image_generation_call.partial_image","item_id":"img1","partial_image_b64":"BBBB","result":"AAAA"}`,
			`{"type":"response.image_generation_call.partial_image","item_id":"img2","partial_image_b64":"CCCC"}`,
			`{"type":"response.image_generation_call.partial_image","item_id":"img3","result":"DDDD"}`,
		})
		cps := countStreamParts[StreamCustomPart](parts)
		if len(cps) != 3 {
			t.Fatalf("custom parts = %d", len(cps))
		}
		want := []string{"BBBB", "CCCC", "DDDD"}
		for i, cp := range cps {
			tr := cp.Data.(ToolResultContent)
			if got, _ := tr.Output.Value.(string); got != want[i] {
				t.Errorf("partial %d value = %q, want %q", i, got, want[i])
			}
		}
	})

	t.Run("diff.done with diff field emits delta when no prior diff deltas", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"apply_patch_call","id":"ap_1","call_id":"call_ap1"}}`,
			`{"type":"response.apply_patch_call_operation_diff.done","output_index":0,"item_id":"ap_1","diff":"@@ -1 +1 @@\n+a\n"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"apply_patch_call","id":"ap_1","call_id":"call_ap1","operation":{"type":"create_file","path":"a.txt","diff":"@@ -1 +1 @@\n+a\n"}}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		deltas := countStreamParts[StreamToolInputDelta](parts)
		joined := ""
		for _, d := range deltas {
			joined += d.Delta
		}
		if !strings.Contains(joined, "@@ -1 +1 @@") {
			t.Errorf("diff.done diff field did not surface as input delta: %q", joined)
		}
		calls := countStreamParts[StreamToolCall](parts)
		if len(calls) != 1 || calls[0].ToolCallID != "call_ap1" {
			t.Fatalf("apply_patch StreamToolCall = %+v", calls)
		}
		var in map[string]any
		if err := json.Unmarshal(calls[0].Input, &in); err != nil || in["type"] != "create_file" {
			t.Errorf("apply_patch Input should marshal operation JSON, got %s", calls[0].Input)
		}
		ends := countStreamParts[StreamToolInputEnd](parts)
		if len(ends) != 1 {
			t.Errorf("expected exactly 1 StreamToolInputEnd, got %d", len(ends))
		}
	})
}

// 24 (stream). Sources vs citations fallback in stream.
func TestResponsesStreamAnnotationFallbackVsRetrievalSources(t *testing.T) {
	t.Run("retrieval sources arriving after annotation suppress fallback", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1"}}`,
			`{"type":"response.output_text.annotation.added","item_id":"m1","annotation":{"type":"url_citation","url":"https://ann.example","title":"Ann"}}`,
			`{"type":"response.output_item.added","output_index":1,"item":{"type":"web_search_call","id":"ws_1"}}`,
			`{"type":"response.output_item.done","output_index":1,"item":{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","sources":[{"type":"url","url":"https://retrieval.example"}]}}}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		sources := countStreamParts[SourceContent](parts)
		var urls []string
		for _, s := range sources {
			if s.SourceType == "url" {
				urls = append(urls, s.URL)
			}
		}
		if len(urls) != 1 || urls[0] != "https://retrieval.example" {
			t.Fatalf("URL sources = %v, want only retrieval source without duplicate annotation source", urls)
		}
	})

	t.Run("absent retrieval sources emit annotation fallback once", func(t *testing.T) {
		parts := runReviewResponsesSSE(t, ResponsesStreamOptions{}, sseLines(
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"m1"}}`,
			`{"type":"response.output_text.annotation.added","item_id":"m1","annotation":{"type":"url_citation","url":"https://ann-only.example","title":"Ann"}}`,
			`{"type":"response.output_text.annotation.added","item_id":"m1","annotation":{"type":"file_citation","file_id":"file_99","filename":"f.txt"}}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"m1"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		))
		sources := countStreamParts[SourceContent](parts)
		if len(sources) != 2 {
			t.Fatalf("expected exactly 2 fallback sources (not duplicated at EOF), got %+v", sources)
		}
	})
}

// 27. Text item done framing and metadata.
func TestResponsesStreamTextDoneFramingAndMetadata(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-5"}
	partsCh := make(chan StreamPart, 64)
	state := newResponsesStreamState()
	sresp := &StreamResponse{}
	events := []string{
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_77","phase":"final_answer"}}`,
		`{"type":"response.output_text.delta","output_index":0,"item_id":"msg_77","delta":"hi"}`,
		`{"type":"response.output_text.annotation.added","output_index":0,"item_id":"msg_77","annotation":{"type":"url_citation","url":"https://u"}}`,
		`{"type":"response.output_item.done","item":{"type":"message","id":"msg_77"}}`,
	}
	for _, raw := range events {
		var ev responsesStreamEvent
		if err := json.Unmarshal([]byte(raw), &ev); err != nil {
			t.Fatal(err)
		}
		m.processResponsesEvent(partsCh, sresp, state, ev)
	}
	close(partsCh)
	ends := countStreamParts[StreamTextEnd](collectStreamParts(partsCh))
	if len(ends) != 1 {
		t.Fatalf("ends = %d", len(ends))
	}
	if ends[0].ID != "msg_77" {
		t.Errorf("StreamTextEnd.ID = %q, want msg_77", ends[0].ID)
	}
	om, ok := ends[0].ProviderMetadata["openai"].(map[string]any)
	if !ok {
		t.Fatalf("missing openai metadata on StreamTextEnd: %#v", ends[0].ProviderMetadata)
	}
	if om["itemId"] != "msg_77" || om["phase"] != "final_answer" || om["annotations"] == nil {
		t.Errorf("end metadata = %#v, want itemId, phase, annotations", om)
	}

	// Done-only with empty acc id falls back cleanly.
	partsCh2 := make(chan StreamPart, 8)
	m.processResponsesEvent(partsCh2, sresp, newResponsesStreamState(), responsesStreamEvent{
		Type: "response.output_item.done",
		Item: map[string]any{"type": "message"},
	})
	close(partsCh2)
	ends2 := countStreamParts[StreamTextEnd](collectStreamParts(partsCh2))
	if len(ends2) != 1 || ends2[0].ID != "txt-0" {
		t.Errorf("done-only message StreamTextEnd = %+v, want ID txt-0 fallback", ends2)
	}
}
