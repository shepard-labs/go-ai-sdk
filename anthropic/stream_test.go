package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestStreamDuplicateMessageStartAndUsageMerge(t *testing.T) {
	start := `{"message":{"id":"m","model":"claude","usage":{"input_tokens":3,"cache_read_input_tokens":2}}}`
	parts := parseStream(t, event("message_start", start)+event("message_start", start)+event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}`)+event("message_stop", `{}`))
	if len(parts) != 3 {
		t.Fatalf("parts = %#v", parts)
	}
	finish := parts[2].(StreamFinish)
	if finish.Usage.InputTokens.Total != 5 || finish.Usage.InputTokens.CacheRead != 2 || finish.Usage.OutputTokens.Total != 4 || finish.Usage.TotalTokens != 9 {
		t.Fatalf("usage = %#v", finish.Usage)
	}

	parts = parseStream(t, event("message_start", start)+event("message_start", `{"message":{"id":"other","model":"claude","usage":{"input_tokens":3}}}`))
	if _, ok := parts[len(parts)-1].(StreamError); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestStreamInvalidTransitions(t *testing.T) {
	cases := []string{
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`),
		event("message_start", `{"message":{"id":"m","model":"c"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"x"}}`),
		event("message_start", `{"message":{"id":"m","model":"c"}}`) + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"thinking_delta","thinking":"x"}}`),
		event("message_start", `{"message":{"id":"m","model":"c"}}`) + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("message_stop", `{}`),
	}
	for i, sse := range cases {
		parts := parseStream(t, sse)
		if _, ok := parts[len(parts)-1].(StreamError); !ok {
			t.Fatalf("case %d parts = %#v", i, parts)
		}
	}
}

func TestStreamMessageDeltaOnlyAllowsMessageStop(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`)
	cases := []struct {
		name, trailing string
	}{
		{"duplicate message delta", event("message_delta", `{"delta":{"stop_reason":"end_turn"}}`)},
		{"content block start", event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`)},
		{"content block delta", event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"x"}}`)},
		{"content block stop", event("content_block_stop", `{"index":0}`)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parts := parseStream(t, prefix+tc.trailing)
			if _, ok := parts[len(parts)-1].(StreamError); !ok {
				t.Fatalf("parts = %#v", parts)
			}
		})
	}

	parts := parseStream(t, prefix+event("ping", `{}`)+event("message_stop", `{}`))
	if _, ok := parts[len(parts)-1].(StreamFinish); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestStreamBlockSpecificEventsAndCitation(t *testing.T) {
	sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
		event("content_block_start", `{"index":2,"content_block":{"type":"text"}}`) +
		event("content_block_delta", `{"index":2,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com"}}}`) +
		event("content_block_stop", `{"index":2}`) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	delta := parts[3].(StreamTextDelta)
	if len(delta.Citations) != 1 || delta.Citations[0].URL != "https://example.com" {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[4].(StreamTextEnd); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestStreamToolInputAccumulationAndValidation(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	sse := prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"weather"}}`) +
		event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`) +
		event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"\"SF\"}"}}`) + event("content_block_stop", `{"index":0}`) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	call := parts[6].(StreamToolCall)
	if string(call.Input) != `{"city":"SF"}` || call.ToolCallID != "call" {
		t.Fatalf("call = %#v", call)
	}

	parts = parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"weather","input":{}}}`)+event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"SF\"}"}}`)+event("content_block_stop", `{"index":0}`)+event("message_stop", `{}`))
	if got := string(parts[5].(StreamToolCall).Input); got != `{"city":"SF"}` {
		t.Fatalf("delta input = %s", got)
	}

	parts = parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"weather"}}`)+event("content_block_stop", `{"index":0}`)+event("message_stop", `{}`))
	if string(parts[4].(StreamToolCall).Input) != `{}` {
		t.Fatalf("parts = %#v", parts)
	}

	parts = parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"weather"}}`)+event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"[]"}}`)+event("content_block_stop", `{"index":0}`))
	if _, ok := parts[len(parts)-1].(StreamError); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestStreamEagerBlocksRequireOneStopWithoutLifecyclePart(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	for _, block := range []string{
		`{"type":"source","id":"src","url":"https://example.com"}`,
		`{"type":"tool_result","tool_use_id":"call","content":[{"type":"text","text":"ok"}]}`,
	} {
		parts := parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":`+block+`}`)+event("content_block_stop", `{"index":0}`)+event("message_stop", `{}`))
		if len(parts) != 4 {
			t.Fatalf("parts = %#v", parts)
		}
		if _, ok := parts[3].(StreamFinish); !ok {
			t.Fatalf("terminal part = %#v", parts[3])
		}

		parts = parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":`+block+`}`)+event("content_block_stop", `{"index":0}`)+event("content_block_stop", `{"index":0}`)+event("message_stop", `{}`))
		if len(parts) != 4 {
			t.Fatalf("duplicate stop parts = %#v", parts)
		}
		if _, ok := parts[3].(StreamFinish); !ok {
			t.Fatalf("duplicate stop terminal part = %#v", parts[3])
		}
	}
}

func TestStreamMessageStopFinishesWithoutEOF(t *testing.T) {
	reader, writer := io.Pipe()
	out := make(chan StreamPart, 8)
	done := make(chan struct{})
	go func() {
		parseSSEStream(context.Background(), reader, out, nil)
		close(out)
		close(done)
	}()
	_, _ = io.WriteString(writer, event("message_start", `{"message":{"id":"m","model":"c"}}`)+event("message_stop", `{}`))
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("parser waited for EOF after message_stop")
	}
	_ = writer.Close()
	var parts []StreamPart
	for part := range out {
		parts = append(parts, part)
	}
	if len(parts) != 3 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[2].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[2])
	}
}

func TestStreamSSESyntaxVariantsLargeAndFinalRecord(t *testing.T) {
	large := strings.Repeat("x", 128*1024)
	response := &StreamResponse{}
	out := make(chan StreamPart, 8)
	sse := ": a comment\r\nevent:message_start\r\ndata:{\"message\":{\"id\":\"m\",\"model\":\"claude\"}}\r\n\r\n" +
		"event: content_block_start\r\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\"}}\r\n\r\n" +
		"event: content_block_delta\r\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + large + "\"}}\r\n\r\n" +
		"event: content_block_stop\r\ndata: {\"index\":0}\r\n\r\n" +
		"event: message_stop\ndata: {}"
	parseSSEStream(context.Background(), strings.NewReader(sse), out, response)
	close(out)
	var parts []StreamPart
	for part := range out {
		parts = append(parts, part)
	}
	if len(parts) != 6 || len(parts[3].(StreamTextDelta).Text) != len(large) || response.ID != "m" || response.ModelID != "claude" {
		t.Fatalf("parts = %#v response = %#v", parts, response)
	}
	if _, ok := parts[5].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[5])
	}
}

func TestStreamBlockLifecycleAndDeltaCompatibility(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	sse := prefix +
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"text"}}`) + event("content_block_stop", `{"index":0}`) +
		event("content_block_start", `{"index":1,"content_block":{"type":"thinking"}}`) + event("content_block_delta", `{"index":1,"delta":{"type":"thinking_delta","thinking":"thought"}}`) + event("content_block_delta", `{"index":1,"delta":{"type":"signature_delta","signature":"sig"}}`) + event("content_block_stop", `{"index":1}`) +
		event("content_block_start", `{"index":2,"content_block":{"type":"source","id":"source"}}`) + event("content_block_stop", `{"index":2}`) +
		event("content_block_start", `{"index":3,"content_block":{"type":"tool_result","tool_use_id":"call"}}`) + event("content_block_stop", `{"index":3}`) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 12 || parts[3].(StreamTextDelta).Text != "text" || parts[6].(StreamReasoningDelta).Delta.(ThinkingDelta).Thinking != "thought" || parts[7].(StreamReasoningDelta).Delta.(SignatureDelta).Signature != "sig" {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[9].(StreamSource); !ok {
		t.Fatalf("source part = %#v", parts[9])
	}
	if _, ok := parts[10].(StreamToolResult); !ok {
		t.Fatalf("result part = %#v", parts[10])
	}
	if _, ok := parts[11].(StreamFinish); !ok {
		t.Fatalf("finish part = %#v", parts[11])
	}

	for _, tc := range []struct{ name, sse string }{
		{"duplicate index", prefix + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`)},
		{"missing start index", prefix + event("content_block_start", `{"content_block":{"type":"text"}}`)},
		{"negative start", prefix + event("content_block_start", `{"index":-1,"content_block":{"type":"text"}}`)},
		{"missing delta index", prefix + event("content_block_delta", `{"delta":{"type":"text_delta"}}`)},
		{"negative stop", prefix + event("content_block_stop", `{"index":-1}`)},
		{"text for thinking", prefix + event("content_block_start", `{"index":0,"content_block":{"type":"thinking"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"text_delta"}}`)},
		{"thinking for text", prefix + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"thinking_delta"}}`)},
		{"input for text", prefix + event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta"}}`)},
		{"mcp delta for tool", prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use"}}`) + event("content_block_delta", `{"index":0,"delta":{"type":"mcp_tool_use_delta"}}`)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parts := parseStream(t, tc.sse)
			if _, ok := parts[len(parts)-1].(StreamError); !ok {
				t.Fatalf("parts = %#v", parts)
			}
		})
	}
}

func TestStreamToolInitialInputAndErrors(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	parts := parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"weather","input":{"city":"SF"}}}`)+event("content_block_stop", `{"index":0}`)+event("message_stop", `{}`))
	if got := string(parts[4].(StreamToolCall).Input); got != `{"city":"SF"}` {
		t.Fatalf("initial tool input = %s", got)
	}
	for _, payload := range []string{
		`{"error":{"type":"overloaded_error","message":"busy"}}`,
		`{"error":{"type":"api_error"}}`,
		`not json`,
	} {
		parts := parseStream(t, prefix+event("error", payload))
		if _, ok := parts[len(parts)-1].(StreamError); !ok {
			t.Fatalf("payload %q parts = %#v", payload, parts)
		}
	}
	parts = parseStream(t, prefix+event("content_block_start", `{"index":0,"content_block":{"type":"tool_use"}}`)+event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{"}}`)+event("content_block_stop", `{"index":0}`))
	if _, ok := parts[len(parts)-1].(StreamError); !ok {
		t.Fatalf("malformed tool input parts = %#v", parts)
	}
}

func TestStreamMessageStartToolUseContent(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"SF"},"caller":{"type":"code_execution_20260120","tool_id":"srv_1"}},{"type":"tool_use","id":"toolu_2","name":"empty"}]}}`
	sse := event("message_start", start) +
		event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`) +
		event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 11 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[0].(StreamStart); !ok {
		t.Fatalf("part 0 = %#v", parts[0])
	}
	if _, ok := parts[1].(StreamResponseMetadata); !ok {
		t.Fatalf("part 1 = %#v", parts[1])
	}

	start1, ok := parts[2].(StreamToolInputStart)
	if !ok || start1.ID != "toolu_1" || start1.ToolName != "weather" {
		t.Fatalf("tool input start 1 = %#v", parts[2])
	}
	delta1, ok := parts[3].(StreamToolInputDelta)
	if !ok || delta1.ID != "toolu_1" || delta1.Delta.(InputJSONDelta).PartialJSON != `{"city":"SF"}` {
		t.Fatalf("tool input delta 1 = %#v", parts[3])
	}
	end1, ok := parts[4].(StreamToolInputEnd)
	if !ok || end1.ID != "toolu_1" {
		t.Fatalf("tool input end 1 = %#v", parts[4])
	}
	call1, ok := parts[5].(StreamToolCall)
	if !ok || call1.Type != "tool-call" || call1.ToolCallID != "toolu_1" || call1.ToolName != "weather" || string(call1.Input) != `{"city":"SF"}` {
		t.Fatalf("tool call 1 = %#v", parts[5])
	}
	if call1.Caller == nil || call1.Caller.Type != "code_execution_20260120" || call1.Caller.ToolID != "srv_1" {
		t.Fatalf("tool call 1 caller = %#v", call1.Caller)
	}

	start2, ok := parts[6].(StreamToolInputStart)
	if !ok || start2.ID != "toolu_2" || start2.ToolName != "empty" {
		t.Fatalf("tool input start 2 = %#v", parts[6])
	}
	delta2, ok := parts[7].(StreamToolInputDelta)
	if !ok || delta2.ID != "toolu_2" || delta2.Delta.(InputJSONDelta).PartialJSON != `{}` {
		t.Fatalf("tool input delta 2 = %#v", parts[7])
	}
	end2, ok := parts[8].(StreamToolInputEnd)
	if !ok || end2.ID != "toolu_2" {
		t.Fatalf("tool input end 2 = %#v", parts[8])
	}
	call2, ok := parts[9].(StreamToolCall)
	if !ok || call2.ToolCallID != "toolu_2" || string(call2.Input) != `{}` {
		t.Fatalf("tool call 2 = %#v", parts[9])
	}
	if _, ok := parts[10].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[10])
	}
}

func TestStreamMessageStartToolResultContent(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","content":[{"type":"web_search_tool_result","tool_use_id":"srv_search","content":[{"type":"web_search_result","url":"https://example.com","title":"Example","encrypted_content":"cipher"}]},{"type":"mcp_tool_result","tool_use_id":"mcp_call","content":[{"type":"text","text":"done"}],"is_error":true}]}}`
	sse := event("message_start", start) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_stop", `{"index":1}`) +
		event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 5 {
		t.Fatalf("parts = %#v", parts)
	}
	search, ok := parts[2].(StreamToolResult)
	if !ok || search.Type != "web_search_tool_result" || search.ToolCallID != "srv_search" || !search.ProviderExecuted || len(search.Result) != 1 {
		t.Fatalf("web search result = %#v", parts[2])
	}
	if item, ok := search.Result[0].(WebSearchResult); !ok || item.URL != "https://example.com" || item.EncryptedContent != "cipher" {
		t.Fatalf("web search item = %#v", search.Result[0])
	}
	mcp, ok := parts[3].(StreamToolResult)
	if !ok || mcp.Type != "mcp_tool_result" || mcp.ToolCallID != "mcp_call" || !mcp.IsError || !mcp.ProviderExecuted || len(mcp.Result) != 1 {
		t.Fatalf("mcp result = %#v", parts[3])
	}
	if item, ok := mcp.Result[0].(ToolResultText); !ok || item.Text != "done" {
		t.Fatalf("mcp item = %#v", mcp.Result[0])
	}
	if _, ok := parts[4].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[4])
	}

	parts = parseStream(t, event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"unsupported_block"}]}}`))
	if _, ok := parts[len(parts)-1].(StreamError); !ok {
		t.Fatalf("unsupported block parts = %#v", parts)
	}
}

func TestStreamMessageStartFallbackContent(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","content":[{"type":"fallback","from":{"model":"claude-opus-4-6"},"to":{"model":"claude-sonnet-4-6"}}]}}`
	parts := parseStream(t, event("message_start", start)+event("message_stop", `{}`))
	if len(parts) != 4 {
		t.Fatalf("parts = %#v", parts)
	}
	raw, ok := parts[2].(StreamRaw)
	if !ok {
		t.Fatalf("part 2 = %#v", parts[2])
	}
	fallback, ok := raw.Event.(FallbackContent)
	if !ok || fallback.FromModel != "claude-opus-4-6" || fallback.ToModel != "claude-sonnet-4-6" {
		t.Fatalf("fallback event = %#v", raw.Event)
	}
	if _, ok := parts[3].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[3])
	}
}

func TestStreamMessageStartResumedBlockState(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","usage":{"input_tokens":3},"content":[{"type":"text","text":"Hello"}]}}`
	sse := event("message_start", start) +
		event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":" world"}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_start", `{"index":1,"content_block":{"type":"thinking"}}`) +
		event("content_block_delta", `{"index":1,"delta":{"type":"thinking_delta","thinking":"more"}}`) +
		event("content_block_stop", `{"index":1}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}`) +
		event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 10 {
		t.Fatalf("parts = %#v", parts)
	}
	if textStart, ok := parts[2].(StreamTextStart); !ok || textStart.ID != "0" {
		t.Fatalf("part 2 = %#v", parts[2])
	}
	if textDelta, ok := parts[3].(StreamTextDelta); !ok || textDelta.ID != "0" || textDelta.Text != "Hello" {
		t.Fatalf("part 3 (initial resumed text) = %#v", parts[3])
	}
	if textDelta, ok := parts[4].(StreamTextDelta); !ok || textDelta.ID != "0" || textDelta.Text != " world" {
		t.Fatalf("part 4 = %#v", parts[4])
	}
	if textEnd, ok := parts[5].(StreamTextEnd); !ok || textEnd.ID != "0" {
		t.Fatalf("part 5 = %#v", parts[5])
	}
	if reasoningStart, ok := parts[6].(StreamReasoningStart); !ok || reasoningStart.ID != "1" {
		t.Fatalf("part 6 = %#v", parts[6])
	}
	if reasoningDelta, ok := parts[7].(StreamReasoningDelta); !ok || reasoningDelta.ID != "1" || reasoningDelta.Delta.(ThinkingDelta).Thinking != "more" {
		t.Fatalf("part 7 = %#v", parts[7])
	}
	if reasoningEnd, ok := parts[8].(StreamReasoningEnd); !ok || reasoningEnd.ID != "1" {
		t.Fatalf("part 8 = %#v", parts[8])
	}
	if _, ok := parts[9].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[9])
	}

	mixed := `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"toolu_file","name":"get_file","input":{"path":"notes.txt"}},{"type":"web_search_tool_result","tool_use_id":"srv_search","content":[{"type":"web_search_result","url":"https://example.com","encrypted_content":"cipher"}]}]}}`
	mixedSSE := event("message_start", mixed) +
		event("content_block_stop", `{"index":1}`) +
		event("content_block_start", `{"index":2,"content_block":{"type":"text"}}`) +
		event("content_block_delta", `{"index":2,"delta":{"type":"text_delta","text":"ok"}}`) +
		event("content_block_stop", `{"index":2}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`) +
		event("message_stop", `{}`)
	mixedParts := parseStream(t, mixedSSE)
	if len(mixedParts) != 11 {
		t.Fatalf("mixed parts = %#v", mixedParts)
	}
	for _, i := range []int{2, 3, 4, 5} {
		switch mixedParts[i].(type) {
		case StreamToolInputStart, StreamToolInputDelta, StreamToolInputEnd, StreamToolCall:
		default:
			t.Fatalf("mixed part %d = %#v", i, mixedParts[i])
		}
	}
	if call, ok := mixedParts[5].(StreamToolCall); !ok || call.ToolCallID != "toolu_file" || string(call.Input) != `{"path":"notes.txt"}` {
		t.Fatalf("mixed call = %#v", mixedParts[5])
	}
	if result, ok := mixedParts[6].(StreamToolResult); !ok || result.ToolCallID != "srv_search" {
		t.Fatalf("mixed result = %#v", mixedParts[6])
	}
	if _, ok := mixedParts[7].(StreamTextStart); !ok {
		t.Fatalf("mixed part 7 = %#v", mixedParts[7])
	}
	if delta, ok := mixedParts[8].(StreamTextDelta); !ok || delta.ID != "2" || delta.Text != "ok" {
		t.Fatalf("mixed delta = %#v", mixedParts[8])
	}
	if _, ok := mixedParts[9].(StreamTextEnd); !ok {
		t.Fatalf("mixed part 9 = %#v", mixedParts[9])
	}
	if _, ok := mixedParts[10].(StreamFinish); !ok {
		t.Fatalf("mixed terminal part = %#v", mixedParts[10])
	}
}

func TestStreamContentBlockStopNoOpForInactiveIndex(t *testing.T) {
	// Exact reproduction: stop for message_start tool_use index must not fail.
	sse := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"SF"}}]}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`) +
		event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 7 {
		t.Fatalf("parts = %#v", parts)
	}
	start, ok := parts[2].(StreamToolInputStart)
	if !ok || start.ID != "toolu_1" || start.ToolName != "weather" {
		t.Fatalf("tool input start = %#v", parts[2])
	}
	delta, ok := parts[3].(StreamToolInputDelta)
	if !ok || delta.ID != "toolu_1" || delta.Delta.(InputJSONDelta).PartialJSON != `{"city":"SF"}` {
		t.Fatalf("tool input delta = %#v", parts[3])
	}
	if end, ok := parts[4].(StreamToolInputEnd); !ok || end.ID != "toolu_1" {
		t.Fatalf("tool input end = %#v", parts[4])
	}
	if call, ok := parts[5].(StreamToolCall); !ok || call.ToolCallID != "toolu_1" || string(call.Input) != `{"city":"SF"}` {
		t.Fatalf("tool call = %#v", parts[5])
	}
	if _, ok := parts[6].(StreamFinish); !ok {
		t.Fatalf("terminal part = %#v", parts[6])
	}

	// Two tool_use blocks in message_start followed by stops at indices 0 and 1.
	two := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"toolu_1","name":"first","input":{"a":1}},{"type":"tool_use","id":"toolu_2","name":"second","input":{"b":2}}]}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_stop", `{"index":1}`) +
		event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`) +
		event("message_stop", `{}`)
	parts = parseStream(t, two)
	if len(parts) != 11 {
		t.Fatalf("two tool parts = %#v", parts)
	}
	for i, wantID := range []string{"toolu_1", "toolu_1", "toolu_1", "toolu_1", "toolu_2", "toolu_2", "toolu_2", "toolu_2"} {
		part := parts[i+2]
		switch value := part.(type) {
		case StreamToolInputStart:
			if value.ID != wantID {
				t.Fatalf("part %d ID = %q, want %q", i+2, value.ID, wantID)
			}
		case StreamToolInputDelta:
			if value.ID != wantID {
				t.Fatalf("part %d ID = %q, want %q", i+2, value.ID, wantID)
			}
		case StreamToolInputEnd:
			if value.ID != wantID {
				t.Fatalf("part %d ID = %q, want %q", i+2, value.ID, wantID)
			}
		case StreamToolCall:
			if value.ToolCallID != wantID {
				t.Fatalf("part %d ToolCallID = %q, want %q", i+2, value.ToolCallID, wantID)
			}
		default:
			t.Fatalf("part %d = %#v", i+2, part)
		}
	}
	if _, ok := parts[10].(StreamFinish); !ok {
		t.Fatalf("two tool terminal part = %#v", parts[10])
	}

	// Stray stop for an already-stopped index (and a never-opened index) is a no-op.
	stray := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_stop", `{"index":5}`) +
		event("message_stop", `{}`)
	parts = parseStream(t, stray)
	if len(parts) != 5 {
		t.Fatalf("stray stop parts = %#v", parts)
	}
	if _, ok := parts[2].(StreamTextStart); !ok {
		t.Fatalf("stray part 2 = %#v", parts[2])
	}
	if _, ok := parts[3].(StreamTextEnd); !ok {
		t.Fatalf("stray part 3 = %#v", parts[3])
	}
	if _, ok := parts[4].(StreamFinish); !ok {
		t.Fatalf("stray terminal part = %#v", parts[4])
	}

	// Tool result block from message_start stopped once, then a second harmless stop.
	resultSSE := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"web_search_tool_result","tool_use_id":"srv_search","content":[{"type":"web_search_result","url":"https://example.com","encrypted_content":"cipher"}]}]}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_stop", `{"index":0}`) +
		event("message_stop", `{}`)
	parts = parseStream(t, resultSSE)
	if len(parts) != 4 {
		t.Fatalf("tool result stop parts = %#v", parts)
	}
	if result, ok := parts[2].(StreamToolResult); !ok || result.ToolCallID != "srv_search" {
		t.Fatalf("tool result = %#v", parts[2])
	}
	if _, ok := parts[3].(StreamFinish); !ok {
		t.Fatalf("tool result terminal part = %#v", parts[3])
	}

	// content_block_delta for an untracked index must still error.
	deltaSSE := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
		event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"x"}}`)
	parts = parseStream(t, deltaSSE)
	if _, ok := parts[len(parts)-1].(StreamError); !ok {
		t.Fatalf("inactive delta parts = %#v", parts)
	}
}

func TestStreamPingsOptIn(t *testing.T) {
	sse := event("ping", `{"type":"ping"}`) +
		event("message_start", `{"message":{"id":"msg_1","model":"claude-sonnet-4-6","usage":{"input_tokens":5}}}`) +
		event("ping", `{"type":"ping"}`) +
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
		event("ping", `{"type":"ping"}`) +
		event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"hello"}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`) +
		event("ping", `{"type":"ping"}`) +
		event("message_stop", `{}`)

	collectStream := func(t *testing.T, opts ...ModelOptions) []StreamPart {
		t.Helper()
		provider := CreateAnthropic(ProviderSettings{
			APIKey:  "key",
			BaseURL: "https://example.test",
			Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				return textResponse(http.StatusOK, sse), nil
			}},
		})
		model := provider.Model("claude-sonnet-4-6", opts...)
		result, err := model.DoStream(t.Context(), StreamOptions{})
		if err != nil {
			t.Fatalf("DoStream error: %v", err)
		}
		var parts []StreamPart
		for part := range result.Parts {
			parts = append(parts, part)
		}
		return parts
	}

	t.Run("IncludePings true emits StreamPing parts without affecting content or finish", func(t *testing.T) {
		withPings := collectStream(t, ModelOptions{IncludePings: true})
		withoutPings := collectStream(t, ModelOptions{IncludePings: false})
		defaultParts := collectStream(t)

		var nonPing []StreamPart
		pingCount := 0
		for _, part := range withPings {
			if _, ok := part.(StreamError); ok {
				t.Fatalf("unexpected StreamError in stream: %#v", part)
			}
			if _, ok := part.(StreamPing); ok {
				pingCount++
				continue
			}
			nonPing = append(nonPing, part)
		}
		if pingCount != 4 {
			t.Fatalf("StreamPing count = %d, want 4 (parts = %#v)", pingCount, withPings)
		}
		if _, ok := withPings[0].(StreamPing); !ok {
			t.Fatalf("first part = %#v, want leading StreamPing", withPings[0])
		}
		if !reflect.DeepEqual(nonPing, withoutPings) {
			t.Fatalf("non-ping parts differ from non-ping stream:\n got: %#v\nwant: %#v", nonPing, withoutPings)
		}
		finish, ok := nonPing[len(nonPing)-1].(StreamFinish)
		if !ok || finish.FinishReason != FinishReasonStop || finish.Usage.InputTokens.Total != 5 || finish.Usage.OutputTokens.Total != 3 {
			t.Fatalf("finish = %#v, want end_turn with input 5 and output 3", nonPing[len(nonPing)-1])
		}

		for _, p := range withoutPings {
			if _, ok := p.(StreamPing); ok {
				t.Fatalf("unexpected StreamPing when IncludePings is false: %#v", withoutPings)
			}
		}
		if !reflect.DeepEqual(withoutPings, defaultParts) {
			t.Fatalf("IncludePings false parts differ from default:\n got: %#v\nwant: %#v", withoutPings, defaultParts)
		}
	})

	t.Run("default parseSSEStream still drops pings", func(t *testing.T) {
		out := make(chan StreamPart, 32)
		parseSSEStreamWithMetadata(t.Context(), strings.NewReader(sse), out, nil, 1024, streamErrorMetadata{})
		close(out)
		for part := range out {
			if _, ok := part.(StreamPing); ok {
				t.Fatalf("unexpected StreamPing without opt-in: %#v", part)
			}
		}
	})
}

func collectStreamParserParts(t *testing.T, sse string, tools []Tool) []StreamPart {
	t.Helper()
	out := make(chan StreamPart)
	go func() {
		defer close(out)
		parseSSEStreamWithTools(context.Background(), strings.NewReader(sse), out, nil, defaultMaxResponseBodyBytes, streamErrorMetadata{}, tools)
	}()
	var parts []StreamPart
	for part := range out {
		parts = append(parts, part)
	}
	return parts
}

func doStreamPartsWithTools(t *testing.T, sse string, tools []Tool) []StreamPart {
	t.Helper()
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return textResponse(http.StatusOK, sse), nil
	}}}).Model("claude-sonnet-5")
	stream, err := model.DoStream(t.Context(), StreamOptions{Tools: tools, MaxTokens: 64})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	defer stream.Cancel()
	var parts []StreamPart
	for part := range stream.Parts {
		parts = append(parts, part)
	}
	return parts
}

func TestStreamMessageStartResumedThinkingInitialText(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","content":[{"type":"thinking","thinking":"initial"}]}}`
	sse := event("message_start", start) +
		event("content_block_delta", `{"index":0,"delta":{"type":"thinking_delta","thinking":" more"}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`) +
		event("message_stop", `{}`)
	parts := collectStreamParserParts(t, sse, nil)
	if len(parts) != 7 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[2].(StreamReasoningStart); !ok {
		t.Fatalf("part 2 = %#v", parts[2])
	}
	first, ok := parts[3].(StreamReasoningDelta)
	if !ok || first.Delta.(ThinkingDelta).Thinking != "initial" {
		t.Fatalf("part 3 = %#v, want initial thinking delta", parts[3])
	}
	second, ok := parts[4].(StreamReasoningDelta)
	if !ok || second.Delta.(ThinkingDelta).Thinking != " more" {
		t.Fatalf("part 4 = %#v, want subsequent thinking delta", parts[4])
	}
	if _, ok := parts[5].(StreamReasoningEnd); !ok {
		t.Fatalf("part 5 = %#v", parts[5])
	}
	if _, ok := parts[6].(StreamFinish); !ok {
		t.Fatalf("part 6 = %#v", parts[6])
	}
}

func TestStreamEagerBlocksDoNotRequireStopBeforeMessageDelta(t *testing.T) {
	eagerTypes := []string{
		"source", "web_search_result", "web_fetch_result", "tool_result", "mcp_tool_result",
		"web_fetch_tool_result", "web_search_tool_result", "code_execution_tool_result",
		"bash_code_execution_tool_result", "text_editor_code_execution_tool_result",
		"tool_search_tool_result", "advisor_tool_result", "fallback", "mcp_tool_listing",
	}
	var contentJSON []string
	for _, typ := range eagerTypes {
		contentJSON = append(contentJSON, `{"type":"`+typ+`"}`)
	}
	tail := event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`) + event("message_stop", `{}`)

	t.Run("message_start eager blocks without any content_block_stop", func(t *testing.T) {
		start := `{"message":{"id":"m","model":"c","content":[` + strings.Join(contentJSON, ",") + `]}}`
		parts := collectStreamParserParts(t, event("message_start", start)+tail, nil)
		last := parts[len(parts)-1]
		if _, ok := last.(StreamFinish); !ok {
			t.Fatalf("terminal part = %#v (all parts = %#v), want StreamFinish", last, parts)
		}
		for _, part := range parts {
			if e, ok := part.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
		}
	})

	t.Run("content_block_start eager blocks without content_block_stop", func(t *testing.T) {
		var sb strings.Builder
		sb.WriteString(event("message_start", `{"message":{"id":"m","model":"c"}}`))
		for i, block := range contentJSON {
			sb.WriteString(event("content_block_start", `{"index":`+strconv.Itoa(i)+`,"content_block":`+block+`}`))
		}
		sb.WriteString(tail)
		parts := collectStreamParserParts(t, sb.String(), nil)
		last := parts[len(parts)-1]
		if _, ok := last.(StreamFinish); !ok {
			t.Fatalf("terminal part = %#v, want StreamFinish", last)
		}
		for _, part := range parts {
			if e, ok := part.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
		}
	})
}

func TestStreamToolsetInputDeltaBufferedAndValidated(t *testing.T) {
	tools := []Tool{{ID: "anthropic.computer_toolset_20260801"}}
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	suffix := event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`) + event("message_stop", `{}`)

	t.Run("deltas buffered into one validated action delta", func(t *testing.T) {
		sse := prefix +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"left_click","toolset_name":"computer"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"coordinate\":[1,"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"2]}"}}`) +
			event("content_block_stop", `{"index":0}`) + suffix
		parts := collectStreamParserParts(t, sse, tools)
		if len(parts) != 7 {
			t.Fatalf("parts = %#v", parts)
		}
		if _, ok := parts[2].(StreamToolInputStart); !ok {
			t.Fatalf("part 2 = %#v, want StreamToolInputStart", parts[2])
		}
		delta, ok := parts[3].(StreamToolInputDelta)
		if !ok || delta.ID != "0" || delta.Delta.(InputJSONDelta).PartialJSON != `{"action":"left_click","coordinate":[1,2]}` {
			t.Fatalf("part 3 = %#v", parts[3])
		}
		if _, ok := parts[4].(StreamToolInputEnd); !ok {
			t.Fatalf("part 4 = %#v, want StreamToolInputEnd", parts[4])
		}
		call, ok := parts[5].(StreamToolCall)
		if !ok || call.ToolName != "left_click" || call.ToolsetName != "computer" || string(call.Input) != `{"action":"left_click","coordinate":[1,2]}` {
			t.Fatalf("part 5 = %#v", parts[5])
		}
		if _, ok := parts[6].(StreamFinish); !ok {
			t.Fatalf("part 6 = %#v, want StreamFinish", parts[6])
		}
	})

	t.Run("zero deltas emits action-only delta", func(t *testing.T) {
		sse := prefix +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c2","name":"screenshot","toolset_name":"computer"}}`) +
			event("content_block_stop", `{"index":0}`) + suffix
		parts := collectStreamParserParts(t, sse, tools)
		if len(parts) != 7 {
			t.Fatalf("parts = %#v", parts)
		}
		delta, ok := parts[3].(StreamToolInputDelta)
		if !ok || delta.Delta.(InputJSONDelta).PartialJSON != `{"action":"screenshot"}` {
			t.Fatalf("part 3 = %#v", parts[3])
		}
		if _, ok := parts[4].(StreamToolInputEnd); !ok {
			t.Fatalf("part 4 = %#v", parts[4])
		}
		if call, ok := parts[5].(StreamToolCall); !ok || string(call.Input) != `{"action":"screenshot"}` {
			t.Fatalf("part 5 = %#v", parts[5])
		}
	})

	t.Run("invalid array delta emits zero StreamToolInputDelta before StreamError", func(t *testing.T) {
		sse := prefix +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c3","name":"screenshot","toolset_name":"computer"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"[1,2]"}}`) +
			event("content_block_stop", `{"index":0}`) + suffix
		parts := collectStreamParserParts(t, sse, tools)
		for _, part := range parts {
			switch part.(type) {
			case StreamToolInputDelta:
				t.Fatalf("emitted raw unvalidated StreamToolInputDelta: %#v", part)
			case StreamToolInputEnd:
				t.Fatalf("emitted StreamToolInputEnd on invalid toolset input: %#v", part)
			}
		}
		assertStreamValidationError(t, parts, "Invalid toolset member input: expected an object.")
	})
}

func TestStreamToolsetNullAndMessageStartObjectInput(t *testing.T) {
	tools := []Tool{{ID: "anthropic.computer_toolset_20260801"}}
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	tail := event("message_delta", `{"delta":{"stop_reason":"tool_use"}}`) + event("message_stop", `{}`)

	cases := []struct {
		name string
		sse  string
		want string
	}{
		{
			name: "content_block_start explicit input null",
			sse: prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":null}}`) +
				event("content_block_stop", `{"index":0}`) + tail,
			want: "Invalid toolset member input: expected an object.",
		},
		{
			name: "streamed null delta",
			sse: prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":" null "}}`) +
				event("content_block_stop", `{"index":0}`) + tail,
			want: "Invalid toolset member input: expected an object.",
		},
		{
			name: "message_start toolset explicit input null",
			sse:  event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":null}]}}`) + tail,
			want: "Invalid toolset member input: expected an object.",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parts := collectStreamParserParts(t, tc.sse, tools)
			assertStreamValidationError(t, parts, tc.want)
			for _, part := range parts {
				if delta, ok := part.(StreamToolInputDelta); ok && tc.name == "streamed null delta" {
					t.Fatalf("streamed null emitted tool input delta: %#v", delta)
				}
			}
		})
	}

	t.Run("message_start regular tool_use input must be object when present", func(t *testing.T) {
		for _, badInput := range []string{`[1,2]`, `"str"`, `42`, `true`} {
			sse := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"r1","name":"fn","input":`+badInput+`}]}}`) + tail
			parts := collectStreamParserParts(t, sse, nil)
			if _, ok := parts[len(parts)-1].(StreamError); !ok {
				t.Fatalf("input %s accepted in message_start: %#v", badInput, parts)
			}
		}
		// Explicit null for a regular tool defaults to {} (like upstream part.input ?? {}).
		sse := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"r1","name":"fn","input":null}]}}`) + tail
		parts := collectStreamParserParts(t, sse, nil)
		last := parts[len(parts)-1]
		if _, ok := last.(StreamFinish); !ok {
			t.Fatalf("regular null input parts = %#v", parts)
		}
		for _, part := range parts {
			if call, ok := part.(StreamToolCall); ok && string(call.Input) != `{}` {
				t.Fatalf("regular null input = %s, want {}", call.Input)
			}
		}
	})
}

func TestStreamMCPToolListing(t *testing.T) {
	block := `{"type":"mcp_tool_listing","mcp_server_name":"github","tools":[{"name":"search_repos","description":"Search"}]}`
	assertListing := func(t *testing.T, parts []StreamPart) {
		t.Helper()
		found := false
		for _, part := range parts {
			switch p := part.(type) {
			case StreamRaw:
				if listing, ok := p.Event.(MCPToolListingContent); ok {
					found = true
					if listing.MCPServerName != "github" || len(listing.Tools) != 1 || listing.Tools[0]["name"] != "search_repos" {
						t.Fatalf("listing = %#v", listing)
					}
				}
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		if !found {
			t.Fatalf("no MCPToolListingContent StreamRaw in %#v", parts)
		}
		if _, ok := parts[len(parts)-1].(StreamFinish); !ok {
			t.Fatalf("last part = %#v, want StreamFinish", parts[len(parts)-1])
		}
	}

	tail := event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`) + event("message_stop", `{}`)
	t.Run("content_block_start via DoStream without content_block_stop", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"claude-sonnet-5"}}`) +
			event("content_block_start", `{"index":0,"content_block":`+block+`}`) + tail
		assertListing(t, doStreamPartsWithTools(t, sse, nil))
	})
	t.Run("message_start via DoStream", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"claude-sonnet-5","content":[`+block+`]}}`) + tail
		assertListing(t, doStreamPartsWithTools(t, sse, nil))
	})
}

func TestStreamCleanEOFEmitInterruptedOrError(t *testing.T) {
	assertInterrupted := func(t *testing.T, parts []StreamPart) {
		t.Helper()
		for _, part := range parts {
			if e, ok := part.(StreamError); ok {
				t.Fatalf("unexpected StreamError on clean EOF after output: %v", e.Err)
			}
		}
		finish, ok := parts[len(parts)-1].(StreamFinish)
		if !ok || finish.FinishReason != FinishReasonInterrupted {
			t.Fatalf("terminal part = %#v, want StreamFinish{FinishReasonInterrupted}", parts[len(parts)-1])
		}
	}

	t.Run("clean EOF after text delta via parser and DoStream", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"claude-sonnet-5","usage":{"input_tokens":7}}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"hello"}}`)
		parts := collectStreamParserParts(t, sse, nil)
		assertInterrupted(t, parts)
		if parts[len(parts)-1].(StreamFinish).Usage.InputTokens.Total != 7 {
			t.Fatalf("interrupted usage = %#v", parts[len(parts)-1])
		}
		assertInterrupted(t, doStreamPartsWithTools(t, sse, nil))
	})

	t.Run("clean EOF after tool call and after partial tool delta", func(t *testing.T) {
		afterCall := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"t1","name":"fn"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"a\":1}"}}`) +
			event("content_block_stop", `{"index":0}`)
		assertInterrupted(t, collectStreamParserParts(t, afterCall, nil))
		assertInterrupted(t, doStreamPartsWithTools(t, afterCall, nil))

		partialDelta := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"t2","name":"fn"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}`)
		assertInterrupted(t, collectStreamParserParts(t, partialDelta, nil))
	})

	t.Run("clean EOF after message_delta before message_stop uses merged usage", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c","usage":{"input_tokens":5}}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"hi"}}`) +
			event("content_block_stop", `{"index":0}`) +
			event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`)
		parts := collectStreamParserParts(t, sse, nil)
		assertInterrupted(t, parts)
		usage := parts[len(parts)-1].(StreamFinish).Usage
		if usage.InputTokens.Total != 5 || usage.OutputTokens.Total != 3 {
			t.Fatalf("merged interrupted usage = %#v", usage)
		}
	})

	t.Run("clean EOF without output still StreamError UnexpectedEOF", func(t *testing.T) {
		cases := map[string]string{
			"empty stream":       "",
			"message_start only": event("message_start", `{"message":{"id":"m","model":"c","usage":{"input_tokens":5}}}`),
			"ping only":          event("ping", `{}`) + event("message_start", `{"message":{"id":"m","model":"c"}}`) + event("ping", `{}`),
			"text_start only": event("message_start", `{"message":{"id":"m","model":"c"}}`) +
				event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`),
			"empty text delta": event("message_start", `{"message":{"id":"m","model":"c"}}`) +
				event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":""}}`),
		}
		for name, sse := range cases {
			t.Run(name, func(t *testing.T) {
				parts := collectStreamParserParts(t, sse, nil)
				if _, ok := parts[len(parts)-1].(StreamFinish); ok {
					t.Fatalf("unexpected StreamFinish without output: %#v", parts)
				}
				streamErr, ok := parts[len(parts)-1].(StreamError)
				if !ok || !errors.Is(streamErr.Err, io.ErrUnexpectedEOF) {
					t.Fatalf("terminal part = %#v, want StreamError wrapping io.ErrUnexpectedEOF", parts[len(parts)-1])
				}
				var apiErr *APICallError
				if !errors.As(streamErr.Err, &apiErr) || !strings.Contains(apiErr.Message, "anthropic stream ended before message_stop") {
					t.Fatalf("error = %#v", streamErr.Err)
				}
				// Also verify DoStream preserves the empty-stream StreamError.
				doParts := doStreamPartsWithTools(t, sse, nil)
				if _, ok := doParts[len(doParts)-1].(StreamError); !ok {
					t.Fatalf("DoStream terminal = %#v, want StreamError", doParts[len(doParts)-1])
				}
			})
		}
	})

	t.Run("transport errors still StreamError even after output", func(t *testing.T) {
		data := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"partial"}}`)
		for _, cause := range []error{io.ErrUnexpectedEOF, errors.New("connection reset by peer")} {
			out := make(chan StreamPart, 16)
			parseSSEStreamWithLimit(t.Context(), &bytesThenErrorReader{data: []byte(data), err: cause}, out, nil, 4096)
			close(out)
			var parts []StreamPart
			for part := range out {
				parts = append(parts, part)
			}
			last := parts[len(parts)-1]
			streamErr, ok := last.(StreamError)
			if !ok || !errors.Is(streamErr.Err, cause) {
				t.Fatalf("cause %v: terminal = %#v, want StreamError", cause, last)
			}
		}
	})

	t.Run("complete message_stop is not interrupted", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"done"}}`) +
			event("content_block_stop", `{"index":0}`) +
			event("message_delta", `{"delta":{"stop_reason":"end_turn"}}`) +
			event("message_stop", `{}`)
		parts := collectStreamParserParts(t, sse, nil)
		finishes := 0
		for _, part := range parts {
			if f, ok := part.(StreamFinish); ok {
				finishes++
				if f.FinishReason != FinishReasonStop {
					t.Fatalf("finish reason = %q, want stop", f.FinishReason)
				}
			}
		}
		if finishes != 1 {
			t.Fatalf("finishes = %d, parts = %#v", finishes, parts)
		}
	})
}

func TestStreamMaxTokensFinalizesOpenClientToolCalls(t *testing.T) {
	tailStop := event("message_stop", `{}`)

	t.Run("partial JSON preserved", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call_1","name":"search","caller":{"type":"code_execution_20260120","tool_id":"srv_1"}}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"hel"}}`) +
			event("message_delta", `{"delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":64}}`) +
			tailStop
		for _, parts := range [][]StreamPart{collectStreamParserParts(t, sse, nil), doStreamPartsWithTools(t, sse, nil)} {
			var calls []StreamToolCall
			var finishes []StreamFinish
			endsBeforeCall := false
			for i, part := range parts {
				switch p := part.(type) {
				case StreamToolInputEnd:
					if i+1 < len(parts) {
						if _, ok := parts[i+1].(StreamToolCall); ok {
							endsBeforeCall = true
						}
					}
				case StreamToolCall:
					calls = append(calls, p)
				case StreamFinish:
					finishes = append(finishes, p)
				case StreamError:
					t.Fatalf("unexpected StreamError: %v", p.Err)
				}
			}
			if len(calls) != 1 || !endsBeforeCall {
				t.Fatalf("calls = %#v endsBeforeCall=%v (all parts = %#v)", calls, endsBeforeCall, parts)
			}
			if calls[0].ToolCallID != "call_1" || calls[0].ToolName != "search" || string(calls[0].Input) != `{"query":"hel` || calls[0].ProviderExecuted {
				t.Fatalf("call = %#v", calls[0])
			}
			if json.Valid(calls[0].Input) {
				t.Fatalf("expected unterminated partial JSON to be preserved verbatim, got valid JSON %s", calls[0].Input)
			}
			if calls[0].Caller == nil || calls[0].Caller.ToolID != "srv_1" {
				t.Fatalf("call caller = %#v", calls[0].Caller)
			}
			if len(finishes) != 1 || finishes[0].FinishReason != FinishReasonLength || finishes[0].Usage.OutputTokens.Total != 64 {
				t.Fatalf("finishes = %#v", finishes)
			}
		}
	})

	t.Run("no deltas defaults to empty object", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call_empty","name":"ping"}}`) +
			event("message_delta", `{"delta":{"stop_reason":"max_tokens"}}`) + tailStop
		parts := collectStreamParserParts(t, sse, nil)
		var calls []StreamToolCall
		for _, part := range parts {
			switch p := part.(type) {
			case StreamToolCall:
				calls = append(calls, p)
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		if len(calls) != 1 || string(calls[0].Input) != `{}` {
			t.Fatalf("calls = %#v (parts = %#v)", calls, parts)
		}
		if finish := parts[len(parts)-1].(StreamFinish); finish.FinishReason != FinishReasonLength {
			t.Fatalf("finish = %#v", finish)
		}
	})

	t.Run("multiple open client tools finalized in ascending index order", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":3,"content_block":{"type":"tool_use","id":"third","name":"c"}}`) +
			event("content_block_start", `{"index":1,"content_block":{"type":"tool_use","id":"first","name":"a"}}`) +
			event("message_delta", `{"delta":{"stop_reason":"max_tokens"}}`) + tailStop
		parts := collectStreamParserParts(t, sse, nil)
		var ids []string
		for _, part := range parts {
			if call, ok := part.(StreamToolCall); ok {
				ids = append(ids, call.ToolCallID)
			}
		}
		if !reflect.DeepEqual(ids, []string{"first", "third"}) {
			t.Fatalf("finalized order = %v, want [first third]", ids)
		}
	})

	t.Run("end_turn with open client tool still errors", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call_open","name":"fn"}}`) +
			event("message_delta", `{"delta":{"stop_reason":"end_turn"}}`) + tailStop
		parts := collectStreamParserParts(t, sse, nil)
		last := parts[len(parts)-1]
		streamErr, ok := last.(StreamError)
		if !ok || !strings.Contains(streamErr.Err.Error(), "message_delta with active content blocks") {
			t.Fatalf("terminal = %#v, want message_delta with active content blocks error", last)
		}
		for _, part := range parts {
			if _, ok := part.(StreamToolCall); ok {
				t.Fatalf("unexpected StreamToolCall on end_turn open block: %#v", part)
			}
		}
	})

	t.Run("max_tokens does not finalize provider or toolset blocks", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"server_tool_use","id":"srv_1","name":"web_search"}}`) +
			event("message_delta", `{"delta":{"stop_reason":"max_tokens"}}`) + tailStop
		parts := collectStreamParserParts(t, sse, nil)
		if _, ok := parts[len(parts)-1].(StreamError); !ok {
			t.Fatalf("expected active content block error for open server_tool_use, got %#v", parts)
		}
	})
}
