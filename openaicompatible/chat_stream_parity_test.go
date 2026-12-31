package openaicompatible

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestToolCallArgStateStructuralTracking(t *testing.T) {
	t.Run("nested object with escaped quotes and braces in strings", func(t *testing.T) {
		var st toolCallArgState
		st.append(`{"a": "hello } \" \\\" [world]", `)
		if st.complete || st.invalid {
			t.Fatalf("unexpected state mid-object: %+v", st)
		}
		st.append(`"b": [1, {"c": 2}]}`)
		if !st.complete || st.invalid {
			t.Fatalf("expected complete=true invalid=false, got %+v", st)
		}
		st.append("  \n\t ")
		if !st.complete || st.invalid {
			t.Fatalf("trailing whitespace should keep complete=true: %+v", st)
		}
	})

	t.Run("trailing non-whitespace invalidates completed state", func(t *testing.T) {
		var st toolCallArgState
		st.append(`{"a":1}`)
		if !st.complete {
			t.Fatalf("expected complete before trailing garbage: %+v", st)
		}
		st.append(`extra`)
		if st.complete || !st.invalid {
			t.Fatalf("expected complete=false invalid=true, got %+v", st)
		}
	})

	t.Run("array structured value", func(t *testing.T) {
		var st toolCallArgState
		st.append("  [1, ")
		if st.complete || st.invalid {
			t.Fatalf("unexpected state mid-array: %+v", st)
		}
		st.append("2]")
		if !st.complete || st.invalid {
			t.Fatalf("expected complete array: %+v", st)
		}
	})

	t.Run("scalar JSON is not structured", func(t *testing.T) {
		for _, scalar := range []string{"123", `"hello"`, "true", "null"} {
			var st toolCallArgState
			st.append(scalar)
			if st.complete || !st.invalid {
				t.Fatalf("scalar %q: got complete=%v invalid=%v, want false/true", scalar, st.complete, st.invalid)
			}
		}
	})

	t.Run("startsWithStructuredValue", func(t *testing.T) {
		cases := []struct {
			in   string
			want bool
		}{
			{"{", true},
			{"  \n\t{", true},
			{"[1]", true},
			{"  [", true},
			{"", false},
			{"   ", false},
			{"123", false},
			{`"str"`, false},
			{"extra", false},
		}
		for _, tc := range cases {
			if got := startsWithStructuredValue(tc.in); got != tc.want {
				t.Errorf("startsWithStructuredValue(%q) = %v, want %v", tc.in, got, tc.want)
			}
		}
	})
}

func TestChatStreamIDLessReusedIndexSplitsCompletedCall(t *testing.T) {
	var seq atomic.Int32
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":\"NYC\"}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://example.test",
		Name:    "acme",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
		GenerateID: func() string {
			return "gen-" + itoa(int(seq.Add(1)))
		},
	})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if e, ok := p.(StreamError); ok {
			t.Fatalf("unexpected StreamError: %v", e.Err)
		}
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 2 {
		t.Fatalf("got %d tool calls, want 2: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolCallID == "" || toolCalls[1].ToolCallID == "" || toolCalls[0].ToolCallID == toolCalls[1].ToolCallID {
		t.Fatalf("expected distinct non-empty tool call IDs, got %q and %q", toolCalls[0].ToolCallID, toolCalls[1].ToolCallID)
	}
	if string(toolCalls[0].Input) != `{"city":"SF"}` {
		t.Fatalf("toolCalls[0] = %+v", toolCalls[0])
	}
	if string(toolCalls[1].Input) != `{"city":"NYC"}` {
		t.Fatalf("toolCalls[1] = %+v", toolCalls[1])
	}
}

func TestChatStreamIDLessReusedIndexHeaderThenArgs(t *testing.T) {
	var seq atomic.Int32
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":""}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"LA\"}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://example.test",
		Name:    "acme",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
		GenerateID: func() string {
			return "gen-" + itoa(int(seq.Add(1)))
		},
	})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 2 {
		t.Fatalf("got %d tool calls, want 2: %+v", len(toolCalls), toolCalls)
	}
	if string(toolCalls[0].Input) != `{"city":"SF"}` || string(toolCalls[1].Input) != `{"city":"LA"}` {
		t.Fatalf("unexpected tool calls: %+v", toolCalls)
	}
}

func TestChatStreamIDLessReusedIndexDifferentNameSplitsZeroArgCall(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_time","arguments":""}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 2 {
		t.Fatalf("got %d tool calls, want 2: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolName != "get_time" || string(toolCalls[0].Input) != `{}` {
		t.Fatalf("toolCalls[0] = %+v", toolCalls[0])
	}
	if toolCalls[1].ToolName != "weather" || string(toolCalls[1].Input) != `{"city":"SF"}` {
		t.Fatalf("toolCalls[1] = %+v", toolCalls[1])
	}
	if toolCalls[0].ToolCallID == "" || toolCalls[1].ToolCallID == "" || toolCalls[0].ToolCallID == toolCalls[1].ToolCallID {
		t.Fatalf("expected distinct non-empty IDs: %q vs %q", toolCalls[0].ToolCallID, toolCalls[1].ToolCallID)
	}
}

func TestChatStreamRepeatedNameMidObjectDoesNotFalselySplit(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":""}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"loc\":"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"city\":\"SF\"}}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if e, ok := p.(StreamError); ok {
			t.Fatalf("unexpected StreamError: %v", e.Err)
		}
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 1 {
		t.Fatalf("got %d tool calls, want 1: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolCallID != "call-1" || string(toolCalls[0].Input) != `{"loc":{"city":"SF"}}` {
		t.Fatalf("toolCalls[0] = %+v", toolCalls[0])
	}
}

func TestChatStreamDuplicateWireIDAndDuplicateGenerateIDRemainUnique(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"dup-id","function":{"name":"a","arguments":"{\"x\":1}"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":1,"id":"dup-id","function":{"name":"b","arguments":"{\"y\":2}"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":2,"id":"   ","function":{"name":"c","arguments":"{\"z\":3}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL:    "https://example.test",
		Name:       "acme",
		Fetch:      f,
		Retry:      &RetryOptions{MaxRetries: 0},
		GenerateID: func() string { return "dup-id" }, // always collides!
	})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 3 {
		t.Fatalf("got %d tool calls, want 3: %+v", len(toolCalls), toolCalls)
	}
	seen := map[string]bool{}
	for _, tc := range toolCalls {
		if tc.ToolCallID == "" {
			t.Fatalf("empty ToolCallID in %+v", tc)
		}
		if seen[tc.ToolCallID] {
			t.Fatalf("duplicate emitted ToolCallID %q in %+v", tc.ToolCallID, toolCalls)
		}
		seen[tc.ToolCallID] = true
	}
}

func TestChatStreamDeferredFunctionNameBuffering(t *testing.T) {
	t.Run("name arrives after partial args and thought signature", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"arguments":"{\"city\":\""}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"SF\"}"},"extra_content":{"google":{"thought_signature":"sig-late"}}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 {
			t.Fatalf("got %d tool calls, want 1", len(toolCalls))
		}
		if toolCalls[0].ToolCallID != "call-1" || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"city":"SF"}` {
			t.Fatalf("toolCall = %+v", toolCalls[0])
		}
		if toolCalls[0].ProviderMetadata == nil || toolCalls[0].ProviderMetadata["acme"].(map[string]any)["thoughtSignature"] != "sig-late" {
			t.Fatalf("thoughtSignature not preserved: %#v", toolCalls[0].ProviderMetadata)
		}
	})

	t.Run("name arrives after complete args", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"arguments":"{\"city\":\"SF\"}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather"}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"city":"SF"}` {
			t.Fatalf("toolCalls = %+v", toolCalls)
		}
	})

	t.Run("blank name continuation and unmatched empty delta ignored", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"   ","arguments":""}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":"{\"a\":"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"   ","arguments":"1}"}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"a":1}` {
			t.Fatalf("toolCalls = %+v", toolCalls)
		}
	})
}

func TestChatStreamDeterministicFlushOrdering(t *testing.T) {
	t.Run("all indexed calls sort by index then seq", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":2,"id":"c2","function":{"name":"fn2","arguments":"{}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0a","function":{"name":"fn0a","arguments":"{}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","function":{"name":"fn1","arguments":"{}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0b","function":{"name":"fn0b","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var ids []string
		for _, p := range parts {
			if tc, ok := p.(StreamToolCall); ok {
				ids = append(ids, tc.ToolCallID)
			}
		}
		want := []string{"c0a", "c0b", "c1", "c2"}
		if len(ids) != len(want) {
			t.Fatalf("ids = %v, want %v", ids, want)
		}
		for i := range want {
			if ids[i] != want[i] {
				t.Fatalf("ids = %v, want %v", ids, want)
			}
		}
	})

	t.Run("mixed indexed and unindexed calls preserve creation order", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":2,"id":"first","function":{"name":"fn1","arguments":"{}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"id":"second","function":{"name":"fn2","arguments":"{}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"third","function":{"name":"fn3","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var ids []string
		for _, p := range parts {
			if tc, ok := p.(StreamToolCall); ok {
				ids = append(ids, tc.ToolCallID)
			}
		}
		want := []string{"first", "second", "third"}
		if len(ids) != len(want) {
			t.Fatalf("ids = %v, want %v", ids, want)
		}
		for i := range want {
			if ids[i] != want[i] {
				t.Fatalf("ids = %v, want %v", ids, want)
			}
		}
	})
}

func TestChatStreamRefusalsAndDeferredFinishReason(t *testing.T) {
	t.Run("refusal in same chunk as finish_reason stop maps to content-filter", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"reasoning":"checking policy"}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":"I cannot assist with that."},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var events []string
		var finish *StreamFinish
		for i := range parts {
			switch p := parts[i].(type) {
			case StreamReasoningStart:
				events = append(events, "reasoning-start")
			case StreamReasoningDelta:
				events = append(events, "reasoning-delta:"+p.Text)
			case StreamReasoningEnd:
				events = append(events, "reasoning-end")
			case StreamTextStart:
				events = append(events, "text-start:"+p.ID)
			case StreamTextDelta:
				events = append(events, "text-delta:"+p.Text)
			case StreamTextEnd:
				events = append(events, "text-end:"+p.ID)
			case StreamFinish:
				finish = &p
			}
		}
		wantEvents := []string{
			"reasoning-start",
			"reasoning-delta:checking policy",
			"reasoning-end",
			"text-start:txt-0",
			"text-delta:I cannot assist with that.",
			"text-end:txt-0",
		}
		if len(events) != len(wantEvents) {
			t.Fatalf("events = %v, want %v", events, wantEvents)
		}
		for i := range wantEvents {
			if events[i] != wantEvents[i] {
				t.Fatalf("event[%d] = %q, want %q (all: %v)", i, events[i], wantEvents[i], events)
			}
		}
		if finish == nil || finish.FinishReason.Unified != "content-filter" || finish.FinishReason.Raw != "stop" {
			t.Fatalf("finish = %#v, want Unified=content-filter Raw=stop", finish)
		}
	})

	t.Run("content and refusal share single txt-0 block", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"Sorry. "}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":"Cannot comply."},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		textStarts, textEnds := 0, 0
		var text string
		var finish *StreamFinish
		for i := range parts {
			switch p := parts[i].(type) {
			case StreamTextStart:
				textStarts++
			case StreamTextDelta:
				text += p.Text
			case StreamTextEnd:
				textEnds++
			case StreamFinish:
				finish = &p
			}
		}
		if textStarts != 1 || textEnds != 1 {
			t.Fatalf("textStarts=%d textEnds=%d, want 1/1", textStarts, textEnds)
		}
		if text != "Sorry. Cannot comply." {
			t.Fatalf("text = %q", text)
		}
		if finish == nil || finish.FinishReason.Unified != "content-filter" || finish.FinishReason.Raw != "stop" {
			t.Fatalf("finish = %#v", finish)
		}
	})

	t.Run("non-string refusals ignored tolerantly", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"ok","refusal":false}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":null}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":123}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":{"code":"x"}},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var finish *StreamFinish
		for i := range parts {
			switch p := parts[i].(type) {
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			case StreamFinish:
				finish = &p
			}
		}
		if finish == nil || finish.FinishReason.Unified != "stop" || finish.FinishReason.Raw != "stop" {
			t.Fatalf("finish = %#v, want stop/stop", finish)
		}
	})

	t.Run("refusal with non-stop finish_reason preserves mapped finish reason", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"refusal":"Cannot..."},"finish_reason":"length"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var finish *StreamFinish
		for i := range parts {
			if f, ok := parts[i].(StreamFinish); ok {
				finish = &f
			}
		}
		if finish == nil || finish.FinishReason.Unified != "length" || finish.FinishReason.Raw != "length" {
			t.Fatalf("finish = %#v, want length/length", finish)
		}
	})
}

func TestChatStreamDefersMetadataPastEmptyPlaceholderChunks(t *testing.T) {
	t.Run("placeholder chunk skipped until real metadata arrives", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"choices":[],"created":0,"id":"","model":"","object":""}`).
			add(`{"id":"chat-real","created":1700000000,"model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var metas []StreamResponseMetadata
		for _, p := range parts {
			if m, ok := p.(StreamResponseMetadata); ok {
				metas = append(metas, m)
			}
		}
		if len(metas) != 1 {
			t.Fatalf("got %d StreamResponseMetadata parts, want 1: %+v", len(metas), metas)
		}
		wantTS := time.Unix(1700000000, 0)
		if metas[0].ID != "chat-real" || metas[0].ModelID != "gpt-4o" || metas[0].Timestamp == nil || !metas[0].Timestamp.Equal(wantTS) {
			t.Fatalf("metadata = %+v", metas[0])
		}
		if result.Response.ID != "chat-real" || result.Response.ModelID != "gpt-4o" || result.Response.Timestamp == nil || !result.Response.Timestamp.Equal(wantTS) {
			t.Fatalf("result.Response = %+v", result.Response)
		}
	})

	t.Run("created zero ignored when id or model present", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-2","created":0,"model":"gpt-4o","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var metas []StreamResponseMetadata
		for _, p := range parts {
			if m, ok := p.(StreamResponseMetadata); ok {
				metas = append(metas, m)
			}
		}
		if len(metas) != 1 {
			t.Fatalf("got %d StreamResponseMetadata parts, want 1", len(metas))
		}
		if metas[0].ID != "chat-2" || metas[0].ModelID != "gpt-4o" || metas[0].Timestamp != nil {
			t.Fatalf("metadata = %+v, want nil timestamp for created=0", metas[0])
		}
		if result.Response.Timestamp != nil {
			t.Fatalf("result.Response.Timestamp = %v, want nil", result.Response.Timestamp)
		}
	})
}

func TestChatStreamClosesTextBeforeReasoningDelta(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"first"}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"reasoning":"thought"}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"second"},"finish_reason":"stop"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var events []string
	for _, p := range parts {
		switch p := p.(type) {
		case StreamTextStart:
			events = append(events, "text-start:"+p.ID)
		case StreamTextDelta:
			events = append(events, "text-delta:"+p.Text)
		case StreamTextEnd:
			events = append(events, "text-end:"+p.ID)
		case StreamReasoningStart:
			events = append(events, "reasoning-start:"+p.ID)
		case StreamReasoningDelta:
			events = append(events, "reasoning-delta:"+p.Text)
		case StreamReasoningEnd:
			events = append(events, "reasoning-end:"+p.ID)
		}
	}
	want := []string{
		"text-start:txt-0",
		"text-delta:first",
		"text-end:txt-0",
		"reasoning-start:reasoning-0",
		"reasoning-delta:thought",
		"reasoning-end:reasoning-0",
		"text-start:txt-0",
		"text-delta:second",
		"text-end:txt-0",
	}
	if len(events) != len(want) {
		t.Fatalf("events = %v, want %v", events, want)
	}
	for i := range want {
		if events[i] != want[i] {
			t.Fatalf("event[%d] = %q, want %q (all: %v)", i, events[i], want[i], events)
		}
	}
}

func TestChatStreamTransformRequestBodyWithWarnings(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}`).
		done().build())}}
	fallbackCalled := false
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://example.test",
		Name:    "acme",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
		TransformRequestBody: func(body map[string]any) map[string]any {
			fallbackCalled = true
			return body
		},
		TransformRequestBodyWithWarnings: func(body map[string]any, warnings *[]Warning) map[string]any {
			if body["stream"] != true {
				t.Errorf("expected stream=true before transform, got %v", body["stream"])
			}
			body["custom_flag"] = true
			*warnings = append(*warnings, Warning{Type: "other", Message: "transformed streaming request"})
			return body
		},
	})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	if fallbackCalled {
		t.Fatal("TransformRequestBody should not be called when TransformRequestBodyWithWarnings is set")
	}
	body := decodeRequestBody(t, result.Request.Body)
	if body["custom_flag"] != true {
		t.Fatalf("custom_flag not set in request body: %#v", body)
	}
	if len(parts) == 0 {
		t.Fatal("no stream parts")
	}
	start, ok := parts[0].(StreamStart)
	if !ok {
		t.Fatalf("first part = %T, want StreamStart", parts[0])
	}
	if len(start.Warnings) != 1 || start.Warnings[0].Message != "transformed streaming request" {
		t.Fatalf("StreamStart.Warnings = %#v", start.Warnings)
	}
}

type signalingCloseBody struct {
	io.ReadCloser
	once   sync.Once
	closed chan struct{}
}

func (b *signalingCloseBody) Close() error {
	err := b.ReadCloser.Close()
	b.once.Do(func() { close(b.closed) })
	return err
}

func TestChatStreamCancelWithoutDrainingClosesBodyAndExits(t *testing.T) {
	body := &signalingCloseBody{
		ReadCloser: io.NopCloser(strings.NewReader(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"hello"}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}`).
			done().build())),
		closed: make(chan struct{}),
	}
	resp := &http.Response{StatusCode: 200, Header: http.Header{}, Body: body}
	f := &recordingFetcher{responses: []*http.Response{resp}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})

	ctx, cancel := context.WithCancel(context.Background())
	result, err := p.Chat("m").DoStream(ctx, StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}

	// Cancel without ever reading from result.Stream.
	cancel()

	select {
	case <-body.closed:
	case <-time.After(2 * time.Second):
		t.Fatal("response body was not closed when context canceled without draining stream")
	}

	select {
	case _, ok := <-result.Stream:
		if ok {
			t.Fatal("expected result.Stream to be closed after producer exited")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("producer goroutine did not close result.Stream after cancellation")
	}
}

func TestChatStreamCancelMidToolCallDoesNotFlushOrError(t *testing.T) {
	pr, pw := io.Pipe()
	body := &signalingCloseBody{ReadCloser: pr, closed: make(chan struct{})}
	resp := &http.Response{StatusCode: 200, Header: http.Header{}, Body: body}
	f := &recordingFetcher{responses: []*http.Response{resp}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	result, err := p.Chat("m").DoStream(ctx, StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}

	writerDone := make(chan struct{})
	go func() {
		defer close(writerDone)
		_, _ = io.WriteString(pw, "data: {\"id\":\"chat-1\",\"created\":10,\"model\":\"gpt\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"function\":{\"name\":\"weather\",\"arguments\":\"\"}}]}}]}\n\n")
		_, _ = io.WriteString(pw, "data: {\"id\":\"chat-1\",\"created\":10,\"model\":\"gpt\",\"choices\":[{\"delta\":{\"content\":\"buffered\"}}]}\n\n")
	}()

	// Reading the marker delta proves the empty-arg tool call chunk before it
	// has already been buffered in state.toolTracker.
	for part := range result.Stream {
		if td, ok := part.(StreamTextDelta); ok && td.Text == "buffered" {
			break
		}
	}

	cancel()
	_ = pw.Close()
	<-writerDone

	for part := range result.Stream {
		switch p := part.(type) {
		case StreamToolCall:
			t.Fatalf("canceled stream must not flush/execute buffered tool call: %+v", p)
		case StreamToolInputStart, StreamToolInputDelta, StreamToolInputEnd:
			t.Fatalf("canceled stream must not emit tool input events: %T %+v", p, p)
		case StreamError:
			t.Fatalf("canceled stream must not emit StreamError: %v", p.Err)
		case StreamFinish:
			t.Fatalf("canceled stream must not emit StreamFinish: %+v", p)
		}
	}

	select {
	case <-body.closed:
	case <-time.After(2 * time.Second):
		t.Fatal("response body not closed after mid-tool-call cancellation")
	}
}

func TestChatStreamInterleavedDuplicateWireIDAcrossIndices(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"dup","function":{"name":"alpha","arguments":"{\"a\":"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":1,"id":"dup","function":{"name":"beta","arguments":"{\"b\":"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"dup","function":{"arguments":"1}"}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":1,"id":"dup","function":{"arguments":"2}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if e, ok := p.(StreamError); ok {
			t.Fatalf("unexpected StreamError: %v", e.Err)
		}
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 2 {
		t.Fatalf("got %d tool calls, want 2: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolCallID == "" || toolCalls[1].ToolCallID == "" || toolCalls[0].ToolCallID == toolCalls[1].ToolCallID {
		t.Fatalf("expected distinct non-empty IDs, got %q and %q", toolCalls[0].ToolCallID, toolCalls[1].ToolCallID)
	}
	if toolCalls[0].ToolName != "alpha" || string(toolCalls[0].Input) != `{"a":1}` {
		t.Fatalf("toolCalls[0] = %+v", toolCalls[0])
	}
	if toolCalls[1].ToolName != "beta" || string(toolCalls[1].Input) != `{"b":2}` {
		t.Fatalf("toolCalls[1] = %+v", toolCalls[1])
	}
}

func TestChatStreamLateThoughtSignatureAndNameEchoNoPhantomCall(t *testing.T) {
	t.Run("late thought_signature with omitted arguments attaches to existing call", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather"},"extra_content":{"google":{"thought_signature":"sig-late"}}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 {
			t.Fatalf("got %d tool calls, want 1 (no phantom call): %+v", len(toolCalls), toolCalls)
		}
		if toolCalls[0].ToolCallID != "call-1" || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"city":"SF"}` {
			t.Fatalf("toolCall = %+v", toolCalls[0])
		}
		if toolCalls[0].ProviderMetadata == nil || toolCalls[0].ProviderMetadata["acme"].(map[string]any)["thoughtSignature"] != "sig-late" {
			t.Fatalf("thoughtSignature not attached: %#v", toolCalls[0].ProviderMetadata)
		}
	})

	t.Run("late thought_signature with empty arguments on matching wire ID attaches to existing call", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":""},"extra_content":{"google":{"thought_signature":"sig-empty-args"}}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 {
			t.Fatalf("got %d tool calls, want 1: %+v", len(toolCalls), toolCalls)
		}
		if toolCalls[0].ProviderMetadata == nil || toolCalls[0].ProviderMetadata["acme"].(map[string]any)["thoughtSignature"] != "sig-empty-args" {
			t.Fatalf("thoughtSignature not attached: %#v", toolCalls[0].ProviderMetadata)
		}
	})

	t.Run("final chunk echoing id and name with omitted arguments does not fabricate phantom call", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]}}]}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather"}}]},"finish_reason":"tool_calls"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var toolCalls []StreamToolCall
		for _, p := range parts {
			if e, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError: %v", e.Err)
			}
			if tc, ok := p.(StreamToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		if len(toolCalls) != 1 {
			t.Fatalf("got %d tool calls, want 1 (no phantom call): %+v", len(toolCalls), toolCalls)
		}
		if toolCalls[0].ToolCallID != "call-1" || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"city":"SF"}` {
			t.Fatalf("toolCall = %+v", toolCalls[0])
		}
	})
}

func TestChatStreamBreakOnFinishReadsResponseProviderMetadataRaceFree(t *testing.T) {
	for i := 0; i < 50; i++ {
		extractor := &testStreamMetadataExtractor{
			build: func() ProviderMetadata {
				return ProviderMetadata{"acme": map[string]any{"extracted": "ok"}}
			},
		}
		metaExt := &recordingMetadataExtractor{streamExtractor: extractor}
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{"completion_tokens_details":{"accepted_prediction_tokens":3}}}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}, MetadataExtractor: metaExt})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		var sawFinish bool
		for part := range result.Stream {
			if _, ok := part.(StreamFinish); ok {
				sawFinish = true
				break
			}
		}
		if !sawFinish {
			t.Fatal("did not receive StreamFinish")
		}
		meta := result.Response.ProviderMetadata
		if meta == nil {
			t.Fatal("result.Response.ProviderMetadata is nil upon StreamFinish")
		}
		inner, ok := meta["acme"].(map[string]any)
		if !ok || inner["extracted"] != "ok" || inner["acceptedPredictionTokens"] != 3 {
			t.Fatalf("result.Response.ProviderMetadata = %#v", meta)
		}
	}
}

func TestChatStreamDeferredIDAfterPlaceholderThoughtSignature(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"sig-early"}}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"weather","arguments":"{\"city\":\"SF\"}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if e, ok := p.(StreamError); ok {
			t.Fatalf("unexpected StreamError: %v", e.Err)
		}
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	if len(toolCalls) != 1 {
		t.Fatalf("got %d tool calls, want 1: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolCallID != "call-1" || toolCalls[0].ToolName != "weather" || string(toolCalls[0].Input) != `{"city":"SF"}` {
		t.Fatalf("toolCall = %+v", toolCalls[0])
	}
	if toolCalls[0].ProviderMetadata == nil || toolCalls[0].ProviderMetadata["acme"].(map[string]any)["thoughtSignature"] != "sig-early" {
		t.Fatalf("thoughtSignature not preserved: %#v", toolCalls[0].ProviderMetadata)
	}
}

func TestChatStreamDifferentWireNameSplitsWhitespaceIncompleteArgs(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"get_time","arguments":" "}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":""}}]}}]}`).
		add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"SF\"}"}}]},"finish_reason":"tool_calls"}]}`).
		done().build())}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(result.Stream)
	var toolCalls []StreamToolCall
	for _, p := range parts {
		if tc, ok := p.(StreamToolCall); ok {
			toolCalls = append(toolCalls, tc)
		}
	}
	var weatherCall *StreamToolCall
	for i := range toolCalls {
		if toolCalls[i].ToolName == "get_time" && string(toolCalls[i].Input) == ` {"city":"SF"}` {
			t.Fatalf("weather arguments were merged into get_time: %+v", toolCalls[i])
		}
		if toolCalls[i].ToolName == "weather" {
			weatherCall = &toolCalls[i]
		}
	}
	if weatherCall == nil {
		t.Fatalf("expected weather tool call to be emitted, got %+v", toolCalls)
	}
	if string(weatherCall.Input) != `{"city":"SF"}` {
		t.Fatalf("weather input = %q, want {\"city\":\"SF\"}", string(weatherCall.Input))
	}
}

func TestChatStreamNoUsageChunkDoesNotFabricateZeroUsage(t *testing.T) {
	t.Run("no usage field in stream", func(t *testing.T) {
		convertCalled := false
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
			ConvertUsage: func(OpenAICompatibleTokenUsage) Usage {
				convertCalled = true
				return Usage{InputTokens: TokenCounts{Total: intPtr(42)}}
			},
		})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var finish *StreamFinish
		for i := range parts {
			if f, ok := parts[i].(StreamFinish); ok {
				finish = &f
			}
		}
		if finish == nil {
			t.Fatal("no StreamFinish")
		}
		if convertCalled {
			t.Fatal("ConvertUsage must not be called when no usage chunk arrived")
		}
		if finish.Usage.InputTokens.Total != nil || finish.Usage.InputTokens.NoCache != nil || finish.Usage.OutputTokens.Total != nil || finish.Usage.Raw != nil {
			t.Fatalf("expected empty Usage{} with nil pointers, got %+v", finish.Usage)
		}
	})

	t.Run("explicit null or malformed usage does not fabricate zero usage", func(t *testing.T) {
		convertCalled := false
		f := &recordingFetcher{responses: []*http.Response{sseResponse(sse().
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{"content":"hi"}}],"usage":null}`).
			add(`{"id":"chat-1","created":10,"model":"gpt","choices":[{"delta":{},"finish_reason":"stop"}],"usage":"bad"}`).
			done().build())}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
			ConvertUsage: func(OpenAICompatibleTokenUsage) Usage {
				convertCalled = true
				return Usage{InputTokens: TokenCounts{Total: intPtr(42)}}
			},
		})
		result, err := p.Chat("m").DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}}})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(result.Stream)
		var finish *StreamFinish
		for i := range parts {
			if f, ok := parts[i].(StreamFinish); ok {
				finish = &f
			}
		}
		if finish == nil {
			t.Fatal("no StreamFinish")
		}
		if convertCalled {
			t.Fatal("ConvertUsage must not be called when usage is null or invalid")
		}
		if finish.Usage.InputTokens.Total != nil || finish.Usage.OutputTokens.Total != nil || finish.Usage.Raw != nil {
			t.Fatalf("expected empty Usage{} with nil pointers, got %+v", finish.Usage)
		}
	})
}
