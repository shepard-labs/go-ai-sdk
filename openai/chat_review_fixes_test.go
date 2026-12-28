package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

func chatReviewStreamResp(sseBody string) *httpStreamResponse {
	return &httpStreamResponse{
		Headers: http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:    io.NopCloser(strings.NewReader(sseBody)),
	}
}

// failAfterReader yields data once and then fails with err (instead of EOF).
type failAfterReader struct {
	data string
	err  error
	sent bool
}

func (r *failAfterReader) Read(p []byte) (int, error) {
	if !r.sent {
		r.sent = true
		return copy(p, r.data), nil
	}
	if r.err != nil {
		return 0, r.err
	}
	return 0, io.EOF
}

func TestNormalizeOpenAIJSONSchemaCycleAndPropertyNames(t *testing.T) {
	t.Run("self-referencing schema map returns InvalidPromptError", func(t *testing.T) {
		root := map[string]any{"type": "object"}
		root["properties"] = map[string]any{"self": root}
		_, _, err := normalizeOpenAIJSONSchema(root)
		var promptErr InvalidPromptError
		if !errors.As(err, &promptErr) {
			t.Fatalf("expected InvalidPromptError, got %T: %v", err, err)
		}
		if promptErr.Message != "cyclic JSON schema" {
			t.Errorf("Message = %q, want cyclic JSON schema", promptErr.Message)
		}
	})

	t.Run("mutual pointer recursion returns InvalidPromptError", func(t *testing.T) {
		a := map[string]any{"type": "object"}
		b := map[string]any{"type": "object"}
		a["not"] = b
		b["not"] = a
		root := map[string]any{
			"$defs":      map[string]any{"a": a, "b": b},
			"properties": map[string]any{"x": a},
		}
		_, _, err := normalizeOpenAIJSONSchema(root)
		var promptErr InvalidPromptError
		if !errors.As(err, &promptErr) {
			t.Fatalf("expected InvalidPromptError for cycle, got %T: %v", err, err)
		}
	})

	t.Run("shared non-cyclic map in two branches is not a cycle", func(t *testing.T) {
		shared := map[string]any{"type": "string", "pattern": "^(?=a)a"}
		root := map[string]any{
			"type":       "object",
			"properties": map[string]any{"a": shared, "b": shared},
		}
		outAny, warnings, err := normalizeOpenAIJSONSchema(root)
		if err != nil {
			t.Fatalf("unexpected error for shared non-cyclic map: %v", err)
		}
		out := outAny.(map[string]any)
		props := out["properties"].(map[string]any)
		for _, k := range []string{"a", "b"} {
			if _, has := props[k].(map[string]any)["pattern"]; has {
				t.Errorf("%s: lookaround pattern should be stripped: %v", k, props[k])
			}
		}
		if !findChatWarning(warnings, "compatibility", "JSON Schema pattern with regex lookaround") {
			t.Errorf("expected lookaround warning, got %+v", warnings)
		}
	})

	t.Run("propertyNames validation matches upstream", func(t *testing.T) {
		for _, bad := range []any{
			true,
			false,
			map[string]any{"type": "number"},
			map[string]any{"type": "object"},
			map[string]any{"type": []string{"string"}},
		} {
			_, _, err := normalizeOpenAIJSONSchema(map[string]any{"propertyNames": bad})
			var unsupported UnsupportedFunctionalityError
			if !errors.As(err, &unsupported) {
				t.Errorf("propertyNames=%v: expected UnsupportedFunctionalityError, got %T: %v", bad, err, err)
				continue
			}
			if unsupported.Functionality != "propertyNames JSON Schema keyword with non-string type" {
				t.Errorf("Functionality = %q", unsupported.Functionality)
			}
		}

		for _, okPN := range []any{
			map[string]any{"type": "string", "pattern": "^[a-z]+$"},
			map[string]any{"pattern": "^[a-z]+$"}, // omitted type
			map[string]any{"type": nil},           // null type treated as omitted
		} {
			outAny, warnings, err := normalizeOpenAIJSONSchema(map[string]any{"propertyNames": okPN})
			if err != nil {
				t.Errorf("propertyNames=%v: unexpected error: %v", okPN, err)
				continue
			}
			if _, has := outAny.(map[string]any)["propertyNames"]; has {
				t.Errorf("propertyNames should be stripped: %v", outAny)
			}
			if !findChatWarning(warnings, "compatibility", "JSON Schema propertyNames") {
				t.Errorf("expected compatibility warning for propertyNames=%v: %+v", okPN, warnings)
			}
		}
	})

	t.Run("errors propagate through chat response_format and function tools", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-4o"}
		_, err := m.buildChatRequest(GenerateOptions{
			StructuredOutput: &StructuredOutput{
				Name:   "Bad",
				Schema: map[string]any{"type": "object", "propertyNames": map[string]any{"type": "integer"}},
			},
		})
		var unsupported UnsupportedFunctionalityError
		if !errors.As(err, &unsupported) {
			t.Errorf("response_format: expected UnsupportedFunctionalityError, got %T: %v", err, err)
		}

		cyclic := map[string]any{"type": "object"}
		cyclic["items"] = cyclic
		_, err = m.buildChatRequest(GenerateOptions{
			Tools: []openaicompatible.Tool{{
				Type: "function", Name: "f",
				InputSchema: cyclic,
			}},
		})
		var promptErr InvalidPromptError
		if !errors.As(err, &promptErr) {
			t.Errorf("function tool schema: expected InvalidPromptError, got %T: %v", err, err)
		}
	})
}

func TestProcessSSEStreamErrorsAndPartialBuffer(t *testing.T) {
	boom := errors.New("stream connection reset")
	reader := &failAfterReader{
		data: "data: {\"ok\":1}\n\ndata: {\"partial\":",
		err:  boom,
	}
	var chunks []string
	err := processSSEStream(reader, func(b []byte) bool {
		chunks = append(chunks, string(b))
		return true
	})
	if !errors.Is(err, boom) {
		t.Fatalf("processSSEStream error = %v, want %v", err, boom)
	}
	if !reflect.DeepEqual(chunks, []string{`{"ok":1}`}) {
		t.Fatalf("chunks = %q; leftover unconfirmed buf must not be dispatched", chunks)
	}

	t.Run("clean EOF dispatches trailing buffer and returns nil", func(t *testing.T) {
		var chunks []string
		err := processSSEStream(strings.NewReader("data: {\"tail\":1}"), func(b []byte) bool {
			chunks = append(chunks, string(b))
			return true
		})
		if err != nil || !reflect.DeepEqual(chunks, []string{`{"tail":1}`}) {
			t.Fatalf("err = %v, chunks = %v", err, chunks)
		}
	})

	t.Run("onChunk false stops and returns nil", func(t *testing.T) {
		calls := 0
		err := processSSEStream(strings.NewReader("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"), func(b []byte) bool {
			calls++
			return false
		})
		if err != nil || calls != 1 {
			t.Fatalf("err = %v, calls = %d, want nil and 1", err, calls)
		}
	})
}

func TestChatStreamScannerErrorAndCancellationDoNotFinalize(t *testing.T) {
	ssePrefix := "data: {\"id\":\"r1\",\"model\":\"gpt-4o\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"run\",\"arguments\":\"{\\\"a\\\":1}\"}}]}}]}\n\n"

	collect := func(ctx context.Context, reader io.Reader) []StreamPart {
		m := &openaiChatLanguageModel{modelID: "gpt-4o"}
		resp := &httpStreamResponse{Headers: http.Header{}, Body: io.NopCloser(reader)}
		parts := make(chan StreamPart, 64)
		m.runChatStream(ctx, resp, parts, &StreamResponse{}, nil, StreamOptions{})
		var out []StreamPart
		for p := range parts {
			out = append(out, p)
		}
		return out
	}

	assertAborted := func(t *testing.T, parts []StreamPart, wantErr error) {
		t.Helper()
		gotError := false
		for _, p := range parts {
			switch part := p.(type) {
			case StreamToolCall:
				t.Errorf("unexpected StreamToolCall emitted on aborted stream: %+v", part)
			case StreamFinish:
				t.Errorf("unexpected StreamFinish emitted on aborted stream: %+v", part)
			case StreamError:
				if wantErr != nil && errors.Is(part.Err, wantErr) {
					gotError = true
				}
			}
		}
		if !gotError {
			t.Errorf("expected StreamError matching %v, got parts: %+v", wantErr, parts)
		}
	}

	t.Run("scanner error surfaces StreamError without tool finalization", func(t *testing.T) {
		boom := errors.New("mid-stream tcp reset")
		parts := collect(t.Context(), &failAfterReader{data: ssePrefix, err: boom})
		assertAborted(t, parts, boom)
	})

	t.Run("context cancellation surfaces StreamError without tool finalization", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		parts := collect(ctx, strings.NewReader(ssePrefix))
		assertAborted(t, parts, context.Canceled)
	})
}

func TestCompletionStreamScannerErrorAndCancellationDoNotFinish(t *testing.T) {
	ssePrefix := "data: {\"choices\":[{\"text\":\"hello\"}]}\n\n"

	collect := func(ctx context.Context, reader io.Reader) []StreamPart {
		m := &openaiCompletionLanguageModel{modelID: "gpt-3.5-turbo-instruct"}
		resp := &httpStreamResponse{Headers: http.Header{}, Body: io.NopCloser(reader)}
		parts := make(chan StreamPart, 64)
		m.runCompletionStream(ctx, resp, parts, &StreamResponse{}, nil)
		var out []StreamPart
		for p := range parts {
			out = append(out, p)
		}
		return out
	}

	boom := errors.New("completion stream reset")
	for _, tc := range []struct {
		name string
		ctx  context.Context
		r    io.Reader
		want error
	}{
		{"scanner error", t.Context(), &failAfterReader{data: ssePrefix, err: boom}, boom},
		{"canceled context", func() context.Context { ctx, cancel := context.WithCancel(t.Context()); cancel(); return ctx }(), strings.NewReader(ssePrefix), context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parts := collect(tc.ctx, tc.r)
			gotError := false
			for _, p := range parts {
				switch part := p.(type) {
				case StreamFinish:
					t.Errorf("StreamFinish must not be emitted on aborted stream")
				case StreamError:
					if errors.Is(part.Err, tc.want) {
						gotError = true
					}
				}
			}
			if !gotError {
				t.Errorf("expected StreamError matching %v, got %+v", tc.want, parts)
			}
		})
	}
}

func TestChatStreamLogprobsNonObjectAndArrayTypes(t *testing.T) {
	sse := strings.Join([]string{
		`data: {"id":"r1","model":"gpt-4o","choices":[{"delta":{"content":"a"},"logprobs":[]}]}`,
		``,
		`data: {"id":"r1","model":"gpt-4o","choices":[{"delta":{"content":"b"},"logprobs":false}]}`,
		``,
		`data: {"id":"r1","model":"gpt-4o","choices":[{"delta":{"content":"c"},"logprobs":{"content":[{"token":"c","logprob":-0.1}]}}]}`,
		``,
		`data: [DONE]`,
		``,
		``,
	}, "\n")
	m := &openaiChatLanguageModel{modelID: "gpt-4o"}
	resp := chatReviewStreamResp(sse)
	parts := make(chan StreamPart, 64)
	m.runChatStream(t.Context(), resp, parts, &StreamResponse{}, nil, StreamOptions{})

	var finish *StreamFinish
	for p := range parts {
		switch part := p.(type) {
		case StreamError:
			t.Fatalf("unexpected StreamError for benign logprobs shapes: %v", part.Err)
		case StreamFinish:
			finish = &part
		}
	}
	if finish == nil {
		t.Fatal("expected StreamFinish")
	}
	om, ok := finish.ProviderMetadata["openai"].(map[string]any)
	if !ok {
		t.Fatalf("expected openai provider metadata, got %v", finish.ProviderMetadata)
	}
	lp, ok := om["logprobs"].([]any)
	if !ok || len(lp) != 1 {
		t.Fatalf("expected []any of 1 logprob entry, got %T: %#v", om["logprobs"], om["logprobs"])
	}
	entry, ok := lp[0].(map[string]any)
	if !ok || entry["token"] != "c" {
		t.Errorf("logprob entry type/value mismatch (want map[string]any like non-stream): %#v", lp[0])
	}

	// Explicitly empty content array reports an empty non-nil array.
	sseEmpty := "data: {\"id\":\"r1\",\"model\":\"gpt-4o\",\"choices\":[{\"delta\":{},\"logprobs\":{\"content\":[]}}]}\n\ndata: [DONE]\n\n"
	parts2 := make(chan StreamPart, 64)
	m.runChatStream(t.Context(), chatReviewStreamResp(sseEmpty), parts2, &StreamResponse{}, nil, StreamOptions{})
	foundEmpty := false
	for p := range parts2 {
		if f, ok := p.(StreamFinish); ok {
			om := f.ProviderMetadata["openai"].(map[string]any)
			if arr, ok := om["logprobs"].([]any); ok && len(arr) == 0 {
				foundEmpty = true
			}
		}
	}
	if !foundEmpty {
		t.Errorf("expected explicitly empty logprobs array to be reported as empty []any")
	}
}

func TestParseChatResponseMetadataWithoutUsage(t *testing.T) {
	for _, body := range []string{
		`{"id":"chat-nousage","model":"gpt-4o","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop","logprobs":{"content":[{"token":"hi"}]}}]}`,
		`{"id":"chat-nullusage","model":"gpt-4o","usage":null,"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop","logprobs":{"refusal":[{"token":"no"}]}}]}`,
	} {
		m := &openaiChatLanguageModel{modelID: "gpt-4o"}
		res, err := m.parseChatResponse([]byte(body), nil, nil)
		if err != nil {
			t.Fatalf("parseChatResponse: %v", err)
		}
		om, ok := res.ProviderMetadata["openai"].(map[string]any)
		if !ok {
			t.Fatalf("expected ProviderMetadata[openai] without usage, got %v", res.ProviderMetadata)
		}
		if om["responseId"] == "" || om["modelId"] != "gpt-4o" {
			t.Errorf("responseId/modelId missing: %v", om)
		}
		lp, ok := om["logprobs"].([]any)
		if !ok || len(lp) != 1 {
			t.Errorf("logprobs = %#v, want 1-entry []any", om["logprobs"])
		}
		if _, has := om["acceptedPredictionTokens"]; has {
			t.Errorf("acceptedPredictionTokens must not be present without usage details: %v", om)
		}
	}
}

func TestChatReasoningFunctionToolsRequireNoneOrError(t *testing.T) {
	fnTool := openaicompatible.Tool{Type: "function", Name: "f", InputSchema: map[string]any{"type": "object"}}

	t.Run("gpt-5.5 with function tools forces none since supported", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-5.5"}
		cfg, err := m.buildChatRequest(GenerateOptions{Tools: []openaicompatible.Tool{fnTool}})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if cfg.Body["reasoning_effort"] != "none" {
			t.Errorf("reasoning_effort = %v, want none", cfg.Body["reasoning_effort"])
		}
	})

	t.Run("gpt-6-astra with function tools errors when none unsupported", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-6-astra"}
		_, err := m.buildChatRequest(GenerateOptions{Tools: []openaicompatible.Tool{fnTool}})
		var unsupported UnsupportedFunctionalityError
		if !errors.As(err, &unsupported) {
			t.Fatalf("expected UnsupportedFunctionalityError, got %T: %v", err, err)
		}
		want := "function tools with gpt-6-astra in the Chat Completions API; use the Responses API instead"
		if unsupported.Functionality != want {
			t.Errorf("Functionality = %q, want %q", unsupported.Functionality, want)
		}
	})

	t.Run("explicit provider reasoningEffort bypasses forced none check", func(t *testing.T) {
		m := &openaiChatLanguageModel{modelID: "gpt-6-astra"}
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
	})
}

func TestChatMessageNameNilIgnoredAndWarningsPropagate(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "gpt-4o"}

	t.Run("nil name is ignored on messages and tool results", func(t *testing.T) {
		cfg, err := m.buildChatRequest(GenerateOptions{
			Messages: []Message{
				SystemMessage{Content: "sys", ProviderOptions: ProviderMetadata{"openai": map[string]any{"name": nil}}},
				UserMessage{
					Content:         []UserContent{TextContent{Text: "hi"}},
					ProviderOptions: ProviderMetadata{"openai": map[string]any{"name": nil}},
				},
				ToolMessage{Content: []ToolContent{
					ToolResultContent{ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID:      "tc1",
						Output:          ToolResultOutput{Type: "text", Value: "ok"},
						ProviderOptions: ProviderMetadata{"openai": map[string]any{"name": nil}},
					}},
				}},
			},
		})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		for _, w := range cfg.Warnings {
			if strings.Contains(w.Feature, "message name") {
				t.Errorf("unexpected name warning for nil name: %+v", w)
			}
		}
		msgs := cfg.Body["messages"].([]map[string]any)
		for i, msg := range msgs {
			if _, has := msg["name"]; has {
				t.Errorf("message %d has name key despite nil name: %v", i, msg)
			}
		}
	})

	t.Run("invalid name warnings propagate from buildChatRequest", func(t *testing.T) {
		cfg, err := m.buildChatRequest(GenerateOptions{
			Messages: []Message{
				SystemMessage{Content: "sys", ProviderOptions: ProviderMetadata{"openai": map[string]any{"name": 42}}},
			},
		})
		if err != nil {
			t.Fatalf("buildChatRequest: %v", err)
		}
		if !findChatWarning(cfg.Warnings, "unsupported", "message name") {
			t.Errorf("expected unsupported message name warning in buildChatRequest warnings, got %+v", cfg.Warnings)
		}
		toolCfg, err := m.buildChatRequest(GenerateOptions{
			Messages: []Message{
				ToolMessage{Content: []ToolContent{
					ToolResultContent{ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID:      "tc1",
						Output:          ToolResultOutput{Type: "text", Value: "ok"},
						ProviderOptions: ProviderMetadata{"openai": map[string]any{"name": "tool-name"}},
					}},
				}},
			},
		})
		if err != nil {
			t.Fatalf("buildChatRequest tool name: %v", err)
		}
		if !findChatWarning(toolCfg.Warnings, "unsupported", "message name on tool messages") {
			t.Errorf("expected tool message name warning, got %+v", toolCfg.Warnings)
		}
	})
}

func TestChatToolCallArgumentsLargeNumbers(t *testing.T) {
	cases := map[string]string{
		`1e400`:       `{}`,
		`{"a":1e400}`: `{"a":1e400}`, // valid JSON object; float64 overflow must not reject it
		`  {"b":2} `:  `  {"b":2} `,
		`[1,2]`:       `{}`,
		`"str"`:       `{}`,
		`true`:        `{}`,
		`null`:        `{}`,
		``:            `{}`,
		`{bad`:        `{}`,
	}
	for in, want := range cases {
		if got := chatToolCallArguments(json.RawMessage(in)); got != want {
			t.Errorf("chatToolCallArguments(%q) = %q, want %q", in, got, want)
		}
	}
}

type testValMarshaler string

func (m testValMarshaler) MarshalJSON() ([]byte, error) {
	return json.Marshal(string(m))
}

func TestStringifyJSONValueParityAndFallback(t *testing.T) {
	t.Run("strings are always JSON-quoted", func(t *testing.T) {
		for _, in := range []string{`"hello"`, `123`, `{"a":1}`, `plain string`} {
			got := stringifyJSONValue(in)
			var roundTrip string
			if err := json.Unmarshal([]byte(got), &roundTrip); err != nil || roundTrip != in {
				t.Errorf("stringifyJSONValue(%q) = %s; want JSON string decoding back to %q (err=%v)", in, got, in, err)
			}
		}
	})

	t.Run("stdlib marshal honors tags omitempty RawMessage and nil pointers", func(t *testing.T) {
		type embedded struct {
			Inner string `json:"inner"`
		}
		type payload struct {
			embedded
			Omit  string          `json:"omit,omitempty"`
			Skip  string          `json:"-"`
			Raw   json.RawMessage `json:"raw"`
			Other *int            `json:"other,omitempty"`
		}
		got := stringifyJSONValue(payload{embedded: embedded{Inner: "yes"}, Skip: "no", Raw: json.RawMessage(`{"k":1}`)})
		var m map[string]any
		if err := json.Unmarshal([]byte(got), &m); err != nil {
			t.Fatalf("invalid JSON output %s: %v", got, err)
		}
		if m["inner"] != "yes" || m["raw"].(map[string]any)["k"] != float64(1) {
			t.Errorf("embedded/RawMessage not preserved: %v", m)
		}
		for _, absent := range []string{"omit", "Skip", "other"} {
			if _, has := m[absent]; has {
				t.Errorf("%s should be omitted: %v", absent, m)
			}
		}
	})

	t.Run("cycle fallback handles omitempty typed-nil marshalers and error values", func(t *testing.T) {
		type fallbackStruct struct {
			Empty string `json:"empty,omitempty"`
			Keep  int    `json:"keep,omitempty"`
		}
		var nilMarshaler *testValMarshaler
		m := map[string]any{
			"typedNil": nilMarshaler,
			"err":      errors.New("boom detail"),
			"wrapped":  errors.Join(errors.New("first"), errors.New("second")),
			"st":       fallbackStruct{Keep: 7},
		}
		m["self"] = m
		got := stringifyJSONValue(m)
		var out map[string]any
		if err := json.Unmarshal([]byte(got), &out); err != nil {
			t.Fatalf("invalid JSON %s: %v", got, err)
		}
		if out["self"] != "[Circular]" {
			t.Errorf("self = %v, want [Circular]", out["self"])
		}
		if v, exists := out["typedNil"]; !exists || v != nil {
			t.Errorf("typedNil = %#v (exists=%v), want explicit null", v, exists)
		}
		if out["err"] != "boom detail" {
			t.Errorf("err = %#v, want error message string", out["err"])
		}
		if out["wrapped"] != "first\nsecond" {
			t.Errorf("wrapped = %#v, want joined error message", out["wrapped"])
		}
		st, ok := out["st"].(map[string]any)
		if !ok || st["keep"] != float64(7) {
			t.Errorf("st = %#v, want keep:7", out["st"])
		}
		if _, has := st["empty"]; has {
			t.Errorf("omitempty field should be omitted in fallback: %v", st)
		}
	})
}

func TestChatProviderToolsConvertWebSearchAndMCPWireFields(t *testing.T) {
	t.Run("webSearch maps search_content_types and image_settings via DoGenerate", func(t *testing.T) {
		respBody := `{"id":"r","created":1,"model":"gpt-4o","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`
		f := &recordingFetcher{responses: []*http.Response{response(200, respBody)}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		args := WebSearchArgs{
			SearchContentTypes: []string{"text", "image"},
			ImageSettings:      &WebSearchImageSettings{Caption: boolPtr(true), MaxResults: intPtr(4)},
		}
		res, err := p.Chat("gpt-4o").DoGenerate(t.Context(), GenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:    []openaicompatible.Tool{{Type: "provider", ID: "openai.webSearch", Args: args}},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		body := decodeRequestBody(t, res.Request.Body)
		tools := body["tools"].([]any)
		ws := tools[0].(map[string]any)
		if ws["type"] != "web_search" {
			t.Fatalf("type = %v", ws["type"])
		}
		sct, ok := ws["search_content_types"].([]any)
		if !ok || len(sct) != 2 || sct[0] != "text" || sct[1] != "image" {
			t.Errorf("search_content_types = %#v", ws["search_content_types"])
		}
		if _, has := ws["searchContentTypes"]; has {
			t.Errorf("camelCase searchContentTypes must not be sent: %v", ws)
		}
		is, ok := ws["image_settings"].(map[string]any)
		if !ok || is["caption"] != true || is["max_results"] != float64(4) {
			t.Errorf("image_settings = %#v", ws["image_settings"])
		}
		if _, has := is["maxResults"]; has {
			t.Errorf("camelCase maxResults must not be inside image_settings: %v", is)
		}
	})

	t.Run("mcp maps tunnel_id and omits empty server_url", func(t *testing.T) {
		m := newTestChatModel()
		out, _, err := m.convertProviderTool(Tool{Type: "provider", ID: "openai.mcp", Args: MCPArgs{
			ServerLabel: "srv", TunnelID: stringPtr("tun_123"),
		}})
		if err != nil {
			t.Fatalf("convertProviderTool: %v", err)
		}
		if out["tunnel_id"] != "tun_123" {
			t.Errorf("tunnel_id = %v", out["tunnel_id"])
		}
		if _, has := out["server_url"]; has {
			t.Errorf("server_url should be omitted when tunnelId is used: %v", out)
		}
		if _, has := out["tunnelId"]; has {
			t.Errorf("camelCase tunnelId must not be sent: %v", out)
		}

		out2, _, err := m.convertProviderTool(Tool{Type: "provider", ID: "openai.mcp", Args: map[string]any{
			"serverLabel": "srv", "serverUrl": "",
		}})
		if err != nil {
			t.Fatalf("convertProviderTool empty serverUrl: %v", err)
		}
		if _, has := out2["server_url"]; has {
			t.Errorf("empty server_url should be omitted: %v", out2)
		}
	})

	t.Run("mcp rejects tunnelId combined with serverUrl or connectorId", func(t *testing.T) {
		m := newTestChatModel()
		for _, args := range []any{
			MCPArgs{ServerLabel: "srv", TunnelID: stringPtr("tun_1"), ServerURL: stringPtr("https://example.com/mcp")},
			map[string]any{"serverLabel": "srv", "tunnelId": "tun_1", "connectorId": "conn_1"},
		} {
			_, _, err := m.convertProviderTool(Tool{Type: "provider", ID: "openai.mcp", Args: args})
			var promptErr InvalidPromptError
			if !errors.As(err, &promptErr) {
				t.Errorf("args=%v: expected InvalidPromptError, got %T: %v", args, err, err)
			}
		}
	})
}
