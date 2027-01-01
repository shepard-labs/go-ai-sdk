package google

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

func newSSEHandler(t *testing.T, chunks []string) http.Handler {
	t.Helper()
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		flusher, _ := w.(http.Flusher)
		for _, c := range chunks {
			_, _ = io.WriteString(w, "data: "+c+"\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
	})
}

func collectStream(t *testing.T, parts <-chan StreamPart, timeout time.Duration) []StreamPart {
	t.Helper()
	out := []StreamPart{}
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	for {
		select {
		case p, ok := <-parts:
			if !ok {
				return out
			}
			out = append(out, p)
		case <-deadline.C:
			t.Fatalf("stream channel did not close within %v (collected %d parts)", timeout, len(out))
		}
	}
}

func TestDoStream_TextOnly(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"Hello"}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":" world"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
	})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)
	if len(parts) < 4 {
		t.Fatalf("parts = %d, want >=4: %+v", len(parts), parts)
	}
	if _, ok := parts[0].(StreamStart); !ok {
		t.Errorf("parts[0] = %T, want StreamStart", parts[0])
	}
	if _, ok := parts[len(parts)-1].(StreamFinish); !ok {
		t.Errorf("last = %T, want StreamFinish", parts[len(parts)-1])
	}
	sawText := false
	for _, p := range parts {
		if _, ok := p.(StreamTextDelta); ok {
			sawText = true
		}
	}
	if !sawText {
		t.Errorf("no StreamTextDelta in %+v", parts)
	}
}

func TestDoStream_Reasoning(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"thinking...","thought":true},{"text":"answer"}]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)
	sawReasoningStart := false
	sawReasoningDelta := false
	sawTextStart := false
	sawTextDelta := false
	for _, p := range parts {
		switch p.(type) {
		case StreamReasoningStart:
			sawReasoningStart = true
		case StreamReasoningDelta:
			sawReasoningDelta = true
		case StreamTextStart:
			sawTextStart = true
		case StreamTextDelta:
			sawTextDelta = true
		}
	}
	if !sawReasoningStart || !sawReasoningDelta {
		t.Errorf("missing reasoning events: %+v", parts)
	}
	if !sawTextStart || !sawTextDelta {
		t.Errorf("missing text events: %+v", parts)
	}
}

func TestDoStream_CodeExecution(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"executableCode":{"language":"PYTHON","code":"print(1)"}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"codeExecutionResult":{"outcome":"OUTCOME_OK","output":"1"}}]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)
	var toolCall *StreamToolCall
	var toolResult *StreamToolResult
	for _, p := range parts {
		if tc, ok := p.(StreamToolCall); ok {
			tc := tc
			toolCall = &tc
		}
		if tr, ok := p.(StreamToolResult); ok {
			tr := tr
			toolResult = &tr
		}
	}
	if toolCall == nil {
		t.Fatalf("no StreamToolCall: %+v", parts)
	}
	if toolCall.ToolCall.ToolName != "code_execution" {
		t.Errorf("ToolName = %q", toolCall.ToolCall.ToolName)
	}
	if !toolCall.ToolCall.ProviderExecuted {
		t.Errorf("expected ProviderExecuted true")
	}
	if toolResult == nil {
		t.Fatalf("no StreamToolResult: %+v", parts)
	}
	if toolResult.ToolResult.ToolCallID != toolCall.ToolCall.ToolCallID {
		t.Errorf("result id %q != call id %q", toolResult.ToolResult.ToolCallID, toolCall.ToolCall.ToolCallID)
	}
}

func TestDoStream_FunctionCall_StreamingChunk(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"f1","name":"get_weather","args":{},"partialArgs":[{"jsonPath":"city","stringValue":"San ","willContinue":true}]}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"f1","name":"get_weather","args":{},"partialArgs":[{"jsonPath":"city","stringValue":"Francisco"}]}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	if err != nil {
		t.Fatalf("DoStream: %v", err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)
	var deltas []string
	var toolCall *StreamToolCall
	for _, p := range parts {
		switch v := p.(type) {
		case StreamToolInputDelta:
			deltas = append(deltas, v.Delta)
		case StreamToolCall:
			tc := v
			toolCall = &tc
		}
	}
	if toolCall == nil {
		t.Fatalf("no StreamToolCall: %+v", parts)
	}
	if string(toolCall.ToolCall.Input) != `{"city":"San Francisco"}` {
		t.Errorf("Input = %s, want %q", toolCall.ToolCall.Input, `{"city":"San Francisco"}`)
	}
	if len(deltas) < 2 {
		t.Errorf("expected >=2 deltas, got %d: %+v", len(deltas), deltas)
	}
}

func TestDoStream_FunctionCall_Complete(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"f1","name":"sum","args":{"a":1,"b":2}}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	parts := collectStream(t, res.Stream, 2*time.Second)
	var sawStart, sawDelta, sawEnd, sawCall bool
	for _, p := range parts {
		switch p.(type) {
		case StreamToolInputStart:
			sawStart = true
		case StreamToolInputDelta:
			sawDelta = true
		case StreamToolInputEnd:
			sawEnd = true
		case StreamToolCall:
			sawCall = true
		}
	}
	if !sawStart || !sawDelta || !sawEnd || !sawCall {
		t.Errorf("missing events: %+v", parts)
	}
}

func TestDoStream_FunctionCall_NoArgs(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"f1","name":"ping"}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	parts := collectStream(t, res.Stream, 2*time.Second)
	var sawStart, sawEnd, sawCall bool
	var toolCall *StreamToolCall
	for _, p := range parts {
		switch v := p.(type) {
		case StreamToolInputStart:
			sawStart = true
		case StreamToolInputEnd:
			sawEnd = true
		case StreamToolCall:
			tc := v
			toolCall = &tc
			sawCall = true
		}
	}
	if !sawStart || !sawEnd || !sawCall {
		t.Errorf("missing events: %+v", parts)
	}
	if toolCall == nil {
		t.Fatalf("no StreamToolCall: %+v", parts)
	}
	if string(toolCall.ToolCall.Input) != "{}" {
		t.Errorf("Input = %s, want {}", toolCall.ToolCall.Input)
	}
}

func TestDoStream_ServerToolCall(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"toolCall":{"toolType":"google_search","id":"sc1","args":{"q":"weather"}}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"toolResponse":{"toolType":"google_search","id":"sc1","response":{"results":["sunny"]}}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	parts := collectStream(t, res.Stream, 2*time.Second)
	var call *StreamToolCall
	var result *StreamToolResult
	for _, p := range parts {
		if v, ok := p.(StreamToolCall); ok {
			c := v
			call = &c
		}
		if v, ok := p.(StreamToolResult); ok {
			r := v
			result = &r
		}
	}
	if call == nil {
		t.Fatalf("no tool call: %+v", parts)
	}
	if !call.ToolCall.Dynamic {
		t.Errorf("expected Dynamic=true")
	}
	if result == nil {
		t.Fatalf("no tool result: %+v", parts)
	}
	if result.ToolResult.ToolCallID != call.ToolCall.ToolCallID {
		t.Errorf("result id %q != call id %q", result.ToolResult.ToolCallID, call.ToolCall.ToolCallID)
	}
}

func TestDoStream_Sources(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"hi"}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example","title":"A"}},{"web":{"uri":"https://a.example","title":"A dup"}},{"image":{"sourceUri":"https://i.example/x.png","title":"I"}},{"retrievedContext":{"uri":"https://r.example/p.pdf","title":"R"}},{"maps":{"uri":"https://m.example","title":"M"}}]}}]}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[]},"finishReason":"STOP"}]}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	parts := collectStream(t, res.Stream, 2*time.Second)
	urls := map[string]int{}
	for _, p := range parts {
		if v, ok := p.(StreamSource); ok {
			urls[v.Source.URL]++
		}
	}
	if len(urls) != 4 {
		t.Errorf("unique sources = %d, want 4: %+v", len(urls), urls)
	}
	if urls["https://a.example"] != 1 {
		t.Errorf("dedup failed: %+v", urls)
	}
}

func TestDoStream_StreamRaw(t *testing.T) {
	raw := `{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]}`
	p := newTestProvider(t, newSSEHandler(t, []string{raw}))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{
		IncludeRawChunks: true,
		GenerateOptions:  GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	parts := collectStream(t, res.Stream, 2*time.Second)
	sawRaw := false
	for _, p := range parts {
		if v, ok := p.(StreamRaw); ok {
			sawRaw = true
			if !strings.Contains(string(v.Raw), "STOP") {
				t.Errorf("raw missing STOP: %q", v.Raw)
			}
			if v.Decoded == nil {
				t.Errorf("raw.Decoded is nil")
			}
		}
	}
	if !sawRaw {
		t.Errorf("no StreamRaw: %+v", parts)
	}
}

func TestDoStream_AbortDuringStream(t *testing.T) {
	p := newTestProvider(t, newSSEHandler(t, []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"hi"}]}}]}`,
	}))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	ctx, cancel := context.WithCancel(context.Background())
	res, _ := lm.DoStream(ctx, StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	cancel()
	parts := collectStream(t, res.Stream, 1*time.Second)
	_ = parts
}

func TestDoStream_MalformedSSE(t *testing.T) {
	p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		_, _ = io.WriteString(w, "data: {not-json}\n\n")
		flusher, _ := w.(http.Flusher)
		if flusher != nil {
			flusher.Flush()
		}
		_, _ = io.WriteString(w, `data: {"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`+"\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, _ := lm.DoStream(context.Background(), StreamOptions{GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}}})
	parts := collectStream(t, res.Stream, 2*time.Second)
	var finish *StreamFinish
	for _, p := range parts {
		if v, ok := p.(StreamFinish); ok {
			f := v
			finish = &f
		}
	}
	if finish == nil {
		t.Fatalf("no StreamFinish after malformed chunk: %+v", parts)
	}
}

func TestWave3B_MidStreamErrorWithRPCMapping(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"partial"}]}}]}`,
		`{"error":{"status":"UNAVAILABLE","message":"overloaded","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo"}]}}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)
	var streamErr StreamError
	var finish StreamFinish
	foundErr, foundFinish := false, false
	for _, pt := range parts {
		if e, ok := pt.(StreamError); ok {
			streamErr = e
			foundErr = true
		}
		if f, ok := pt.(StreamFinish); ok {
			finish = f
			foundFinish = true
		}
	}
	if !foundErr || !foundFinish {
		t.Fatalf("expected StreamError and StreamFinish, got %+v", parts)
	}
	var apiErr *APICallError
	if !errors.As(streamErr.Err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", streamErr.Err, streamErr.Err)
	}
	if apiErr.Status != 503 || !apiErr.Retryable {
		t.Errorf("apiErr = status %d retryable %v, want 503 true", apiErr.Status, apiErr.Retryable)
	}
	if len(apiErr.Details) != 1 {
		t.Errorf("apiErr.Details = %+v, want 1 item", apiErr.Details)
	}
	if finish.FinishReason.Unified != "error" {
		t.Errorf("finishReason = %+v, want error", finish.FinishReason)
	}
}

func TestWave3B_StreamOrderingAndStandaloneSignature(t *testing.T) {
	chunks := []string{
		`{"responseId":"resp-1","modelVersion":"gemini-3-flash","candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"before"},{"functionCall":{"id":"fc-1","name":"lookup","args":{"q":"hi"}},"thoughtSignature":"sig-fc"},{"text":"","thoughtSignature":"sig-empty"},{"text":"after"}]},"finishReason":"STOP"}]}`,
		`{"responseId":"resp-1","modelVersion":"gemini-3-flash"}`,
	}
	p := newTestProvider(t, newSSEHandler(t, chunks))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini3FlashPreview}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)

	respMetaCount := 0
	var seq []string
	sawEmptySig := false
	for _, pt := range parts {
		switch v := pt.(type) {
		case StreamResponseMetadata:
			respMetaCount++
			if v.ID != "resp-1" || v.ModelID != "gemini-3-flash" {
				t.Errorf("unexpected response metadata: %+v", v)
			}
		case StreamTextStart:
			seq = append(seq, "text-start")
			if gm, _ := v.ProviderMetadata["google.generative-ai"].(map[string]any); gm["thoughtSignature"] == "sig-empty" {
				sawEmptySig = true
			}
		case StreamTextDelta:
			seq = append(seq, "text:"+v.Text)
			if gm, _ := v.ProviderMetadata["google.generative-ai"].(map[string]any); gm["thoughtSignature"] == "sig-empty" {
				sawEmptySig = true
			}
		case StreamTextEnd:
			seq = append(seq, "text-end")
		case StreamToolCall:
			seq = append(seq, "tool-call:"+v.ToolCall.ToolName)
		case StreamFinish:
			if v.FinishReason.Unified != "tool-calls" {
				t.Errorf("finishReason = %+v, want tool-calls", v.FinishReason)
			}
		}
	}
	if respMetaCount != 1 {
		t.Errorf("StreamResponseMetadata emitted %d times, want 1", respMetaCount)
	}
	if !sawEmptySig {
		t.Errorf("standalone empty signature-bearing part was dropped: %+v", parts)
	}
	// Tool call must appear after "before" text-end and before "after" text-start.
	idxEnd, idxTool, idxAfter := -1, -1, -1
	for i, s := range seq {
		if s == "text-end" && idxEnd == -1 {
			idxEnd = i
		}
		if s == "tool-call:lookup" && idxTool == -1 {
			idxTool = i
		}
		if s == "text:after" && idxAfter == -1 {
			idxAfter = i
		}
	}
	if !(idxEnd >= 0 && idxTool > idxEnd && idxAfter > idxTool) {
		t.Errorf("unexpected event order: %v", seq)
	}
}

func TestWave3B_AccumulatedMetadataAndTerminalPromptBlock(t *testing.T) {
	chunks := []string{
		`{"candidates":[{"index":0,"groundingMetadata":{"groundingChunks":[{"retrievedContext":{"title":"Doc","fileSearchStore":"stores/abc"}}]},"safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"NEGLIGIBLE"}],"finishMessage":"ok"}]}`,
		`{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"prompt unsafe"}}`,
		`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"should not emit"}]}}],"usageMetadata":{"promptTokenCount":9,"totalTokenCount":9}}`,
	}
	p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Gemini-Service-Tier", "flex")
		w.WriteHeader(200)
		for _, c := range chunks {
			_, _ = io.WriteString(w, "data: "+c+"\n\n")
		}
	}))
	lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
	res, err := lm.DoStream(context.Background(), StreamOptions{
		GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	parts := collectStream(t, res.Stream, 2*time.Second)

	sawDocSource := false
	var finish StreamFinish
	for _, pt := range parts {
		switch v := pt.(type) {
		case StreamTextDelta:
			t.Errorf("text emitted after confirmed prompt block: %q", v.Text)
		case StreamSource:
			if v.Source.Type == "document" && v.Source.Filename == "abc" {
				sawDocSource = true
			}
		case StreamFinish:
			finish = v
		}
	}
	if !sawDocSource {
		t.Errorf("expected document source from fileSearchStore without uri")
	}
	if finish.FinishReason.Unified != "content-filter" || finish.FinishReason.Raw != "SAFETY" {
		t.Errorf("finishReason = %+v, want content-filter/SAFETY", finish.FinishReason)
	}
	gm := finish.ProviderMetadata["google"].(map[string]any)
	pf := gm["promptFeedback"].(map[string]any)
	if pf["blockReasonMessage"] != "prompt unsafe" {
		t.Errorf("promptFeedback = %+v", pf)
	}
	if gm["serviceTier"] != "flex" {
		t.Errorf("serviceTier = %v, want flex (header fallback)", gm["serviceTier"])
	}
	if gm["finishMessage"] != "ok" {
		t.Errorf("finishMessage = %v, want ok", gm["finishMessage"])
	}
	if finish.Usage.InputTokens.Total == nil || *finish.Usage.InputTokens.Total != 9 {
		t.Errorf("trailing usage after prompt block lost: %+v", finish.Usage)
	}
}

func TestWave3B_InterruptedOnCleanEOFAndJSONResponseToolUnwrap(t *testing.T) {
	t.Run("clean EOF without finishReason reports interrupted", func(t *testing.T) {
		p := newTestProvider(t, newSSEHandler(t, []string{
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"cut off"}]}}]}`,
		}))
		lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
		res, _ := lm.DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
		})
		parts := collectStream(t, res.Stream, 2*time.Second)
		finish := parts[len(parts)-1].(StreamFinish)
		if finish.FinishReason.Unified != "interrupted" {
			t.Errorf("finishReason = %+v, want interrupted", finish.FinishReason)
		}
	})

	t.Run("streamed json response tool unwrapped into text deltas", func(t *testing.T) {
		p := newTestProvider(t, newSSEHandler(t, []string{
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"ignore me"},{"functionCall":{"name":"json","args":{"k":"v"}}}]},"finishReason":"STOP"}]}`,
		}))
		lm := &googleLanguageModel{provider: p, modelID: "gemini-2.5-flash"}
		res, err := lm.DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{
				ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
				Tools:          []Tool{{Type: "function", Name: "lookup", InputSchema: map[string]any{"type": "object"}}},
				Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(t, res.Stream, 2*time.Second)
		var text strings.Builder
		for _, pt := range parts {
			switch v := pt.(type) {
			case StreamToolCall:
				t.Errorf("internal json tool should not emit StreamToolCall: %+v", v)
			case StreamTextDelta:
				text.WriteString(v.Text)
			}
		}
		if text.String() != `{"k":"v"}` {
			t.Errorf("unwrapped text = %q, want {\"k\":\"v\"}", text.String())
		}
	})
}

func TestWave3B_ParallelServerToolIDAndLongDecodeContinuation(t *testing.T) {
	t.Run("server tool response uses tr.ID directly", func(t *testing.T) {
		p := newTestProvider(t, newSSEHandler(t, []string{
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[
				{"toolCall":{"toolType":"google_search","id":"s1","args":{}}},
				{"toolCall":{"toolType":"google_search","id":"s2","args":{}}},
				{"toolResponse":{"toolType":"google_search","id":"s1","response":{"ok":1}}}
			]},"finishReason":"STOP"}]}`,
		}))
		lm := &googleLanguageModel{provider: p, modelID: ModelGemini35Flash}
		res, _ := lm.DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
		})
		parts := collectStream(t, res.Stream, 2*time.Second)
		for _, pt := range parts {
			if tr, ok := pt.(StreamToolResult); ok {
				if tr.ToolResult.ToolCallID != "s1" {
					t.Errorf("ToolCallID = %q, want s1 (not lastServerToolID s2)", tr.ToolResult.ToolCallID)
				}
			}
		}
	})

	t.Run("long decode continuation sums usage and exposes initialPromptTokenCount", func(t *testing.T) {
		attempt := 0
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			attempt++
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(200)
			if attempt == 1 {
				_, _ = io.WriteString(w, `data: {"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"A"}]},"finishReason":"CONTINUATION","continuationToken":"c-1"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":10,"totalTokenCount":15}}`+"\n\n")
				return
			}
			body, _ := io.ReadAll(r.Body)
			if !strings.Contains(string(body), `"continuationToken":"c-1"`) {
				t.Errorf("continuation request missing token: %s", body)
			}
			_, _ = io.WriteString(w, `data: {"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"B"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":15,"candidatesTokenCount":20,"totalTokenCount":35}}`+"\n\n")
		}))
		lm := &googleLanguageModel{provider: p, modelID: ModelGemini4Argon}
		res, err := lm.DoStream(context.Background(), StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "q"}}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		parts := collectStream(t, res.Stream, 2*time.Second)
		var text strings.Builder
		var finish StreamFinish
		for _, pt := range parts {
			if d, ok := pt.(StreamTextDelta); ok {
				text.WriteString(d.Text)
			}
			if f, ok := pt.(StreamFinish); ok {
				finish = f
			}
		}
		if attempt != 2 || text.String() != "AB" {
			t.Errorf("attempt=%d text=%q, want 2 \"AB\"", attempt, text.String())
		}
		if finish.FinishReason.Unified != "stop" {
			t.Errorf("finishReason = %+v, want stop", finish.FinishReason)
		}
		if finish.Usage.InputTokens.Total == nil || *finish.Usage.InputTokens.Total != 20 {
			t.Errorf("summed input total = %+v, want 20", finish.Usage.InputTokens.Total)
		}
		gm := finish.ProviderMetadata["google"].(map[string]any)
		if gm["initialPromptTokenCount"] != 5 {
			t.Errorf("initialPromptTokenCount = %v, want 5", gm["initialPromptTokenCount"])
		}
		if _, leaked := gm["continuationToken"]; leaked {
			t.Errorf("stale continuationToken must not be surfaced after STOP")
		}
	})
}

func TestChatStream_EmptyTerminatorsAndRepeatedContinuation(t *testing.T) {
	writeSSE := func(events ...string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			for _, ev := range events {
				_, _ = io.WriteString(w, "data: "+ev+"\n\n")
			}
		}
	}

	t.Run("function call empty terminator chunk finalizes accumulator", func(t *testing.T) {
		p := newTestProvider(t, writeSSE(
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"lookup","partialArgs":[{"jsonPath":"city","stringValue":"Oslo","willContinue":true}],"willContinue":true}}]}}]}`,
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"lookup","willContinue":false}}]},"finishReason":"STOP"}]}`,
		))
		res, err := p.LanguageModel(ModelGemini3FlashPreview).DoStream(t.Context(), StreamOptions{
			GenerateOptions: GenerateOptions{
				Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "weather"}}}},
			},
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		parts := collectStream(t, res.Stream, 2*time.Second)
		var tc *ToolCallContent
		for _, part := range parts {
			if c, ok := part.(StreamToolCall); ok {
				cp := c.ToolCall
				tc = &cp
			}
		}
		if tc == nil {
			t.Fatalf("missing StreamToolCall in %#v", parts)
		}
		if string(tc.Input) != `{"city":"Oslo"}` {
			t.Errorf("tool input = %s, want {\"city\":\"Oslo\"}", tc.Input)
		}
	})

	t.Run("json response tool empty terminator does not emit empty object", func(t *testing.T) {
		p := newTestProvider(t, writeSSE(
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"name":"json","partialArgs":[{"jsonPath":"ok","boolValue":true}],"willContinue":true}}]}}]}`,
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":{"name":"json","willContinue":false}}]},"finishReason":"STOP"}]}`,
		))
		res, err := p.LanguageModel("gemini-2.5-flash").DoStream(t.Context(), StreamOptions{
			GenerateOptions: GenerateOptions{
				Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "check"}}}},
				ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
				Tools:          []Tool{{Type: "function", Name: "helper"}},
			},
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		var text strings.Builder
		for _, part := range collectStream(t, res.Stream, 2*time.Second) {
			if d, ok := part.(StreamTextDelta); ok {
				text.WriteString(d.Text)
			}
		}
		if text.String() != `{"ok":true}` {
			t.Errorf("streamed json text = %q, want {\"ok\":true}", text.String())
		}
	})

	t.Run("repeated continuation token emits error and stops", func(t *testing.T) {
		p := newTestProvider(t, writeSSE(
			`{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"A"}]},"finishReason":"CONTINUATION","continuationToken":"dup-1"}]}`,
		))
		res, err := p.LanguageModel(ModelGemini4Hydrogen).DoStream(t.Context(), StreamOptions{
			GenerateOptions: GenerateOptions{
				Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "go"}}}},
			},
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		sawErr := false
		for _, part := range collectStream(t, res.Stream, 2*time.Second) {
			if se, ok := part.(StreamError); ok && strings.Contains(se.Err.Error(), "repeated continuationToken") {
				sawErr = true
			}
		}
		if !sawErr {
			t.Error("expected repeated continuationToken StreamError")
		}
	})
}
