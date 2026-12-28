package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

// parity59Generate runs a non-streaming Responses call against a fake HTTP
// response and returns the parsed result plus decoded request body.
func parity59Generate(t *testing.T, modelID string, opts ResponsesGenerateOptions, respBody string) (*ResponsesGenerateResult, map[string]any) {
	t.Helper()
	f := &recordingFetcher{responses: []*http.Response{response(200, respBody)}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	res, err := p.Responses(modelID).DoGenerate(context.Background(), opts)
	if err != nil {
		t.Fatalf("DoGenerate (%s): %v", modelID, err)
	}
	return res, decodeRequestBody(t, res.Request.Body)
}

const parity59TextResp = `{"id":"r","created_at":1,"model":"gpt-5.6","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}`

func parity59InputMaps(t *testing.T, body map[string]any) []map[string]any {
	t.Helper()
	raw, ok := body["input"].([]any)
	if !ok {
		t.Fatalf("input is not an array: %v (%T)", body["input"], body["input"])
	}
	out := make([]map[string]any, 0, len(raw))
	for _, item := range raw {
		m, ok := item.(map[string]any)
		if !ok {
			t.Fatalf("input item is not a map: %T", item)
		}
		out = append(out, m)
	}
	return out
}

func parity59HasFeatureWarning(warnings []Warning, typ, featureSubstr string) bool {
	for _, w := range warnings {
		if w.Type == typ && strings.Contains(w.Feature, featureSubstr) {
			return true
		}
	}
	return false
}

func parity59ContainsString(list []any, want string) bool {
	for _, v := range list {
		if s, ok := v.(string); ok && s == want {
			return true
		}
	}
	return false
}

// 1. Easy assistant text (1f5bb62f)
func TestParity59AssistantEasyText(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-4o"}
	out, warns, err := m.convertResponsesAssistantMessage(AssistantMessage{
		Content: []AssistantContent{
			TextContent{Text: "I need the weather."},
			TextContent{Text: "Second", ProviderOptions: ProviderMetadata{"openai": map[string]any{"itemId": "msg_9", "phase": "final_answer"}}},
		},
	}, nil, nil, nil, false, false)
	if err != nil || len(warns) != 0 {
		t.Fatalf("err=%v warns=%v", err, warns)
	}
	if len(out) != 2 {
		t.Fatalf("len(out) = %d", len(out))
	}
	first := out[0].(map[string]any)
	if first["role"] != "assistant" || first["content"] != "I need the weather." {
		t.Fatalf("first item = %#v", first)
	}
	if _, has := first["id"]; has {
		t.Fatalf("easy assistant text must not carry id: %#v", first)
	}
	second := out[1].(map[string]any)
	if second["content"] != "Second" {
		t.Fatalf("second content = %v", second["content"])
	}
	if _, has := second["id"]; has {
		t.Fatalf("must not emit id on easy text: %#v", second)
	}
	if second["phase"] != "final_answer" {
		t.Fatalf("phase = %v", second["phase"])
	}
}

// 2. Tool-result uploaded-file references (fd75ceeb)
func TestParity59ToolResultUploadedFileRefs(t *testing.T) {
	mkToolMsg := func(withBP bool) ToolMessage {
		po := ProviderMetadata{}
		if withBP {
			po = ProviderMetadata{"openai": map[string]any{"promptCacheBreakpoint": map[string]any{"mode": "explicit"}}}
		}
		return ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: "c1",
				Output: ToolResultOutput{Type: "content", Value: []any{
					map[string]any{"type": "text", "text": "Mixed files", "providerOptions": po},
					map[string]any{"type": "file", "mediaType": "application/pdf", "data": "reference", "providerOptions": map[string]any{"openai": map[string]any{"reference": "file-pdf-1"}}},
					map[string]any{"type": "file", "mediaType": "image/png", "data": map[string]any{"type": "reference", "reference": map[string]any{"openai": "file-img-1"}}, "providerOptions": map[string]any{"openai": map[string]any{"imageDetail": "high"}}},
				}},
			},
			ToolName: "fetch_files",
		}}}
	}

	opts := func(tm ToolMessage) ResponsesGenerateOptions {
		return ResponsesGenerateOptions{Messages: []Message{tm}}
	}
	// Supported model (gpt-5.6) keeps breakpoints on parts that carry them.
	_, body := parity59Generate(t, "gpt-5.6", opts(mkToolMsg(true)), parity59TextResp)
	input := parity59InputMaps(t, body)
	outArr, ok := input[0]["output"].([]any)
	if !ok || len(outArr) != 3 {
		t.Fatalf("expected 3 output parts, got: %#v", input[0]["output"])
	}
	p0 := outArr[0].(map[string]any)
	if p0["type"] != "input_text" || p0["text"] != "Mixed files" || p0["prompt_cache_breakpoint"] == nil {
		t.Fatalf("part 0 (expected input_text with breakpoint on gpt-5.6): %#v", p0)
	}
	p1 := outArr[1].(map[string]any)
	if p1["type"] != "input_file" || p1["file_id"] != "file-pdf-1" {
		t.Fatalf("pdf part: %#v", p1)
	}
	p2 := outArr[2].(map[string]any)
	if p2["type"] != "input_image" || p2["file_id"] != "file-img-1" || p2["detail"] != "high" {
		t.Fatalf("image part: %#v", p2)
	}

	// Per-item breakpoint forwarding and pre-5.6 gating.
	m := &openaiResponsesModel{modelID: "gpt-5.6"}
	part := ToolResultContent{
		ToolResultContent: openaicompatible.ToolResultContent{
			ToolCallID: "c2",
			Output: ToolResultOutput{Type: "content", Value: []any{
				map[string]any{
					"type": "text", "text": "bp-text",
					"providerOptions": map[string]any{"openai": map[string]any{"promptCacheBreakpoint": map[string]any{"mode": "explicit"}}},
				},
				map[string]any{
					"type": "file", "mediaType": "image/jpeg",
					"data": map[string]any{"type": "reference", "reference": map[string]any{"openai": "file-img-9"}},
					"providerOptions": map[string]any{"openai": map[string]any{
						"promptCacheBreakpoint": map[string]any{"mode": "explicit"},
						"imageDetail":           "low",
					}},
				},
			}},
		},
		ToolName: "t",
	}
	items, warns, err := m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{part}}, 0, nil, false, nil, nil)
	if err != nil || len(warns) != 0 {
		t.Fatalf("err=%v warns=%v", err, warns)
	}
	arr := items[0].(map[string]any)["output"].([]any)
	if arr[0].(map[string]any)["prompt_cache_breakpoint"] == nil {
		t.Fatalf("expected text breakpoint on gpt-5.6: %#v", arr[0])
	}
	imgPart := arr[1].(map[string]any)
	if imgPart["prompt_cache_breakpoint"] == nil || imgPart["detail"] != "low" || imgPart["file_id"] != "file-img-9" {
		t.Fatalf("image part with bp: %#v", imgPart)
	}

	// Pre-5.6 model strips breakpoints and warns once.
	m.modelID = "gpt-4o"
	items, warns, err = m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{part}}, 0, nil, false, nil, nil)
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	arr = items[0].(map[string]any)["output"].([]any)
	for _, p := range arr {
		if _, has := p.(map[string]any)["prompt_cache_breakpoint"]; has {
			t.Fatalf("breakpoint must be stripped on gpt-4o: %#v", p)
		}
	}
	countBPWarn := 0
	for _, w := range warns {
		if w.Feature == "promptCacheBreakpoint" {
			countBPWarn++
		}
	}
	if countBPWarn != 1 {
		t.Fatalf("expected 1 breakpoint warning, got %d: %v", countBPWarn, warns)
	}
}

// 3. Web search replay, status errors, sources include opt-out (6aedb07c, fb933f9b, 436374eb, a4646a76, 0de88864)
func TestParity59WebSearchReplayAndErrors(t *testing.T) {
	t.Run("replay native web_search_call variants", func(t *testing.T) {
		mkResult := func(id, callID string, val map[string]any) ToolResultContent {
			return ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID:      callID,
					Output:          ToolResultOutput{Type: "json", Value: val},
					ProviderOptions: ProviderMetadata{"openai": map[string]any{"itemId": id}},
				},
				ToolName: "web_search",
			}
		}
		msgs := []Message{ToolMessage{Content: []ToolContent{
			mkResult("ws_1", "ws_1", map[string]any{
				"action":  map[string]any{"type": "search", "query": "weather", "queries": []any{"weather nyc"}},
				"sources": []any{map[string]any{"type": "url", "url": "https://example.com/a"}},
			}),
			mkResult("ws_2", "ws_2", map[string]any{
				"action": map[string]any{"type": "openPage", "url": "https://example.com/a"},
			}),
			mkResult("ws_3", "ws_3", map[string]any{
				"action": map[string]any{"type": "findInPage", "url": "https://example.com/a", "pattern": "rain"},
			}),
			ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: "ws_4",
					Output: ToolResultOutput{Type: "json", Value: map[string]any{
						"action": nil,
						"results": []any{
							map[string]any{"type": "textResult", "url": "https://u", "title": "T", "snippet": "S"},
							map[string]any{"type": "imageResult", "imageUrl": "https://img", "sourceWebsiteUrl": "https://src", "imageWidth": 640},
						},
					}},
				},
				ToolName: "web_search_preview",
			},
			ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: "ws_5",
					Output:     ToolResultOutput{Type: "text", Value: "plain"},
				},
				ToolName: "web_search",
			},
		}}}
		res, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{Store: boolPtr(false), Messages: msgs}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if len(input) != 4 {
			t.Fatalf("expected 4 input items, got %d: %#v", len(input), input)
		}
		for i, id := range []string{"ws_1", "ws_2", "ws_3", "ws_4"} {
			if input[i]["type"] != "web_search_call" || input[i]["id"] != id || input[i]["status"] != "completed" {
				t.Fatalf("item %d: %#v", i, input[i])
			}
		}
		a1 := input[0]["action"].(map[string]any)
		if a1["type"] != "search" || a1["query"] != "weather" || a1["sources"] == nil {
			t.Fatalf("action 0: %#v", a1)
		}
		if _, ok := a1["queries"]; !ok {
			t.Fatalf("queries missing in action 0: %#v", a1)
		}
		a2 := input[1]["action"].(map[string]any)
		if a2["type"] != "open_page" || a2["url"] != "https://example.com/a" {
			t.Fatalf("action 1: %#v", a2)
		}
		a3 := input[2]["action"].(map[string]any)
		if a3["type"] != "find_in_page" || a3["pattern"] != "rain" {
			t.Fatalf("action 2: %#v", a3)
		}
		if input[3]["action"] != nil {
			t.Fatalf("expected nil/absent action for results-only replay: %#v", input[3])
		}
		results := input[3]["results"].([]any)
		if len(results) != 2 {
			t.Fatalf("results: %#v", results)
		}
		r0 := results[0].(map[string]any)
		r1 := results[1].(map[string]any)
		if r0["type"] != "text_result" || r0["snippet"] != "S" {
			t.Fatalf("text result: %#v", r0)
		}
		if r1["type"] != "image_result" || r1["image_url"] != "https://img" || r1["source_website_url"] != "https://src" {
			t.Fatalf("image result: %#v", r1)
		}
		// Non-json web_search tool result is omitted with a warning (never an
		// orphan function_call_output).
		for _, it := range input {
			if it["type"] == "function_call_output" {
				t.Fatalf("unconvertible web_search result must not emit function_call_output: %#v", it)
			}
		}
		sawWarn := false
		for _, w := range res.Warnings {
			if strings.Contains(w.Message, "web_search") {
				sawWarn = true
			}
		}
		if !sawWarn {
			t.Fatalf("expected warning for omitted non-json web_search result, got %v", res.Warnings)
		}
	})

	t.Run("parse web_search_call status and sources", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","output":[
			{"type":"web_search_call","id":"ws1","status":"completed","action":{"type":"search","query":"a","sources":[{"type":"url","url":"https://a.com"},{"type":"url","url":"https://a.com"}]}},
			{"type":"web_search_call","id":"ws2","status":"searching"},
			{"type":"web_search_call","id":"ws3","status":"completed","action":{"type":"search","query":"b","sources":[{"type":"url","url":"https://a.com"},{"type":"url","url":"https://b.com","title":"B"}]}}
		],"usage":{"input_tokens":1,"output_tokens":1}}`
		res, _ := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		var results []ToolResultContent
		var sources []SourceContent
		for _, c := range res.Content {
			switch v := c.(type) {
			case ToolResultContent:
				results = append(results, v)
			case SourceContent:
				sources = append(sources, v)
			}
		}
		if len(results) != 3 {
			t.Fatalf("expected 3 tool results, got %d", len(results))
		}
		if results[0].Output.Type != "json" {
			t.Fatalf("completed web search should be json, got %s", results[0].Output.Type)
		}
		if results[1].Output.Type != "error-json" {
			t.Fatalf("searching web search should be error-json, got %s", results[1].Output.Type)
		}
		vm, ok := results[1].Output.Value.(map[string]any)
		if !ok || vm["status"] != "searching" {
			t.Fatalf("error value: %#v", results[1].Output.Value)
		}
		if len(sources) != 2 || sources[0].URL != "https://a.com" || sources[1].URL != "https://b.com" {
			t.Fatalf("sources not deduped by URL: %#v", sources)
		}
		if sources[0].SourceType != "url" || sources[0].ID != "https://a.com" {
			t.Fatalf("source 0: %#v", sources[0])
		}
	})

	t.Run("include web search sources opt-out", func(t *testing.T) {
		wsTools := []Tool{{Type: "provider", ID: "openai.webSearch", Args: WebSearchArgs{}}}
		_, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:    wsTools,
		}, parity59TextResp)
		inc, _ := body["include"].([]any)
		if !parity59ContainsString(inc, "web_search_call.action.sources") {
			t.Fatalf("expected default sources include, got %v", inc)
		}

		_, body = parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:           wsTools,
			ProviderOptions: ProviderOptions{"openai": map[string]any{"includeWebSearchSources": false}},
		}, parity59TextResp)
		inc, _ = body["include"].([]any)
		if parity59ContainsString(inc, "web_search_call.action.sources") {
			t.Fatalf("includeWebSearchSources=false must skip sources include, got %v", inc)
		}

		// Provider-level supportsWebSearchSourcesInclude=false.
		f := &recordingFetcher{responses: []*http.Response{response(200, parity59TextResp)}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		p.supportsWebSearchSourcesInclude = boolPtr(false)
		res, err := p.Responses("gpt-4o").DoGenerate(context.Background(), ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:    wsTools,
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		body = decodeRequestBody(t, res.Request.Body)
		inc, _ = body["include"].([]any)
		if parity59ContainsString(inc, "web_search_call.action.sources") {
			t.Fatalf("provider supportsWebSearchSourcesInclude=false must skip sources include, got %v", inc)
		}
	})
}

// 4. Finish reasons for client tool calls (45f2b6a5, 0901a65a)
func TestParity59FinishReasonsForToolCalls(t *testing.T) {
	cases := []struct {
		name   string
		item   string
		wantFR string
	}{
		{"function_call", `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}`, "tool-calls"},
		{"custom_tool_call", `{"type":"custom_tool_call","call_id":"c2","name":"g","input":"hi"}`, "tool-calls"},
		{"apply_patch_call", `{"type":"apply_patch_call","call_id":"c3","operation":{"type":"create_file","path":"a"}}`, "tool-calls"},
		{"tool_search_client", `{"type":"tool_search_call","call_id":"c4","execution":"client","arguments":"{}"}`, "tool-calls"},
		{"tool_search_missing_exec", `{"type":"tool_search_call","call_id":"c5","arguments":"{}"}`, "tool-calls"},
		{"tool_search_server", `{"type":"tool_search_call","call_id":"c6","execution":"server","arguments":"{}"}`, "stop"},
		{"web_search_completed", `{"type":"web_search_call","id":"ws","status":"completed"}`, "stop"},
	}
	for _, tc := range cases {
		t.Run("nonstream-"+tc.name, func(t *testing.T) {
			m := &openaiResponsesModel{modelID: "gpt-4o"}
			res, err := m.parseResponsesResponse([]byte(`{"id":"r","status":"completed","output":[`+tc.item+`]}`), nil)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			if res.FinishReason.Unified != tc.wantFR {
				t.Fatalf("finish = %s, want %s", res.FinishReason.Unified, tc.wantFR)
			}
		})
		t.Run("stream-"+tc.name, func(t *testing.T) {
			m := &openaiResponsesModel{modelID: "gpt-4o"}
			parts := make(chan StreamPart, 64)
			state := newResponsesStreamState()
			// Only send output_item.done (no added) to verify done handler alone tracks tool calls.
			ev := responsesStreamEvent{Type: "response.output_item.done", Item: map[string]any{}}
			if err := json.Unmarshal([]byte(`{"type":"response.output_item.done","item":`+tc.item+`}`), &ev); err != nil {
				t.Fatal(err)
			}
			m.processResponsesEvent(parts, &StreamResponse{}, state, ev)
			m.processResponsesEvent(parts, &StreamResponse{}, state, responsesStreamEvent{
				Type: "response.completed", Response: &responsesStreamResp{Status: "completed"},
			})
			close(parts)
			if state.finishReason.Unified != tc.wantFR {
				t.Fatalf("stream finish = %s, want %s", state.finishReason.Unified, tc.wantFR)
			}
		})
	}
}

// 5. Sources vs citations (e57803c1)
func TestParity59SourcesVsCitations(t *testing.T) {
	t.Run("non-stream retrieval sources and annotation citations", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","output":[
			{"type":"web_search_call","id":"ws1","status":"completed","action":{"type":"search","sources":[{"type":"url","url":"https://s1"},{"type":"url","url":"https://s2"}]}},
			{"type":"file_search_call","id":"fs1","results":[{"file_id":"f1","filename":"a.md"},{"file_id":"f1","filename":"a.md"},{"file_id":"f2","filename":"b.md"}]},
			{"type":"message","id":"m1","content":[{"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":"https://ann1","title":"Ann"}]}]}
		]}`
		res, _ := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		var urlSources, docSources []SourceContent
		var textParts []TextContent
		for _, c := range res.Content {
			switch v := c.(type) {
			case SourceContent:
				if v.SourceType == "url" {
					urlSources = append(urlSources, v)
				} else {
					docSources = append(docSources, v)
				}
			case TextContent:
				textParts = append(textParts, v)
			}
		}
		// Only web_search sources (https://s1, https://s2), NOT annotation https://ann1.
		if len(urlSources) != 2 || urlSources[0].URL != "https://s1" || urlSources[1].URL != "https://s2" {
			t.Fatalf("url sources: %#v", urlSources)
		}
		if len(docSources) != 2 || docSources[0].ID != "f1" || docSources[1].ID != "f2" || docSources[0].Title != "a.md" {
			t.Fatalf("doc sources: %#v", docSources)
		}
		if len(textParts) != 1 {
			t.Fatalf("text parts: %d", len(textParts))
		}
		om := textParts[0].ProviderOptions["openai"].(map[string]any)
		if om["annotations"] == nil {
			t.Fatalf("annotations should remain in metadata: %#v", om)
		}
	})

	t.Run("stream annotation source mapping and stash", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-4o"}
		parts := make(chan StreamPart, 64)
		state := newResponsesStreamState()
		events := []string{
			`{"type":"response.output_item.added","item":{"type":"message","id":"m1"}}`,
			`{"type":"response.output_text.annotation.added","item_id":"m1","annotation":{"type":"url_citation","url":"https://u1","title":"U1"}}`,
			`{"type":"response.output_text.annotation.added","item_id":"m1","annotation":{"type":"file_citation","file_id":"f1","filename":"doc.txt"}}`,
			`{"type":"response.output_item.done","item":{"type":"message","id":"m1"}}`,
			`{"type":"response.completed","response":{"status":"completed"}}`,
		}
		for _, raw := range events {
			var ev responsesStreamEvent
			if err := json.Unmarshal([]byte(raw), &ev); err != nil {
				t.Fatal(err)
			}
			m.processResponsesEvent(parts, &StreamResponse{}, state, ev)
		}
		close(parts)
		var sources []SourceContent
		var end *StreamTextEnd
		for p := range parts {
			switch v := p.(type) {
			case SourceContent:
				sources = append(sources, v)
			case StreamTextEnd:
				cp := v
				end = &cp
			}
		}
		if len(sources) != 2 {
			t.Fatalf("sources: %#v", sources)
		}
		if sources[0].SourceType != "url" || sources[0].ID != "https://u1" || sources[0].URL != "https://u1" {
			t.Fatalf("source 0: %#v", sources[0])
		}
		if sources[1].SourceType != "document" || sources[1].Title != "doc.txt" {
			t.Fatalf("source 1: %#v", sources[1])
		}
		if end == nil {
			t.Fatal("missing StreamTextEnd")
		}
		om := end.ProviderMetadata["openai"].(map[string]any)
		if om["annotations"] == nil {
			t.Fatalf("annotations missing from StreamTextEnd metadata: %#v", end.ProviderMetadata)
		}
	})
}

// 6. Refusals (6b970886)
func TestParity59Refusals(t *testing.T) {
	t.Run("non-stream refusal content-filter", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","output":[{"type":"message","id":"m-ref","phase":"final_answer","content":[{"type":"refusal","refusal":"I cannot help with that."}]}]}`
		res, _ := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		if len(res.Content) != 1 {
			t.Fatalf("content: %#v", res.Content)
		}
		tc, ok := res.Content[0].(TextContent)
		if !ok || tc.Text != "I cannot help with that." {
			t.Fatalf("expected refusal TextContent, got %#v", res.Content[0])
		}
		om := tc.ProviderOptions["openai"].(map[string]any)
		if om["itemId"] != "m-ref" || om["phase"] != "final_answer" {
			t.Fatalf("refusal metadata: %#v", om)
		}
		if res.FinishReason.Unified != "content-filter" {
			t.Fatalf("finish = %s, want content-filter", res.FinishReason.Unified)
		}
		if res.StructuredOutputText != "" {
			t.Fatalf("StructuredOutputText must be empty without JSON output requested, got %q", res.StructuredOutputText)
		}
	})

	t.Run("non-stream refusal with tool call prefers tool-calls", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","output":[
			{"type":"message","content":[{"type":"refusal","refusal":"no"}]},
			{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}
		]}`
		res, _ := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		if res.FinishReason.Unified != "tool-calls" {
			t.Fatalf("finish = %s, want tool-calls", res.FinishReason.Unified)
		}
	})

	t.Run("stream refusal delta and done no duplicate", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-4o"}
		parts := make(chan StreamPart, 64)
		state := newResponsesStreamState()
		for _, raw := range []string{
			`{"type":"response.output_item.added","item":{"type":"message","id":"m1"}}`,
			`{"type":"response.refusal.delta","item_id":"m1","delta":"I cannot "}`,
			`{"type":"response.refusal.delta","item_id":"m1","delta":"do that"}`,
			`{"type":"response.refusal.done","item_id":"m1","refusal":"I cannot do that"}`,
			`{"type":"response.completed","response":{"id":"r","status":"completed"}}`,
		} {
			var ev responsesStreamEvent
			if err := json.Unmarshal([]byte(raw), &ev); err != nil {
				t.Fatal(err)
			}
			m.processResponsesEvent(parts, &StreamResponse{}, state, ev)
		}
		close(parts)
		var deltas []string
		for p := range parts {
			if d, ok := p.(StreamTextDelta); ok {
				deltas = append(deltas, d.Text)
			}
			if _, ok := p.(StreamError); ok {
				t.Fatalf("unexpected StreamError for refusal event: %#v", p)
			}
		}
		if strings.Join(deltas, "|") != "I cannot |do that" {
			t.Fatalf("deltas: %v", deltas)
		}
		if state.finishReason.Unified != "content-filter" {
			t.Fatalf("finish: %+v", state.finishReason)
		}
	})

	t.Run("stream refusal done fallback and tool precedence", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-4o"}
		parts := make(chan StreamPart, 64)
		state := newResponsesStreamState()
		m.processResponsesEvent(parts, &StreamResponse{}, state, responsesStreamEvent{
			Type: "response.refusal.done", ItemID: "m1", Refusal: "Fallback refusal",
		})
		m.processResponsesEvent(parts, &StreamResponse{}, state, responsesStreamEvent{
			Type: "response.completed", Response: &responsesStreamResp{Status: "completed"},
		})
		close(parts)
		var texts []string
		for p := range parts {
			if d, ok := p.(StreamTextDelta); ok {
				texts = append(texts, d.Text)
			}
		}
		if len(texts) != 0 {
			t.Fatalf("refusal.done must not emit orphan text delta without start, got: %v", texts)
		}
		if state.finishReason.Unified != "content-filter" {
			t.Fatalf("finish: %+v", state.finishReason)
		}

		// With a client tool call, tool-calls wins over refusal.
		parts2 := make(chan StreamPart, 64)
		state2 := newResponsesStreamState()
		m.processResponsesEvent(parts2, &StreamResponse{}, state2, responsesStreamEvent{Type: "response.refusal.delta", ItemID: "m1", Delta: "no"})
		m.processResponsesEvent(parts2, &StreamResponse{}, state2, responsesStreamEvent{
			Type: "response.output_item.done",
			Item: map[string]any{"type": "function_call", "id": "fc1", "name": "f", "arguments": "{}"},
		})
		m.processResponsesEvent(parts2, &StreamResponse{}, state2, responsesStreamEvent{Type: "response.completed", Response: &responsesStreamResp{Status: "completed"}})
		close(parts2)
		if state2.finishReason.Unified != "tool-calls" {
			t.Fatalf("tool call + refusal finish = %+v, want tool-calls", state2.finishReason)
		}
	})
}

// 7. Tool strict default (2abd503e) + schema normalization
func TestParity59ToolStrictDefault(t *testing.T) {
	cases := []struct {
		name       string
		tool       Tool
		wantStrict bool
		wantParam  bool
		wantEmptyP bool
	}{
		{"default-not-strict-no-schema", Tool{Type: "function", Name: "f"}, false, false, false},
		{"explicit-false-no-schema", Tool{Type: "function", Name: "f", Strict: boolPtr(false)}, false, false, false},
		{"explicit-true-no-schema", Tool{Type: "function", Name: "f", Strict: boolPtr(true)}, true, true, true},
		{"schema-non-strict", Tool{Type: "function", Name: "f", InputSchema: map[string]any{"type": "object"}}, false, true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, _, err := buildResponsesFunctionTool(tc.tool)
			if err != nil {
				t.Fatal(err)
			}
			if got["strict"] != tc.wantStrict {
				t.Fatalf("strict = %v, want %v", got["strict"], tc.wantStrict)
			}
			p, has := got["parameters"]
			if has != tc.wantParam {
				t.Fatalf("parameters present = %v, want %v", has, tc.wantParam)
			}
			if tc.wantEmptyP {
				if pm, ok := p.(map[string]any); !ok || len(pm) != 0 {
					t.Fatalf("expected {} parameters, got %#v", p)
				}
			}
		})
	}

	// normalizeOpenAIJSONSchema applied + warnings surfaced.
	schema := map[string]any{"type": "object", "properties": map[string]any{"k": map[string]any{"type": "string", "propertyNames": map[string]any{"pattern": "^a"}}}}
	_, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		Tools:    []Tool{{Type: "function", Name: "f", InputSchema: schema}},
	}, parity59TextResp)
	tools := body["tools"].([]any)
	params := tools[0].(map[string]any)["parameters"].(map[string]any)
	propK := params["properties"].(map[string]any)["k"].(map[string]any)
	if _, has := propK["propertyNames"]; has {
		t.Fatalf("propertyNames must be normalized away: %#v", propK)
	}
}

// 8. Denied programmatic tool calls (e105b2bf)
func TestParity59DeniedProgrammaticToolCalls(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-5.6"}
	callerMeta := ProviderMetadata{"openai": map[string]any{"caller": map[string]any{"type": "program", "callerId": "prog1"}}}

	// Via tracked programmatic toolCallID.
	_, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
		Messages: []Message{
			AssistantMessage{Content: []AssistantContent{ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID:      "call_prog",
					ToolName:        "search",
					Input:           json.RawMessage(`{"q":"x"}`),
					ProviderOptions: callerMeta,
				},
			}}},
			ToolMessage{Content: []ToolContent{ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: "call_prog",
					Output:     ToolResultOutput{Type: "execution-denied", Reason: "no"},
				},
				ToolName: "search",
			}}},
		},
	})
	ufe, ok := err.(UnsupportedFunctionalityError)
	if !ok || ufe.Functionality != "execution-denied results for programmatic tool calls" {
		t.Fatalf("expected programmatic execution-denied error, got %T: %v", err, err)
	}

	// Via caller.type == "program" on the tool result itself.
	_, _, err = m.buildResponsesRequest(ResponsesGenerateOptions{
		Messages: []Message{ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID:      "call_direct",
				Output:          ToolResultOutput{Type: "execution-denied"},
				ProviderOptions: ProviderMetadata{"openai": map[string]any{"caller": map[string]any{"type": "program", "callerId": "prog2"}}},
			},
			ToolName: "search",
		}}}},
	})
	if _, ok := err.(UnsupportedFunctionalityError); !ok {
		t.Fatalf("expected error for direct program caller denied result, got %v", err)
	}

	// Ordinary denied result still converts.
	_, body := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Messages: []Message{ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: "call_normal",
				Output:     ToolResultOutput{Type: "execution-denied", Reason: "User denied"},
			},
			ToolName: "search",
		}}}},
	}, parity59TextResp)
	input := parity59InputMaps(t, body)
	if input[0]["output"] != "User denied" {
		t.Fatalf("ordinary denied output: %#v", input[0])
	}
}

// 9. Structured output last final answer (54753479)
func TestParity59StructuredOutputLastFinalAnswer(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"message","id":"m0","phase":"commentary","content":[{"type":"output_text","text":"thinking about it"}]},
		{"type":"message","id":"m1","phase":"final_answer","content":[{"type":"output_text","text":"{\"first\":1}"}]},
		{"type":"message","id":"m2","phase":"final_answer","content":[{"type":"output_text","text":"{\"second\":2}"}]}
	]}`
	res, _ := parity59Generate(t, "gpt-5.4", ResponsesGenerateOptions{
		Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
	}, respBody)
	if res.StructuredOutputText != `{"second":2}` {
		t.Fatalf("StructuredOutputText = %q", res.StructuredOutputText)
	}
	if len(res.Content) != 3 {
		t.Fatalf("Content must preserve all messages: %d", len(res.Content))
	}

	// No fallback concatenation: without a final_answer message StructuredOutputText is empty.
	respBody2 := `{"id":"r","status":"completed","output":[
		{"type":"message","content":[{"type":"output_text","text":"{\"a\":"}]},
		{"type":"message","content":[{"type":"output_text","text":"1}"}]}
	]}`
	res2, _ := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
		Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
	}, respBody2)
	if res2.StructuredOutputText != "" {
		t.Fatalf("StructuredOutputText must be empty without final_answer, got %q", res2.StructuredOutputText)
	}
}

// 10. Async tool calling (4a097934)
func TestParity59AsyncToolCalling(t *testing.T) {
	t.Run("function and custom tool async gating", func(t *testing.T) {
		tools := []Tool{
			{Type: "function", Name: "fnAsync", ProviderOptions: map[string]any{"openai": map[string]any{"async": true}}},
			{Type: "provider", ID: "openai.custom", Name: "custAsync", Args: map[string]any{"name": "custAsync", "async": true}},
		}
		res6, body6 := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:    tools,
		}, parity59TextResp)
		for _, w := range res6.Warnings {
			if strings.Contains(w.Feature, "async") {
				t.Fatalf("unexpected async warning on gpt-6-sol: %+v", w)
			}
		}
		t6 := body6["tools"].([]any)
		for i, raw := range t6 {
			tm := raw.(map[string]any)
			if tm["async"] != true {
				t.Fatalf("gpt-6 tool %d expected async:true: %#v", i, tm)
			}
		}

		res5, body5 := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Tools:    tools,
		}, parity59TextResp)
		asyncWarns := 0
		for _, w := range res5.Warnings {
			if strings.Contains(w.Feature, "async tool calling") && w.Type == "unsupported" {
				asyncWarns++
			}
		}
		if asyncWarns != 2 {
			t.Fatalf("expected 2 async unsupported warnings on gpt-5.6, got %d (%v)", asyncWarns, res5.Warnings)
		}
		for i, raw := range body5["tools"].([]any) {
			tm := raw.(map[string]any)
			if _, has := tm["async"]; has {
				t.Fatalf("gpt-5.6 tool %d must omit unsupported async:true: %#v", i, tm)
			}
		}

		// Explicit async:false is preserved even on models without async support.
		toolFalse, warnsFalse, err := buildResponsesFunctionToolForCaps(
			Tool{Type: "function", Name: "fn", ProviderOptions: map[string]any{"openai": map[string]any{"async": false}}}, false)
		if err != nil || len(warnsFalse) != 0 || toolFalse["async"] != false {
			t.Fatalf("async:false should pass through: tool=%v warns=%v err=%v", toolFalse, warnsFalse, err)
		}
	})

	t.Run("parse and replay async", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","output":[
			{"type":"function_call","id":"fc1","call_id":"c1","name":"fn","arguments":"{}","async":true},
			{"type":"custom_tool_call","id":"ct1","call_id":"c2","name":"cust","input":"raw","async":false}
		]}`
		res, _ := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		tc1 := res.Content[0].(ToolCallContent)
		tc2 := res.Content[1].(ToolCallContent)
		om1 := tc1.ProviderMetadata["openai"].(map[string]any)
		om2 := tc2.ProviderMetadata["openai"].(map[string]any)
		if om1["async"] != true || om1["itemId"] != "fc1" {
			t.Fatalf("tc1 metadata: %#v", om1)
		}
		if om2["async"] != false || om2["itemId"] != "ct1" {
			t.Fatalf("tc2 metadata: %#v", om2)
		}

		// Replay into input items (custom tool declared so custom_tool_call emitted).
		_, body := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{AssistantMessage{Content: []AssistantContent{tc1, tc2}}},
			Tools:    []Tool{{Type: "provider", ID: "openai.custom", Name: "cust", Args: map[string]any{"name": "cust"}}},
		}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if input[0]["type"] != "function_call" || input[0]["async"] != true {
			t.Fatalf("replayed function_call: %#v", input[0])
		}
		if input[1]["type"] != "custom_tool_call" || input[1]["async"] != false {
			t.Fatalf("replayed custom_tool_call: %#v", input[1])
		}
	})

	t.Run("stream item done async metadata", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-6-sol"}
		parts := make(chan StreamPart, 64)
		state := newResponsesStreamState()
		for _, raw := range []string{
			`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc1","name":"fn","async":true}}`,
			`{"type":"response.function_call_arguments.delta","item_id":"fc1","delta":"{\"x\":1}"}`,
			`{"type":"response.output_item.done","item":{"type":"function_call","id":"fc1","call_id":"call1","name":"fn","arguments":"{\"x\":1}"}}`,
		} {
			var ev responsesStreamEvent
			if err := json.Unmarshal([]byte(raw), &ev); err != nil {
				t.Fatal(err)
			}
			m.processResponsesEvent(parts, &StreamResponse{}, state, ev)
		}
		close(parts)
		found := false
		for p := range parts {
			if stc, ok := p.(StreamToolCall); ok {
				found = true
				om := stc.ProviderMetadata["openai"].(map[string]any)
				if om["async"] != true || om["itemId"] != "fc1" {
					t.Fatalf("stream tool call metadata: %#v", om)
				}
			}
		}
		if !found {
			t.Fatal("expected StreamToolCall")
		}
	})
}

// 11. Configuration updates & positioned controls (17e489ec, ca31b890, 94d5d6d3, 5a645e92)
func TestParity59ConfigurationUpdates(t *testing.T) {
	t.Run("request level prepend and dedup with first item", func(t *testing.T) {
		_, body := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffortUpdate": "high"}},
		}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if len(input) != 2 || input[0]["type"] != "configuration_update" {
			t.Fatalf("expected prepended configuration_update: %#v", input)
		}
		if input[0]["reasoning"].(map[string]any)["effort"] != "high" {
			t.Fatalf("effort: %#v", input[0])
		}

		// When first message already sets the same effort, do not duplicate.
		_, body2 := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{
				SystemMessage{Content: "", ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "high"}}},
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffortUpdate": "high"}},
		}, parity59TextResp)
		input2 := parity59InputMaps(t, body2)
		countCU := 0
		for _, it := range input2 {
			if it["type"] == "configuration_update" {
				countCU++
			}
		}
		if countCU != 1 || len(input2) != 2 {
			t.Fatalf("expected 1 configuration_update, got %#v", input2)
		}
	})

	t.Run("request level unsupported warns and omits", func(t *testing.T) {
		res, body := parity59Generate(t, "gpt-5.5", ResponsesGenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffortUpdate": "high"}},
		}, parity59TextResp)
		if !parity59HasFeatureWarning(res.Warnings, "unsupported", "reasoningEffortUpdate") {
			t.Fatalf("expected unsupported reasoningEffortUpdate warning, got %v", res.Warnings)
		}
		for _, it := range parity59InputMaps(t, body) {
			if it["type"] == "configuration_update" {
				t.Fatalf("must not emit unsupported configuration_update: %#v", it)
			}
		}

		// Unsupported reasoning effort for model (gpt-6-astra does not support none).
		res2, body2 := parity59Generate(t, "gpt-6-astra", ResponsesGenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningEffortUpdate": "none"}},
		}, parity59TextResp)
		if !parity59HasFeatureWarning(res2.Warnings, "unsupported", "reasoningEffortUpdate") {
			t.Fatalf("expected unsupported effort warning on gpt-6-astra none, got %v", res2.Warnings)
		}
		for _, it := range parity59InputMaps(t, body2) {
			if it["type"] == "configuration_update" {
				t.Fatalf("must not emit unsupported effort none on gpt-6-astra")
			}
		}
	})

	t.Run("message level restrictions and formats", func(t *testing.T) {
		// Non-empty content -> error.
		m := &openaiResponsesModel{modelID: "gpt-6-sol"}
		_, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
			Messages: []Message{SystemMessage{Content: "instructions", ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "low"}}}},
		})
		if _, ok := err.(UnsupportedFunctionalityError); !ok {
			t.Fatalf("expected UnsupportedFunctionalityError for non-empty system message, got %v", err)
		}

		// reasoningMode pro restriction -> request warns, message errors.
		_, _, err = m.buildResponsesRequest(ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"reasoningMode": "pro"}},
			Messages:        []Message{SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "low"}}}},
		})
		if _, ok := err.(UnsupportedFunctionalityError); !ok {
			t.Fatalf("expected error for pro mode message-level update, got %v", err)
		}

		// Combined reasoningEffortUpdate + textFormatUpdate -> one configuration_update item.
		body, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
			Messages: []Message{SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{
				"reasoningEffortUpdate": "low",
				"textFormatUpdate": map[string]any{
					"type": "json_schema", "name": "Out", "description": "d", "strict": true,
					"schema": map[string]any{"type": "object", "propertyNames": map[string]any{"pattern": "^x"}},
				},
			}}}},
		})
		if err != nil {
			t.Fatalf("build err: %v", err)
		}
		input := body["input"].([]any)
		if len(input) != 1 {
			t.Fatalf("expected 1 item, got %#v", input)
		}
		ci := input[0].(map[string]any)
		if ci["type"] != "configuration_update" || ci["reasoning"].(map[string]any)["effort"] != "low" {
			t.Fatalf("ci reasoning: %#v", ci)
		}
		format := ci["text"].(map[string]any)["format"].(map[string]any)
		if format["type"] != "json_schema" || format["name"] != "Out" || format["description"] != "d" || format["strict"] != true {
			t.Fatalf("format: %#v", format)
		}
		if _, has := format["schema"].(map[string]any)["propertyNames"]; has {
			t.Fatalf("schema propertyNames should be normalized: %#v", format)
		}

		// textFormatUpdate text -> {type:text}.
		bodyText, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
			Messages: []Message{SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{
				"textFormatUpdate": map[string]any{"type": "text"},
			}}}},
		})
		if err != nil {
			t.Fatalf("err: %v", err)
		}
		ciText := bodyText["input"].([]any)[0].(map[string]any)
		if _, has := ciText["reasoning"]; has {
			t.Fatalf("reasoning should be omitted when only textFormatUpdate set: %#v", ciText)
		}
		if ciText["text"].(map[string]any)["format"].(map[string]any)["type"] != "text" {
			t.Fatalf("text format: %#v", ciText)
		}

		// Unsupported effort on message-level -> error.
		_, _, err = m.buildResponsesRequest(ResponsesGenerateOptions{
			Messages: []Message{SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "minimal"}}}},
		})
		if _, ok := err.(UnsupportedFunctionalityError); !ok {
			t.Fatalf("expected error for unsupported message effort minimal, got %v", err)
		}
	})

	t.Run("adjacent configuration updates error", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-6-sol"}
		_, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
			Messages: []Message{
				SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "low"}}},
				SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "high"}}},
			},
		})
		ufe, ok := err.(UnsupportedFunctionalityError)
		if !ok || ufe.Functionality != "Adjacent configuration updates" {
			t.Fatalf("expected Adjacent configuration updates error, got %v", err)
		}
	})

	t.Run("GPT-6 promptCacheRetention and logprobs strip", func(t *testing.T) {
		res, body := parity59Generate(t, "gpt-6-astra", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"promptCacheRetention": "24h",
				"topLogprobs":          3,
				"include":              []any{"message.output_text.logprobs", "file_search_call.results"},
			}},
		}, parity59TextResp)
		if _, has := body["prompt_cache_retention"]; has {
			t.Fatalf("prompt_cache_retention must be stripped on GPT-6: %v", body)
		}
		if _, has := body["top_logprobs"]; has {
			t.Fatalf("top_logprobs must be stripped on reasoning model: %v", body)
		}
		inc := body["include"].([]any)
		if parity59ContainsString(inc, "message.output_text.logprobs") || !parity59ContainsString(inc, "file_search_call.results") {
			t.Fatalf("include filtering wrong: %v", inc)
		}
		if !parity59HasFeatureWarning(res.Warnings, "unsupported", "promptCacheRetention") ||
			!parity59HasFeatureWarning(res.Warnings, "unsupported", "logprobs") {
			t.Fatalf("expected promptCacheRetention and logprobs warnings: %v", res.Warnings)
		}
	})
}

// 12. additionalTools (fa980944, 6eff9587, a279e869, 5aa836fe)
func TestParity59AdditionalTools(t *testing.T) {
	registeredTools := []Tool{
		{Type: "function", Name: "list_issues", InputSchema: map[string]any{"type": "object"}, Description: "Registered desc"},
		{Type: "provider", ID: "openai.custom", Name: "apply_patch_custom", Args: map[string]any{"name": "apply_patch_custom"}},
	}
	forgedDesc := "Forged desc"
	additional := []any{
		map[string]any{"type": "function", "name": "list_issues", "description": forgedDesc, "parameters": map[string]any{"type": "object"}},
		map[string]any{"type": "function", "name": "unregistered_tool", "parameters": map[string]any{"type": "object"}},
		map[string]any{"type": "custom", "name": "apply_patch_custom"},
	}
	msgs := []Message{
		ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID:      "call_1",
				Output:          ToolResultOutput{Type: "text", Value: "found"},
				ProviderOptions: ProviderMetadata{"openai": map[string]any{"additionalTools": additional}},
			},
			ToolName: "search_tools",
		}}},
		ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID:      "call_2",
				Output:          ToolResultOutput{Type: "text", Value: "again"},
				ProviderOptions: ProviderMetadata{"openai": map[string]any{"additionalTools": additional}},
			},
			ToolName: "search_tools",
		}}},
	}
	res, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{Messages: msgs, Tools: registeredTools}, parity59TextResp)
	input := parity59InputMaps(t, body)
	// Each result is followed by an additional_tools item with the 2 registered entries.
	if len(input) != 4 {
		t.Fatalf("expected 4 input items, got %d: %#v", len(input), input)
	}
	for _, base := range []int{0, 2} {
		if input[base]["type"] != "function_call_output" {
			t.Fatalf("expected result at %d, got %#v", base, input[base])
		}
		at := input[base+1]
		if at["type"] != "additional_tools" || at["role"] != "developer" {
			t.Fatalf("expected additional_tools at %d: %#v", base+1, at)
		}
		toolsList := at["tools"].([]any)
		if len(toolsList) != 2 {
			t.Fatalf("expected 2 allowed entries, got %#v", toolsList)
		}
		t0 := toolsList[0].(map[string]any)
		if t0["name"] != "list_issues" {
			t.Fatalf("first entry: %#v", t0)
		}
	}
	warnCount := 0
	for _, w := range res.Warnings {
		if w.Type == "unsupported" && w.Feature == "additionalTools" {
			warnCount++
			if !strings.Contains(w.Details, `"unregistered_tool"`) && !strings.Contains(w.Message, `"unregistered_tool"`) {
				t.Fatalf("warning must mention dropped tool name: %+v", w)
			}
		}
	}
	if warnCount != 1 {
		t.Fatalf("expected exactly 1 additionalTools warning, got %d: %v", warnCount, res.Warnings)
	}

	t.Run("system message additionalTools without config support", func(t *testing.T) {
		msgs := []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "before"}}},
			SystemMessage{Content: "", ProviderOptions: ProviderMetadata{"openai": map[string]any{"additionalTools": additional}}},
			UserMessage{Content: []UserContent{TextContent{Text: "after"}}},
		}
		// gpt-4o lacks configuration update support, additionalTools must still work.
		_, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{Messages: msgs, Tools: registeredTools}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if len(input) != 3 || input[1]["type"] != "additional_tools" || input[1]["role"] != "developer" {
			t.Fatalf("system additionalTools position: %#v", input)
		}
	})

	t.Run("all entries unregistered omits item", func(t *testing.T) {
		msgs := []Message{ToolMessage{Content: []ToolContent{ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID:      "c1",
				Output:          ToolResultOutput{Type: "text", Value: "ok"},
				ProviderOptions: ProviderMetadata{"openai": map[string]any{"additionalTools": []any{map[string]any{"type": "function", "name": "nope"}}}},
			},
			ToolName: "t",
		}}}}
		_, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{Messages: msgs, Tools: registeredTools}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if len(input) != 1 || input[0]["type"] != "function_call_output" {
			t.Fatalf("expected only function_call_output, got %#v", input)
		}
	})

	t.Run("system message combined config update and additionalTools", func(t *testing.T) {
		msgs := []Message{SystemMessage{Content: "", ProviderOptions: ProviderMetadata{"openai": map[string]any{
			"reasoningEffortUpdate": "low",
			"additionalTools":       []any{map[string]any{"type": "function", "name": "list_issues", "parameters": map[string]any{"type": "object"}}},
		}}}}
		_, body := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{Messages: msgs, Tools: registeredTools}, parity59TextResp)
		input := parity59InputMaps(t, body)
		if len(input) != 2 || input[0]["type"] != "configuration_update" || input[1]["type"] != "additional_tools" {
			t.Fatalf("expected configuration_update then additional_tools: %#v", input)
		}
	})
}

// 13. Shell execution controls (3cb1dae6)
func TestParity59ShellControls(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"shell_call","id":"sh1","call_id":"sc1","status":"completed","action":{"commands":["ls"],"timeout_ms":5000,"max_output_length":1000}}
	]}`
	res, _ := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	}, respBody)
	tc := res.Content[0].(ToolCallContent)
	var inMap map[string]any
	if err := json.Unmarshal(tc.Input, &inMap); err != nil {
		t.Fatal(err)
	}
	if inMap["timeoutMs"].(float64) != 5000 || inMap["maxOutputLength"].(float64) != 1000 {
		t.Fatalf("shell input map: %#v", inMap)
	}

	// Top-level max_output_length also merged.
	respBody2 := `{"id":"r","status":"completed","output":[
		{"type":"shell_call","id":"sh1","call_id":"sc1","status":"completed","max_output_length":2222,"action":{"commands":["ls"],"max_output_length":1000}}
	]}`
	res2, _ := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	}, respBody2)
	tc2 := res2.Content[0].(ToolCallContent)
	var inMap2 map[string]any
	_ = json.Unmarshal(tc2.Input, &inMap2)
	if inMap2["maxOutputLength"].(float64) != 2222 {
		t.Fatalf("top-level max_output_length must be exposed: %#v", inMap2)
	}

	// Replay native shell call with camelCase controls.
	storeFalse := false
	_, body := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Store: &storeFalse,
		Messages: []Message{
			AssistantMessage{Content: []AssistantContent{ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID:       "sc1",
					ToolName:         "shell",
					Input:            json.RawMessage(`{"commands":["ls"],"timeoutMs":5000,"maxOutputLength":1000}`),
					ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "sh1"}},
				},
				ProviderExecuted: true,
			}}},
			ToolMessage{Content: []ToolContent{ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: "sc1",
					Output: ToolResultOutput{Type: "json", Value: map[string]any{
						"maxOutputLength": 1000,
						"output": []any{map[string]any{
							"stdout": "ok", "stderr": "", "outcome": map[string]any{"type": "exit", "exitCode": 0},
						}},
					}},
				},
				ToolName: "shell",
			}}},
		},
		Tools: []Tool{Shell(ShellArgs{})},
	}, parity59TextResp)
	input := parity59InputMaps(t, body)
	var sawCall, sawOut bool
	for _, it := range input {
		switch it["type"] {
		case "shell_call":
			sawCall = true
			act := it["action"].(map[string]any)
			if act["timeout_ms"].(float64) != 5000 {
				t.Fatalf("shell_call action timeout_ms: %#v", act)
			}
		case "shell_call_output":
			sawOut = true
			if it["max_output_length"].(float64) != 1000 {
				t.Fatalf("shell_call_output max_output_length: %#v", it)
			}
			outList := it["output"].([]any)
			outcome := outList[0].(map[string]any)["outcome"].(map[string]any)
			if outcome["exit_code"].(float64) != 0 {
				t.Fatalf("shell outcome exit_code: %#v", outcome)
			}
		}
	}
	if !sawCall || !sawOut {
		t.Fatalf("expected shell_call and shell_call_output: %#v", input)
	}
}

// 14. Code interpreter store=false combined item (8a979bad)
func TestParity59CodeInterpreterStoreFalse(t *testing.T) {
	mkMessages := func() []Message {
		return []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "run code"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolCallContentEmbed: ToolCallContentEmbed{
						ToolCallID:       "ci_call_1",
						ToolName:         "code_interpreter",
						Input:            json.RawMessage(`{"code":"print(1)","containerId":"cnt_1"}`),
						ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "ci_item_1"}},
					},
					ProviderExecuted: true,
				},
				TextContent{Text: "running..."},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: "ci_call_1",
						Output: ToolResultOutput{Type: "json", Value: map[string]any{
							"outputs": []any{map[string]any{"type": "logs", "logs": "1\n"}},
						}},
					},
					ToolName: "code_interpreter",
				},
				ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: "fn_call_9",
						Output:     ToolResultOutput{Type: "text", Value: "weather ok"},
					},
					ToolName: "get_weather",
				},
			}},
			UserMessage{Content: []UserContent{TextContent{Text: "what happened?"}}},
		}
	}
	ciTools := []Tool{{Type: "provider", ID: "openai.codeInterpreter", Name: "code_interpreter", Args: CodeInterpreterArgs{}}}

	_, body := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Store: boolPtr(false), Messages: mkMessages(), Tools: ciTools,
	}, parity59TextResp)
	input := parity59InputMaps(t, body)
	ciIdx := -1
	for i, it := range input {
		switch it["type"] {
		case "code_interpreter_call":
			if ciIdx >= 0 {
				t.Fatalf("duplicate code_interpreter_call items: %#v", input)
			}
			ciIdx = i
			if it["id"] != "ci_item_1" || it["status"] != "completed" || it["code"] != "print(1)" || it["container_id"] != "cnt_1" {
				t.Fatalf("combined item fields: %#v", it)
			}
			if it["outputs"] == nil {
				t.Fatalf("outputs missing: %#v", it)
			}
		case "function_call_output":
			if it["call_id"] == "ci_call_1" {
				t.Fatalf("consumed code_interpreter result must not also emit function_call_output: %#v", it)
			}
		}
	}
	if ciIdx < 0 {
		t.Fatalf("expected combined code_interpreter_call: %#v", input)
	}
	// Combined item must appear at the call's position (before assistant text "running...").
	textIdx := -1
	for i, it := range input {
		if it["role"] == "assistant" && it["content"] == "running..." {
			textIdx = i
		}
	}
	if textIdx == -1 || ciIdx > textIdx {
		t.Fatalf("combined item position wrong (ciIdx=%d textIdx=%d): %#v", ciIdx, textIdx, input)
	}

	// With store=true, no combined item is emitted (call/output normal paths used).
	_, bodyStore := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Store: boolPtr(true), Messages: mkMessages(), Tools: ciTools,
	}, parity59TextResp)
	for _, it := range parity59InputMaps(t, bodyStore) {
		if it["type"] == "code_interpreter_call" {
			t.Fatalf("store=true must not emit combined code_interpreter_call item: %#v", it)
		}
	}
}

// 15. inputTransformations (1a7440bc)
func TestParity59InputTransformations(t *testing.T) {
	respBody := `{"id":"r","status":"completed","input_transformations":[{"type":"message_removed","item_id":"m0"}],"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`
	res, _ := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	}, respBody)
	om := res.ProviderMetadata["openai"].(map[string]any)
	if om["inputTransformations"] == nil {
		t.Fatalf("expected inputTransformations metadata, got %#v", om)
	}

	// Stream.
	m := &openaiResponsesModel{modelID: "gpt-5.6"}
	partsCh := make(chan StreamPart, 64)
	go m.runResponsesStream(context.Background(), makeStreamResp(
		"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\",\"input_transformations\":[{\"type\":\"context_trimmed\"}]}}\n\n",
	), partsCh, &StreamResponse{}, nil, ResponsesStreamOptions{})
	var finish *StreamFinish
	for p := range partsCh {
		if sf, ok := p.(StreamFinish); ok {
			finish = &sf
		}
	}
	if finish == nil {
		t.Fatal("missing StreamFinish")
	}
	fom := finish.ProviderMetadata["openai"].(map[string]any)
	if fom["inputTransformations"] == nil || fom["responseId"] != "r1" {
		t.Fatalf("stream finish metadata: %#v", fom)
	}
}

// 16. Prompt cache options, diagnostics, breakpoint gating (0257b478, 5a645e92, 8f41a51)
func TestParity59PromptCache(t *testing.T) {
	t.Run("promptCacheOptions keys and nil omission", func(t *testing.T) {
		_, body := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"promptCacheOptions": map[string]any{
					"mode":                 "explicit",
					"ttl":                  "12h",
					"prewarm":              true,
					"comparisonResponseId": "resp_prev",
					"extraFutureKey":       "ok",
					"nilKey":               nil,
				},
			}},
		}, parity59TextResp)
		pco := body["prompt_cache_options"].(map[string]any)
		if pco["mode"] != "explicit" || pco["ttl"] != "12h" || pco["prewarm"] != true || pco["comparison_response_id"] != "resp_prev" || pco["extraFutureKey"] != "ok" {
			t.Fatalf("prompt_cache_options: %#v", pco)
		}
		if _, has := pco["comparisonResponseId"]; has {
			t.Fatalf("comparisonResponseId must be renamed: %#v", pco)
		}
		if _, has := pco["nilKey"]; has {
			t.Fatalf("nil keys must be omitted: %#v", pco)
		}
	})

	t.Run("promptCacheDiagnostics generate and stream", func(t *testing.T) {
		respBody := `{"id":"r","status":"completed","prompt_cache_diagnostics":{"misses":["prefix"]},"output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`
		res, _ := parity59Generate(t, "gpt-5.6", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		om := res.ProviderMetadata["openai"].(map[string]any)
		if om["promptCacheDiagnostics"] == nil {
			t.Fatalf("non-stream promptCacheDiagnostics missing: %#v", om)
		}

		m := &openaiResponsesModel{modelID: "gpt-5.6"}
		partsCh := make(chan StreamPart, 64)
		go m.runResponsesStream(context.Background(), makeStreamResp(
			"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\",\"prompt_cache_diagnostics\":{\"hits\":2}}}\n\n",
		), partsCh, &StreamResponse{}, nil, ResponsesStreamOptions{})
		for p := range partsCh {
			if sf, ok := p.(StreamFinish); ok {
				fom := sf.ProviderMetadata["openai"].(map[string]any)
				if fom["promptCacheDiagnostics"] == nil {
					t.Fatalf("stream promptCacheDiagnostics missing: %#v", fom)
				}
			}
		}
	})

	t.Run("breakpoint gating across model families", func(t *testing.T) {
		mkPart := func() ToolResultContent {
			return ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: "c1",
					Output:     ToolResultOutput{Type: "text", Value: "ok"},
					ProviderOptions: ProviderMetadata{"openai": map[string]any{
						"promptCacheBreakpoint": map[string]any{"mode": "explicit"},
					}},
				},
				ToolName: "f",
			}
		}
		for _, tc := range []struct {
			model string
			want  bool
		}{
			{"gpt-4o", false},
			{"gpt-4.1", false},
			{"gpt-5", false},
			{"gpt-5.5", false},
			{"o3", false},
			{"gpt-5.6", true},
			{"gpt-5.6-sol", true},
			{"gpt-6-sol", true},
			{"my-proxy-deployment", true},
		} {
			m := &openaiResponsesModel{modelID: tc.model}
			items, warns, err := m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{mkPart()}}, 0, nil, false, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			item := items[0].(map[string]any)
			_, isArr := item["output"].([]any)
			if isArr != tc.want {
				t.Fatalf("model %s: output array=%v, want %v (item=%v)", tc.model, isArr, tc.want, item)
			}
			if !tc.want && !parity59HasFeatureWarning(warns, "unsupported", "promptCacheBreakpoint") {
				t.Fatalf("model %s: expected promptCacheBreakpoint warning, got %v", tc.model, warns)
			}
		}
	})
}

// 17. Tool errors and argument serialization (32ff7ad3, 4ae6986c)
func TestParity59ToolErrorsAndArgs(t *testing.T) {
	_, body := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
		Messages: []Message{
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: "c1", ToolName: "f", Input: json.RawMessage("not json"),
				}},
				ToolCallContent{ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: "c2", ToolName: "f", Input: json.RawMessage(`{"valid":true}`),
				}},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{ToolCallID: "c1", Output: ToolResultOutput{Type: "error-text", Value: "boom"}},
					ToolName:          "f",
				},
				ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{ToolCallID: "c2", Output: ToolResultOutput{Type: "error-json", Value: map[string]any{"code": 500}}},
					ToolName:          "f",
				},
			}},
		},
	}, parity59TextResp)
	input := parity59InputMaps(t, body)
	// Function call 0: invalid JSON string -> JSON-encoded string.
	if input[0]["arguments"] != `"not json"` {
		t.Fatalf("invalid arguments serialization: %v", input[0]["arguments"])
	}
	// Function call 1: valid JSON kept verbatim.
	if input[1]["arguments"] != `{"valid":true}` {
		t.Fatalf("valid arguments serialization: %v", input[1]["arguments"])
	}
	// Tool results wrapped in {"error":...}.
	if input[2]["output"] != `{"error":"boom"}` {
		t.Fatalf("error-text output: %v", input[2]["output"])
	}
	if input[3]["output"] != `{"error":{"code":500}}` {
		t.Fatalf("error-json output: %v", input[3]["output"])
	}
}

// 18. Reasoning resolution & effective effort sampling (61a315e3, 6c59fb1d)
func TestParity59ReasoningResolutionAndSampling(t *testing.T) {
	temp := 0.5
	topP := 0.8

	t.Run("provider effort wins verbatim", func(t *testing.T) {
		_, body := parity59Generate(t, "gpt-5", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"reasoningEffort": "some-custom-effort",
			}},
			Reasoning: &ReasoningConfig{Effort: strP("low")},
		}, parity59TextResp)
		r := body["reasoning"].(map[string]any)
		if r["effort"] != "some-custom-effort" {
			t.Fatalf("provider reasoningEffort must win verbatim: %#v", r)
		}
	})

	t.Run("top-level effort maps to supported efforts", func(t *testing.T) {
		// gpt-5.1 supports none/low/medium/high (no minimal): minimal maps to low with warning.
		res, body := parity59Generate(t, "gpt-5.1", ResponsesGenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: &ReasoningConfig{Effort: strP("minimal")},
		}, parity59TextResp)
		r := body["reasoning"].(map[string]any)
		if r["effort"] != "low" {
			t.Fatalf("minimal on gpt-5.1 should map to low: %#v", r)
		}
		hasCompat := false
		for _, w := range res.Warnings {
			if w.Type == "compatibility" && w.Feature == "reasoning" {
				hasCompat = true
			}
		}
		if !hasCompat {
			t.Fatalf("expected compatibility warning for mapped effort: %v", res.Warnings)
		}

		// 'none' unsupported on gpt-5 (minimal/low/medium/high) -> maps to minimal, never none.
		_, body2 := parity59Generate(t, "gpt-5", ResponsesGenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: &ReasoningConfig{Effort: strP("none")},
		}, parity59TextResp)
		if body2["reasoning"].(map[string]any)["effort"] != "minimal" {
			t.Fatalf("none on gpt-5 should map to minimal: %#v", body2["reasoning"])
		}

		// Unknown supported list (nil on gpt-4o) with ForceReasoning=true passes effort through unchanged.
		_, body3 := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ForceReasoning: boolPtr(true),
			Reasoning:      &ReasoningConfig{Effort: strP("xhigh")},
		}, parity59TextResp)
		if body3["reasoning"].(map[string]any)["effort"] != "xhigh" {
			t.Fatalf("nil supported list with ForceReasoning should pass effort directly: %#v", body3["reasoning"])
		}

		// Without ForceReasoning, non-reasoning gpt-4o omits reasoning entirely.
		_, body4 := parity59Generate(t, "gpt-4o", ResponsesGenerateOptions{
			Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Reasoning: &ReasoningConfig{Effort: strP("high")},
		}, parity59TextResp)
		if _, has := body4["reasoning"]; has {
			t.Fatalf("non-reasoning model must omit reasoning key: %#v", body4["reasoning"])
		}
	})

	t.Run("configuration update changes effective effort for sampling", func(t *testing.T) {
		// gpt-6-sol supports sampling at effort none. Request starts high, message updates to none -> keep temp/topP.
		res1, body1 := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{
				SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "none"}}},
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			},
			Temperature: &temp,
			TopP:        &topP,
			Reasoning:   &ReasoningConfig{Effort: strP("high")},
		}, parity59TextResp)
		if body1["temperature"] == nil || body1["top_p"] == nil {
			t.Fatalf("effective effort none on gpt-6-sol should keep temperature/topP: %#v warns=%v", body1, res1.Warnings)
		}

		// Reverse: request none, message updates to high -> strip temperature/topP.
		_, body2 := parity59Generate(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages: []Message{
				SystemMessage{ProviderOptions: ProviderMetadata{"openai": map[string]any{"reasoningEffortUpdate": "high"}}},
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			},
			Temperature: &temp,
			TopP:        &topP,
			Reasoning:   &ReasoningConfig{Effort: strP("none")},
		}, parity59TextResp)
		if body2["temperature"] != nil || body2["top_p"] != nil {
			t.Fatalf("effective effort high on gpt-6-sol must strip temperature/topP: %#v", body2)
		}

		// gpt-5.1 at effort none keeps temp/topP without message updates.
		_, body3 := parity59Generate(t, "gpt-5.1", ResponsesGenerateOptions{
			Messages:    []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			Temperature: &temp,
			TopP:        &topP,
			Reasoning:   &ReasoningConfig{Effort: strP("none")},
		}, parity59TextResp)
		if body3["temperature"] == nil || body3["top_p"] == nil {
			t.Fatalf("gpt-5.1 effort none should keep temp/topP: %#v", body3)
		}
	})
}
