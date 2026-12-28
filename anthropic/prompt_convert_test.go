package anthropic

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
)

func TestPromptConvertResponseRequestReplay(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"server_tool_use","id":"srv","name":"web_search","input":{"query":"go"},"dynamic":true,"caller":{"type":"code_execution_20250825","tool_id":"code"},"future":"kept","provider_metadata":{"bad":true}},{"type":"web_search_tool_result","tool_use_id":"srv","caller":{"type":"direct"},"content":[{"type":"web_search_result","url":"https://example.com","title":"Example","encrypted_content":"cipher","page_age":"today"}],"future_result":7},{"type":"text","text":"answer","citations":[{"type":"web_search_result_location","encrypted_index":"index","cited_text":"quote"}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{result.Content[0].(ServerToolUseContent), result.Content[1].(ToolResultContent), result.Content[2].(TextContent)}}})
	got, err := json.Marshal(messages[0])
	if err != nil {
		t.Fatal(err)
	}
	wantParts := []string{`"type":"server_tool_use"`, `"dynamic":true`, `"caller":{"tool_id":"code","type":"code_execution_20250825"}`, `"future":"kept"`, `"type":"web_search_tool_result"`, `"future_result":7`, `"encrypted_content":"cipher"`, `"encrypted_index":"index"`}
	for _, part := range wantParts {
		if !strings.Contains(string(got), part) {
			t.Fatalf("replay %s missing %s", got, part)
		}
	}
	if strings.Contains(string(got), "provider_metadata") {
		t.Fatalf("replay contains provider_metadata: %s", got)
	}
}

func TestPromptConvertUnknownSpecializedResultPayloadSurvives(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"text_editor_code_execution_tool_result","tool_use_id":"edit","content":{"type":"text_editor_code_execution_view_result","content":"file","file_type":"text","num_lines":1,"future_nested":true}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{result.Content[0].(ToolResultContent)}}})
	got, _ := json.Marshal(messages[0].Content[0])
	for _, part := range []string{`"type":"text_editor_code_execution_tool_result"`, `"type":"text_editor_code_execution_view_result"`, `"future_nested":true`} {
		if !strings.Contains(string(got), part) {
			t.Fatalf("result %s missing %s", got, part)
		}
	}
}

func TestPromptConvertToolInputNormalization(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input json.RawMessage
		want  string
	}{
		{name: "nil input", input: nil, want: `{}`},
		{name: "empty raw input", input: json.RawMessage{}, want: `{}`},
		{name: "object unchanged", input: json.RawMessage(`{"city":"SF"}`), want: `{"city":"SF"}`},
		{name: "object keys sorted", input: json.RawMessage(`{"b":2,"a":1}`), want: `{"a":1,"b":2}`},
		{name: "stringified object", input: json.RawMessage(`"{\"city\":\"SF\"}"`), want: `{"city":"SF"}`},
		{name: "stringified empty object", input: json.RawMessage(`"{}"`), want: `{}`},
		{name: "stringified array", input: json.RawMessage(`"[1,2]"`), want: `{"rawInvalidInput":"[1,2]"}`},
		{name: "raw array", input: json.RawMessage(`[1,2]`), want: `{"rawInvalidInput":[1,2]}`},
		{name: "json string with unparseable text", input: json.RawMessage(`"not json"`), want: `{"rawInvalidInput":"not json"}`},
		{name: "raw unparseable text", input: json.RawMessage(`not json`), want: `{"rawInvalidInput":"not json"}`},
		{name: "raw invalid token", input: json.RawMessage(`bad`), want: `{"rawInvalidInput":"bad"}`},
		{name: "stringified scalar", input: json.RawMessage(`"42"`), want: `{"rawInvalidInput":"42"}`},
		{name: "raw number", input: json.RawMessage(`1`), want: `{"rawInvalidInput":1}`},
		{name: "json string with bare word", input: json.RawMessage(`"x"`), want: `{"rawInvalidInput":"x"}`},
		{name: "raw null", input: json.RawMessage(`null`), want: `{"rawInvalidInput":null}`},
		{name: "stringified null", input: json.RawMessage(`"null"`), want: `{"rawInvalidInput":"null"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{ToolCallContent{ToolCallID: "id", ToolName: "tool", Input: tc.input}}}})
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			want := `{"model":"claude","messages":[{"role":"assistant","content":[{"id":"id","input":` + tc.want + `,"name":"tool","type":"tool_use"}]}],"max_tokens":64}`
			if string(got) != want {
				t.Fatalf("request = %s, want %s", got, want)
			}
		})
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{
		ServerToolUseContent{ID: "srv", Name: "web_search", Input: json.RawMessage(`"{\"query\":\"go\"}"`)},
		MCPToolUseContent{ID: "mcp", Name: "lookup", ServerName: "server", Input: json.RawMessage(`"{\"term\":\"sdk\"}"`)},
	}}})
	got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"claude","messages":[{"role":"assistant","content":[{"id":"srv","input":{"query":"go"},"name":"web_search","type":"server_tool_use"},{"id":"mcp","input":{"term":"sdk"},"name":"lookup","server_name":"server","type":"mcp_tool_use"}]}],"max_tokens":64}`
	if string(got) != want {
		t.Fatalf("provider tool request = %s, want %s", got, want)
	}
}

// Fixture pinned from vercel/ai PR #16312 merge commit
// 19c5ee243b29734ff9e0b727bcd5ab6d689285cf,
// packages/anthropic/src/convert-to-anthropic-prompt.test.ts:1771-1894:
// [text, client tool_use, server_tool_use, provider result] ->
// [text, server_tool_use, provider result, client tool_use].
func TestPromptConvertMixedToolOrderingIsStableAndLocal(t *testing.T) {
	contents := []AssistantContent{
		TextContent{Text: "A"},
		ToolCallContent{ToolCallID: "c1", ToolName: "client1", Input: json.RawMessage(`{}`)},
		ServerToolUseContent{ID: "p1", Name: "web_search", Input: json.RawMessage(`{}`)},
		ToolResultContent{Type: "web_search_tool_result", ToolCallID: "p1", ProviderExecuted: true},
		TextContent{Text: "B"},
		ToolCallContent{ToolCallID: "c2", ToolName: "client2", Input: json.RawMessage(`{}`)},
		ServerToolUseContent{ID: "p2", Name: "web_fetch", Input: json.RawMessage(`{}`)},
	}
	blocks := convertAssistantContent(contents)
	want := []string{"text", "server_tool_use", "web_search_tool_result", "tool_use", "text", "server_tool_use", "tool_use"}
	for i := range want {
		if blocks[i].Type != want[i] {
			t.Fatalf("order[%d] = %s, all=%#v", i, blocks[i].Type, blocks)
		}
	}
}

func TestPromptConvertTypedFieldsWinOverRaw(t *testing.T) {
	call := ToolCallContent{ToolCallID: "typed-id", ToolName: "typed-name", Input: json.RawMessage(`{"typed":true}`), Raw: map[string]json.RawMessage{
		"type": json.RawMessage(`"server_tool_use"`), "id": json.RawMessage(`"raw-id"`), "name": json.RawMessage(`"raw-name"`), "input": json.RawMessage(`{"raw":true}`), "provider_metadata": json.RawMessage(`{"bad":true}`), "future": json.RawMessage(`42`),
	}}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{call}}})
	got, _ := json.Marshal(messages[0].Content[0])
	if string(got) != `{"future":42,"id":"typed-id","input":{"typed":true},"name":"typed-name","type":"tool_use"}` {
		t.Fatalf("block = %s", got)
	}
}

func TestPromptConvertTypedNestedResultWinsAndClearsRaw(t *testing.T) {
	result := ToolResultContent{Type: "web_search_tool_result", ToolCallID: "id", Result: []ToolResultPart{WebSearchResult{Type: "web_search_result", URL: "typed", Title: ""}}, RawContent: json.RawMessage(`[{"type":"web_search_result","url":"raw","title":"raw title","encrypted_content":"raw cipher","page_age":"old","future":{"kept":true}}]`)}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{result}}})
	got, _ := json.Marshal(messages[0].Content[0])
	want := `{"content":[{"future":{"kept":true},"type":"web_search_result","url":"typed"}],"tool_use_id":"id","type":"web_search_tool_result"}`
	if string(got) != want {
		t.Fatalf("block = %s, want %s", got, want)
	}
}

func TestPromptConvertRawSupportedKeysCannotReappearAfterClearing(t *testing.T) {
	block := apiContentBlock{Type: "web_search_result", Raw: map[string]json.RawMessage{"encrypted_content": json.RawMessage(`"cipher"`), "page_age": json.RawMessage(`"old"`), "source": json.RawMessage(`{"future":true}`), "future": json.RawMessage(`1`)}}
	got, _ := json.Marshal(block)
	if string(got) != `{"future":1,"source":{"future":true},"type":"web_search_result"}` {
		t.Fatalf("block = %s", got)
	}

	document := apiContentBlock{Type: "document", Raw: map[string]json.RawMessage{"source": json.RawMessage(`{"type":"url","url":"raw"}`), "citations": json.RawMessage(`[1]`)}}
	got, _ = json.Marshal(document)
	if string(got) != `{"type":"document"}` {
		t.Fatalf("document = %s", got)
	}
}

func TestPromptConvertOrdinaryToolResultRemainsClientOwnedDuringOrdering(t *testing.T) {
	blocks := convertAssistantContent([]AssistantContent{
		ToolCallContent{ToolCallID: "call", ToolName: "client", Input: json.RawMessage(`{}`)},
		ToolResultContent{ToolCallID: "call", Result: []ToolResultPart{ToolResultText{Text: "client result"}}},
		ServerToolUseContent{ID: "server", Name: "web_search", Input: json.RawMessage(`{}`)},
		ToolResultContent{Type: "web_search_tool_result", ToolCallID: "server"},
	})
	want := []string{"server_tool_use", "web_search_tool_result", "tool_use", "tool_result"}
	for i := range want {
		if blocks[i].Type != want[i] {
			t.Fatalf("order[%d] = %s, all=%#v", i, blocks[i].Type, blocks)
		}
	}
}

func TestPromptConvertUserProviderResultPreservesNativeShape(t *testing.T) {
	content := ToolResultContent{Type: "mcp_tool_result", ToolCallID: "mcp", IsError: true, Dynamic: true, Caller: &ToolCallCallerInfo{Type: "direct"}, Result: []ToolResultPart{ToolResultText{Text: "typed"}}, Raw: map[string]json.RawMessage{"future": json.RawMessage(`7`)}}
	_, messages := convertPrompt([]Message{UserMessage{Content: []UserContent{content}}})
	got, _ := json.Marshal(messages[0].Content[0])
	for _, part := range []string{`"type":"mcp_tool_result"`, `"tool_use_id":"mcp"`, `"is_error":true`, `"dynamic":true`, `"caller":{"type":"direct"}`, `"future":7`, `"text":"typed"`} {
		if !strings.Contains(string(got), part) {
			t.Fatalf("user result %s missing %s", got, part)
		}
	}
}

func TestPromptConvertWebFetchResultPreservesNestedDocumentSource(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"web_fetch_tool_result","tool_use_id":"fetch","content":[{"type":"web_fetch_result","url":"https://page.example","retrieved_at":"today","content":{"type":"document","source":{"type":"url","media_type":"text/html","data":"encoded","url":"https://source.example/doc"}}}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	fetch := result.Content[0].(ToolResultContent).Result[0].(WebFetchResult)
	if got, want := fetch.Content.Source, (DocumentSource{Type: "url", MediaType: "text/html", Data: "encoded", URL: "https://source.example/doc"}); got != want {
		t.Fatalf("nested source = %#v, want %#v", got, want)
	}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{result.Content[0].(ToolResultContent)}}})
	got, _ := json.Marshal(messages[0].Content[0])
	for _, part := range []string{`"media_type":"text/html"`, `"data":"encoded"`, `"url":"https://source.example/doc"`} {
		if !strings.Contains(string(got), part) {
			t.Fatalf("replay %s missing %s", got, part)
		}
	}
}

func TestPromptConvertUnknownResultArrayEntryRetainsOrderAndTypedOverrides(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"web_search_tool_result","tool_use_id":"search","content":[{"type":"web_search_result","url":"first-raw","title":"First"},{"type":"future_result","value":7},{"type":"web_search_result","url":"last-raw","title":"Last"}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	toolResult := result.Content[0].(ToolResultContent)
	if len(toolResult.Result) != 3 {
		t.Fatalf("parts = %#v", toolResult.Result)
	}
	if unknown, ok := toolResult.Result[1].(ToolResultUnknown); !ok || unknown.Type != "future_result" {
		t.Fatalf("middle part = %#v", toolResult.Result[1])
	}
	toolResult.Result[0] = WebSearchResult{Type: "web_search_result", URL: "first-typed", Title: "First"}
	toolResult.Result[2] = WebSearchResult{Type: "web_search_result", URL: "last-typed", Title: "Last"}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{toolResult}}})
	got, _ := json.Marshal(messages[0].Content[0])
	want := `{"content":[{"title":"First","type":"web_search_result","url":"first-typed"},{"type":"future_result","value":7},{"title":"Last","type":"web_search_result","url":"last-typed"}],"tool_use_id":"search","type":"web_search_tool_result"}`
	if string(got) != want {
		t.Fatalf("block = %s, want %s", got, want)
	}
}

func TestPromptConvertCallerPreservesUnknownFieldsAndTypedFieldsWin(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"server_tool_use","id":"srv","name":"tool","input":{},"caller":{"type":"raw-type","tool_id":"raw-tool","future":{"kept":true}}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	call := result.Content[0].(ServerToolUseContent)
	call.Caller.Type = "typed-type"
	call.Caller.ToolID = "typed-tool"
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{call}}})
	got, _ := json.Marshal(messages[0].Content[0])
	want := `{"caller":{"future":{"kept":true},"tool_id":"typed-tool","type":"typed-type"},"id":"srv","input":{},"name":"tool","type":"server_tool_use"}`
	if string(got) != want {
		t.Fatalf("block = %s, want %s", got, want)
	}
}

func TestPromptConvertAssistantTextPreservesUnknownFieldsAndTypedFieldsWin(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"text","text":"raw text","citations":[{"type":"raw"}],"future":{"kept":true}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	text := result.Content[0].(TextContent)
	text.Text = "typed text"
	text.Citations = []Citation{{Type: "typed"}}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{text}}})
	got, _ := json.Marshal(messages[0].Content[0])
	want := `{"citations":[{"type":"typed"}],"future":{"kept":true},"text":"typed text","type":"text"}`
	if string(got) != want {
		t.Fatalf("block = %s, want %s", got, want)
	}
}

func TestPromptConvertMCPAndProviderBlocksRoundTripFromResponse(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"tool_use","id":"client","name":"client_tool","input":{"value":1},"dynamic":true,"caller":{"type":"direct","future":"caller"}},{"type":"mcp_tool_use","id":"mcp","name":"lookup","server_name":"tools","input":{"query":"go"},"dynamic":true,"future_call":true},{"type":"mcp_tool_result","tool_use_id":"mcp","content":[{"type":"text","text":"found"}],"dynamic":true,"caller":{"type":"direct"},"future_result":2}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{
		result.Content[0].(ToolCallContent),
		result.Content[1].(MCPToolUseContent),
		result.Content[2].(ToolResultContent),
	}}})
	got, err := json.Marshal(messages[0])
	if err != nil {
		t.Fatal(err)
	}
	want := `{"role":"assistant","content":[{"dynamic":true,"future_call":true,"id":"mcp","input":{"query":"go"},"name":"lookup","server_name":"tools","type":"mcp_tool_use"},{"caller":{"type":"direct"},"content":[{"text":"found","type":"text"}],"dynamic":true,"future_result":2,"tool_use_id":"mcp","type":"mcp_tool_result"},{"caller":{"future":"caller","type":"direct"},"dynamic":true,"id":"client","input":{"value":1},"name":"client_tool","type":"tool_use"}]}`
	if string(got) != want {
		t.Fatalf("replay = %s, want %s", got, want)
	}
}

func TestPromptConvertFileIDSources(t *testing.T) {
	for _, tc := range []struct {
		name       string
		content    UserContent
		want       string
		wantNoKeys bool
	}{
		{
			name: "tool result image file ID",
			content: ToolResultContent{ToolCallID: "call-img", Result: []ToolResultPart{ToolResultImage{
				Source: ImageSource{Type: "base64", FileID: "file_img_123", MediaType: "image/png", Data: "ignored", URL: "https://ignored.example/img.png"},
			}}},
			want:       `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"file","file_id":"file_img_123"},"type":"image"}],"tool_use_id":"call-img","type":"tool_result"}]}],"max_tokens":64}`,
			wantNoKeys: true,
		},
		{
			name: "tool result document file ID",
			content: ToolResultContent{ToolCallID: "call-doc", Result: []ToolResultPart{ToolResultDocument{
				Source: DocumentSource{FileID: "file_doc_456", MediaType: "application/pdf", Data: "ignored", URL: "https://ignored.example/doc.pdf"},
			}}},
			want:       `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"file","file_id":"file_doc_456"},"type":"document"}],"tool_use_id":"call-doc","type":"tool_result"}]}],"max_tokens":64}`,
			wantNoKeys: true,
		},
		{
			name:       "top-level image file ID",
			content:    ImageContent{Source: ImageSource{FileID: "file_img_123", MediaType: "image/png", Data: "ignored"}},
			want:       `{"model":"claude","messages":[{"role":"user","content":[{"source":{"type":"file","file_id":"file_img_123"},"type":"image"}]}],"max_tokens":64}`,
			wantNoKeys: true,
		},
		{
			name:       "top-level document file ID",
			content:    DocumentContent{Source: DocumentSource{FileID: "file_doc_456"}},
			want:       `{"model":"claude","messages":[{"role":"user","content":[{"source":{"type":"file","file_id":"file_doc_456"},"type":"document"}]}],"max_tokens":64}`,
			wantNoKeys: true,
		},
		{
			name:    "tool result image base64 unchanged",
			content: ToolResultContent{ToolCallID: "call-img", Result: []ToolResultPart{ToolResultImage{Source: ImageSource{MediaType: "image/png", Data: "aGVsbG8="}}}},
			want:    `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="},"type":"image"}],"tool_use_id":"call-img","type":"tool_result"}]}],"max_tokens":64}`,
		},
		{
			name:    "tool result document base64 unchanged",
			content: ToolResultContent{ToolCallID: "call-doc", Result: []ToolResultPart{ToolResultDocument{Source: DocumentSource{Type: "base64", MediaType: "application/pdf", Data: "cGRm"}}}},
			want:    `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"base64","media_type":"application/pdf","data":"cGRm"},"type":"document"}],"tool_use_id":"call-doc","type":"tool_result"}]}],"max_tokens":64}`,
		},
		{
			name:    "top-level image base64 unchanged",
			content: ImageContent{Source: ImageSource{MediaType: "image/png", Data: "aGVsbG8="}},
			want:    `{"model":"claude","messages":[{"role":"user","content":[{"source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="},"type":"image"}]}],"max_tokens":64}`,
		},
		{
			name:    "top-level image URL unchanged",
			content: ImageContent{Source: ImageSource{Type: "url", URL: "https://example.com/img.png"}},
			want:    `{"model":"claude","messages":[{"role":"user","content":[{"source":{"type":"url","url":"https://example.com/img.png"},"type":"image"}]}],"max_tokens":64}`,
		},
		{
			name:    "top-level document URL unchanged",
			content: DocumentContent{Source: DocumentSource{Type: "url", MediaType: "application/pdf", URL: "https://example.com/doc.pdf"}},
			want:    `{"model":"claude","messages":[{"role":"user","content":[{"source":{"type":"url","media_type":"application/pdf","url":"https://example.com/doc.pdf"},"type":"document"}]}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt([]Message{UserMessage{Content: []UserContent{tc.content}}})
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("request = %s, want %s", got, tc.want)
			}
			if tc.wantNoKeys {
				for _, key := range []string{`"media_type":`, `"data":`, `"url":`} {
					if strings.Contains(string(got), key) {
						t.Fatalf("file ID request contains %s: %s", key, got)
					}
				}
			}
		})
	}
}

func TestPromptConvertFileIDToolResultRoundTrip(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"tool_result","tool_use_id":"call-img","content":[{"type":"image","source":{"type":"file","file_id":"file_img_123"}}]},{"type":"tool_result","tool_use_id":"call-doc","content":[{"type":"document","source":{"type":"file","file_id":"file_doc_456"}}]},{"type":"web_fetch_tool_result","tool_use_id":"call-wf","content":[{"type":"web_fetch_result","url":"https://example.com/doc","content":{"type":"document","source":{"type":"file","file_id":"file_wf_789"}}}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Content) != 3 {
		t.Fatalf("content = %#v", result.Content)
	}

	imgResult := result.Content[0].(ToolResultContent)
	if got := imgResult.Result[0].(ToolResultImage).Source.FileID; got != "file_img_123" {
		t.Fatalf("parsed image FileID = %q, want file_img_123", got)
	}
	docResult := result.Content[1].(ToolResultContent)
	if got := docResult.Result[0].(ToolResultDocument).Source.FileID; got != "file_doc_456" {
		t.Fatalf("parsed document FileID = %q, want file_doc_456", got)
	}
	wfResult := result.Content[2].(ToolResultContent)
	if got := wfResult.Result[0].(WebFetchResult).Content.Source.FileID; got != "file_wf_789" {
		t.Fatalf("parsed web fetch FileID = %q, want file_wf_789", got)
	}

	// Replay from typed Result parts (without RawContent, whose raw merge would
	// re-inject file_id from raw JSON and mask a lost typed FileID).
	for _, tc := range []struct {
		name string
		tr   ToolResultContent
		want string
	}{
		{
			name: "image file ID survives parse and replay",
			tr:   ToolResultContent{ToolCallID: imgResult.ToolCallID, Result: imgResult.Result},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"file","file_id":"file_img_123"},"type":"image"}],"tool_use_id":"call-img","type":"tool_result"}]}],"max_tokens":64}`,
		},
		{
			name: "document file ID survives parse and replay",
			tr:   ToolResultContent{ToolCallID: docResult.ToolCallID, Result: docResult.Result},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"source":{"type":"file","file_id":"file_doc_456"},"type":"document"}],"tool_use_id":"call-doc","type":"tool_result"}]}],"max_tokens":64}`,
		},
		{
			name: "web fetch document file ID survives parse and replay",
			tr:   ToolResultContent{Type: wfResult.Type, ToolCallID: wfResult.ToolCallID, Result: wfResult.Result},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"content":[{"content":{"source":{"type":"file","file_id":"file_wf_789"},"type":"document"},"type":"web_fetch_result","url":"https://example.com/doc"}],"tool_use_id":"call-wf","type":"web_fetch_tool_result"}]}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt([]Message{UserMessage{Content: []UserContent{tc.tr}}})
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("replay request = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestPromptConvertFileIDBetaHeader(t *testing.T) {
	provider := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	betasFor := func(t *testing.T, model *anthropicLanguageModel, messages []Message) []string {
		t.Helper()
		_, _, modelOptions, _, err := model.buildRequestWithOptions(GenerateOptions{Messages: messages}, false)
		if err != nil {
			t.Fatal(err)
		}
		headers, err := model.provider.headersForOptions(modelOptions)
		if err != nil {
			t.Fatal(err)
		}
		return headers.Values("anthropic-beta")
	}
	countFilesBeta := func(values []string) int {
		count := 0
		for _, v := range values {
			if v == "files-api-2025-04-14" {
				count++
			}
		}
		return count
	}

	model := provider.Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	for _, tc := range []struct {
		name     string
		messages []Message
	}{
		{
			name: "tool result image file ID",
			messages: []Message{UserMessage{Content: []UserContent{ToolResultContent{ToolCallID: "c1", Result: []ToolResultPart{
				ToolResultImage{Source: ImageSource{FileID: "file_img_123"}},
			}}}}},
		},
		{
			name:     "top-level image file ID",
			messages: []Message{UserMessage{Content: []UserContent{ImageContent{Source: ImageSource{FileID: "file_img_123"}}}}},
		},
		{
			name:     "top-level document file ID",
			messages: []Message{UserMessage{Content: []UserContent{DocumentContent{Source: DocumentSource{FileID: "file_doc_456"}}}}},
		},
		{
			name: "tool result document file ID",
			messages: []Message{UserMessage{Content: []UserContent{ToolResultContent{ToolCallID: "c1", Result: []ToolResultPart{
				ToolResultDocument{Source: DocumentSource{FileID: "file_doc_456"}},
			}}}}},
		},
		{
			name:     "cache controlled image file ID",
			messages: []Message{UserMessage{Content: []UserContent{CacheControlledImageContent{Source: ImageSource{FileID: "file_img_123"}}}}},
		},
		{
			name:     "cache controlled document file ID",
			messages: []Message{UserMessage{Content: []UserContent{CacheControlledDocumentContent{Source: DocumentSource{FileID: "file_doc_456"}}}}},
		},
		{
			name: "assistant message tool result file ID",
			messages: []Message{AssistantMessage{Content: []AssistantContent{ToolResultContent{ToolCallID: "c1", Result: []ToolResultPart{
				ToolResultImage{Source: ImageSource{FileID: "file_img_123"}},
			}}}}},
		},
		{
			name: "web fetch result file ID",
			messages: []Message{UserMessage{Content: []UserContent{ToolResultContent{ToolCallID: "c1", Result: []ToolResultPart{
				WebFetchResult{Type: "web_fetch_result", URL: "https://example.com/doc", Content: DocumentContent{Source: DocumentSource{FileID: "file_web_789"}}},
			}}}}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := betasFor(t, model, tc.messages)
			if count := countFilesBeta(got); count != 1 {
				t.Fatalf("anthropic-beta = %#v, want files-api-2025-04-14 exactly once", got)
			}
		})
	}

	noFileID := []Message{UserMessage{Content: []UserContent{
		TextContent{Text: "hi"},
		ImageContent{Source: ImageSource{MediaType: "image/png", Data: "abc"}},
		DocumentContent{Source: DocumentSource{Type: "url", URL: "https://example.com/doc.pdf"}},
	}}}
	if got := betasFor(t, model, noFileID); len(got) != 0 {
		t.Fatalf("anthropic-beta without file ID = %#v, want none", got)
	}

	explicitModel := provider.Model("claude-sonnet-4-5", ModelOptions{AnthropicBeta: []string{"files-api-2025-04-14"}}).(*anthropicLanguageModel)
	withFileID := []Message{UserMessage{Content: []UserContent{ImageContent{Source: ImageSource{FileID: "file_img_123"}}}}}
	if got := betasFor(t, explicitModel, withFileID); len(got) != 1 || got[0] != "files-api-2025-04-14" {
		t.Fatalf("anthropic-beta with explicit beta and file ID = %#v, want single files-api-2025-04-14", got)
	}
	if got := betasFor(t, explicitModel, noFileID); len(got) != 1 || got[0] != "files-api-2025-04-14" {
		t.Fatalf("anthropic-beta with explicit beta and no file ID = %#v, want single files-api-2025-04-14", got)
	}
}

func TestPromptConvertMidConversationSystemMessages(t *testing.T) {
	cache := &CacheControl{Type: "ephemeral"}
	userHi := UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}

	for _, tc := range []struct {
		name  string
		flag  *bool
		input []Message
		want  string
	}{
		{
			name:  "default omitted flag hoists later system to top-level",
			flag:  nil,
			input: []Message{userHi, SystemMessage{Content: "be concise", CacheControl: cache}},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]}],"system":[{"cache_control":{"type":"ephemeral"},"text":"be concise","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "explicit false flag hoists later system to top-level",
			flag:  boolPtr(false),
			input: []Message{userHi, SystemMessage{Content: "be concise", CacheControl: cache}},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]}],"system":[{"cache_control":{"type":"ephemeral"},"text":"be concise","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "flag true keeps later system inline without top-level system",
			flag:  boolPtr(true),
			input: []Message{userHi, SystemMessage{Content: "be concise", CacheControl: cache}},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]},{"role":"system","content":[{"cache_control":{"type":"ephemeral"},"text":"be concise","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name:  "flag true still hoists leading system message",
			flag:  boolPtr(true),
			input: []Message{SystemMessage{Content: "initial"}, userHi},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]}],"system":[{"text":"initial","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "flag true hoists leading system and keeps later system inline",
			flag:  boolPtr(true),
			input: []Message{SystemMessage{Content: "initial"}, userHi, SystemMessage{Content: "be concise"}},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]},{"role":"system","content":[{"text":"be concise","type":"text"}]}],"system":[{"text":"initial","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "subsequent inline system with empty text keeps cache control",
			input: []Message{SystemMessage{Content: "initial"}, SystemMessage{Content: "", CacheControl: cache}},
			want:  `{"model":"claude","messages":[{"role":"system","content":[{"cache_control":{"type":"ephemeral"},"type":"text"}]}],"system":[{"text":"initial","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "flag true inline system with empty text keeps cache control",
			flag:  boolPtr(true),
			input: []Message{userHi, SystemMessage{Content: "", CacheControl: cache}},
			want:  `{"model":"claude","messages":[{"role":"user","content":[{"text":"hi","type":"text"}]},{"role":"system","content":[{"cache_control":{"type":"ephemeral"},"type":"text"}]}],"max_tokens":64}`,
		},
		{
			name:  "subsequent inline effort-only system keeps cache control",
			input: []Message{SystemMessage{Content: "initial"}, SystemMessage{Content: "", CacheControl: cache, Effort: "high"}},
			want:  `{"model":"claude","messages":[{"role":"system","content":[{"cache_control":{"type":"ephemeral"},"type":"text"}],"output_config":{"effort":"high"}}],"system":[{"text":"initial","type":"text"}],"max_tokens":64}`,
		},
		{
			name:  "leading effort-only system keeps cache control on inline message",
			input: []Message{SystemMessage{Content: "", CacheControl: cache, Effort: "high"}},
			want:  `{"model":"claude","messages":[{"role":"system","content":[{"cache_control":{"type":"ephemeral"},"type":"text"}],"output_config":{"effort":"high"}}],"max_tokens":64}`,
		},
		{
			name:  "inline system with empty text and no cache control unchanged",
			input: []Message{SystemMessage{Content: "initial"}, SystemMessage{Content: "", Effort: "low"}},
			want:  `{"model":"claude","messages":[{"role":"system","content":[],"output_config":{"effort":"low"}}],"system":[{"text":"initial","type":"text"}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var system []apiContentBlock
			var messages []apiMessage
			if tc.flag == nil {
				system, messages = convertPrompt(tc.input)
			} else {
				system, messages = convertPrompt(tc.input, *tc.flag)
			}
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, System: system, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("request = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestModelMidConversationSystemMessagesOption(t *testing.T) {
	provider := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	messages := []Message{
		UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
		SystemMessage{Content: "be concise"},
	}

	defaultModel := provider.Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	defaultReq, _ := defaultModel.buildRequest(GenerateOptions{Messages: messages}, false)
	defaultBody, err := json.Marshal(defaultReq)
	if err != nil {
		t.Fatal(err)
	}
	if defaultReq.System == nil {
		t.Fatalf("default request missing top-level system: %s", defaultBody)
	}
	var defaultDecoded struct {
		Messages json.RawMessage `json:"messages"`
	}
	if err := json.Unmarshal(defaultBody, &defaultDecoded); err != nil {
		t.Fatal(err)
	}
	if string(defaultDecoded.Messages) != `[{"role":"user","content":[{"text":"hi","type":"text"}]}]` {
		t.Fatalf("default messages = %s", defaultDecoded.Messages)
	}

	keepModel := provider.Model("claude-sonnet-4-5", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	keepReq, _ := keepModel.buildRequest(GenerateOptions{Messages: messages}, false)
	keepBody, err := json.Marshal(keepReq)
	if err != nil {
		t.Fatal(err)
	}
	if keepReq.System != nil || strings.Contains(string(keepBody), `"system":`) {
		t.Fatalf("mid-conversation request has top-level system: %s", keepBody)
	}
	wantMessages := `[{"role":"user","content":[{"text":"hi","type":"text"}]},{"role":"system","content":[{"text":"be concise","type":"text"}]}]`
	var decoded struct {
		Messages json.RawMessage `json:"messages"`
	}
	if err := json.Unmarshal(keepBody, &decoded); err != nil {
		t.Fatal(err)
	}
	if string(decoded.Messages) != wantMessages {
		t.Fatalf("mid-conversation messages = %s, want %s", decoded.Messages, wantMessages)
	}
}

func TestPromptConvertOmitsEmptyAssistantText(t *testing.T) {
	cache := &CacheControl{Type: "ephemeral"}
	for _, tc := range []struct {
		name string
		msg  Message
		want string
	}{
		{
			name: "empty assistant text between A and B is omitted",
			msg:  AssistantMessage{Content: []AssistantContent{TextContent{Text: "A"}, TextContent{Text: ""}, TextContent{Text: "B"}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A","type":"text"},{"text":"B","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "user empty text is still emitted",
			msg:  UserMessage{Content: []UserContent{TextContent{Text: ""}, TextContent{Text: "hi"}}},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"type":"text"},{"text":"hi","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "user empty cache-controlled text is still emitted",
			msg:  UserMessage{Content: []UserContent{CacheControlledTextContent{Text: "", CacheControl: cache}, TextContent{Text: "hi"}}},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral"},"type":"text"},{"text":"hi","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "assistant trailing empty text dropped and surviving text trimmed",
			msg:  AssistantMessage{Content: []AssistantContent{TextContent{Text: "Answer  "}, TextContent{Text: ""}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"Answer","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "assistant surviving text keeps cache control when trailing empty text dropped",
			msg:  AssistantMessage{Content: []AssistantContent{CacheControlledTextContent{Text: "Answer", CacheControl: cache}, CacheControlledTextContent{Text: "", CacheControl: cache}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"text":"Answer","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "single empty assistant cache-controlled text is dropped",
			msg:  AssistantMessage{Content: []AssistantContent{CacheControlledTextContent{Text: "", CacheControl: cache}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[]}],"max_tokens":64}`,
		},
		{
			name: "single empty assistant plain text is dropped",
			msg:  AssistantMessage{Content: []AssistantContent{TextContent{Text: ""}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[]}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt([]Message{tc.msg})
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("request = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestPromptConvertAssistantPrefillTrimAndMessageCacheControl(t *testing.T) {
	msgCache := &CacheControl{Type: "ephemeral"}
	partCache := &CacheControl{Type: "ephemeral", TTL: "1h"}

	for _, tc := range []struct {
		name  string
		input []Message
		want  string
	}{
		{
			name: "upstream case: trailing empty dropped, last text trimmed, message cache control applied",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "Answer  "}, TextContent{Text: ""},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"text":"Answer","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "only last of two non-empty texts is trimmed",
			input: []Message{AssistantMessage{Content: []AssistantContent{
				TextContent{Text: "A"}, TextContent{Text: "B  "},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A","type":"text"},{"text":"B","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name:  "single assistant text trimmed on both ends like JS trim",
			input: []Message{AssistantMessage{Content: []AssistantContent{TextContent{Text: "  A  "}}}},
			want:  `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "assistant before later user message is not trimmed but gets message cache control",
			input: []Message{
				AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{TextContent{Text: "A  "}}},
				UserMessage{Content: []UserContent{TextContent{Text: "next"}}},
			},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"text":"A  ","type":"text"}]},{"role":"user","content":[{"text":"next","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "earlier assistant before final assistant is not trimmed",
			input: []Message{
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "first  "}}},
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "second  "}}},
			},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"first  ","type":"text"}]},{"role":"assistant","content":[{"text":"second","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "part-level cache control wins over message-level on last surviving part",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "A"},
				CacheControlledTextContent{Text: "B  ", CacheControl: partCache},
				TextContent{Text: ""},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A","type":"text"},{"cache_control":{"type":"ephemeral","ttl":"1h"},"text":"B","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "message-level cache control only fills last text part missing part cache control",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				CacheControlledTextContent{Text: "A", CacheControl: partCache},
				TextContent{Text: "B"},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"text":"A","type":"text"},{"cache_control":{"type":"ephemeral"},"text":"B","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "last part tool call gets message cache control and earlier text is not trimmed",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "A  "},
				ToolCallContent{ToolCallID: "t1", ToolName: "search", Input: json.RawMessage(`{"q":"go  "}`)},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A  ","type":"text"},{"cache_control":{"type":"ephemeral"},"id":"t1","input":{"q":"go  "},"name":"search","type":"tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "last part thinking gets no message cache control and earlier text is not trimmed",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "A  "},
				ThinkingContent{Thinking: "think  ", Signature: "sig"},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A  ","type":"text"},{"signature":"sig","thinking":"think  ","type":"thinking"}]}],"max_tokens":64}`,
		},
		{
			name: "user content is never trimmed",
			input: []Message{UserMessage{Content: []UserContent{
				TextContent{Text: "  user  "},
				CacheControlledTextContent{Text: "cached  ", CacheControl: partCache},
			}}},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"text":"  user  ","type":"text"},{"cache_control":{"type":"ephemeral","ttl":"1h"},"text":"cached  ","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "regression: empty assistant text omission still works with trim and cache control",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: ""},
				TextContent{Text: "  A  "},
				TextContent{Text: ""},
				CacheControlledTextContent{Text: "", CacheControl: partCache},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"text":"A","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "all-empty assistant content drops all parts and applies nothing",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: ""}, TextContent{Text: ""},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[]}],"max_tokens":64}`,
		},
		{
			name: "trailing hoisted system message means assistant is not last prompt message",
			input: []Message{
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "A  "}}},
				SystemMessage{Content: "sys"},
			},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"text":"A  ","type":"text"}]}],"system":[{"text":"sys","type":"text"}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			system, messages := convertPrompt(tc.input)
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, System: system, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("request = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestModelAssistantPrefillTrimAndMessageCacheControl(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).(*anthropicProvider).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{Messages: []Message{
		UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
		AssistantMessage{
			CacheControl: &CacheControl{Type: "ephemeral"},
			Content:      []AssistantContent{TextContent{Text: "Answer  "}, TextContent{Text: ""}},
		},
	}}, false)
	got, err := json.Marshal(req.Messages)
	if err != nil {
		t.Fatal(err)
	}
	want := `[{"role":"user","content":[{"text":"hi","type":"text"}]},{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"text":"Answer","type":"text"}]}]`
	if string(got) != want {
		t.Fatalf("messages = %s, want %s", got, want)
	}
}

func TestPromptConvertAssistantToolCacheControl(t *testing.T) {
	msgCache := &CacheControl{Type: "ephemeral"}
	partCache := &CacheControl{Type: "ephemeral", TTL: "1h"}

	for _, tc := range []struct {
		name  string
		input []Message
		want  string
	}{
		{
			name: "tool call with part-level cache control emits cache_control on tool_use",
			input: []Message{AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolCallID: "t1", ToolName: "search", Input: json.RawMessage(`{"q":"go"}`), CacheControl: partCache},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"id":"t1","input":{"q":"go"},"name":"search","type":"tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "last surviving tool call gets message-level cache control without trimming text or input",
			input: []Message{
				AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
					ToolCallContent{ToolCallID: "t1", ToolName: "search", Input: json.RawMessage(`{"q":"go  "}`)},
				}},
				UserMessage{Content: []UserContent{TextContent{Text: "later"}}},
			},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"id":"t1","input":{"q":"go  "},"name":"search","type":"tool_use"}]},{"role":"user","content":[{"text":"later","type":"text"}]}],"max_tokens":64}`,
		},
		{
			name: "part-level cache control on tool call wins over message-level",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				ToolCallContent{ToolCallID: "t1", ToolName: "search", Input: json.RawMessage(`{"q":"go"}`), CacheControl: partCache},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"id":"t1","input":{"q":"go"},"name":"search","type":"tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "mcp_tool_use with part-level cache control emits cache_control",
			input: []Message{AssistantMessage{Content: []AssistantContent{
				MCPToolUseContent{ID: "mcp1", Name: "lookup", ServerName: "srv", Input: json.RawMessage(`{"term":"go"}`), CacheControl: partCache},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"id":"mcp1","input":{"term":"go"},"name":"lookup","server_name":"srv","type":"mcp_tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "mcp_tool_use as last part gets message-level cache control",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				MCPToolUseContent{ID: "mcp1", Name: "lookup", ServerName: "srv", Input: json.RawMessage(`{"term":"go"}`)},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"id":"mcp1","input":{"term":"go"},"name":"lookup","server_name":"srv","type":"mcp_tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "provider-executed ToolCallContent and ServerToolUseContent carry cache control",
			input: []Message{AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolCallID: "srv1", ToolName: "web_search", Input: json.RawMessage(`{"query":"go"}`), ProviderExecuted: true, CacheControl: partCache},
				ServerToolUseContent{ID: "srv2", Name: "web_search", Input: json.RawMessage(`{"query":"go2"}`)},
			}, CacheControl: msgCache}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"id":"srv1","input":{"query":"go"},"name":"web_search","type":"server_tool_use"},{"cache_control":{"type":"ephemeral"},"id":"srv2","input":{"query":"go2"},"name":"web_search","type":"server_tool_use"}]}],"max_tokens":64}`,
		},
		{
			name: "tool result part-level cache control in user and assistant messages",
			input: []Message{
				UserMessage{Content: []UserContent{
					ToolResultContent{ToolCallID: "t1", Result: []ToolResultPart{ToolResultText{Text: "ok"}}, CacheControl: partCache},
				}},
				AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
					ToolResultContent{ToolCallID: "t1", Result: []ToolResultPart{ToolResultText{Text: "ok"}}},
				}},
			},
			want: `{"model":"claude","messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral","ttl":"1h"},"content":[{"text":"ok","type":"text"}],"tool_use_id":"t1","type":"tool_result"}]},{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"content":[{"text":"ok","type":"text"}],"tool_use_id":"t1","type":"tool_result"}]}],"max_tokens":64}`,
		},
		{
			name: "thinking as last part with message cache control gets none",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				ThinkingContent{Thinking: "think", Signature: "sig"},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"signature":"sig","thinking":"think","type":"thinking"}]}],"max_tokens":64}`,
		},
		{
			name: "redacted thinking as last part with message cache control gets none",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				RedactedThinkingContent{Data: "enc"},
			}}},
			want: `{"model":"claude","messages":[{"role":"assistant","content":[{"data":"enc","type":"redacted_thinking"}]}],"max_tokens":64}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt(tc.input)
			got, err := json.Marshal(apiMessagesRequest{Model: "claude", MaxTokens: 64, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Fatalf("request = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestPromptConvertToolCacheControlReplayRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name     string
		body     string
		wantPart string
	}{
		{
			name:     "tool_use replay keeps cache_control once",
			body:     `{"id":"msg","model":"claude","role":"assistant","stop_reason":"tool_use","usage":{},"content":[{"type":"tool_use","id":"t1","name":"search","input":{"q":"go"},"cache_control":{"type":"ephemeral","ttl":"1h"}}]}`,
			wantPart: `{"cache_control":{"type":"ephemeral","ttl":"1h"},"id":"t1","input":{"q":"go"},"name":"search","type":"tool_use"}`,
		},
		{
			name:     "mcp_tool_use replay keeps cache_control once",
			body:     `{"id":"msg","model":"claude","role":"assistant","stop_reason":"tool_use","usage":{},"content":[{"type":"mcp_tool_use","id":"m1","name":"lookup","server_name":"srv","input":{"q":"go"},"cache_control":{"type":"ephemeral"}}]}`,
			wantPart: `{"cache_control":{"type":"ephemeral"},"id":"m1","input":{"q":"go"},"name":"lookup","server_name":"srv","type":"mcp_tool_use"}`,
		},
		{
			name:     "tool_result replay keeps cache_control once",
			body:     `{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"ok"}],"cache_control":{"type":"ephemeral"}}]}`,
			wantPart: `{"cache_control":{"type":"ephemeral"},"content":[{"text":"ok","type":"text"}],"tool_use_id":"t1","type":"tool_result"}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := parseGenerateResponse([]byte(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			part := result.Content[0].(AssistantContent)
			_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{part}}})
			got, err := json.Marshal(messages[0].Content[0])
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.wantPart {
				t.Fatalf("replayed block = %s, want %s", got, tc.wantPart)
			}
			if count := strings.Count(string(got), `"cache_control"`); count != 1 {
				t.Fatalf("cache_control count = %d, want 1: %s", count, got)
			}
		})
	}

	// Typed CacheControl overrides Raw from a parsed response without duplication.
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"tool_use","usage":{},"content":[{"type":"tool_use","id":"t1","name":"search","input":{},"cache_control":{"type":"ephemeral","ttl":"1h"}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	call := result.Content[0].(ToolCallContent)
	call.CacheControl = &CacheControl{Type: "ephemeral"}
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{call}}})
	got, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	want := `{"cache_control":{"type":"ephemeral"},"id":"t1","input":{},"name":"search","type":"tool_use"}`
	if string(got) != want || strings.Count(string(got), `"cache_control"`) != 1 {
		t.Fatalf("typed override block = %s, want %s", got, want)
	}
}

func decodeToolChangeMessages(t *testing.T, messages []apiMessage) []map[string]any {
	t.Helper()
	raw, err := json.Marshal(messages)
	if err != nil {
		t.Fatal(err)
	}
	var decoded []map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	return decoded
}

func buildToolChangeRequest(t *testing.T, model *anthropicLanguageModel, opts GenerateOptions) (apiMessagesRequest, []Warning, []string) {
	t.Helper()
	req, warnings, modelOptions, _, err := model.buildRequestWithOptions(opts, false)
	if err != nil {
		t.Fatal(err)
	}
	headers, err := model.provider.headersForOptions(modelOptions)
	if err != nil {
		t.Fatal(err)
	}
	return req, warnings, headers.Values("anthropic-beta")
}

func TestPromptConvertToolChangesByReferenceAndRemoval(t *testing.T) {
	provider := CreateAnthropic(ProviderSettings{})
	model := provider.Model("claude-sonnet-4-5", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{
				ToolChanges: []ToolChange{
					ToolAdditionByName{ToolName: "get_weather"},
					&ToolAdditionByName{ToolName: "search"},
					ToolRemovalByName{ToolName: "search"},
				},
			},
		},
		Tools: []Tool{
			{Name: "get_weather", Description: "Weather", InputSchema: map[string]any{"type": "object"}},
			{ID: "anthropic.web_search_20250305", Name: "search"},
		},
	}
	req, warnings, betas := buildToolChangeRequest(t, model, opts)
	if len(warnings) != 0 {
		t.Fatalf("warnings = %#v, want none", warnings)
	}
	got := decodeToolChangeMessages(t, req.Messages)
	want := []map[string]any{
		{"role": "user", "content": []any{map[string]any{"type": "text", "text": "hi"}}},
		{"role": "system", "content": []any{
			map[string]any{"type": "tool_addition", "tool": map[string]any{"type": "tool_reference", "name": "get_weather"}},
			map[string]any{"type": "tool_addition", "tool": map[string]any{"type": "tool_reference", "name": "web_search"}},
			map[string]any{"type": "tool_removal", "tool": map[string]any{"type": "tool_reference", "name": "web_search"}},
		}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("messages = %#v, want %#v", got, want)
	}
	if !slices.Contains(betas, "mid-conversation-tool-changes-2026-07-01") {
		t.Fatalf("betas = %#v, want mid-conversation-tool-changes-2026-07-01", betas)
	}
	if slices.Contains(betas, "inline-tools-2026-09-15") {
		t.Fatalf("betas = %#v, must not contain inline-tools-2026-09-15 for by-reference only", betas)
	}

	// Removal alone also carries tool_removal and the by-reference beta.
	removalReq, _, removalBetas := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			SystemMessage{Content: "initial"},
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolRemovalByName{ToolName: "get_weather"}}},
		},
	})
	if !slices.Contains(removalBetas, "mid-conversation-tool-changes-2026-07-01") {
		t.Fatalf("removal betas = %#v", removalBetas)
	}
	decodedRemoval := decodeToolChangeMessages(t, removalReq.Messages)
	last := decodedRemoval[len(decodedRemoval)-1]
	content := last["content"].([]any)
	if len(content) != 1 {
		t.Fatalf("removal content = %#v", content)
	}
	removalBlock, _ := json.Marshal(content[0])
	if string(removalBlock) != `{"tool":{"name":"get_weather","type":"tool_reference"},"type":"tool_removal"}` {
		t.Fatalf("removal block = %s", removalBlock)
	}
}

func TestPromptConvertToolChangesByValueAndNameMapping(t *testing.T) {
	provider := CreateAnthropic(ProviderSettings{})
	model := provider.Model("claude-opus-4-8", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	deferLoading := true
	maxUses := 3
	opts := GenerateOptions{
		Messages: []Message{
			SystemMessage{Content: "initial"},
			UserMessage{Content: []UserContent{TextContent{Text: "weather"}}},
			SystemMessage{
				ToolChanges: []ToolChange{
					ToolAdditionByValue{Tool: Tool{
						Name:         "get_forecast",
						Description:  "Get forecast",
						InputSchema:  map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}},
						DeferLoading: &deferLoading,
					}},
					ToolAdditionByValue{Tool: Tool{
						ID:      "anthropic.web_search_20260209",
						Name:    "inlineSearch",
						MaxUses: &maxUses,
					}},
					ToolRemovalByName{ToolName: "inlineSearch"},
				},
			},
		},
		Tools: []Tool{{Name: "get_weather", Description: "Get weather", InputSchema: map[string]any{"type": "object"}}},
	}
	req, warnings, betas := buildToolChangeRequest(t, model, opts)
	if len(warnings) != 0 {
		t.Fatalf("warnings = %#v, want none", warnings)
	}
	got := decodeToolChangeMessages(t, req.Messages)
	wantSystem := map[string]any{
		"role": "system",
		"content": []any{
			map[string]any{
				"type": "tool_addition",
				"tool": map[string]any{
					"type": "tool_definition",
					"definition": map[string]any{
						"name":          "get_forecast",
						"description":   "Get forecast",
						"defer_loading": true,
						"input_schema": map[string]any{
							"type":       "object",
							"properties": map[string]any{"city": map[string]any{"type": "string"}},
						},
					},
				},
			},
			map[string]any{
				"type": "tool_addition",
				"tool": map[string]any{
					"type": "tool_definition",
					"definition": map[string]any{
						"name":     "web_search",
						"type":     "web_search_20260209",
						"max_uses": float64(3),
					},
				},
			},
			// The inline provider tool's SDK name "inlineSearch" participates in
			// tool-name mapping alongside RequestTools and resolves to web_search.
			map[string]any{"type": "tool_removal", "tool": map[string]any{"type": "tool_reference", "name": "web_search"}},
		},
	}
	if !reflect.DeepEqual(got[len(got)-1], wantSystem) {
		t.Fatalf("inline system message = %#v, want %#v", got[len(got)-1], wantSystem)
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "get_weather" {
		t.Fatalf("top-level wire tools = %#v, want only declared get_weather", req.Tools)
	}
	if !slices.Contains(betas, "inline-tools-2026-09-15") {
		t.Fatalf("betas = %#v, want inline-tools-2026-09-15", betas)
	}
	if slices.Contains(betas, "mid-conversation-tool-changes-2026-07-01") {
		t.Fatalf("betas = %#v, inline-tools beta already covers by-reference changes on the same message", betas)
	}
	if !slices.Contains(betas, "code-execution-web-tools-2026-02-09") {
		t.Fatalf("betas = %#v, want web_search_20260209 tool beta from RequestTools", betas)
	}

	// Streaming and non-streaming must produce identical inline definitions
	// (no stream-dependent eager_input_streaming default).
	streamReq, _, _, _, err := model.buildRequestWithOptions(opts, true)
	if err != nil {
		t.Fatal(err)
	}
	if string(mustMarshalJSON(t, streamReq.Messages)) != string(mustMarshalJSON(t, req.Messages)) {
		t.Fatalf("stream messages %s != generate messages %s", mustMarshalJSON(t, streamReq.Messages), mustMarshalJSON(t, req.Messages))
	}
	if strings.Contains(string(mustMarshalJSON(t, req.Messages)), "eager_input_streaming") {
		t.Fatalf("unexpected eager_input_streaming on inline definition: %s", mustMarshalJSON(t, req.Messages))
	}

	// Declared tools win over inline tools when SDK names collide.
	collideModel := provider.Model("claude-opus-4-8", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	collideReq, _, _ := buildToolChangeRequest(t, collideModel, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "go"}}},
			SystemMessage{ToolChanges: []ToolChange{
				ToolAdditionByValue{Tool: Tool{ID: "anthropic.web_search_20250305", Name: "search"}},
				ToolAdditionByName{ToolName: "search"},
			}},
		},
		Tools: []Tool{{ID: "anthropic.web_fetch_20250910", Name: "search"}},
	})
	blocks := decodeToolChangeMessages(t, collideReq.Messages)[1]["content"].([]any)
	refBlock, _ := json.Marshal(blocks[1])
	if string(refBlock) != `{"tool":{"name":"web_fetch","type":"tool_reference"},"type":"tool_addition"}` {
		t.Fatalf("declared tool did not win name mapping: %s", refBlock)
	}

	// Separate mid-conversation messages contribute each beta independently.
	separateReq, _, separateBetas := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "one"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolAdditionByName{ToolName: "get_weather"}}},
			AssistantMessage{Content: []AssistantContent{TextContent{Text: "ok"}}},
			UserMessage{Content: []UserContent{TextContent{Text: "two"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{Name: "extra", InputSchema: map[string]any{"type": "object"}}}}},
		},
	})
	if !slices.Contains(separateBetas, "inline-tools-2026-09-15") || !slices.Contains(separateBetas, "mid-conversation-tool-changes-2026-07-01") {
		t.Fatalf("separate messages betas = %#v, want both tool-change betas", separateBetas)
	}
	if separateReq.ToolChoice != nil {
		t.Fatalf("unexpected tool choice: %#v", separateReq.ToolChoice)
	}
}

func TestPromptConvertToolChangesInitialSystemIgnored(t *testing.T) {
	wantMessage := "tool changes on the initial system message are not supported by Anthropic. Configure the initial tool set via the tools option instead. The tool changes have been ignored."
	changes := []ToolChange{
		ToolAdditionByName{ToolName: "extra"},
		ToolRemovalByName{ToolName: "old"},
		ToolAdditionByValue{Tool: Tool{ID: "anthropic.web_fetch_20250910", Name: "fetch"}},
	}
	for _, tc := range []struct {
		keepMid   bool
		userFirst bool
		hoisted   bool
	}{
		{keepMid: false, userFirst: false, hoisted: true},
		// Mid-conversation tool changes stay inline even when keepMid is false.
		{keepMid: false, userFirst: true, hoisted: false},
		{keepMid: true, userFirst: false, hoisted: true},
		// With MidConversationSystemMessages=true and a user message before it,
		// the system message is mid-conversation, not the initial prompt.
		{keepMid: true, userFirst: true, hoisted: false},
	} {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{MidConversationSystemMessages: tc.keepMid}).(*anthropicLanguageModel)
		var msgs []Message
		if tc.userFirst {
			msgs = append(msgs, UserMessage{Content: []UserContent{TextContent{Text: "hi"}}})
		}
		msgs = append(msgs, SystemMessage{Content: "initial", ToolChanges: changes}, UserMessage{Content: []UserContent{TextContent{Text: "after"}}})
		req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{Messages: msgs})
		body := string(mustMarshalJSON(t, req))
		count := 0
		for _, w := range warnings {
			if w.Message == wantMessage {
				count++
				if w.Type != "other" {
					t.Fatalf("warning type = %q, want other", w.Type)
				}
			}
		}
		if tc.hoisted {
			if count != 1 {
				t.Fatalf("keepMid=%v userFirst=%v warning count = %d, want 1 (warnings=%#v)", tc.keepMid, tc.userFirst, count, warnings)
			}
			if slices.Contains(betas, "inline-tools-2026-09-15") || slices.Contains(betas, "mid-conversation-tool-changes-2026-07-01") || slices.Contains(betas, "web-fetch-2025-09-10") {
				t.Fatalf("dropped initial tool changes added betas: %#v", betas)
			}
			if strings.Contains(body, `"tool_addition"`) || strings.Contains(body, `"tool_removal"`) {
				t.Fatalf("initial tool changes leaked onto wire: %s", body)
			}
			if len(req.System) != 1 || req.System[0].Text != "initial" {
				t.Fatalf("top-level system = %#v, want initial text", req.System)
			}
		} else {
			if count != 0 {
				t.Fatalf("mid-conversation system message got initial warning: %#v", warnings)
			}
			if !strings.Contains(body, `"tool_addition"`) || !strings.Contains(body, `"tool_removal"`) || !slices.Contains(betas, "inline-tools-2026-09-15") {
				t.Fatalf("mid-conversation tool changes missing from wire: body=%s betas=%#v", body, betas)
			}
		}
	}

	// End-to-end DoGenerate surfaces the warning in GenerateResult.Warnings.
	var calls atomic.Int32
	p := CreateAnthropic(ProviderSettings{
		Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			calls.Add(1)
			return jsonResponse(200, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`), nil
		}},
	}).Model("claude-sonnet-4-5")
	res, err := p.DoGenerate(context.Background(), GenerateOptions{
		Messages: []Message{
			SystemMessage{Content: "initial", ToolChanges: []ToolChange{ToolAdditionByName{ToolName: "extra"}}},
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 1 {
		t.Fatalf("HTTP calls = %d, want 1", calls.Load())
	}
	found := false
	for _, w := range res.Warnings {
		if w.Type == "other" && w.Message == wantMessage {
			found = true
		}
	}
	if !found {
		t.Fatalf("DoGenerate warnings = %#v, want exact initial tool changes warning", res.Warnings)
	}
}

func TestPromptConvertToolChangesComputerAndUnknownIgnored(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-8", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "click"}}},
			SystemMessage{ToolChanges: []ToolChange{
				ToolAdditionByValue{Tool: Tool{ID: "anthropic.computer_20251124", Name: "otherComputer"}},
				ToolAdditionByValue{Tool: Tool{ID: "anthropic.computer_toolset_20260801", Name: "myComputer"}},
			}},
		},
	})
	if len(req.Messages) != 1 {
		t.Fatalf("messages = %#v, want empty system message omitted when all changes ignored", req.Messages)
	}
	wantComputerWarning := "The tool 'otherComputer' cannot be added by value in a tool change. Declare it in the tools option and add it by reference with toolName. The tool change has been ignored."
	if len(warnings) != 2 || warnings[0].Type != "other" || warnings[0].Message != wantComputerWarning {
		t.Fatalf("warnings = %#v, want computer by-value warnings", warnings)
	}
	for _, beta := range betas {
		if beta == "inline-tools-2026-09-15" || beta == "mid-conversation-tool-changes-2026-07-01" || beta == "computer-use-2025-11-24" {
			t.Fatalf("ignored tool change added beta %q in %#v", beta, betas)
		}
	}

	// Unknown provider tools by value are ignored with an unsupported warning.
	_, unknownWarnings, _ := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{
				ToolAdditionByValue{Tool: Tool{ID: "anthropic.unknown_20990101", Name: "unknown"}},
				ToolAdditionByName{ToolName: "get_weather"},
			}},
		},
	})
	if len(unknownWarnings) != 1 || unknownWarnings[0].Type != "unsupported" {
		t.Fatalf("unknown provider tool warnings = %#v", unknownWarnings)
	}

	// tool_choice and disable_parallel_tool_use still apply when all tools are inline.
	tcNone, _, _ := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{Name: "forecast", InputSchema: map[string]any{"type": "object"}}}}},
		},
		ToolChoice: &ToolChoice{Type: "none"},
	})
	if tcNone.ToolChoice == nil || tcNone.ToolChoice.Type != "none" || len(tcNone.Tools) != 0 {
		t.Fatalf("none with inline tools: toolChoice=%#v tools=%#v", tcNone.ToolChoice, tcNone.Tools)
	}

	parallelModel := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-8", ModelOptions{MidConversationSystemMessages: true, DisableParallelToolUse: true}).(*anthropicLanguageModel)
	parallelReq, _, _ := buildToolChangeRequest(t, parallelModel, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{Name: "forecast", InputSchema: map[string]any{"type": "object"}}}}},
		},
	})
	if parallelReq.ToolChoice == nil || parallelReq.ToolChoice.Type != "auto" || !parallelReq.ToolChoice.DisableParallelToolUse {
		t.Fatalf("disable parallel tool use with inline-only tools: %#v", parallelReq.ToolChoice)
	}
}

func TestPromptConvertHoistPreservesMidConversationInlineOptions(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)

	t.Run("tool changes stay inline when keepMid false and no leading system", func(t *testing.T) {
		req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{
			Messages: []Message{
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
				SystemMessage{ToolChanges: []ToolChange{ToolAdditionByName{ToolName: "extra"}}},
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "ok"}}},
			},
		})
		if len(warnings) != 0 || len(req.System) != 0 {
			t.Fatalf("warnings = %#v, system = %#v", warnings, req.System)
		}
		if len(req.Messages) != 3 || req.Messages[1].Role != "system" || len(req.Messages[1].Content) != 1 || req.Messages[1].Content[0].Type != "tool_addition" {
			t.Fatalf("messages = %#v", req.Messages)
		}
		for _, want := range []string{"mid-conversation-system-2026-04-07", "mid-conversation-tool-changes-2026-07-01"} {
			if !slices.Contains(betas, want) {
				t.Fatalf("betas = %#v, want %q", betas, want)
			}
		}
	})

	t.Run("clearAt and effort stay inline when keepMid false and no leading system", func(t *testing.T) {
		req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{
			Messages: []Message{
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
				SystemMessage{Content: "focus", ClearAt: "before_thinking", Effort: "high"},
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "ok"}}},
			},
		})
		if len(warnings) != 0 || len(req.System) != 0 {
			t.Fatalf("warnings = %#v, system = %#v", warnings, req.System)
		}
		if len(req.Messages) != 3 || req.Messages[1].Role != "system" || req.Messages[1].ClearAt != "before_thinking" || req.Messages[1].OutputConfig == nil || req.Messages[1].OutputConfig.Effort != "high" || len(req.Messages[1].Content) != 1 {
			t.Fatalf("messages = %#v", req.Messages)
		}
		wantBetas := []string{"mid-conversation-system-2026-04-07", "mid-conversation-system-clear-at-2026-08-21", "mid-conversation-output-config-2026-07-01"}
		if !reflect.DeepEqual(betas, wantBetas) {
			t.Fatalf("betas = %#v, want %#v", betas, wantBetas)
		}
	})
}

func TestPromptConvertLeadingEffortOnlySystemBeta(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{SystemMessage{Effort: "high"}},
	})
	if len(warnings) != 0 || len(req.System) != 0 {
		t.Fatalf("warnings = %#v, system = %#v", warnings, req.System)
	}
	if len(req.Messages) != 1 || req.Messages[0].Role != "system" || len(req.Messages[0].Content) != 0 || req.Messages[0].OutputConfig == nil || req.Messages[0].OutputConfig.Effort != "high" {
		t.Fatalf("messages = %#v", req.Messages)
	}
	// Upstream 3819: a leading effort-only system message emits only the
	// output-config beta, not mid-conversation-system-2026-04-07.
	if !reflect.DeepEqual(betas, []string{"mid-conversation-output-config-2026-07-01"}) {
		t.Fatalf("betas = %#v, want only mid-conversation-output-config-2026-07-01", betas)
	}
}

func TestPromptConvertSystemEmptyTextToolChangesAndCacheControl(t *testing.T) {
	cc := &CacheControl{Type: "ephemeral"}
	ownCC := &CacheControl{Type: "ephemeral", TTL: "1h"}

	t.Run("leading empty content with tool changes omits top-level empty text", func(t *testing.T) {
		system, messages := convertPrompt([]Message{
			SystemMessage{Content: "", ToolChanges: []ToolChange{ToolAdditionByName{ToolName: "extra"}}},
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
		})
		if len(system) != 0 {
			t.Fatalf("system = %#v, want empty", system)
		}
		if len(messages) != 1 || messages[0].Role != "user" {
			t.Fatalf("messages = %#v", messages)
		}
	})

	t.Run("inline empty text caches last tool change without text block", func(t *testing.T) {
		_, messages := convertPrompt([]Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{Content: "", CacheControl: cc, ToolChanges: []ToolChange{
				ToolAdditionByName{ToolName: "a"},
				ToolRemovalByName{ToolName: "a"},
			}},
		})
		if len(messages) != 2 || len(messages[1].Content) != 2 {
			t.Fatalf("messages = %#v", messages)
		}
		blocks := messages[1].Content
		if blocks[0].Type != "tool_addition" || blocks[0].CacheControl != nil {
			t.Fatalf("first block = %#v", blocks[0])
		}
		if blocks[1].Type != "tool_removal" || blocks[1].CacheControl != cc {
			t.Fatalf("last block = %#v", blocks[1])
		}
		got := string(mustMarshalJSON(t, blocks))
		if strings.Contains(got, `"type":"text"`) || strings.Count(got, `"cache_control"`) != 1 {
			t.Fatalf("blocks JSON = %s", got)
		}
	})

	t.Run("inline cache control skipped when last tool definition has own cache control", func(t *testing.T) {
		_, messages := convertPrompt([]Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{Content: "", CacheControl: cc, ToolChanges: []ToolChange{
				ToolAdditionByName{ToolName: "a"},
				ToolAdditionByValue{Tool: Tool{Name: "fn", InputSchema: map[string]any{"type": "object"}, CacheControl: ownCC}},
			}},
		})
		blocks := messages[1].Content
		if len(blocks) != 2 || blocks[1].CacheControl != nil || blocks[1].Tool == nil || blocks[1].Tool.Definition == nil || blocks[1].Tool.Definition.CacheControl != ownCC {
			t.Fatalf("blocks = %#v", blocks)
		}
		got := string(mustMarshalJSON(t, blocks))
		if strings.Contains(got, `"type":"text"`) || strings.Count(got, `"cache_control"`) != 1 {
			t.Fatalf("blocks JSON = %s", got)
		}
	})

	t.Run("all ignored tool changes with cache control drop message and betas", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-8").(*anthropicLanguageModel)
		req, warnings, betas := buildToolChangeRequest(t, model, GenerateOptions{
			Messages: []Message{
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
				SystemMessage{Content: "", CacheControl: cc, ToolChanges: []ToolChange{
					ToolAdditionByValue{Tool: Tool{ID: "anthropic.computer_20251124", Name: "comp"}},
				}},
			},
		})
		if len(req.Messages) != 1 || len(req.System) != 0 || len(warnings) != 1 {
			t.Fatalf("messages = %#v, system = %#v, warnings = %#v", req.Messages, req.System, warnings)
		}
		if len(betas) != 0 {
			t.Fatalf("betas = %#v, want none for dropped system message", betas)
		}
	})
}

func TestBuildCustomToProviderToolNamesSkipsEmptyAndClearsDeclaredFunction(t *testing.T) {
	got := buildCustomToProviderToolNames(
		[]Tool{
			{ID: "anthropic.computer_toolset_20260801", Name: ""},
			{ID: "anthropic.web_search_20250305", Name: "search"},
			{ID: "anthropic.web_fetch_20250910", Name: "fetch"},
		},
		[]Tool{{Name: "search"}},
	)
	if _, ok := got[""]; ok {
		t.Fatalf("empty SDK name must not be mapped: %#v", got)
	}
	if _, ok := got["search"]; ok {
		t.Fatalf("declared function tool must clear inline provider alias: %#v", got)
	}
	if got["fetch"] != "web_fetch" {
		t.Fatalf("fetch mapping = %q, want web_fetch", got["fetch"])
	}

	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
	req, _, _ := buildToolChangeRequest(t, model, GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{
				ToolAdditionByValue{Tool: Tool{ID: "anthropic.web_search_20250305", Name: "search"}},
				ToolAdditionByName{ToolName: "search"},
			}},
		},
		Tools: []Tool{{Name: "search", InputSchema: map[string]any{"type": "object"}}},
	})
	blocks := req.Messages[1].Content
	if len(blocks) != 2 || blocks[1].Tool == nil || blocks[1].Tool.Name != "search" {
		t.Fatalf("tool reference name = %#v, want declared function name search", blocks)
	}
}

func TestPromptConvertFinalAssistantWhitespaceTrimAndCacheFallback(t *testing.T) {
	msgCache := &CacheControl{Type: "ephemeral"}
	partCache := &CacheControl{Type: "ephemeral", TTL: "1h"}

	for _, tc := range []struct {
		name  string
		input []Message
		want  string
	}{
		{
			name: "whitespace-only final text dropped exposing earlier text which is trimmed",
			input: []Message{AssistantMessage{Content: []AssistantContent{
				TextContent{Text: "Answer  "}, TextContent{Text: "   "},
			}}},
			want: `[{"role":"assistant","content":[{"text":"Answer","type":"text"}]}]`,
		},
		{
			name: "single whitespace-only final text dropped without emitting empty text block",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "   "},
			}}},
			want: `[{"role":"assistant","content":[]}]`,
		},
		{
			name: "multiple whitespace-only final texts all dropped and cache control moves to earlier text",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				TextContent{Text: "A  "}, TextContent{Text: "B  "}, TextContent{Text: "   "}, TextContent{Text: " "},
			}}},
			want: `[{"role":"assistant","content":[{"text":"A  ","type":"text"},{"cache_control":{"type":"ephemeral"},"text":"B","type":"text"}]}]`,
		},
		{
			name: "dropping trailing whitespace text preserves message cache control on preceding tool block",
			input: []Message{AssistantMessage{CacheControl: msgCache, Content: []AssistantContent{
				ToolCallContent{ToolCallID: "t1", ToolName: "search"}, TextContent{Text: "   "},
			}}},
			want: `[{"role":"assistant","content":[{"cache_control":{"type":"ephemeral"},"id":"t1","input":{},"name":"search","type":"tool_use"}]}]`,
		},
		{
			// Upstream checks isLastBlock on input groups before dropping system
			// messages, so a trailing dropped system message still prevents trim.
			name: "trailing dropped system message still prevents prefill trim like upstream",
			input: []Message{
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "A  "}}},
				SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{ID: "anthropic.computer_20251124", Name: "comp"}}}},
			},
			want: `[{"role":"assistant","content":[{"text":"A  ","type":"text"}]}]`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, messages := convertPrompt(tc.input)
			got := string(mustMarshalJSON(t, messages))
			if got != tc.want {
				t.Fatalf("messages = %s, want %s", got, tc.want)
			}
		})
	}

	t.Run("compaction last block receives message cache control fallback", func(t *testing.T) {
		_, messages := convertPrompt([]Message{AssistantMessage{
			CacheControl: msgCache,
			Content:      []AssistantContent{CompactionContent{Text: "summary", Signature: "sig"}},
		}})
		if len(messages) != 1 || len(messages[0].Content) != 1 || messages[0].Content[0].Type != "compaction" || messages[0].Content[0].CacheControl != msgCache {
			t.Fatalf("messages = %#v", messages)
		}
	})

	t.Run("fallback before tool reorder does not duplicate breakpoints", func(t *testing.T) {
		_, messages := convertPrompt([]Message{AssistantMessage{
			CacheControl: msgCache,
			Content: []AssistantContent{
				ToolCallContent{ToolCallID: "t1", ToolName: "search"},
				ServerToolUseContent{ID: "s1", Name: "web_search", CacheControl: partCache},
			},
		}})
		blocks := messages[0].Content
		if len(blocks) != 2 || blocks[0].Type != "server_tool_use" || blocks[1].Type != "tool_use" {
			t.Fatalf("blocks order = %#v", blocks)
		}
		got := string(mustMarshalJSON(t, blocks))
		if strings.Count(got, `"cache_control"`) != 1 {
			t.Fatalf("cache_control count = %d in %s, want 1", strings.Count(got, `"cache_control"`), got)
		}
	})
}

func TestPromptConvertToolCacheControlReplayClearing(t *testing.T) {
	body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"tool_use","usage":{},"content":[{"type":"tool_use","id":"t1","name":"search","input":{},"cache_control":{"type":"ephemeral"}},{"type":"server_tool_use","id":"s1","name":"web_search","input":{},"cache_control":{"type":"ephemeral"}},{"type":"mcp_tool_use","id":"m1","name":"lookup","server_name":"srv","input":{},"cache_control":{"type":"ephemeral"}},{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"ok"}],"cache_control":{"type":"ephemeral"}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Content) != 4 {
		t.Fatalf("parsed content = %#v", result.Content)
	}
	parts := make([]AssistantContent, len(result.Content))
	for i, c := range result.Content {
		parts[i] = c.(AssistantContent)
	}

	// Unmodified replay keeps part-level cache_control from typed fields.
	_, messages := convertPrompt([]Message{AssistantMessage{Content: parts}})
	if len(messages[0].Content) != 4 {
		t.Fatalf("replayed blocks = %#v", messages[0].Content)
	}
	for i, block := range messages[0].Content {
		if block.CacheControl == nil {
			t.Fatalf("round-trip block %d lost typed CacheControl: %#v", i, block)
		}
	}

	// Clearing typed CacheControl must not resurrect Raw["cache_control"].
	call := parts[0].(ToolCallContent)
	call.CacheControl = nil
	serverCall := parts[1].(ServerToolUseContent)
	serverCall.CacheControl = nil
	mcpCall := parts[2].(MCPToolUseContent)
	mcpCall.CacheControl = nil
	toolResult := parts[3].(ToolResultContent)
	toolResult.CacheControl = nil
	cleared := []AssistantContent{call, serverCall, mcpCall, toolResult}
	_, messages = convertPrompt([]Message{AssistantMessage{Content: cleared}})
	got := string(mustMarshalJSON(t, messages[0].Content))
	if strings.Contains(got, `"cache_control"`) {
		t.Fatalf("cleared CacheControl resurrected from Raw: %s", got)
	}
}

func TestPromptConvertReplaySourceReservedKeys(t *testing.T) {
	parseToolResult := func(t *testing.T, contentJSON string) ToolResultContent {
		t.Helper()
		body := []byte(`{"id":"msg","model":"claude","role":"assistant","stop_reason":"end_turn","usage":{},"content":[{"type":"tool_result","tool_use_id":"t1","content":` + contentJSON + `}]}`)
		result, err := parseGenerateResponse(body)
		if err != nil {
			t.Fatal(err)
		}
		part, ok := result.Content[0].(ToolResultContent)
		if !ok || len(part.RawContent) == 0 {
			t.Fatalf("parsed content = %#v, RawContent = %s", result.Content, part.RawContent)
		}
		return part
	}
	sourcesOf := func(t *testing.T, part ToolResultContent) []map[string]any {
		t.Helper()
		block := convertToolResultContent(part)
		raw := mustMarshalJSON(t, block.Content)
		var blocks []map[string]any
		if err := json.Unmarshal(raw, &blocks); err != nil {
			t.Fatal(err)
		}
		sources := make([]map[string]any, len(blocks))
		for i, b := range blocks {
			sources[i], _ = b["source"].(map[string]any)
		}
		return sources
	}

	t.Run("base64 to file ID drops stale base64 source keys", func(t *testing.T) {
		part := parseToolResult(t, `[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"OLD","url":"https://stale.example"}},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"IMGOLD"}}]`)
		part.Result = []ToolResultPart{
			ToolResultDocument{Source: DocumentSource{FileID: "file_doc_new"}},
			ToolResultImage{Source: ImageSource{FileID: "file_img_new"}},
		}
		got := sourcesOf(t, part)
		want := []map[string]any{
			{"type": "file", "file_id": "file_doc_new"},
			{"type": "file", "file_id": "file_img_new"},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("sources = %#v, want %#v", got, want)
		}
	})

	t.Run("file ID to base64 and url drops stale file_id and other keys", func(t *testing.T) {
		part := parseToolResult(t, `[{"type":"document","source":{"type":"file","file_id":"file_old","media_type":"application/pdf"}},{"type":"document","source":{"type":"file","file_id":"file_old2"}}]`)
		part.Result = []ToolResultPart{
			ToolResultDocument{Source: DocumentSource{Type: "base64", MediaType: "application/pdf", Data: "NEWDATA"}},
			ToolResultDocument{Source: DocumentSource{Type: "url", URL: "https://example.com/new.pdf"}},
		}
		got := sourcesOf(t, part)
		want := []map[string]any{
			{"type": "base64", "media_type": "application/pdf", "data": "NEWDATA"},
			{"type": "url", "url": "https://example.com/new.pdf"},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("sources = %#v, want %#v", got, want)
		}
	})

	t.Run("web fetch result nested document source base64 to file ID", func(t *testing.T) {
		part := parseToolResult(t, `[{"type":"web_fetch_result","url":"https://example.com","content":{"type":"document","source":{"type":"base64","media_type":"text/html","data":"OLD"}}}]`)
		part.Result = []ToolResultPart{
			WebFetchResult{Type: "web_fetch_result", URL: "https://example.com", Content: DocumentContent{Source: DocumentSource{FileID: "file_fetch"}}},
		}
		block := convertToolResultContent(part)
		raw := string(mustMarshalJSON(t, block.Content))
		if strings.Contains(raw, `"data"`) || strings.Contains(raw, `"media_type"`) || !strings.Contains(raw, `"file_id":"file_fetch"`) {
			t.Fatalf("nested source JSON = %s", raw)
		}
	})
}

func TestPromptConvertMCPToolListingContent(t *testing.T) {
	blocks := convertAssistantContent([]AssistantContent{MCPToolListingContent{
		MCPServerName: "srv",
		Tools:         []map[string]any{{"name": "t1"}},
		Raw: map[string]json.RawMessage{
			"mcp_server_name": json.RawMessage(`"stale"`),
			"tools":           json.RawMessage(`[{"name":"stale"}]`),
			"extra":           json.RawMessage(`42`),
		},
	}})
	if len(blocks) != 1 {
		t.Fatalf("blocks = %#v", blocks)
	}
	var got map[string]any
	if err := json.Unmarshal(mustMarshalJSON(t, blocks[0]), &got); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"type":            "mcp_tool_listing",
		"mcp_server_name": "srv",
		"tools":           []any{map[string]any{"name": "t1"}},
		"extra":           float64(42),
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("block = %#v, want %#v", got, want)
	}
}

func mustMarshalJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
