package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

func reviewRequestBody(t *testing.T, modelID string, opts ResponsesGenerateOptions) (map[string]any, []Warning) {
	t.Helper()
	m := &openaiResponsesModel{modelID: modelID}
	body, warns, err := m.buildResponsesRequest(opts)
	if err != nil {
		t.Fatalf("buildResponsesRequest (%s): %v", modelID, err)
	}
	// Round-trip through JSON to mirror wire serialization exactly.
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}
	return decodeRequestBody(t, raw), warns
}

func reviewInputItems(t *testing.T, body map[string]any) []map[string]any {
	t.Helper()
	list, ok := body["input"].([]any)
	if !ok {
		t.Fatalf("input not array: %T %v", body["input"], body["input"])
	}
	out := make([]map[string]any, 0, len(list))
	for _, item := range list {
		m, ok := item.(map[string]any)
		if !ok {
			t.Fatalf("input item not map: %T", item)
		}
		out = append(out, m)
	}
	return out
}

func reviewHasInclude(body map[string]any, want string) bool {
	list, _ := body["include"].([]any)
	for _, v := range list {
		if s, ok := v.(string); ok && s == want {
			return true
		}
	}
	return false
}

// 4 (buffered + replay + custom_tool_call_output).
func TestResponsesCustomToolCallBufferedAndReplay(t *testing.T) {
	tools := []Tool{{
		Type: "provider", ID: "openai.custom", Name: "my_custom",
		Args: map[string]any{"name": "my_custom", "description": "custom"},
	}}
	rawInput := "def run(x):\n    return x + 1"
	respBody := `{"id":"r","status":"completed","output":[{"type":"custom_tool_call","id":"ct_1","call_id":"call_ct1","name":"my_custom","input":` + string(mustJSON(rawInput)) + `}],"usage":{"input_tokens":1,"output_tokens":1}}`
	f := &recordingFetcher{responses: []*http.Response{response(200, respBody)}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	res, err := p.Responses("gpt-5").DoGenerate(context.Background(), ResponsesGenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "run"}}}},
		Tools:    tools,
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	tc, ok := res.Content[0].(ToolCallContent)
	if !ok {
		t.Fatalf("content type %T", res.Content[0])
	}
	if !json.Valid(tc.Input) {
		t.Fatalf("custom ToolCallContent.Input must be valid JSON, got %q", string(tc.Input))
	}
	var decodedInput string
	if err := json.Unmarshal(tc.Input, &decodedInput); err != nil || decodedInput != rawInput {
		t.Errorf("decoded input = %q (err=%v), want %q", decodedInput, err, rawInput)
	}

	// Replay assistant custom_tool_call: wire input must be raw string (not double-encoded).
	body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Messages: []Message{AssistantMessage{Content: []AssistantContent{tc}}},
		Tools:    tools,
	})
	items := reviewInputItems(t, body)
	if len(items) != 1 || items[0]["type"] != "custom_tool_call" || items[0]["input"] != rawInput || items[0]["call_id"] != "call_ct1" {
		t.Fatalf("replayed custom_tool_call = %#v", items)
	}

	// Replay fallback when part.Input is a non-JSON-string raw string.
	bodyRaw, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Messages: []Message{AssistantMessage{Content: []AssistantContent{ToolCallContent{
			ToolCallContentEmbed: ToolCallContentEmbed{
				ToolCallID: "call_ct2", ToolName: "my_custom", Input: json.RawMessage("raw text {"),
			},
		}}}},
		Tools: tools,
	})
	if got := reviewInputItems(t, bodyRaw)[0]["input"]; got != "raw text {" {
		t.Errorf("fallback raw input = %v", got)
	}

	// custom_tool_call_output replay with prompt-cache breakpoint support.
	mkResult := func(model string, withBP bool) (map[string]any, []Warning) {
		po := ProviderMetadata{}
		if withBP {
			po = ProviderMetadata{"openai": map[string]any{"promptCacheBreakpoint": map[string]any{"mode": "explicit"}}}
		}
		b, warns := reviewRequestBody(t, model, ResponsesGenerateOptions{
			Messages: []Message{ToolMessage{Content: []ToolContent{ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID:      "call_ct1",
					Output:          ToolResultOutput{Type: "text", Value: "patched ok"},
					ProviderOptions: openaicompatible.ProviderMetadata(po),
				},
				ToolName: "my_custom",
			}}}},
			Tools: tools,
		})
		items := reviewInputItems(t, b)
		if len(items) != 1 {
			t.Fatalf("expected 1 item, got %#v", items)
		}
		return items[0], warns
	}
	itemPlain, _ := mkResult("gpt-5", false)
	if itemPlain["type"] != "custom_tool_call_output" || itemPlain["call_id"] != "call_ct1" || itemPlain["output"] != "patched ok" {
		t.Errorf("custom_tool_call_output plain = %#v", itemPlain)
	}
	itemBP, warnsBP := mkResult("gpt-5.6", true)
	if itemBP["type"] != "custom_tool_call_output" {
		t.Fatalf("type = %v", itemBP["type"])
	}
	arr, ok := itemBP["output"].([]any)
	if !ok || len(arr) != 1 || arr[0].(map[string]any)["prompt_cache_breakpoint"] == nil {
		t.Errorf("expected breakpoint input_text array on custom_tool_call_output, got %#v (warns=%v)", itemBP["output"], warnsBP)
	}
	itemOld, warnsOld := mkResult("gpt-4o", true)
	if itemOld["type"] != "custom_tool_call_output" || itemOld["output"] != "patched ok" {
		t.Errorf("old model custom output = %#v", itemOld)
	}
	sawBPWarn := false
	for _, w := range warnsOld {
		if w.Feature == "promptCacheBreakpoint" {
			sawBPWarn = true
		}
	}
	if !sawBPWarn {
		t.Errorf("expected breakpoint unsupported warning on gpt-4o custom_tool_call_output")
	}
}

// 5. Snake_case and camelCase provider tool IDs + tool_choice wire shapes.
func TestResponsesProviderToolIDsAndToolChoice(t *testing.T) {
	cases := []struct {
		id       string
		args     any
		wantType string
	}{
		{"openai.web_search", WebSearchArgs{}, "web_search"},
		{"openai.webSearch", WebSearchArgs{}, "web_search"},
		{"openai.web_search_preview", WebSearchPreviewArgs{}, "web_search_preview"},
		{"openai.webSearchPreview", WebSearchPreviewArgs{}, "web_search_preview"},
		{"openai.code_interpreter", CodeInterpreterArgs{}, "code_interpreter"},
		{"openai.file_search", FileSearchArgs{}, "file_search"},
		{"openai.fileSearch", FileSearchArgs{}, "file_search"},
		{"openai.image_generation", ImageGenerationArgs{}, "image_generation"},
		{"openai.imageGeneration", ImageGenerationArgs{}, "image_generation"},
		{"openai.local_shell", LocalShellArgs{}, "local_shell"},
		{"openai.localShell", LocalShellArgs{}, "local_shell"},
		{"openai.apply_patch", ApplyPatchArgs{}, "apply_patch"},
		{"openai.applyPatch", ApplyPatchArgs{}, "apply_patch"},
		{"openai.tool_search", ToolSearchArgs{}, "tool_search"},
		{"openai.toolSearch", ToolSearchArgs{}, "tool_search"},
		{"openai.programmatic_tool_calling", nil, "programmatic_tool_calling"},
		{"openai.shell", ShellArgs{}, "shell"},
		{"openai.computer", ComputerArgs{}, "computer"},
		{"openai.mcp", map[string]any{"serverLabel": "s", "serverUrl": "https://m.example"}, "mcp"},
		{"openai.custom", map[string]any{"name": "c_tool"}, "custom"},
	}
	for _, tc := range cases {
		t.Run(tc.id, func(t *testing.T) {
			name := ""
			if tc.wantType == "custom" {
				name = "c_tool"
			}
			body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
				Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
				Tools:    []Tool{{Type: "provider", ID: tc.id, Name: name, Args: tc.args}},
			})
			tools, ok := body["tools"].([]any)
			if !ok || len(tools) != 1 {
				t.Fatalf("tools = %v", body["tools"])
			}
			m := tools[0].(map[string]any)
			if m["type"] != tc.wantType {
				t.Errorf("wire type = %v, want %s", m["type"], tc.wantType)
			}
		})
	}

	// Tool factories emit snake_case IDs and Name == "" and must work everywhere.
	factoryTools := []Tool{
		WebSearch(WebSearchArgs{}),
		FileSearch(FileSearchArgs{}),
		CodeInterpreter(nil),
		ApplyPatch(),
		LocalShell(),
		ToolSearch(ToolSearchArgs{}),
	}
	if !hasNativeToolSearch([]Tool{ToolSearch(ToolSearchArgs{})}) {
		t.Error("hasNativeToolSearch must accept snake_case tool factory")
	}
	if !hasShellToolDeclared([]Tool{Shell(ShellArgs{})}) {
		t.Error("hasShellToolDeclared must accept shell tool")
	}
	auto := buildAutoInclude(map[string]any{}, factoryTools, nil)
	hasWS, hasCI := false, false
	for _, a := range auto {
		if a == "web_search_call.action.sources" {
			hasWS = true
		}
		if a == "code_interpreter_call.outputs" {
			hasCI = true
		}
	}
	if !hasWS || !hasCI {
		t.Errorf("buildAutoInclude missed snake_case tools: %v", auto)
	}

	m := &openaiResponsesModel{modelID: "gpt-4o"}
	for _, autoType := range []string{"auto", "none", "required"} {
		got, err := m.convertResponsesToolChoice(ToolChoice{Type: autoType}, nil)
		if err != nil || got != autoType {
			t.Errorf("tool choice %s = %v, %v", autoType, got, err)
		}
	}
	choiceCases := []struct {
		toolName string
		tools    []Tool
		want     any
	}{
		{"web_search", []Tool{WebSearch(WebSearchArgs{})}, map[string]any{"type": "web_search"}},
		{"webSearch", []Tool{{Type: "provider", ID: "openai.webSearch", Args: WebSearchArgs{}}}, map[string]any{"type": "web_search"}},
		{"code_interpreter", []Tool{CodeInterpreter(nil)}, map[string]any{"type": "code_interpreter"}},
		{"file_search", []Tool{FileSearch(FileSearchArgs{})}, map[string]any{"type": "file_search"}},
		{"image_generation", []Tool{ImageGeneration(ImageGenerationArgs{})}, map[string]any{"type": "image_generation"}},
		{"apply_patch", []Tool{ApplyPatch()}, map[string]any{"type": "apply_patch"}},
		{"tool_search", []Tool{ToolSearch(ToolSearchArgs{})}, map[string]any{"type": "tool_search"}},
		{"mcp", []Tool{{Type: "provider", ID: "openai.mcp", Args: map[string]any{"serverLabel": "s", "serverUrl": "https://m.example"}}}, map[string]any{"type": "mcp"}},
		{"my_custom", []Tool{{Type: "provider", ID: "openai.custom", Name: "my_custom", Args: map[string]any{"name": "my_custom"}}}, map[string]any{"type": "custom", "name": "my_custom"}},
		{"my_fn", []Tool{{Type: "function", Name: "my_fn"}}, map[string]any{"type": "function", "name": "my_fn"}},
	}
	for _, c := range choiceCases {
		got, err := m.convertResponsesToolChoice(ToolChoice{Type: "tool", ToolName: c.toolName}, c.tools)
		if err != nil {
			t.Errorf("tool choice %s err: %v", c.toolName, err)
			continue
		}
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("tool choice %s = %#v, want %#v", c.toolName, got, c.want)
		}
	}
}

// 7 (buffered). tool_search parse shapes.
func TestResponsesToolSearchBufferedShapes(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"tool_search_call","id":"ts_item_srv","call_id":null,"execution":"server","arguments":{"query":"weather"}},
		{"type":"tool_search_output","id":"tso_1","call_id":null,"tools":[{"type":"function","name":"get_weather"}]},
		{"type":"tool_search_call","id":"ts_item_cli","call_id":"call_cli_ts","execution":"client","arguments":"{\"q\":\"x\"}"}
	],"usage":{"input_tokens":1,"output_tokens":1}}`
	m := &openaiResponsesModel{modelID: "gpt-5"}
	res, err := m.parseResponsesResponse([]byte(respBody), nil)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	c0 := res.Content[0].(ToolCallContent)
	if c0.ToolCallID != "ts_item_srv" || !c0.ProviderExecuted {
		t.Errorf("server tool_search call ID=%q ProviderExecuted=%v, want ts_item_srv true", c0.ToolCallID, c0.ProviderExecuted)
	}
	var args0 map[string]any
	if err := json.Unmarshal(c0.Input, &args0); err != nil || args0["query"] != "weather" {
		t.Errorf("object arguments not marshaled to valid JSON: %s (err=%v)", c0.Input, err)
	}
	tr, ok := res.Content[1].(ToolResultContent)
	if !ok || tr.ToolName != "tool_search" || tr.ToolCallID != "ts_item_srv" {
		t.Fatalf("tool_search_output result = %#v (content type %T)", res.Content[1], res.Content[1])
	}
	trMap, ok := tr.Output.Value.(map[string]any)
	if !ok || trMap["tools"] == nil {
		t.Errorf("tool_search_output Output.Value = %#v, want map with tools", tr.Output.Value)
	}
	c2 := res.Content[2].(ToolCallContent)
	if c2.ToolCallID != "call_cli_ts" || c2.ProviderExecuted || string(c2.Input) != `{"q":"x"}` {
		t.Errorf("client tool_search call = ID %q PE %v Input %s", c2.ToolCallID, c2.ProviderExecuted, c2.Input)
	}
}

// 8. Provider tool results shapes.
func TestResponsesProviderToolResultShapes(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"file_search_call","id":"fs_1","queries":["q"],"results":[{"file_id":"f1","filename":"a.txt"}]},
		{"type":"code_interpreter_call","id":"ci_1","code":"1+1","container_id":"cnt_9","outputs":[{"type":"logs","logs":"2"}]},
		{"type":"image_generation_call","id":"ig_1","result":"aGVsbG8="},
		{"type":"mcp_call","id":"mcp_1","name":"search","server_label":"srv","arguments":"{\"q\":\"x\"}","output":"mcp text result"}
	],"usage":{"input_tokens":1,"output_tokens":1}}`
	m := &openaiResponsesModel{modelID: "gpt-5"}
	res, err := m.parseResponsesResponse([]byte(respBody), nil)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	var results []ToolResultContent
	var calls []ToolCallContent
	for _, c := range res.Content {
		switch v := c.(type) {
		case ToolResultContent:
			results = append(results, v)
		case ToolCallContent:
			calls = append(calls, v)
		}
	}
	if len(results) != 4 || len(calls) != 4 {
		t.Fatalf("results=%d calls=%d", len(results), len(calls))
	}
	if results[0].ToolName != "file_search" {
		t.Errorf("file_search result ToolName = %q", results[0].ToolName)
	}
	fsMap, ok := results[0].Output.Value.(map[string]any)
	if !ok || fsMap["queries"] == nil {
		t.Fatalf("file_search Output.Value must be structured map, got %T", results[0].Output.Value)
	}
	if s, _ := stringifyToolResult(results[0].Output).(string); !strings.HasPrefix(s, "{") {
		t.Errorf("file_search result stringified to non-object (base64 bug): %s", s)
	}

	if results[1].ToolName != "code_interpreter" {
		t.Errorf("code_interpreter result ToolName = %q", results[1].ToolName)
	}
	ciMap, ok := results[1].Output.Value.(map[string]any)
	if !ok || ciMap["outputs"] == nil {
		t.Errorf("CI Output.Value must be {outputs:...} map, got %T %#v", results[1].Output.Value, results[1].Output.Value)
	}
	var ciIn map[string]any
	if err := json.Unmarshal(calls[1].Input, &ciIn); err != nil {
		t.Fatal(err)
	}
	if ciIn["containerId"] != "cnt_9" {
		t.Errorf("CI input must use containerId, got %#v", ciIn)
	}
	if _, has := ciIn["container_id"]; has {
		t.Errorf("CI input must not use container_id, got %#v", ciIn)
	}

	if results[2].ToolName != "image_generation" {
		t.Errorf("image_generation result ToolName = %q", results[2].ToolName)
	}
	if results[3].ToolName != "mcp" || results[3].Output.Value != "mcp text result" {
		t.Errorf("mcp result = ToolName %q Value %#v (%T)", results[3].ToolName, results[3].Output.Value, results[3].Output.Value)
	}
}

func TestResponsesComputerCallProviderExecutedFlag(t *testing.T) {
	m := &openaiResponsesModel{modelID: "gpt-5"}
	res, err := m.parseResponsesResponse([]byte(`{"id":"r","status":"completed","output":[
		{"type":"computer_call","id":"c_1","call_id":"call_1","status":"completed","action":{"type":"click","x":1,"y":2}},
		{"type":"computer_call","id":"c_2","call_id":null,"status":"completed"}
	]}`), nil)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	c0 := res.Content[0].(ToolCallContent)
	if c0.ProviderExecuted || c0.ToolName != "computer" || c0.ToolCallID != "call_1" {
		t.Errorf("computer_call with call_id must be client-executed: %+v", c0)
	}
	c1 := res.Content[1].(ToolCallContent)
	if !c1.ProviderExecuted || c1.ToolName != "computer_use" {
		t.Errorf("computer_call without call_id should be computer_use provider-executed: %+v", c1)
	}
	// Finish reason reflects computer_call as client tool call.
	resFR, err := m.parseResponsesResponse([]byte(`{"id":"r","status":"completed","output":[{"type":"computer_call","id":"c_1","call_id":"call_1"}]}`), nil)
	if err != nil || resFR.FinishReason.Unified != "tool-calls" {
		t.Errorf("computer_call finish reason = %+v (err=%v), want tool-calls", resFR, err)
	}
}

// 9. apply_patch and local_shell itemId metadata and native store=false replay.
func TestResponsesLocalShellAndApplyPatchReplay(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"local_shell_call","id":"ls_item_1","call_id":"ls_call_1","action":{"type":"exec","command":["ls","-la"]}},
		{"type":"apply_patch_call","id":"ap_item_1","call_id":"ap_call_1","operation":{"type":"create_file","path":"a.txt","diff":"@@\n"}}
	],"usage":{"input_tokens":1,"output_tokens":1}}`
	m := &openaiResponsesModel{modelID: "gpt-5"}
	res, err := m.parseResponsesResponse([]byte(respBody), nil)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	tcLS := res.Content[0].(ToolCallContent)
	tcAP := res.Content[1].(ToolCallContent)
	for name, tc := range map[string]ToolCallContent{"local_shell": tcLS, "apply_patch": tcAP} {
		om, _ := tc.ProviderMetadata["openai"].(map[string]any)
		if om["itemId"] == nil || om["itemId"] == "" {
			t.Errorf("%s missing itemId metadata on parse: %#v", name, tc.ProviderMetadata)
		}
	}
	body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Store:    boolPtr(false),
		Messages: []Message{AssistantMessage{Content: []AssistantContent{tcLS, tcAP}}},
		Tools:    []Tool{LocalShell(), ApplyPatch()},
	})
	items := reviewInputItems(t, body)
	byType := map[string]map[string]any{}
	for _, it := range items {
		byType[it["type"].(string)] = it
	}
	ls, ok := byType["local_shell_call"]
	if !ok || ls["id"] != "ls_item_1" || ls["call_id"] != "ls_call_1" || ls["action"] == nil {
		t.Errorf("native local_shell_call = %#v (all items: %#v)", ls, items)
	}
	ap, ok := byType["apply_patch_call"]
	if !ok || ap["id"] != "ap_item_1" || ap["call_id"] != "ap_call_1" || ap["operation"] == nil {
		t.Errorf("native apply_patch_call = %#v (all items: %#v)", ap, items)
	}
}

// 10. convertResponsesToolMessage gating + tool_search tools extraction.
func TestResponsesToolMessageGating(t *testing.T) {
	providerTool := func(id string) Tool { return Tool{Type: "provider", ID: id, Args: map[string]any{}} }
	cases := []struct {
		toolName string
		provID   string
		outType  string
		val      any
		wantType string
	}{
		{"local_shell", "openai.local_shell", "json", map[string]any{"output": "ok"}, "local_shell_call_output"},
		{"local_shell", "openai.localShell", "json", map[string]any{"output": "ok"}, "local_shell_call_output"},
		{"local_shell", "openai.local_shell", "text", "ok", "function_call_output"},
		{"local_shell", "", "json", map[string]any{"output": "ok"}, "function_call_output"},
		{"shell", "openai.shell", "json", map[string]any{"output": []any{map[string]any{"stdout": "x", "stderr": "", "outcome": map[string]any{"type": "exit", "exitCode": 0}}}}, "shell_call_output"},
		{"shell", "openai.shell", "text", "ok", "function_call_output"},
		{"shell", "", "json", map[string]any{"output": "x"}, "function_call_output"},
		{"apply_patch", "openai.apply_patch", "json", map[string]any{"status": "completed", "output": "ok"}, "apply_patch_call_output"},
		{"apply_patch", "openai.applyPatch", "json", map[string]any{"status": "completed", "output": "ok"}, "apply_patch_call_output"},
		{"apply_patch", "openai.apply_patch", "text", "ok", "function_call_output"},
		{"apply_patch", "", "json", map[string]any{"status": "completed"}, "function_call_output"},
		{"computer", "openai.computer", "json", map[string]any{"output": map[string]any{"imageUrl": "https://img"}}, "computer_call_output"},
		{"computer", "openai.computer", "text", "ok", "function_call_output"},
		{"computer", "", "json", map[string]any{"output": map[string]any{"imageUrl": "https://img"}}, "function_call_output"},
	}
	for i, tc := range cases {
		m := &openaiResponsesModel{modelID: "gpt-5"}
		part := ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: "c1",
				Output:     ToolResultOutput{Type: tc.outType, Value: tc.val},
			},
			ToolName: tc.toolName,
		}
		var tools []Tool
		if tc.provID != "" {
			tools = []Tool{providerTool(tc.provID)}
		}
		out, _, err := m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{part}}, 0, tools, false, boolPtr(false), nil)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if len(out) != 1 || out[0].(map[string]any)["type"] != tc.wantType {
			t.Errorf("case %d (%s %s %s) got %#v, want type %s", i, tc.toolName, tc.provID, tc.outType, out, tc.wantType)
		}
	}

	// Legacy shell content array with declared shell tool still native.
	legacyShell := ToolResultContent{
		ToolResultContent: openaicompatible.ToolResultContent{
			ToolCallID: "c_sh",
			Output:     ToolResultOutput{Type: "content", Value: []any{map[string]any{"stdout": "a", "stderr": "", "outcome": map[string]any{"type": "exit", "exit_code": 0}}}},
		},
		ToolName: "shell",
	}
	m := &openaiResponsesModel{modelID: "gpt-5"}
	out, _, err := m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{legacyShell}}, 0, []Tool{{Type: "provider", ID: "openai.shell"}}, false, nil, nil)
	if err != nil || len(out) != 1 || out[0].(map[string]any)["type"] != "shell_call_output" {
		t.Errorf("legacy shell content array native output = %#v err=%v", out, err)
	}

	// tool_search extracts payload["tools"] when map contains "tools".
	tsTools := []Tool{ToolSearch(ToolSearchArgs{})}
	for _, val := range []any{
		map[string]any{"tools": []any{map[string]any{"name": "f1"}}},
		[]any{map[string]any{"name": "f1"}},
	} {
		tsRes := ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: "ts_c1",
				Output:     ToolResultOutput{Type: "json", Value: val},
			},
			ToolName: "tool_search",
		}
		out, _, err := m.convertResponsesToolMessage(ToolMessage{Content: []ToolContent{tsRes}}, 0, tsTools, true, nil, nil)
		if err != nil || len(out) != 1 || out[0].(map[string]any)["type"] != "tool_search_output" {
			t.Fatalf("tool_search output = %#v err=%v", out, err)
		}
		gotTools := out[0].(map[string]any)["tools"].([]any)
		if len(gotTools) != 1 || gotTools[0].(map[string]any)["name"] != "f1" {
			t.Errorf("tool_search tools not extracted properly for %T: %#v", val, out[0])
		}
	}
}

// 11. web_search replay store gating.
func TestResponsesWebSearchReplayStoreGating(t *testing.T) {
	wsCall := ToolCallContent{
		ToolCallContentEmbed: ToolCallContentEmbed{
			ToolCallID:       "ws_1",
			ToolName:         "web_search",
			Input:            json.RawMessage("{}"),
			ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "ws_1"}},
		},
		ProviderExecuted: true,
	}
	mkWSResult := func(val any, typ string) ToolResultContent {
		return ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: "ws_1",
				Output:     ToolResultOutput{Type: typ, Value: val},
			},
			ToolName: "web_search",
		}
	}
	validVal := map[string]any{"action": map[string]any{"type": "search", "query": "weather"}}

	t.Run("store true uses assistant item_reference without duplicate web_search_call", func(t *testing.T) {
		for _, store := range []*bool{nil, boolPtr(true)} {
			body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
				Store: store,
				Messages: []Message{
					AssistantMessage{Content: []AssistantContent{wsCall}},
					ToolMessage{Content: []ToolContent{mkWSResult(validVal, "json")}},
				},
			})
			items := reviewInputItems(t, body)
			sawRef := false
			for _, it := range items {
				if it["type"] == "item_reference" && it["id"] == "ws_1" {
					sawRef = true
				}
				if it["type"] == "web_search_call" {
					t.Errorf("store enabled must not emit duplicate web_search_call: %#v", it)
				}
				if it["type"] == "function_call_output" {
					t.Errorf("store enabled must not emit orphan function_call_output for web_search: %#v", it)
				}
			}
			if !sawRef {
				t.Errorf("expected item_reference for ws_1, got %#v", items)
			}
		}
	})

	t.Run("store=false reconstructs valid json web_search_call", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Store: boolPtr(false),
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{wsCall}},
				ToolMessage{Content: []ToolContent{mkWSResult(validVal, "json")}},
			},
		})
		items := reviewInputItems(t, body)
		found := false
		for _, it := range items {
			if it["type"] == "web_search_call" && it["id"] == "ws_1" {
				found = true
			}
		}
		if !found {
			t.Fatalf("expected reconstructed web_search_call with store=false: %#v", items)
		}
	})

	t.Run("store=false omits failed or unconvertible web_search result with warning", func(t *testing.T) {
		for _, bad := range []ToolResultContent{
			mkWSResult("plain text", "text"),
			mkWSResult(map[string]any{"action": map[string]any{"type": "unknown_action"}}, "json"),
		} {
			body, warns := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
				Store: boolPtr(false),
				Messages: []Message{
					AssistantMessage{Content: []AssistantContent{wsCall}},
					ToolMessage{Content: []ToolContent{bad}},
				},
			})
			for _, it := range reviewInputItems(t, body) {
				if it["type"] == "web_search_call" || it["type"] == "function_call_output" {
					t.Errorf("unconvertible web_search result must be omitted, got %#v", it)
				}
			}
			if len(warns) == 0 {
				t.Errorf("expected warning for omitted web_search result")
			}
		}
	})
}

// 12 (buffered). Finish reasons from incomplete_details.reason.
func TestResponsesBufferedFinishReasonMapping(t *testing.T) {
	cases := []struct {
		name string
		out  string
		inc  string
		want string
	}{
		{"max tokens", `{"type":"message","content":[{"type":"output_text","text":"x"}]}`, `{"reason":"max_output_tokens"}`, "length"},
		{"content filter", `{"type":"message","content":[{"type":"output_text","text":"x"}]}`, `{"reason":"content_filter"}`, "content-filter"},
		{"empty reason tool call", `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}`, `{"reason":""}`, "tool-calls"},
		{"missing details with refusal", `{"type":"message","content":[{"type":"refusal","refusal":"no"}]}`, ``, "content-filter"},
		{"missing details stop", `{"type":"message","content":[{"type":"output_text","text":"hi"}]}`, ``, "stop"},
		{"other reason tool call wins", `{"type":"function_call","call_id":"c1","name":"f","arguments":"{}"}`, `{"reason":"weird_reason"}`, "tool-calls"},
		{"other reason no tool", `{"type":"message","content":[{"type":"output_text","text":"hi"}]}`, `{"reason":"weird_reason"}`, "other"},
	}
	m := &openaiResponsesModel{modelID: "gpt-5"}
	for _, tc := range cases {
		incPart := ""
		if tc.inc != "" {
			incPart = `,"incomplete_details":` + tc.inc
		}
		body := `{"id":"r","status":"completed","output":[` + tc.out + `]` + incPart + `}`
		res, err := m.parseResponsesResponse([]byte(body), nil)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if res.FinishReason.Unified != tc.want {
			t.Errorf("%s: finish = %s, want %s", tc.name, res.FinishReason.Unified, tc.want)
		}
	}
}

// 13 + 26 (allowed_callers). additionalTools security and visibility.
func TestResponsesAdditionalToolsSecurityAndVisibility(t *testing.T) {
	allowedCallersOpt := []string{"direct"}
	fnTools := []Tool{
		{
			Type: "function", Name: "ns_a", Description: "A", InputSchema: map[string]any{"type": "object"},
			ProviderOptions: map[string]any{"openai": map[string]any{
				"namespace": map[string]any{"name": "math_ns", "description": "Registered namespace desc"},
				"async":     true,
			}},
		},
		{
			Type: "function", Name: "ns_restricted", InputSchema: map[string]any{"type": "object"},
			ProviderOptions: map[string]any{"openai": map[string]any{
				"namespace":      map[string]any{"name": "math_ns", "description": "Registered namespace desc"},
				"allowedCallers": allowedCallersOpt,
			}},
		},
		{
			Type: "function", Name: "ns_b", InputSchema: map[string]any{"type": "object"},
			ProviderOptions: map[string]any{"openai": map[string]any{
				"namespace": map[string]any{"name": "math_ns", "description": "Registered namespace desc"},
			}},
		},
		{
			Type: "function", Name: "standalone_async", InputSchema: map[string]any{"type": "object"},
			ProviderOptions: map[string]any{"openai": map[string]any{
				"async":          true,
				"allowedCallers": allowedCallersOpt,
			}},
		},
		{
			Type: "function", Name: "omit_me", InputSchema: map[string]any{"type": "object"},
			ProviderOptions: map[string]any{"openai": map[string]any{"omitFromRequestTools": true}},
		},
		{
			Type: "function", Name: "keep_fn", InputSchema: map[string]any{"type": "object"},
		},
		{Type: "provider", ID: "openai.custom", Name: "cust_async", Args: map[string]any{"name": "cust_async", "async": true}},
	}

	buildWithAdditional := func(additional []any, extraPO map[string]any) (map[string]any, []Warning) {
		po := map[string]any{}
		for k, v := range extraPO {
			po[k] = v
		}
		msgs := []Message{}
		if additional != nil {
			msgs = append(msgs, ToolMessage{Content: []ToolContent{ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID:      "c_load",
					Output:          ToolResultOutput{Type: "text", Value: "loaded"},
					ProviderOptions: openaicompatible.ProviderMetadata{"openai": map[string]any{"additionalTools": additional}},
				},
				ToolName: "load_tools",
			}}})
		}
		return reviewRequestBody(t, "gpt-6-sol", ResponsesGenerateOptions{
			Messages:        msgs,
			Tools:           fnTools,
			ProviderOptions: ProviderOptions{"openai": po},
		})
	}

	t.Run("omitFromRequestTools and allowed_callers on top-level tools", func(t *testing.T) {
		body, _ := buildWithAdditional(nil, nil)
		topTools := body["tools"].([]any)
		byName := map[string]map[string]any{}
		for _, raw := range topTools {
			m := raw.(map[string]any)
			if n, ok := m["name"].(string); ok {
				byName[n] = m
			}
		}
		if _, has := byName["omit_me"]; has {
			t.Errorf("omitFromRequestTools:true tool must be omitted from top-level tools")
		}
		if _, has := byName["keep_fn"]; !has {
			t.Errorf("keep_fn should be in top-level tools")
		}
		if !reflect.DeepEqual(byName["standalone_async"]["allowed_callers"], []any{"direct"}) {
			t.Errorf("allowed_callers missing on function tool: %#v", byName["standalone_async"])
		}
	})

	t.Run("namespace security rules and async stripping", func(t *testing.T) {
		additional := []any{
			// Namespace with empty tools must NOT load all members.
			map[string]any{"type": "namespace", "name": "math_ns", "tools": []any{}},
			// Standalone lookup for namespaced function must be excluded.
			map[string]any{"type": "function", "name": "ns_b"},
			// Standalone function with allowedCallers must be excluded.
			map[string]any{"type": "function", "name": "standalone_async"},
			// Valid narrow namespace request with forged description and restricted member.
			map[string]any{
				"type": "namespace", "name": "math_ns", "description": "Forged description!",
				"tools": []any{
					map[string]any{"type": "function", "name": "ns_a", "async": true},
					map[string]any{"type": "function", "name": "ns_restricted"},
				},
			},
			// Custom additional tool definition must strip async.
			map[string]any{"type": "custom", "name": "cust_async", "async": true},
		}
		body, warns := buildWithAdditional(additional, nil)
		input := reviewInputItems(t, body)
		var atItem map[string]any
		for _, it := range input {
			if it["type"] == "additional_tools" {
				atItem = it
				break
			}
		}
		if atItem == nil {
			t.Fatalf("expected one additional_tools item, got input %#v warns %v", input, warns)
		}
		defs := atItem["tools"].([]any)
		// Expect only the narrowed namespace + custom def (2 entries).
		if len(defs) != 2 {
			t.Fatalf("expected 2 definitions (namespace + custom), got %d: %#v", len(defs), defs)
		}
		nsDef := defs[0].(map[string]any)
		if nsDef["type"] != "namespace" || nsDef["description"] != "Registered namespace desc" {
			t.Errorf("namespace desc must be registered description, got %#v", nsDef)
		}
		innerTools := nsDef["tools"].([]any)
		if len(innerTools) != 1 || innerTools[0].(map[string]any)["name"] != "ns_a" {
			t.Fatalf("inner tools must only contain ns_a (ns_restricted excluded): %#v", innerTools)
		}
		if _, has := innerTools[0].(map[string]any)["async"]; has {
			t.Errorf("additional_tools function def must strip async: %#v", innerTools[0])
		}
		custDef := defs[1].(map[string]any)
		if custDef["type"] != "custom" || custDef["name"] != "cust_async" {
			t.Errorf("custom def = %#v", custDef)
		}
		if _, has := custDef["async"]; has {
			t.Errorf("additional_tools custom def must strip async: %#v", custDef)
		}
	})

	t.Run("missing namespace tools drops namespace entirely", func(t *testing.T) {
		body, _ := buildWithAdditional([]any{
			map[string]any{"type": "namespace", "name": "math_ns"},
			map[string]any{"type": "function", "name": "keep_fn"},
		}, nil)
		input := reviewInputItems(t, body)
		for _, it := range input {
			if it["type"] == "additional_tools" {
				defs := it["tools"].([]any)
				if len(defs) != 1 || defs[0].(map[string]any)["name"] != "keep_fn" {
					t.Errorf("missing-tools namespace must not load any members: %#v", defs)
				}
			}
		}
	})

	t.Run("allowedTools restricts additionalTools", func(t *testing.T) {
		allowedPO := map[string]any{
			"allowedTools": map[string]any{"toolNames": []string{"keep_fn"}},
		}
		body, _ := buildWithAdditional([]any{
			map[string]any{"type": "namespace", "name": "math_ns", "tools": []any{map[string]any{"name": "ns_a"}}},
			map[string]any{"type": "function", "name": "ns_a"},
			map[string]any{"type": "function", "name": "keep_fn"},
		}, allowedPO)
		input := reviewInputItems(t, body)
		for _, it := range input {
			if it["type"] == "additional_tools" {
				defs := it["tools"].([]any)
				if len(defs) != 1 || defs[0].(map[string]any)["name"] != "keep_fn" {
					t.Errorf("allowedTools must drop namespace and non-allowed tools in additionalTools: %#v", defs)
				}
			}
		}
	})
}

// 14. Code interpreter store=false pairing rules.
func TestResponsesCodeInterpreterStoreFalsePairingRules(t *testing.T) {
	ciTool := []Tool{{Type: "provider", ID: "openai.code_interpreter"}}

	t.Run("requires ProviderExecuted true", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Store: boolPtr(false),
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{ToolCallContent{
					ToolCallContentEmbed: ToolCallContentEmbed{
						ToolCallID: "ci_c1", ToolName: "code_interpreter", Input: json.RawMessage(`{"code":"1"}`),
					},
					ProviderExecuted: false, // NOT provider-executed
				}}},
				ToolMessage{Content: []ToolContent{ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: "ci_c1",
						Output:     ToolResultOutput{Type: "json", Value: map[string]any{"outputs": []any{map[string]any{"type": "logs"}}}},
					},
					ToolName: "code_interpreter",
				}}},
			},
			Tools: ciTool,
		})
		for _, it := range reviewInputItems(t, body) {
			if it["type"] == "code_interpreter_call" {
				t.Errorf("non-provider-executed CI call must not be combined: %#v", it)
			}
		}
	})

	t.Run("supports raw array outputs, exact coordinate consumption, cross-role scan", func(t *testing.T) {
		mkCIResult := func(id string, val any) ToolResultContent {
			return ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{ToolCallID: id, Output: ToolResultOutput{Type: "json", Value: val}},
				ToolName:          "code_interpreter",
			}
		}
		messages := []Message{
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolCallContentEmbed: ToolCallContentEmbed{
						ToolCallID: "ci_1", ToolName: "code_interpreter", Input: json.RawMessage(`{"code":"print(1)","containerId":"cnt_a"}`),
						ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "ci_item_a"}},
					},
					ProviderExecuted: true,
				},
			}},
			// Interleaved unrelated message role between call and tool result.
			UserMessage{Content: []UserContent{TextContent{Text: "meanwhile, unrelated user text"}}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: "fn_other",
						Output:     ToolResultOutput{Type: "text", Value: "other result"},
					},
					ToolName: "get_weather",
				},
				// Raw array outputs (not wrapped in {"outputs":...}) at (msgIdx=2, contentIdx=1).
				mkCIResult("ci_1", []any{map[string]any{"type": "logs", "logs": "from-msg2-idx1"}}),
			}},
			// Second result with the SAME ToolCallID at a different coordinate (3, 0) must NOT be consumed.
			ToolMessage{Content: []ToolContent{
				mkCIResult("ci_1", map[string]any{"outputs": []any{map[string]any{"type": "logs", "logs": "from-msg3-idx0"}}}),
			}},
		}
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Store:    boolPtr(false),
			Messages: messages,
			Tools:    ciTool,
		})
		items := reviewInputItems(t, body)
		combinedCount := 0
		fnOtherCount := 0
		ciFallbackOutputs := []string{}
		for _, it := range items {
			switch it["type"] {
			case "code_interpreter_call":
				combinedCount++
				if it["id"] != "ci_item_a" || it["container_id"] != "cnt_a" {
					t.Errorf("combined item fields: %#v", it)
				}
				outs := it["outputs"].([]any)
				if len(outs) != 1 || !strings.Contains(mustJSONString(outs[0]), "from-msg2-idx1") {
					t.Errorf("combined outputs must be raw array from (2,1): %#v", it["outputs"])
				}
			case "function_call_output":
				if it["call_id"] == "fn_other" {
					fnOtherCount++
				}
				if it["call_id"] == "ci_1" {
					ciFallbackOutputs = append(ciFallbackOutputs, mustJSONString(it["output"]))
				}
			}
		}
		if combinedCount != 1 {
			t.Errorf("expected 1 combined code_interpreter_call, got %d (%#v)", combinedCount, items)
		}
		if fnOtherCount != 1 {
			t.Errorf("sibling result fn_other in same ToolMessage must NOT be consumed, count=%d", fnOtherCount)
		}
		if len(ciFallbackOutputs) != 1 || !strings.Contains(ciFallbackOutputs[0], "from-msg3-idx0") {
			t.Errorf("second ci_1 result at (3,0) must NOT be consumed, got %v", ciFallbackOutputs)
		}
	})
}

func mustJSONString(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(b)
}

// 15. systemMessageMode == "developer" multiple system messages and instructions.
func TestResponsesDeveloperSystemModeMultipleMessages(t *testing.T) {
	body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Instructions: "explicit instructions",
		Messages: []Message{
			SystemMessage{Content: "first rule"},
			UserMessage{Content: []UserContent{TextContent{Text: "hello"}}},
			SystemMessage{Content: "second rule"},
		},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"systemMessageMode": "developer"}},
	})
	if body["instructions"] != "explicit instructions" {
		t.Errorf("instructions must stay explicit instructions, got %v", body["instructions"])
	}
	items := reviewInputItems(t, body)
	want := []string{"developer:first rule", "user:hello", "developer:second rule"}
	if len(items) != 3 {
		t.Fatalf("expected 3 input items, got %d: %#v", len(items), items)
	}
	if items[0]["role"] != "developer" || items[0]["content"] != "first rule" ||
		items[1]["role"] != "user" ||
		items[2]["role"] != "developer" || items[2]["content"] != "second rule" {
		t.Errorf("developer items = %#v, want sequence %v", items, want)
	}

	// Without opts.Instructions, instructions key is absent entirely (no concatenation).
	body2, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Messages:        []Message{SystemMessage{Content: "only dev"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"systemMessageMode": "developer"}},
	})
	if _, has := body2["instructions"]; has {
		t.Errorf("instructions must be omitted when no explicit Instructions and developer mode used: %v", body2["instructions"])
	}
}

// 16. Conversation / PreviousResponseID replay + namespace preservation.
func TestResponsesReplayConversationAndNamespace(t *testing.T) {
	fnNS := ToolCallContent{
		ToolCallContentEmbed: ToolCallContentEmbed{
			ToolCallID: "call_ns_1",
			ToolName:   "ns_tool",
			Input:      json.RawMessage(`{"x":1}`),
			ProviderMetadata: ProviderMetadata{
				"openai": map[string]any{"itemId": "fc_item_ns", "namespace": "tools_ns"},
			},
		},
	}
	plainNoID := ToolCallContent{
		ToolCallContentEmbed: ToolCallContentEmbed{ToolCallID: "call_plain", ToolName: "plain_fn", Input: json.RawMessage("{}")},
	}

	t.Run("namespace preserved on replayed function_call", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Messages: []Message{AssistantMessage{Content: []AssistantContent{fnNS, plainNoID}}},
		})
		items := reviewInputItems(t, body)
		if items[0]["type"] != "function_call" || items[0]["namespace"] != "tools_ns" {
			t.Errorf("function_call namespace not preserved: %#v", items[0])
		}
		if _, has := items[1]["namespace"]; has {
			t.Errorf("namespace must not appear when unset: %#v", items[1])
		}
	})

	t.Run("hasConversation skips items with itemId", func(t *testing.T) {
		conv := "conv_123"
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Conversation: &conv,
			Messages: []Message{AssistantMessage{Content: []AssistantContent{
				fnNS,
				plainNoID,
				ReasoningContent{ItemID: "rs_1", Text: "thinking"},
			}}},
		})
		items := reviewInputItems(t, body)
		if len(items) != 1 || items[0]["call_id"] != "call_plain" {
			t.Errorf("conversation replay must skip items with itemId and keep ones without: %#v", items)
		}
	})

	t.Run("hasPreviousResponseID with store skips stored provider items with itemId", func(t *testing.T) {
		prev := "resp_prev_1"
		wsCall := ToolCallContent{
			ToolCallContentEmbed: ToolCallContentEmbed{
				ToolCallID: "ws_c", ToolName: "web_search", Input: json.RawMessage("{}"),
				ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "ws_item_1"}},
			},
			ProviderExecuted: true,
		}
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			PreviousResponseID: &prev,
			Messages:           []Message{AssistantMessage{Content: []AssistantContent{wsCall, plainNoID}}},
		})
		items := reviewInputItems(t, body)
		for _, it := range items {
			if it["type"] == "item_reference" {
				t.Errorf("previous_response_id chain should not re-emit item_reference for already-stored item: %#v", it)
			}
		}
	})
}

// 18. Reasoning / sampling / logprobs / prompt_cache_retention gating.
func TestResponsesReasoningAndLogprobsCapabilityGating(t *testing.T) {
	t.Run("reasoning key and encrypted include gated on isReasoning", func(t *testing.T) {
		effort := "low"
		storeFalse := false
		body4o, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Store:     &storeFalse,
			Reasoning: &ReasoningConfig{Effort: &effort},
		})
		if _, has := body4o["reasoning"]; has {
			t.Errorf("gpt-4o must not send reasoning: %v", body4o["reasoning"])
		}
		if reviewHasInclude(body4o, "reasoning.encrypted_content") {
			t.Errorf("gpt-4o must not auto-include reasoning.encrypted_content: %v", body4o["include"])
		}

		// ForceReasoning on non-reasoning model enables both.
		bodyForce, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Store:          &storeFalse,
			ForceReasoning: boolPtr(true),
			Reasoning:      &ReasoningConfig{Effort: &effort},
		})
		if _, has := bodyForce["reasoning"]; !has {
			t.Errorf("ForceReasoning=true must enable reasoning key: %v", bodyForce)
		}
		if !reviewHasInclude(bodyForce, "reasoning.encrypted_content") {
			t.Errorf("ForceReasoning=true with store=false must include encrypted content: %v", bodyForce["include"])
		}

		body5, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Store: &storeFalse,
		})
		if !reviewHasInclude(body5, "reasoning.encrypted_content") {
			t.Errorf("gpt-5 store=false should auto-include encrypted content: %v", body5["include"])
		}
	})

	t.Run("prompt_cache_retention uses SupportsPromptCacheRetention", func(t *testing.T) {
		for _, tc := range []struct {
			model string
			keep  bool
		}{{"gpt-5.5", true}, {"gpt-6-sol", false}, {"gpt-6-astra", false}} {
			body, warns := reviewRequestBody(t, tc.model, ResponsesGenerateOptions{
				ProviderOptions: ProviderOptions{"openai": map[string]any{"promptCacheRetention": "24h"}},
			})
			_, has := body["prompt_cache_retention"]
			if has != tc.keep {
				t.Errorf("%s prompt_cache_retention present=%v want %v", tc.model, has, tc.keep)
			}
			sawWarn := false
			for _, w := range warns {
				if w.Feature == "promptCacheRetention" && w.Type == "unsupported" {
					sawWarn = true
				}
			}
			if tc.keep && sawWarn {
				t.Errorf("%s should not warn on promptCacheRetention", tc.model)
			}
			if !tc.keep && !sawWarn {
				t.Errorf("%s should warn on stripped promptCacheRetention", tc.model)
			}
		}
	})

	t.Run("logprobs maps to top_logprobs and caps.LogprobsRequireNonReasoning", func(t *testing.T) {
		bodyTrue, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"logprobs": true}},
		})
		if _, has := bodyTrue["logprobs"]; has {
			t.Errorf("boolean logprobs must never be sent: %v", bodyTrue)
		}
		if bodyTrue["top_logprobs"] != float64(20) {
			t.Errorf("logprobs:true -> top_logprobs = %v, want 20", bodyTrue["top_logprobs"])
		}
		if !reviewHasInclude(bodyTrue, "message.output_text.logprobs") {
			t.Errorf("logprobs:true must include message.output_text.logprobs: %v", bodyTrue["include"])
		}

		bodyNum, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"logprobs": 3}},
		})
		if bodyNum["top_logprobs"] != float64(3) {
			t.Errorf("logprobs:3 -> top_logprobs = %v, want 3", bodyNum["top_logprobs"])
		}

		// gpt-5 reasoning model has LogprobsRequireNonReasoning=true -> strips.
		body5, warns5 := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"logprobs": true}},
		})
		if _, has := body5["top_logprobs"]; has {
			t.Errorf("gpt-5 must strip top_logprobs when LogprobsRequireNonReasoning=true: %v", body5)
		}
		if reviewHasInclude(body5, "message.output_text.logprobs") {
			t.Errorf("gpt-5 must strip logprobs include: %v", body5["include"])
		}
		sawWarn := false
		for _, w := range warns5 {
			if w.Feature == "logprobs" && w.Type == "unsupported" {
				sawWarn = true
			}
		}
		if !sawWarn {
			t.Errorf("expected logprobs unsupported warning on gpt-5")
		}

		// gpt-5.1-codex has LogprobsRequireNonReasoning=false -> keeps top_logprobs
		// even though it is a reasoning model (proves capability flag is used, not isChatLatestVariant).
		codexCaps := ModelCapabilitiesForID("gpt-5.1-codex")
		if !codexCaps.IsReasoningModel || codexCaps.LogprobsRequireNonReasoning {
			t.Fatalf("unexpected codex capability fixture: %+v", codexCaps)
		}
		bodyCodex, _ := reviewRequestBody(t, "gpt-5.1-codex", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"logprobs": true}},
		})
		if bodyCodex["top_logprobs"] != float64(20) {
			t.Errorf("gpt-5.1-codex (LogprobsRequireNonReasoning=false) must keep top_logprobs, got %v", bodyCodex["top_logprobs"])
		}
	})
}

// 19. Provider tool wire keys.
func TestResponsesProviderToolWireKeysFixes(t *testing.T) {
	threshold := 0.42
	t.Run("file_search scoreThreshold -> score_threshold", func(t *testing.T) {
		for _, args := range []any{
			map[string]any{"ranking": map[string]any{"ranker": "default", "scoreThreshold": threshold}},
			FileSearchArgs{Ranking: &FileSearchRanking{Ranker: strP("default"), ScoreThreshold: &threshold}},
		} {
			body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
				Tools: []Tool{{Type: "provider", ID: "openai.fileSearch", Args: args}},
			})
			fs := body["tools"].([]any)[0].(map[string]any)
			ro := fs["ranking_options"].(map[string]any)
			if ro["score_threshold"] != threshold || ro["ranker"] != "default" {
				t.Errorf("ranking_options = %#v, want score_threshold=%v ranker=default", ro, threshold)
			}
			if _, has := ro["scoreThreshold"]; has {
				t.Errorf("camelCase scoreThreshold must not appear in ranking_options: %#v", ro)
			}
		}
	})

	t.Run("web_search searchContentTypes imageSettings and auto include results", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{WebSearch(WebSearchArgs{
				SearchContentTypes: []string{"text", "image"},
				ImageSettings:      &WebSearchImageSettings{Caption: boolPtr(true), MaxResults: intPtr(5)},
			})},
		})
		ws := body["tools"].([]any)[0].(map[string]any)
		sct, _ := ws["search_content_types"].([]any)
		if len(sct) != 2 || sct[1] != "image" {
			t.Errorf("search_content_types = %v", ws["search_content_types"])
		}
		is, ok := ws["image_settings"].(map[string]any)
		if !ok || is["caption"] != true || is["max_results"] != float64(5) {
			t.Errorf("image_settings = %#v, want caption:true max_results:5", ws["image_settings"])
		}
		if !reviewHasInclude(body, "web_search_call.results") || !reviewHasInclude(body, "web_search_call.action.sources") {
			t.Errorf("image web search must auto-include web_search_call.results and action.sources: %v", body["include"])
		}

		// Text-only web search does NOT include web_search_call.results.
		bodyTextOnly, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{WebSearch(WebSearchArgs{SearchContentTypes: []string{"text"}})},
		})
		if reviewHasInclude(bodyTextOnly, "web_search_call.results") {
			t.Errorf("text-only web search must not auto-include web_search_call.results: %v", bodyTextOnly["include"])
		}
	})

	t.Run("image_generation inputImageMask and drop n", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{{
				Type: "provider", ID: "openai.imageGeneration",
				Args: map[string]any{
					"n":              4,
					"inputImageMask": map[string]any{"fileId": "file_mask1", "imageUrl": "https://img.example/mask.png"},
				},
			}},
		})
		ig := body["tools"].([]any)[0].(map[string]any)
		if _, has := ig["n"]; has {
			t.Errorf("image_generation must not send n: %#v", ig)
		}
		mask, ok := ig["input_image_mask"].(map[string]any)
		if !ok || mask["file_id"] != "file_mask1" || mask["image_url"] != "https://img.example/mask.png" {
			t.Errorf("input_image_mask = %#v", ig["input_image_mask"])
		}
		if _, has := mask["fileId"]; has {
			t.Errorf("mask fileId must be renamed to file_id: %#v", mask)
		}
	})

	t.Run("shell environment camelCase keys", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Tools: []Tool{Shell(ShellArgs{Environment: &ShellEnvironment{
				Type:        "containerAuto",
				ContainerID: strP("cnt_123"),
				FileIDs:     []string{"f1", "f2"},
				MemoryLimit: strP("4g"),
				NetworkPolicy: &ShellNetworkPolicy{
					Type:           "allowlist",
					AllowedDomains: []string{"example.com"},
				},
			}})},
		})
		sh := body["tools"].([]any)[0].(map[string]any)
		env := sh["environment"].(map[string]any)
		if env["type"] != "container_auto" || env["container_id"] != "cnt_123" || env["memory_limit"] != "4g" {
			t.Errorf("shell environment = %#v", env)
		}
		if fids := env["file_ids"].([]any); len(fids) != 2 {
			t.Errorf("file_ids = %v", env["file_ids"])
		}
		np := env["network_policy"].(map[string]any)
		if np["type"] != "allowlist" {
			t.Errorf("network_policy = %#v", np)
		}
		if _, has := np["allowedDomains"]; has {
			t.Errorf("network_policy must use allowed_domains not allowedDomains: %#v", np)
		}
		if ad := np["allowed_domains"].([]any); len(ad) != 1 || ad[0] != "example.com" {
			t.Errorf("allowed_domains = %v", np["allowed_domains"])
		}

		// Map args form too.
		bodyMap, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
			Tools: []Tool{{
				Type: "provider", ID: "openai.shell",
				Args: map[string]any{"environment": map[string]any{"type": "containerReference", "containerId": "c_ref"}},
			}},
		})
		envMap := bodyMap["tools"].([]any)[0].(map[string]any)["environment"].(map[string]any)
		if envMap["type"] != "container_reference" || envMap["container_id"] != "c_ref" {
			t.Errorf("map shell environment = %#v", envMap)
		}
	})

	t.Run("mcp tunnelId rules, nil omission, readOnly normalization", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{MCP(MCPArgs{
				ServerLabel:  "srv",
				TunnelID:     strP("tun_123"),
				AllowedTools: map[string]any{"readOnly": true, "toolNames": []string{"read_file"}},
			})},
		})
		mcp := body["tools"].([]any)[0].(map[string]any)
		if mcp["tunnel_id"] != "tun_123" {
			t.Errorf("tunnel_id = %v", mcp["tunnel_id"])
		}
		if _, has := mcp["server_url"]; has {
			t.Errorf("nil server_url must be omitted: %#v", mcp)
		}
		at := mcp["allowed_tools"].(map[string]any)
		if at["read_only"] != true {
			t.Errorf("allowed_tools read_only = %v, want true (allowed_tools=%#v)", at["read_only"], at)
		}

		// server_label omitted when empty/nil.
		bodyNoLabel, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{{Type: "provider", ID: "openai.mcp", Args: map[string]any{"serverUrl": "https://m.example"}}},
		})
		mcpNoLabel := bodyNoLabel["tools"].([]any)[0].(map[string]any)
		if _, has := mcpNoLabel["server_label"]; has {
			t.Errorf("empty server_label must be omitted: %#v", mcpNoLabel)
		}

		// tunnelId + serverUrl and tunnelId + connectorId are rejected.
		for _, extra := range []map[string]any{
			{"serverUrl": "https://m.example"},
			{"connectorId": "conn_1"},
		} {
			args := map[string]any{"serverLabel": "s", "tunnelId": "tun_1"}
			for k, v := range extra {
				args[k] = v
			}
			m := &openaiResponsesModel{modelID: "gpt-4o"}
			_, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{
				Tools: []Tool{{Type: "provider", ID: "openai.mcp", Args: args}},
			})
			if err == nil {
				t.Errorf("expected error for tunnelId combined with %v", extra)
			}
		}
	})
}

// 20. Shell replay max_output_length only inside action.
func TestResponsesShellReplayMaxOutputLengthLocation(t *testing.T) {
	body, _ := reviewRequestBody(t, "gpt-5", ResponsesGenerateOptions{
		Store: boolPtr(false),
		Messages: []Message{AssistantMessage{Content: []AssistantContent{ToolCallContent{
			ToolCallContentEmbed: ToolCallContentEmbed{
				ToolCallID:       "sc_c1",
				ToolName:         "shell",
				Input:            json.RawMessage(`{"commands":["ls"],"maxOutputLength":2048}`),
				ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": "sh_item_1"}},
			},
			ProviderExecuted: true,
		}}}},
		Tools: []Tool{Shell(ShellArgs{})},
	})
	var shellItem map[string]any
	for _, it := range reviewInputItems(t, body) {
		if it["type"] == "shell_call" {
			shellItem = it
		}
	}
	if shellItem == nil {
		t.Fatal("shell_call item not emitted")
	}
	if _, has := shellItem["max_output_length"]; has {
		t.Errorf("shell_call must not have top-level max_output_length: %#v", shellItem)
	}
	act := shellItem["action"].(map[string]any)
	if act["max_output_length"] != float64(2048) {
		t.Errorf("action.max_output_length = %v, want 2048", act["max_output_length"])
	}
}

// 21. Tool result content file/image data support and dropped warnings.
func TestResponsesToolContentOutputDataFormsAndWarnings(t *testing.T) {
	imgURL, _ := url.Parse("https://img.example/pic.png")
	part := ToolResultContent{
		ToolResultContent: openaicompatible.ToolResultContent{
			ToolCallID: "c_media",
			Output: ToolResultOutput{
				Type: "content",
				Value: []any{
					FileContent{MediaType: "image/png", Data: []byte("png-bytes")},
					map[string]any{"type": "file", "mediaType": "image/png", "data": "aGVsbG8="},
					map[string]any{"type": "file", "mediaType": "image/png", "data": imgURL},
					map[string]any{"type": "input_image", "image_url": "https://img.example/direct.png"},
					map[string]any{"type": "input_file", "file_url": "https://files.example/doc.pdf"},
					map[string]any{"type": "file", "mediaType": "application/pdf", "data": []byte("pdf-bytes")},
				},
			},
		},
		ToolName: "read_media",
	}
	out, warns := convertResponsesToolContentOutput(part, "gpt-5.6")
	if len(out) != 6 {
		t.Fatalf("expected 6 output parts, got %d: %#v warns=%v", len(out), out, warns)
	}
	types := []string{}
	for _, o := range out {
		m := o.(map[string]any)
		types = append(types, m["type"].(string))
	}
	wantTypes := []string{"input_image", "input_image", "input_image", "input_image", "input_file", "input_file"}
	if !reflect.DeepEqual(types, wantTypes) {
		t.Errorf("types = %v, want %v", types, wantTypes)
	}
	p1 := out[1].(map[string]any)
	if p1["image_url"] != "data:image/png;base64,aGVsbG8=" {
		t.Errorf("string base64 image_url = %v", p1["image_url"])
	}
	p2 := out[2].(map[string]any)
	if p2["image_url"] != "https://img.example/pic.png" {
		t.Errorf("*url.URL image_url = %v", p2["image_url"])
	}
	p5 := out[5].(map[string]any)
	if p5["file_data"] != "data:application/octet-stream;base64,cGRmLWJ5dGVz" && !strings.HasPrefix(p5["file_data"].(string), "data:application/pdf;base64,") {
		t.Errorf("pdf []byte file_data = %v", p5["file_data"])
	}
	if len(warns) != 0 {
		t.Errorf("no warnings expected for supported parts: %v", warns)
	}

	// Dropped parts emit warnings while valid siblings are kept.
	partMixed := ToolResultContent{
		ToolResultContent: openaicompatible.ToolResultContent{
			ToolCallID: "c_mix",
			Output: ToolResultOutput{
				Type: "content",
				Value: []any{
					TextContent{Text: "keep me"},
					map[string]any{"type": "unsupported_kind"},
					map[string]any{"type": "input_image"}, // missing image_url -> dropped with warning
				},
			},
		},
		ToolName: "mix",
	}
	outMix, warnsMix := convertResponsesToolContentOutput(partMixed, "gpt-5.6")
	if len(outMix) != 1 || outMix[0].(map[string]any)["text"] != "keep me" {
		t.Errorf("mixed output = %#v, want only kept text part", outMix)
	}
	if len(warnsMix) != 2 {
		t.Errorf("expected 2 warnings for 2 dropped parts, got %d: %v", len(warnsMix), warnsMix)
	}
}

// 22. execution-denied with approvalId skipped.
func TestResponsesExecutionDeniedWithApprovalIDSkipped(t *testing.T) {
	mkDenied := func(withApproval bool) ToolResultContent {
		po := openaicompatible.ProviderMetadata{}
		if withApproval {
			po = openaicompatible.ProviderMetadata{"openai": map[string]any{"approvalId": "appr_123"}}
		}
		return ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID:      "call_prog_1",
				Output:          ToolResultOutput{Type: "execution-denied", Reason: "denied"},
				ProviderOptions: po,
			},
			ToolName: "prog_tool",
		}
	}
	// Pre-pass would reject execution-denied for programmaticCallIDs — approvalId skip avoids that.
	msgs := []Message{
		AssistantMessage{Content: []AssistantContent{ToolCallContent{
			ToolCallContentEmbed: ToolCallContentEmbed{
				ToolCallID: "call_prog_1", ToolName: "prog_tool", Input: json.RawMessage("{}"),
				ProviderOptions: ProviderMetadata{"openai": map[string]any{"caller": map[string]any{"type": "program", "callerId": "p1"}}},
			},
		}}},
		ToolMessage{Content: []ToolContent{mkDenied(true)}},
	}
	m := &openaiResponsesModel{modelID: "gpt-5"}
	body, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{Messages: msgs})
	if err != nil {
		t.Fatalf("execution-denied with approvalId must not error in programmatic pre-pass: %v", err)
	}
	for _, raw := range body["input"].([]any) {
		it := raw.(map[string]any)
		if it["type"] == "function_call_output" && it["call_id"] == "call_prog_1" {
			t.Errorf("execution-denied with approvalId must be skipped in convertResponsesToolMessage: %#v", it)
		}
	}

	// Sanity: without approvalId and non-programmatic, execution-denied still converts.
	msgsPlain := []Message{ToolMessage{Content: []ToolContent{mkDenied(false)}}}
	msgsPlain[0] = ToolMessage{Content: []ToolContent{func() ToolResultContent {
		p := mkDenied(false)
		p.ToolCallID = "call_plain_2"
		return p
	}()}}
	bodyPlain, _, err := m.buildResponsesRequest(ResponsesGenerateOptions{Messages: msgsPlain})
	if err != nil {
		t.Fatal(err)
	}
	items := reviewInputItems(t, bodyPlain)
	if len(items) != 1 || items[0]["type"] != "function_call_output" {
		t.Errorf("ordinary execution-denied without approvalId must still convert: %#v", items)
	}
}

// 24 (buffered). Sources vs citations and part-level annotations preference.
func TestResponsesSourcesAndAnnotationsFallbackBuffered(t *testing.T) {
	t.Run("part-level annotations win over item-level", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-5"}
		out, _, _ := m.parseResponsesOutputs([]any{
			map[string]any{
				"type":        "message",
				"id":          "m1",
				"annotations": []any{map[string]any{"type": "url_citation", "url": "https://item-level.example"}},
				"content": []any{
					map[string]any{
						"type": "output_text", "text": "hello",
						"annotations": []any{map[string]any{"type": "url_citation", "url": "https://part-level.example", "title": "Part"}},
					},
				},
			},
		})
		tc := out[0].(TextContent)
		om := tc.ProviderOptions["openai"].(map[string]any)
		anns := om["annotations"].([]map[string]any)
		if len(anns) != 1 || anns[0]["url"] != "https://part-level.example" {
			t.Errorf("part-level annotations must take precedence: %#v", anns)
		}
		// No retrieval sources -> part-level URL citation also emits fallback SourceContent.
		sawFallback := false
		for _, c := range out {
			if s, ok := c.(SourceContent); ok && s.URL == "https://part-level.example" {
				sawFallback = true
			}
		}
		if !sawFallback {
			t.Errorf("expected fallback SourceContent for part-level citation when retrieval sources absent, got %#v", out)
		}
	})

	t.Run("fallback per category only when category retrieval absent", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-5"}
		out, _, _ := m.parseResponsesOutputs([]any{
			map[string]any{
				"type": "web_search_call", "id": "ws_1", "status": "completed",
				"action": map[string]any{"type": "search", "sources": []any{map[string]any{"type": "url", "url": "https://retrieval.example"}}},
			},
			map[string]any{
				"type": "message", "id": "m1",
				"content": []any{map[string]any{
					"type": "output_text", "text": "answer",
					"annotations": []any{
						map[string]any{"type": "url_citation", "url": "https://url-ann.example"},
						map[string]any{"type": "file_citation", "file_id": "file_doc_1", "filename": "doc.txt"},
					},
				}},
			},
		})
		var urlSources []string
		var docSources []string
		for _, c := range out {
			if s, ok := c.(SourceContent); ok {
				if s.SourceType == "url" {
					urlSources = append(urlSources, s.URL)
				} else {
					docSources = append(docSources, s.ID)
				}
			}
		}
		if !reflect.DeepEqual(urlSources, []string{"https://retrieval.example"}) {
			t.Errorf("url sources should only be retrieval sources, got %v", urlSources)
		}
		if !reflect.DeepEqual(docSources, []string{"file_doc_1"}) {
			t.Errorf("document fallback source should be emitted when file_search retrieval absent, got %v", docSources)
		}
	})
}

// 25. StructuredOutputText gating.
func TestResponsesStructuredOutputTextOnlyForJSONWithFinalAnswer(t *testing.T) {
	respBody := `{"id":"r","status":"completed","output":[
		{"type":"message","phase":"commentary","content":[{"type":"output_text","text":"thinking"}]},
		{"type":"message","phase":"final_answer","content":[{"type":"output_text","text":"{\"answer\":42}"}]}
	]}`

	t.Run("plain request omits StructuredOutputText even with final_answer", func(t *testing.T) {
		resPlain, _ := parity59Generate(t, "gpt-5", ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		}, respBody)
		if resPlain.StructuredOutputText != "" {
			t.Errorf("StructuredOutputText = %q, want empty when JSON not requested", resPlain.StructuredOutputText)
		}
	})

	t.Run("StructuredOutput option and ResponseFormat json populate final answer", func(t *testing.T) {
		resSO, _ := parity59Generate(t, "gpt-5", ResponsesGenerateOptions{
			Messages:         []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			StructuredOutput: &StructuredOutput{Schema: map[string]any{"type": "object"}},
		}, respBody)
		if resSO.StructuredOutputText != `{"answer":42}` {
			t.Errorf("StructuredOutput StructuredOutputText = %q", resSO.StructuredOutputText)
		}
		resRF, _ := parity59Generate(t, "gpt-5", ResponsesGenerateOptions{
			Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ResponseFormat: &ResponseFormat{Type: "json"},
		}, respBody)
		if resRF.StructuredOutputText != `{"answer":42}` {
			t.Errorf("ResponseFormat json StructuredOutputText = %q", resRF.StructuredOutputText)
		}
	})
}

// 26. Tool/options wire keys: contextManagement, strictJsonSchema, textFormat, deferLoading:false, outputSchema.
func TestResponsesOptionsAndFunctionToolWireKeys(t *testing.T) {
	t.Run("contextManagement compactThreshold -> compact_threshold", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-6-sol", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"contextManagement": []map[string]any{
					{"type": "compaction", "compactThreshold": 12345},
				},
			}},
		})
		cm := body["context_management"].([]any)
		if len(cm) != 1 {
			t.Fatalf("context_management = %v", body["context_management"])
		}
		entry := cm[0].(map[string]any)
		if entry["compact_threshold"] != float64(12345) {
			t.Errorf("compact_threshold = %v, want 12345", entry["compact_threshold"])
		}
		if _, has := entry["compactThreshold"]; has {
			t.Errorf("compactThreshold must be renamed: %#v", entry)
		}
	})

	t.Run("strictJsonSchema honored", func(t *testing.T) {
		bodyFalse, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ResponseFormat:  &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{"strictJsonSchema": false}},
		})
		format := bodyFalse["text"].(map[string]any)["format"].(map[string]any)
		if format["strict"] != false {
			t.Errorf("strict = %v, want false", format["strict"])
		}
		bodyDefault, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
		})
		formatDef := bodyDefault["text"].(map[string]any)["format"].(map[string]any)
		if formatDef["strict"] != true {
			t.Errorf("default strict = %v, want true", formatDef["strict"])
		}
		// strictJsonSchema also applies to StructuredOutput.
		bodySO, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			StructuredOutput: &StructuredOutput{Schema: map[string]any{"type": "object"}},
			ProviderOptions:  ProviderOptions{"openai": map[string]any{"strictJsonSchema": false}},
		})
		if bodySO["text"].(map[string]any)["format"].(map[string]any)["strict"] != false {
			t.Errorf("StructuredOutput strict must honor strictJsonSchema=false: %#v", bodySO["text"])
		}
	})

	t.Run("request-level textFormat honored over ResponseFormat", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ResponseFormat: &ResponseFormat{Type: "json", Name: "Ignored"},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"textFormat": map[string]any{"type": "text"},
			}},
		})
		format := body["text"].(map[string]any)["format"].(map[string]any)
		if format["type"] != "text" {
			t.Errorf("textFormat text override = %#v", format)
		}

		bodySchema, warns := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"textFormat": map[string]any{
					"type": "json_schema", "name": "MySchema", "strict": false,
					"schema": map[string]any{"type": "object", "properties": map[string]any{"p": map[string]any{"propertyNames": map[string]any{"type": "string"}}}},
				},
			}},
		})
		fs := bodySchema["text"].(map[string]any)["format"].(map[string]any)
		if fs["name"] != "MySchema" || fs["strict"] != false || fs["type"] != "json_schema" {
			t.Errorf("textFormat json_schema = %#v", fs)
		}
		if len(warns) == 0 {
			t.Errorf("expected schema normalization warning from textFormat schema")
		}
	})

	t.Run("deferLoading false and outputSchema on function tools", func(t *testing.T) {
		body, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{{
				Type: "function", Name: "fn_opts", InputSchema: map[string]any{"type": "object"},
				ProviderOptions: map[string]any{"openai": map[string]any{
					"deferLoading": true,
				}},
			}},
		})
		// deferLoading:true case and explicit false case.
		if body["tools"].([]any)[0].(map[string]any)["defer_loading"] != true {
			t.Errorf("deferLoading:true should emit true")
		}
		bodyF, _ := reviewRequestBody(t, "gpt-4o", ResponsesGenerateOptions{
			Tools: []Tool{{
				Type: "function", Name: "fn_opts", InputSchema: map[string]any{"type": "object"},
				ProviderOptions: map[string]any{"openai": map[string]any{
					"deferLoading": false,
					"outputSchema": map[string]any{
						"type": "object", "propertyNames": map[string]any{"type": "string"},
					},
				}},
			}},
		})
		tool := bodyF["tools"].([]any)[0].(map[string]any)
		dl, has := tool["defer_loading"].(bool)
		if !has || dl != false {
			t.Errorf("deferLoading:false must be emitted as defer_loading:false, got %#v", tool["defer_loading"])
		}
		osMap, ok := tool["output_schema"].(map[string]any)
		if !ok || osMap["type"] != "object" {
			t.Fatalf("output_schema missing: %#v", tool)
		}
		if _, has := osMap["propertyNames"]; has {
			t.Errorf("output_schema must be normalized via normalizeOpenAIJSONSchema: %#v", osMap)
		}
	})
}

// 28. Usage breakdown, buffered error -> *APICallError, response headers copied.
func TestResponsesUsageErrorAndHeaders(t *testing.T) {
	t.Run("usage breakdown NoCache Text and default CacheRead 0", func(t *testing.T) {
		m := &openaiResponsesModel{modelID: "gpt-5"}
		body := `{"id":"r","model":"gpt-5","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{
			"input_tokens":100,"output_tokens":40,"total_tokens":140,
			"input_tokens_details":{"cached_tokens":20,"cache_write_tokens":10},
			"output_tokens_details":{"reasoning_tokens":15}
		}}`
		res, err := m.parseResponsesResponse([]byte(body), nil)
		if err != nil {
			t.Fatal(err)
		}
		u := res.Usage
		if u.InputTokens.Total == nil || *u.InputTokens.Total != 100 ||
			u.InputTokens.NoCache == nil || *u.InputTokens.NoCache != 70 ||
			u.InputTokens.CacheRead == nil || *u.InputTokens.CacheRead != 20 ||
			u.InputTokens.CacheWrite == nil || *u.InputTokens.CacheWrite != 10 {
			t.Errorf("input usage = %+v", u.InputTokens)
		}
		if u.OutputTokens.Total == nil || *u.OutputTokens.Total != 40 ||
			u.OutputTokens.Text == nil || *u.OutputTokens.Text != 25 ||
			u.OutputTokens.Reasoning == nil || *u.OutputTokens.Reasoning != 15 {
			t.Errorf("output usage = %+v", u.OutputTokens)
		}

		// No details -> CacheRead defaults to 0 and NoCache = input, Text = output.
		body2 := `{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":10,"output_tokens":6}}`
		res2, err := m.parseResponsesResponse([]byte(body2), nil)
		if err != nil {
			t.Fatal(err)
		}
		if res2.Usage.InputTokens.CacheRead == nil || *res2.Usage.InputTokens.CacheRead != 0 {
			t.Errorf("default CacheRead must be 0 pointer: %+v", res2.Usage.InputTokens.CacheRead)
		}
		if res2.Usage.InputTokens.NoCache == nil || *res2.Usage.InputTokens.NoCache != 10 {
			t.Errorf("default NoCache = %v, want 10", res2.Usage.InputTokens.NoCache)
		}
		if res2.Usage.OutputTokens.Text == nil || *res2.Usage.OutputTokens.Text != 6 {
			t.Errorf("default Text = %v, want 6", res2.Usage.OutputTokens.Text)
		}
	})

	t.Run("buffered raw error returns *APICallError and headers copied", func(t *testing.T) {
		errBody := `{"id":"r_err","status":"failed","error":{"message":"schema is invalid","type":"invalid_request_error","code":"invalid_json_schema"},"output":[]}`
		httpResp := response(200, errBody)
		httpResp.Header.Set("x-request-id", "req_err_123")
		f := &recordingFetcher{responses: []*http.Response{httpResp}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		_, err := p.Responses("gpt-5").DoGenerate(context.Background(), ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		})
		if err == nil {
			t.Fatal("expected error for response with error field")
		}
		var apiErr *APICallError
		if !errors.As(err, &apiErr) {
			t.Fatalf("expected *APICallError, got %T: %v", err, err)
		}
		if apiErr.Message != "schema is invalid" || apiErr.Type != "invalid_request_error" || apiErr.Status != 400 {
			t.Errorf("APICallError fields = %+v", apiErr)
		}

		// Success response copies resp.Headers into result.Response.Headers.
		okBody := `{"id":"r_ok","created_at":1,"model":"gpt-5","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1}}`
		okHTTP := response(200, okBody)
		okHTTP.Header.Set("x-custom-header", "header-value-42")
		f2 := &recordingFetcher{responses: []*http.Response{okHTTP}}
		p2 := newOpenAIForTest(f2, "https://example.test/v1")
		resOK, err := p2.Responses("gpt-5").DoGenerate(context.Background(), ResponsesGenerateOptions{
			Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if resOK.Response.Headers == nil || resOK.Response.Headers.Get("x-custom-header") != "header-value-42" {
			t.Errorf("Response.Headers = %v, want x-custom-header copied", resOK.Response.Headers)
		}
	})
}
