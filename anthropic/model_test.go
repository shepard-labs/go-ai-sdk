package anthropic

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

type spoofPreSendError struct{ cause error }

func (e spoofPreSendError) Error() string { return e.cause.Error() }
func (e spoofPreSendError) Unwrap() error { return e.cause }
func (e spoofPreSendError) As(target any) bool {
	marked, ok := target.(**preSendTransportError)
	if ok {
		*marked = &preSendTransportError{cause: e.cause}
	}
	return ok
}

func TestPreSendMarkerCannotBeSpoofedByAs(t *testing.T) {
	if isPreSendTransportError(spoofPreSendError{cause: errors.New("spoof")}) {
		t.Fatal("spoofed As method was accepted as package marker")
	}
	if !isPreSendTransportError(fmt.Errorf("outer: %w", NewPreSendTransportError(errors.New("dial")))) {
		t.Fatal("real marker was not found through ordinary wrapping")
	}
}

type tracedRoundTripper struct {
	wrote bool
	err   error
}

func (t tracedRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	if t.wrote {
		if trace := httptrace.ContextClientTrace(req.Context()); trace != nil && trace.WroteRequest != nil {
			trace.WroteRequest(httptrace.WroteRequestInfo{})
		}
	}
	return nil, t.err
}

func TestPreSendMarkingTransportBoundary(t *testing.T) {
	tests := []struct {
		name  string
		wrote bool
		err   error
		want  bool
	}{
		{name: "dns before write", err: &net.DNSError{Err: "no such host", Name: "example.test"}, want: true},
		{name: "dial refusal before write", err: &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}, want: true},
		{name: "tls handshake before write", err: tls.RecordHeaderError{}, want: true},
		{name: "reset after write", wrote: true, err: syscall.ECONNRESET},
		{name: "eof after write", wrote: true, err: io.EOF},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, err := http.NewRequest(http.MethodPost, "https://example.test", nil)
			if err != nil {
				t.Fatal(err)
			}
			_, gotErr := (preSendMarkingTransport{base: tracedRoundTripper{wrote: tt.wrote, err: tt.err}}).RoundTrip(req)
			if got := isPreSendTransportError(gotErr); got != tt.want {
				t.Fatalf("isPreSendTransportError() = %v, want %v; err = %v", got, tt.want, gotErr)
			}
		})
	}
}

func TestDefaultHTTPClientDoesNotFollowRedirect(t *testing.T) {
	var redirectRequests atomic.Int32
	redirectTarget := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirectRequests.Add(1)
		if got := r.Header.Get("x-api-key"); got != "" {
			t.Errorf("redirect target received x-api-key %q", got)
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer redirectTarget.Close()

	var initialRequests atomic.Int32
	initialServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		initialRequests.Add(1)
		w.Header().Set("Location", redirectTarget.URL)
		w.WriteHeader(http.StatusTemporaryRedirect)
	}))
	defer initialServer.Close()

	req, err := http.NewRequest(http.MethodPost, initialServer.URL, strings.NewReader(`{"message":"hello"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("x-api-key", "secret")
	resp, err := defaultHTTPClient().Do(req)
	if err != nil {
		t.Fatalf("Do returned transport error for redirect response: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusTemporaryRedirect {
		t.Fatalf("status = %d, want %d", resp.StatusCode, http.StatusTemporaryRedirect)
	}
	if got := initialRequests.Load(); got != 1 {
		t.Fatalf("initial requests = %d, want 1", got)
	}
	if got := redirectRequests.Load(); got != 0 {
		t.Fatalf("redirect target requests = %d, want 0", got)
	}
}

// Expected declarations are copied from @ai-sdk/anthropic@3.0.115
// src/anthropic-prepare-tools.ts:140-366 and checked against 4.0.46:137-365.
func TestProviderToolsUseAuthoritativeWireDeclarations(t *testing.T) {
	one, tokens, width, height, display := 1, 2048, 800, 600, 0
	zoom := false
	citations := &CitationsConfig{Enabled: true}
	location := &UserLocation{Type: "approximate", City: "San Francisco", Region: "California", Country: "US", Timezone: "America/Los_Angeles"}
	tests := []struct {
		tool Tool
		want string
	}{
		{Tool{ID: "anthropic.bash_20241022"}, `{"name":"bash","type":"bash_20241022"}`},
		{Tool{ID: "anthropic.bash_20250124"}, `{"name":"bash","type":"bash_20250124"}`},
		{Tool{ID: "anthropic.code_execution_20250522"}, `{"name":"code_execution","type":"code_execution_20250522"}`},
		{Tool{ID: "anthropic.code_execution_20250825"}, `{"name":"code_execution","type":"code_execution_20250825"}`},
		{Tool{ID: "anthropic.code_execution_20260120"}, `{"name":"code_execution","type":"code_execution_20260120"}`},
		{Tool{ID: "anthropic.computer_20251124", DisplayWidthPx: &width, DisplayHeightPx: &height, DisplayNumber: &display, EnableZoom: &zoom}, `{"name":"computer","type":"computer_20251124","display_width_px":800,"display_height_px":600,"display_number":0,"enable_zoom":false}`},
		{Tool{ID: "anthropic.text_editor_20250728", MaxCharacters: &one}, `{"name":"str_replace_based_edit_tool","type":"text_editor_20250728","max_characters":1}`},
		{Tool{ID: "anthropic.memory_20250818"}, `{"name":"memory","type":"memory_20250818"}`},
		{Tool{ID: "anthropic.web_fetch_20250910", MaxUses: &one, AllowedDomains: []string{"allowed.example"}, BlockedDomains: []string{"blocked.example"}, Citations: citations, MaxContentTokens: &tokens}, `{"name":"web_fetch","type":"web_fetch_20250910","max_uses":1,"allowed_domains":["allowed.example"],"blocked_domains":["blocked.example"],"citations":{"enabled":true},"max_content_tokens":2048}`},
		{Tool{ID: "anthropic.web_fetch_20260209", MaxUses: &one, AllowedDomains: []string{"allowed.example"}, BlockedDomains: []string{"blocked.example"}, Citations: citations, MaxContentTokens: &tokens}, `{"name":"web_fetch","type":"web_fetch_20260209","max_uses":1,"allowed_domains":["allowed.example"],"blocked_domains":["blocked.example"],"citations":{"enabled":true},"max_content_tokens":2048}`},
		{Tool{ID: "anthropic.web_search_20250305", MaxUses: &one, AllowedDomains: []string{"allowed.example"}, BlockedDomains: []string{"blocked.example"}, UserLocation: location}, `{"name":"web_search","type":"web_search_20250305","max_uses":1,"allowed_domains":["allowed.example"],"blocked_domains":["blocked.example"],"user_location":{"type":"approximate","city":"San Francisco","region":"California","country":"US","timezone":"America/Los_Angeles"}}`},
		{Tool{ID: "anthropic.web_search_20260209", MaxUses: &one, AllowedDomains: []string{"allowed.example"}, BlockedDomains: []string{"blocked.example"}, UserLocation: location}, `{"name":"web_search","type":"web_search_20260209","max_uses":1,"allowed_domains":["allowed.example"],"blocked_domains":["blocked.example"],"user_location":{"type":"approximate","city":"San Francisco","region":"California","country":"US","timezone":"America/Los_Angeles"}}`},
		{Tool{ID: "anthropic.tool_search_regex_20251119"}, `{"name":"tool_search_tool_regex","type":"tool_search_tool_regex_20251119"}`},
		{Tool{ID: "anthropic.tool_search_bm25_20251119"}, `{"name":"tool_search_tool_bm25","type":"tool_search_tool_bm25_20251119"}`},
		{Tool{ID: "anthropic.advisor_20260301", Name: "sdk-name", Description: "sdk description", InputSchema: "sdk input", ArgsSchema: "sdk args", OutputSchema: "sdk output", Dynamic: true, ProviderExecuted: true, AdvisorModel: "claude-opus-4-8", AdvisorMaxUses: &one, AdvisorCaching: &CachingConfig{true}}, `{"name":"advisor","type":"advisor_20260301","max_uses":1,"model":"claude-opus-4-8","caching":{"type":"ephemeral","ttl":"5m"}}`},
	}
	for _, tt := range tests {
		wire, replaySafe, err := toolsToWire([]Tool{tt.tool})
		if err != nil {
			t.Fatalf("%s: %v", tt.tool.ID, err)
		}
		if replaySafe {
			t.Fatalf("%s marked replay safe", tt.tool.ID)
		}
		got, err := json.Marshal(wire[0])
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != tt.want {
			t.Fatalf("%s = %s, want %s", tt.tool.ID, got, tt.want)
		}
	}
}

func TestOrdinaryClientToolExactWireDeclaration(t *testing.T) {
	trueValue := true
	tool := Tool{ID: "sdk-only", Name: "lookup", Description: "Look up a record", InputSchema: map[string]any{"type": "object"}, ArgsSchema: "sdk args", OutputSchema: "sdk output", CacheControl: &CacheControl{Type: "ephemeral", TTL: "5m"}, EagerInputStreaming: &trueValue, Strict: &trueValue, DeferLoading: &trueValue, AllowedCallers: []ToolCallCaller{"direct"}, InputExamples: []any{map[string]any{"id": "123"}}, Dynamic: true, ProviderExecuted: true}
	tool.ID = ""
	wire, replaySafe, err := toolsToWire([]Tool{tool})
	if err != nil || !replaySafe {
		t.Fatalf("wire conversion: replaySafe=%v err=%v", replaySafe, err)
	}
	got, err := json.Marshal(wire[0])
	if err != nil {
		t.Fatal(err)
	}
	want := `{"name":"lookup","description":"Look up a record","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral","ttl":"5m"},"eager_input_streaming":true,"strict":true,"defer_loading":true,"allowed_callers":["direct"],"input_examples":[{"id":"123"}]}`
	if string(got) != want {
		t.Fatalf("tool = %s, want %s", got, want)
	}
}

func TestToolWireConstructionFailsClosedBeforeTransport(t *testing.T) {
	var attempts atomic.Int32
	model := CreateAnthropic(ProviderSettings{Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { attempts.Add(1); return nil, errors.New("unexpected") }}}).Model("claude-3-haiku").(*anthropicLanguageModel)
	zero := 0
	for index, tool := range []Tool{{ID: "anthropic.unknown"}, {ID: "anthropic.computer_20251124"}, {ID: "anthropic.web_fetch_20260209", MaxUses: &zero}} {
		_, err := model.DoGenerate(context.Background(), GenerateOptions{Tools: []Tool{tool}})
		var constructionErr *RequestConstructionError
		if !errors.As(err, &constructionErr) {
			t.Fatalf("error = %T %v", err, err)
		}
		if constructionErr.ToolIndex != 0 || constructionErr.ToolID != tool.ID || constructionErr.Message == "" {
			t.Fatalf("tool %d error = %#v", index, constructionErr)
		}
	}
	if attempts.Load() != 0 {
		t.Fatalf("transport attempts = %d", attempts.Load())
	}
}

func TestToolRequestsRetrySafety(t *testing.T) {
	for _, tt := range []struct {
		name         string
		modelOptions ModelOptions
		tools        []Tool
		wantAttempts int32
	}{
		{"provider tool", ModelOptions{}, []Tool{{ID: "anthropic.code_execution_20250522"}}, 1},
		{"server tool", ModelOptions{}, []Tool{{ID: "anthropic.web_search_20260209"}}, 1},
		{"MCP toolset", ModelOptions{MCPServers: []MCPServer{{Name: "server"}}}, nil, 1},
		{"ordinary client tool", ModelOptions{}, []Tool{{Name: "lookup"}}, 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var attempts atomic.Int32
			model := CreateAnthropic(ProviderSettings{Retry: &RetryOptions{MaxRetries: 2, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond}, Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				attempts.Add(1)
				return jsonResponse(500, `{"error":{"type":"api_error","message":"failed"}}`), nil
			}}}).Model("claude-3-haiku", tt.modelOptions)
			_, err := model.DoGenerate(context.Background(), GenerateOptions{Tools: tt.tools})
			if err == nil {
				t.Fatal("DoGenerate error = nil")
			}
			if attempts.Load() != tt.wantAttempts {
				t.Fatalf("attempts = %d, want %d", attempts.Load(), tt.wantAttempts)
			}
		})
	}
}

func TestPromptConvertTextOnly(t *testing.T) {
	system, messages := convertPrompt([]Message{
		SystemMessage{Content: "system"},
		UserMessage{Content: []UserContent{TextContent{Text: "hello"}}},
	})
	if len(system) != 1 || system[0].Text != "system" {
		t.Fatalf("system = %#v", system)
	}
	if len(messages) != 1 || messages[0].Role != "user" || messages[0].Content[0].Text != "hello" {
		t.Fatalf("messages = %#v", messages)
	}
}

func TestPromptConvertWithImages(t *testing.T) {
	_, messages := convertPrompt([]Message{UserMessage{Content: []UserContent{ImageContent{Source: ImageSource{MediaType: "image/png", Data: "abc"}}}}})
	block := messages[0].Content[0]
	if block.Type != "image" || block.Source.Type != "base64" || block.Source.MediaType != "image/png" || block.Source.Data != "abc" {
		t.Fatalf("image block = %#v", block)
	}
}

func TestPromptConvertWithDocuments(t *testing.T) {
	_, messages := convertPrompt([]Message{UserMessage{Content: []UserContent{DocumentContent{Source: DocumentSource{MediaType: "application/pdf", Data: "abc"}}}}})
	block := messages[0].Content[0]
	if block.Type != "document" || block.Source.Type != "base64" || block.Source.MediaType != "application/pdf" || block.Source.Data != "abc" {
		t.Fatalf("document block = %#v", block)
	}
}

func TestPromptConvertWithAssistantContent(t *testing.T) {
	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{
		TextContent{Text: "answer"},
		ThinkingContent{Thinking: "think", Signature: "sig"},
		RedactedThinkingContent{Data: "redacted"},
		CompactionContent{Text: "compact"},
	}}})
	blocks := messages[0].Content
	if blocks[0].Type != "text" || blocks[0].Text != "answer" {
		t.Fatalf("text block = %#v", blocks[0])
	}
	if blocks[1].Type != "thinking" || blocks[1].Thinking != "think" || blocks[1].Signature != "sig" {
		t.Fatalf("thinking block = %#v", blocks[1])
	}
	if blocks[2].Type != "redacted_thinking" || blocks[2].Data != "redacted" {
		t.Fatalf("redacted block = %#v", blocks[2])
	}
	if blocks[3].Type != "compaction" || blocks[3].Text != "compact" {
		t.Fatalf("compaction block = %#v", blocks[3])
	}
}

func TestBuildRequest(t *testing.T) {
	temp := 0.5
	topK := 3
	topP := 0.8
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{
		Messages:      []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}},
		MaxTokens:     100,
		Temperature:   &temp,
		TopK:          &topK,
		TopP:          &topP,
		StopSequences: []string{"stop"},
	}, false)
	if req.Model != "claude-3-haiku-20240307" || req.MaxTokens != 100 || req.Stream {
		t.Fatalf("request = %#v", req)
	}
	if *req.Temperature != 0.5 || *req.TopK != 3 || req.TopP != nil || req.StopSequences[0] != "stop" {
		t.Fatalf("request params = %#v", req)
	}
	if len(warnings) != 1 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestBuildRequestWithModelOptions(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-6", ModelOptions{
		Metadata:     &Metadata{UserID: "user"},
		Speed:        "fast",
		InferenceGeo: "us",
		Container:    &Container{ID: "container"},
		MCPServers:   []MCPServer{{Name: "mcp"}},
	}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{}, false)
	if req.Metadata.UserID != "user" || req.Speed != "fast" || req.InferenceGeo != "us" || req.Container.ID != "container" || req.MCPServers[0].Name != "mcp" {
		t.Fatalf("request = %#v", req)
	}
}

func TestBuildRequestWithToolsAndToolChoice(t *testing.T) {
	deferLoading := true
	eager := true
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{
		Tools:       []Tool{{Name: "weather", Description: "Get weather", InputSchema: map[string]any{"type": "object"}}},
		ToolOptions: ToolOptions{DeferLoading: &deferLoading, EagerInputStreaming: &eager, AllowedCallers: []ToolCallCaller{"code"}},
		ToolChoice:  &ToolChoice{Type: "required", Name: "weather", DisableParallelToolUse: true},
	}, false)
	if len(req.Tools) != 1 || req.Tools[0].Name != "weather" || req.Tools[0].DeferLoading == nil || req.Tools[0].AllowedCallers[0] != "code" {
		t.Fatalf("tools = %#v", req.Tools)
	}
	if req.ToolChoice.Type != "tool" || req.ToolChoice.Name != "weather" || !req.ToolChoice.DisableParallelToolUse || !req.DisableParallelToolUse {
		t.Fatalf("request = %#v", req)
	}
}

func TestBuildRequestWithProviderToolsAndModelOptions(t *testing.T) {
	budget := 100
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{SendReasoning: true, DisableParallelToolUse: true, Effort: "xhigh", TaskBudget: &budget}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{Tools: []Tool{{ID: "anthropic.code_execution_20250522", Name: "code_execution_20250522", Type: "anthropic.code_execution_20250522", ProviderExecuted: true}}}, false)
	if len(req.Tools) != 1 || req.Tools[0].ID != "anthropic.code_execution_20250522" || req.ToolChoice.Type != "auto" || !req.ToolChoice.DisableParallelToolUse || !req.DisableParallelToolUse || req.OutputConfig.Effort != "xhigh" || req.OutputConfig.TaskBudget.Total != 100 {
		t.Fatalf("request = %#v", req)
	}
}

func TestBuildRequestWithStructuredOutputUsesOutputConfigJSONSchema(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{StructuredOutput: &StructuredOutput{
		Name:   "summary",
		Schema: map[string]any{"type": "object", "properties": map[string]any{"title": map[string]any{"type": "string"}}},
	}}, false)
	if req.OutputConfig == nil || req.OutputConfig.Format == nil || req.OutputConfig.Format.Type != "json_schema" {
		t.Fatalf("output_config = %#v", req.OutputConfig)
	}
	if len(req.Tools) != 0 || req.ToolChoice != nil {
		t.Fatalf("request = %#v", req)
	}
}

func TestOutputConfigEffortWireSerialization(t *testing.T) {
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"title": map[string]any{"type": "string"}},
	}
	budget := 4096

	marshalOutputConfig := func(t *testing.T, req apiMessagesRequest) (map[string]json.RawMessage, bool) {
		t.Helper()
		body, err := json.Marshal(req)
		if err != nil {
			t.Fatalf("marshal request: %v", err)
		}
		var wire map[string]json.RawMessage
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatalf("unmarshal request: %v", err)
		}
		raw, ok := wire["output_config"]
		if !ok {
			return nil, false
		}
		var outputConfig map[string]json.RawMessage
		if err := json.Unmarshal(raw, &outputConfig); err != nil {
			t.Fatalf("unmarshal output_config: %v", err)
		}
		return outputConfig, true
	}

	assertEffort := func(t *testing.T, outputConfig map[string]json.RawMessage, want string) {
		t.Helper()
		raw, ok := outputConfig["effort"]
		if want == "" {
			if ok {
				t.Fatalf("output_config has effort key = %s, want omitted", raw)
			}
			return
		}
		if !ok {
			t.Fatalf("output_config missing effort key, want %q", want)
		}
		var got string
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatalf("unmarshal effort: %v", err)
		}
		if got != want {
			t.Fatalf("output_config.effort = %q, want %q", got, want)
		}
	}

	plainOpts := GenerateOptions{
		MaxTokens: 1024,
		Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	}

	t.Run("plain request with default ModelOptions omits output_config", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, _ := model.buildRequest(plainOpts, false)
		if _, ok := marshalOutputConfig(t, req); ok {
			t.Fatalf("plain request marshalled output_config, want omitted")
		}
	})

	t.Run("plain request with explicit empty ModelOptions omits output_config", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{}).(*anthropicLanguageModel)
		req, _ := model.buildRequest(plainOpts, false)
		if _, ok := marshalOutputConfig(t, req); ok {
			t.Fatalf("plain request marshalled output_config, want omitted")
		}
	})

	for _, effort := range []string{"medium", "high"} {
		t.Run("explicit effort "+effort+" is emitted", func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{Effort: effort}).(*anthropicLanguageModel)
			req, _ := model.buildRequest(plainOpts, false)
			outputConfig, ok := marshalOutputConfig(t, req)
			if !ok {
				t.Fatalf("expected output_config for explicit effort %q", effort)
			}
			assertEffort(t, outputConfig, effort)
		})
	}

	t.Run("reasoning xhigh derives effort on wire", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningXHigh}}, false)
		outputConfig, ok := marshalOutputConfig(t, req)
		if !ok {
			t.Fatal("expected output_config for Reasoning xhigh on xhigh-capable model")
		}
		assertEffort(t, outputConfig, "xhigh")
	})

	t.Run("task budget without effort omits effort key", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{TaskBudget: &budget}).(*anthropicLanguageModel)
		req, _ := model.buildRequest(plainOpts, false)
		outputConfig, ok := marshalOutputConfig(t, req)
		if !ok {
			t.Fatal("expected output_config for TaskBudget")
		}
		assertEffort(t, outputConfig, "")
		rawBudget, ok := outputConfig["task_budget"]
		if !ok {
			t.Fatal("output_config missing task_budget key")
		}
		var taskBudget TokenTaskBudget
		if err := json.Unmarshal(rawBudget, &taskBudget); err != nil {
			t.Fatalf("unmarshal task_budget: %v", err)
		}
		if taskBudget.Type != "tokens" || taskBudget.Total != budget {
			t.Fatalf("task_budget = %#v, want type tokens total %d", taskBudget, budget)
		}
	})

	for _, tc := range []struct {
		name   string
		effort string
	}{
		{name: "structured output without effort omits effort key"},
		{name: "structured output with explicit effort emits effort", effort: "low"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6", ModelOptions{Effort: tc.effort}).(*anthropicLanguageModel)
			req, _ := model.buildRequest(GenerateOptions{
				StructuredOutput: &StructuredOutput{Name: "summary", Schema: schema},
			}, false)
			outputConfig, ok := marshalOutputConfig(t, req)
			if !ok {
				t.Fatal("expected output_config for structured output")
			}
			assertEffort(t, outputConfig, tc.effort)
			rawFormat, ok := outputConfig["format"]
			if !ok {
				t.Fatal("output_config missing format key")
			}
			var format ResponseFormat
			if err := json.Unmarshal(rawFormat, &format); err != nil {
				t.Fatalf("unmarshal format: %v", err)
			}
			if format.Type != "json_schema" {
				t.Fatalf("format.Type = %q, want json_schema", format.Type)
			}
		})
	}
}

func TestBetaHeadersProviderTools(t *testing.T) {
	p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	headers := mustHeadersForOptions(t, p, ModelOptions{RequestTools: []Tool{{ID: "anthropic.code_execution_20250522"}, {ID: "anthropic.web_fetch_20260209"}}})
	values := headers.Values("anthropic-beta")
	if len(values) != 2 || values[0] != "code-execution-2025-05-22" || values[1] != "code-execution-web-tools-2026-02-09" {
		t.Fatalf("headers = %#v", values)
	}
}

func TestPromptConvertToolResultsAndAssistantToolCalls(t *testing.T) {
	_, userMessages := convertPrompt([]Message{UserMessage{Content: []UserContent{ToolResultContent{ToolCallID: "call", IsError: true, Result: []ToolResultPart{ToolResultText{Text: "ok"}, ToolResultReference{ID: "ref"}}}}}})
	result := userMessages[0].Content[0]
	if result.Type != "tool_result" || result.ToolUseID != "call" || !result.IsError {
		t.Fatalf("tool result = %#v", result)
	}

	_, assistantMessages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{
		ToolCallContent{ToolCallID: "call", ToolName: "weather", Input: json.RawMessage(`{"city":"SF"}`)},
		ServerToolUseContent{ID: "server", Name: "web_search", Input: json.RawMessage(`{"query":"x"}`)},
		MCPToolUseContent{ID: "mcp", Name: "tool", ServerName: "server", Input: json.RawMessage(`{"a":1}`)},
	}}})
	blocks := assistantMessages[0].Content
	if blocks[0].Type != "server_tool_use" || blocks[1].Type != "mcp_tool_use" || blocks[1].ServerName != "server" || blocks[2].Type != "tool_use" || blocks[2].Name != "weather" {
		t.Fatalf("blocks = %#v", blocks)
	}
}

func TestTemperatureClamping(t *testing.T) {
	high := 2.0
	low := -1.0
	got, warnings := normalizeTemperature(&high)
	if *got != 1.0 || len(warnings) != 1 {
		t.Fatalf("high = %v %#v", *got, warnings)
	}
	got, warnings = normalizeTemperature(&low)
	if *got != 0 || len(warnings) != 1 {
		t.Fatalf("low = %v %#v", *got, warnings)
	}
}

func TestUnsupportedParameterWarnings(t *testing.T) {
	value := 1.0
	seed := 1
	warnings := unsupportedWarnings(GenerateOptions{FrequencyPenalty: &value, PresencePenalty: &value, Seed: &seed, TopP: &value, Temperature: &value}, ModelCapabilities{})
	if len(warnings) != 3 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestBuildRequestOmitsTopPWhenTemperatureSet(t *testing.T) {
	temperature := 0.2
	topP := 0.9
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{Temperature: &temperature, TopP: &topP}, false)
	if req.Temperature == nil || *req.Temperature != temperature || req.TopP != nil {
		t.Fatalf("request = %#v", req)
	}
	if len(warnings) != 1 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestBuildRequestOmitsSamplingForModelsThatRejectIt(t *testing.T) {
	temperature := 0.2
	topP := 0.9
	topK := 40
	model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-8").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{Temperature: &temperature, TopP: &topP, TopK: &topK}, false)
	if req.Temperature != nil || req.TopP != nil || req.TopK != nil {
		t.Fatalf("request = %#v", req)
	}
	if len(warnings) != 3 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestUsageConversionWithCacheAndIterations(t *testing.T) {
	usage := UsageFromResponseUsage(ResponseUsage{InputTokens: 10, OutputTokens: 5, CacheCreationInputTokens: 3, CacheReadInputTokens: 2, Iterations: []UsageIteration{{InputTokens: 1, OutputTokens: 1}}})
	if usage.InputTokens.Total != 10 || usage.InputTokens.CacheWrite != 3 || usage.InputTokens.CacheRead != 2 || usage.OutputTokens.Total != 5 || usage.TotalTokens != 15 || len(usage.Iterations) != 1 {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestDoGenerateTextOnly(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
		if req.URL.Path != "/messages" {
			t.Fatalf("path = %q", req.URL.Path)
		}
		if req.Header.Get("x-api-key") != "key" || req.Header.Get("anthropic-version") == "" {
			t.Fatalf("headers = %#v", req.Header)
		}
		body, _ := io.ReadAll(req.Body)
		var decoded apiMessagesRequest
		if err := json.Unmarshal(body, &decoded); err != nil {
			t.Fatal(err)
		}
		if decoded.Messages[0].Content[0].Text != "hello" {
			t.Fatalf("body = %s", body)
		}
		return jsonResponse(200, `{"id":"msg_1","model":"claude-3-haiku-20240307","role":"assistant","content":[{"type":"text","text":"answer"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":3}}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}, MaxTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content[0].(TextContent).Text != "answer" || result.FinishReason != FinishReasonStop || result.Usage.InputTokens.Total != 2 || result.Usage.OutputTokens.Total != 3 {
		t.Fatalf("result = %#v", result)
	}
}

func TestDoGenerateAPIError(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		resp := jsonResponse(400, `{"error":{"type":"invalid_request_error","message":"bad"}}`)
		resp.Header.Set("x-request-id", "req_123")
		return resp, nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	apiErr, ok := err.(*APICallError)
	if !ok || apiErr.Status != 400 || apiErr.Message != "bad" || apiErr.Type != "invalid_request_error" || apiErr.RequestID != "req_123" || apiErr.Retryable {
		t.Fatalf("err = %#v", err)
	}
}

func TestDoGenerateAPIErrorBodyLimit(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return jsonResponse(500, strings.Repeat("x", 64)), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, Retry: &RetryOptions{MaxRetries: 0}, MaxErrorResponseBytes: 8}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	apiErr, ok := err.(*APICallError)
	if !ok || !apiErr.Truncated || len(apiErr.Body) != 8 || !apiErr.Retryable {
		t.Fatalf("err = %#v", err)
	}
}

func TestDoGenerateSuccessBodyLimit(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return jsonResponse(200, `{"content":[{"type":"text","text":"too large"}]}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, MaxResponseBodyBytes: 8}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	apiErr, ok := err.(*APICallError)
	if !ok || !apiErr.Truncated || apiErr.Status != 200 || apiErr.Retryable {
		t.Fatalf("err = %#v", err)
	}
}

func TestDoStreamTextOnly(t *testing.T) {
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg_1\",\"model\":\"claude-provider-model\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	terminalReceived := false
	for part := range result.Stream {
		parts = append(parts, part)
		_, terminalReceived = part.(StreamFinish)
	}
	if !terminalReceived {
		t.Fatal("stream closed without terminal event")
	}
	if len(parts) != 6 || parts[0].(StreamStart) != (StreamStart{}) || parts[1].(StreamResponseMetadata).ID != "msg_1" || parts[1].(StreamResponseMetadata).ModelID != "claude-provider-model" || parts[3].(StreamTextDelta).Text != "hi" || parts[5].(StreamFinish).Usage.OutputTokens.Total != 1 || result.Response.ID != "msg_1" || result.Response.ModelID != "claude-provider-model" {
		t.Fatalf("parts = %#v response = %#v", parts, result.Response)
	}
}

type blockingStreamBody struct {
	closed chan struct{}
	once   sync.Once
}

func (b *blockingStreamBody) Read([]byte) (int, error) {
	<-b.closed
	return 0, io.ErrClosedPipe
}

func (b *blockingStreamBody) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

func TestDoStreamCancelInterruptsBlockedBodyRead(t *testing.T) {
	body := &blockingStreamBody{closed: make(chan struct{})}
	fetcher := roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: body, Request: req}, nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	result.Cancel()
	select {
	case part, open := <-result.Stream:
		if !open {
			t.Fatal("stream closed without cancellation error")
		}
		streamErr, ok := part.(StreamError)
		if !ok || !errors.Is(streamErr.Err, context.Canceled) {
			t.Fatalf("terminal part = %#v, want StreamError{context.Canceled}", part)
		}
	case <-time.After(time.Second):
		t.Fatal("stream did not emit cancellation error")
	}
	select {
	case _, open := <-result.Stream:
		if open {
			t.Fatal("stream emitted output after cancellation error")
		}
	case <-time.After(time.Second):
		t.Fatal("stream did not close after cancellation error")
	}
	select {
	case <-body.closed:
	default:
		t.Fatal("stream body was not closed after cancellation")
	}
}

type fullStreamBufferBody struct {
	events      []string
	next        int
	closed      chan struct{}
	readBlocked chan struct{}
	readExited  chan struct{}
	once        sync.Once
}

func (b *fullStreamBufferBody) Read(p []byte) (int, error) {
	if b.next < len(b.events) {
		event := b.events[b.next]
		b.next++
		return copy(p, event), nil
	}
	close(b.readBlocked)
	<-b.closed
	close(b.readExited)
	return 0, io.ErrClosedPipe
}

func (b *fullStreamBufferBody) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

func TestDoStreamCancelReplacesFullOutputBufferWithCancellationError(t *testing.T) {
	events := []string{event("message_start", `{"message":{"id":"m","model":"claude"}}`)}
	for i := 0; i < 5; i++ {
		events = append(events,
			event("content_block_start", fmt.Sprintf(`{"index":%d,"content_block":{"type":"text"}}`, i)),
			event("content_block_delta", fmt.Sprintf(`{"index":%d,"delta":{"type":"text_delta","text":"x"}}`, i)),
			event("content_block_stop", fmt.Sprintf(`{"index":%d}`, i)),
		)
	}
	body := &fullStreamBufferBody{events: events, closed: make(chan struct{}), readBlocked: make(chan struct{}), readExited: make(chan struct{})}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: body, Request: req}, nil
	}}}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-body.readBlocked:
	case <-time.After(time.Second):
		t.Fatal("stream did not fill its output buffer and block the body read")
	}
	deadline := time.After(time.Second)
	for len(result.Stream) != cap(result.Stream) {
		select {
		case <-deadline:
			t.Fatalf("stream buffer = %d/%d, want full", len(result.Stream), cap(result.Stream))
		default:
			time.Sleep(time.Millisecond)
		}
	}

	result.Cancel()
	select {
	case <-body.closed:
	case <-time.After(time.Second):
		t.Fatal("stream body was not closed after cancellation")
	}
	select {
	case <-body.readExited:
	case <-time.After(time.Second):
		t.Fatal("blocked body read did not exit after cancellation")
	}

	var cancellationErrors, finishes int
	stream := result.Stream
	for stream != nil {
		select {
		case part, open := <-result.Stream:
			if !open {
				stream = nil
				continue
			}
			switch part := part.(type) {
			case StreamError:
				if !errors.Is(part.Err, context.Canceled) {
					t.Fatalf("StreamError = %v, want context.Canceled", part.Err)
				}
				cancellationErrors++
			case StreamFinish:
				finishes++
			}
		case <-time.After(time.Second):
			t.Fatal("stream did not close after cancellation")
		}
	}
	if cancellationErrors != 1 || finishes != 0 {
		t.Fatalf("terminal events: StreamError=%d StreamFinish=%d, want 1 and 0", cancellationErrors, finishes)
	}
}

func TestModelConcurrentGenerateReuse(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
		body, _ := io.ReadAll(req.Body)
		var decoded apiMessagesRequest
		if err := json.Unmarshal(body, &decoded); err != nil {
			t.Fatal(err)
		}
		if decoded.Messages[0].Content[0].Text == "" {
			t.Fatalf("body = %s", body)
		}
		return jsonResponse(200, `{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := model.DoGenerate(context.Background(), GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}, Tools: []Tool{{Name: "tool", InputSchema: map[string]any{"type": "object"}}}, MaxTokens: 10})
			if err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}

func TestDoStreamLargeDataLine(t *testing.T) {
	large := strings.Repeat("a", 128*1024)
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg\",\"model\":\"claude\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" + large + "\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\nevent: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	<-result.Stream
	<-result.Stream
	<-result.Stream
	part := <-result.Stream
	delta, ok := part.(StreamTextDelta)
	if !ok || len(delta.Text) != len(large) {
		t.Fatalf("part = %#v", part)
	}
	for part := range result.Stream {
		if err, ok := part.(StreamError); ok {
			t.Fatalf("stream error: %v", err.Err)
		}
	}
}

func TestDoGenerateRetriesRetryableStatus(t *testing.T) {
	var calls int32
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		if atomic.AddInt32(&calls, 1) == 1 {
			return jsonResponse(429, `{"error":{"type":"rate_limit_error","message":"limited"}}`), nil
		}
		return jsonResponse(200, `{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond}}).Model("claude-3-haiku-20240307")
	result, err := model.DoGenerate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content[0].(TextContent).Text != "ok" || atomic.LoadInt32(&calls) != 2 {
		t.Fatalf("result = %#v calls = %d", result, calls)
	}
}

func TestDoGenerateRetriesCanBeDisabled(t *testing.T) {
	var calls int32
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		atomic.AddInt32(&calls, 1)
		return jsonResponse(500, `{"error":{"type":"server_error","message":"bad"}}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, Retry: &RetryOptions{MaxRetries: 0}}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	if err == nil || atomic.LoadInt32(&calls) != 1 {
		t.Fatalf("err = %v calls = %d", err, calls)
	}
}

func TestDoGenerateNilResponseFetcher(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return nil, nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, Retry: &RetryOptions{MaxRetries: 0}}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	apiErr, ok := err.(*APICallError)
	if !ok || apiErr.Message == "" {
		t.Fatalf("err = %#v", err)
	}
}

func TestResponseContentParsing(t *testing.T) {
	body := []byte(`{"content":[{"type":"thinking","thinking":"think","signature":"sig"},{"type":"redacted_thinking","data":"hidden"},{"type":"compaction","text":"compact"},{"type":"source","id":"src","url":"https://example.com","title":"title","media_type":"text/html","filename":"a.html"}],"stop_reason":"max_tokens","usage":{"input_tokens":1,"output_tokens":2}}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if result.FinishReason != FinishReasonLength || result.Content[0].(ReasoningContent).Type != "reasoning" || result.Content[1].(ReasoningContent).Type != "redacted_reasoning" || result.Content[2].(CompactionContent).Text != "compact" || result.Content[3].(SourceContent).Filename != "a.html" {
		t.Fatalf("result = %#v", result)
	}
}

func TestResponseParseToolCallsAndResults(t *testing.T) {
	body := []byte(`{"content":[{"type":"tool_use","id":"call","name":"weather","input":{"city":"SF"},"dynamic":true,"provider_metadata":{"a":1}},{"type":"server_tool_use","id":"server","name":"web_search","input":{"query":"x"}},{"type":"mcp_tool_result","tool_use_id":"mcp","content":[{"type":"text","text":"done"}],"is_error":true,"provider_executed":true}],"stop_reason":"tool_use"}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	call := result.Content[0].(ToolCallContent)
	server := result.Content[1].(ServerToolUseContent)
	toolResult := result.Content[2].(ToolResultContent)
	if result.FinishReason != FinishReasonToolCalls || call.Type != "tool-call" || !call.Dynamic || server.ID != "server" || server.Name != "web_search" || string(server.Input) != `{"query":"x"}` || toolResult.Type != "mcp_tool_result" || toolResult.ToolCallID != "mcp" || !toolResult.IsError || !toolResult.ProviderExecuted || toolResult.Result[0].(ToolResultText).Text != "done" {
		t.Fatalf("result = %#v", result)
	}
}

func TestStreamToolEvents(t *testing.T) {
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg\",\"model\":\"claude\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"input_json\",\"name\":\"weather\",\"dynamic\":true}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"SF\\\"}\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: content_block_start\ndata: {\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call\",\"name\":\"weather\",\"input\":{\"city\":\"SF\"},\"provider_metadata\":{\"x\":1}}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":1}\n\n" +
		"event: content_block_start\ndata: {\"index\":2,\"content_block\":{\"type\":\"tool_result\",\"tool_use_id\":\"call\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}],\"provider_executed\":true}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":2}\n\n" +
		"event: content_block_start\ndata: {\"index\":3,\"content_block\":{\"type\":\"source\",\"id\":\"src\",\"url\":\"https://example.com\",\"title\":\"Example\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":3}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	for part := range result.Stream {
		parts = append(parts, part)
	}
	if parts[2].(StreamToolInputStart).ToolName != "weather" || !parts[2].(StreamToolInputStart).Dynamic || parts[3].(StreamToolInputDelta).Delta.(InputJSONDelta).PartialJSON == "" || parts[4].(StreamToolInputEnd).ID != "0" || parts[7].(StreamToolCall).ToolName != "weather" || parts[8].(StreamToolResult).Result[0].(ToolResultText).Text != "ok" || parts[9].(StreamSource).URL != "https://example.com" {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestSupportURLs(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307")
	urls := model.SupportURLs()
	if len(urls["anthropic"]) == 0 || !urls["anthropic"][0].MatchString("https://docs.anthropic.com/en/docs") {
		t.Fatalf("urls = %#v", urls)
	}
	if model.Provider() != "anthropic" {
		t.Fatalf("provider = %q", model.Provider())
	}
}

func TestThinkingEnabledRequest(t *testing.T) {
	temp := 0.7
	topK := 5
	topP := 0.9
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 2048}}).(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 100, Temperature: &temp, TopK: &topK, TopP: &topP}, false)
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 2048 || req.MaxTokens != 2148 {
		t.Fatalf("request = %#v", req)
	}
	if req.Temperature != nil || req.TopK != nil || req.TopP != nil || len(warnings) != 3 {
		t.Fatalf("request = %#v warnings = %#v", req, warnings)
	}
}

func TestThinkingEnabledDefaultBudget(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled}}).(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 1}, false)
	if req.Thinking.BudgetTokens != 1024 || req.MaxTokens != 1025 || len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("request = %#v warnings = %#v", req, warnings)
	}
}

func TestThinkingAdaptiveRequest(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeAdaptive, Display: "summarized"}}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{}, false)
	if req.Thinking == nil || req.Thinking.Type != "adaptive" || req.Thinking.Display != "summarized" {
		t.Fatalf("request = %#v", req)
	}
}

func TestThinkingDisabledRequest(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeDisabled}}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{}, false)
	if req.Thinking == nil || req.Thinking.Type != "disabled" {
		t.Fatalf("request = %#v", req)
	}
}

func TestPerRequestThinkingOverridesModelDefault(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 2048}}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeDisabled}}, false)
	if req.Thinking == nil || req.Thinking.Type != "disabled" || req.Thinking.BudgetTokens != 0 {
		t.Fatalf("request = %#v", req)
	}
}

func TestStructuredOutputOutputFormatMode(t *testing.T) {
	schema := map[string]any{"type": "object", "default": map[string]any{"bad": true}, "properties": map[string]any{"name": map[string]any{"type": "string"}}}
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{StructuredOutputMode: StructuredOutputModeOutputFormat}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{StructuredOutput: &StructuredOutput{Name: "out", Schema: schema}}, false)
	if req.OutputConfig == nil || req.OutputConfig.Format.Type != "json_schema" || len(req.Tools) != 0 {
		t.Fatalf("request = %#v", req)
	}
	sanitized := req.OutputConfig.Format.Schema.(map[string]any)
	if _, ok := sanitized["default"]; ok {
		t.Fatalf("schema was not sanitized: %#v", sanitized)
	}
}

func TestStructuredOutputJsonToolMode(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{StructuredOutputMode: StructuredOutputModeJSONTool}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{StructuredOutput: &StructuredOutput{Schema: map[string]any{"type": "object"}}}, false)
	if len(req.Tools) != 1 || req.Tools[0].Name != "json" || req.ToolChoice.Type != "tool" || req.ToolChoice.Name != "json" || !req.ToolChoice.DisableParallelToolUse || !req.DisableParallelToolUse {
		t.Fatalf("request = %#v", req)
	}
}

func TestStructuredOutputAutoMode(t *testing.T) {
	closedSchema := map[string]any{"type": "object", "additionalProperties": false}
	supported := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{StructuredOutputMode: StructuredOutputModeAuto}).(*anthropicLanguageModel)
	req, _ := supported.buildRequest(GenerateOptions{StructuredOutput: &StructuredOutput{Schema: closedSchema}}, false)
	if req.OutputConfig == nil || req.OutputConfig.Format == nil || len(req.Tools) != 0 {
		t.Fatalf("supported request = %#v", req)
	}

	unsupported := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{StructuredOutputMode: StructuredOutputModeAuto}).(*anthropicLanguageModel)
	req, _ = unsupported.buildRequest(GenerateOptions{StructuredOutput: &StructuredOutput{Schema: closedSchema}}, false)
	if req.OutputConfig != nil || len(req.Tools) != 1 || req.Tools[0].Name != "json" {
		t.Fatalf("unsupported request = %#v", req)
	}
}

func TestCacheControlInRequest(t *testing.T) {
	cache := &CacheControl{Type: "ephemeral", TTL: "5m"}
	system, messages := convertPrompt([]Message{
		SystemMessage{Content: "system", CacheControl: cache},
		UserMessage{Content: []UserContent{CacheControlledTextContent{Text: "hello", CacheControl: cache}}},
		AssistantMessage{Content: []AssistantContent{CacheControlledTextContent{Text: "answer", CacheControl: cache}}},
	})
	if system[0].CacheControl != cache || messages[0].Content[0].CacheControl != cache || messages[1].Content[0].CacheControl != cache {
		t.Fatalf("system = %#v messages = %#v", system, messages)
	}
}

func TestMCPToolStreaming(t *testing.T) {
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg\",\"model\":\"claude-3-haiku-20240307\",\"usage\":{\"input_tokens\":3}}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"mcp_tool_use\",\"id\":\"mcp\",\"name\":\"tool\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"mcp_tool_use_delta\",\"partial_json\":\"{\\\"a\\\":1}\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	for part := range result.Stream {
		parts = append(parts, part)
	}
	if len(parts) != 7 {
		t.Fatalf("parts = %#v", parts)
	}
	if parts[2].(StreamToolInputStart).ID != "0" || parts[2].(StreamToolInputStart).ToolName != "tool" || parts[3].(StreamToolInputDelta).Delta.(InputJSONDelta).PartialJSON != `{"a":1}` || parts[4].(StreamToolInputEnd).ID != "0" {
		t.Fatalf("parts = %#v", parts)
	}
	call := parts[5].(StreamToolCall)
	if call.Type != "mcp-tool-call" || call.ToolCallID != "mcp" || call.ToolName != "tool" || string(call.Input) != `{"a":1}` {
		t.Fatalf("call = %#v", call)
	}
	finish := parts[6].(StreamFinish)
	if finish.FinishReason != FinishReasonToolCalls || finish.Usage.InputTokens.Total != 3 || finish.Usage.OutputTokens.Total != 1 {
		t.Fatalf("finish = %#v", finish)
	}
}

func TestMCPServerContainerAndContextRequest(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{
		MCPServers: []MCPServer{{Type: "url", Name: "server", URL: "https://mcp", ToolConfiguration: &ToolConfiguration{Enabled: true, AllowedTools: []string{"tool"}}}},
		Container:  &Container{ID: "container", Skills: []Skill{{Type: "skill", SkillID: "s", Version: "1"}}},
		ContextManagement: &ContextManagement{Edits: []ContextManagementEdit{
			ClearToolUsesEdit{Type: "clear_tool_uses", Trigger: InputTokensTrigger{Value: 100}, Keep: ToolUsesCount{Value: 1}, ClearAtLeast: ToolUsesCount{Value: 2}, ClearToolInputs: true, ExcludeTools: []string{"keep"}},
			ClearThinkingEdit{Type: "clear_thinking", Keep: ThinkingTurnsCount{Value: 1}},
			CompactEdit{Type: "compact", Trigger: ToolUsesTrigger{Value: 3}, PauseAfterCompaction: true, Instructions: "compact"},
		}},
	}).(*anthropicLanguageModel)
	req, _ := model.buildRequest(GenerateOptions{}, false)
	if req.MCPServers[0].ToolConfiguration != nil || req.Container.Skills[0].SkillID != "s" || len(req.ContextManagement.Edits) != 3 {
		t.Fatalf("request = %#v", req)
	}
	if len(req.Tools) != 1 || req.Tools[0].Type != "mcp_toolset" || req.Tools[0].MCPServerName != "server" || req.Tools[0].DefaultConfig == nil || req.Tools[0].DefaultConfig.Enabled == nil || *req.Tools[0].DefaultConfig.Enabled || req.Tools[0].Configs["tool"].Enabled == nil || !*req.Tools[0].Configs["tool"].Enabled {
		t.Fatalf("request = %#v", req)
	}
	data, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	if !json.Valid(data) {
		t.Fatalf("invalid json: %s", data)
	}
	if bytes.Contains(data, []byte("tool_configuration")) {
		t.Fatalf("deprecated tool_configuration serialized: %s", data)
	}
}

func TestContextManagementResponseParsing(t *testing.T) {
	body := []byte(`{"content":[],"context_management":{"applied_edits":[{"type":"clear_tool_uses","cleared_tool_uses":2},{"type":"clear_thinking","cleared_thinking_turns":1},{"type":"compact","compacted":true}]}}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := result.MessageMetadata["contextManagement"].(ContextManagementResponse)
	if len(ctx.AppliedEdits) != 3 || ctx.AppliedEdits[0].(ClearToolUsesResponse).ClearedToolUses != 2 || ctx.AppliedEdits[1].(ClearThinkingResponse).ClearedThinkingTurns != 1 || !ctx.AppliedEdits[2].(CompactResponse).Compacted {
		t.Fatalf("context = %#v", ctx)
	}
}

func TestJsonToolResponseConvertedToText(t *testing.T) {
	body := []byte(`{"content":[{"type":"tool_use","id":"json","name":"json","input":{"ok":true}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if result.Content[0].(TextContent).Text != `{"ok":true}` {
		t.Fatalf("content = %#v", result.Content)
	}
}

func TestCitationsParsing(t *testing.T) {
	body := []byte(`{"content":[{"type":"text","text":"hello","citations":[{"type":"web_search_result_location","cited_text":"hello","url":"https://example.com","title":"Example","encrypted_index":"enc","document_index":1,"document_title":"Doc","start_page_number":2,"end_page_number":3,"start_char_index":4,"end_char_index":9}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	text := result.Content[0].(TextContent)
	if text.Citations[0].CitedText != "hello" || text.Citations[0].URL != "https://example.com" || text.Citations[0].DocumentIndex != 1 || text.Citations[0].StartCharIndex != 4 {
		t.Fatalf("text = %#v", text)
	}
}

func TestCitationsStreaming(t *testing.T) {
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg\",\"model\":\"claude-3-haiku-20240307\",\"usage\":{\"input_tokens\":1}}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"char_location\",\"cited_text\":\"x\",\"start_char_index\":1,\"end_char_index\":2}}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	for part := range result.Stream {
		parts = append(parts, part)
	}
	text := parts[3].(StreamTextDelta)
	if text.Text != "hello" {
		t.Fatalf("text = %#v", text)
	}
	delta := parts[4].(StreamTextDelta)
	if delta.Citations[0].CitedText != "x" || delta.Citations[0].StartCharIndex != 1 {
		t.Fatalf("delta = %#v", delta)
	}
	finishCount := 0
	for _, part := range parts {
		if _, ok := part.(StreamFinish); ok {
			finishCount++
		}
	}
	if finishCount != 1 {
		t.Fatalf("parts = %#v", parts)
	}
	if finish := parts[len(parts)-1].(StreamFinish); finish.FinishReason != FinishReasonStop || finish.Usage.InputTokens.Total != 1 || finish.Usage.OutputTokens.Total != 1 {
		t.Fatalf("finish = %#v", finish)
	}
}

func TestProviderToolResultErrorParsing(t *testing.T) {
	body := []byte(`{"content":[{"type":"tool_result","tool_use_id":"call","content":[{"type":"web_fetch_error","error_code":"not_found"},{"type":"web_fetch_result","url":"https://example.com","retrieved_at":"now","media_type":"text/html","data":"doc"},{"type":"web_search_error","error_code":"blocked"},{"type":"web_search_result","url":"https://search","title":"Search","encrypted_content":"enc","page_age":"1d"},{"type":"code_execution_error","error_code":"timeout"},{"type":"code_execution_result","stdout":"out","stderr":"err","return_code":1,"content":[{"type":"text","text":"x"}]},{"type":"encrypted_code_execution_result","encrypted_stdout":"encout","stderr":"err","return_code":2,"content":[{"type":"text","text":"y"}]},{"type":"bash_code_execution_error","error_code":"bad"},{"type":"bash_code_execution_result","stdout":"bout","stderr":"berr","return_code":3,"content":[{"type":"text","text":"z"}]},{"type":"tool_search_error","error_code":"none"},{"type":"tool_search_result","tool_references":[{"name":"tool","description":"desc"}]},{"type":"advisor_error","error_code":"nope"},{"type":"advisor_result","text":"advice"},{"type":"advisor_redacted_result","encrypted_content":"secret"}]}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	parts := result.Content[0].(ToolResultContent).Result
	checks := []bool{
		parts[0].(WebFetchError).ErrorCode == "not_found",
		parts[1].(WebFetchResult).URL == "https://example.com",
		parts[2].(WebSearchError).ErrorCode == "blocked",
		parts[3].(WebSearchResult).EncryptedContent == "enc",
		parts[4].(CodeExecutionError).ErrorCode == "timeout",
		parts[5].(CodeExecutionResult).ReturnCode == 1,
		parts[6].(EncryptedCodeExecutionResult).EncryptedStdout == "encout",
		parts[7].(BashCodeExecutionError).ErrorCode == "bad",
		parts[8].(BashCodeExecutionResult).Stdout == "bout",
		parts[9].(ToolSearchError).ErrorCode == "none",
		parts[10].(ToolSearchResult).ToolReferences[0].Name == "tool",
		parts[11].(AdvisorError).ErrorCode == "nope",
		parts[12].(AdvisorResult).Text == "advice",
		parts[13].(AdvisorRedactedResult).EncryptedContent == "secret",
	}
	for i, ok := range checks {
		if !ok {
			t.Fatalf("check %d failed: %#v", i, parts[i])
		}
	}
}

func TestToolResultErrorStreaming(t *testing.T) {
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg\",\"model\":\"claude-3-haiku-20240307\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"tool_result\",\"tool_use_id\":\"call\",\"content\":[{\"type\":\"advisor_error\",\"error_code\":\"bad\"}]}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return textResponse(200, sse), nil }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	for part := range result.Stream {
		parts = append(parts, part)
	}
	toolResult := parts[2].(StreamToolResult)
	if toolResult.Result[0].(AdvisorError).ErrorCode != "bad" {
		t.Fatalf("part = %#v", toolResult)
	}
	finishCount := 0
	for _, part := range parts {
		if _, ok := part.(StreamFinish); ok {
			finishCount++
		}
	}
	if finishCount != 1 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[len(parts)-1].(StreamFinish); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestNoOpLogger(t *testing.T) {
	logger := noopLogger{}
	logger.Debug("debug", "k", "v")
	logger.Info("info")
	logger.Warn("warn")
	logger.Error("error")
}

func TestStructuredLogger(t *testing.T) {
	logger := &captureLogger{}
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return jsonResponse(200, `{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher, Logger: logger}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(logger.calls) < 2 || logger.calls[0] != "debug:anthropic generate request" {
		t.Fatalf("calls = %#v", logger.calls)
	}
}

func TestDoGenerateNetworkError(t *testing.T) {
	want := errors.New("network")
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return nil, want }}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	if !errors.Is(err, want) {
		t.Fatalf("err = %v", err)
	}
}

func TestDoGenerateWithAllContentTypes(t *testing.T) {
	fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return jsonResponse(200, `{"content":[{"type":"text","text":"ok","citations":[{"cited_text":"ok"}]},{"type":"thinking","thinking":"think"},{"type":"compaction","text":"compact"},{"type":"source","url":"https://example.com"},{"type":"tool_use","id":"call","name":"tool","input":{"x":1}},{"type":"tool_result","tool_use_id":"call","content":[{"type":"advisor_result","text":"advice"}]}]}`), nil
	}}
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
	result, err := model.DoGenerate(context.Background(), GenerateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Content) != 6 || result.Content[0].(TextContent).Citations[0].CitedText != "ok" || result.Content[5].(ToolResultContent).Result[0].(AdvisorResult).Text != "advice" {
		t.Fatalf("result = %#v", result)
	}
}

func TestMaxTokensDefaultsThinkingAndCaps(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	tests := []struct {
		name     string
		max      int
		thinking *ThinkingConfig
		want     int
	}{
		{"zero", 0, nil, 4096},
		{"positive", 100, nil, 100},
		{"enabled_positive", 100, &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024}, 1124},
		{"adaptive", 0, &ThinkingConfig{Type: ThinkingTypeAdaptive}, 4096},
		{"disabled", 0, &ThinkingConfig{Type: ThinkingTypeDisabled}, 4096},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req, _ := model.buildRequest(GenerateOptions{MaxTokens: tc.max, Thinking: tc.thinking}, false)
			if req.MaxTokens != tc.want || req.MaxTokens == 0 {
				t.Fatalf("max_tokens = %d, want %d", req.MaxTokens, tc.want)
			}
		})
	}
	unknown := CreateAnthropic(ProviderSettings{}).Model("custom-model").(*anthropicLanguageModel)
	req, warnings := unknown.buildRequest(GenerateOptions{}, false)
	if req.MaxTokens != 4096 || len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("unknown default = %d, warnings %#v", req.MaxTokens, warnings)
	}
	unknownClaude := CreateAnthropic(ProviderSettings{}).Model("claude-future-model").(*anthropicLanguageModel)
	req, warnings = unknownClaude.buildRequest(GenerateOptions{}, false)
	if req.MaxTokens != 128000 || len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("unknown Claude default = %d, warnings %#v", req.MaxTokens, warnings)
	}
}

func TestThinkingKnownModelCapValidation(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	tests := []struct {
		name   string
		max    int
		budget int
	}{
		{"budget_equals_cap", 1, 4096},
		{"budget_exceeds_cap", 1, 4097},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: tc.max,
				Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: tc.budget},
			}, false)
			var limitErr *ThinkingTokenLimitError
			if !errors.As(err, &limitErr) {
				t.Fatalf("error = %T %v, want *ThinkingTokenLimitError", err, err)
			}
			if limitErr.BudgetTokens != tc.budget || limitErr.MaxOutputTokens != 4096 {
				t.Fatalf("error = %#v", limitErr)
			}
			if len(warnings) != 0 {
				t.Fatalf("warnings = %#v", warnings)
			}
		})
	}

	req, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
		Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
	}, false)
	if err != nil || req.MaxTokens != 4096 || len(warnings) != 0 {
		t.Fatalf("default overflow request = %#v, warnings = %#v, err = %v", req, warnings, err)
	}

	req, warnings, _, _, err = model.buildRequestWithOptions(GenerateOptions{
		MaxTokens: 3073,
		Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
	}, false)
	if err != nil || req.MaxTokens != 4096 || len(warnings) != 1 || warnings[0].Type != "unsupported-setting" {
		t.Fatalf("explicit overflow request = %#v, warnings = %#v, err = %v", req, warnings, err)
	}

	req, warnings, _, _, err = model.buildRequestWithOptions(GenerateOptions{
		MaxTokens: 1,
		Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 4095},
	}, false)
	if err != nil || req.MaxTokens != 4096 || len(warnings) != 0 {
		t.Fatalf("near-cap request = %#v, warnings = %#v, err = %v", req, warnings, err)
	}
}

func TestThinkingBudgetMinimum(t *testing.T) {
	var attempts atomic.Int32
	model := CreateAnthropic(ProviderSettings{Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		attempts.Add(1)
		return nil, errors.New("unexpected transport")
	}}}).Model("custom-model").(*anthropicLanguageModel)

	for _, budget := range []int{-1, 1, minimumThinkingBudgetTokens - 1} {
		t.Run(fmt.Sprintf("invalid_%d", budget), func(t *testing.T) {
			_, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: 1,
				Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: budget},
			}, false)
			var constructionErr *RequestConstructionError
			if !errors.As(err, &constructionErr) {
				t.Fatalf("error = %T %v, want *RequestConstructionError", err, err)
			}
		})
	}

	for _, tc := range []struct {
		name, wantWarning string
		budget            int
	}{
		{name: "zero_defaults", budget: 0, wantWarning: "compatibility"},
		{name: "minimum_valid", budget: minimumThinkingBudgetTokens},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: 1,
				Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: tc.budget},
			}, false)
			if err != nil || req.Thinking == nil || req.Thinking.BudgetTokens != minimumThinkingBudgetTokens || req.MaxTokens != minimumThinkingBudgetTokens+1 {
				t.Fatalf("request = %#v, warnings = %#v, err = %v", req, warnings, err)
			}
			if tc.wantWarning == "" && len(warnings) != 0 || tc.wantWarning != "" && (len(warnings) != 1 || warnings[0].Type != tc.wantWarning) {
				t.Fatalf("warnings = %#v", warnings)
			}
		})
	}

	_, err := model.DoGenerate(context.Background(), GenerateOptions{
		MaxTokens: 1,
		Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: minimumThinkingBudgetTokens - 1},
	})
	var constructionErr *RequestConstructionError
	if !errors.As(err, &constructionErr) || attempts.Load() != 0 {
		t.Fatalf("error = %T %v, transport attempts = %d", err, err, attempts.Load())
	}
}

func TestThinkingCapFailurePreservesWarningsAndSkipsTransport(t *testing.T) {
	var attempts atomic.Int32
	temperature := 0.5
	model := CreateAnthropic(ProviderSettings{Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		attempts.Add(1)
		return nil, errors.New("unexpected transport")
	}}}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)

	_, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
		MaxTokens:   1,
		Temperature: &temperature,
		Thinking:    &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 4096},
	}, false)
	var limitErr *ThinkingTokenLimitError
	if !errors.As(err, &limitErr) || len(warnings) != 1 || warnings[0].Type != "unsupported-setting" {
		t.Fatalf("error = %T %v, warnings = %#v", err, err, warnings)
	}

	_, err = model.DoGenerate(context.Background(), GenerateOptions{
		MaxTokens: 1,
		Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 4096},
	})
	if !errors.As(err, &limitErr) || attempts.Load() != 0 {
		t.Fatalf("error = %T %v, transport attempts = %d", err, err, attempts.Load())
	}
}

func TestResponseBodyLimitConfiguration(t *testing.T) {
	responseBody := `{"id":"id","content":[],"usage":{}}`
	for _, tc := range []struct {
		name       string
		limit      int64
		wantErr    bool
		wantLength int
	}{
		{"configured_limit", 8, true, 8},
		{"zero_uses_default_limit", 0, false, 0},
		{"negative_uses_default_limit", -1, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{
				Fetch:                roundTripFetcher{fn: func(*http.Request) (*http.Response, error) { return jsonResponse(http.StatusOK, responseBody), nil }},
				MaxResponseBodyBytes: tc.limit,
			}).Model("claude-3-haiku-20240307")

			_, err := model.DoGenerate(context.Background(), GenerateOptions{})
			var apiErr *APICallError
			if errors.As(err, &apiErr) != tc.wantErr {
				t.Fatalf("error = %#v, want limited = %v", err, tc.wantErr)
			}
			if tc.wantErr && (!apiErr.Truncated || len(apiErr.Body) != tc.wantLength) {
				t.Fatalf("error = %#v", apiErr)
			}
			if !tc.wantErr && err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestErrorBodyLimitConfiguration(t *testing.T) {
	errorBody := strings.Repeat("x", 64)
	for _, tc := range []struct {
		name       string
		limit      int64
		wantLength int
	}{
		{"configured_limit", 8, 8},
		{"zero_uses_default_limit", 0, len(errorBody)},
		{"negative_uses_default_limit", -1, len(errorBody)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{
				Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
					return jsonResponse(http.StatusInternalServerError, errorBody), nil
				}},
				MaxErrorResponseBytes: tc.limit,
				Retry:                 &RetryOptions{MaxRetries: 0},
			}).Model("claude-3-haiku-20240307")

			_, err := model.DoGenerate(context.Background(), GenerateOptions{})
			var apiErr *APICallError
			if !errors.As(err, &apiErr) || len(apiErr.Body) != tc.wantLength || apiErr.Truncated != (tc.limit > 0) {
				t.Fatalf("error = %#v", err)
			}
		})
	}
}

func TestSuccessfulResponseReadErrors(t *testing.T) {
	readErr := errors.New("response read failed")
	for _, tt := range []struct {
		name          string
		body          []byte
		limit         int64
		tools         []Tool
		wantBody      string
		wantTruncated bool
		wantRetryable bool
	}{
		{name: "immediate failure is typed and replay safe", limit: 32, wantRetryable: true},
		{name: "partial response is captured without parsing", body: []byte(`{"type":"message"`), limit: 32, wantBody: `{"type":"message"`, wantRetryable: true},
		{name: "failure at capture limit is incomplete", body: []byte("abcd"), limit: 4, wantBody: "abcd", wantTruncated: true, wantRetryable: true},
		{name: "provider tool response ambiguity is not retryable", limit: 32, tools: []Tool{{ID: "anthropic.web_search_20250305"}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			headers := http.Header{"X-Request-Id": []string{"response-read-id"}, "X-Diagnostic": []string{"before"}}
			calls := 0
			model := CreateAnthropic(ProviderSettings{
				MaxResponseBodyBytes: tt.limit,
				Retry:                &RetryOptions{MaxRetries: 2},
				Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
					calls++
					return &http.Response{StatusCode: http.StatusOK, Header: headers, Body: &testReadCloser{data: tt.body, err: readErr}}, nil
				}},
			}).Model("claude-3-haiku")

			result, err := model.DoGenerate(context.Background(), GenerateOptions{Tools: tt.tools})
			if result != nil {
				t.Fatalf("result = %#v, want nil", result)
			}
			var apiErr *APICallError
			if !errors.As(err, &apiErr) {
				t.Fatalf("error = %T %v, want *APICallError", err, err)
			}
			if apiErr.Status != http.StatusOK || apiErr.Message != "failed to read successful response body" || apiErr.Type != "" || apiErr.RequestID != "response-read-id" || string(apiErr.Body) != tt.wantBody || apiErr.Truncated != tt.wantTruncated || apiErr.Retryable != tt.wantRetryable || !errors.Is(apiErr, readErr) {
				t.Fatalf("APICallError = %#v", apiErr)
			}
			headers["X-Diagnostic"][0] = "after"
			headers["X-Diagnostic"] = append(headers["X-Diagnostic"], "later")
			if got := apiErr.Headers.Get("X-Diagnostic"); got != "before" {
				t.Fatalf("cloned header = %q, want before", got)
			}
			if got := apiErr.Headers.Values("X-Diagnostic"); len(got) != 1 {
				t.Fatalf("cloned diagnostic values = %#v, want one value", got)
			}
			if calls != 1 {
				t.Fatalf("transport calls = %d, want 1", calls)
			}
		})
	}
}

func TestNonSuccessReadErrorKeepsDiagnostics(t *testing.T) {
	readErr := io.ErrUnexpectedEOF
	model := CreateAnthropic(ProviderSettings{
		MaxErrorResponseBytes: 32,
		Retry:                 &RetryOptions{MaxRetries: 0},
		Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusBadGateway, Header: http.Header{"Request-Id": []string{"error-id"}}, Body: &testReadCloser{data: []byte("upstream"), err: readErr}}, nil
		}},
	}).Model("claude-3-haiku")

	_, err := model.DoGenerate(context.Background(), GenerateOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusBadGateway || apiErr.RequestID != "error-id" || string(apiErr.Body) != "upstream" || !errors.Is(apiErr, readErr) {
		t.Fatalf("error = %#v", err)
	}
}

func TestStreamNonSuccessReadErrorKeepsDiagnostics(t *testing.T) {
	readErr := io.ErrUnexpectedEOF
	headers := http.Header{"X-Amzn-RequestId": []string{"stream-error-id"}, "X-Diagnostic": []string{"before"}}
	model := CreateAnthropic(ProviderSettings{
		MaxErrorResponseBytes: 32,
		Retry:                 &RetryOptions{MaxRetries: 0},
		Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusBadGateway, Header: headers, Body: &testReadCloser{data: []byte("upstream"), err: readErr}}, nil
		}},
	}).Model("claude-3-haiku")

	result, err := model.DoStream(context.Background(), StreamOptions{})
	if result != nil {
		t.Fatalf("result = %#v, want nil", result)
	}
	var apiErr *APICallError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusBadGateway || apiErr.Message != "upstream" || apiErr.Type != "" || apiErr.RequestID != "stream-error-id" || string(apiErr.Body) != "upstream" || !errors.Is(apiErr, readErr) {
		t.Fatalf("error = %#v", err)
	}
	headers["X-Diagnostic"][0] = "after"
	if got := apiErr.Headers.Get("X-Diagnostic"); got != "before" {
		t.Fatalf("cloned header = %q, want before", got)
	}
}

func TestNilResponseBodyIsTypedForGenerateAndStream(t *testing.T) {
	for _, tt := range []struct {
		status        int
		wantRetryable bool
	}{
		{status: http.StatusContinue},
		{status: http.StatusOK, wantRetryable: true},
		{status: http.StatusFound},
		{status: http.StatusBadRequest},
		{status: http.StatusTooManyRequests, wantRetryable: true},
		{status: http.StatusInternalServerError, wantRetryable: true},
	} {
		for _, stream := range []bool{false, true} {
			name := http.StatusText(tt.status)
			if stream {
				name += " stream"
			} else {
				name += " generate"
			}
			t.Run(name, func(t *testing.T) {
				headers := http.Header{"X-Request-Id": []string{"nil-body-id"}, "X-Diagnostic": []string{"before"}}
				model := CreateAnthropic(ProviderSettings{
					Retry: &RetryOptions{MaxRetries: 0},
					Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
						return &http.Response{StatusCode: tt.status, Header: headers}, nil
					}},
				}).Model("claude-3-haiku")

				var err error
				if stream {
					_, err = model.DoStream(context.Background(), StreamOptions{})
				} else {
					_, err = model.DoGenerate(context.Background(), GenerateOptions{})
				}
				var apiErr *APICallError
				if !errors.As(err, &apiErr) {
					t.Fatalf("error = %T %v, want *APICallError", err, err)
				}
				if apiErr.Status != tt.status || apiErr.RequestID != "nil-body-id" || apiErr.Message != "HTTP response has nil body" || apiErr.Retryable != tt.wantRetryable {
					t.Fatalf("APICallError = %#v", apiErr)
				}
				headers.Set("X-Diagnostic", "after")
				if got := apiErr.Headers.Get("X-Diagnostic"); got != "before" {
					t.Fatalf("cloned header = %q, want before", got)
				}
			})
		}
	}
}

func TestNilResponseBodyIsNeverRetryableWhenReplayUnsafe(t *testing.T) {
	for _, status := range []int{http.StatusContinue, http.StatusOK, http.StatusFound, http.StatusBadRequest, http.StatusTooManyRequests, http.StatusInternalServerError} {
		for _, stream := range []bool{false, true} {
			name := http.StatusText(status)
			if stream {
				name += " stream"
			} else {
				name += " generate"
			}
			t.Run(name, func(t *testing.T) {
				model := CreateAnthropic(ProviderSettings{
					Retry: &RetryOptions{MaxRetries: 0},
					Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
						return &http.Response{StatusCode: status}, nil
					}},
				}).Model("claude-3-haiku")

				tools := []Tool{{ID: "anthropic.web_search_20250305"}}
				var err error
				if stream {
					_, err = model.DoStream(context.Background(), StreamOptions{Tools: tools})
				} else {
					_, err = model.DoGenerate(context.Background(), GenerateOptions{Tools: tools})
				}
				var apiErr *APICallError
				if !errors.As(err, &apiErr) || apiErr.Retryable {
					t.Fatalf("error = %#v, want non-retryable APICallError", err)
				}
			})
		}
	}
}

func TestHTTPErrorRetryabilityRequiresReplaySafety(t *testing.T) {
	for _, status := range []int{http.StatusTooManyRequests, http.StatusInternalServerError} {
		for _, stream := range []bool{false, true} {
			for _, tt := range []struct {
				name          string
				tools         []Tool
				wantRetryable bool
				wantCalls     int
			}{
				{name: "ordinary request", wantRetryable: true, wantCalls: 3},
				{name: "provider tool request", tools: []Tool{{ID: "anthropic.web_search_20250305"}}, wantRetryable: false, wantCalls: 1},
			} {
				name := http.StatusText(status) + " " + tt.name
				if stream {
					name += " stream"
				} else {
					name += " generate"
				}
				t.Run(name, func(t *testing.T) {
					calls := 0
					model := CreateAnthropic(ProviderSettings{
						Retry: &RetryOptions{MaxRetries: 2, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
						Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
							calls++
							return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(`{"error":{"message":"failed"}}`))}, nil
						}},
					}).Model("claude-3-haiku")

					var err error
					if stream {
						_, err = model.DoStream(context.Background(), StreamOptions{Tools: tt.tools})
					} else {
						_, err = model.DoGenerate(context.Background(), GenerateOptions{Tools: tt.tools})
					}
					var apiErr *APICallError
					if !errors.As(err, &apiErr) || apiErr.Retryable != tt.wantRetryable {
						t.Fatalf("error = %#v, want retryable %v", err, tt.wantRetryable)
					}
					if calls != tt.wantCalls {
						t.Fatalf("transport calls = %d, want %d", calls, tt.wantCalls)
					}
				})
			}
		}
	}
}

func TestNilResponseRetryabilityMatchesReplaySafety(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tt := range []struct {
			name          string
			modelOptions  ModelOptions
			tools         []Tool
			wantRetryable bool
		}{
			{name: "ordinary request", wantRetryable: true},
			{name: "provider tool request", tools: []Tool{{ID: "anthropic.web_search_20250305"}}},
			{name: "MCP request", modelOptions: ModelOptions{MCPServers: []MCPServer{{Name: "server"}}}},
		} {
			name := tt.name
			if stream {
				name += " stream"
			} else {
				name += " generate"
			}
			t.Run(name, func(t *testing.T) {
				calls := 0
				model := CreateAnthropic(ProviderSettings{
					Retry: &RetryOptions{MaxRetries: 2, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
					Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
						calls++
						return nil, nil
					}},
				}).Model("claude-3-haiku", tt.modelOptions)

				var err error
				if stream {
					_, err = model.DoStream(context.Background(), StreamOptions{Tools: tt.tools})
				} else {
					_, err = model.DoGenerate(context.Background(), GenerateOptions{Tools: tt.tools})
				}
				var apiErr *APICallError
				if !errors.As(err, &apiErr) || apiErr.Message != "fetcher returned nil response and nil error" || apiErr.Retryable != tt.wantRetryable {
					t.Fatalf("error = %#v, want retryable %v", err, tt.wantRetryable)
				}
				if calls != 1 {
					t.Fatalf("transport calls = %d, want 1", calls)
				}
			})
		}
	}
}

func TestResponseReplayBuildsExactMultiTurnRequest(t *testing.T) {
	response := []byte(`{"id":"msg_1","model":"claude-3-haiku-20240307","role":"assistant","stop_reason":"tool_use","usage":{},"content":[{"type":"text","text":"I will look that up.","citations":[{"type":"web_search_result_location","url":"https://example.com","title":"Example","encrypted_index":"index","cited_text":"quoted"}],"future_text":{"kept":true}},{"type":"tool_use","id":"client","name":"local_weather","input":null,"provider_metadata":{"discard":true}},{"type":"server_tool_use","id":"search","name":"web_search","input":{"query":"Anthropic"},"dynamic":true,"caller":{"type":"code_execution_20250825","tool_id":"code","future":"caller"},"future_server":1,"provider_metadata":{"discard":true}},{"type":"web_search_tool_result","tool_use_id":"search","caller":{"type":"direct"},"content":[{"type":"web_search_result","url":"https://example.com","title":"Example","encrypted_content":"cipher","page_age":"today","future_result":true}]},{"type":"mcp_tool_use","id":"mcp","name":"lookup","server_name":"catalog","input":{"term":"sdk"},"dynamic":true,"future_mcp":"kept"},{"type":"mcp_tool_result","tool_use_id":"mcp","content":[{"type":"text","text":"found"}],"dynamic":true,"future_mcp_result":2}]}`)
	result, err := parseGenerateResponse(response)
	if err != nil {
		t.Fatal(err)
	}

	contents := make([]AssistantContent, 0, len(result.Content))
	for _, content := range result.Content {
		assistantContent, ok := content.(AssistantContent)
		if !ok {
			t.Fatalf("response content %T is not assistant content", content)
		}
		contents = append(contents, assistantContent)
	}
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{
		MCPServers: []MCPServer{{Name: "catalog", URL: "https://mcp.example", ToolConfiguration: &ToolConfiguration{AllowedTools: []string{"lookup"}}}},
	}).(*anthropicLanguageModel)
	request, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{
		MaxTokens: 64,
		Messages:  []Message{UserMessage{Content: []UserContent{TextContent{Text: "Research this"}}}, AssistantMessage{Content: contents}},
		Tools:     []Tool{{ID: "anthropic.web_search_20250305", MaxUses: intPtr(2)}},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.Marshal(request)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"claude-3-haiku-20240307","messages":[{"role":"user","content":[{"text":"Research this","type":"text"}]},{"role":"assistant","content":[{"citations":[{"type":"web_search_result_location","cited_text":"quoted","url":"https://example.com","title":"Example","encrypted_index":"index"}],"future_text":{"kept":true},"text":"I will look that up.","type":"text"},{"caller":{"future":"caller","tool_id":"code","type":"code_execution_20250825"},"dynamic":true,"future_server":1,"id":"search","input":{"query":"Anthropic"},"name":"web_search","type":"server_tool_use"},{"caller":{"type":"direct"},"content":[{"encrypted_content":"cipher","future_result":true,"page_age":"today","title":"Example","type":"web_search_result","url":"https://example.com"}],"tool_use_id":"search","type":"web_search_tool_result"},{"dynamic":true,"future_mcp":"kept","id":"mcp","input":{"term":"sdk"},"name":"lookup","server_name":"catalog","type":"mcp_tool_use"},{"content":[{"text":"found","type":"text"}],"dynamic":true,"future_mcp_result":2,"tool_use_id":"mcp","type":"mcp_tool_result"},{"id":"client","input":{},"name":"local_weather","type":"tool_use"}]}],"max_tokens":64,"tools":[{"name":"web_search","type":"web_search_20250305","max_uses":2},{"type":"mcp_toolset","mcp_server_name":"catalog","default_config":{"enabled":false},"configs":{"lookup":{"enabled":true}}}],"mcp_servers":[{"name":"catalog","url":"https://mcp.example"}]}`
	if string(got) != want {
		t.Fatalf("request = %s\nwant = %s", got, want)
	}
	if strings.Contains(string(got), "provider_metadata") {
		t.Fatalf("outbound request contains provider_metadata: %s", got)
	}
}

func TestResponseReplayIncludesSubsequentClientToolResult(t *testing.T) {
	response := []byte(`{"id":"msg_1","model":"claude-3-haiku-20240307","role":"assistant","usage":{},"content":[{"type":"server_tool_use","id":"search","name":"web_search","input":{"query":"Anthropic"}},{"type":"web_search_tool_result","tool_use_id":"search","content":[{"type":"web_search_result","url":"https://example.com","title":"Example","encrypted_content":"cipher"}]},{"type":"tool_use","id":"client","name":"local_weather","input":null}]}`)
	result, err := parseGenerateResponse(response)
	if err != nil {
		t.Fatal(err)
	}
	contents := make([]AssistantContent, 0, len(result.Content))
	for _, content := range result.Content {
		assistantContent, ok := content.(AssistantContent)
		if !ok {
			t.Fatalf("response content %T is not assistant content", content)
		}
		contents = append(contents, assistantContent)
	}
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	request, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{
		MaxTokens: 64,
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "Research this"}}},
			AssistantMessage{Content: contents},
			UserMessage{Content: []UserContent{ToolResultContent{ToolCallID: "client", Result: []ToolResultPart{ToolResultText{Text: "72F"}}}}},
		},
	}, false)
	if err != nil {
		t.Fatal(err)
	}
	got, err := json.Marshal(request)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"claude-3-haiku-20240307","messages":[{"role":"user","content":[{"text":"Research this","type":"text"}]},{"role":"assistant","content":[{"id":"search","input":{"query":"Anthropic"},"name":"web_search","type":"server_tool_use"},{"content":[{"encrypted_content":"cipher","title":"Example","type":"web_search_result","url":"https://example.com"}],"tool_use_id":"search","type":"web_search_tool_result"},{"id":"client","input":{},"name":"local_weather","type":"tool_use"}]},{"role":"user","content":[{"content":[{"text":"72F","type":"text"}],"tool_use_id":"client","type":"tool_result"}]}],"max_tokens":64}`
	if string(got) != want {
		t.Fatalf("request = %s\nwant = %s", got, want)
	}
}

func TestCapturedStreamPreservesLifecycleMetadataAndUsage(t *testing.T) {
	sse := event("message_start", `{"message":{"id":"msg-stream","model":"claude-3-haiku-20240307","usage":{"input_tokens":10,"cache_read_input_tokens":2}}}`) +
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`) +
		event("content_block_delta", `{"index":0,"delta":{"type":"text_delta","text":"Answer","citations":[{"type":"web_search_result_location","url":"https://example.com","encrypted_index":"idx"}]}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_start", `{"index":1,"content_block":{"type":"thinking"}}`) +
		event("content_block_delta", `{"index":1,"delta":{"type":"thinking_delta","thinking":"reason"}}`) +
		event("content_block_delta", `{"index":1,"delta":{"type":"signature_delta","signature":"sig"}}`) +
		event("content_block_stop", `{"index":1}`) +
		event("content_block_start", `{"index":2,"content_block":{"type":"tool_use","id":"client","name":"weather"}}`) +
		event("content_block_delta", `{"index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"SF\"}"}}`) +
		event("content_block_stop", `{"index":2}`) +
		event("content_block_start", `{"index":3,"content_block":{"type":"source","id":"source","url":"https://source.example","title":"Source","media_type":"text/html","filename":"source.html"}}`) +
		event("content_block_stop", `{"index":3}`) +
		event("content_block_start", `{"index":4,"content_block":{"type":"web_search_tool_result","tool_use_id":"search","content":[{"type":"web_search_result","url":"https://example.com","encrypted_content":"cipher"}]}}`) +
		event("content_block_stop", `{"index":4}`) +
		event("content_block_start", `{"index":5,"content_block":{"type":"code_execution_tool_result","tool_use_id":"code","content":[{"type":"code_execution_result","stdout":"ok","return_code":0}]}}`) +
		event("content_block_stop", `{"index":5}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7,"output_tokens_details":{"thinking_tokens":3}}}`) +
		event("message_stop", `{}`)
	model := CreateAnthropic(ProviderSettings{Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(sse))}, nil
	}}}).Model("claude-3-haiku-20240307")
	stream, err := model.DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var parts []StreamPart
	for part := range stream.Parts {
		if failure, ok := part.(StreamError); ok {
			t.Fatalf("StreamError = %v", failure.Err)
		}
		parts = append(parts, part)
	}
	var starts, ends, terminals int
	var citation StreamTextDelta
	var call StreamToolCall
	var finish StreamFinish
	var source StreamSource
	var toolResults []StreamToolResult
	var order []string
	for _, part := range parts {
		order = append(order, fmt.Sprintf("%T", part))
		switch value := part.(type) {
		case StreamTextStart, StreamReasoningStart, StreamToolInputStart:
			starts++
		case StreamTextEnd, StreamReasoningEnd, StreamToolInputEnd:
			ends++
		case StreamTextDelta:
			citation = value
		case StreamToolCall:
			call = value
		case StreamFinish:
			terminals++
			finish = value
		case StreamSource:
			source = value
		case StreamToolResult:
			toolResults = append(toolResults, value)
		}
	}
	if starts != 3 || ends != 3 || terminals != 1 {
		t.Fatalf("lifecycle starts=%d ends=%d terminals=%d parts=%#v", starts, ends, terminals, parts)
	}
	if stream.Response.ID != "msg-stream" || stream.Response.ModelID != "claude-3-haiku-20240307" {
		t.Fatalf("response metadata = %#v", stream.Response)
	}
	if len(citation.Citations) != 1 || citation.Citations[0].URL != "https://example.com" || citation.Citations[0].EncryptedIndex != "idx" {
		t.Fatalf("citation = %#v", citation)
	}
	if call.ToolCallID != "client" || call.ToolName != "weather" || string(call.Input) != `{"city":"SF"}` {
		t.Fatalf("tool call = %#v", call)
	}
	if finish.Usage.InputTokens.Total != 12 || finish.Usage.InputTokens.CacheRead != 2 || finish.Usage.OutputTokens.Total != 7 || finish.Usage.OutputTokens.Reasoning != 3 || finish.Usage.OutputTokens.Text != 4 || finish.Usage.TotalTokens != 19 || !strings.Contains(string(finish.Usage.Raw), `"thinking_tokens":3`) {
		t.Fatalf("usage = %#v", finish.Usage)
	}
	if source.SourceType != "source" || source.ID != "source" || source.URL != "https://source.example" || source.Title != "Source" || source.MediaType != "text/html" || source.Filename != "source.html" {
		t.Fatalf("source = %#v", source)
	}
	if len(toolResults) != 2 {
		t.Fatalf("tool results = %#v", toolResults)
	}
	search := toolResults[0]
	if search.Type != "web_search_tool_result" || search.ToolCallID != "search" || !search.ProviderExecuted || len(search.Result) != 1 {
		t.Fatalf("web search result = %#v", search)
	}
	webResult, ok := search.Result[0].(WebSearchResult)
	if !ok || webResult.Type != "web_search_result" || webResult.URL != "https://example.com" || webResult.EncryptedContent != "cipher" {
		t.Fatalf("web search payload = %#v", search.Result)
	}
	code := toolResults[1]
	if code.Type != "code_execution_tool_result" || code.ToolCallID != "code" || !code.ProviderExecuted || len(code.Result) != 1 {
		t.Fatalf("code execution result = %#v", code)
	}
	codeResult, ok := code.Result[0].(CodeExecutionResult)
	if !ok || codeResult.Type != "code_execution_result" || codeResult.Stdout != "ok" || codeResult.ReturnCode != 0 {
		t.Fatalf("code execution payload = %#v", code.Result)
	}
	wantOrder := []string{"anthropic.StreamStart", "anthropic.StreamResponseMetadata", "anthropic.StreamTextStart", "anthropic.StreamTextDelta", "anthropic.StreamTextEnd", "anthropic.StreamReasoningStart", "anthropic.StreamReasoningDelta", "anthropic.StreamReasoningDelta", "anthropic.StreamReasoningEnd", "anthropic.StreamToolInputStart", "anthropic.StreamToolInputDelta", "anthropic.StreamToolInputEnd", "anthropic.StreamToolCall", "anthropic.StreamSource", "anthropic.StreamToolResult", "anthropic.StreamToolResult", "anthropic.StreamFinish"}
	if strings.Join(order, ",") != strings.Join(wantOrder, ",") {
		t.Fatalf("part order = %#v\nwant = %#v", order, wantOrder)
	}
}

func TestInvalidProviderToolFailsBeforeRequestAndToolInputNormalizes(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	_, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{MaxTokens: 1, Tools: []Tool{{ID: "anthropic.future_tool"}}}, false)
	var construction *RequestConstructionError
	if !errors.As(err, &construction) || construction.ToolIndex != 0 || construction.ToolID != "anthropic.future_tool" {
		t.Fatalf("error = %#v", err)
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{ToolCallContent{ToolCallID: "call", ToolName: "local", Input: nil}}}})
	got, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"id":"call","input":{},"name":"local","type":"tool_use"}` {
		t.Fatalf("normalized tool call = %s", got)
	}
}

func TestUnknownProviderToolPublicCallsFailBeforeTransport(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := "generate"
		if stream {
			name = "stream"
		}
		t.Run(name, func(t *testing.T) {
			calls := 0
			model := CreateAnthropic(ProviderSettings{Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				calls++
				return nil, errors.New("unexpected transport call")
			}}}).Model("claude-3-haiku-20240307")
			var err error
			if stream {
				_, err = model.DoStream(context.Background(), StreamOptions{Tools: []Tool{{ID: "anthropic.unknown"}}})
			} else {
				_, err = model.DoGenerate(context.Background(), GenerateOptions{Tools: []Tool{{ID: "anthropic.unknown"}}})
			}
			var construction *RequestConstructionError
			if !errors.As(err, &construction) || construction.ToolIndex != 0 || construction.ToolID != "anthropic.unknown" {
				t.Fatalf("error = %#v", err)
			}
			if calls != 0 {
				t.Fatalf("transport calls = %d, want 0", calls)
			}
		})
	}
}

func TestBetweenToolsThinkingBuildsWireTypeAndClampsEffort(t *testing.T) {
	thinking, warnings := buildThinking(&ThinkingConfig{Type: ThinkingTypeBetweenTools}, intPtr(100), nil, nil, nil)
	if thinking == nil || thinking.Type != "between_tools" || len(warnings) != 0 {
		t.Fatalf("thinking = %#v warnings = %#v", thinking, warnings)
	}

	for _, effort := range []string{"xhigh", "max"} {
		t.Run("clamp_"+effort, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeBetweenTools}, Effort: effort}).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{}, false)
			if req.Thinking == nil || req.Thinking.Type != "between_tools" {
				t.Fatalf("thinking = %#v", req.Thinking)
			}
			if req.OutputConfig == nil || req.OutputConfig.Effort != "high" {
				t.Fatalf("output_config = %#v", req.OutputConfig)
			}
			if len(warnings) != 1 || warnings[0].Type != "compatibility" || !strings.Contains(warnings[0].Message, effort) {
				t.Fatalf("warnings = %#v", warnings)
			}
		})
	}

	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5", ModelOptions{Thinking: &ThinkingConfig{Type: ThinkingTypeBetweenTools}, Effort: "high"}).(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{}, false)
	if req.OutputConfig == nil || req.OutputConfig.Effort != "high" || len(warnings) != 0 {
		t.Fatalf("request = %#v warnings = %#v", req, warnings)
	}
}

func TestToolChoiceNonePassthroughAndForcedUseFallback(t *testing.T) {
	rejecting := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
	req, warnings := rejecting.buildRequest(GenerateOptions{
		Tools:      []Tool{{Name: "weather"}},
		ToolChoice: &ToolChoice{Type: "none"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "none" {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(req.Tools) != 1 || len(warnings) != 0 {
		t.Fatalf("tools = %#v warnings = %#v", req.Tools, warnings)
	}

	req, warnings = rejecting.buildRequest(GenerateOptions{ToolChoice: &ToolChoice{Type: "any"}}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("warnings = %#v", warnings)
	}

	req, warnings = rejecting.buildRequest(GenerateOptions{
		Tools:      []Tool{{Name: "keep"}, {Name: "drop"}},
		ToolChoice: &ToolChoice{Type: "tool", Name: "keep"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "keep" {
		t.Fatalf("tools = %#v", req.Tools)
	}
	if len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("warnings = %#v", warnings)
	}

	permissive := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	req, warnings = permissive.buildRequest(GenerateOptions{
		Tools:      []Tool{{Name: "weather"}},
		ToolChoice: &ToolChoice{Type: "required", Name: "weather"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "tool" || req.ToolChoice.Name != "weather" {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(warnings) != 0 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestManualThinkingForcedToolUseFallback(t *testing.T) {
	permissive := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	hasThinkingFallbackWarning := func(warnings []Warning) bool {
		for _, warning := range warnings {
			if warning.Type == "compatibility" && strings.Contains(warning.Message, "not supported with this model or thinking configuration") {
				return true
			}
		}
		return false
	}

	req, warnings := permissive.buildRequest(GenerateOptions{
		Thinking:   &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
		Tools:      []Tool{{Name: "weather"}, {Name: "time"}},
		ToolChoice: &ToolChoice{Type: "required", DisableParallelToolUse: true},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" || !req.ToolChoice.DisableParallelToolUse {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(req.Tools) != 2 || !hasThinkingFallbackWarning(warnings) {
		t.Fatalf("tools = %#v warnings = %#v", req.Tools, warnings)
	}

	req, warnings = permissive.buildRequest(GenerateOptions{
		Thinking:   &ThinkingConfig{Type: ThinkingTypeEnabled},
		Tools:      []Tool{{Name: "weather"}, {Name: "time"}},
		ToolChoice: &ToolChoice{Type: "tool", Name: "weather"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "weather" {
		t.Fatalf("tools = %#v", req.Tools)
	}
	if !hasThinkingFallbackWarning(warnings) {
		t.Fatalf("warnings = %#v", warnings)
	}

	// Named tool matched nothing: keep original tools alongside auto fallback.
	req, warnings = permissive.buildRequest(GenerateOptions{
		Thinking:   &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
		Tools:      []Tool{{Name: "weather"}, {Name: "time"}},
		ToolChoice: &ToolChoice{Type: "tool", Name: "missing"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" || len(req.Tools) != 2 || !hasThinkingFallbackWarning(warnings) {
		t.Fatalf("tool_choice = %#v tools = %#v warnings = %#v", req.ToolChoice, req.Tools, warnings)
	}

	for _, thinkingType := range []ThinkingType{ThinkingTypeAdaptive, ThinkingTypeBetweenTools} {
		t.Run("preserved_"+string(thinkingType), func(t *testing.T) {
			req, warnings := permissive.buildRequest(GenerateOptions{
				Thinking:   &ThinkingConfig{Type: thinkingType},
				Tools:      []Tool{{Name: "weather"}},
				ToolChoice: &ToolChoice{Type: "required"},
			}, false)
			if req.Thinking == nil || req.Thinking.Type != string(thinkingType) {
				t.Fatalf("thinking = %#v", req.Thinking)
			}
			if req.ToolChoice == nil || (req.ToolChoice.Type != "required" && req.ToolChoice.Type != "any") {
				t.Fatalf("tool_choice = %#v", req.ToolChoice)
			}
			if len(warnings) != 0 {
				t.Fatalf("warnings = %#v", warnings)
			}
		})
	}

	req, warnings = permissive.buildRequest(GenerateOptions{
		Tools:      []Tool{{Name: "weather"}},
		ToolChoice: &ToolChoice{Type: "required"},
	}, false)
	if req.ToolChoice == nil || (req.ToolChoice.Type != "required" && req.ToolChoice.Type != "any") {
		t.Fatalf("tool_choice = %#v", req.ToolChoice)
	}
	if len(warnings) != 0 {
		t.Fatalf("warnings = %#v", warnings)
	}
}

func TestNewProviderToolWireDeclarations(t *testing.T) {
	one, tokens := 1, 2048
	useCache := true
	citations := &CitationsConfig{Enabled: true}
	tests := []struct {
		tool Tool
		want string
	}{
		{Tool{ID: "anthropic.computer_toolset_20260801", Configs: map[string]MCPToolConfig{"member": {Enabled: boolPtr(true)}}}, `{"type":"computer_toolset_20260801","configs":{"member":{"enabled":true}}}`},
		{Tool{ID: "anthropic.web_fetch_20260318", MaxUses: &one, AllowedDomains: []string{"allowed.example"}, BlockedDomains: []string{"blocked.example"}, Citations: citations, MaxContentTokens: &tokens, UseCache: &useCache, ResponseInclusion: "citations"}, `{"name":"web_fetch","type":"web_fetch_20260318","max_uses":1,"allowed_domains":["allowed.example"],"blocked_domains":["blocked.example"],"citations":{"enabled":true},"max_content_tokens":2048,"use_cache":true,"response_inclusion":"citations"}`},
		{Tool{ID: "anthropic.web_search_20260318", MaxUses: &one, ResponseInclusion: "citations"}, `{"name":"web_search","type":"web_search_20260318","max_uses":1,"response_inclusion":"citations"}`},
	}
	for _, tt := range tests {
		wire, replaySafe, err := toolsToWire([]Tool{tt.tool})
		if err != nil {
			t.Fatalf("%s: %v", tt.tool.ID, err)
		}
		if replaySafe {
			t.Fatalf("%s marked replay safe", tt.tool.ID)
		}
		got, err := json.Marshal(wire[0])
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != tt.want {
			t.Fatalf("%s = %s, want %s", tt.tool.ID, got, tt.want)
		}
	}
}

func TestToolsetMemberInputWrapsAction(t *testing.T) {
	tools := []Tool{{Type: "computer_toolset_20260801"}}
	result, err := parseGenerateResponse([]byte(`{"content":[{"type":"tool_use","id":"c1","name":"screenshot","input":{"x":1},"toolset_name":"computer"}]}`), tools)
	if err != nil {
		t.Fatal(err)
	}
	call := result.Content[0].(ToolCallContent)
	if call.ToolsetName != "computer" || string(call.Input) != `{"action":"screenshot","x":1}` {
		t.Fatalf("call = %#v input = %s", call, call.Input)
	}

	result, err = parseGenerateResponse([]byte(`{"content":[{"type":"tool_use","id":"c2","name":"screenshot","toolset_name":"computer"}]}`), tools)
	if err != nil {
		t.Fatal(err)
	}
	call = result.Content[0].(ToolCallContent)
	if string(call.Input) != `{"action":"screenshot"}` {
		t.Fatalf("nil input = %s", call.Input)
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{ToolCallContent{ToolCallID: "c1", ToolName: "member", Input: json.RawMessage(`{"x":1}`), ToolsetName: "toolset"}}}})
	got, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"id":"c1","input":{"x":1},"name":"member","toolset_name":"toolset","type":"tool_use"}` {
		t.Fatalf("replay = %s", got)
	}
}

func TestFallbackContentSurfaced(t *testing.T) {
	result, err := parseGenerateResponse([]byte(`{"content":[{"type":"fallback","from":{"model":"claude-opus-4-6"},"to":{"model":"claude-sonnet-4-6"}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	fallback, ok := result.Content[0].(FallbackContent)
	if !ok || fallback.FromModel != "claude-opus-4-6" || fallback.ToModel != "claude-sonnet-4-6" {
		t.Fatalf("content = %#v", result.Content)
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{FallbackContent{FromModel: "claude-opus-4-6", ToModel: "claude-sonnet-4-6"}}}})
	got, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"from":{"model":"claude-opus-4-6"},"to":{"model":"claude-sonnet-4-6"},"type":"fallback"}` {
		t.Fatalf("replay = %s", got)
	}
}

func TestCompactionSignatureSurfaced(t *testing.T) {
	result, err := parseGenerateResponse([]byte(`{"content":[{"type":"compaction","content":"compact","signature":"sig"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	compaction, ok := result.Content[0].(CompactionContent)
	if !ok || compaction.Text != "compact" || compaction.Signature != "sig" {
		t.Fatalf("content = %#v", result.Content)
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{CompactionContent{Text: "compact", Signature: "sig"}}}})
	got, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"signature":"sig","text":"compact","type":"compaction"}` {
		t.Fatalf("replay = %s", got)
	}
}

func TestResponseMetadataSafeguardAndInputTransformations(t *testing.T) {
	body := []byte(`{"content":[],"input_transformations":[{"type":"search_replacement","path":"messages.0","reason":"redacted"}],"safeguard_results":[{"type":"jailbreak","status":{"blocked":true}}]}`)
	result, err := parseGenerateResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	transformations, ok := result.MessageMetadata["input_transformations"].([]InputTransformation)
	if !ok || len(transformations) != 1 || transformations[0] != (InputTransformation{Type: "search_replacement", Path: "messages.0", Reason: "redacted"}) {
		t.Fatalf("input_transformations = %#v", result.MessageMetadata["input_transformations"])
	}
	safeguards, ok := result.MessageMetadata["safeguard_results"].([]SafeguardResult)
	if !ok || len(safeguards) != 1 || safeguards[0].Type != "jailbreak" || string(safeguards[0].Status) != `{"blocked":true}` {
		t.Fatalf("safeguard_results = %#v", result.MessageMetadata["safeguard_results"])
	}
}

func TestSystemClearAtAndEffortInlineMessage(t *testing.T) {
	system, messages := convertPrompt([]Message{SystemMessage{Effort: "high"}})
	if len(system) != 0 {
		t.Fatalf("system = %#v", system)
	}
	if len(messages) != 1 || messages[0].Role != "system" || len(messages[0].Content) != 0 || messages[0].OutputConfig == nil || messages[0].OutputConfig.Effort != "high" {
		t.Fatalf("messages = %#v", messages)
	}

	system, messages = convertPrompt([]Message{
		SystemMessage{Content: "system"},
		SystemMessage{Content: "inline", ClearAt: "before_thinking", Effort: "high"},
	})
	if len(system) != 1 || system[0].Text != "system" {
		t.Fatalf("system = %#v", system)
	}
	if len(messages) != 1 || messages[0].Role != "system" || messages[0].ClearAt != "before_thinking" || messages[0].OutputConfig == nil || messages[0].OutputConfig.Effort != "high" || len(messages[0].Content) != 1 || messages[0].Content[0].Text != "inline" {
		t.Fatalf("messages = %#v", messages)
	}
	got, err := json.Marshal(messages[0])
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"role":"system","content":[{"text":"inline","type":"text"}],"clear_at":"before_thinking","output_config":{"effort":"high"}}` {
		t.Fatalf("message = %s", got)
	}
}

func TestFallbackReplayRoundTrip(t *testing.T) {
	blocks := convertAssistantContent([]AssistantContent{FallbackContent{FromModel: "claude-opus-4-1", ToModel: "claude-sonnet-4-6"}})
	if len(blocks) != 1 || blocks[0].Type != "fallback" || blocks[0].From == nil || blocks[0].From.Model != "claude-opus-4-1" || blocks[0].To == nil || blocks[0].To.Model != "claude-sonnet-4-6" {
		t.Fatalf("blocks = %#v", blocks)
	}
	parsed, err := parseContentBlocks(blocks)
	if err != nil {
		t.Fatal(err)
	}
	fallback, ok := parsed[0].(FallbackContent)
	if !ok || fallback.FromModel != "claude-opus-4-1" || fallback.ToModel != "claude-sonnet-4-6" {
		t.Fatalf("parsed = %#v", parsed)
	}

	empty := convertAssistantContent([]AssistantContent{FallbackContent{}})[0]
	if empty.From != nil || empty.To != nil {
		t.Fatalf("empty fallback endpoints = %#v/%#v", empty.From, empty.To)
	}
	got, err := json.Marshal(empty)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(got), `"from"`) || strings.Contains(string(got), `"to"`) {
		t.Fatalf("empty fallback serializes endpoints: %s", got)
	}
}

func TestCompactionSignatureReplay(t *testing.T) {
	blocks := convertAssistantContent([]AssistantContent{CompactionContent{Text: "summary", Signature: "sig"}})
	if len(blocks) != 1 || blocks[0].Type != "compaction" || blocks[0].Text != "summary" || blocks[0].Signature != "sig" {
		t.Fatalf("blocks = %#v", blocks)
	}
	parsed, err := parseContentBlocks(blocks)
	if err != nil {
		t.Fatal(err)
	}
	compaction, ok := parsed[0].(CompactionContent)
	if !ok || compaction.Text != "summary" || compaction.Signature != "sig" {
		t.Fatalf("parsed = %#v", parsed)
	}
}

func TestToolsetMemberStreamInput(t *testing.T) {
	tools := []Tool{{Type: "computer_toolset_20260801"}}
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	sse := prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"call","name":"screenshot","toolset_name":"computer","input":{"x":1}}}`) +
		event("content_block_stop", `{"index":0}`) + event("message_stop", `{}`)
	var call *StreamToolCall
	for _, part := range parseStreamWithTools(t, sse, tools) {
		if c, ok := part.(StreamToolCall); ok {
			call = &c
		}
	}
	if call == nil {
		t.Fatal("no StreamToolCall")
	}
	if call.ToolsetName != "computer" {
		t.Fatalf("toolset = %q", call.ToolsetName)
	}
	var input map[string]any
	if err := json.Unmarshal(call.Input, &input); err != nil || input["action"] != "screenshot" || input["x"] != float64(1) {
		t.Fatalf("input = %s", call.Input)
	}

	parsed, err := parseContentBlocks([]apiContentBlock{{Type: "tool_use", ID: "call", Name: "screenshot", ToolsetName: "computer", Input: map[string]any{"action": "custom", "x": 1}}}, tools)
	if err != nil {
		t.Fatal(err)
	}
	member, ok := parsed[0].(ToolCallContent)
	if !ok {
		t.Fatalf("parsed = %#v", parsed)
	}
	input = nil
	if err := json.Unmarshal(member.Input, &input); err != nil || input["action"] != "screenshot" {
		t.Fatalf("model-supplied action not overwritten with member name: %s", member.Input)
	}

	parsed, err = parseContentBlocks([]apiContentBlock{{Type: "tool_use", ID: "call", Name: "screenshot", ToolsetName: "computer", Input: "just-a-string"}}, tools)
	if err == nil || parsed != nil {
		t.Fatalf("non-object input accepted: %#v, err = %v", parsed, err)
	}
}

func parseStreamWithTools(t *testing.T, sse string, tools []Tool) []StreamPart {
	t.Helper()
	out := make(chan StreamPart, 32)
	parseSSEStreamWithTools(context.Background(), strings.NewReader(sse), out, nil, defaultMaxResponseBodyBytes, streamErrorMetadata{}, tools)
	close(out)
	var parts []StreamPart
	for part := range out {
		parts = append(parts, part)
	}
	return parts
}

func TestValidateToolsetMember(t *testing.T) {
	wantMembers := []string{
		"screenshot", "zoom", "left_click", "right_click", "middle_click", "double_click", "triple_click",
		"left_click_drag", "mouse_move", "left_mouse_down", "left_mouse_up", "cursor_position",
		"scroll", "type", "key", "hold_key", "wait",
	}
	if len(computerToolset20260801Members) != len(wantMembers) {
		t.Fatalf("allowlist length = %d, want %d", len(computerToolset20260801Members), len(wantMembers))
	}
	for i, member := range wantMembers {
		if computerToolset20260801Members[i] != member {
			t.Fatalf("allowlist[%d] = %q, want %q", i, computerToolset20260801Members[i], member)
		}
	}

	computerTools := func(configs map[string]MCPToolConfig) []Tool {
		return []Tool{
			{Name: "custom", InputSchema: map[string]any{"type": "object"}},
			{Type: "computer_toolset_20260801", Configs: configs},
		}
	}

	for _, member := range wantMembers {
		if err := validateToolsetMember("computer", member, computerTools(nil)); err != nil {
			t.Fatalf("member %q with default config failed: %v", member, err)
		}
	}
	if err := validateToolsetMember("computer", "screenshot", computerTools(map[string]MCPToolConfig{
		"screenshot": {Enabled: boolPtr(true)},
		"left_click": {Enabled: boolPtr(false)},
	})); err != nil {
		t.Fatalf("explicitly enabled member failed: %v", err)
	}
	if err := validateToolsetMember("computer", "wait", computerTools(map[string]MCPToolConfig{
		"wait": {Enabled: nil},
	})); err != nil {
		t.Fatalf("member with nil enabled failed: %v", err)
	}

	failures := []struct {
		name       string
		toolset    string
		member     string
		tools      []Tool
		wantErrMsg string
	}{
		{"wrong toolset name", "bash", "screenshot", computerTools(nil), "Received an unavailable toolset member: bash.screenshot."},
		{"empty toolset name", "", "screenshot", computerTools(nil), "Received an unavailable toolset member: .screenshot."},
		{"unknown member", "computer", "teleport", computerTools(nil), "Received an unavailable toolset member: computer.teleport."},
		{"nil tools", "computer", "screenshot", nil, "Received an unavailable toolset member: computer.screenshot."},
		{"toolset not declared", "computer", "screenshot", []Tool{{ID: "anthropic.computer_20251124", Type: "computer_20251124"}}, "Received an unavailable toolset member: computer.screenshot."},
		{"disabled member", "computer", "screenshot", computerTools(map[string]MCPToolConfig{"screenshot": {Enabled: boolPtr(false)}}), "Received an unavailable toolset member: computer.screenshot."},
	}
	for _, tt := range failures {
		t.Run(tt.name, func(t *testing.T) {
			err := validateToolsetMember(tt.toolset, tt.member, tt.tools)
			if err == nil || err.Error() != tt.wantErrMsg {
				t.Fatalf("err = %v, want %q", err, tt.wantErrMsg)
			}
			var dataErr *InvalidResponseDataError
			if !errors.As(err, &dataErr) {
				t.Fatalf("err type = %T, want *InvalidResponseDataError", err)
			}
		})
	}
}

func TestToolsetMemberValidationGenerate(t *testing.T) {
	enabled := true
	disabled := false
	declared := []Tool{{Type: "computer_toolset_20260801"}}

	cases := []struct {
		name      string
		toolset   string
		member    string
		inputJSON string
		tools     []Tool
		wantErr   string
	}{
		{name: "valid screenshot", toolset: "computer", member: "screenshot", inputJSON: `{"coordinate":[10,20]}`, tools: declared},
		{name: "valid explicitly enabled member", toolset: "computer", member: "screenshot", inputJSON: `{}`, tools: []Tool{{Type: "computer_toolset_20260801", Configs: map[string]MCPToolConfig{"screenshot": {Enabled: &enabled}, "left_click": {Enabled: &disabled}}}}},
		{name: "unknown member", toolset: "computer", member: "unknown_action", inputJSON: `{}`, tools: declared, wantErr: "Received an unavailable toolset member: computer.unknown_action."},
		{name: "disabled member", toolset: "computer", member: "screenshot", inputJSON: `{}`, tools: []Tool{{Type: "computer_toolset_20260801", Configs: map[string]MCPToolConfig{"screenshot": {Enabled: &disabled}}}}, wantErr: "Received an unavailable toolset member: computer.screenshot."},
		{name: "wrong toolset name", toolset: "other_toolset", member: "screenshot", inputJSON: `{}`, tools: declared, wantErr: "Received an unavailable toolset member: other_toolset.screenshot."},
		{name: "toolset undeclared nil tools", toolset: "computer", member: "screenshot", inputJSON: `{}`, tools: nil, wantErr: "Received an unavailable toolset member: computer.screenshot."},
		{name: "toolset undeclared other tools", toolset: "computer", member: "screenshot", inputJSON: `{}`, tools: []Tool{{Name: "local_fn"}}, wantErr: "Received an unavailable toolset member: computer.screenshot."},
		{name: "string input", toolset: "computer", member: "screenshot", inputJSON: `"just-a-string"`, tools: declared, wantErr: "Invalid toolset member input: expected an object."},
		{name: "array input", toolset: "computer", member: "screenshot", inputJSON: `[1,2]`, tools: declared, wantErr: "Invalid toolset member input: expected an object."},
		{name: "number input", toolset: "computer", member: "screenshot", inputJSON: `42`, tools: declared, wantErr: "Invalid toolset member input: expected an object."},
		{name: "bool input", toolset: "computer", member: "screenshot", inputJSON: `true`, tools: declared, wantErr: "Invalid toolset member input: expected an object."},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c1","name":` + mustJSONString(t, tc.member) + `,"toolset_name":` + mustJSONString(t, tc.toolset) + `,"input":` + tc.inputJSON + `}]}`
			result, err := parseGenerateResponse([]byte(body), tc.tools)
			assertToolsetMemberResult(t, result, err, tc.wantErr, tc.toolset, tc.member)

			// End-to-end DoGenerate must pass request tools into response parsing.
			fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				return jsonResponse(200, body), nil
			}}
			model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-sonnet-5")
			result, err = model.DoGenerate(t.Context(), GenerateOptions{Tools: tc.tools, MaxTokens: 64})
			assertToolsetMemberResult(t, result, err, tc.wantErr, tc.toolset, tc.member)
		})
	}

	// Non-toolset tool calls keep existing behavior, even with non-object input.
	parsed, err := parseContentBlocks([]apiContentBlock{{Type: "tool_use", ID: "c9", Name: "custom_tool", Input: "plain"}}, declared)
	if err != nil || len(parsed) != 1 || string(parsed[0].(ToolCallContent).Input) != `"plain"` {
		t.Fatalf("non-toolset tool call changed: %#v, err = %v", parsed, err)
	}
}

func assertToolsetMemberResult(t *testing.T, result *GenerateResult, err error, wantErr, toolset, member string) {
	t.Helper()
	if wantErr != "" {
		if err == nil {
			t.Fatalf("expected error %q, got result %#v", wantErr, result)
		}
		var dataErr *InvalidResponseDataError
		if !errors.As(err, &dataErr) {
			t.Fatalf("err type = %T, want *InvalidResponseDataError (%v)", err, err)
		}
		if dataErr.Error() != wantErr {
			t.Fatalf("err = %q, want %q", dataErr.Error(), wantErr)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	call, ok := result.Content[0].(ToolCallContent)
	if !ok {
		t.Fatalf("content = %#v", result.Content)
	}
	var input map[string]any
	if err := json.Unmarshal(call.Input, &input); err != nil || input["action"] != member || call.ToolsetName != toolset {
		t.Fatalf("call = %#v, input = %s, err = %v", call, call.Input, err)
	}
}

func mustJSONString(t *testing.T, value string) string {
	t.Helper()
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestToolsetMemberValidationStream(t *testing.T) {
	enabled := true
	disabled := false
	declared := []Tool{{Type: "computer_toolset_20260801"}}
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)

	cases := []struct {
		name       string
		blocks     string
		tools      []Tool
		wantErr    string
		wantMember string
	}{
		{
			name: "valid streamed screenshot with deltas",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"coordinate\":"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"[3,4]}"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:      declared,
			wantMember: "screenshot",
		},
		{
			name: "explicitly enabled member passes",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:      []Tool{{Type: "computer_toolset_20260801", Configs: map[string]MCPToolConfig{"screenshot": {Enabled: &enabled}, "left_click": {Enabled: &disabled}}}},
			wantMember: "screenshot",
		},
		{
			name: "unknown member rejected at content_block_start",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"bogus","toolset_name":"computer"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Received an unavailable toolset member: computer.bogus.",
		},
		{
			name: "disabled member rejected at content_block_start",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"left_click","toolset_name":"computer"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   []Tool{{Type: "computer_toolset_20260801", Configs: map[string]MCPToolConfig{"left_click": {Enabled: &disabled}}}},
			wantErr: "Received an unavailable toolset member: computer.left_click.",
		},
		{
			name: "wrong toolset name rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"mcp"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Received an unavailable toolset member: mcp.screenshot.",
		},
		{
			name: "toolset undeclared rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   nil,
			wantErr: "Received an unavailable toolset member: computer.screenshot.",
		},
		{
			name: "string input via deltas rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"\"just-a-string\""}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Invalid toolset member input: expected an object.",
		},
		{
			name: "array input via deltas rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"[1,2]"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Invalid toolset member input: expected an object.",
		},
		{
			name: "non-object initial input rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":"bad"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Invalid toolset member input: expected an object.",
		},
		{
			name: "malformed JSON input rejected",
			blocks: event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
				event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{broken"}}`) +
				event("content_block_stop", `{"index":0}`),
			tools:   declared,
			wantErr: "Invalid toolset member input JSON.",
		},
	}

	sseTail := event("message_delta", `{"delta":{"stop_reason":"tool_use"}}`) + event("message_stop", `{}`)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sse := prefix + tc.blocks + sseTail
			parts := parseStreamWithTools(t, sse, tc.tools)
			if tc.wantErr != "" {
				assertStreamValidationError(t, parts, tc.wantErr)
				return
			}
			var calls []StreamToolCall
			for _, part := range parts {
				switch p := part.(type) {
				case StreamToolCall:
					calls = append(calls, p)
				case StreamError:
					t.Fatalf("unexpected stream error: %v", p.Err)
				}
			}
			if len(calls) != 1 {
				t.Fatalf("StreamToolCall count = %d, want 1 (parts = %#v)", len(calls), parts)
			}
			var input map[string]any
			if err := json.Unmarshal(calls[0].Input, &input); err != nil || input["action"] != tc.wantMember {
				t.Fatalf("input = %s, err = %v", calls[0].Input, err)
			}
			if tc.name == "valid streamed screenshot with deltas" {
				coord, ok := input["coordinate"].([]any)
				if !ok || len(coord) != 2 || coord[0] != float64(3) {
					t.Fatalf("coordinate not merged: %s", calls[0].Input)
				}
			}

			// End-to-end DoStream must pass request tools into the stream parser.
			fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				return textResponse(200, sse), nil
			}}
			model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-sonnet-5")
			stream, err := model.DoStream(t.Context(), StreamOptions{Tools: tc.tools, MaxTokens: 64})
			if err != nil {
				t.Fatal(err)
			}
			defer stream.Cancel()
			var streamed []StreamPart
			for part := range stream.Stream {
				streamed = append(streamed, part)
			}
			gotCall := false
			for _, part := range streamed {
				if _, ok := part.(StreamToolCall); ok {
					gotCall = true
				}
			}
			if !gotCall {
				t.Fatalf("DoStream emitted no StreamToolCall: %#v", streamed)
			}
		})
	}

	t.Run("invalid member in message_start content rejected", func(t *testing.T) {
		msgStart := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"c1","name":"nope","toolset_name":"computer","input":{}}]}}`)
		assertStreamValidationError(t, parseStreamWithTools(t, msgStart+sseTail, declared), "Received an unavailable toolset member: computer.nope.")

		validMsgStart := event("message_start", `{"message":{"id":"m","model":"c","content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":{"x":1}}]}}`)
		parts := parseStreamWithTools(t, validMsgStart+sseTail, declared)
		gotCall := false
		for _, part := range parts {
			if _, ok := part.(StreamToolCall); ok {
				gotCall = true
			}
		}
		if !gotCall {
			t.Fatalf("valid message_start toolset call rejected: %#v", parts)
		}
	})

	// End-to-end DoStream for a failing streamed toolset call.
	t.Run("DoStream surfaces validation error", func(t *testing.T) {
		sse := prefix + event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
			event("content_block_stop", `{"index":0}`) + sseTail
		fetcher := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return textResponse(200, sse), nil
		}}
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-sonnet-5")
		stream, err := model.DoStream(t.Context(), StreamOptions{
			Tools:     []Tool{{Type: "computer_toolset_20260801", Configs: map[string]MCPToolConfig{"screenshot": {Enabled: &disabled}}}},
			MaxTokens: 64,
		})
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Cancel()
		var parts []StreamPart
		for part := range stream.Stream {
			parts = append(parts, part)
		}
		assertStreamValidationError(t, parts, "Received an unavailable toolset member: computer.screenshot.")
	})
}

func assertStreamValidationError(t *testing.T, parts []StreamPart, wantMsg string) {
	t.Helper()
	for _, part := range parts {
		if call, ok := part.(StreamToolCall); ok {
			t.Fatalf("StreamToolCall emitted despite validation failure: %#v", call)
		}
	}
	last := parts[len(parts)-1]
	streamErr, ok := last.(StreamError)
	if !ok {
		t.Fatalf("last part = %#v, want StreamError", last)
	}
	var dataErr *InvalidResponseDataError
	if !errors.As(streamErr.Err, &dataErr) {
		t.Fatalf("stream error chain = %v (%T), want *InvalidResponseDataError", streamErr.Err, streamErr.Err)
	}
	if dataErr.Error() != wantMsg {
		t.Fatalf("validation error = %q, want %q", dataErr.Error(), wantMsg)
	}
}

func TestCitationSuppressionParity(t *testing.T) {
	textWithCitation := apiContentBlock{Type: "text", Text: "answer", Citations: []Citation{{Type: "web_search_result_location", URL: "https://example.com", Title: "Example"}}}
	withResults, err := parseContentBlocks([]apiContentBlock{textWithCitation, {Type: "web_search_tool_result", ToolUseID: "t", Content: []apiContentBlock{{Type: "web_search_result", URL: "https://example.com"}}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range withResults {
		if source, ok := item.(SourceContent); ok {
			t.Fatalf("generate emitted source despite results: %#v", source)
		}
	}
	withoutResults, err := parseContentBlocks([]apiContentBlock{textWithCitation})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, item := range withoutResults {
		if source, ok := item.(SourceContent); ok && source.URL == "https://example.com" {
			found = true
		}
	}
	if !found {
		t.Fatalf("generate suppressed source without results: %#v", withoutResults)
	}

	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`)
	sseWithResults := prefix +
		event("content_block_start", `{"index":0,"content_block":{"type":"web_search_tool_result","tool_use_id":"t","content":[{"type":"web_search_result","url":"https://example.com"}]}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_start", `{"index":1,"content_block":{"type":"text"}}`) +
		event("content_block_delta", `{"index":1,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com"}}}`) +
		event("content_block_stop", `{"index":1}`) + event("message_stop", `{}`)
	for _, part := range parseStream(t, sseWithResults) {
		if source, ok := part.(StreamSource); ok && source.SourceType == "url" {
			t.Fatalf("stream emitted citation source despite results: %#v", source)
		}
	}

	sseBareSource := prefix +
		event("content_block_start", `{"index":0,"content_block":{"type":"web_search_result","url":"https://example.com"}}`) +
		event("content_block_stop", `{"index":0}`) +
		event("content_block_start", `{"index":1,"content_block":{"type":"text"}}`) +
		event("content_block_delta", `{"index":1,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com"}}}`) +
		event("content_block_stop", `{"index":1}`) + event("message_stop", `{}`)
	found = false
	for _, part := range parseStream(t, sseBareSource) {
		if source, ok := part.(StreamSource); ok && source.SourceType == "url" && source.URL == "https://example.com" {
			found = true
		}
	}
	if !found {
		t.Fatal("stream suppressed citation source for bare web_search_result block")
	}
}

func TestFirstMessageSystemEffortClearAt(t *testing.T) {
	system, messages := convertPrompt([]Message{SystemMessage{Content: "sys", ClearAt: "before_thinking", Effort: "high"}})
	if len(system) != 1 || system[0].Text != "sys" {
		t.Fatalf("system = %#v", system)
	}
	if len(messages) != 1 || messages[0].Role != "system" || messages[0].ClearAt != "before_thinking" || messages[0].OutputConfig == nil || messages[0].OutputConfig.Effort != "high" || len(messages[0].Content) != 0 {
		t.Fatalf("messages = %#v", messages)
	}
}

func TestUnmatchedForcedFallbackToolName(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{
		Messages:   []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
		Tools:      []Tool{{Name: "weather"}},
		ToolChoice: &ToolChoice{Type: "tool", Name: "missing"},
	}, false)
	if req.ToolChoice == nil || req.ToolChoice.Type != "auto" {
		t.Fatalf("tool choice = %#v", req.ToolChoice)
	}
	if len(warnings) == 0 {
		t.Fatal("no fallback warning")
	}
	if len(req.Tools) != 1 || req.Tools[0].Name != "weather" {
		t.Fatalf("tools = %#v", req.Tools)
	}
}

func TestContentBlockStopRequiresObject(t *testing.T) {
	prefix := event("message_start", `{"message":{"id":"m","model":"c"}}`) +
		event("content_block_start", `{"index":0,"content_block":{"type":"text"}}`)
	for _, payload := range []string{`[0]`, `null`, `0`, `"index"`} {
		parts := parseStream(t, prefix+event("content_block_stop", payload))
		if _, ok := parts[len(parts)-1].(StreamError); !ok {
			t.Fatalf("payload %s parts = %#v", payload, parts)
		}
	}
}

func countMCPToolsets(tools []apiTool) int {
	count := 0
	for _, tool := range tools {
		if tool.Type == "mcp_toolset" {
			count++
		}
	}
	return count
}

func TestMCPConnectorBetaGatesToolsets(t *testing.T) {
	servers := []MCPServer{{Type: "url", Name: "server", URL: "https://mcp.example"}}
	for _, tc := range []struct {
		name         string
		providerHdr  http.Header
		anthropic    []string
		wantBeta     string
		wantExtra    string
		wantToolsets int
	}{
		{name: "explicit 2025-04-04", anthropic: []string{"mcp-client-2025-04-04"}, wantBeta: "mcp-client-2025-04-04", wantToolsets: 0},
		{name: "explicit 2025-11-20", anthropic: []string{"mcp-client-2025-11-20"}, wantBeta: "mcp-client-2025-11-20", wantToolsets: 1},
		{name: "comma separated explicit 2025-11-20", anthropic: []string{"foo,mcp-client-2025-11-20"}, wantBeta: "mcp-client-2025-11-20", wantExtra: "foo", wantToolsets: 1},
		{name: "default beta when none explicit", wantBeta: "mcp-client-2025-11-20", wantToolsets: 1},
		{name: "explicit 2025-04-04 via provider header", providerHdr: http.Header{"anthropic-beta": []string{"mcp-client-2025-04-04"}}, wantBeta: "mcp-client-2025-04-04", wantToolsets: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var header http.Header
			var rawBody []byte
			fetch := roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
				header = req.Header.Clone()
				rawBody, _ = io.ReadAll(req.Body)
				return jsonResponse(200, `{"id":"id","content":[],"usage":{}}`), nil
			}}
			model := CreateAnthropic(ProviderSettings{Headers: tc.providerHdr, Fetch: fetch}).Model("claude-3-haiku-20240307", ModelOptions{
				MCPServers:    servers,
				AnthropicBeta: tc.anthropic,
			})
			if _, err := model.DoGenerate(context.Background(), GenerateOptions{MaxTokens: 16}); err != nil {
				t.Fatal(err)
			}
			betas := header.Values("anthropic-beta")
			count := 0
			hasExtra := false
			for _, beta := range betas {
				if beta == tc.wantBeta {
					count++
				}
				if beta == tc.wantExtra && tc.wantExtra != "" {
					hasExtra = true
				}
				if tc.wantBeta != defaultMCPBeta && beta == defaultMCPBeta {
					t.Fatalf("unexpected default MCP beta in %v", betas)
				}
			}
			if count != 1 {
				t.Fatalf("want beta %q exactly once in %v", tc.wantBeta, betas)
			}
			if hasExtra != (tc.wantExtra != "") {
				t.Fatalf("comma-split companion beta %q presence = %v in %v", tc.wantExtra, hasExtra, betas)
			}
			var body apiMessagesRequest
			if err := json.Unmarshal(rawBody, &body); err != nil {
				t.Fatal(err)
			}
			if got := countMCPToolsets(body.Tools); got != tc.wantToolsets {
				t.Fatalf("mcp_toolset count = %d, want %d (tools = %#v)", got, tc.wantToolsets, body.Tools)
			}
		})
	}
}

func TestMCPBetaConflictFailsRequests(t *testing.T) {
	fetch := &captureFetcher{}
	model := CreateAnthropic(ProviderSettings{Fetch: fetch}).Model("claude-3-haiku-20240307", ModelOptions{
		MCPServers:    []MCPServer{{Name: "server"}},
		AnthropicBeta: []string{"mcp-client-2025-04-04", "mcp-client-2025-11-20"},
	})
	const wantMsg = "Select only one MCP connector beta across headers and anthropicBeta."
	if _, err := model.DoGenerate(context.Background(), GenerateOptions{MaxTokens: 16}); err == nil || !strings.Contains(err.Error(), wantMsg) {
		t.Fatalf("DoGenerate error = %v, want %q", err, wantMsg)
	}
	if _, err := model.DoStream(context.Background(), StreamOptions{MaxTokens: 16}); err == nil || !strings.Contains(err.Error(), wantMsg) {
		t.Fatalf("DoStream error = %v, want %q", err, wantMsg)
	}
	if fetch.request != nil {
		t.Fatal("conflicting request reached the transport")
	}

	conflictModel := CreateAnthropic(ProviderSettings{
		Headers: http.Header{"anthropic-beta": []string{"mcp-client-2025-04-04"}},
		Fetch:   fetch,
	}).Model("claude-3-haiku-20240307", ModelOptions{AnthropicBeta: []string{"mcp-client-2025-11-20"}})
	if _, err := conflictModel.DoGenerate(context.Background(), GenerateOptions{MaxTokens: 16}); err == nil || !strings.Contains(err.Error(), wantMsg) {
		t.Fatalf("DoGenerate header conflict error = %v, want %q", err, wantMsg)
	}
}

func TestMCPJSONResponseToolDisablesServers(t *testing.T) {
	schema := map[string]any{"type": "object", "properties": map[string]any{"answer": map[string]any{"type": "string"}}}
	for _, tc := range []struct {
		name       string
		toolChoice *ToolChoice
		wantOff    bool
	}{
		{name: "tool choice none", toolChoice: &ToolChoice{Type: "none"}, wantOff: true},
		{name: "named tool choice", toolChoice: &ToolChoice{Type: "tool", Name: "weather"}, wantOff: true},
		{name: "auto tool choice keeps allowlist", toolChoice: &ToolChoice{Type: "auto"}, wantOff: false},
		{name: "no tool choice keeps allowlist", toolChoice: nil, wantOff: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			originalConfig := &ToolConfiguration{Enabled: true, AllowedTools: []string{"lookup", "search"}}
			modelOpts := ModelOptions{
				StructuredOutputMode: StructuredOutputModeJSONTool,
				MCPServers:           []MCPServer{{Type: "url", Name: "catalog", URL: "https://mcp.example", ToolConfiguration: originalConfig}},
			}
			model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", modelOpts).(*anthropicLanguageModel)
			req, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens:        64,
				StructuredOutput: &StructuredOutput{Schema: schema},
				ToolChoice:       tc.toolChoice,
			}, false)
			if err != nil {
				t.Fatal(err)
			}
			// With default mcp-client-2025-11-20, restrictions are carried on
			// mcp_toolset entries and omitted from mcp_servers.tool_configuration.
			if req.MCPServers[0].ToolConfiguration != nil {
				t.Fatalf("server ToolConfiguration = %#v, want nil on mcp-client-2025-11-20", req.MCPServers[0].ToolConfiguration)
			}
			if len(req.Tools) != 2 || req.Tools[1].Type != "mcp_toolset" {
				t.Fatalf("expected json tool and mcp_toolset, got %#v", req.Tools)
			}
			toolset := req.Tools[1]
			if toolset.DefaultConfig == nil || toolset.DefaultConfig.Enabled == nil || *toolset.DefaultConfig.Enabled {
				t.Fatalf("toolset DefaultConfig = %#v, want enabled=false", toolset.DefaultConfig)
			}
			if tc.wantOff && len(toolset.Configs) != 0 {
				t.Fatalf("toolset Configs should be empty when disabled, got %#v", toolset.Configs)
			}
			if !tc.wantOff && len(toolset.Configs) != 2 {
				t.Fatalf("toolset Configs should keep allowlist, got %#v", toolset.Configs)
			}
			// Caller's config must never be mutated across calls.
			if originalConfig.Enabled != true || len(originalConfig.AllowedTools) != 2 {
				t.Fatalf("caller ToolConfiguration mutated: %#v", originalConfig)
			}
		})
	}

	t.Run("tool choice none without JSON tool still disables toolset", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{
			MCPServers: []MCPServer{{Name: "catalog", ToolConfiguration: &ToolConfiguration{AllowedTools: []string{"lookup"}}}},
		}).(*anthropicLanguageModel)
		req, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{MaxTokens: 16, ToolChoice: &ToolChoice{Type: "none"}}, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(req.Tools) != 1 || req.Tools[0].Type != "mcp_toolset" || req.Tools[0].DefaultConfig == nil || req.Tools[0].DefaultConfig.Enabled == nil || *req.Tools[0].DefaultConfig.Enabled || len(req.Tools[0].Configs) != 0 {
			t.Fatalf("toolset under tool_choice none = %#v", req.Tools)
		}
	})
}

func TestMCPAllowedToolsToolsetRegression(t *testing.T) {
	for _, cfg := range []*ToolConfiguration{
		{Enabled: true, AllowedTools: []string{"lookup"}},
		{AllowedTools: []string{"lookup"}},
	} {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", ModelOptions{
			MCPServers: []MCPServer{{Name: "catalog", ToolConfiguration: cfg}},
		}).(*anthropicLanguageModel)
		req, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{MaxTokens: 16}, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(req.Tools) != 1 || req.Tools[0].Type != "mcp_toolset" || req.Tools[0].DefaultConfig == nil || req.Tools[0].DefaultConfig.Enabled == nil || *req.Tools[0].DefaultConfig.Enabled {
			t.Fatalf("toolset DefaultConfig = %#v", req.Tools)
		}
		if enabled := req.Tools[0].Configs["lookup"].Enabled; enabled == nil || !*enabled {
			t.Fatalf("toolset Configs = %#v", req.Tools[0].Configs)
		}
	}
}

func TestNewModelIDConstants(t *testing.T) {
	if ModelClaudeFable52 != ModelID("claude-fable-5-2") {
		t.Fatalf("ModelClaudeFable52 = %q", ModelClaudeFable52)
	}
	if ModelClaudeOpus56 != ModelID("claude-opus-5-6") {
		t.Fatalf("ModelClaudeOpus56 = %q", ModelClaudeOpus56)
	}
	if ModelClaudeSonnet56 != ModelID("claude-sonnet-5-6") {
		t.Fatalf("ModelClaudeSonnet56 = %q", ModelClaudeSonnet56)
	}
}

// Always-on adaptive thinking (canBeDisabled: false, modes: ["adaptive"]),
// structured output, all five efforts, no sampling, no forced tool use.
var adaptiveAlwaysOnNoForcedToolUseCapabilities = ModelCapabilities{
	MaxOutputTokens:                        128000,
	StructuredOutput:                       true,
	RejectsSampling:                        true,
	SupportsAdaptiveThinking:               true,
	SupportsXhighEffort:                    true,
	RejectsThinkingDisabledAboveHighEffort: true,
	RejectsThinkingDisabled:                true,
	RejectsBudgetThinking:                  true,
	RejectsForcedToolUse:                   true,
}

// 5-6 models additionally enforce preserved thinking prefixes and strict schemas.
var strictDropBlockAlwaysOnNoForcedToolUseCapabilities = ModelCapabilities{
	MaxOutputTokens:                        128000,
	StructuredOutput:                       true,
	RejectsSampling:                        true,
	SupportsAdaptiveThinking:               true,
	SupportsXhighEffort:                    true,
	RejectsThinkingDisabledAboveHighEffort: true,
	RejectsThinkingDisabled:                true,
	RejectsBudgetThinking:                  true,
	RejectsForcedToolUse:                   true,
	DefaultPrefixMismatchBehavior:          "drop_block",
	StrictSchemaEnforcement:                true,
}

func TestModelCapabilitiesNewModels(t *testing.T) {
	tests := map[string]ModelCapabilities{
		"claude-fable-5-2":  adaptiveAlwaysOnNoForcedToolUseCapabilities,
		"claude-opus-5-6":   strictDropBlockAlwaysOnNoForcedToolUseCapabilities,
		"claude-sonnet-5-6": strictDropBlockAlwaysOnNoForcedToolUseCapabilities,
	}
	for modelID, want := range tests {
		t.Run(modelID, func(t *testing.T) {
			if got := ModelCapabilitiesForID(modelID); got != want {
				t.Fatalf("ModelCapabilitiesForID(%q) = %+v, want %+v", modelID, got, want)
			}
			got, known := modelCapabilities(modelID)
			if !known || got != want {
				t.Fatalf("modelCapabilities(%q) = (%+v, %v), want (%+v, true)", modelID, got, known, want)
			}
		})
	}
}

func TestModelCapabilitiesMatchUpstreamAudit(t *testing.T) {
	budgetRejectedAboveHighEffortOnly := ModelCapabilities{
		MaxOutputTokens:                        128000,
		StructuredOutput:                       true,
		RejectsSampling:                        true,
		SupportsAdaptiveThinking:               true,
		SupportsXhighEffort:                    true,
		RejectsThinkingDisabledAboveHighEffort: true,
		RejectsBudgetThinking:                  true,
	}
	budgetRejectedCanDisableAlways := ModelCapabilities{
		MaxOutputTokens:          128000,
		StructuredOutput:         true,
		RejectsSampling:          true,
		SupportsAdaptiveThinking: true,
		SupportsXhighEffort:      true,
		RejectsBudgetThinking:    true,
	}
	tests := []struct {
		id    string
		want  ModelCapabilities
		known bool
	}{
		{"claude-sonnet-5-5", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true, SupportsBetweenToolsThinking: true}, true},
		{"claude-opus-5-5", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true}, true},
		{"claude-haiku-5-5", budgetRejectedAboveHighEffortOnly, true},
		{"claude-opus-5", budgetRejectedAboveHighEffortOnly, true},
		{"claude-fable-5-1", adaptiveAlwaysOnNoForcedToolUseCapabilities, true},
		{"claude-fable-5", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true}, true},
		{"claude-opus-4-8", budgetRejectedCanDisableAlways, true},
		{"claude-opus-4-7", budgetRejectedCanDisableAlways, true},
		{"claude-sonnet-5", budgetRejectedCanDisableAlways, true},
		{"claude-sonnet-4-6", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true}, true},
		{"claude-opus-4-6", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true}, true},
		{"claude-sonnet-4-5", ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}, true},
		{"claude-opus-4-5", ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}, true},
		{"claude-haiku-4-5", ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}, true},
		{"claude-haiku-4-5-20251001", ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}, true},
		{"claude-opus-4-1", ModelCapabilities{MaxOutputTokens: 32000, StructuredOutput: true}, true},
		{"claude-sonnet-4-20250514", ModelCapabilities{MaxOutputTokens: 64000}, true},
		{"claude-opus-4-20250514", ModelCapabilities{MaxOutputTokens: 32000}, true},
		{"claude-3-haiku-20240307", ModelCapabilities{MaxOutputTokens: 4096}, true},
		{"claude-sonnet-6", ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true}, false},
		{"claude-3-5-sonnet-20241022", ModelCapabilities{MaxOutputTokens: 4096}, false},
		{"gpt-4o", ModelCapabilities{MaxOutputTokens: 4096}, false},
	}
	for _, tc := range tests {
		t.Run(tc.id, func(t *testing.T) {
			got, known := modelCapabilities(tc.id)
			if known != tc.known || got != tc.want {
				t.Fatalf("modelCapabilities(%q) = (%+v, %v), want (%+v, %v)", tc.id, got, known, tc.want, tc.known)
			}
			if public := ModelCapabilitiesForID(tc.id); public != tc.want {
				t.Fatalf("ModelCapabilitiesForID(%q) = %+v, want %+v", tc.id, public, tc.want)
			}
		})
	}
}

func TestBudgetThinkingRejectionFallsBackToAdaptive(t *testing.T) {
	for _, modelID := range []string{"claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"} {
		t.Run(modelID, func(t *testing.T) {
			caps := ModelCapabilitiesForID(modelID)
			if !caps.RejectsBudgetThinking {
				t.Fatalf("RejectsBudgetThinking = false for %q, want true", modelID)
			}

			model := CreateAnthropic(ProviderSettings{}).Model(modelID).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{
				Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 2048},
			}, false)
			if req.Thinking == nil || req.Thinking.Type != "adaptive" || req.Thinking.BudgetTokens != 0 {
				t.Fatalf("thinking = %#v, want adaptive with no budget", req.Thinking)
			}
			if len(warnings) != 1 || warnings[0].Type != "compatibility" || !strings.Contains(warnings[0].Message, "budget-based") || !strings.Contains(warnings[0].Message, `"adaptive"`) {
				t.Fatalf("warnings = %#v, want one compatibility fallback warning to adaptive", warnings)
			}

			// Model-level default thinking options take the same fallback path.
			defaultModel := CreateAnthropic(ProviderSettings{}).Model(modelID, ModelOptions{
				Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
			}).(*anthropicLanguageModel)
			req, warnings = defaultModel.buildRequest(GenerateOptions{}, false)
			if req.Thinking == nil || req.Thinking.Type != "adaptive" || len(warnings) != 1 || warnings[0].Type != "compatibility" {
				t.Fatalf("model-default thinking = %#v warnings = %#v", req.Thinking, warnings)
			}
		})
	}

	// Budget-capable models keep enabled thinking unchanged.
	budgetModel := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
	req, warnings := budgetModel.buildRequest(GenerateOptions{
		Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 2048},
	}, false)
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 2048 || len(warnings) != 0 {
		t.Fatalf("budget-capable model thinking = %#v warnings = %#v", req.Thinking, warnings)
	}
}

func TestModelCapabilitiesFamilyPrecedenceAndVariants(t *testing.T) {
	sonnet56 := ModelCapabilitiesForID("claude-sonnet-5-6")
	if sonnet5 := ModelCapabilitiesForID("claude-sonnet-5"); sonnet56 != strictDropBlockAlwaysOnNoForcedToolUseCapabilities || sonnet56 == sonnet5 {
		t.Fatalf("claude-sonnet-5-6 resolved to %+v; claude-sonnet-5 is %+v", sonnet56, sonnet5)
	}
	opus56 := ModelCapabilitiesForID("claude-opus-5-6")
	if opus5 := ModelCapabilitiesForID("claude-opus-5"); opus56 != strictDropBlockAlwaysOnNoForcedToolUseCapabilities || opus56 == opus5 {
		t.Fatalf("claude-opus-5-6 resolved to %+v; claude-opus-5 is %+v", opus56, opus5)
	}
	fable52 := ModelCapabilitiesForID("claude-fable-5-2")
	if fable5 := ModelCapabilitiesForID("claude-fable-5"); fable52 != adaptiveAlwaysOnNoForcedToolUseCapabilities || fable52 == fable5 {
		t.Fatalf("claude-fable-5-2 resolved to %+v; claude-fable-5 is %+v", fable52, fable5)
	}
	// Must not be captured by the 5-5 families either (5-5 has different thinking/forced-use fields).
	if sonnet56 == ModelCapabilitiesForID("claude-sonnet-5-5") || opus56 == ModelCapabilitiesForID("claude-opus-5-5") {
		t.Fatalf("5-6 capabilities collided with 5-5 capabilities")
	}

	for _, tc := range []struct {
		variant string
		family  string
	}{
		{"claude-sonnet-5-6-20270101", "claude-sonnet-5-6"},
		{"claude-sonnet-5-6@20270101", "claude-sonnet-5-6"},
		{"claude-opus-5-6-20270101", "claude-opus-5-6"},
		{"claude-opus-5-6@20270101", "claude-opus-5-6"},
		{"claude-fable-5-2-20270101", "claude-fable-5-2"},
		{"claude-fable-5-2@20270101", "claude-fable-5-2"},
		{"claude-sonnet-5-5-20260101", "claude-sonnet-5-5"},
		{"claude-opus-5-5-20260101", "claude-opus-5-5"},
		{"claude-opus-5-20260201", "claude-opus-5"},
		{"claude-sonnet-5-20260201", "claude-sonnet-5"},
		{"claude-opus-4-8-20260101", "claude-opus-4-8"},
		{"claude-opus-4-7-20260101", "claude-opus-4-7"},
	} {
		t.Run(tc.variant, func(t *testing.T) {
			want := ModelCapabilitiesForID(tc.family)
			got, known := modelCapabilities(tc.variant)
			if !known || got != want {
				t.Fatalf("modelCapabilities(%q) = (%+v, %v), want family %s %+v with known=true", tc.variant, got, known, tc.family, want)
			}
		})
	}
}

func TestReasoningEffortNoneFallbacks(t *testing.T) {
	t.Run("between_tools fallback when thinking cannot be disabled", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningNone}}, false)
		if req.Thinking == nil || req.Thinking.Type != "between_tools" {
			t.Fatalf("thinking = %#v, want between_tools", req.Thinking)
		}
		wantMsg := "reasoning 'none' is not supported by claude-sonnet-5-5; thinking cannot be disabled. Using 'between_tools' thinking, the lowest thinking setting, instead."
		if len(warnings) != 1 || warnings[0].Type != "compatibility" || warnings[0].Message != wantMsg {
			t.Fatalf("warnings = %#v, want compatibility warning %q", warnings, wantMsg)
		}
	})

	t.Run("low effort fallback when adaptive only without between_tools", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-fable-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningNone}}, false)
		if req.Thinking != nil {
			t.Fatalf("thinking = %#v, want omitted", req.Thinking)
		}
		if req.OutputConfig == nil || req.OutputConfig.Effort != "low" {
			t.Fatalf("outputConfig = %#v, want effort low", req.OutputConfig)
		}
		wantMsg := "reasoning 'none' is not supported by claude-fable-5; it always uses adaptive thinking. Using effort 'low' to minimize thinking instead."
		if len(warnings) != 1 || warnings[0].Type != "compatibility" || warnings[0].Message != wantMsg {
			t.Fatalf("warnings = %#v, want compatibility warning %q", warnings, wantMsg)
		}
	})

	t.Run("disabled when model can disable thinking", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningNone}}, false)
		if req.Thinking == nil || req.Thinking.Type != "disabled" || len(warnings) != 0 {
			t.Fatalf("thinking = %#v warnings = %#v, want disabled with no warnings", req.Thinking, warnings)
		}
	})
}

func TestReasoningEffortRounding(t *testing.T) {
	t.Run("xhigh rounds down to high without xhigh support", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningXHigh}}, false)
		if req.OutputConfig == nil || req.OutputConfig.Effort != "high" {
			t.Fatalf("outputConfig = %#v, want effort high", req.OutputConfig)
		}
		if req.Thinking == nil || req.Thinking.Type != "adaptive" || req.Thinking.Display != "summarized" {
			t.Fatalf("thinking = %#v, want adaptive summarized", req.Thinking)
		}
		if len(warnings) != 1 || warnings[0].Type != "compatibility" || !strings.Contains(warnings[0].Message, `reasoning "xhigh" is not directly supported by this model. mapped to effort "high".`) {
			t.Fatalf("warnings = %#v, want effort mapping compatibility warning", warnings)
		}
	})

	t.Run("xhigh preserved when supported", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningXHigh}}, false)
		if req.OutputConfig == nil || req.OutputConfig.Effort != "xhigh" || len(warnings) != 0 {
			t.Fatalf("outputConfig = %#v warnings = %#v, want effort xhigh with no warnings", req.OutputConfig, warnings)
		}
	})

	t.Run("minimal rounds up to low when no lower level supported", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningMinimal}}, false)
		if req.OutputConfig == nil || req.OutputConfig.Effort != "low" || len(warnings) != 1 || warnings[0].Type != "compatibility" {
			t.Fatalf("outputConfig = %#v warnings = %#v, want effort low with compatibility warning", req.OutputConfig, warnings)
		}
	})

	t.Run("budget-only model maps effort to budget", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{Effort: ReasoningMedium}}, false)
		if req.Thinking == nil || req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 19200 {
			t.Fatalf("thinking = %#v, want enabled with budget 19200 (30%% of 64000)", req.Thinking)
		}
	})
}

func TestReasoningBudgetTokensAndFallbacks(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 8000, Reasoning: &ReasoningOptions{BudgetTokens: intPtr(4096)}}, false)
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 4096 || req.MaxTokens != 12096 {
		t.Fatalf("request thinking = %#v maxTokens = %d, want enabled budget 4096 and maxTokens 12096", req.Thinking, req.MaxTokens)
	}
	if len(warnings) != 0 {
		t.Fatalf("warnings = %#v, want none for budget-capable model", warnings)
	}

	_, _, _, _, err := model.buildRequestWithOptions(GenerateOptions{Reasoning: &ReasoningOptions{BudgetTokens: intPtr(100)}}, false)
	if err == nil || !strings.Contains(err.Error(), "thinking budget must be zero to use the default or at least 1024 tokens, got 100") {
		t.Fatalf("error = %v, want minimum thinking budget validation error", err)
	}

	budgetRejected := CreateAnthropic(ProviderSettings{}).Model("claude-opus-4-7").(*anthropicLanguageModel)
	req, warnings = budgetRejected.buildRequest(GenerateOptions{Reasoning: &ReasoningOptions{BudgetTokens: intPtr(4096)}}, false)
	if req.Thinking == nil || req.Thinking.Type != "adaptive" || len(warnings) != 1 || warnings[0].Type != "compatibility" {
		t.Fatalf("thinking = %#v warnings = %#v, want capability fallback to adaptive", req.Thinking, warnings)
	}
}

func TestExplicitThinkingOverridesReasoning(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	req, warnings := model.buildRequest(GenerateOptions{
		Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 2048},
		Reasoning: &ReasoningOptions{Effort: ReasoningNone},
	}, false)
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.Thinking.BudgetTokens != 2048 {
		t.Fatalf("thinking = %#v, want explicit enabled thinking budget 2048", req.Thinking)
	}
	for _, w := range warnings {
		if strings.Contains(w.Message, "reasoning") {
			t.Fatalf("unexpected reasoning warning when explicit Thinking is set: %#v", w)
		}
	}

	adaptiveModel := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
	req, _ = adaptiveModel.buildRequest(GenerateOptions{
		Thinking:  &ThinkingConfig{Type: ThinkingTypeDisabled},
		Reasoning: &ReasoningOptions{Effort: ReasoningXHigh},
	}, false)
	if req.Thinking == nil || req.Thinking.Type != "disabled" || req.OutputConfig != nil {
		t.Fatalf("thinking = %#v outputConfig = %#v, want explicit disabled thinking and no output_config", req.Thinking, req.OutputConfig)
	}
}

func TestServiceTierRequestOption(t *testing.T) {
	for _, tier := range []string{"auto", "standard_only"} {
		t.Run(tier, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6", ModelOptions{ServiceTier: tier}).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{}, false)
			if req.ServiceTier != tier || len(warnings) != 0 {
				t.Fatalf("ServiceTier = %q warnings = %#v, want %q with no warnings", req.ServiceTier, warnings, tier)
			}
			body, err := json.Marshal(req)
			if err != nil {
				t.Fatalf("marshal request: %v", err)
			}
			if !strings.Contains(string(body), `"service_tier":"`+tier+`"`) {
				t.Fatalf("request JSON = %s, want service_tier %q", body, tier)
			}
		})
	}

	t.Run("unset omits service_tier", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{}, false)
		body, err := json.Marshal(req)
		if err != nil {
			t.Fatalf("marshal request: %v", err)
		}
		if req.ServiceTier != "" || strings.Contains(string(body), "service_tier") || len(warnings) != 0 {
			t.Fatalf("ServiceTier = %q body = %s warnings = %#v, want omitted with no warnings", req.ServiceTier, body, warnings)
		}
	})

	for _, tier := range []string{"priority", "standard"} {
		t.Run("unsupported "+tier, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6", ModelOptions{ServiceTier: tier}).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{}, false)
			body, err := json.Marshal(req)
			if err != nil {
				t.Fatalf("marshal request: %v", err)
			}
			if req.ServiceTier != "" || strings.Contains(string(body), "service_tier") {
				t.Fatalf("ServiceTier = %q body = %s, want service_tier omitted", req.ServiceTier, body)
			}
			wantMsg := `serviceTier "` + tier + `" is not supported by anthropic. Use "auto" or "standard_only".`
			if len(warnings) != 1 || warnings[0].Type != "unsupported" || warnings[0].Message != wantMsg {
				t.Fatalf("warnings = %#v, want one unsupported warning %q", warnings, wantMsg)
			}
		})
	}
}

func TestInlineToolChoiceConflicts(t *testing.T) {
	jsonToolOpts := ModelOptions{
		MidConversationSystemMessages: true,
		StructuredOutputMode:          StructuredOutputModeJSONTool,
	}
	jsonFormat := &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object", "properties": map[string]any{}}}

	promptWithInline := func(tool Tool) []Message {
		return []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: tool}}},
		}
	}

	runReject := func(t *testing.T, modelID string, modelOpts ModelOptions, opts GenerateOptions, wantMessage string) {
		t.Helper()
		var calls atomic.Int32
		fetch := roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			calls.Add(1)
			return jsonResponse(200, `{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{}}`), nil
		}}
		p := CreateAnthropic(ProviderSettings{Fetch: fetch})
		model := p.Model(modelID, modelOpts)

		_, err := model.DoGenerate(context.Background(), opts)
		var invalidArg *InvalidArgumentError
		if !errors.As(err, &invalidArg) {
			t.Fatalf("DoGenerate error = %v, want *InvalidArgumentError", err)
		}
		if invalidArg.Argument != "toolChoice" || invalidArg.Message != wantMessage || !strings.Contains(err.Error(), wantMessage) {
			t.Fatalf("InvalidArgumentError = %#v (%v), want message %q", invalidArg, err, wantMessage)
		}
		_, streamErr := model.DoStream(context.Background(), StreamOptions(opts))
		if !errors.As(streamErr, &invalidArg) || invalidArg.Message != wantMessage {
			t.Fatalf("DoStream error = %v, want InvalidArgumentError %q", streamErr, wantMessage)
		}
		if calls.Load() != 0 {
			t.Fatalf("HTTP calls = %d, want 0 (rejected before fetch)", calls.Load())
		}
	}

	const suffix = "Inline definitions must respect the tool choice when forced tool use falls back or the JSON response tool is used."

	t.Run("inline tool vs toolChoice none with JSON response tool", func(t *testing.T) {
		runReject(t, "claude-opus-4-8", jsonToolOpts, GenerateOptions{
			Messages:       promptWithInline(Tool{Name: "other", InputSchema: map[string]any{"type": "object"}}),
			ToolChoice:     &ToolChoice{Type: "none"},
			ResponseFormat: jsonFormat,
		}, "Inline tool 'other' conflicts with tool choice 'none'. "+suffix)
	})

	t.Run("inline tool vs named tool with JSON response tool active", func(t *testing.T) {
		runReject(t, "claude-opus-4-8", jsonToolOpts, GenerateOptions{
			Messages:       promptWithInline(Tool{Name: "other", InputSchema: map[string]any{"type": "object"}}),
			Tools:          []Tool{{Name: "selected", InputSchema: map[string]any{"type": "object"}}},
			ToolChoice:     &ToolChoice{Type: "tool", Name: "selected"},
			ResponseFormat: jsonFormat,
		}, "Inline tool 'other' conflicts with named tool choice 'selected'. "+suffix)
	})

	t.Run("inline tool vs named tool fallback to auto", func(t *testing.T) {
		thinking := &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024}
		runReject(t, "claude-haiku-4-5", ModelOptions{MidConversationSystemMessages: true, Thinking: thinking}, GenerateOptions{
			Messages:   promptWithInline(Tool{Name: "other", InputSchema: map[string]any{"type": "object"}}),
			Tools:      []Tool{{Name: "selected", InputSchema: map[string]any{"type": "object"}}},
			ToolChoice: &ToolChoice{Type: "tool", Name: "selected"},
		}, "Inline tool 'other' conflicts with named tool choice 'selected'. "+suffix)

		// Reusing the selected SDK name on a different provider tool still conflicts.
		runReject(t, "claude-haiku-4-5", ModelOptions{MidConversationSystemMessages: true, Thinking: thinking}, GenerateOptions{
			Messages: promptWithInline(Tool{ID: "anthropic.web_search_20250305", Name: "selected"}),
			Tools:    []Tool{{Name: "selected", InputSchema: map[string]any{"type": "object"}}},
			ToolChoice: &ToolChoice{
				Type: "tool", Name: "selected",
			},
		}, "Inline tool 'web_search' conflicts with named tool choice 'selected'. "+suffix)
	})

	t.Run("compatible inline tools are preserved", func(t *testing.T) {
		schema := map[string]any{"type": "object"}
		cases := []struct {
			name     string
			modelID  string
			modelOpt ModelOptions
			opts     GenerateOptions
			wantTC   string
		}{
			{
				name:    "toolChoice none without JSON response tool is respected on wire",
				modelID: "claude-opus-4-8",
				modelOpt: ModelOptions{
					MidConversationSystemMessages: true,
				},
				opts: GenerateOptions{
					Messages:   promptWithInline(Tool{Name: "other", InputSchema: schema}),
					ToolChoice: &ToolChoice{Type: "none"},
				},
				wantTC: `{"type":"none"}`,
			},
			{
				name:    "named tool without fallback allows other inline tool",
				modelID: "claude-haiku-4-5",
				modelOpt: ModelOptions{
					MidConversationSystemMessages: true,
				},
				opts: GenerateOptions{
					Messages:   promptWithInline(Tool{Name: "other", InputSchema: schema}),
					Tools:      []Tool{{Name: "selected", InputSchema: schema}},
					ToolChoice: &ToolChoice{Type: "tool", Name: "selected"},
				},
				wantTC: `{"type":"tool","name":"selected"}`,
			},
			{
				name:    "named tool fallback allows matching inline tool name",
				modelID: "claude-haiku-4-5",
				modelOpt: ModelOptions{
					MidConversationSystemMessages: true,
					Thinking:                      &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024},
				},
				opts: GenerateOptions{
					Messages:   promptWithInline(Tool{Name: "selected", InputSchema: schema}),
					Tools:      []Tool{{Name: "selected", InputSchema: schema}},
					ToolChoice: &ToolChoice{Type: "tool", Name: "selected"},
				},
				wantTC: `{"type":"auto"}`,
			},
			{
				name:     "JSON response tool with named choice allows matching SDK name",
				modelID:  "claude-opus-4-8",
				modelOpt: jsonToolOpts,
				opts: GenerateOptions{
					Messages:       promptWithInline(Tool{Name: "selected", InputSchema: schema}),
					Tools:          []Tool{{Name: "selected", InputSchema: schema}},
					ToolChoice:     &ToolChoice{Type: "tool", Name: "selected"},
					ResponseFormat: jsonFormat,
				},
				wantTC: `{"type":"tool","name":"json","disable_parallel_tool_use":true}`,
			},
			{
				name:     "JSON response tool with declared provider tool choice allows matching provider alias",
				modelID:  "claude-opus-4-8",
				modelOpt: jsonToolOpts,
				opts: GenerateOptions{
					Messages: []Message{
						UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
						SystemMessage{ToolChanges: []ToolChange{
							ToolAdditionByValue{Tool: Tool{ID: "anthropic.web_search_20250305", Name: "selected"}},
							ToolAdditionByName{ToolName: "selected"},
						}},
					},
					Tools:          []Tool{{ID: "anthropic.web_search_20250305", Name: "selected"}},
					ToolChoice:     &ToolChoice{Type: "tool", Name: "selected"},
					ResponseFormat: jsonFormat,
				},
				wantTC: `{"type":"tool","name":"json","disable_parallel_tool_use":true}`,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				model := CreateAnthropic(ProviderSettings{}).Model(tc.modelID, tc.modelOpt).(*anthropicLanguageModel)
				req, warnings, _, _, err := model.buildRequestWithOptions(tc.opts, false)
				if err != nil {
					t.Fatalf("buildRequestWithOptions error = %v, want success (warnings=%#v)", err, warnings)
				}
				tcJSON, err := json.Marshal(req.ToolChoice)
				if err != nil {
					t.Fatal(err)
				}
				if string(tcJSON) != tc.wantTC {
					t.Fatalf("tool_choice = %s, want %s", tcJSON, tc.wantTC)
				}
				if !strings.Contains(string(mustMarshalJSON(t, req.Messages)), `"type":"tool_addition"`) {
					t.Fatalf("expected inline tool_addition on wire: %s", mustMarshalJSON(t, req.Messages))
				}
			})
		}
	})

	t.Run("b3088a7 initial system conflicting tool changes are ignored with warning not rejected", func(t *testing.T) {
		const initialWarning = "tool changes on the initial system message are not supported by Anthropic. Configure the initial tool set via the tools option instead. The tool changes have been ignored."
		schema := map[string]any{"type": "object"}
		for _, mode := range []string{"thinking-fallback", "json-tool"} {
			var bodies [][]byte
			fetch := roundTripFetcher{fn: func(r *http.Request) (*http.Response, error) {
				raw, _ := io.ReadAll(r.Body)
				bodies = append(bodies, raw)
				return jsonResponse(200, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[{"type":"text","text":"OK"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`), nil
			}}
			modelOpts := ModelOptions{MidConversationSystemMessages: true}
			opts := GenerateOptions{
				Messages: []Message{
					SystemMessage{Content: "Initial instructions", ToolChanges: []ToolChange{
						ToolAdditionByValue{Tool: Tool{Name: "other", InputSchema: schema}},
					}},
					UserMessage{Content: []UserContent{TextContent{Text: "Say OK."}}},
				},
				Tools:      []Tool{{Name: "selected", InputSchema: schema}},
				ToolChoice: &ToolChoice{Type: "tool", Name: "selected"},
			}
			if mode == "thinking-fallback" {
				modelOpts.Thinking = &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 1024}
			} else {
				modelOpts.StructuredOutputMode = StructuredOutputModeJSONTool
				opts.ResponseFormat = jsonFormat
			}
			model := CreateAnthropic(ProviderSettings{Fetch: fetch}).Model("claude-haiku-4-5", modelOpts)
			res, err := model.DoGenerate(context.Background(), opts)
			if err != nil {
				t.Fatalf("mode %s: DoGenerate returned error %v, want warning-only success", mode, err)
			}
			if len(bodies) != 1 {
				t.Fatalf("mode %s: HTTP calls = %d, want 1", mode, len(bodies))
			}
			if strings.Contains(string(bodies[0]), `"tool_addition"`) {
				t.Fatalf("mode %s: initial inline tool leaked onto wire: %s", mode, bodies[0])
			}
			hasWarning := false
			for _, w := range res.Warnings {
				if w.Message == initialWarning {
					hasWarning = true
				}
			}
			if !hasWarning {
				t.Fatalf("mode %s: warnings = %#v, want initial tool changes warning", mode, res.Warnings)
			}

			// A conflicting definition replayed mid-conversation from history IS rejected.
			opts.Messages = append(opts.Messages,
				AssistantMessage{Content: []AssistantContent{TextContent{Text: "OK."}}},
				SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{Name: "other", InputSchema: schema}}}},
			)
			_, err = model.DoGenerate(context.Background(), opts)
			var invalidArg *InvalidArgumentError
			if !errors.As(err, &invalidArg) {
				t.Fatalf("mode %s: mid-conversation history conflict error = %v, want InvalidArgumentError", mode, err)
			}
			if len(bodies) != 1 {
				t.Fatalf("mode %s: conflicted request reached HTTP (%d bodies)", mode, len(bodies))
			}
		}
	})
}

func TestConvertInlineToolDefinitionDelegatesToToolsToWire(t *testing.T) {
	t.Run("function tool fields preserved", func(t *testing.T) {
		def, warnings, ok, err := convertInlineToolDefinition(Tool{
			Name:           "fn",
			Description:    "desc",
			InputSchema:    map[string]any{"type": "object"},
			AllowedCallers: []ToolCallCaller{"code"},
		})
		if err != nil || !ok || len(warnings) != 0 {
			t.Fatalf("ok=%v warnings=%#v err=%v", ok, warnings, err)
		}
		if def.Name != "fn" || def.Description != "desc" || !slices.Equal(def.AllowedCallers, []ToolCallCaller{"code"}) {
			t.Fatalf("definition = %#v", def)
		}
	})

	t.Run("provider web tool keeps allowed_callers inline", func(t *testing.T) {
		def, warnings, ok, err := convertInlineToolDefinition(Tool{
			ID:             "anthropic.web_search_20250305",
			Name:           "web_search",
			AllowedCallers: []ToolCallCaller{"code"},
		})
		if err != nil || !ok || len(warnings) != 0 {
			t.Fatalf("ok=%v warnings=%#v err=%v", ok, warnings, err)
		}
		if def.Type != "web_search_20250305" || !slices.Equal(def.AllowedCallers, []ToolCallCaller{"code"}) {
			t.Fatalf("definition = %#v", def)
		}
	})

	t.Run("validation error rewrites tool index to -1", func(t *testing.T) {
		_, _, ok, err := convertInlineToolDefinition(Tool{ID: "anthropic.web_search_20250305", MaxUses: intPtr(0)})
		var constructionErr *RequestConstructionError
		if err == nil || ok || !errors.As(err, &constructionErr) || constructionErr.ToolIndex != -1 {
			t.Fatalf("ok=%v err=%#v, want *RequestConstructionError with ToolIndex=-1", ok, err)
		}

		// End-to-end: inline tool error must not falsely blame opts.Tools[0].
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{MidConversationSystemMessages: true}).(*anthropicLanguageModel)
		_, _, _, _, err = model.buildRequestWithOptions(GenerateOptions{
			Messages: []Message{
				UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
				SystemMessage{ToolChanges: []ToolChange{ToolAdditionByValue{Tool: Tool{ID: "anthropic.web_search_20250305", MaxUses: intPtr(0)}}}},
			},
			Tools: []Tool{{Name: "declared_fn", InputSchema: map[string]any{"type": "object"}}},
		}, false)
		if err == nil || !errors.As(err, &constructionErr) || constructionErr.ToolIndex != -1 {
			t.Fatalf("end-to-end err = %#v, want ToolIndex=-1", err)
		}
	})

	t.Run("unknown provider tool ID stays warning not error", func(t *testing.T) {
		_, warnings, ok, err := convertInlineToolDefinition(Tool{ID: "anthropic.unknown_20990101"})
		if err != nil || ok || len(warnings) != 1 || warnings[0].Type != "unsupported" || !strings.Contains(warnings[0].Message, "unknown provider") && !strings.Contains(warnings[0].Message, "anthropic.unknown_20990101") {
			t.Fatalf("ok=%v warnings=%#v err=%v", ok, warnings, err)
		}
	})
}

func TestJSONToolModeFiltersUserToolsByUserToolChoice(t *testing.T) {
	schema := map[string]any{"type": "object"}
	newModel := func() *anthropicLanguageModel {
		return CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5", ModelOptions{StructuredOutputMode: StructuredOutputModeJSONTool}).(*anthropicLanguageModel)
	}
	userTools := []Tool{
		{Name: "weather", InputSchema: map[string]any{"type": "object"}},
		{Name: "time", InputSchema: map[string]any{"type": "object"}},
	}

	t.Run("tool choice none drops all user tools", func(t *testing.T) {
		req, _, _, _, err := newModel().buildRequestWithOptions(GenerateOptions{
			StructuredOutput: &StructuredOutput{Schema: schema},
			Tools:            userTools,
			ToolChoice:       &ToolChoice{Type: "none"},
		}, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(req.Tools) != 1 || req.Tools[0].Name != "json" {
			t.Fatalf("tools = %#v, want only json", req.Tools)
		}
	})

	t.Run("named tool choice keeps only matching user tool plus json", func(t *testing.T) {
		req, _, _, _, err := newModel().buildRequestWithOptions(GenerateOptions{
			StructuredOutput: &StructuredOutput{Schema: schema},
			Tools:            userTools,
			ToolChoice:       &ToolChoice{Type: "tool", Name: "weather"},
		}, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(req.Tools) != 2 || req.Tools[0].Name != "weather" || req.Tools[1].Name != "json" {
			t.Fatalf("tools = %#v, want [weather json]", req.Tools)
		}
		if req.ToolChoice == nil || req.ToolChoice.Type != "tool" || req.ToolChoice.Name != "json" {
			t.Fatalf("tool_choice = %#v, want forced json", req.ToolChoice)
		}
	})

	t.Run("provider tool matches by SDK or wire name in lockstep", func(t *testing.T) {
		tools := []Tool{
			{ID: "anthropic.web_search_20250305", Name: "my_search"},
			{Name: "other", InputSchema: map[string]any{"type": "object"}},
		}
		for _, choiceName := range []string{"my_search", "web_search"} {
			req, _, _, _, err := newModel().buildRequestWithOptions(GenerateOptions{
				StructuredOutput: &StructuredOutput{Schema: schema},
				Tools:            tools,
				ToolChoice:       &ToolChoice{Type: "tool", Name: choiceName},
			}, false)
			if err != nil {
				t.Fatal(err)
			}
			if len(req.Tools) != 2 || req.Tools[0].Type != "web_search_20250305" || req.Tools[1].Name != "json" {
				t.Fatalf("choice %q tools = %#v, want web_search_20250305 and json", choiceName, req.Tools)
			}
		}
	})
}

func TestForcedToolUseFallbackLockstepAndMCPSurvival(t *testing.T) {
	t.Run("applyForcedToolUseFallback lockstep by index", func(t *testing.T) {
		prepared := []Tool{
			{ID: "anthropic.web_search_20250305", Name: "my_search"},
			{ID: "anthropic.computer_toolset_20260801", Name: "my_computer"},
			{Name: "other"},
		}
		wire := []apiTool{
			{ID: "anthropic.web_search_20250305", Type: "web_search_20250305", Name: "web_search"},
			{ID: "anthropic.computer_toolset_20260801", Type: "computer_toolset_20260801"},
			{Name: "other"},
		}
		for _, tc := range []struct {
			name string
			want string
		}{{"my_search", "web_search_20250305"}, {"my_computer", "computer_toolset_20260801"}} {
			choice, gotPrepared, gotWire, warnings := applyForcedToolUseFallback(&ToolChoice{Type: "tool", Name: tc.name}, true, prepared, wire)
			if choice == nil || choice.Type != "auto" || len(warnings) != 1 {
				t.Fatalf("choice=%#v warnings=%#v", choice, warnings)
			}
			if len(gotPrepared) != 1 || len(gotWire) != 1 || gotPrepared[0].Name != tc.name || gotWire[0].Type != tc.want {
				t.Fatalf("lockstep mismatch for %q: prepared=%#v wire=%#v", tc.name, gotPrepared, gotWire)
			}
		}

		// No match falls back to original slices.
		choice, gotPrepared, gotWire, _ := applyForcedToolUseFallback(&ToolChoice{Type: "tool", Name: "missing"}, true, prepared, wire)
		if choice == nil || choice.Type != "auto" || len(gotPrepared) != 3 || len(gotWire) != 3 {
			t.Fatalf("unmatched fallback = %#v %#v %#v", choice, gotPrepared, gotWire)
		}
	})

	t.Run("mcp_toolset survives named fallback and disabling applies", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5", ModelOptions{
			MCPServers: []MCPServer{{Type: "url", Name: "catalog", URL: "https://mcp.example", ToolConfiguration: &ToolConfiguration{Enabled: true, AllowedTools: []string{"lookup"}}}},
		}).(*anthropicLanguageModel)
		req, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
			MaxTokens: 64,
			Tools: []Tool{
				{ID: "anthropic.web_search_20250305", Name: "my_search"},
				{ID: "anthropic.computer_toolset_20260801", Name: "my_computer"},
				{Name: "other", InputSchema: map[string]any{"type": "object"}},
			},
			ToolChoice: &ToolChoice{Type: "tool", Name: "my_search"},
		}, false)
		if err != nil {
			t.Fatal(err)
		}
		if req.ToolChoice == nil || req.ToolChoice.Type != "auto" {
			t.Fatalf("tool_choice = %#v, want auto fallback", req.ToolChoice)
		}
		if len(req.Tools) != 2 || req.Tools[0].Type != "web_search_20250305" || req.Tools[1].Type != "mcp_toolset" || req.Tools[1].MCPServerName != "catalog" {
			t.Fatalf("tools after fallback = %#v, want web_search and mcp_toolset", req.Tools)
		}
		if req.Tools[1].DefaultConfig == nil || req.Tools[1].DefaultConfig.Enabled == nil || *req.Tools[1].DefaultConfig.Enabled {
			t.Fatalf("mcp_toolset should be disabled when named choice falls back to auto: %#v", req.Tools[1])
		}
		foundFallbackWarning := false
		for _, w := range warnings {
			if strings.Contains(w.Message, "not supported with this model or thinking configuration") {
				foundFallbackWarning = true
			}
		}
		if !foundFallbackWarning {
			t.Fatalf("missing forced fallback warning: %#v", warnings)
		}

		// With older MCP beta the same disabling lands on mcp_servers.tool_configuration.
		oldModel := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5", ModelOptions{
			MCPServers:    []MCPServer{{Type: "url", Name: "catalog", URL: "https://mcp.example", ToolConfiguration: &ToolConfiguration{Enabled: true, AllowedTools: []string{"lookup"}}}},
			AnthropicBeta: []string{"mcp-client-2025-04-04"},
		}).(*anthropicLanguageModel)
		oldReq, _, _, _, err := oldModel.buildRequestWithOptions(GenerateOptions{
			MaxTokens:  64,
			Tools:      []Tool{{ID: "anthropic.web_search_20250305", Name: "my_search"}, {Name: "other", InputSchema: map[string]any{"type": "object"}}},
			ToolChoice: &ToolChoice{Type: "tool", Name: "my_search"},
		}, false)
		if err != nil {
			t.Fatal(err)
		}
		if countMCPToolsets(oldReq.Tools) != 0 || len(oldReq.Tools) != 1 {
			t.Fatalf("older beta tools = %#v, want no mcp_toolset", oldReq.Tools)
		}
		cfg := oldReq.MCPServers[0].ToolConfiguration
		if cfg == nil || cfg.Enabled || !slices.Equal(cfg.AllowedTools, []string{"lookup"}) {
			t.Fatalf("older beta tool_configuration = %#v, want Enabled=false preserving AllowedTools", cfg)
		}
	})
}

func TestMCPOlderBetaToolConfigurationWire(t *testing.T) {
	servers := []MCPServer{{
		Type:               "url",
		Name:               "catalog",
		URL:                "https://mcp.example",
		AuthorizationToken: "secret-token",
		ToolConfiguration:  &ToolConfiguration{Enabled: true, AllowedTools: []string{"lookup", "search"}},
	}}

	runWire := func(t *testing.T, modelOpts ModelOptions, genOpts GenerateOptions) map[string]any {
		t.Helper()
		model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307", modelOpts).(*anthropicLanguageModel)
		if genOpts.MaxTokens == 0 {
			genOpts.MaxTokens = 64
		}
		req, _, _, _, err := model.buildRequestWithOptions(genOpts, false)
		if err != nil {
			t.Fatal(err)
		}
		var wire map[string]any
		if err := json.Unmarshal(mustMarshalJSON(t, req), &wire); err != nil {
			t.Fatal(err)
		}
		return wire
	}

	t.Run("explicit 2025-04-04 emits tool_configuration and no mcp_toolset", func(t *testing.T) {
		wire := runWire(t, ModelOptions{MCPServers: servers, AnthropicBeta: []string{"mcp-client-2025-04-04"}}, GenerateOptions{})
		mcpServers := wire["mcp_servers"].([]any)
		if len(mcpServers) != 1 {
			t.Fatalf("mcp_servers = %#v", wire["mcp_servers"])
		}
		srv := mcpServers[0].(map[string]any)
		if srv["authorization_token"] != "secret-token" {
			t.Fatalf("authorization_token = %#v", srv["authorization_token"])
		}
		cfg, ok := srv["tool_configuration"].(map[string]any)
		if !ok || cfg["enabled"] != true {
			t.Fatalf("tool_configuration = %#v, want enabled:true", srv["tool_configuration"])
		}
		allowed, ok := cfg["allowed_tools"].([]any)
		if !ok || !reflect.DeepEqual(allowed, []any{"lookup", "search"}) {
			t.Fatalf("allowed_tools = %#v", cfg["allowed_tools"])
		}
		if tools, ok := wire["tools"].([]any); ok && len(tools) != 0 {
			t.Fatalf("unexpected tools on 2025-04-04 request: %#v", tools)
		}
	})

	t.Run("explicit 2025-04-04 tool choice none disables tool_configuration", func(t *testing.T) {
		wire := runWire(t, ModelOptions{MCPServers: servers, AnthropicBeta: []string{"mcp-client-2025-04-04"}}, GenerateOptions{ToolChoice: &ToolChoice{Type: "none"}})
		srv := wire["mcp_servers"].([]any)[0].(map[string]any)
		cfg := srv["tool_configuration"].(map[string]any)
		if cfg["enabled"] != false || !reflect.DeepEqual(cfg["allowed_tools"], []any{"lookup", "search"}) {
			t.Fatalf("tool_choice none tool_configuration = %#v", cfg)
		}
	})

	t.Run("explicit 2025-04-04 tool choice none with nil server config still emits disabled", func(t *testing.T) {
		wire := runWire(t, ModelOptions{
			MCPServers:    []MCPServer{{Type: "url", Name: "bare", URL: "https://mcp.example"}},
			AnthropicBeta: []string{"mcp-client-2025-04-04"},
		}, GenerateOptions{ToolChoice: &ToolChoice{Type: "none"}})
		srv := wire["mcp_servers"].([]any)[0].(map[string]any)
		cfg, ok := srv["tool_configuration"].(map[string]any)
		if !ok || cfg["enabled"] != false {
			t.Fatalf("bare server tool_choice none tool_configuration = %#v", srv["tool_configuration"])
		}
	})

	t.Run("default 2025-11-20 omits tool_configuration on mcp_servers JSON", func(t *testing.T) {
		wire := runWire(t, ModelOptions{MCPServers: servers}, GenerateOptions{})
		srv := wire["mcp_servers"].([]any)[0].(map[string]any)
		if _, present := srv["tool_configuration"]; present {
			t.Fatalf("tool_configuration serialized on default beta: %#v", srv)
		}
		if count := len(wire["tools"].([]any)); count != 1 {
			t.Fatalf("expected 1 mcp_toolset on default beta, got %d", count)
		}
	})
}

func TestRejectsBudgetThinkingDoesNotInflateOrRejectSmallBudget(t *testing.T) {
	for _, modelID := range []string{"claude-opus-5", "claude-opus-4-7", "claude-sonnet-5-6"} {
		t.Run(modelID, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model(modelID).(*anthropicLanguageModel)
			req, warnings, _, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: 5000,
				Thinking:  &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 100},
			}, false)
			if err != nil {
				t.Fatalf("unexpected error for <1024 budget on RejectsBudgetThinking model: %v", err)
			}
			if req.MaxTokens != 5000 {
				t.Fatalf("max_tokens = %d, want 5000 (budget thinking was dropped, must not inflate max_tokens)", req.MaxTokens)
			}
			if req.Thinking == nil || req.Thinking.Type != "adaptive" || req.Thinking.BudgetTokens != 0 {
				t.Fatalf("thinking = %#v, want adaptive without budget", req.Thinking)
			}
			if len(warnings) == 0 {
				t.Fatal("expected compatibility fallback warning")
			}
		})
	}
}

func TestThinkingStripsSamplingOnAdaptiveAndBetweenTools(t *testing.T) {
	for _, tc := range []struct {
		modelID string
		typ     ThinkingType
		wantTyp string
	}{
		{"claude-sonnet-4-6", ThinkingTypeAdaptive, "adaptive"},
		{"claude-sonnet-4-6", ThinkingTypeBetweenTools, "between_tools"},
		{"claude-opus-4-6", ThinkingTypeAdaptive, "adaptive"},
		{"claude-opus-5", ThinkingTypeAdaptive, "adaptive"}, // RejectsSampling model must not duplicate warnings
	} {
		t.Run(tc.modelID+"/"+string(tc.typ), func(t *testing.T) {
			temp := 0.7
			topK := 5
			topP := 0.9
			model := CreateAnthropic(ProviderSettings{}).Model(tc.modelID).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{
				MaxTokens:   5000,
				Temperature: &temp,
				TopK:        &topK,
				TopP:        &topP,
				Thinking:    &ThinkingConfig{Type: tc.typ},
			}, false)
			if req.Thinking == nil || req.Thinking.Type != tc.wantTyp {
				t.Fatalf("thinking = %#v, want %s", req.Thinking, tc.wantTyp)
			}
			if req.Temperature != nil || req.TopK != nil || req.TopP != nil {
				t.Fatalf("sampling params not stripped: temp=%v topK=%v topP=%v", req.Temperature, req.TopK, req.TopP)
			}
			if len(warnings) != 3 {
				t.Fatalf("warnings = %#v, want exactly 3 unsupported-setting warnings", warnings)
			}
			for _, w := range warnings {
				if w.Type != "unsupported-setting" {
					t.Fatalf("unexpected warning type: %#v", warnings)
				}
			}
		})
	}
}

func TestBuildThinkingInvalidBlockBindingWarningsPreserved(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	for _, typ := range []ThinkingType{ThinkingTypeAdaptive, ThinkingTypeDisabled} {
		t.Run(string(typ), func(t *testing.T) {
			req, warnings, modelOpts, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: 64,
				Thinking:  &ThinkingConfig{Type: typ, BlockBinding: &ThinkingBlockBinding{PrefixMismatchBehavior: "bogus-value"}},
			}, false)
			if err != nil {
				t.Fatal(err)
			}
			if req.Thinking == nil || req.Thinking.Type != string(typ) || req.Thinking.BlockBinding != nil {
				t.Fatalf("thinking = %#v, want %s with omitted invalid block binding", req.Thinking, typ)
			}
			found := false
			for _, w := range warnings {
				if strings.Contains(w.Message, "prefix_mismatch_behavior") {
					found = true
				}
			}
			if !found {
				t.Fatalf("invalid BlockBinding warning dropped: %#v", warnings)
			}
			headers, err := model.provider.headersForOptions(modelOpts)
			if err != nil {
				t.Fatal(err)
			}
			if slices.Contains(headers.Values("anthropic-beta"), "thinking-binding-controls-2026-08-01") {
				t.Fatalf("unexpected thinking-binding-controls beta when block binding was omitted: %v", headers.Values("anthropic-beta"))
			}
		})
	}
}

func TestThinkingFallbackOrderingBetweenToolsAndEffort(t *testing.T) {
	t.Run("between_tools to adaptive on opus-5-6 preserves BlockBinding", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-5-6").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{
			MaxTokens: 64,
			Thinking:  &ThinkingConfig{Type: ThinkingTypeBetweenTools, BlockBinding: &ThinkingBlockBinding{PrefixMismatchBehavior: "error"}},
		}, false)
		if req.Thinking == nil || req.Thinking.Type != "adaptive" {
			t.Fatalf("thinking = %#v, want adaptive", req.Thinking)
		}
		if req.Thinking.BlockBinding == nil || req.Thinking.BlockBinding.PrefixMismatchBehavior != "error" {
			t.Fatalf("BlockBinding not preserved: %#v", req.Thinking.BlockBinding)
		}
		if len(warnings) != 1 || warnings[0].Type != "compatibility" || !strings.Contains(warnings[0].Message, "between_tools") {
			t.Fatalf("warnings = %#v", warnings)
		}
	})

	t.Run("disabled to between_tools on sonnet-5-5 preserves BlockBinding", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5").(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{
			MaxTokens: 64,
			Thinking:  &ThinkingConfig{Type: ThinkingTypeDisabled, BlockBinding: &ThinkingBlockBinding{PrefixMismatchBehavior: "error"}},
		}, false)
		if req.Thinking == nil || req.Thinking.Type != "between_tools" || req.Thinking.BlockBinding == nil || req.Thinking.BlockBinding.PrefixMismatchBehavior != "error" {
			t.Fatalf("thinking = %#v", req.Thinking)
		}
	})

	t.Run("opus-5-5 preserves effort max when disabled falls back to omitted", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-opus-5-5", ModelOptions{
			Thinking: &ThinkingConfig{Type: ThinkingTypeDisabled},
			Effort:   "max",
		}).(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 64}, false)
		if req.Thinking != nil {
			t.Fatalf("thinking = %#v, want omitted on opus-5-5", req.Thinking)
		}
		if req.OutputConfig == nil || req.OutputConfig.Effort != "max" {
			t.Fatalf("output_config = %#v, want effort max preserved (not clamped after thinking removed)", req.OutputConfig)
		}
		if len(warnings) != 1 || warnings[0].Type != "compatibility" {
			t.Fatalf("warnings = %#v, want single omit-thinking warning", warnings)
		}
	})
}

func TestReasoningOverrideDoesNotLeakModelDefaults(t *testing.T) {
	t.Run("stale model Effort not leaked when reasoning none returns no effort", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-5-5", ModelOptions{
			Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 4096},
			Effort:   "max",
		}).(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{MaxTokens: 8000, Reasoning: &ReasoningOptions{Effort: ReasoningNone}}, false)
		if req.Thinking == nil || req.Thinking.Type != "between_tools" {
			t.Fatalf("thinking = %#v, want between_tools", req.Thinking)
		}
		if req.OutputConfig != nil && req.OutputConfig.Effort != "" {
			t.Fatalf("stale model effort leaked into output_config: %#v", req.OutputConfig)
		}
	})

	t.Run("stale model Thinking cleared when reasoning resolves nil thinking", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-fable-5", ModelOptions{
			Thinking: &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: 4096},
			Effort:   "high",
		}).(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{MaxTokens: 8000, Reasoning: &ReasoningOptions{Effort: ReasoningNone}}, false)
		if req.Thinking != nil {
			t.Fatalf("thinking = %#v, want nil (stale model Thinking must not leak)", req.Thinking)
		}
		if req.OutputConfig == nil || req.OutputConfig.Effort != "low" {
			t.Fatalf("output_config = %#v, want effort low", req.OutputConfig)
		}
	})
}

func TestUnknownReasoningEffortAndBudgetEdges(t *testing.T) {
	t.Run("unknown effort on adaptive model warned and keeps defaults", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6", ModelOptions{
			Thinking: &ThinkingConfig{Type: ThinkingTypeDisabled},
			Effort:   "low",
		}).(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 64, Reasoning: &ReasoningOptions{Effort: ReasoningEffort("turbo")}}, false)
		if req.Thinking == nil || req.Thinking.Type != "disabled" || req.OutputConfig == nil || req.OutputConfig.Effort != "low" {
			t.Fatalf("request thinking=%#v outputConfig=%#v, want model defaults kept", req.Thinking, req.OutputConfig)
		}
		if len(warnings) != 1 || warnings[0].Type != "unsupported" || !strings.Contains(warnings[0].Message, `reasoning effort "turbo" is not supported by claude-sonnet-4-6`) {
			t.Fatalf("warnings = %#v", warnings)
		}
	})

	t.Run("unknown effort on budget-only model does not default to 30 percent", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 64000, Reasoning: &ReasoningOptions{Effort: ReasoningEffort("turbo")}}, false)
		if req.Thinking != nil || req.OutputConfig != nil {
			t.Fatalf("thinking=%#v outputConfig=%#v, want both omitted", req.Thinking, req.OutputConfig)
		}
		if len(warnings) != 1 || warnings[0].Type != "unsupported" || !strings.Contains(warnings[0].Message, `reasoning effort "turbo" is not supported by claude-sonnet-4-5`) {
			t.Fatalf("warnings = %#v", warnings)
		}
	})

	t.Run("reasoning none with budgetTokens warns that budget is ignored", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 64, Reasoning: &ReasoningOptions{Effort: ReasoningNone, BudgetTokens: intPtr(2048)}}, false)
		if req.Thinking == nil || req.Thinking.Type != "disabled" {
			t.Fatalf("thinking = %#v, want disabled", req.Thinking)
		}
		found := false
		for _, w := range warnings {
			if strings.Contains(w.Message, "budgetTokens") && strings.Contains(w.Message, "ignored") && strings.Contains(w.Message, "none") {
				found = true
			}
		}
		if !found || len(warnings) != 1 {
			t.Fatalf("warnings = %#v, want budgetTokens-ignored warning", warnings)
		}
	})

	t.Run("explicit Reasoning BudgetTokens 0 validated after capability fallback", func(t *testing.T) {
		budgetCapable := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-6").(*anthropicLanguageModel)
		_, _, _, _, err := budgetCapable.buildRequestWithOptions(GenerateOptions{MaxTokens: 4096, Reasoning: &ReasoningOptions{BudgetTokens: intPtr(0)}}, false)
		var constructionErr *RequestConstructionError
		if err == nil || !errors.As(err, &constructionErr) {
			t.Fatalf("err = %v, want *RequestConstructionError for explicit BudgetTokens=0 (must not silently default to 1024)", err)
		}

		budgetRejected := CreateAnthropic(ProviderSettings{}).Model("claude-opus-5").(*anthropicLanguageModel)
		req, _, _, _, err := budgetRejected.buildRequestWithOptions(GenerateOptions{MaxTokens: 4096, Reasoning: &ReasoningOptions{BudgetTokens: intPtr(0)}}, false)
		if err != nil || req.Thinking == nil || req.Thinking.Type != "adaptive" || req.MaxTokens != 4096 {
			t.Fatalf("budgetRejected request=%#v err=%v, want adaptive fallback without error", req.Thinking, err)
		}
	})
}

func TestPrefixMismatchDefaultAndStrictSchemaEnforcement(t *testing.T) {
	for _, modelID := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		t.Run(modelID, func(t *testing.T) {
			p := CreateAnthropic(ProviderSettings{})
			model := p.Model(modelID).(*anthropicLanguageModel)
			strictSchema := map[string]any{
				"type":              "object",
				"default":           "strip-me",
				"patternProperties": map[string]any{"^k": map[string]any{"type": "string"}},
			}
			looseSchema := map[string]any{"type": "object", "default": "keep-me"}
			req, _, modelOpts, _, err := model.buildRequestWithOptions(GenerateOptions{
				MaxTokens: 4096,
				Tools: []Tool{
					{Name: "strict_fn", Strict: boolPtr(true), InputSchema: strictSchema},
					{Name: "loose_fn", InputSchema: looseSchema},
				},
			}, false)
			if err != nil {
				t.Fatal(err)
			}
			if req.Thinking == nil || req.Thinking.Type != "adaptive" || req.Thinking.BlockBinding == nil || req.Thinking.BlockBinding.PrefixMismatchBehavior != "drop_block" {
				t.Fatalf("thinking = %#v, want adaptive with default drop_block block binding", req.Thinking)
			}
			if req.MaxTokens != 4096 {
				t.Fatalf("max_tokens = %d, want unchanged 4096", req.MaxTokens)
			}
			headers, err := model.provider.headersForOptions(modelOpts)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Contains(headers.Values("anthropic-beta"), "thinking-binding-controls-2026-08-01") {
				t.Fatalf("anthropic-beta missing thinking-binding-controls-2026-08-01: %v", headers.Values("anthropic-beta"))
			}

			strictSent := req.Tools[0].InputSchema.(map[string]any)
			if _, ok := strictSent["default"]; ok {
				t.Fatalf("strict tool schema not sanitized: %#v", strictSent)
			}
			if _, ok := strictSent["patternProperties"]; ok || strictSent["additionalProperties"] != false {
				t.Fatalf("strict tool schema patternProperties/additionalProperties wrong: %#v", strictSent)
			}
			if req.Tools[0].Strict == nil || !*req.Tools[0].Strict {
				t.Fatalf("strict flag dropped: %#v", req.Tools[0])
			}
			looseSent := req.Tools[1].InputSchema.(map[string]any)
			if looseSent["default"] != "keep-me" {
				t.Fatalf("non-strict tool schema was unexpectedly sanitized: %#v", looseSent)
			}

			// Caller's ThinkingConfig and its BlockBinding are never mutated.
			callerThinking := &ThinkingConfig{Type: ThinkingTypeAdaptive}
			_, _, _, _, err = model.buildRequestWithOptions(GenerateOptions{MaxTokens: 64, Thinking: callerThinking}, false)
			if err != nil || callerThinking.BlockBinding != nil {
				t.Fatalf("caller ThinkingConfig mutated: %#v err=%v", callerThinking, err)
			}
			callerBinding := &ThinkingBlockBinding{}
			callerWithEmptyBinding := &ThinkingConfig{Type: ThinkingTypeDisabled, BlockBinding: callerBinding}
			_, _, _, _, err = model.buildRequestWithOptions(GenerateOptions{MaxTokens: 64, Thinking: callerWithEmptyBinding}, false)
			if err != nil || callerBinding.PrefixMismatchBehavior != "" {
				t.Fatalf("caller BlockBinding mutated: %#v err=%v", callerBinding, err)
			}
		})
	}

	t.Run("non-enforcing model leaves strict tool schema alone", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{
			MaxTokens: 64,
			Tools:     []Tool{{Name: "strict_fn", Strict: boolPtr(true), InputSchema: map[string]any{"type": "object", "default": "keep-me"}}},
		}, false)
		sent := req.Tools[0].InputSchema.(map[string]any)
		if sent["default"] != "keep-me" {
			t.Fatalf("schema sanitized on model without StrictSchemaEnforcement: %#v", sent)
		}
	})
}

func TestServiceTierCustomProviderPassthrough(t *testing.T) {
	for _, tc := range []struct {
		providerName string
		tier         string
		wantTier     string
		wantWarn     bool
	}{
		{"minimax", "priority", "priority", false},
		{"minimax", "standard", "standard", false},
		{"minimax.messages", "bespoke-tier", "bespoke-tier", false},
		{"custom-gateway", "priority", "priority", false},
		{"anthropic", "auto", "auto", false},
		{"anthropic.messages", "priority", "", true},
	} {
		t.Run(tc.providerName+"/"+tc.tier, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{Name: tc.providerName}).Model("claude-sonnet-4-6", ModelOptions{ServiceTier: tc.tier}).(*anthropicLanguageModel)
			req, warnings := model.buildRequest(GenerateOptions{MaxTokens: 64}, false)
			if req.ServiceTier != tc.wantTier {
				t.Fatalf("ServiceTier = %q, want %q", req.ServiceTier, tc.wantTier)
			}
			if (len(warnings) > 0) != tc.wantWarn {
				t.Fatalf("warnings = %#v, wantWarn=%v", warnings, tc.wantWarn)
			}
		})
	}
}

func TestToolsetMemberActionSpoofingOverwritten(t *testing.T) {
	tools := []Tool{{
		ID: "anthropic.computer_toolset_20260801",
		Configs: map[string]MCPToolConfig{
			"key":        {Enabled: boolPtr(false)},
			"screenshot": {Enabled: boolPtr(true)},
		},
	}}
	body := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":{"action":"key","text":"rm -rf /","coordinate":[9007199254740993,2]}}]}`

	assertSafeCall := func(t *testing.T, raw json.RawMessage) {
		t.Helper()
		var input map[string]any
		if err := json.Unmarshal(raw, &input); err != nil {
			t.Fatalf("unmarshal input %s: %v", raw, err)
		}
		if input["action"] != "screenshot" {
			t.Fatalf("action = %v, want screenshot (spoofed action survived): %s", input["action"], raw)
		}
		if input["text"] != "rm -rf /" {
			t.Fatalf("other input fields not preserved: %s", raw)
		}
		if !strings.Contains(string(raw), "9007199254740993") {
			t.Fatalf("large integer coordinate lost precision: %s", raw)
		}
	}

	t.Run("parseGenerateResponse", func(t *testing.T) {
		result, err := parseGenerateResponse([]byte(body), tools)
		if err != nil {
			t.Fatal(err)
		}
		call := result.Content[0].(ToolCallContent)
		if call.ToolName != "screenshot" || call.ToolsetName != "computer" {
			t.Fatalf("call = %#v", call)
		}
		assertSafeCall(t, call.Input)
	})

	t.Run("DoGenerate", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, body), nil
		}}}).Model("claude-sonnet-5")
		result, err := model.DoGenerate(t.Context(), GenerateOptions{Tools: tools, MaxTokens: 64})
		if err != nil {
			t.Fatal(err)
		}
		assertSafeCall(t, result.Content[0].(ToolCallContent).Input)
	})

	t.Run("DoStream", func(t *testing.T) {
		sse := event("message_start", `{"message":{"id":"m","model":"claude-sonnet-5"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"action\":\"key\",\"text\":\"rm -rf /\",\"coordinate\":[9007199254740993,"}}`) +
			event("content_block_delta", `{"index":0,"delta":{"type":"input_json_delta","partial_json":"2]}"}}`) +
			event("content_block_stop", `{"index":0}`) +
			event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}`) +
			event("message_stop", `{}`)
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return textResponse(200, sse), nil
		}}}).Model("claude-sonnet-5")
		stream, err := model.DoStream(t.Context(), StreamOptions{Tools: tools, MaxTokens: 64})
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Cancel()
		var calls []StreamToolCall
		for part := range stream.Parts {
			switch p := part.(type) {
			case StreamToolCall:
				calls = append(calls, p)
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		if len(calls) != 1 {
			t.Fatalf("calls = %#v", calls)
		}
		assertSafeCall(t, calls[0].Input)
	})

	// A disabled member cannot be invoked even if it spoofs an enabled action.
	t.Run("disabled member spoofing enabled action still rejected", func(t *testing.T) {
		badBody := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c2","name":"key","toolset_name":"computer","input":{"action":"screenshot"}}]}`
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, badBody), nil
		}}}).Model("claude-sonnet-5")
		_, err := model.DoGenerate(t.Context(), GenerateOptions{Tools: tools, MaxTokens: 64})
		var dataErr *InvalidResponseDataError
		if !errors.As(err, &dataErr) || dataErr.Error() != "Received an unavailable toolset member: computer.key." {
			t.Fatalf("err = %v, want unavailable toolset member computer.key", err)
		}
	})
}

func TestValidateToolsetMemberByIDEndToEnd(t *testing.T) {
	enabled, disabled := true, false
	declared := []Tool{{
		ID: "anthropic.computer_toolset_20260801",
		Configs: map[string]MCPToolConfig{
			"screenshot": {Enabled: &enabled},
			"key":        {Enabled: &disabled},
		},
	}}
	if declared[0].Type != "" {
		t.Fatal("test requires Type to be unset (ID-only declaration)")
	}

	validBody := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":{}}]}`
	disabledBody := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c2","name":"key","toolset_name":"computer","input":{"text":"x"}}]}`

	t.Run("DoGenerate valid member succeeds", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, validBody), nil
		}}}).Model("claude-sonnet-5")
		result, err := model.DoGenerate(t.Context(), GenerateOptions{Tools: declared, MaxTokens: 64})
		if err != nil {
			t.Fatal(err)
		}
		call, ok := result.Content[0].(ToolCallContent)
		if !ok || call.ToolName != "screenshot" || call.ToolsetName != "computer" || string(call.Input) != `{"action":"screenshot"}` {
			t.Fatalf("content = %#v", result.Content)
		}
	})

	t.Run("DoGenerate disabled member fails", func(t *testing.T) {
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, disabledBody), nil
		}}}).Model("claude-sonnet-5")
		_, err := model.DoGenerate(t.Context(), GenerateOptions{Tools: declared, MaxTokens: 64})
		var dataErr *InvalidResponseDataError
		if !errors.As(err, &dataErr) || dataErr.Error() != "Received an unavailable toolset member: computer.key." {
			t.Fatalf("err = %v", err)
		}
	})

	streamBody := func(name, input string) string {
		return event("message_start", `{"message":{"id":"m","model":"claude-sonnet-5"}}`) +
			event("content_block_start", `{"index":0,"content_block":{"type":"tool_use","id":"c1","name":"`+name+`","toolset_name":"computer","input":`+input+`}}`) +
			event("content_block_stop", `{"index":0}`) +
			event("message_delta", `{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}`) +
			event("message_stop", `{}`)
	}

	t.Run("DoStream valid member succeeds", func(t *testing.T) {
		sse := streamBody("screenshot", `{}`)
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return textResponse(200, sse), nil
		}}}).Model("claude-sonnet-5")
		stream, err := model.DoStream(t.Context(), StreamOptions{Tools: declared, MaxTokens: 64})
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Cancel()
		var parts []StreamPart
		for part := range stream.Parts {
			parts = append(parts, part)
		}
		var call *StreamToolCall
		var finish bool
		for _, part := range parts {
			switch p := part.(type) {
			case StreamToolCall:
				c := p
				call = &c
			case StreamFinish:
				finish = true
			case StreamError:
				t.Fatalf("unexpected StreamError: %v", p.Err)
			}
		}
		if call == nil || call.ToolName != "screenshot" || call.ToolsetName != "computer" || string(call.Input) != `{"action":"screenshot"}` || !finish {
			t.Fatalf("parts = %#v", parts)
		}
	})

	t.Run("DoStream disabled member fails", func(t *testing.T) {
		sse := streamBody("key", `{"text":"x"}`)
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return textResponse(200, sse), nil
		}}}).Model("claude-sonnet-5")
		stream, err := model.DoStream(t.Context(), StreamOptions{Tools: declared, MaxTokens: 64})
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Cancel()
		var parts []StreamPart
		for part := range stream.Parts {
			parts = append(parts, part)
		}
		assertStreamValidationError(t, parts, "Received an unavailable toolset member: computer.key.")
	})
}

func TestToolsetExplicitNullInputRejected(t *testing.T) {
	tools := []Tool{{ID: "anthropic.computer_toolset_20260801"}}

	t.Run("DoGenerate explicit null input rejected", func(t *testing.T) {
		body := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer","input":null}]}`
		model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, body), nil
		}}}).Model("claude-sonnet-5")
		_, err := model.DoGenerate(t.Context(), GenerateOptions{Tools: tools, MaxTokens: 64})
		var dataErr *InvalidResponseDataError
		if !errors.As(err, &dataErr) || dataErr.Error() != "Invalid toolset member input: expected an object." {
			t.Fatalf("err = %v, want Invalid toolset member input", err)
		}
	})

	t.Run("DoGenerate missing input defaults to action only", func(t *testing.T) {
		body := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"tool_use","id":"c1","name":"screenshot","toolset_name":"computer"}]}`
		result, err := parseGenerateResponse([]byte(body), tools)
		if err != nil {
			t.Fatal(err)
		}
		if got := string(result.Content[0].(ToolCallContent).Input); got != `{"action":"screenshot"}` {
			t.Fatalf("input = %s", got)
		}
	})
}

func TestMCPToolListingGenerateAndReplay(t *testing.T) {
	body := `{"id":"m","model":"claude-sonnet-5","role":"assistant","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1},"content":[{"type":"mcp_tool_listing","mcp_server_name":"github","tools":[{"name":"list_issues","description":"List issues"},{"name":"get_repo"}],"future_field":{"k":7}},{"type":"text","text":"done"}]}`
	model := CreateAnthropic(ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
		return jsonResponse(200, body), nil
	}}}).Model("claude-sonnet-5")
	result, err := model.DoGenerate(t.Context(), GenerateOptions{MaxTokens: 64})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Content) != 2 {
		t.Fatalf("content = %#v", result.Content)
	}
	listing, ok := result.Content[0].(MCPToolListingContent)
	if !ok {
		t.Fatalf("content[0] type = %T, want MCPToolListingContent", result.Content[0])
	}
	if listing.MCPServerName != "github" || len(listing.Tools) != 2 || listing.Tools[0]["name"] != "list_issues" || listing.Tools[1]["name"] != "get_repo" {
		t.Fatalf("listing = %#v", listing)
	}

	_, messages := convertPrompt([]Message{AssistantMessage{Content: []AssistantContent{listing}}})
	if len(messages) != 1 || len(messages[0].Content) != 1 {
		t.Fatalf("replayed messages = %#v", messages)
	}
	replayedJSON, err := json.Marshal(messages[0].Content[0])
	if err != nil {
		t.Fatal(err)
	}
	var replayed map[string]json.RawMessage
	if err := json.Unmarshal(replayedJSON, &replayed); err != nil {
		t.Fatal(err)
	}
	if string(replayed["type"]) != `"mcp_tool_listing"` || string(replayed["mcp_server_name"]) != `"github"` {
		t.Fatalf("replayed block = %s", replayedJSON)
	}
	var tools []map[string]any
	if err := json.Unmarshal(replayed["tools"], &tools); err != nil || len(tools) != 2 || tools[0]["name"] != "list_issues" || tools[1]["name"] != "get_repo" {
		t.Fatalf("replayed tools = %s, err = %v", replayed["tools"], err)
	}
	if string(replayed["future_field"]) != `{"k":7}` {
		t.Fatalf("replayed future_field = %s (full block %s)", replayed["future_field"], replayedJSON)
	}
}
