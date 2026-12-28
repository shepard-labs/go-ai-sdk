package anthropic

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestCreateAnthropicProvider(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	p := CreateAnthropic(ProviderSettings{})
	if p == nil {
		t.Fatal("expected provider")
	}
	if p.Err() != nil {
		t.Fatalf("unexpected provider error: %v", p.Err())
	}
	if p.Name() != "anthropic" {
		t.Fatalf("unexpected provider name: %q", p.Name())
	}
	headers := mustHeadersForOptions(t, p.(*anthropicProvider), ModelOptions{})
	if got := headers.Get("anthropic-version"); got != anthropicVersion {
		t.Fatalf("anthropic-version = %q, want %q", got, anthropicVersion)
	}
	if got := headers.Get("User-Agent"); got != "ai-sdk-go/anthropic/"+Version {
		t.Fatalf("User-Agent = %q", got)
	}
}

func TestCreateAnthropicProviderWithAPIKey(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	p := CreateAnthropic(ProviderSettings{APIKey: "key"}).(*anthropicProvider)
	headers := mustHeadersForOptions(t, p, ModelOptions{})
	if got := headers.Get("x-api-key"); got != "key" {
		t.Fatalf("x-api-key = %q", got)
	}
	if got := headers.Get("Authorization"); got != "" {
		t.Fatalf("Authorization = %q", got)
	}
}

func TestCreateAnthropicProviderWithAuthToken(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	p := CreateAnthropic(ProviderSettings{AuthToken: "token"}).(*anthropicProvider)
	headers := mustHeadersForOptions(t, p, ModelOptions{})
	if got := headers.Get("Authorization"); got != "Bearer token" {
		t.Fatalf("Authorization = %q", got)
	}
	if got := headers.Get("x-api-key"); got != "" {
		t.Fatalf("x-api-key = %q", got)
	}
}

func TestCreateAnthropicProviderBothAuthMethods(t *testing.T) {
	p := CreateAnthropic(ProviderSettings{APIKey: "key", AuthToken: "token"})
	if !errors.Is(p.Err(), ErrMultipleAuthMethods) {
		t.Fatalf("Err() = %v, want %v", p.Err(), ErrMultipleAuthMethods)
	}
}

func TestCreateAnthropicProviderEnvFallback(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "env-key")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	if got := mustHeadersForOptions(t, p, ModelOptions{}).Get("x-api-key"); got != "env-key" {
		t.Fatalf("x-api-key = %q", got)
	}

	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "env-token")
	p = CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	if got := mustHeadersForOptions(t, p, ModelOptions{}).Get("Authorization"); got != "Bearer env-token" {
		t.Fatalf("Authorization = %q", got)
	}
}

func TestCreateAnthropicProviderCustomHeaders(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	headers := http.Header{"X-Test": []string{"value"}}
	p := CreateAnthropic(ProviderSettings{Headers: headers}).(*anthropicProvider)
	if got := mustHeadersForOptions(t, p, ModelOptions{}).Get("X-Test"); got != "value" {
		t.Fatalf("X-Test = %q", got)
	}
}

func TestAnthropicDefaultProvider(t *testing.T) {
	if Anthropic == nil {
		t.Fatal("expected default provider")
	}
}

func TestProviderModel(t *testing.T) {
	model := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307")
	if model == nil {
		t.Fatal("expected model")
	}
	if got := model.ModelID(); got != "claude-3-haiku-20240307" {
		t.Fatalf("ModelID() = %q", got)
	}
}

func TestProviderChat(t *testing.T) {
	if model := CreateAnthropic(ProviderSettings{}).Chat("claude-3-haiku-20240307"); model == nil {
		t.Fatal("expected chat model")
	}
}

func TestProviderMessages(t *testing.T) {
	if model := CreateAnthropic(ProviderSettings{}).Messages("claude-3-haiku-20240307"); model == nil {
		t.Fatal("expected messages model")
	}
}

func TestProviderTools(t *testing.T) {
	tools := CreateAnthropic(ProviderSettings{}).Tools()
	if tools.ToolNameMapping == nil {
		t.Fatal("expected tool name mapping")
	}
}

func TestModelCapabilitiesForID(t *testing.T) {
	tests := map[string]ModelCapabilities{
		"claude-sonnet-5-5":         {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true, SupportsBetweenToolsThinking: true},
		"claude-opus-5-5":           {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true},
		"claude-haiku-5-5":          {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsBudgetThinking: true},
		"claude-fable-5-1":          {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true},
		"claude-opus-4-8":           {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsBudgetThinking: true},
		"claude-opus-4-7":           {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsBudgetThinking: true},
		"claude-sonnet-4-6":         {MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true},
		"claude-opus-4-6":           {MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true},
		"claude-sonnet-4-5":         {MaxOutputTokens: 64000, StructuredOutput: true},
		"claude-opus-4-5":           {MaxOutputTokens: 64000, StructuredOutput: true},
		"claude-haiku-4-5":          {MaxOutputTokens: 64000, StructuredOutput: true},
		"claude-haiku-4-5-20251001": {MaxOutputTokens: 64000, StructuredOutput: true},
		"claude-opus-4-1":           {MaxOutputTokens: 32000, StructuredOutput: true},
		"claude-sonnet-4":           {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true},
		"claude-opus-4":             {MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true},
		"claude-3-haiku-20240307":   {MaxOutputTokens: 4096},
	}
	for modelID, want := range tests {
		if got := ModelCapabilitiesForID(modelID); got != want {
			t.Fatalf("ModelCapabilitiesForID(%q) = %+v, want %+v", modelID, got, want)
		}
	}
}

func TestModelCapabilitiesUnknownModel(t *testing.T) {
	want := ModelCapabilities{MaxOutputTokens: 4096}
	if got := ModelCapabilitiesForID("unknown"); got != want {
		t.Fatalf("ModelCapabilitiesForID(unknown) = %+v, want %+v", got, want)
	}
}

func TestBetaHeadersAutoAdded(t *testing.T) {
	budget := 100
	p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	headers := mustHeadersForOptions(t, p, ModelOptions{
		StructuredOutputMode: StructuredOutputModeJSONTool,
		Container:            &Container{Skills: []Skill{{SkillID: "skill"}}},
		MCPServers:           []MCPServer{{Name: "mcp"}},
		ContextManagement:    &ContextManagement{Edits: []ContextManagementEdit{CompactEdit{Type: "compact"}}},
		TaskBudget:           &budget,
		Speed:                "fast",
	})
	want := []string{
		"structured-outputs-2025-11-13",
		"skills-2025-10-02",
		"files-api-2025-04-14",
		"mcp-client-2025-11-20",
		"context-management-2025-06-27",
		"compact-2026-01-12",
		"task-budgets-2026-03-13",
		"fast-mode-2026-02-01",
	}
	if got := headers.Values("anthropic-beta"); !reflect.DeepEqual(got, want) {
		t.Fatalf("anthropic-beta = %#v, want %#v", got, want)
	}
}

func TestBetaHeadersCustom(t *testing.T) {
	p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	headers := mustHeadersForOptions(t, p, ModelOptions{AnthropicBeta: []string{"custom-beta", "custom-beta"}})
	want := []string{"custom-beta"}
	if got := headers.Values("anthropic-beta"); !reflect.DeepEqual(got, want) {
		t.Fatalf("anthropic-beta = %#v, want %#v", got, want)
	}
}

func TestBaseURLNormalization(t *testing.T) {
	tests := map[string]string{
		"":                                defaultBaseURL,
		"https://api.anthropic.com":       defaultBaseURL,
		"https://api.anthropic.com/":      defaultBaseURL,
		"https://api.anthropic.com/v1":    "https://api.anthropic.com/v1",
		"https://api.anthropic.com/path/": "https://api.anthropic.com/path/",
		"https://proxy.example/":          "https://proxy.example/",
	}
	for input, want := range tests {
		got := CreateAnthropic(ProviderSettings{BaseURL: input}).(*anthropicProvider).baseURL
		if got != want {
			t.Fatalf("base URL %q = %q, want %q", input, got, want)
		}
	}
}

func TestAdversarialModelIDs(t *testing.T) {
	unknownNewer := ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, RejectsSampling: true, SupportsAdaptiveThinking: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true}
	tests := []struct {
		id            string
		known, claude bool
		caps          ModelCapabilities
	}{
		{"my-claude-sonnet-4-5", false, false, ModelCapabilities{MaxOutputTokens: 4096}},
		{"claude-sonnet-4-unknown", true, true, ModelCapabilities{MaxOutputTokens: 64000}},
		{"claude-sonnet-4-5-20250929", true, true, ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}},
		{"claude-3-haiku-20240307", true, true, ModelCapabilities{MaxOutputTokens: 4096}},
		{"claude-sonnet-6", false, true, unknownNewer},
		{"legacy/claude-sonnet-4-5", false, false, ModelCapabilities{MaxOutputTokens: 4096}},
		{"claude-sonnet-4", false, true, unknownNewer},
		{"claude-opus-4", false, true, unknownNewer},
		{"claude-sonnet-4-1", true, true, ModelCapabilities{MaxOutputTokens: 64000}},
		{"claude-opus-4@20250101", true, true, ModelCapabilities{MaxOutputTokens: 32000}},
	}
	for _, tc := range tests {
		t.Run(tc.id, func(t *testing.T) {
			caps, known := modelCapabilities(tc.id)
			if known != tc.known || isClaudeModel(tc.id) != tc.claude || caps != tc.caps {
				t.Fatalf("caps = %#v, known = %v, claude = %v", caps, known, isClaudeModel(tc.id))
			}
		})
	}
}

func TestEndpointJoinsPathAndPreservesQuery(t *testing.T) {
	fetch := &captureFetcher{}
	p := CreateAnthropic(ProviderSettings{BaseURL: "https://proxy.example/custom/v1/?tenant=a#configured", Fetch: fetch})
	_, err := p.Model("custom").DoGenerate(context.Background(), GenerateOptions{MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := fetch.request.URL.Path; got != "/custom/v1/messages" {
		t.Fatalf("path = %q", got)
	}
	if got := fetch.request.URL.RawQuery; got != "tenant=a" {
		t.Fatalf("query = %q", got)
	}
	if strings.Contains(fetch.request.URL.RequestURI(), "#") {
		t.Fatalf("fragment transmitted in %q", fetch.request.URL.RequestURI())
	}
	if got := p.(*anthropicProvider).baseURL; got != "https://proxy.example/custom/v1/?tenant=a#configured" {
		t.Fatalf("base URL = %q", got)
	}
}

func TestInvalidBaseURLTypedError(t *testing.T) {
	for _, baseURL := range []string{"://bad", "relative/path"} {
		p := CreateAnthropic(ProviderSettings{BaseURL: baseURL})
		var target *InvalidBaseURLError
		if !errors.As(p.Err(), &target) {
			t.Fatalf("provider error for %q = %v", baseURL, p.Err())
		}
	}
}

func TestInvalidBaseURLPrecedesMultipleAuthMethods(t *testing.T) {
	p := CreateAnthropic(ProviderSettings{BaseURL: "://bad", APIKey: "key", AuthToken: "token"})
	var target *InvalidBaseURLError
	if !errors.As(p.Err(), &target) {
		t.Fatalf("provider error = %v, want *InvalidBaseURLError", p.Err())
	}
}

func TestSamplingExclusivityIsClaudeOnly(t *testing.T) {
	temperature, topP := 0.5, 0.8
	claude := CreateAnthropic(ProviderSettings{}).Model("claude-3-haiku-20240307").(*anthropicLanguageModel)
	req, warnings := claude.buildRequest(GenerateOptions{MaxTokens: 10, Temperature: &temperature, TopP: &topP}, false)
	if req.TopP != nil || len(warnings) == 0 {
		t.Fatalf("Claude topP/warnings = %#v/%#v", req.TopP, warnings)
	}
	custom := CreateAnthropic(ProviderSettings{}).Model("minimax-custom").(*anthropicLanguageModel)
	req, warnings = custom.buildRequest(GenerateOptions{MaxTokens: 10, Temperature: &temperature, TopP: &topP}, false)
	if req.Temperature == nil || req.TopP == nil || len(warnings) != 0 {
		t.Fatalf("custom sampling/warnings = %#v/%#v/%#v", req.Temperature, req.TopP, warnings)
	}
}

func TestToolSearchBetaIsExplicitOnlyAndDeduped(t *testing.T) {
	p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
	opts := ModelOptions{RequestTools: []Tool{{ID: "anthropic.tool_search_regex_20251119"}}}
	if got := mustHeadersForOptions(t, p, opts).Values("anthropic-beta"); len(got) != 0 {
		t.Fatalf("automatic tool search beta = %#v", got)
	}
	opts.AnthropicBeta = []string{"tool-search-2025-11-19", "tool-search-2025-11-19"}
	got := mustHeadersForOptions(t, p, opts).Values("anthropic-beta")
	if len(got) != 1 || got[0] != "tool-search-2025-11-19" {
		t.Fatalf("explicit tool search beta = %#v", got)
	}
}

func TestMCPBetaHeadersExplicitAndConflicts(t *testing.T) {
	servers := []MCPServer{{Name: "server"}}
	t.Run("explicit 2025-04-04 suppresses default", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
		got := mustHeadersForOptions(t, p, ModelOptions{MCPServers: servers, AnthropicBeta: []string{"mcp-client-2025-04-04"}}).Values("anthropic-beta")
		if !reflect.DeepEqual(got, []string{"mcp-client-2025-04-04"}) {
			t.Fatalf("anthropic-beta = %#v", got)
		}
	})
	t.Run("comma separated betas are split", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{}).(*anthropicProvider)
		got := mustHeadersForOptions(t, p, ModelOptions{MCPServers: servers, AnthropicBeta: []string{"foo,mcp-client-2025-11-20"}}).Values("anthropic-beta")
		if !reflect.DeepEqual(got, []string{"foo", "mcp-client-2025-11-20"}) {
			t.Fatalf("anthropic-beta = %#v", got)
		}
	})
	t.Run("header anthropic-beta suppresses default", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{Headers: http.Header{"anthropic-beta": []string{"mcp-client-2025-04-04"}}}).(*anthropicProvider)
		got := mustHeadersForOptions(t, p, ModelOptions{MCPServers: servers}).Values("anthropic-beta")
		if !reflect.DeepEqual(got, []string{"mcp-client-2025-04-04"}) {
			t.Fatalf("anthropic-beta = %#v", got)
		}
	})
	t.Run("same beta twice is not a conflict", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{Headers: http.Header{"anthropic-beta": []string{"mcp-client-2025-11-20"}}}).(*anthropicProvider)
		headers, err := p.headersForOptions(ModelOptions{MCPServers: servers, AnthropicBeta: []string{"mcp-client-2025-11-20"}})
		if err != nil {
			t.Fatalf("duplicate identical MCP beta errored: %v", err)
		}
		if got := headers.Values("anthropic-beta"); !reflect.DeepEqual(got, []string{"mcp-client-2025-11-20"}) {
			t.Fatalf("anthropic-beta = %#v, want single value", got)
		}
	})
	t.Run("header betas are not duplicated by anthropicBeta or auto betas", func(t *testing.T) {
		countToken := func(headers http.Header, token string) int {
			count := 0
			for _, beta := range splitBetaValues(headers.Values("anthropic-beta")) {
				if strings.EqualFold(beta, token) {
					count++
				}
			}
			return count
		}

		t.Run("mcp beta in header and anthropicBeta", func(t *testing.T) {
			p := CreateAnthropic(ProviderSettings{Headers: http.Header{"anthropic-beta": []string{"mcp-client-2025-11-20"}}}).(*anthropicProvider)
			headers := mustHeadersForOptions(t, p, ModelOptions{MCPServers: servers, AnthropicBeta: []string{"mcp-client-2025-11-20"}})
			if got := headers.Values("anthropic-beta"); !reflect.DeepEqual(got, []string{"mcp-client-2025-11-20"}) {
				t.Fatalf("anthropic-beta = %#v, want [mcp-client-2025-11-20]", got)
			}
		})

		t.Run("auto betas in header, anthropicBeta, and options", func(t *testing.T) {
			p := CreateAnthropic(ProviderSettings{Headers: http.Header{
				"ANTHROPIC-BETA": []string{"files-api-2025-04-14, compact-2026-01-12"},
			}}).(*anthropicProvider)
			headers := mustHeadersForOptions(t, p, ModelOptions{
				Container:         &Container{Skills: []Skill{{SkillID: "skill"}}},
				ContextManagement: &ContextManagement{Edits: []ContextManagementEdit{CompactEdit{Type: "compact"}}},
				AnthropicBeta:     []string{"FILES-API-2025-04-14", "compact-2026-01-12"},
			})
			for _, token := range []string{"files-api-2025-04-14", "compact-2026-01-12"} {
				if got := countToken(headers, token); got != 1 {
					t.Fatalf("token %q emitted %d times in %#v, want 1", token, got, headers.Values("anthropic-beta"))
				}
			}
		})
	})
	t.Run("uppercase MCP beta in header suppresses default and gates toolsets", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{Headers: http.Header{"anthropic-beta": []string{"MCP-CLIENT-2025-04-04"}}}).(*anthropicProvider)
		got := mustHeadersForOptions(t, p, ModelOptions{MCPServers: servers}).Values("anthropic-beta")
		if !reflect.DeepEqual(got, []string{"MCP-CLIENT-2025-04-04"}) {
			t.Fatalf("anthropic-beta = %#v, want only header beta without default", got)
		}

		p11 := CreateAnthropic(ProviderSettings{Headers: http.Header{"anthropic-beta": []string{"MCP-CLIENT-2025-11-20"}}}).(*anthropicProvider)
		got11 := mustHeadersForOptions(t, p11, ModelOptions{MCPServers: servers}).Values("anthropic-beta")
		if !reflect.DeepEqual(got11, []string{"MCP-CLIENT-2025-11-20"}) {
			t.Fatalf("anthropic-beta = %#v, want only header beta without default", got11)
		}
		model := p11.Model("claude-3-haiku-20240307", ModelOptions{
			MCPServers: []MCPServer{{Type: "url", Name: "server", URL: "https://mcp.example"}},
		}).(*anthropicLanguageModel)
		req, _ := model.buildRequest(GenerateOptions{MaxTokens: 16}, false)
		toolsets := 0
		for _, tool := range req.Tools {
			if tool.Type == "mcp_toolset" {
				toolsets++
			}
		}
		if toolsets != 1 {
			t.Fatalf("mcp_toolset count = %d for uppercase MCP-CLIENT-2025-11-20, want 1", toolsets)
		}
	})
	for _, tc := range []struct {
		name        string
		headerBetas string
		anthropic   []string
	}{
		{name: "two in anthropicBeta", anthropic: []string{"mcp-client-2025-04-04", "mcp-client-2025-11-20"}},
		{name: "comma separated conflict", anthropic: []string{"mcp-client-2025-04-04,mcp-client-2025-11-20"}},
		{name: "across headers and anthropicBeta", headerBetas: "mcp-client-2025-04-04", anthropic: []string{"mcp-client-2025-11-20"}},
		{name: "uppercase header conflicts with lowercase anthropicBeta", headerBetas: "MCP-CLIENT-2025-04-04", anthropic: []string{"mcp-client-2025-11-20"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headers := http.Header{}
			if tc.headerBetas != "" {
				headers.Set("anthropic-beta", tc.headerBetas)
			}
			p := CreateAnthropic(ProviderSettings{Headers: headers}).(*anthropicProvider)
			_, err := p.headersForOptions(ModelOptions{MCPServers: servers, AnthropicBeta: tc.anthropic})
			var invalidArg *InvalidArgumentError
			if !errors.As(err, &invalidArg) {
				t.Fatalf("error = %T %v, want *InvalidArgumentError", err, err)
			}
			if invalidArg.Argument != "anthropic-beta" || invalidArg.Message != mcpConnectorConflictMessage {
				t.Fatalf("InvalidArgumentError = %#v, want Argument %q and Message %q", invalidArg, "anthropic-beta", mcpConnectorConflictMessage)
			}
		})
	}
	t.Run("explicitMCPBeta returns lowercased token and typed conflict error", func(t *testing.T) {
		got, err := explicitMCPBeta([]string{"MCP-CLIENT-2025-11-20"}, nil)
		if err != nil || got != "mcp-client-2025-11-20" {
			t.Fatalf("explicitMCPBeta uppercase = %q, %v; want %q, nil", got, err, "mcp-client-2025-11-20")
		}
		_, err = explicitMCPBeta([]string{"MCP-CLIENT-2025-04-04"}, []string{"mcp-client-2025-11-20"})
		var invalidArg *InvalidArgumentError
		if !errors.As(err, &invalidArg) {
			t.Fatalf("explicitMCPBeta conflict error = %T %v, want *InvalidArgumentError", err, err)
		}
		if invalidArg.Argument != "anthropic-beta" || invalidArg.Message != mcpConnectorConflictMessage {
			t.Fatalf("explicitMCPBeta InvalidArgumentError = %#v, want Argument %q and Message %q", invalidArg, "anthropic-beta", mcpConnectorConflictMessage)
		}
	})
}

func TestStopReasons(t *testing.T) {
	tests := map[string]FinishReason{
		"pause_turn":                    FinishReasonStop,
		"end_turn":                      FinishReasonStop,
		"stop_sequence":                 FinishReasonStop,
		"refusal":                       FinishReasonContentFilter,
		"schema_enforcement_failed":     FinishReasonError,
		"tool_use":                      FinishReasonToolCalls,
		"max_tokens":                    FinishReasonLength,
		"model_context_window_exceeded": FinishReasonLength,
		"compaction":                    FinishReasonOther,
		"future":                        FinishReasonUnknown,
	}
	for raw, want := range tests {
		if got := FinishReasonFromStopReason(raw); got != want {
			t.Fatalf("stop reason %q = %q, want %q", raw, got, want)
		}
	}
}

func TestAuthTokenProviderSync(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	fetch := &captureFetcher{}
	calls := 0
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) {
			calls++
			return "sync-token", nil
		},
		Fetch: fetch,
	})
	if p.Err() != nil {
		t.Fatalf("unexpected provider error: %v", p.Err())
	}
	if calls != 0 {
		t.Fatalf("provider called at construction %d times", calls)
	}
	if _, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("provider calls = %d, want 1", calls)
	}
	if got := fetch.request.Header.Get("Authorization"); got != "Bearer sync-token" {
		t.Fatalf("Authorization = %q", got)
	}
	if got := fetch.request.Header.Get("x-api-key"); got != "" {
		t.Fatalf("x-api-key = %q", got)
	}
	if got := fetch.request.Header.Values("anthropic-beta"); len(got) != 0 {
		t.Fatalf("anthropic-beta = %v, want none", got)
	}
}

func TestAuthTokenProviderResolvedPerRequest(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	tokens := []string{"first-token", "refreshed-token"}
	calls := 0
	var authHeaders []string
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(ctx context.Context) (string, error) {
			next := tokens[calls]
			calls++
			ch := make(chan string, 1)
			go func() { ch <- next }()
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case token := <-ch:
				return token, nil
			}
		},
		Fetch: roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
			authHeaders = append(authHeaders, req.Header.Get("Authorization"))
			return jsonResponse(http.StatusOK, `{"id":"id","content":[],"usage":{}}`), nil
		}},
	})
	model := p.Model("claude-3-haiku-20240307")
	for range 2 {
		if _, err := model.DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
			t.Fatal(err)
		}
	}
	if calls != 2 {
		t.Fatalf("provider calls = %d, want 2", calls)
	}
	want := []string{"Bearer first-token", "Bearer refreshed-token"}
	if !reflect.DeepEqual(authHeaders, want) {
		t.Fatalf("Authorization headers = %#v, want %#v", authHeaders, want)
	}
}

func TestAuthTokenProviderStreamResolvedPerRequest(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	tokens := []string{"stream-token-1", "stream-token-2"}
	calls := 0
	var authHeaders []string
	sse := "event: message_start\ndata: {\"message\":{\"id\":\"msg_1\",\"model\":\"claude-3-haiku-20240307\"}}\n\n" +
		"event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n" +
		"event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {}\n\n"
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) {
			token := tokens[calls]
			calls++
			return token, nil
		},
		Fetch: roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
			authHeaders = append(authHeaders, req.Header.Get("Authorization"))
			return textResponse(http.StatusOK, sse), nil
		}},
	})
	model := p.Model("claude-3-haiku-20240307")
	for range 2 {
		result, err := model.DoStream(t.Context(), StreamOptions{MaxTokens: 1})
		if err != nil {
			t.Fatal(err)
		}
		for range result.Stream {
		}
	}
	if calls != 2 {
		t.Fatalf("provider calls = %d, want 2", calls)
	}
	want := []string{"Bearer stream-token-1", "Bearer stream-token-2"}
	if !reflect.DeepEqual(authHeaders, want) {
		t.Fatalf("Authorization headers = %#v, want %#v", authHeaders, want)
	}
}

func TestAuthTokenProviderEmptyTokenOmitsAuthorization(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	for _, tc := range []struct{ name, token string }{{"empty", ""}, {"whitespace", "   "}} {
		t.Run(tc.name, func(t *testing.T) {
			var authHeaders []string
			p := CreateAnthropic(ProviderSettings{
				AuthTokenProvider: func(context.Context) (string, error) { return tc.token, nil },
				Fetch: roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
					authHeaders = append(authHeaders, req.Header.Values("Authorization")...)
					if _, ok := req.Header["Authorization"]; ok {
						return nil, errors.New("Authorization header present on outgoing request")
					}
					return jsonResponse(http.StatusOK, `{"id":"id","content":[],"usage":{}}`), nil
				}},
			})
			provider := p.(*anthropicProvider)
			if provider.authTokenProvider == nil {
				t.Fatal("anthropicProvider.authTokenProvider was not stored")
			}
			if _, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
				t.Fatal(err)
			}
			if len(authHeaders) != 0 {
				t.Fatalf("Authorization headers = %#v, want none (not 'Bearer ')", authHeaders)
			}
		})
	}
}

func TestAuthTokenProviderError(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	cause := errors.New("token exchange failed")
	providerCalls, fetchCalls := 0, 0
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) {
			providerCalls++
			return "", cause
		},
		Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			fetchCalls++
			return nil, errors.New("unexpected transport call")
		}},
		Retry: &RetryOptions{MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})
	_, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1})
	if err == nil || !errors.Is(err, cause) || !strings.Contains(err.Error(), cause.Error()) {
		t.Fatalf("DoGenerate error = %v, want wrapped %v", err, cause)
	}
	if providerCalls != 1 || fetchCalls != 0 {
		t.Fatalf("providerCalls = %d, fetchCalls = %d, want 1 and 0", providerCalls, fetchCalls)
	}
}

func TestAuthTokenProviderConflicts(t *testing.T) {
	t.Run("AuthToken and AuthTokenProvider", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
		providerCalls, fetchCalls := 0, 0
		p := CreateAnthropic(ProviderSettings{
			AuthToken: "static-token",
			AuthTokenProvider: func(context.Context) (string, error) {
				providerCalls++
				return "provider-token", nil
			},
			Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				fetchCalls++
				return nil, errors.New("unexpected transport call")
			}},
		})
		if !errors.Is(p.Err(), ErrMultipleAuthTokens) {
			t.Fatalf("Err() = %v, want %v", p.Err(), ErrMultipleAuthTokens)
		}
		_, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1})
		if !errors.Is(err, ErrMultipleAuthTokens) || !strings.Contains(err.Error(), "AuthToken") || !strings.Contains(err.Error(), "AuthTokenProvider") {
			t.Fatalf("DoGenerate error = %v, want %v", err, ErrMultipleAuthTokens)
		}
		if providerCalls != 0 || fetchCalls != 0 {
			t.Fatalf("providerCalls = %d, fetchCalls = %d, want 0 and 0", providerCalls, fetchCalls)
		}
	})

	t.Run("APIKey and AuthTokenProvider", func(t *testing.T) {
		t.Setenv("ANTHROPIC_API_KEY", "")
		t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
		providerCalls, fetchCalls := 0, 0
		p := CreateAnthropic(ProviderSettings{
			APIKey: "key",
			AuthTokenProvider: func(context.Context) (string, error) {
				providerCalls++
				return "provider-token", nil
			},
			Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				fetchCalls++
				return nil, errors.New("unexpected transport call")
			}},
		})
		if !errors.Is(p.Err(), ErrMultipleAuthMethods) {
			t.Fatalf("Err() = %v, want %v", p.Err(), ErrMultipleAuthMethods)
		}
		_, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1})
		if !errors.Is(err, ErrMultipleAuthMethods) {
			t.Fatalf("DoGenerate error = %v, want %v", err, ErrMultipleAuthMethods)
		}
		if providerCalls != 0 || fetchCalls != 0 {
			t.Fatalf("providerCalls = %d, fetchCalls = %d, want 0 and 0", providerCalls, fetchCalls)
		}
	})

	t.Run("invalid base URL precedence preserved", func(t *testing.T) {
		p := CreateAnthropic(ProviderSettings{
			BaseURL:           "://bad",
			AuthToken:         "token",
			AuthTokenProvider: func(context.Context) (string, error) { return "provider-token", nil },
		})
		var target *InvalidBaseURLError
		if !errors.As(p.Err(), &target) {
			t.Fatalf("provider error = %v, want *InvalidBaseURLError", p.Err())
		}
	})
}

func TestAuthTokenAndProviderHeaderParity(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "env-api-key")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "env-auth-token")

	headers := http.Header{"anthropic-beta": []string{"provider-beta"}, "X-Custom": []string{"keep-me"}}
	staticFetch := &captureFetcher{}
	dynamicFetch := &captureFetcher{}

	staticProvider := CreateAnthropic(ProviderSettings{AuthToken: "shared-token", Headers: headers, Fetch: staticFetch})
	dynamicProvider := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) { return "shared-token", nil },
		Headers:           headers,
		Fetch:             dynamicFetch,
	})

	if _, err := staticProvider.Model("claude-3-haiku-20240307", ModelOptions{AnthropicBeta: []string{"custom-beta"}}).DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := dynamicProvider.Model("claude-3-haiku-20240307", ModelOptions{AnthropicBeta: []string{"custom-beta"}}).DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(staticFetch.request.Header, dynamicFetch.request.Header) {
		t.Fatalf("dynamic headers = %#v, want identical to static token headers %#v", dynamicFetch.request.Header, staticFetch.request.Header)
	}
	if got := dynamicFetch.request.Header.Get("x-api-key"); got != "" {
		t.Fatalf("x-api-key = %q, want empty when AuthTokenProvider is set despite ANTHROPIC_API_KEY", got)
	}
}

func TestAPIKeyHeaderSelectionUnchanged(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	fetch := &captureFetcher{}
	p := CreateAnthropic(ProviderSettings{
		APIKey:  "api-key",
		Headers: http.Header{"anthropic-beta": []string{"provider-beta"}},
		Fetch:   fetch,
	})
	if _, err := p.Model("claude-3-haiku-20240307", ModelOptions{AnthropicBeta: []string{"custom-beta"}}).DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if got := fetch.request.Header.Get("x-api-key"); got != "api-key" {
		t.Fatalf("x-api-key = %q", got)
	}
	if got := fetch.request.Header.Get("Authorization"); got != "" {
		t.Fatalf("Authorization = %q, want empty", got)
	}
	if got, want := fetch.request.Header.Values("anthropic-beta"), []string{"provider-beta", "custom-beta"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("anthropic-beta = %#v, want %#v", got, want)
	}
}

func TestAuthTokenProviderContextPropagation(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
	type ctxKey struct{}

	t.Run("passes in-flight request context", func(t *testing.T) {
		fetch := &captureFetcher{}
		p := CreateAnthropic(ProviderSettings{
			AuthTokenProvider: func(ctx context.Context) (string, error) {
				scope, _ := ctx.Value(ctxKey{}).(string)
				return "token-for-" + scope, nil
			},
			Fetch: fetch,
		})
		ctx := context.WithValue(t.Context(), ctxKey{}, "req-1")
		if _, err := p.Model("claude-3-haiku-20240307").DoGenerate(ctx, GenerateOptions{MaxTokens: 1}); err != nil {
			t.Fatal(err)
		}
		if got := fetch.request.Header.Get("Authorization"); got != "Bearer token-for-req-1" {
			t.Fatalf("Authorization = %q", got)
		}
	})

	t.Run("cancellation reaches provider without transport or retries", func(t *testing.T) {
		fetchCalls, providerCalls := 0, 0
		p := CreateAnthropic(ProviderSettings{
			AuthTokenProvider: func(ctx context.Context) (string, error) {
				providerCalls++
				<-ctx.Done()
				return "", ctx.Err()
			},
			Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
				fetchCalls++
				return nil, errors.New("unexpected transport call")
			}},
			Retry: &RetryOptions{MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
		})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := p.Model("claude-3-haiku-20240307").DoGenerate(ctx, GenerateOptions{MaxTokens: 1})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error = %v, want context.Canceled", err)
		}
		if providerCalls != 1 || fetchCalls != 0 {
			t.Fatalf("providerCalls = %d, fetchCalls = %d, want 1 and 0", providerCalls, fetchCalls)
		}
	})
}

func TestAuthTokenProviderPreSendErrorNotRetried(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	cause := errors.New("token exchange connection reset")
	providerCalls, fetchCalls := 0, 0
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) {
			providerCalls++
			return "", fmt.Errorf("exchange: %w", NewPreSendTransportError(cause))
		},
		Fetch: roundTripFetcher{fn: func(*http.Request) (*http.Response, error) {
			fetchCalls++
			return nil, NewPreSendTransportError(errors.New("unexpected transport call"))
		}},
		Retry: &RetryOptions{MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})
	_, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1})
	if !errors.Is(err, cause) || !isPreSendTransportError(err) {
		t.Fatalf("DoGenerate error = %v, want wrapped cause with pre-send marker", err)
	}
	if providerCalls != 1 || fetchCalls != 0 {
		t.Fatalf("providerCalls = %d, fetchCalls = %d, want 1 and 0 (token provider errors must never be retried)", providerCalls, fetchCalls)
	}
}

func TestAuthTokenProviderRetryReResolution(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")

	tokens := []string{"token-1", "token-2"}
	providerCalls, fetchCalls := 0, 0
	var authHeaders []string
	p := CreateAnthropic(ProviderSettings{
		AuthTokenProvider: func(context.Context) (string, error) {
			token := tokens[providerCalls]
			providerCalls++
			return token, nil
		},
		Fetch: roundTripFetcher{fn: func(req *http.Request) (*http.Response, error) {
			authHeaders = append(authHeaders, req.Header.Get("Authorization"))
			fetchCalls++
			if fetchCalls == 1 {
				return jsonResponse(http.StatusInternalServerError, `{"type":"error","error":{"type":"api_error","message":"overloaded"}}`), nil
			}
			return jsonResponse(http.StatusOK, `{"id":"id","content":[],"usage":{}}`), nil
		}},
		Retry: &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})
	if _, err := p.Model("claude-3-haiku-20240307").DoGenerate(t.Context(), GenerateOptions{MaxTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if providerCalls != 2 || fetchCalls != 2 {
		t.Fatalf("providerCalls = %d, fetchCalls = %d, want 2 and 2", providerCalls, fetchCalls)
	}
	want := []string{"Bearer token-1", "Bearer token-2"}
	if !reflect.DeepEqual(authHeaders, want) {
		t.Fatalf("Authorization headers = %#v, want %#v", authHeaders, want)
	}
}
