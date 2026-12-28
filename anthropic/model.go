package anthropic

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"time"
)

type anthropicLanguageModel struct {
	provider *anthropicProvider
	modelID  string
	options  ModelOptions
}

func (m *anthropicLanguageModel) ModelID() string  { return m.modelID }
func (m *anthropicLanguageModel) Provider() string { return m.provider.name }

func (m *anthropicLanguageModel) SupportURLs() map[string][]*regexp.Regexp {
	return map[string][]*regexp.Regexp{
		"anthropic": {
			regexp.MustCompile(`https://docs\.anthropic\.com/.*`),
			regexp.MustCompile(`https://status\.anthropic\.com/.*`),
		},
	}
}

func (m *anthropicLanguageModel) DoGenerate(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	m.provider.logger.Debug("anthropic generate request", "model", m.modelID)
	request, warnings, requestOptions, replaySafe, err := m.buildRequestWithOptions(opts, false)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	resp, err := m.execute(ctx, body, requestOptions, replaySafe)
	if err != nil {
		m.provider.logger.Error("anthropic generate request failed", "model", m.modelID, "error", err)
		return nil, err
	}
	if resp == nil {
		return nil, &APICallError{Message: "fetcher returned nil response and nil error", Retryable: replaySafe}
	}
	if resp.Body == nil {
		return nil, nilResponseBodyError(resp, replaySafe)
	}
	defer resp.Body.Close()
	limit := m.provider.maxResponseBodyBytes
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		limit = m.provider.maxErrorResponseBytes
	}
	respBody, truncated, err := readLimited(resp.Body, limit)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		apiErr := apiCallError(resp, respBody, truncated, err, replaySafe)
		m.provider.logger.Error("anthropic generate API error", "model", m.modelID, "status", resp.StatusCode, "error", apiErr)
		return nil, apiErr
	}
	if err != nil {
		return nil, &APICallError{
			Message:   "failed to read successful response body",
			Status:    resp.StatusCode,
			Headers:   cloneHeader(resp.Header),
			RequestID: responseRequestID(resp.Header),
			Body:      append([]byte(nil), respBody...),
			Truncated: truncated || int64(len(respBody)) >= limit,
			Retryable: retryableIncompleteResponse(resp.StatusCode, replaySafe),
			Cause:     err,
		}
	}
	if truncated {
		return nil, &APICallError{Message: "response body exceeded configured limit", Status: resp.StatusCode, Headers: cloneHeader(resp.Header), RequestID: responseRequestID(resp.Header), Body: respBody, Truncated: true, Retryable: false}
	}
	result, err := parseGenerateResponse(respBody, requestOptions.RequestTools)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(warnings, result.Warnings...)
	m.provider.logger.Debug("anthropic generate response", "model", m.modelID, "finishReason", result.FinishReason)
	return result, nil
}

func (m *anthropicLanguageModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	m.provider.logger.Debug("anthropic stream request", "model", m.modelID)
	streamCtx, cancel := context.WithCancel(ctx)
	request, warnings, requestOptions, replaySafe, err := m.buildRequestWithOptions(GenerateOptions(opts), true)
	if err != nil {
		cancel()
		return nil, err
	}
	body, err := json.Marshal(request)
	if err != nil {
		cancel()
		return nil, err
	}
	resp, err := m.execute(streamCtx, body, requestOptions, replaySafe)
	if err != nil {
		cancel()
		m.provider.logger.Error("anthropic stream request failed", "model", m.modelID, "error", err)
		return nil, err
	}
	if resp == nil {
		cancel()
		return nil, &APICallError{Message: "fetcher returned nil response and nil error", Retryable: replaySafe}
	}
	if resp.Body == nil {
		cancel()
		return nil, nilResponseBodyError(resp, replaySafe)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer cancel()
		defer resp.Body.Close()
		respBody, truncated, readErr := readLimited(resp.Body, m.provider.maxErrorResponseBytes)
		err := apiCallError(resp, respBody, truncated, readErr, replaySafe)
		m.provider.logger.Error("anthropic stream API error", "model", m.modelID, "status", resp.StatusCode, "error", err)
		return nil, err
	}

	// Cancellation may discard buffered nonterminal events to make room for its
	// terminal error; normal completion preserves all events and backpressure.
	parts := make(chan StreamPart, 17)
	parsedParts := make(chan StreamPart)
	responseHeaders := cloneHeader(resp.Header)
	responseRequestID := responseRequestID(responseHeaders)
	cancelStream := func() {
		cancel()
		_ = resp.Body.Close()
	}
	result := &StreamResult{Stream: parts, Parts: parts, Request: body, Response: &StreamResponse{Headers: responseHeaders, ModelID: m.modelID}, Cancel: cancelStream}
	go func() {
		defer close(parsedParts)
		for _, warning := range warnings {
			if !sendStreamPart(streamCtx, parsedParts, StreamRaw{Event: warning}) {
				return
			}
		}
		parseSSEStreamWithTools(streamCtx, resp.Body, parsedParts, result.Response, m.provider.maxErrorResponseBytes, streamErrorMetadata{headers: responseHeaders, requestID: responseRequestID}, requestOptions.RequestTools, m.options.IncludePings)
	}()
	go func() {
		defer close(parts)
		defer cancelStream()
		sendCancellation := func(err error) {
			terminal := StreamError{Err: err}
			for {
				select {
				case parts <- terminal:
					return
				case <-parts:
				}
			}
		}
		for {
			select {
			case <-streamCtx.Done():
				sendCancellation(streamCtx.Err())
				return
			case part, open := <-parsedParts:
				if !open {
					if err := streamCtx.Err(); err != nil {
						sendCancellation(err)
					}
					return
				}
				if isTerminalStreamPart(part) {
					select {
					case parts <- part:
					case <-streamCtx.Done():
						sendCancellation(streamCtx.Err())
					}
					return
				}
				select {
				case <-streamCtx.Done():
					sendCancellation(streamCtx.Err())
					return
				case parts <- part:
				}
			}
		}
	}()
	return result, nil
}

type apiMessagesRequest struct {
	Model                  string             `json:"model"`
	Messages               []apiMessage       `json:"messages"`
	System                 []apiContentBlock  `json:"system,omitempty"`
	MaxTokens              int                `json:"max_tokens"`
	Metadata               *Metadata          `json:"metadata,omitempty"`
	StopSequences          []string           `json:"stop_sequences,omitempty"`
	Stream                 bool               `json:"stream,omitempty"`
	Temperature            *float64           `json:"temperature,omitempty"`
	TopK                   *int               `json:"top_k,omitempty"`
	TopP                   *float64           `json:"top_p,omitempty"`
	Tools                  []apiTool          `json:"tools,omitempty"`
	ToolChoice             *ToolChoice        `json:"tool_choice,omitempty"`
	Container              *Container         `json:"container,omitempty"`
	MCPServers             []apiMCPServer     `json:"mcp_servers,omitempty"`
	Speed                  string             `json:"speed,omitempty"`
	ServiceTier            string             `json:"service_tier,omitempty"`
	InferenceGeo           string             `json:"inference_geo,omitempty"`
	ResponseFormat         *ResponseFormat    `json:"response_format,omitempty"`
	OutputConfig           *OutputConfig      `json:"output_config,omitempty"`
	Thinking               *apiThinking       `json:"thinking,omitempty"`
	ContextManagement      *ContextManagement `json:"context_management,omitempty"`
	DisableParallelToolUse bool               `json:"disable_parallel_tool_use,omitempty"`
}

type apiMCPServer struct {
	Type               string             `json:"type,omitempty"`
	Name               string             `json:"name,omitempty"`
	URL                string             `json:"url,omitempty"`
	AuthorizationToken string             `json:"authorization_token,omitempty"`
	ToolConfiguration  *ToolConfiguration `json:"tool_configuration,omitempty"`
}

type apiThinking struct {
	Type         string                   `json:"type,omitempty"`
	BudgetTokens int                      `json:"budget_tokens,omitempty"`
	Display      string                   `json:"display,omitempty"`
	BlockBinding *apiThinkingBlockBinding `json:"block_binding,omitempty"`
}

type apiThinkingBlockBinding struct {
	PrefixMismatchBehavior string `json:"prefix_mismatch_behavior,omitempty"`
}

const minimumThinkingBudgetTokens = 1024

type apiCachingConfig struct {
	Type string `json:"type"`
	TTL  string `json:"ttl"`
}

// apiTool is the request-wire declaration and intentionally excludes SDK-only
// identity, execution, dynamic, and schema metadata from Tool.
type apiTool struct {
	ID                  string                   `json:"-"`
	Name                string                   `json:"name,omitempty"`
	Description         string                   `json:"description,omitempty"`
	InputSchema         any                      `json:"input_schema,omitempty"`
	CacheControl        *CacheControl            `json:"cache_control,omitempty"`
	EagerInputStreaming *bool                    `json:"eager_input_streaming,omitempty"`
	Strict              *bool                    `json:"strict,omitempty"`
	DeferLoading        *bool                    `json:"defer_loading,omitempty"`
	AllowedCallers      []ToolCallCaller         `json:"allowed_callers,omitempty"`
	InputExamples       []any                    `json:"input_examples,omitempty"`
	Type                string                   `json:"type,omitempty"`
	DisplayWidthPx      *int                     `json:"display_width_px,omitempty"`
	DisplayHeightPx     *int                     `json:"display_height_px,omitempty"`
	DisplayNumber       *int                     `json:"display_number,omitempty"`
	EnableZoom          *bool                    `json:"enable_zoom,omitempty"`
	MaxCharacters       *int                     `json:"max_characters,omitempty"`
	MaxUses             *int                     `json:"max_uses,omitempty"`
	AllowedDomains      []string                 `json:"allowed_domains,omitempty"`
	BlockedDomains      []string                 `json:"blocked_domains,omitempty"`
	Citations           *CitationsConfig         `json:"citations,omitempty"`
	MaxContentTokens    *int                     `json:"max_content_tokens,omitempty"`
	UserLocation        *UserLocation            `json:"user_location,omitempty"`
	Model               string                   `json:"model,omitempty"`
	Caching             *apiCachingConfig        `json:"caching,omitempty"`
	MCPServerName       string                   `json:"mcp_server_name,omitempty"`
	DefaultConfig       *MCPToolConfig           `json:"default_config,omitempty"`
	Configs             map[string]MCPToolConfig `json:"configs,omitempty"`
	UseCache            *bool                    `json:"use_cache,omitempty"`
	ResponseInclusion   string                   `json:"response_inclusion,omitempty"`
}

// Mappings: @ai-sdk/anthropic@3.0.115 src/anthropic-prepare-tools.ts:135-376;
// declarations are unchanged in @ai-sdk/anthropic@4.0.46:132-375.
func toolsToWire(tools []Tool) ([]apiTool, bool, error) {
	wire := make([]apiTool, 0, len(tools))
	replaySafe := true
	for i, tool := range tools {
		if tool.ID == "" {
			wire = append(wire, apiTool{Name: tool.Name, Description: tool.Description, InputSchema: tool.InputSchema, CacheControl: tool.CacheControl, EagerInputStreaming: tool.EagerInputStreaming, Strict: tool.Strict, DeferLoading: tool.DeferLoading, AllowedCallers: append([]ToolCallCaller(nil), tool.AllowedCallers...), InputExamples: append([]any(nil), tool.InputExamples...)})
			continue
		}
		replaySafe = false
		var provider apiTool
		switch tool.ID {
		case "anthropic.bash_20241022":
			provider.Type, provider.Name = "bash_20241022", "bash"
		case "anthropic.bash_20250124":
			provider.Type, provider.Name = "bash_20250124", "bash"
		case "anthropic.code_execution_20250522":
			provider.Type, provider.Name = "code_execution_20250522", "code_execution"
		case "anthropic.code_execution_20250825":
			provider.Type, provider.Name = "code_execution_20250825", "code_execution"
		case "anthropic.code_execution_20260120":
			provider.Type, provider.Name = "code_execution_20260120", "code_execution"
		case "anthropic.computer_20251124":
			if tool.DisplayWidthPx == nil || tool.DisplayHeightPx == nil || tool.DisplayNumber == nil || tool.EnableZoom == nil || *tool.DisplayWidthPx <= 0 || *tool.DisplayHeightPx <= 0 || *tool.DisplayNumber < 0 {
				return nil, false, invalidProviderTool(i, tool.ID, "valid display fields and enable zoom are required")
			}
			provider = apiTool{Type: "computer_20251124", Name: "computer", DisplayWidthPx: tool.DisplayWidthPx, DisplayHeightPx: tool.DisplayHeightPx, DisplayNumber: tool.DisplayNumber, EnableZoom: tool.EnableZoom}
		case "anthropic.computer_toolset_20260801":
			provider = apiTool{Type: "computer_toolset_20260801", Configs: tool.Configs}
		case "anthropic.text_editor_20250728":
			if tool.MaxCharacters != nil && *tool.MaxCharacters <= 0 {
				return nil, false, invalidProviderTool(i, tool.ID, "max characters must be positive")
			}
			provider = apiTool{Type: "text_editor_20250728", Name: "str_replace_based_edit_tool", MaxCharacters: tool.MaxCharacters}
		case "anthropic.memory_20250818":
			provider.Type, provider.Name = "memory_20250818", "memory"
		case "anthropic.web_fetch_20250910", "anthropic.web_fetch_20260209":
			if err := validateUses(i, tool.ID, tool.MaxUses, tool.MaxContentTokens); err != nil {
				return nil, false, err
			}
			provider = apiTool{Type: strings.TrimPrefix(tool.ID, "anthropic."), Name: "web_fetch", MaxUses: tool.MaxUses, AllowedDomains: tool.AllowedDomains, BlockedDomains: tool.BlockedDomains, Citations: tool.Citations, MaxContentTokens: tool.MaxContentTokens, AllowedCallers: slices.Clone(tool.AllowedCallers)}
		case "anthropic.web_fetch_20260318":
			if err := validateUses(i, tool.ID, tool.MaxUses, tool.MaxContentTokens); err != nil {
				return nil, false, err
			}
			provider = apiTool{Type: strings.TrimPrefix(tool.ID, "anthropic."), Name: "web_fetch", MaxUses: tool.MaxUses, AllowedDomains: tool.AllowedDomains, BlockedDomains: tool.BlockedDomains, Citations: tool.Citations, MaxContentTokens: tool.MaxContentTokens, UseCache: tool.UseCache, ResponseInclusion: tool.ResponseInclusion, AllowedCallers: slices.Clone(tool.AllowedCallers)}
		case "anthropic.web_search_20250305", "anthropic.web_search_20260209":
			if err := validateUses(i, tool.ID, tool.MaxUses, nil); err != nil {
				return nil, false, err
			}
			if tool.UserLocation != nil && tool.UserLocation.Type != "approximate" {
				return nil, false, invalidProviderTool(i, tool.ID, "user location type must be approximate")
			}
			provider = apiTool{Type: strings.TrimPrefix(tool.ID, "anthropic."), Name: "web_search", MaxUses: tool.MaxUses, AllowedDomains: tool.AllowedDomains, BlockedDomains: tool.BlockedDomains, UserLocation: tool.UserLocation, AllowedCallers: slices.Clone(tool.AllowedCallers)}
		case "anthropic.web_search_20260318":
			if err := validateUses(i, tool.ID, tool.MaxUses, nil); err != nil {
				return nil, false, err
			}
			if tool.UserLocation != nil && tool.UserLocation.Type != "approximate" {
				return nil, false, invalidProviderTool(i, tool.ID, "user location type must be approximate")
			}
			provider = apiTool{Type: strings.TrimPrefix(tool.ID, "anthropic."), Name: "web_search", MaxUses: tool.MaxUses, AllowedDomains: tool.AllowedDomains, BlockedDomains: tool.BlockedDomains, UserLocation: tool.UserLocation, ResponseInclusion: tool.ResponseInclusion, AllowedCallers: slices.Clone(tool.AllowedCallers)}
		case "anthropic.tool_search_regex_20251119":
			provider.Type, provider.Name = "tool_search_tool_regex_20251119", "tool_search_tool_regex"
		case "anthropic.tool_search_bm25_20251119":
			provider.Type, provider.Name = "tool_search_tool_bm25_20251119", "tool_search_tool_bm25"
		case "anthropic.advisor_20260301":
			if tool.AdvisorModel == "" {
				return nil, false, invalidProviderTool(i, tool.ID, "model is required")
			}
			if tool.AdvisorMaxUses != nil && *tool.AdvisorMaxUses <= 0 {
				return nil, false, invalidProviderTool(i, tool.ID, "max uses must be positive")
			}
			var caching *apiCachingConfig
			if tool.AdvisorCaching != nil && tool.AdvisorCaching.Enabled {
				caching = &apiCachingConfig{Type: "ephemeral", TTL: "5m"}
			}
			provider = apiTool{Type: "advisor_20260301", Name: "advisor", Model: tool.AdvisorModel, MaxUses: tool.AdvisorMaxUses, Caching: caching}
		default:
			return nil, false, invalidProviderTool(i, tool.ID, "unknown provider tool ID")
		}
		provider.ID = tool.ID
		wire = append(wire, provider)
	}
	return wire, replaySafe, nil
}

// providerToolWireNames maps Anthropic provider tool IDs to the tool names on
// the wire, mirroring providerToolNames in upstream createToolNameMapping.
var providerToolWireNames = map[string]string{
	"anthropic.code_execution_20250522":    "code_execution",
	"anthropic.code_execution_20250825":    "code_execution",
	"anthropic.code_execution_20260120":    "code_execution",
	"anthropic.computer_20251124":          "computer",
	"anthropic.computer_toolset_20260801":  "computer",
	"anthropic.text_editor_20250728":       "str_replace_based_edit_tool",
	"anthropic.bash_20241022":              "bash",
	"anthropic.bash_20250124":              "bash",
	"anthropic.memory_20250818":            "memory",
	"anthropic.web_search_20250305":        "web_search",
	"anthropic.web_search_20260209":        "web_search",
	"anthropic.web_search_20260318":        "web_search",
	"anthropic.web_fetch_20250910":         "web_fetch",
	"anthropic.web_fetch_20260209":         "web_fetch",
	"anthropic.web_fetch_20260318":         "web_fetch",
	"anthropic.tool_search_regex_20251119": "tool_search_tool_regex",
	"anthropic.tool_search_bm25_20251119":  "tool_search_tool_bm25",
	"anthropic.advisor_20260301":           "advisor",
}

// convertInlineToolDefinition converts a tool added by value in a tool change
// into its wire definition, the same way entries of `tools` are converted.
// Unknown provider tools are ignored with a warning like upstream prepareTools.
func convertInlineToolDefinition(tool Tool) (apiTool, []Warning, bool, error) {
	wire, _, err := toolsToWire([]Tool{tool})
	if err != nil {
		if constructionErr, ok := errors.AsType[*RequestConstructionError](err); ok {
			if constructionErr.Message == "unknown provider tool ID" {
				return apiTool{}, []Warning{{
					Type:    "unsupported",
					Message: fmt.Sprintf("provider-defined tool %s is not supported and cannot be added by value. The tool change has been ignored.", tool.ID),
				}}, false, nil
			}
			// Inline tool definitions do not correspond to opts.Tools[0].
			constructionErr.ToolIndex = -1
		}
		return apiTool{}, nil, false, err
	}
	if len(wire) == 0 {
		return apiTool{}, nil, false, nil
	}
	return wire[0], nil, true, nil
}

func validateUses(index int, id string, maxUses, maxContentTokens *int) error {
	if maxUses != nil && *maxUses <= 0 {
		return invalidProviderTool(index, id, "max uses must be positive")
	}
	if maxContentTokens != nil && *maxContentTokens <= 0 {
		return invalidProviderTool(index, id, "max content tokens must be positive")
	}
	return nil
}

func invalidProviderTool(index int, id, message string) error {
	return &RequestConstructionError{ToolIndex: index, ToolID: id, Message: message}
}

func (m *anthropicLanguageModel) buildRequest(opts GenerateOptions, stream bool) (apiMessagesRequest, []Warning) {
	request, warnings, _, _, _ := m.buildRequestWithOptions(opts, stream)
	return request, warnings
}

func (m *anthropicLanguageModel) buildRequestWithOptions(opts GenerateOptions, stream bool) (apiMessagesRequest, []Warning, ModelOptions, bool, error) {
	system, messages, promptToolWarnings, promptToolMeta, promptToolErr := convertPromptWithToolChanges(opts.Messages, m.options.MidConversationSystemMessages, opts.Tools)
	temperature, warnings := normalizeTemperature(opts.Temperature)
	warnings = append(warnings, promptToolWarnings...)
	if promptToolErr != nil {
		return apiMessagesRequest{}, warnings, ModelOptions{}, false, promptToolErr
	}
	warnings = append(warnings, unsupportedWarnings(opts, ModelCapabilitiesForID(m.modelID))...)
	preparedTools := prepareToolsForRequest(opts.Tools, opts.ToolOptions)
	wireTools, replaySafe, err := toolsToWire(preparedTools)
	if err != nil {
		return apiMessagesRequest{}, warnings, ModelOptions{}, false, err
	}
	modelOptions := m.options
	// Mirrors @ai-sdk/anthropic serviceTier validation: the anthropic tier list
	// only applies to the anthropic provider namespace; custom gateways (e.g.
	// minimax, or custom names) pass their own tiers through unchanged.
	providerName, _, _ := strings.Cut(m.provider.name, ".")
	serviceTier := modelOptions.ServiceTier
	if providerName == "anthropic" && serviceTier != "" && serviceTier != "auto" && serviceTier != "standard_only" {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: fmt.Sprintf("serviceTier %q is not supported by %s. Use \"auto\" or \"standard_only\".", serviceTier, providerName),
		})
		serviceTier = ""
	}
	if promptUsesFileIDSource(opts.Messages) {
		modelOptions.AnthropicBeta = append(append([]string(nil), modelOptions.AnthropicBeta...), "files-api-2025-04-14")
	}
	explicitMCP, err := explicitMCPBeta(m.provider.headers.Values("anthropic-beta"), modelOptions.AnthropicBeta)
	if err != nil {
		return apiMessagesRequest{}, warnings, ModelOptions{}, false, err
	}
	if opts.Thinking != nil {
		modelOptions.Thinking = opts.Thinking
	}
	modelOptions.RequestTools = preparedTools
	toolChoice := normalizeToolChoice(opts.ToolChoice)
	userToolChoice := toolChoice
	if toolChoice != nil && toolChoice.DisableParallelToolUse {
		modelOptions.DisableParallelToolUse = true
	}
	capabilities, knownModel := modelCapabilities(m.modelID)
	if capabilities.StrictSchemaEnforcement {
		for i := range preparedTools {
			if preparedTools[i].ID == "" && preparedTools[i].Strict != nil && *preparedTools[i].Strict {
				wireTools[i].InputSchema = SanitizeSchema(wireTools[i].InputSchema)
			}
		}
	}
	// Precedence: explicit per-request opts.Thinking wins over opts.Reasoning.
	// Otherwise per-request Reasoning derives thinking/effort for this call,
	// overriding model-level thinking defaults just like opts.Thinking does.
	if opts.Thinking == nil && opts.Reasoning != nil {
		reasoningThinking, reasoningEffort, ok, reasoningWarnings := resolveReasoningConfig(opts.Reasoning, capabilities, m.modelID)
		warnings = append(warnings, reasoningWarnings...)
		if ok {
			modelOptions.Thinking = reasoningThinking
			modelOptions.Effort = reasoningEffort
		}
	}
	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = capabilities.MaxOutputTokens
		if !knownModel {
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("The model %q is unknown. The max output tokens have been limited to %d. Set maxTokens explicitly to override this limit.", m.modelID, maxTokens)})
		}
	}
	// Apply model thinking capability fallbacks before budget validation,
	// max_tokens inflation, and wire thinking construction (mirrors upstream
	// @ai-sdk/anthropic@4.0.129 prepareRequest).
	var thinkingFallbackWarnings []Warning
	modelOptions.Thinking, thinkingFallbackWarnings = applyThinkingCapabilityFallbacks(modelOptions.Thinking, capabilities, &modelOptions, m.modelID)
	warnings = append(warnings, thinkingFallbackWarnings...)
	if capabilities.DefaultPrefixMismatchBehavior != "" {
		if modelOptions.Thinking == nil {
			modelOptions.Thinking = &ThinkingConfig{Type: ThinkingTypeAdaptive, BlockBinding: &ThinkingBlockBinding{PrefixMismatchBehavior: capabilities.DefaultPrefixMismatchBehavior}}
		} else if modelOptions.Thinking.BlockBinding == nil || modelOptions.Thinking.BlockBinding.PrefixMismatchBehavior == "" {
			copied := *modelOptions.Thinking
			copied.BlockBinding = &ThinkingBlockBinding{PrefixMismatchBehavior: capabilities.DefaultPrefixMismatchBehavior}
			modelOptions.Thinking = &copied
		}
	}
	if modelOptions.Thinking != nil && modelOptions.Thinking.Type == ThinkingTypeEnabled {
		budgetTooSmall := modelOptions.Thinking.BudgetTokens != 0 && modelOptions.Thinking.BudgetTokens < minimumThinkingBudgetTokens
		explicitReasoningBudgetTooSmall := opts.Thinking == nil && opts.Reasoning != nil && opts.Reasoning.BudgetTokens != nil && *opts.Reasoning.BudgetTokens < minimumThinkingBudgetTokens
		if budgetTooSmall || explicitReasoningBudgetTooSmall {
			budget := modelOptions.Thinking.BudgetTokens
			if explicitReasoningBudgetTooSmall {
				budget = *opts.Reasoning.BudgetTokens
			}
			return apiMessagesRequest{}, warnings, ModelOptions{}, false, &RequestConstructionError{
				ToolIndex: -1,
				Message:   fmt.Sprintf("thinking budget must be zero to use the default or at least %d tokens, got %d", minimumThinkingBudgetTokens, budget),
			}
		}
	}
	thinking, thinkingWarnings := buildThinking(modelOptions.Thinking, &maxTokens, &temperature, &opts.TopK, &opts.TopP)
	warnings = append(warnings, thinkingWarnings...)
	modelOptions.effectiveThinking = thinking
	if knownModel && thinking != nil && thinking.Type == "enabled" {
		outputTokens := maxTokens - thinking.BudgetTokens
		if thinking.BudgetTokens >= capabilities.MaxOutputTokens {
			return apiMessagesRequest{}, warnings, ModelOptions{}, false, &ThinkingTokenLimitError{
				ModelID:         m.modelID,
				BudgetTokens:    thinking.BudgetTokens,
				OutputTokens:    outputTokens,
				MaxOutputTokens: capabilities.MaxOutputTokens,
			}
		}
	}
	topK := opts.TopK
	topP := opts.TopP
	if capabilities.RejectsSampling {
		if temperature != nil && *temperature != 1.0 {
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "temperature is not supported by this Anthropic model"})
		}
		if topK != nil {
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "topK is not supported by this Anthropic model"})
		}
		if topP != nil {
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "topP is not supported by this Anthropic model"})
		}
		temperature = nil
		topK = nil
		topP = nil
	}
	if isClaudeModel(m.modelID) && temperature != nil && topP != nil {
		warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "topP is ignored when temperature is set for Anthropic models"})
		topP = nil
	}
	if knownModel && maxTokens > capabilities.MaxOutputTokens {
		if opts.MaxTokens > 0 {
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: fmt.Sprintf("%d (maxTokens + thinking budget) is greater than %s %d max output tokens. The max output tokens have been limited to %d.", maxTokens, m.modelID, capabilities.MaxOutputTokens, capabilities.MaxOutputTokens)})
		}
		maxTokens = capabilities.MaxOutputTokens
	}
	outputConfig, structuredTools, structuredChoice, disableParallel, structuredWarnings := m.buildStructuredOutput(opts.StructuredOutput, opts.ResponseFormat, modelOptions)
	warnings = append(warnings, structuredWarnings...)
	if outputConfig == nil && (modelOptions.Effort != "" || modelOptions.TaskBudget != nil) {
		outputConfig = &OutputConfig{}
	}
	if outputConfig != nil {
		outputConfig.Effort = modelOptions.Effort
		if modelOptions.TaskBudget != nil {
			outputConfig.TaskBudget = &TokenTaskBudget{Type: "tokens", Total: *modelOptions.TaskBudget}
		}
	}
	toolChoiceType := ""
	if userToolChoice != nil {
		toolChoiceType = userToolChoice.Type
	}
	// Mirrors upstream JSON response tool handling: user tools are restricted
	// by the caller's tool choice before the forced "json" tool is appended.
	if len(structuredTools) > 0 && userToolChoice != nil {
		switch userToolChoice.Type {
		case "none":
			preparedTools = nil
			wireTools = nil
		case "tool":
			keptPrepared := make([]Tool, 0, len(preparedTools))
			keptWire := make([]apiTool, 0, len(wireTools))
			for i := 0; i < len(preparedTools) && i < len(wireTools); i++ {
				if preparedTools[i].Name == userToolChoice.Name || wireTools[i].Name == userToolChoice.Name {
					keptPrepared = append(keptPrepared, preparedTools[i])
					keptWire = append(keptWire, wireTools[i])
				}
			}
			preparedTools = keptPrepared
			wireTools = keptWire
		}
	}
	if len(structuredTools) > 0 {
		structuredWire, _, conversionErr := toolsToWire(structuredTools)
		if conversionErr != nil {
			return apiMessagesRequest{}, warnings, ModelOptions{}, false, conversionErr
		}
		preparedTools = append(preparedTools, structuredTools...)
		wireTools = append(wireTools, structuredWire...)
	}
	if structuredChoice != nil {
		toolChoice = normalizeToolChoice(structuredChoice)
	}
	// Run forced-tool-use fallback before appending mcp_toolset entries so
	// named-tool filtering never drops MCP toolsets from the wire.
	rejectsForcedToolUse := capabilities.RejectsForcedToolUse || (thinking != nil && thinking.Type == string(ThinkingTypeEnabled))
	toolChoice, preparedTools, wireTools, forcedUseWarnings := applyForcedToolUseFallback(toolChoice, rejectsForcedToolUse, preparedTools, wireTools)
	warnings = append(warnings, forcedUseWarnings...)

	wireAuto := toolChoice != nil && toolChoice.Type == "auto"
	forceDisableMCP := (toolChoiceType == "tool" && (wireAuto || len(structuredTools) > 0)) ||
		(toolChoiceType == "none" && len(structuredTools) > 0)

	mcpBeta := explicitMCP
	if mcpBeta == "" && len(modelOptions.MCPServers) > 0 {
		mcpBeta = defaultMCPBeta
	}
	mcpToolsetsBeta := mcpBeta != "" && mcpBeta >= mcpToolsetsMinBeta
	if mcpToolsetsBeta {
		toolsets := prepareMCPToolsets(modelOptions.MCPServers, toolChoiceType, forceDisableMCP)
		preparedTools = append(preparedTools, toolsets...)
		for _, toolset := range toolsets {
			wireTools = append(wireTools, apiTool{Type: toolset.Type, MCPServerName: toolset.MCPServerName, DefaultConfig: toolset.DefaultConfig, Configs: toolset.Configs})
		}
	}
	if len(modelOptions.MCPServers) > 0 {
		replaySafe = false
	}
	var mcpServers []apiMCPServer
	if len(modelOptions.MCPServers) > 0 {
		mcpServers = make([]apiMCPServer, len(modelOptions.MCPServers))
		for i, server := range modelOptions.MCPServers {
			mcpServers[i] = apiMCPServer{
				Type:               server.Type,
				Name:               server.Name,
				URL:                server.URL,
				AuthorizationToken: server.AuthorizationToken,
			}
			// With mcp-client-2025-11-20+ tool_configuration is expressed via
			// mcp_toolset tools; older MCP connector betas carry it on the server.
			if !mcpToolsetsBeta && mcpBeta != "" {
				if server.ToolConfiguration != nil {
					cfg := *server.ToolConfiguration
					switch {
					case forceDisableMCP || toolChoiceType == "none":
						cfg.Enabled = false
					case !cfg.Enabled && len(cfg.AllowedTools) > 0:
						cfg.Enabled = true
					}
					mcpServers[i].ToolConfiguration = &cfg
				} else if forceDisableMCP || toolChoiceType == "none" {
					mcpServers[i].ToolConfiguration = &ToolConfiguration{Enabled: false}
				}
			}
		}
	}
	modelOptions.RequestTools = preparedTools
	if len(promptToolMeta.emittedTools) > 0 {
		// Inline tool definitions live in messages, not top-level tools, but
		// provider betas still derive from RequestTools like upstream tool betas.
		modelOptions.RequestTools = append(append([]Tool(nil), preparedTools...), promptToolMeta.emittedTools...)
		for _, tool := range promptToolMeta.emittedTools {
			if tool.ID != "" {
				replaySafe = false
				break
			}
		}
	}
	modelOptions.promptBetas = promptToolMeta.betas
	if disableParallel {
		modelOptions.DisableParallelToolUse = true
	}
	if modelOptions.DisableParallelToolUse && (len(preparedTools) > 0 || len(promptToolMeta.emittedTools) > 0) {
		if toolChoice == nil {
			toolChoice = &ToolChoice{Type: "auto"}
		}
		toolChoice.DisableParallelToolUse = true
	}
	if err := checkInlineToolChoiceConflicts(userToolChoice, toolChoice, len(structuredTools) > 0, opts.Tools, promptToolMeta); err != nil {
		return apiMessagesRequest{}, warnings, ModelOptions{}, false, err
	}
	return apiMessagesRequest{
		Model:                  m.modelID,
		Messages:               messages,
		System:                 system,
		MaxTokens:              maxTokens,
		Metadata:               modelOptions.Metadata,
		StopSequences:          opts.StopSequences,
		Stream:                 stream,
		Temperature:            temperature,
		TopK:                   topK,
		TopP:                   topP,
		Tools:                  wireTools,
		ToolChoice:             toolChoice,
		Container:              modelOptions.Container,
		MCPServers:             mcpServers,
		Speed:                  modelOptions.Speed,
		ServiceTier:            serviceTier,
		InferenceGeo:           modelOptions.InferenceGeo,
		ResponseFormat:         opts.ResponseFormat,
		OutputConfig:           outputConfig,
		Thinking:               thinking,
		ContextManagement:      modelOptions.ContextManagement,
		DisableParallelToolUse: modelOptions.DisableParallelToolUse,
	}, warnings, modelOptions, replaySafe, nil
}

// checkInlineToolChoiceConflicts mirrors @ai-sdk/anthropic ba302a1 + b3088a7:
// inline definitions emitted in outgoing messages (including replayed history)
// must not restore tools excluded by a forced-tool-use fallback or the JSON
// response tool. Tool changes dropped on the initial system message are not in
// meta.emittedDefinitions and therefore never trigger rejection.
func checkInlineToolChoiceConflicts(userToolChoice, wireToolChoice *ToolChoice, hasJSONResponseTool bool, declaredTools []Tool, meta promptToolChangeMeta) error {
	if userToolChoice == nil {
		return nil
	}
	wireAuto := wireToolChoice != nil && wireToolChoice.Type == "auto"
	if !((userToolChoice.Type == "tool" && (wireAuto || hasJSONResponseTool)) ||
		(userToolChoice.Type == "none" && hasJSONResponseTool)) {
		return nil
	}
	selectedSdkName := ""
	if userToolChoice.Type == "tool" {
		selectedSdkName = userToolChoice.Name
	}
	selectedProviderName := selectedSdkName
	if hasJSONResponseTool && selectedSdkName != "" {
		selectedIsFunction := false
		for _, tool := range declaredTools {
			if tool.Name == selectedSdkName {
				selectedIsFunction = tool.ID == ""
				break
			}
		}
		if !selectedIsFunction {
			if mapped, ok := meta.customToProviderName[selectedSdkName]; ok {
				selectedProviderName = mapped
			}
		}
	}
	for _, candidate := range meta.emittedDefinitions {
		if userToolChoice.Type == "none" ||
			(hasJSONResponseTool && candidate.sdkName != selectedSdkName) ||
			candidate.definition.Name == "" ||
			candidate.definition.Name != selectedProviderName {
			toolName := candidate.definition.Name
			if toolName == "" {
				toolName = candidate.definition.Type
			}
			choice := "tool choice 'none'"
			if userToolChoice.Type == "tool" {
				choice = fmt.Sprintf("named tool choice '%s'", selectedSdkName)
			}
			return &InvalidArgumentError{
				Argument: "toolChoice",
				Message: fmt.Sprintf(
					"Inline tool '%s' conflicts with %s. Inline definitions must respect the tool choice when forced tool use falls back or the JSON response tool is used.",
					toolName, choice,
				),
			}
		}
	}
	return nil
}

func normalizeToolChoice(choice *ToolChoice) *ToolChoice {
	if choice == nil {
		return nil
	}
	normalized := *choice
	switch normalized.Type {
	case "required":
		if normalized.Name != "" {
			normalized.Type = "tool"
		} else {
			normalized.Type = "any"
		}
	}
	return &normalized
}

// applyThinkingCapabilityFallbacks mirrors the rejects*/effort handling in
// @ai-sdk/anthropic@4.0.129 prepareRequest: models that reject a thinking mode
// get a warned fallback instead of an API error. It runs on ThinkingConfig
// before budget validation, max_tokens adjustment, and buildThinking.
func applyThinkingCapabilityFallbacks(thinking *ThinkingConfig, capabilities ModelCapabilities, modelOptions *ModelOptions, modelID string) (*ThinkingConfig, []Warning) {
	var warnings []Warning
	if capabilities.RejectsThinkingDisabled && thinking != nil {
		switch {
		case thinking.Type == ThinkingTypeDisabled && capabilities.SupportsBetweenToolsThinking:
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("thinking type %q is not supported by model %q; falling back to %q", "disabled", modelID, "between_tools")})
			thinking = &ThinkingConfig{Type: ThinkingTypeBetweenTools, BlockBinding: thinking.BlockBinding}
		case thinking.Type == ThinkingTypeBetweenTools && !capabilities.SupportsBetweenToolsThinking:
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("thinking type %q is not supported by model %q; falling back to %q", "between_tools", modelID, "adaptive")})
			thinking = &ThinkingConfig{Type: ThinkingTypeAdaptive, BlockBinding: thinking.BlockBinding}
		case thinking.Type == ThinkingTypeDisabled:
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("thinking type %q is not supported by model %q; omitting thinking configuration", "disabled", modelID)})
			thinking = nil
		}
	}
	if thinking != nil && thinking.Type == ThinkingTypeEnabled && capabilities.RejectsBudgetThinking {
		warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("thinking type %q (budget-based) is not supported by model %q; falling back to %q", "enabled", modelID, "adaptive")})
		thinking = &ThinkingConfig{Type: ThinkingTypeAdaptive, BlockBinding: thinking.BlockBinding}
	}
	if thinking != nil && thinking.Type == ThinkingTypeDisabled && capabilities.RejectsThinkingDisabledAboveHighEffort && isHighEffort(modelOptions.Effort) {
		warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("effort %q is not supported with thinking disabled on model %q; using %q", modelOptions.Effort, modelID, "high")})
		modelOptions.Effort = "high"
	}
	if thinking != nil && thinking.Type == ThinkingTypeBetweenTools && isHighEffort(modelOptions.Effort) {
		warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("effort %q is not supported with between_tools thinking on model %q; using %q", modelOptions.Effort, modelID, "high")})
		modelOptions.Effort = "high"
	}
	return thinking, warnings
}

func isHighEffort(effort string) bool {
	return effort == "xhigh" || effort == "max"
}

// applyForcedToolUseFallback mirrors @ai-sdk/anthropic@4.0.80 prepareTools:
// models or manual thinking configurations that reject forced tool use fall
// back to auto. A named tool choice keeps only that tool on the wire.
func applyForcedToolUseFallback(toolChoice *ToolChoice, rejectsForcedToolUse bool, prepared []Tool, wire []apiTool) (*ToolChoice, []Tool, []apiTool, []Warning) {
	if toolChoice == nil || (toolChoice.Type != "required" && toolChoice.Type != "tool" && toolChoice.Type != "any") || !rejectsForcedToolUse {
		return toolChoice, prepared, wire, nil
	}
	var message string
	if toolChoice.Type == "tool" {
		message = fmt.Sprintf("toolChoice %q is not supported with this model or thinking configuration. Only the %q tool is sent with %q tool choice. Instruct the model to use the tool in the prompt and verify that a tool call was made.", toolChoice.Type, toolChoice.Name, "auto")
	} else {
		message = fmt.Sprintf("toolChoice %q is not supported with this model or thinking configuration. Using %q instead. Instruct the model to use a tool in the prompt and verify that a tool call was made.", toolChoice.Type, "auto")
	}
	warning := Warning{Type: "compatibility", Message: message}
	fallback := &ToolChoice{Type: "auto", DisableParallelToolUse: toolChoice.DisableParallelToolUse}
	if toolChoice.Type == "tool" && toolChoice.Name != "" {
		keptPrepared := make([]Tool, 0, len(prepared))
		keptWire := make([]apiTool, 0, len(wire))
		for i := 0; i < len(prepared) && i < len(wire); i++ {
			if prepared[i].Name == toolChoice.Name || wire[i].Name == toolChoice.Name {
				keptPrepared = append(keptPrepared, prepared[i])
				keptWire = append(keptWire, wire[i])
			}
		}
		if len(keptWire) == 0 {
			// Named tool matched nothing: keep the original tool lists so the
			// request still carries usable tools alongside the warning.
			return fallback, prepared, wire, []Warning{warning}
		}
		return fallback, keptPrepared, keptWire, []Warning{warning}
	}
	return fallback, prepared, wire, []Warning{warning}
}

func buildThinking(config *ThinkingConfig, maxTokens *int, temperature **float64, topK **int, topP **float64) (*apiThinking, []Warning) {
	if config == nil {
		return nil, nil
	}
	var warnings []Warning
	var blockBinding *apiThinkingBlockBinding
	if config.BlockBinding != nil {
		switch config.BlockBinding.PrefixMismatchBehavior {
		case "", ThinkingBlockBindingError, ThinkingBlockBindingDropBlock:
			blockBinding = &apiThinkingBlockBinding{PrefixMismatchBehavior: config.BlockBinding.PrefixMismatchBehavior}
		default:
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("thinking block binding prefix_mismatch_behavior %q is not supported; omitting block binding", config.BlockBinding.PrefixMismatchBehavior)})
		}
	}
	switch config.Type {
	case ThinkingTypeEnabled, ThinkingTypeAdaptive, ThinkingTypeBetweenTools:
		if temperature != nil && *temperature != nil {
			*temperature = nil
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "temperature is not supported when thinking is enabled"})
		}
		if topK != nil && *topK != nil {
			*topK = nil
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "topK is not supported when thinking is enabled"})
		}
		if topP != nil && *topP != nil {
			*topP = nil
			warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "topP is not supported when thinking is enabled"})
		}
	}

	switch config.Type {
	case ThinkingTypeEnabled:
		budget := config.BudgetTokens
		if budget == 0 {
			budget = minimumThinkingBudgetTokens
			warnings = append(warnings, Warning{Type: "compatibility", Message: "thinking budget is required when thinking is enabled. using default budget of 1024 tokens."})
		}
		*maxTokens += budget
		return &apiThinking{Type: "enabled", BudgetTokens: budget, BlockBinding: blockBinding}, warnings
	case ThinkingTypeAdaptive:
		return &apiThinking{Type: "adaptive", Display: string(config.Display), BlockBinding: blockBinding}, warnings
	case ThinkingTypeBetweenTools:
		return &apiThinking{Type: "between_tools", BlockBinding: blockBinding}, warnings
	case ThinkingTypeDisabled:
		return &apiThinking{Type: "disabled", BlockBinding: blockBinding}, warnings
	default:
		// Binding-only recovery: a block binding without a thinking type
		// still sends a thinking object carrying block_binding.
		if blockBinding != nil {
			return &apiThinking{BlockBinding: blockBinding}, warnings
		}
		return nil, warnings
	}
}

// reasoningEffortLevels mirrors REASONING_LEVELS in @ai-sdk/provider-utils (ascending).
var reasoningEffortLevels = []string{"minimal", "low", "medium", "high", "xhigh", "max"}

// resolveReasoningConfig mirrors resolveAnthropicReasoningConfig in
// @ai-sdk/anthropic@4.0.92 (61a315e), adapted to ReasoningOptions. When apply is
// false the request keeps its existing model-level thinking defaults.
func resolveReasoningConfig(reasoning *ReasoningOptions, capabilities ModelCapabilities, modelID string) (*ThinkingConfig, string, bool, []Warning) {
	isCustomEffort := reasoning.Effort != "" && reasoning.Effort != ReasoningProviderDefault
	if reasoning.Effort == ReasoningNone {
		var budgetWarnings []Warning
		if reasoning.BudgetTokens != nil {
			budgetWarnings = append(budgetWarnings, Warning{Type: "compatibility", Message: fmt.Sprintf("budgetTokens is ignored when reasoning is 'none' on %s.", modelID)})
		}
		if capabilities.SupportsBetweenToolsThinking {
			return &ThinkingConfig{Type: ThinkingTypeBetweenTools}, "", true, append([]Warning{{
				Type:    "compatibility",
				Message: fmt.Sprintf("reasoning 'none' is not supported by %s; thinking cannot be disabled. Using 'between_tools' thinking, the lowest thinking setting, instead.", modelID),
			}}, budgetWarnings...)
		}
		if capabilities.RejectsThinkingDisabled {
			return nil, "low", true, append([]Warning{{
				Type:    "compatibility",
				Message: fmt.Sprintf("reasoning 'none' is not supported by %s; it always uses adaptive thinking. Using effort 'low' to minimize thinking instead.", modelID),
			}}, budgetWarnings...)
		}
		return &ThinkingConfig{Type: ThinkingTypeDisabled}, "", true, budgetWarnings
	}
	if reasoning.BudgetTokens != nil {
		return &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: *reasoning.BudgetTokens}, "", true, nil
	}
	if !isCustomEffort {
		return nil, "", false, nil
	}
	if capabilities.SupportsAdaptiveThinking {
		mapped, effortWarnings := mapReasoningToEffort(reasoning.Effort, capabilities.SupportsXhighEffort, modelID)
		if mapped == "" {
			return nil, "", false, effortWarnings
		}
		return &ThinkingConfig{Type: ThinkingTypeAdaptive, Display: ThinkingDisplaySummarized}, mapped, true, effortWarnings
	}
	budget, ok := mapReasoningToProviderBudget(reasoning.Effort, capabilities.MaxOutputTokens)
	if !ok {
		return nil, "", false, []Warning{{Type: "unsupported", Message: fmt.Sprintf("reasoning effort %q is not supported by %s", reasoning.Effort, modelID)}}
	}
	return &ThinkingConfig{Type: ThinkingTypeEnabled, BudgetTokens: budget}, "", true, nil
}

// mapReasoningToEffort mirrors mapReasoningToProviderEffort in
// @ai-sdk/provider-utils: round down to the closest supported effort level, and
// only round up when no lower level is supported.
func mapReasoningToEffort(effort ReasoningEffort, supportsXhigh bool, modelID string) (string, []Warning) {
	supported := []string{"low", "medium", "high"}
	if supportsXhigh {
		supported = append(supported, "xhigh")
	}
	supported = append(supported, "max")

	requested := string(effort)
	index := slices.Index(reasoningEffortLevels, requested)
	if index < 0 {
		return "", []Warning{{Type: "unsupported", Message: fmt.Sprintf("reasoning effort %q is not supported by %s", requested, modelID)}}
	}
	lowerEnd := max(index, 0)
	upperStart := min(index+1, len(reasoningEffortLevels))
	candidates := make([]string, 0, len(reasoningEffortLevels)+1)
	candidates = append(candidates, requested)
	for i := lowerEnd - 1; i >= 0; i-- {
		candidates = append(candidates, reasoningEffortLevels[i])
	}
	candidates = append(candidates, reasoningEffortLevels[upperStart:]...)

	mapped := ""
	for _, candidate := range candidates {
		if slices.Contains(supported, candidate) {
			mapped = candidate
			break
		}
	}
	if mapped == "" {
		return "", []Warning{{Type: "unsupported", Message: fmt.Sprintf("reasoning effort %q is not supported by %s", requested, modelID)}}
	}
	if mapped != requested {
		return mapped, []Warning{{Type: "compatibility", Message: fmt.Sprintf("reasoning %q is not directly supported by this model. mapped to effort %q.", requested, mapped)}}
	}
	return mapped, nil
}

// mapReasoningToProviderBudget mirrors mapReasoningToProviderBudget in
// @ai-sdk/provider-utils with default budget percentages and a 1024-token floor.
func mapReasoningToProviderBudget(effort ReasoningEffort, maxOutputTokens int) (int, bool) {
	percentage := 0.0
	switch effort {
	case ReasoningMinimal:
		percentage = 0.02
	case ReasoningLow:
		percentage = 0.1
	case ReasoningMedium:
		percentage = 0.3
	case ReasoningHigh:
		percentage = 0.6
	case ReasoningXHigh:
		percentage = 0.9
	case ReasoningMax:
		percentage = 0.95
	default:
		return 0, false
	}
	budget := int(math.Round(float64(maxOutputTokens) * percentage))
	return min(maxOutputTokens, max(minimumThinkingBudgetTokens, budget)), true
}

func (m *anthropicLanguageModel) buildStructuredOutput(output *StructuredOutput, responseFormat *ResponseFormat, opts ModelOptions) (*OutputConfig, []Tool, *ToolChoice, bool, []Warning) {
	if output == nil && responseFormat == nil {
		return nil, nil, nil, false, nil
	}
	schema := any(nil)
	if output != nil {
		schema = output.Schema
	} else if responseFormat != nil {
		schema = responseFormat.Schema
	}
	// Check representability on the original schema before SanitizeSchema closes
	// open objects with additionalProperties: false.
	supportsResponseSchema := schema == nil || supportsNativeStructuredOutputSchema(schema)
	mode := opts.StructuredOutputMode
	if mode == "" || mode == StructuredOutputModeAuto {
		if ModelCapabilitiesForID(m.modelID).StructuredOutput && supportsResponseSchema {
			mode = StructuredOutputModeOutputFormat
		} else {
			mode = StructuredOutputModeJSONTool
		}
	}
	var warnings []Warning
	if mode == StructuredOutputModeJSONTool && schema != nil {
		capabilities := ModelCapabilitiesForID(m.modelID)
		if capabilities.RejectsForcedToolUse && capabilities.StructuredOutput && supportsResponseSchema {
			warnings = append(warnings, Warning{Type: "compatibility", Message: fmt.Sprintf("forced tool use (jsonTool structured output) is not supported by model %q; using output format instead", m.modelID)})
			mode = StructuredOutputModeOutputFormat
		}
	}
	if mode == StructuredOutputModeJSONTool {
		// The JSON tool fallback sends the caller's schema as-is; only native
		// output_config schemas are sanitized for strict structured outputs.
		return nil, []Tool{{Name: "json", Description: "Respond with JSON matching the requested schema.", InputSchema: schema}}, &ToolChoice{Type: "required", Name: "json", DisableParallelToolUse: true}, true, warnings
	}
	sanitized := SanitizeSchema(schema)
	return &OutputConfig{Format: &ResponseFormat{Type: "json_schema", Schema: sanitized}}, nil, nil, false, warnings
}

func prepareMCPToolsets(servers []MCPServer, toolChoiceType string, forceDisabled bool) []Tool {
	if len(servers) == 0 {
		return nil
	}
	toolsets := make([]Tool, 0, len(servers))
	for _, server := range servers {
		if server.Name == "" {
			continue
		}
		toolset := Tool{Type: "mcp_toolset", MCPServerName: server.Name}
		config := server.ToolConfiguration
		var allowed []string
		if config != nil {
			allowed = config.AllowedTools
		}
		// ToolConfiguration.Enabled is a non-pointer bool, so an unset Enabled
		// with AllowedTools still acts as an allowlist; an explicit Enabled:false
		// without allowlist entries, forceDisabled, or toolChoice none disables.
		disabled := forceDisabled || toolChoiceType == "none" || (config != nil && !config.Enabled && len(allowed) == 0)
		if disabled || allowed != nil {
			toolset.DefaultConfig = &MCPToolConfig{Enabled: boolPtr(false)}
		}
		if !disabled && len(allowed) > 0 {
			toolset.Configs = make(map[string]MCPToolConfig, len(allowed))
			for _, name := range allowed {
				toolset.Configs[name] = MCPToolConfig{Enabled: boolPtr(true)}
			}
		}
		toolsets = append(toolsets, toolset)
	}
	return toolsets
}

func boolPtr(value bool) *bool { return &value }

func prepareToolsForRequest(input []Tool, opts ToolOptions) []Tool {
	prepared := make([]Tool, len(input))
	for i, tool := range input {
		if opts.DeferLoading != nil {
			tool.DeferLoading = opts.DeferLoading
		}
		if opts.AllowedCallers != nil {
			tool.AllowedCallers = append([]ToolCallCaller(nil), opts.AllowedCallers...)
		}
		if opts.EagerInputStreaming != nil {
			tool.EagerInputStreaming = opts.EagerInputStreaming
		}
		prepared[i] = tool
	}
	return prepared
}

func normalizeTemperature(input *float64) (*float64, []Warning) {
	if input == nil {
		return nil, nil
	}
	value := *input
	if value > 1 {
		clamped := 1.0
		return &clamped, []Warning{{Type: "unsupported-setting", Message: "temperature was clamped to 1.0"}}
	}
	if value < 0 {
		clamped := 0.0
		return &clamped, []Warning{{Type: "unsupported-setting", Message: "temperature was clamped to 0"}}
	}
	return &value, nil
}

func unsupportedWarnings(opts GenerateOptions, capabilities ModelCapabilities) []Warning {
	var warnings []Warning
	if opts.FrequencyPenalty != nil {
		warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "frequencyPenalty is not supported by Anthropic"})
	}
	if opts.PresencePenalty != nil {
		warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "presencePenalty is not supported by Anthropic"})
	}
	if opts.Seed != nil {
		warnings = append(warnings, Warning{Type: "unsupported-setting", Message: "seed is not supported by Anthropic"})
	}
	return warnings
}

func (m *anthropicLanguageModel) execute(ctx context.Context, body []byte, opts ModelOptions, replaySafe bool) (*http.Response, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	headers, err := m.provider.headersForOptions(opts)
	if err != nil {
		return nil, err
	}
	var lastErr error
	endpoint, err := messagesEndpoint(m.provider.baseURL)
	if err != nil {
		return nil, err
	}
	for attempt := 0; attempt <= m.provider.retry.MaxRetries; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		if m.provider.generateID != nil {
			req.Header.Set("x-request-id", m.provider.generateID())
		}
		for k, values := range headers {
			for _, v := range values {
				req.Header.Add(k, v)
			}
		}
		if m.provider.authTokenProvider != nil {
			token, err := m.provider.authTokenProvider(ctx)
			if err != nil {
				return nil, fmt.Errorf("anthropic: resolve auth token: %w", err)
			}
			if strings.TrimSpace(token) == "" {
				req.Header.Del("Authorization")
			} else {
				req.Header.Set("Authorization", "Bearer "+token)
			}
		}
		resp, err := m.provider.fetch.Do(req)
		if !shouldRetryRequest(resp, err, replaySafe) || attempt == m.provider.retry.MaxRetries {
			return resp, err
		}
		lastErr = err
		if resp != nil && resp.Body != nil {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1024))
			_ = resp.Body.Close()
		}
		delay := m.provider.retryDelay(attempt, resp)
		m.provider.logger.Warn("anthropic request retry", "model", m.modelID, "attempt", attempt+1, "delay", delay, "error", err)
		timer := timeNewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}
	return nil, lastErr
}

func messagesEndpoint(baseURL string) (string, error) {
	u, err := url.ParseRequestURI(baseURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		if err == nil {
			err = errors.New("base URL must include a scheme and host")
		}
		return "", &InvalidBaseURLError{URL: baseURL, Cause: err}
	}
	u = u.JoinPath("messages")
	return u.String(), nil
}

func shouldRetryRequest(resp *http.Response, err error, replaySafe bool) bool {
	if !replaySafe {
		return false
	}
	return shouldRetry(resp, err)
}

func shouldRetry(resp *http.Response, err error) bool {
	if err != nil {
		return isPreSendTransportError(err)
	}
	if resp == nil {
		return false
	}
	return resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500
}

func isTerminalStreamPart(part StreamPart) bool {
	switch part.(type) {
	case StreamFinish, StreamError:
		return true
	default:
		return false
	}
}

func timeNewTimer(delay time.Duration) *time.Timer { return time.NewTimer(delay) }

// ModelCapabilitiesForID returns the request capabilities for a model ID,
// mirroring getAnthropicModelCapabilities() in @ai-sdk/anthropic@4.0.129.
func ModelCapabilitiesForID(modelID string) ModelCapabilities {
	capabilities, _ := modelCapabilities(modelID)
	return capabilities
}

// matchesFamily anchors a versioned model family to the model ID: an exact
// match or a dated/aliased variant (family followed by "-" or "@"). Unlike
// strings.Contains, a custom prefixed ID such as "my-claude-sonnet-4-5" does
// not match family "claude-sonnet-4-5".
func matchesFamily(modelID, family string) bool {
	return modelID == family ||
		strings.HasPrefix(modelID, family+"-") ||
		strings.HasPrefix(modelID, family+"@")
}

// Mirrors getAnthropicModelCapabilities() in @ai-sdk/anthropic@4.0.129. Check order is
// load-bearing: family names overlap (e.g. "claude-opus-5-6" starts with
// "claude-opus-5-", "claude-fable-5-2" starts with "claude-fable-5-"), so the
// more specific families must match first.
func modelCapabilities(modelID string) (ModelCapabilities, bool) {
	switch {
	case matchesFamily(modelID, "claude-sonnet-5-6"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true, DefaultPrefixMismatchBehavior: "drop_block", StrictSchemaEnforcement: true}, true
	case matchesFamily(modelID, "claude-sonnet-5-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true, SupportsBetweenToolsThinking: true}, true
	case matchesFamily(modelID, "claude-opus-5-6"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true, DefaultPrefixMismatchBehavior: "drop_block", StrictSchemaEnforcement: true}, true
	case matchesFamily(modelID, "claude-opus-5-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true}, true
	case matchesFamily(modelID, "claude-haiku-5-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsBudgetThinking: true}, true
	case matchesFamily(modelID, "claude-opus-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsBudgetThinking: true}, true
	case matchesFamily(modelID, "claude-fable-5-2"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true}, true
	case matchesFamily(modelID, "claude-fable-5-1"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true, RejectsForcedToolUse: true}, true
	case matchesFamily(modelID, "claude-fable-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true, RejectsThinkingDisabled: true, RejectsBudgetThinking: true}, true
	case matchesFamily(modelID, "claude-opus-4-8"), matchesFamily(modelID, "claude-opus-4-7"), matchesFamily(modelID, "claude-sonnet-5"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsBudgetThinking: true}, true
	case matchesFamily(modelID, "claude-sonnet-4-6"), matchesFamily(modelID, "claude-opus-4-6"):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true}, true
	case matchesFamily(modelID, "claude-sonnet-4-5"), matchesFamily(modelID, "claude-opus-4-5"), matchesFamily(modelID, "claude-haiku-4-5"):
		return ModelCapabilities{MaxOutputTokens: 64000, StructuredOutput: true}, true
	case matchesFamily(modelID, "claude-opus-4-1"):
		return ModelCapabilities{MaxOutputTokens: 32000, StructuredOutput: true}, true
	case sonnet4BaseModelPattern.MatchString(modelID):
		return ModelCapabilities{MaxOutputTokens: 64000}, true
	case opus4BaseModelPattern.MatchString(modelID):
		return ModelCapabilities{MaxOutputTokens: 32000}, true
	case matchesFamily(modelID, "claude-3-haiku"):
		return ModelCapabilities{MaxOutputTokens: 4096}, true
	case legacyClaudeModelPattern.MatchString(modelID):
		return ModelCapabilities{MaxOutputTokens: 4096}, false
	case isClaudeModel(modelID):
		return ModelCapabilities{MaxOutputTokens: 128000, StructuredOutput: true, SupportsAdaptiveThinking: true, RejectsSampling: true, SupportsXhighEffort: true, RejectsThinkingDisabledAboveHighEffort: true}, false
	default:
		return ModelCapabilities{MaxOutputTokens: 4096}, false
	}
}

var (
	sonnet4BaseModelPattern  = regexp.MustCompile(`^claude-sonnet-4(?:-|@)`)
	opus4BaseModelPattern    = regexp.MustCompile(`^claude-opus-4(?:-|@)`)
	legacyClaudeModelPattern = regexp.MustCompile(`^claude-(?:instant(?:-|$)|v?2(?:$|[-.:])|3(?:$|[-.]))`)
)

func isClaudeModel(modelID string) bool {
	return strings.HasPrefix(modelID, "claude-")
}

type apiMessagesResponse struct {
	ID                   string                        `json:"id"`
	Model                string                        `json:"model"`
	Role                 string                        `json:"role"`
	Content              []apiContentBlock             `json:"content"`
	StopReason           string                        `json:"stop_reason"`
	StopSequence         string                        `json:"stop_sequence"`
	Usage                apiUsage                      `json:"usage"`
	Container            *ContainerInfo                `json:"container"`
	ContextManagement    *apiContextManagementResponse `json:"context_management"`
	InputTransformations []InputTransformation         `json:"input_transformations,omitempty"`
	SafeguardResults     []SafeguardResult             `json:"safeguard_results,omitempty"`
}

type apiContextManagementResponse struct {
	AppliedEdits []apiContextManagementEditResponse `json:"applied_edits"`
	Edits        []apiContextManagementEditResponse `json:"edits"`
}

type apiContextManagementEditResponse struct {
	Type                 string `json:"type"`
	ClearedToolUses      int    `json:"cleared_tool_uses"`
	ClearedThinkingTurns int    `json:"cleared_thinking_turns"`
	Compacted            bool   `json:"compacted"`
}

type apiUsage struct {
	InputTokens              *uint64                    `json:"input_tokens"`
	OutputTokens             *uint64                    `json:"output_tokens"`
	CacheCreationInputTokens *uint64                    `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     *uint64                    `json:"cache_read_input_tokens"`
	ServiceTier              *string                    `json:"service_tier"`
	InferenceGeo             *string                    `json:"inference_geo"`
	CacheCreation            *CacheCreationUsage        `json:"cache_creation"`
	ServerToolUse            *ServerToolUsage           `json:"server_tool_use"`
	OutputTokensDetails      *OutputTokensDetails       `json:"output_tokens_details"`
	Iterations               []apiUsageIteration        `json:"iterations"`
	Raw                      map[string]json.RawMessage `json:"-"`
	rawBytes                 json.RawMessage
}

type apiUsageIteration struct {
	Type                     string          `json:"type"`
	Model                    string          `json:"model,omitempty"`
	InputTokens              uint64          `json:"input_tokens"`
	OutputTokens             uint64          `json:"output_tokens"`
	CacheCreationInputTokens uint64          `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     uint64          `json:"cache_read_input_tokens,omitempty"`
	CacheCreation            json.RawMessage `json:"cache_creation,omitempty"`
}

func (u *apiUsage) UnmarshalJSON(data []byte) error {
	type plain apiUsage
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*u = apiUsage(decoded)
	u.rawBytes = append(u.rawBytes[:0], data...)
	return json.Unmarshal(data, &u.Raw)
}

func parseGenerateResponse(body []byte, tools ...[]Tool) (*GenerateResult, error) {
	var response apiMessagesResponse
	if err := json.Unmarshal(body, &response); err != nil {
		return nil, err
	}
	usage, err := convertAPIUsage(response.Usage)
	if err != nil {
		return nil, err
	}
	metadata := MessageMetadata{
		"id":             response.ID,
		"model":          response.Model,
		"stopSequence":   response.StopSequence,
		"anthropicUsage": response.Usage,
	}
	if response.Container != nil {
		metadata["container"] = response.Container
	}
	if response.ContextManagement != nil {
		metadata["contextManagement"] = parseContextManagementResponse(response.ContextManagement)
	}
	if response.InputTransformations != nil {
		metadata["input_transformations"] = response.InputTransformations
	}
	if response.SafeguardResults != nil {
		metadata["safeguard_results"] = response.SafeguardResults
	}
	parsed, err := parseContentBlocks(response.Content, firstToolList(tools))
	if err != nil {
		return nil, err
	}
	content := convertJSONToolCallToText(parsed)
	return &GenerateResult{
		Content:          content,
		FinishReason:     FinishReasonFromStopReason(response.StopReason),
		Usage:            usage,
		ProviderMetadata: ProviderMetadata{"anthropic": response},
		MessageMetadata:  metadata,
	}, nil
}

func convertAPIUsage(usage apiUsage) (Usage, error) {
	raw := append(json.RawMessage(nil), usage.rawBytes...)
	if raw == nil {
		var err error
		raw, err = json.Marshal(usage.Raw)
		if err != nil {
			return Usage{}, err
		}
	}
	return usageFromAPIUsage(apiResponseUsage{
		InputTokens: uint64Value(usage.InputTokens), OutputTokens: uint64Value(usage.OutputTokens),
		CacheCreationInputTokens: uint64Value(usage.CacheCreationInputTokens), CacheReadInputTokens: uint64Value(usage.CacheReadInputTokens),
		ServiceTier: stringValue(usage.ServiceTier), InferenceGeo: stringValue(usage.InferenceGeo), CacheCreation: usage.CacheCreation,
		ServerToolUse: usage.ServerToolUse, OutputTokensDetails: usage.OutputTokensDetails, Iterations: usage.Iterations, Raw: raw,
	})
}

func uint64Value(value *uint64) uint64 {
	if value == nil {
		return 0
	}
	return *value
}
func stringValue(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func convertJSONToolCallToText(content []Content) []Content {
	converted := make([]Content, len(content))
	copy(converted, content)
	for i, item := range converted {
		call, ok := item.(ToolCallContent)
		if !ok || call.ToolName != "json" {
			continue
		}
		converted[i] = TextContent{Text: string(call.Input)}
	}
	return converted
}

func parseContextManagementResponse(response *apiContextManagementResponse) ContextManagementResponse {
	if response == nil {
		return ContextManagementResponse{}
	}
	return ContextManagementResponse{Edits: parseContextManagementEditResponses(response.Edits), AppliedEdits: parseContextManagementEditResponses(response.AppliedEdits)}
}

func parseContextManagementEditResponses(edits []apiContextManagementEditResponse) []ContextManagementEditResponse {
	parsed := make([]ContextManagementEditResponse, 0, len(edits))
	for _, edit := range edits {
		switch edit.Type {
		case "clear_tool_uses":
			parsed = append(parsed, ClearToolUsesResponse{ClearedToolUses: edit.ClearedToolUses})
		case "clear_thinking":
			parsed = append(parsed, ClearThinkingResponse{ClearedThinkingTurns: edit.ClearedThinkingTurns})
		case "compact":
			parsed = append(parsed, CompactResponse{Compacted: edit.Compacted})
		}
	}
	return parsed
}

func firstToolList(tools [][]Tool) []Tool {
	if len(tools) == 0 {
		return nil
	}
	return tools[0]
}

func parseContentBlocks(blocks []apiContentBlock, tools ...[]Tool) ([]Content, error) {
	toolList := firstToolList(tools)
	content := make([]Content, 0, len(blocks))
	skipWebSources := hasWebSearchResults(blocks)
	for _, block := range blocks {
		switch block.Type {
		case "text":
			content = append(content, TextContent{Text: block.Text, Citations: normalizeCitations(block.Citations), Raw: block.Raw})
			for _, citation := range block.Citations {
				if citation.Type == "web_search_result_location" && skipWebSources {
					continue
				}
				if source, ok := citationToSource(citation); ok {
					content = append(content, source)
				}
			}
		case "thinking":
			content = append(content, ReasoningContent{Type: "reasoning", Text: block.Thinking, Signature: block.Signature})
		case "redacted_thinking":
			content = append(content, ReasoningContent{Type: "redacted_reasoning", Text: block.Data})
		case "compaction":
			text := compactionBlockText(block)
			if text == "" {
				continue
			}
			content = append(content, CompactionContent{Text: text, Signature: block.Signature})
		case "fallback":
			content = append(content, FallbackContent{FromModel: fallbackModel(block.From), ToModel: fallbackModel(block.To)})
		case "mcp_tool_listing":
			content = append(content, MCPToolListingContent{
				MCPServerName: block.MCPServerName,
				Tools:         block.Tools,
				Raw:           block.Raw,
			})
		case "source", "web_search_result", "web_fetch_result":
			content = append(content, SourceContent{SourceType: block.Type, ID: block.ID, URL: block.URL, Title: block.Title, MediaType: block.MediaType, Filename: block.Filename})
		case "tool_use":
			if block.ToolsetName != "" {
				if err := validateToolsetMember(block.ToolsetName, block.Name, toolList); err != nil {
					return nil, err
				}
				if isExplicitNullRawInput(block.Raw) {
					return nil, &InvalidResponseDataError{Data: nil, Message: "Invalid toolset member input: expected an object."}
				}
				if err := validateToolsetMemberInput(block.Input); err != nil {
					return nil, err
				}
				input := block.Input
				if rawInput, ok := block.Raw["input"]; ok && len(rawInput) > 0 {
					input = json.RawMessage(rawInput)
				}
				content = append(content, ToolCallContent{Type: "tool-call", ToolCallID: block.ID, ToolName: block.Name, Input: toToolsetMemberInput(block.Name, input), ToolsetName: block.ToolsetName, ProviderExecuted: block.ProviderExecuted, Dynamic: block.Dynamic, Caller: block.Caller, Raw: block.Raw, CacheControl: block.CacheControl})
				continue
			}
			content = append(content, ToolCallContent{Type: "tool-call", ToolCallID: block.ID, ToolName: block.Name, Input: anyToRawJSON(block.Input), ProviderExecuted: block.ProviderExecuted, Dynamic: block.Dynamic, Caller: block.Caller, Raw: block.Raw, CacheControl: block.CacheControl})
		case "server_tool_use":
			content = append(content, ServerToolUseContent{ID: block.ID, Name: block.Name, Input: anyToRawJSON(block.Input), Dynamic: block.Dynamic, Caller: block.Caller, Raw: block.Raw, CacheControl: block.CacheControl})
		case "mcp_tool_use":
			content = append(content, MCPToolUseContent{ID: block.ID, Name: block.Name, ServerName: block.ServerName, Input: anyToRawJSON(block.Input), Dynamic: block.Dynamic, Raw: block.Raw, CacheControl: block.CacheControl})
		case "mcp_tool_result", "web_fetch_tool_result", "web_search_tool_result", "code_execution_tool_result", "bash_code_execution_tool_result", "text_editor_code_execution_tool_result", "tool_search_tool_result", "advisor_tool_result", "tool_result":
			content = append(content, ToolResultContent{Type: block.Type, ToolCallID: block.ToolUseID, Result: parseToolResultParts(block.Content), IsError: block.IsError, ProviderExecuted: block.Type != "tool_result" || block.ProviderExecuted, Dynamic: block.Dynamic, ToolsetName: block.ToolsetName, Caller: block.Caller, Raw: block.Raw, RawContent: block.Raw["content"], CacheControl: block.CacheControl})
		}
	}
	return content, nil
}

// isWebSearchResultsBlock reports whether a response block carries web search
// results whose presence makes web_search_result_location citations redundant.
// Only web_search_tool_result blocks with non-empty content suppress
// citations; bare web_search_result source blocks do not. This is the upstream
// generate pre-scan semantic, shared by generate and stream for parity.
func isWebSearchResultsBlock(block apiContentBlock) bool {
	return block.Type == "web_search_tool_result" && blockHasArrayContent(block)
}

// hasWebSearchResults mirrors the doGenerate pre-scan: web_search citations
// are redundant when the response already carries web_search results.
func hasWebSearchResults(blocks []apiContentBlock) bool {
	for _, block := range blocks {
		if isWebSearchResultsBlock(block) {
			return true
		}
	}
	return false
}

func blockHasArrayContent(block apiContentBlock) bool {
	raw, err := json.Marshal(block.Content)
	if err != nil {
		return false
	}
	var items []json.RawMessage
	return json.Unmarshal(raw, &items) == nil && len(items) > 0
}

// compactionBlockText accepts the response `content` string as well as the
// replay `text` field; an empty compaction block carries nothing to surface.
func compactionBlockText(block apiContentBlock) string {
	if block.Text != "" {
		return block.Text
	}
	if text, ok := block.Content.(string); ok {
		return text
	}
	return ""
}

func fallbackModel(endpoint *apiFallbackEndpoint) string {
	if endpoint == nil {
		return ""
	}
	return endpoint.Model
}

// citationToSource maps a citation to a SourceContent part: URL-based for web
// and fetch search locations, document-based for document locations. Unknown
// citation shapes (including empty pass-through citations) yield no source.
func citationToSource(citation Citation) (SourceContent, bool) {
	switch citation.Type {
	case "web_search_result_location":
		if citation.URL == "" {
			return SourceContent{}, false
		}
		return SourceContent{SourceType: "url", URL: citation.URL, Title: citation.Title}, true
	case "search_result_location":
		if citation.Source == "" {
			return SourceContent{}, false
		}
		return SourceContent{SourceType: "url", URL: citation.Source, Title: citation.Title}, true
	case "page_location", "char_location", "content_block_location":
		if citation.FileID == "" && citation.DocumentTitle == "" {
			return SourceContent{}, false
		}
		return SourceContent{SourceType: "document", ID: citation.FileID, Title: citation.DocumentTitle}, true
	default:
		return SourceContent{}, false
	}
}

// computerToolset20260801Members lists the member tools of the computer
// toolset in the same order as computerToolset_20260801Members in
// @ai-sdk/anthropic@4.0.129.
var computerToolset20260801Members = []string{
	"screenshot",
	"zoom",
	"left_click",
	"right_click",
	"middle_click",
	"double_click",
	"triple_click",
	"left_click_drag",
	"mouse_move",
	"left_mouse_down",
	"left_mouse_up",
	"cursor_position",
	"scroll",
	"type",
	"key",
	"hold_key",
	"wait",
}

// validateToolsetMember mirrors validateToolsetMember in
// @ai-sdk/anthropic@4.0.129: a toolset tool_use block must target the "computer"
// toolset declared on the request, name a known member, and not be explicitly
// disabled in that toolset's configs. Members with Enabled nil or true pass,
// matching the toolset inputSchema's action enum filter
// (configs?.[member]?.enabled !== false).
func validateToolsetMember(toolsetName, memberName string, tools []Tool) error {
	idx := slices.IndexFunc(tools, func(tool Tool) bool {
		return tool.ID == "anthropic.computer_toolset_20260801" || tool.Type == "computer_toolset_20260801"
	})
	disabled := false
	if idx >= 0 {
		if config, ok := tools[idx].Configs[memberName]; ok && config.Enabled != nil && !*config.Enabled {
			disabled = true
		}
	}
	if toolsetName != "computer" || idx < 0 || !slices.Contains(computerToolset20260801Members, memberName) || disabled {
		return &InvalidResponseDataError{
			Message: fmt.Sprintf("Received an unavailable toolset member: %s.%s.", toolsetName, memberName),
			Data:    map[string]any{"toolsetName": toolsetName, "memberName": memberName},
		}
	}
	return nil
}

// validateToolsetMemberInput enforces the object-input contract of upstream
// toToolsetMemberInput ("Invalid toolset member input: expected an object.") and
// the zod object schema of computerToolset_20260801InputSchema. A missing input
// unmarshals to Go nil (like streaming's empty-input default of {}), so nil is
// allowed here and produces {"action": <member>}; callers reject explicit JSON
// null before calling. Any present non-nil input must be a non-null JSON object,
// never an array, string, number, or boolean.
func validateToolsetMemberInput(input any) error {
	if input == nil {
		return nil
	}
	raw, err := json.Marshal(input)
	if err != nil {
		return &InvalidResponseDataError{Data: input, Message: "Invalid toolset member input: expected an object."}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		return &InvalidResponseDataError{Data: input, Message: "Invalid toolset member input: expected an object."}
	}
	return nil
}

func isExplicitNullRawInput(raw map[string]json.RawMessage) bool {
	rawIn, ok := raw["input"]
	return ok && bytes.Equal(bytes.TrimSpace(rawIn), []byte("null"))
}

// toToolsetMemberInput exposes a toolset member call on the toolset tool by
// injecting the member name as the `action` property of the member input,
// unconditionally overwriting any model-supplied `action` (mirrors upstream
// `{ ...input, action: memberName }`). Fields are decoded as json.RawMessage so
// coordinate integers keep exact precision.
func toToolsetMemberInput(memberName string, input any) json.RawMessage {
	actionOnly, _ := json.Marshal(map[string]any{"action": memberName})
	if input == nil {
		return actionOnly
	}
	var raw []byte
	switch value := input.(type) {
	case json.RawMessage:
		raw = value
	case []byte:
		raw = value
	default:
		var err error
		raw, err = json.Marshal(input)
		if err != nil {
			return actionOnly
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		return raw
	}
	memberJSON, _ := json.Marshal(memberName)
	fields["action"] = memberJSON
	merged, err := json.Marshal(fields)
	if err != nil {
		return raw
	}
	return merged
}

func anyToRawJSON(value any) json.RawMessage {
	if value == nil {
		return nil
	}
	data, _ := json.Marshal(value)
	return data
}

func parseToolResultParts(value any) []ToolResultPart {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	var blocks []apiContentBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return []ToolResultPart{ToolResultText{Text: string(raw)}}
	}
	parts := make([]ToolResultPart, 0, len(blocks))
	for _, block := range blocks {
		switch block.Type {
		case "text":
			parts = append(parts, ToolResultText{Text: block.Text})
		case "image":
			if block.Source != nil {
				parts = append(parts, ToolResultImage{Source: ImageSource{Type: block.Source.Type, MediaType: block.Source.MediaType, Data: block.Source.Data, URL: block.Source.URL, FileID: block.Source.FileID}})
			}
		case "document":
			if block.Source != nil {
				parts = append(parts, ToolResultDocument{Source: DocumentSource{Type: block.Source.Type, MediaType: block.Source.MediaType, Data: block.Source.Data, URL: block.Source.URL, FileID: block.Source.FileID}})
			}
		case "content_reference":
			parts = append(parts, ToolResultReference{ID: block.ID})
		case "web_fetch_error":
			parts = append(parts, WebFetchError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "web_fetch_result":
			var document apiContentBlock
			if content, err := json.Marshal(block.Content); err == nil {
				_ = json.Unmarshal(content, &document)
			}
			source := DocumentSource{}
			if document.Source != nil {
				source = DocumentSource{Type: document.Source.Type, MediaType: document.Source.MediaType, Data: document.Source.Data, URL: document.Source.URL, FileID: document.Source.FileID}
			}
			parts = append(parts, WebFetchResult{Type: block.Type, URL: block.URL, RetrievedAt: block.RetrievedAt, Content: DocumentContent{Source: source}})
		case "web_search_error":
			parts = append(parts, WebSearchError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "web_search_result":
			parts = append(parts, WebSearchResult{Type: block.Type, URL: block.URL, Title: block.Title, EncryptedContent: block.EncryptedContent, PageAge: block.PageAge})
		case "code_execution_error":
			parts = append(parts, CodeExecutionError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "code_execution_result":
			parts = append(parts, CodeExecutionResult{Type: block.Type, Stdout: block.Stdout, Stderr: block.Stderr, ReturnCode: block.ReturnCode, Content: parseCodeExecutionOutput(block.Content)})
		case "encrypted_code_execution_result":
			parts = append(parts, EncryptedCodeExecutionResult{Type: block.Type, EncryptedStdout: block.EncryptedStdout, Stderr: block.Stderr, ReturnCode: block.ReturnCode, Content: parseCodeExecutionOutput(block.Content)})
		case "bash_code_execution_error":
			parts = append(parts, BashCodeExecutionError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "bash_code_execution_result":
			parts = append(parts, BashCodeExecutionResult{Type: block.Type, Content: parseBashCodeExecutionOutput(block.Content), Stdout: block.Stdout, Stderr: block.Stderr, ReturnCode: block.ReturnCode})
		case "tool_search_error":
			parts = append(parts, ToolSearchError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "tool_search_result":
			parts = append(parts, ToolSearchResult{Type: block.Type, ToolReferences: block.ToolReferences})
		case "advisor_error":
			parts = append(parts, AdvisorError{Type: block.Type, ErrorCode: block.ErrorCode})
		case "advisor_result":
			parts = append(parts, AdvisorResult{Type: block.Type, Text: block.Text})
		case "advisor_redacted_result":
			parts = append(parts, AdvisorRedactedResult{Type: block.Type, EncryptedContent: block.EncryptedContent})
		default:
			parts = append(parts, ToolResultUnknown{Type: block.Type, Raw: block.Raw})
		}
	}
	return parts
}

func parseCodeExecutionOutput(value any) []CodeExecutionOutput {
	raw, err := json.Marshal(value)
	if err != nil || string(raw) == "null" {
		return nil
	}
	var out []CodeExecutionOutput
	_ = json.Unmarshal(raw, &out)
	return out
}

func parseBashCodeExecutionOutput(value any) []BashCodeExecutionOutput {
	raw, err := json.Marshal(value)
	if err != nil || string(raw) == "null" {
		return nil
	}
	var out []BashCodeExecutionOutput
	_ = json.Unmarshal(raw, &out)
	return out
}

func normalizeCitations(citations []Citation) []Citation {
	for i := range citations {
		if citations[i].CitedText == "" {
			citations[i].CitedText = citations[i].Text
		}
		if citations[i].StartCharIndex == 0 {
			citations[i].StartCharIndex = citations[i].StartChar
		}
		if citations[i].EndCharIndex == 0 {
			citations[i].EndCharIndex = citations[i].EndChar
		}
	}
	return citations
}

func readLimited(reader io.Reader, limit int64) ([]byte, bool, error) {
	if limit <= 0 {
		limit = defaultMaxResponseBodyBytes
	}
	limited := io.LimitReader(reader, limit+1)
	body, err := io.ReadAll(limited)
	if err != nil {
		if int64(len(body)) > limit {
			return body[:limit], true, err
		}
		return body, false, err
	}
	if int64(len(body)) > limit {
		return body[:limit], true, nil
	}
	return body, false, nil
}

func apiCallError(resp *http.Response, body []byte, truncated bool, cause error, replaySafe bool) error {
	status := 0
	headers := http.Header(nil)
	requestID := ""
	if resp != nil {
		status = resp.StatusCode
		headers = cloneHeader(resp.Header)
		requestID = responseRequestID(resp.Header)
	}
	message := strings.TrimSpace(string(body))
	var decoded struct {
		Error APIError `json:"error"`
	}
	errorType := ""
	if err := json.Unmarshal(body, &decoded); err == nil && decoded.Error.Message != "" {
		message = decoded.Error.Message
		errorType = decoded.Error.Type
	}
	if truncated && message != "" {
		message += " [truncated]"
	} else if truncated {
		message = "response body exceeded configured limit"
	}
	return &APICallError{Status: status, Message: message, Type: errorType, Retryable: replaySafe && (status == http.StatusTooManyRequests || status >= 500), Headers: headers, RequestID: requestID, Body: body, Truncated: truncated, Cause: cause}
}

func nilResponseBodyError(resp *http.Response, replaySafe bool) error {
	return &APICallError{
		Status:    resp.StatusCode,
		Message:   "HTTP response has nil body",
		Retryable: retryableIncompleteResponse(resp.StatusCode, replaySafe),
		Headers:   cloneHeader(resp.Header),
		RequestID: responseRequestID(resp.Header),
	}
}

func retryableIncompleteResponse(status int, replaySafe bool) bool {
	return replaySafe && ((status >= 200 && status < 300) || status == http.StatusTooManyRequests || status >= 500)
}

func cloneHeader(header http.Header) http.Header {
	if header == nil {
		return nil
	}
	cloned := make(http.Header, len(header))
	for k, values := range header {
		cloned[k] = append([]string(nil), values...)
	}
	return cloned
}

func responseRequestID(header http.Header) string {
	if header == nil {
		return ""
	}
	for _, name := range []string{"x-request-id", "request-id", "x-amzn-requestid"} {
		for key, values := range header {
			if strings.EqualFold(key, name) && len(values) > 0 && values[0] != "" {
				return values[0]
			}
		}
	}
	return ""
}

func sendStreamPart(ctx context.Context, out chan<- StreamPart, part StreamPart) bool {
	select {
	case out <- part:
		return true
	case <-ctx.Done():
		return false
	}
}

// parseSSEStream reads complete SSE records without Scanner's token limit. It
// honors CRLF, comments, optional single-space field separation, repeated data
// fields, unknown fields, and an unterminated final record.
func parseSSEStream(ctx context.Context, reader io.Reader, out chan<- StreamPart, response *StreamResponse) {
	parseSSEStreamWithLimit(ctx, reader, out, response, defaultMaxResponseBodyBytes)
}

func parseSSEStreamWithLimit(ctx context.Context, reader io.Reader, out chan<- StreamPart, response *StreamResponse, diagnosticLimit int64) {
	parseSSEStreamWithMetadata(ctx, reader, out, response, diagnosticLimit, streamErrorMetadata{})
}

type streamErrorMetadata struct {
	headers   http.Header
	requestID string
}

func parseSSEStreamWithMetadata(ctx context.Context, reader io.Reader, out chan<- StreamPart, response *StreamResponse, diagnosticLimit int64, metadata streamErrorMetadata, includePings ...bool) {
	parseSSEStreamWithTools(ctx, reader, out, response, diagnosticLimit, metadata, nil, includePings...)
}

func parseSSEStreamWithTools(ctx context.Context, reader io.Reader, out chan<- StreamPart, response *StreamResponse, diagnosticLimit int64, metadata streamErrorMetadata, tools []Tool, includePings ...bool) {
	if diagnosticLimit <= 0 {
		diagnosticLimit = defaultMaxResponseBodyBytes
	}
	buffered := bufio.NewReader(reader)
	var eventType string
	var data []string
	var rawEvent []byte
	var rawTruncated bool
	appendRaw := func(raw string) {
		if rawTruncated {
			return
		}
		remaining := diagnosticLimit - int64(len(rawEvent))
		if remaining <= 0 {
			rawTruncated = true
			return
		}
		if int64(len(raw)) > remaining {
			rawEvent = append(rawEvent, raw[:remaining]...)
			rawTruncated = true
			return
		}
		rawEvent = append(rawEvent, raw...)
	}
	state := streamParserState{blocks: make(map[int]*streamBlockState), finish: StreamFinish{FinishReason: FinishReasonUnknown}, includePings: len(includePings) > 0 && includePings[0], tools: tools}
	dispatch := func() bool {
		if eventType == "" && len(data) == 0 {
			return true
		}
		if state.stopped {
			sendStreamPart(ctx, out, StreamError{Err: localStreamError("event after terminal message_stop", rawEvent, rawTruncated, nil, metadata)})
			return false
		}
		parts, err := state.handle(eventType, []byte(strings.Join(data, "\n")), rawEvent, rawTruncated, metadata)
		if err != nil {
			var apiErr *APICallError
			if !errors.As(err, &apiErr) {
				err = localStreamError(err.Error(), rawEvent, rawTruncated, err, metadata)
			}
			sendStreamPart(ctx, out, StreamError{Err: err})
			return false
		}
		for _, part := range parts {
			if metadata, ok := part.(StreamResponseMetadata); ok && response != nil {
				response.ID = metadata.ID
				response.ModelID = metadata.ModelID
			}
			if streamPartHasOutput(part) {
				state.hasOutput = true
			}
			if !sendStreamPart(ctx, out, part) {
				return false
			}
		}
		eventType, data, rawEvent, rawTruncated = "", nil, nil, false
		return !state.stopped
	}
	for {
		line, err := buffered.ReadString('\n')
		if err != nil && err != io.EOF {
			if len(line) > 0 {
				appendRaw(line)
			}
			sendStreamPart(ctx, out, StreamError{Err: localStreamError(err.Error(), rawEvent, rawTruncated, err, metadata)})
			return
		}
		if len(line) > 0 {
			appendRaw(line)
			line = strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r")
			if line == "" {
				if !dispatch() {
					return
				}
			} else if line[0] != ':' {
				field, value, found := strings.Cut(line, ":")
				if !found {
					value = ""
				} else if strings.HasPrefix(value, " ") {
					value = value[1:]
				}
				switch field {
				case "event":
					eventType = value
				case "data":
					data = append(data, value)
				}
			}
		}
		if err != nil {
			if !dispatch() {
				return
			}
			if !state.stopped {
				if state.hasOutput {
					var usage Usage
					if state.latestUsage.rawBytes != nil || state.latestUsage.Raw != nil {
						if converted, convErr := convertAPIUsage(state.latestUsage); convErr == nil {
							usage = converted
						}
					}
					for _, part := range state.finishParts(StreamFinish{FinishReason: FinishReasonInterrupted, Usage: usage}) {
						if !sendStreamPart(ctx, out, part) {
							return
						}
					}
				} else {
					sendStreamPart(ctx, out, StreamError{Err: localStreamError("anthropic stream ended before message_stop", rawEvent, rawTruncated, io.ErrUnexpectedEOF, metadata)})
				}
			}
			return
		}
	}
}

// streamPartHasOutput reports whether an emitted stream part carries real model
// output (used to distinguish an interrupted response from an empty stream on
// clean EOF before message_stop).
func streamPartHasOutput(part StreamPart) bool {
	switch p := part.(type) {
	case StreamTextDelta:
		return len(p.Text) > 0
	case StreamReasoningDelta:
		switch delta := p.Delta.(type) {
		case ThinkingDelta:
			return len(delta.Thinking) > 0
		case SignatureDelta:
			return len(delta.Signature) > 0
		}
	case StreamToolInputDelta:
		if delta, ok := p.Delta.(InputJSONDelta); ok {
			return len(delta.PartialJSON) > 0
		}
	case StreamToolCall, StreamToolResult, StreamSource:
		return true
	case StreamRaw:
		switch p.Event.(type) {
		case MCPToolListingContent, FallbackContent:
			return true
		}
	}
	return false
}

type streamBlockState struct {
	typ, id, name             string
	providerExecuted, dynamic bool
	providerMetadata          ProviderMetadata
	caller                    *ToolCallCallerInfo
	toolsetName, memberName   string
	initialInput              []byte
	hasInputDelta             bool
	input                     strings.Builder
}

type streamParserState struct {
	started, messageDeltaSeen, stopped bool
	hasOutput                          bool
	messageID, model                   string
	initialUsage, latestUsage          apiUsage
	blocks                             map[int]*streamBlockState
	finish                             StreamFinish
	hasWebSearchResults                bool
	fallbackWebCitations               []Citation
	inputTransformations               []InputTransformation
	safeguardResults                   []SafeguardResult
	includePings                       bool
	tools                              []Tool
}

func (s *streamParserState) finishParts(finish StreamFinish) []StreamPart {
	var parts []StreamPart
	if !s.hasWebSearchResults {
		for _, citation := range s.fallbackWebCitations {
			if source, ok := citationToSource(citation); ok {
				parts = append(parts, StreamSource{SourceContent: source})
			}
		}
	}
	if s.inputTransformations != nil || s.safeguardResults != nil {
		meta := ProviderMetadata{}
		if s.inputTransformations != nil {
			meta["inputTransformations"] = s.inputTransformations
		}
		if s.safeguardResults != nil {
			meta["safeguardResults"] = s.safeguardResults
		}
		finish.ProviderMetadata = meta
	}
	return append(parts, finish)
}

func (s *streamParserState) handle(eventType string, data, raw []byte, truncated bool, metadata streamErrorMetadata) ([]StreamPart, error) {
	if eventType == "ping" {
		if s.includePings {
			return []StreamPart{StreamPing{}}, nil
		}
		return nil, nil
	}
	if eventType == "" {
		return nil, nil
	}
	if s.messageDeltaSeen && eventType != "message_stop" {
		return nil, localStreamError(fmt.Sprintf("%s after message_delta", eventType), raw, truncated, nil, metadata)
	}
	if eventType == "error" {
		return nil, streamingAPIError(data, raw, truncated, metadata)
	}
	if !s.started && eventType != "message_start" {
		return nil, localStreamError(fmt.Sprintf("%s before message_start", eventType), raw, truncated, nil, metadata)
	}
	switch eventType {
	case "message_start":
		var message struct {
			Message struct {
				ID, Model            string
				Usage                apiUsage              `json:"usage"`
				Content              []apiContentBlock     `json:"content,omitempty"`
				InputTransformations []InputTransformation `json:"input_transformations,omitempty"`
			} `json:"message"`
		}
		if err := json.Unmarshal(data, &message); err != nil {
			return nil, localStreamError("decode message_start", raw, truncated, err, metadata)
		}
		if message.Message.ID == "" || message.Message.Model == "" {
			return nil, fmt.Errorf("message_start missing id or model")
		}
		if s.started {
			if s.messageID == message.Message.ID && s.model == message.Message.Model && reflect.DeepEqual(s.initialUsage, message.Message.Usage) {
				return nil, nil
			}
			return nil, fmt.Errorf("conflicting duplicate message_start")
		}
		s.started, s.messageID, s.model, s.initialUsage = true, message.Message.ID, message.Message.Model, message.Message.Usage
		s.latestUsage = mergeAPIUsage(s.latestUsage, message.Message.Usage)
		if message.Message.InputTransformations != nil {
			s.inputTransformations = message.Message.InputTransformations
		}
		parts := []StreamPart{StreamStart{}, StreamResponseMetadata{ID: s.messageID, ModelID: s.model}}
		for contentIndex, contentBlock := range message.Message.Content {
			switch contentBlock.Type {
			case "tool_use":
				if contentBlock.ToolsetName != "" {
					if err := validateToolsetMember(contentBlock.ToolsetName, contentBlock.Name, s.tools); err != nil {
						return nil, err
					}
					if isExplicitNullRawInput(contentBlock.Raw) {
						return nil, &InvalidResponseDataError{Data: nil, Message: "Invalid toolset member input: expected an object."}
					}
					if err := validateToolsetMemberInput(contentBlock.Input); err != nil {
						return nil, err
					}
				} else if contentBlock.Input != nil {
					rawInput := anyToRawJSON(contentBlock.Input)
					var object map[string]json.RawMessage
					if json.Unmarshal(rawInput, &object) != nil || object == nil {
						return nil, fmt.Errorf("message_start tool input is not a valid JSON object")
					}
				}
				input := contentBlock.Input
				if input == nil {
					input = map[string]any{}
				}
				raw := anyToRawJSON(input)
				call := ToolCallContent{Type: "tool-call", ToolCallID: contentBlock.ID, ToolName: contentBlock.Name, Input: raw, ProviderExecuted: contentBlock.ProviderExecuted, Dynamic: contentBlock.Dynamic, ProviderMetadata: contentBlock.ProviderMetadata, Caller: contentBlock.Caller}
				if contentBlock.ToolsetName != "" {
					toolsetInput := contentBlock.Input
					if rawInput, ok := contentBlock.Raw["input"]; ok && len(rawInput) > 0 {
						toolsetInput = json.RawMessage(rawInput)
					}
					raw = toToolsetMemberInput(contentBlock.Name, toolsetInput)
					call.Input = raw
					call.ToolsetName = contentBlock.ToolsetName
				}
				parts = append(parts,
					StreamToolInputStart{ID: contentBlock.ID, ToolName: contentBlock.Name, ProviderExecuted: contentBlock.ProviderExecuted, Dynamic: contentBlock.Dynamic},
					StreamToolInputDelta{ID: contentBlock.ID, Delta: InputJSONDelta{PartialJSON: string(raw)}},
					StreamToolInputEnd{ID: contentBlock.ID},
					StreamToolCall{ToolCallContent: call},
				)
			case "fallback":
				parts = append(parts, StreamRaw{Event: FallbackContent{FromModel: fallbackModel(contentBlock.From), ToModel: fallbackModel(contentBlock.To)}})
			default:
				blockParts, err := s.handleContentBlockStart(contentIndex, contentBlock)
				if err != nil {
					return nil, err
				}
				parts = append(parts, blockParts...)
			}
		}
		return parts, nil
	case "content_block_start":
		var event struct {
			Index        *int            `json:"index"`
			ContentBlock apiContentBlock `json:"content_block"`
		}
		if err := json.Unmarshal(data, &event); err != nil {
			return nil, err
		}
		if event.Index == nil || *event.Index < 0 {
			return nil, fmt.Errorf("content_block_start missing or invalid index")
		}
		return s.handleContentBlockStart(*event.Index, event.ContentBlock)
	case "content_block_delta":
		var event struct {
			Index *int `json:"index"`
			Delta struct {
				Type        string     `json:"type"`
				Text        string     `json:"text"`
				Thinking    string     `json:"thinking"`
				Signature   string     `json:"signature"`
				PartialJSON string     `json:"partial_json"`
				Content     *string    `json:"content"`
				Citations   []Citation `json:"citations"`
				Citation    *Citation  `json:"citation"`
			} `json:"delta"`
		}
		if err := json.Unmarshal(data, &event); err != nil {
			return nil, err
		}
		if event.Index == nil || *event.Index < 0 {
			return nil, fmt.Errorf("content_block_delta missing or invalid index")
		}
		block, ok := s.blocks[*event.Index]
		if !ok {
			return nil, fmt.Errorf("delta for inactive content block %d", *event.Index)
		}
		id := fmt.Sprint(*event.Index)
		switch event.Delta.Type {
		case "text_delta":
			if block.typ != "text" {
				return nil, fmt.Errorf("text delta for %s block", block.typ)
			}
			return []StreamPart{StreamTextDelta{ID: id, Text: event.Delta.Text, Citations: normalizeCitations(event.Delta.Citations)}}, nil
		case "citations_delta":
			if block.typ != "text" {
				return nil, fmt.Errorf("citation delta for %s block", block.typ)
			}
			citations := event.Delta.Citations
			if event.Delta.Citation != nil {
				citations = append(citations, *event.Delta.Citation)
			}
			citations = normalizeCitations(citations)
			parts := []StreamPart{StreamTextDelta{ID: id, Citations: citations}}
			for _, citation := range citations {
				if citation.Type == "web_search_result_location" {
					s.fallbackWebCitations = append(s.fallbackWebCitations, citation)
					continue
				}
				if source, ok := citationToSource(citation); ok {
					parts = append(parts, StreamSource{SourceContent: source})
				}
			}
			return parts, nil
		case "thinking_delta":
			if block.typ != "thinking" && block.typ != "redacted_thinking" {
				return nil, fmt.Errorf("thinking delta for %s block", block.typ)
			}
			return []StreamPart{StreamReasoningDelta{ID: id, Delta: ThinkingDelta{Thinking: event.Delta.Thinking}}}, nil
		case "signature_delta":
			if block.typ != "thinking" && block.typ != "redacted_thinking" {
				return nil, fmt.Errorf("signature delta for %s block", block.typ)
			}
			return []StreamPart{StreamReasoningDelta{ID: id, Delta: SignatureDelta{Signature: event.Delta.Signature}}}, nil
		case "input_json_delta":
			if block.typ != "input_json" && block.typ != "tool_use" && block.typ != "server_tool_use" {
				return nil, fmt.Errorf("input delta for %s block", block.typ)
			}
			block.hasInputDelta = true
			block.input.WriteString(event.Delta.PartialJSON)
			if block.toolsetName != "" && block.typ == "tool_use" {
				return nil, nil
			}
			return []StreamPart{StreamToolInputDelta{ID: id, Delta: InputJSONDelta{PartialJSON: event.Delta.PartialJSON}}}, nil
		case "mcp_tool_use_delta":
			if block.typ != "mcp_tool_use" {
				return nil, fmt.Errorf("mcp input delta for %s block", block.typ)
			}
			block.hasInputDelta = true
			block.input.WriteString(event.Delta.PartialJSON)
			return []StreamPart{StreamToolInputDelta{ID: id, Delta: InputJSONDelta{PartialJSON: event.Delta.PartialJSON}}}, nil
		case "compaction_delta":
			if block.typ != "compaction" {
				return nil, fmt.Errorf("compaction delta for %s block", block.typ)
			}
			if event.Delta.Content == nil {
				return nil, nil
			}
			return []StreamPart{StreamTextDelta{ID: id, Text: *event.Delta.Content}}, nil
		default:
			return nil, fmt.Errorf("unsupported delta type %q", event.Delta.Type)
		}
	case "content_block_stop":
		var payload map[string]json.RawMessage
		if err := json.Unmarshal(data, &payload); err != nil || payload == nil {
			return nil, fmt.Errorf("content_block_stop payload is not an object")
		}
		var event struct {
			Index *int `json:"index"`
		}
		if err := json.Unmarshal(data, &event); err != nil {
			return nil, err
		}
		if event.Index == nil || *event.Index < 0 {
			return nil, fmt.Errorf("content_block_stop missing or invalid index")
		}
		block, ok := s.blocks[*event.Index]
		if !ok {
			return nil, nil
		}
		delete(s.blocks, *event.Index)
		id := fmt.Sprint(*event.Index)
		switch block.typ {
		case "thinking", "redacted_thinking":
			return []StreamPart{StreamReasoningEnd{ID: id}}, nil
		case "text":
			return []StreamPart{StreamTextEnd{ID: id}}, nil
		case "fallback":
			return nil, nil
		case "compaction":
			return []StreamPart{StreamTextEnd{ID: id}}, nil
		case "input_json", "tool_use", "server_tool_use", "mcp_tool_use":
			raw := block.initialInput
			if block.hasInputDelta {
				raw = []byte(block.input.String())
			}
			var parts []StreamPart
			if block.toolsetName != "" && block.typ == "tool_use" {
				var decoded any
				if len(raw) > 0 {
					if err := json.Unmarshal(raw, &decoded); err != nil {
						return nil, &InvalidResponseDataError{Data: string(raw), Message: "Invalid toolset member input JSON."}
					}
					if decoded == nil {
						return nil, &InvalidResponseDataError{Data: nil, Message: "Invalid toolset member input: expected an object."}
					}
				}
				if err := validateToolsetMemberInput(decoded); err != nil {
					return nil, err
				}
				if len(raw) > 0 {
					raw = toToolsetMemberInput(block.memberName, json.RawMessage(raw))
				} else {
					raw = toToolsetMemberInput(block.memberName, nil)
				}
				parts = append(parts, StreamToolInputDelta{ID: id, Delta: InputJSONDelta{PartialJSON: string(raw)}})
			}
			if len(raw) == 0 {
				raw = []byte("{}")
			}
			var object map[string]json.RawMessage
			if json.Unmarshal(raw, &object) != nil || object == nil {
				return nil, fmt.Errorf("tool input for block %d is not a valid JSON object", *event.Index)
			}
			parts = append(parts, StreamToolInputEnd{ID: id})
			if block.typ != "input_json" {
				call := ToolCallContent{Type: streamToolCallType(block.typ), ToolCallID: block.id, ToolName: block.name, Input: append(json.RawMessage(nil), raw...), ProviderExecuted: block.providerExecuted || block.typ != "tool_use", Dynamic: block.dynamic, ProviderMetadata: block.providerMetadata, Caller: block.caller}
				if block.toolsetName != "" && block.typ == "tool_use" {
					call.ToolsetName = block.toolsetName
				}
				parts = append(parts, StreamToolCall{ToolCallContent: call})
			}
			return parts, nil
		case "source", "web_search_result", "web_fetch_result", "tool_result", "mcp_tool_result", "web_fetch_tool_result", "web_search_tool_result", "code_execution_tool_result", "bash_code_execution_tool_result", "text_editor_code_execution_tool_result", "tool_search_tool_result", "advisor_tool_result":
			return nil, nil
		}
	case "message_delta":
		var event struct {
			Delta struct {
				StopReason       string            `json:"stop_reason"`
				SafeguardResults []SafeguardResult `json:"safeguard_results,omitempty"`
			} `json:"delta"`
			Usage                apiUsage              `json:"usage"`
			InputTransformations []InputTransformation `json:"input_transformations,omitempty"`
		}
		if err := json.Unmarshal(data, &event); err != nil {
			return nil, err
		}
		var parts []StreamPart
		// Mirrors upstream 3a6896a: a max_tokens cutoff finalizes open client tool
		// calls with their accumulated (possibly unterminated) input.
		if event.Delta.StopReason == "max_tokens" {
			var indices []int
			for index, block := range s.blocks {
				if block.typ == "tool_use" && !block.providerExecuted && block.toolsetName == "" {
					indices = append(indices, index)
				}
			}
			slices.Sort(indices)
			for _, index := range indices {
				block := s.blocks[index]
				rawInput := json.RawMessage("{}")
				if block.hasInputDelta {
					rawInput = json.RawMessage(block.input.String())
				} else if len(block.initialInput) > 0 {
					rawInput = json.RawMessage(append([]byte(nil), block.initialInput...))
				}
				parts = append(parts,
					StreamToolInputEnd{ID: fmt.Sprint(index)},
					StreamToolCall{ToolCallContent: ToolCallContent{
						Type:             "tool-call",
						ToolCallID:       block.id,
						ToolName:         block.name,
						Input:            rawInput,
						ProviderExecuted: block.providerExecuted,
						Dynamic:          block.dynamic,
						ProviderMetadata: block.providerMetadata,
						Caller:           block.caller,
					}},
				)
				delete(s.blocks, index)
			}
		}
		if len(s.blocks) != 0 {
			return nil, fmt.Errorf("message_delta with active content blocks")
		}
		s.messageDeltaSeen = true
		if event.InputTransformations != nil {
			s.inputTransformations = event.InputTransformations
		}
		if event.Delta.SafeguardResults != nil {
			s.safeguardResults = event.Delta.SafeguardResults
		}
		s.latestUsage = mergeAPIUsage(s.latestUsage, event.Usage)
		converted, err := convertAPIUsage(s.latestUsage)
		if err != nil {
			return nil, err
		}
		s.finish = StreamFinish{FinishReason: FinishReasonFromStopReason(event.Delta.StopReason), Usage: converted}
		return parts, nil
	case "message_stop":
		if len(s.blocks) != 0 {
			return nil, fmt.Errorf("message_stop with active content blocks")
		}
		s.stopped = true
		return s.finishParts(s.finish), nil
	default:
		return nil, fmt.Errorf("unsupported event type %q", eventType)
	}
	return nil, nil
}

func (s *streamParserState) handleContentBlockStart(index int, contentBlock apiContentBlock) ([]StreamPart, error) {
	if _, exists := s.blocks[index]; exists {
		return nil, fmt.Errorf("duplicate content block index %d", index)
	}
	if contentBlock.Type == "tool_use" && contentBlock.ToolsetName != "" {
		if err := validateToolsetMember(contentBlock.ToolsetName, contentBlock.Name, s.tools); err != nil {
			return nil, err
		}
		if isExplicitNullRawInput(contentBlock.Raw) {
			return nil, &InvalidResponseDataError{Data: nil, Message: "Invalid toolset member input: expected an object."}
		}
		if err := validateToolsetMemberInput(contentBlock.Input); err != nil {
			return nil, err
		}
	}
	id := fmt.Sprint(index)
	block := &streamBlockState{typ: contentBlock.Type, id: contentBlock.ID, name: contentBlock.Name, providerExecuted: contentBlock.ProviderExecuted, dynamic: contentBlock.Dynamic, providerMetadata: contentBlock.ProviderMetadata, caller: contentBlock.Caller, toolsetName: contentBlock.ToolsetName, memberName: contentBlock.Name}
	// Only streaming blocks stay tracked in s.blocks; self-contained blocks emit
	// their parts immediately and must not block message_delta/message_stop when
	// a resumed message_start omits their content_block_stop.
	switch contentBlock.Type {
	case "thinking", "redacted_thinking":
		s.blocks[index] = block
		parts := []StreamPart{StreamReasoningStart{ID: id}}
		if contentBlock.Thinking != "" {
			parts = append(parts, StreamReasoningDelta{ID: id, Delta: ThinkingDelta{Thinking: contentBlock.Thinking}})
		}
		return parts, nil
	case "fallback":
		return []StreamPart{StreamRaw{Event: FallbackContent{FromModel: fallbackModel(contentBlock.From), ToModel: fallbackModel(contentBlock.To)}}}, nil
	case "mcp_tool_listing":
		return []StreamPart{StreamRaw{Event: MCPToolListingContent{
			MCPServerName: contentBlock.MCPServerName,
			Tools:         contentBlock.Tools,
			Raw:           contentBlock.Raw,
		}}}, nil
	case "compaction":
		s.blocks[index] = block
		parts := []StreamPart{StreamTextStart{ID: id}}
		if text := compactionBlockText(contentBlock); text != "" {
			parts = append(parts, StreamTextDelta{ID: id, Text: text})
		}
		return parts, nil
	case "input_json", "tool_use", "server_tool_use", "mcp_tool_use":
		s.blocks[index] = block
		if contentBlock.Input != nil {
			block.initialInput = append([]byte(nil), anyToRawJSON(contentBlock.Input)...)
		}
		return []StreamPart{StreamToolInputStart{ID: id, ToolName: block.name, ProviderExecuted: block.providerExecuted || block.typ == "server_tool_use" || block.typ == "mcp_tool_use", Dynamic: block.dynamic}}, nil
	case "source", "web_search_result", "web_fetch_result":
		return []StreamPart{StreamSource{SourceContent: SourceContent{SourceType: contentBlock.Type, ID: contentBlock.ID, URL: contentBlock.URL, Title: contentBlock.Title, MediaType: contentBlock.MediaType, Filename: contentBlock.Filename}, ProviderMetadata: contentBlock.ProviderMetadata}}, nil
	case "tool_result", "mcp_tool_result", "web_fetch_tool_result", "web_search_tool_result", "code_execution_tool_result", "bash_code_execution_tool_result", "text_editor_code_execution_tool_result", "tool_search_tool_result", "advisor_tool_result":
		if isWebSearchResultsBlock(contentBlock) {
			s.hasWebSearchResults = true
		}
		return []StreamPart{StreamToolResult{ToolResultContent: ToolResultContent{Type: contentBlock.Type, ToolCallID: contentBlock.ToolUseID, Result: parseToolResultParts(contentBlock.Content), IsError: contentBlock.IsError, ProviderExecuted: contentBlock.Type != "tool_result" || contentBlock.ProviderExecuted, Dynamic: contentBlock.Dynamic, ToolsetName: contentBlock.ToolsetName, ProviderMetadata: contentBlock.ProviderMetadata}}}, nil
	case "text":
		s.blocks[index] = block
		parts := []StreamPart{StreamTextStart{ID: id}}
		if contentBlock.Text != "" {
			parts = append(parts, StreamTextDelta{ID: id, Text: contentBlock.Text})
		}
		return parts, nil
	default:
		return nil, fmt.Errorf("unsupported content block type %q", contentBlock.Type)
	}
}

func mergeAPIUsage(previous, later apiUsage) apiUsage {
	merged := previous
	if later.InputTokens != nil {
		merged.InputTokens = later.InputTokens
	}
	if later.OutputTokens != nil {
		merged.OutputTokens = later.OutputTokens
	}
	if later.CacheCreationInputTokens != nil {
		merged.CacheCreationInputTokens = later.CacheCreationInputTokens
	}
	if later.CacheReadInputTokens != nil {
		merged.CacheReadInputTokens = later.CacheReadInputTokens
	}
	if later.ServiceTier != nil {
		merged.ServiceTier = later.ServiceTier
	}
	if later.InferenceGeo != nil {
		merged.InferenceGeo = later.InferenceGeo
	}
	if later.CacheCreation != nil {
		merged.CacheCreation = later.CacheCreation
	}
	if later.ServerToolUse != nil {
		merged.ServerToolUse = later.ServerToolUse
	}
	if later.OutputTokensDetails != nil {
		merged.OutputTokensDetails = later.OutputTokensDetails
	}
	if later.Iterations != nil {
		merged.Iterations = later.Iterations
	}
	merged.Raw = make(map[string]json.RawMessage, len(previous.Raw)+len(later.Raw))
	for key, value := range previous.Raw {
		merged.Raw[key] = append([]byte(nil), value...)
	}
	for key, value := range later.Raw {
		merged.Raw[key] = append([]byte(nil), value...)
	}
	// A merged stream has no single original usage object, so Raw is a
	// canonical serialization of the combined fields.
	merged.rawBytes = nil
	return merged
}

func streamToolCallType(apiType string) string {
	switch apiType {
	case "server_tool_use":
		return "server-tool-call"
	case "mcp_tool_use":
		return "mcp-tool-call"
	default:
		return "tool-call"
	}
}

func streamingAPIError(data, raw []byte, truncated bool, metadata streamErrorMetadata) error {
	var event struct {
		Error APIError `json:"error"`
	}
	if err := json.Unmarshal(data, &event); err != nil {
		return localStreamError("decode error event", raw, truncated, err, metadata)
	}
	if event.Error.Type == "" || event.Error.Message == "" {
		return localStreamError("invalid error event payload", raw, truncated, nil, metadata)
	}
	status, known := anthropicErrorTypeStatus(event.Error.Type)
	return &APICallError{Status: status, SyntheticStatus: known, Type: event.Error.Type, Message: event.Error.Message, Retryable: known && (status == http.StatusTooManyRequests || status >= 500), Headers: cloneHeader(metadata.headers), RequestID: metadata.requestID, Body: append([]byte(nil), raw...), Truncated: truncated}
}

func anthropicErrorTypeStatus(errorType string) (int, bool) {
	switch errorType {
	case "invalid_request_error":
		return http.StatusBadRequest, true
	case "authentication_error":
		return http.StatusUnauthorized, true
	case "permission_error":
		return http.StatusForbidden, true
	case "not_found_error":
		return http.StatusNotFound, true
	case "request_too_large":
		return http.StatusRequestEntityTooLarge, true
	case "rate_limit_error":
		return http.StatusTooManyRequests, true
	case "api_error":
		return http.StatusInternalServerError, true
	case "overloaded_error":
		return 529, true
	default:
		return 0, false
	}
}

func localStreamError(message string, raw []byte, truncated bool, cause error, metadata streamErrorMetadata) *APICallError {
	return &APICallError{Message: message, Headers: cloneHeader(metadata.headers), RequestID: metadata.requestID, Body: append([]byte(nil), raw...), Truncated: truncated, Cause: cause}
}
