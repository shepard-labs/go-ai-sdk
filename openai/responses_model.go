package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

// openaiResponsesModel implements the OpenAI Responses API.
type openaiResponsesModel struct {
	provider *openaiProvider
	modelID  string
	// store is a legacy read-only fallback for tests that call
	// runResponsesStream directly with a nil opts.Store. Production code
	// never writes this field: DoStream passes opts.Store per call and
	// runResponsesStream stores it on responsesStreamState, keeping
	// concurrent DoStream calls race-free.
	store *bool
}

func newResponsesModel(p *openaiProvider, modelID string) ResponsesModel {
	return &openaiResponsesModel{provider: p, modelID: modelID}
}

func (m *openaiResponsesModel) ModelID() string                          { return m.modelID }
func (m *openaiResponsesModel) Provider() string                         { return "openai.responses" }
func (m *openaiResponsesModel) SupportURLs() map[string][]*regexp.Regexp { return nil }

// DoGenerate performs a non-streaming Responses call.
func (m *openaiResponsesModel) DoGenerate(ctx context.Context, opts ResponsesGenerateOptions) (*ResponsesGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	body, warnings, err := m.buildResponsesRequest(opts)
	if err != nil {
		return nil, err
	}
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointResponses, encoded, opts.Headers)
	if err != nil {
		return nil, err
	}
	result, err := m.parseResponsesResponse(resp.Body, encoded)
	if err != nil {
		return nil, err
	}
	result.Response.Headers = resp.Headers.Clone()
	result.Warnings = append(warnings, result.Warnings...)
	return result, nil
}

// DoStream performs a streaming Responses call.
func (m *openaiResponsesModel) DoStream(ctx context.Context, opts ResponsesStreamOptions) (*ResponsesStreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	body, warnings, err := m.buildResponsesRequest(opts.ResponsesGenerateOptions)
	if err != nil {
		return nil, err
	}
	body["stream"] = true
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	reqBody := append([]byte(nil), encoded...)
	resp, err := m.provider.executeStream(ctx, endpointResponses, encoded, opts.Headers)
	if err != nil {
		return nil, err
	}
	parts := make(chan StreamPart)
	sresp := &StreamResponse{Headers: resp.Headers.Clone()}
	result := &ResponsesStreamResult{Stream: parts, Parts: parts, Request: RequestMetadata{Body: reqBody}, Response: sresp}
	go m.runResponsesStream(ctx, resp, parts, sresp, warnings, opts)
	return result, nil
}

// CompactionTrigger requests terminal compaction for a Responses call.
// Pass it via ProviderOptions["openai"]["compactionTrigger"]. When set,
// the request appends a terminal compaction_trigger input item (across
// both generate and stream paths).
type CompactionTrigger struct {
	Instructions string
}

// normalizeCompactionTrigger coerces a provider-options compactionTrigger
// value into its wire item form. Upstream accepts a boolean only
// (openai-responses-language-model.ts:390): true appends a bare
// {type:"compaction_trigger"} item, false sends nothing. Struct, string,
// and map forms are accepted leniently but always emit the bare item —
// upstream never sends instructions — with an unsupported warning when
// instructions were supplied.
func normalizeCompactionTrigger(v any) (map[string]any, []Warning, bool) {
	item := map[string]any{"type": "compaction_trigger"}
	instructionsWarning := []Warning{{
		Type:    "unsupported",
		Feature: "compactionTrigger",
		Message: "compaction_trigger instructions are not supported; sending a bare compaction_trigger item",
	}}
	switch t := v.(type) {
	case bool:
		if !t {
			return nil, nil, false
		}
		return item, nil, true
	case CompactionTrigger:
		if t.Instructions != "" {
			return item, instructionsWarning, true
		}
		return item, nil, true
	case *CompactionTrigger:
		if t == nil {
			return nil, nil, false
		}
		if t.Instructions != "" {
			return item, instructionsWarning, true
		}
		return item, nil, true
	case string:
		if t != "" {
			return item, instructionsWarning, true
		}
		return item, nil, true
	case map[string]any:
		if ins, ok := t["instructions"].(string); ok && ins != "" {
			return item, instructionsWarning, true
		}
		return item, nil, true
	}
	return nil, nil, false
}

// responsesWarning constructs a Warning with both Details and Message set to
// details so callers inspecting either field see the explanation.
func responsesWarning(typ, feature, details string) Warning {
	return Warning{Type: typ, Feature: feature, Details: details, Message: details}
}

// buildResponsesRequest assembles the OpenAI Responses API request body.
func (m *openaiResponsesModel) buildResponsesRequest(opts ResponsesGenerateOptions) (map[string]any, []Warning, error) {
	caps := ModelCapabilitiesForID(m.modelID)
	chatOptions, deprecatedWarnings := mergeResponsesOpenAIOptions(opts.ProviderOptions)
	warnings := append([]Warning(nil), deprecatedWarnings...)
	body := map[string]any{"model": m.modelID}
	isReasoning := caps.IsReasoningModel || (opts.ForceReasoning != nil && *opts.ForceReasoning)

	// Instructions (system messages are converted as input items by
	// convertResponsesInput according to systemMessageMode).
	if opts.Instructions != "" {
		body["instructions"] = opts.Instructions
	}

	// Conversation / previous response.
	if opts.Conversation != nil && opts.PreviousResponseID != nil {
		warnings = append(warnings, Warning{Type: "other", Message: "Conversation and PreviousResponseID are mutually exclusive; using PreviousResponseID"})
		body["previous_response_id"] = *opts.PreviousResponseID
	} else if opts.PreviousResponseID != nil {
		body["previous_response_id"] = *opts.PreviousResponseID
	} else if opts.Conversation != nil {
		body["conversation"] = *opts.Conversation
	}
	if opts.Store != nil {
		body["store"] = *opts.Store
	} else {
		body["store"] = true
	}

	// Non-reasoning sampling parameters that are never stripped by effort.
	if opts.Seed != nil {
		body["seed"] = *opts.Seed
	}
	if opts.MaxOutputTokens != nil {
		body["max_output_tokens"] = *opts.MaxOutputTokens
	}
	if len(opts.StopSequences) > 0 {
		body["stop"] = append([]string(nil), opts.StopSequences...)
	}

	// Reasoning.
	resolvedEffort, hasResolvedEffort, effortWarnings := resolveResponsesEffort(chatOptions, opts.Reasoning, caps.SupportedReasoningEfforts)
	warnings = append(warnings, effortWarnings...)
	reasoning := map[string]any{}
	if hasResolvedEffort {
		reasoning["effort"] = resolvedEffort
	}
	if opts.Reasoning != nil && opts.Reasoning.Summary != nil {
		reasoning["summary"] = *opts.Reasoning.Summary
	}
	// reasoningMode and reasoningContext are genuine upstream options
	// (openai-responses-language-model-options.ts:269,276), forwarded as
	// reasoning.mode / reasoning.context
	// (openai-responses-language-model.ts:519,525).
	if v, ok := chatOptions["reasoningMode"].(string); ok && v != "" {
		reasoning["mode"] = v
	}
	if v, ok := chatOptions["reasoningContext"].(string); ok && v != "" {
		reasoning["context"] = v
	}
	if v, ok := chatOptions["reasoningSummary"].(string); ok && v != "" {
		reasoning["summary"] = v
	}
	if len(reasoning) > 0 && isReasoning {
		// Default the summary when reasoning is enabled but the caller
		// set no explicit summary (and reasoning is not disabled).
		if _, ok := reasoning["summary"]; !ok && resolvedEffort != "none" {
			reasoning["summary"] = "detailed"
		}
		body["reasoning"] = reasoning
	}

	// Text format.
	strictJSON := true
	if v, ok := chatOptions["strictJsonSchema"].(bool); ok {
		strictJSON = v
	}
	textCfg := map[string]any{}
	if v, ok := chatOptions["textFormat"]; ok && v != nil {
		format, formatWarnings, err := normalizeResponsesTextFormat(v)
		warnings = append(warnings, formatWarnings...)
		if err != nil {
			return nil, warnings, err
		}
		if format == nil {
			return nil, warnings, InvalidPromptError{Message: "invalid textFormat provider option"}
		}
		textCfg["format"] = format
	} else if opts.StructuredOutput != nil {
		format, formatWarnings, err := buildResponsesStructuredFormat(opts.StructuredOutput, strictJSON)
		warnings = append(warnings, formatWarnings...)
		if err != nil {
			return nil, warnings, err
		}
		textCfg["format"] = format
	} else if opts.ResponseFormat != nil && opts.ResponseFormat.Type == "json" {
		format, formatWarnings, err := buildResponsesJSONFormat(opts.ResponseFormat, strictJSON)
		warnings = append(warnings, formatWarnings...)
		if err != nil {
			return nil, warnings, err
		}
		textCfg["format"] = format
	}
	if v, ok := chatOptions["textVerbosity"].(string); ok && v != "" {
		textCfg["verbosity"] = v
	}
	if len(textCfg) > 0 {
		body["text"] = textCfg
	}

	// Service tier.
	if v, ok := chatOptions["serviceTier"].(string); ok && v != "" {
		if v == "flex" && !caps.SupportsFlexProcessing {
			warnings = append(warnings, Warning{Type: "other", Message: "service_tier \"flex\" is not supported on this model"})
		} else if (v == "priority" || v == "fast" || v == "ultrafast") && !caps.SupportsPriorityProcessing {
			// ultrafast is access-controlled (upstream narrows availability
			// to gpt-5.6-sol); gate on the priority capability as the
			// closest local proxy.
			warnings = append(warnings, Warning{Type: "other", Message: "service_tier \"" + v + "\" is not supported on this model"})
		} else {
			body["service_tier"] = v
		}
	}
	if v, ok := chatOptions["metadata"]; ok {
		body["metadata"] = v
	}
	if v, ok := chatOptions["user"].(string); ok && v != "" {
		body["user"] = v
	}
	if v, ok := chatOptions["promptCacheKey"].(string); ok && v != "" {
		body["prompt_cache_key"] = v
	}
	if v, ok := chatOptions["promptCacheOptions"]; ok && v != nil {
		if pco := normalizeResponsesPromptCacheOptions(v); pco != nil {
			body["prompt_cache_options"] = pco
		}
	}
	if v, ok := chatOptions["promptCacheRetention"].(string); ok && v != "" {
		body["prompt_cache_retention"] = v
	}
	if v, ok := chatOptions["safetyIdentifier"].(string); ok && v != "" {
		body["safety_identifier"] = v
	}
	if v, ok := chatOptions["truncation"].(string); ok && v != "" {
		body["truncation"] = v
	}
	if v, ok := chatOptions["maxToolCalls"]; ok {
		body["max_tool_calls"] = v
	}
	if v, ok := chatOptions["parallelToolCalls"]; ok {
		body["parallel_tool_calls"] = v
	}
	if v, ok := chatOptions["topLogprobs"]; ok {
		body["top_logprobs"] = v
	}
	// Responses API uses top_logprobs (plus include message.output_text.logprobs),
	// never a boolean "logprobs" field.
	if v, ok := chatOptions["logprobs"]; ok && v != nil {
		if _, hasTop := body["top_logprobs"]; !hasTop {
			switch lv := v.(type) {
			case bool:
				if lv {
					body["top_logprobs"] = 20
				}
			case int:
				body["top_logprobs"] = lv
			case int64:
				body["top_logprobs"] = int(lv)
			case float64:
				body["top_logprobs"] = int(lv)
			}
		}
	}
	if v, ok := chatOptions["contextManagement"]; ok {
		body["context_management"] = normalizeResponsesContextManagement(v)
	}
	if v, ok := chatOptions["include"]; ok {
		body["include"] = v
	}

	// Models without prompt_cache_retention support replace it with promptCacheOptions.
	if !caps.SupportsPromptCacheRetention {
		if _, has := body["prompt_cache_retention"]; has {
			delete(body, "prompt_cache_retention")
			warnings = append(warnings, responsesWarning("unsupported", "promptCacheRetention",
				"promptCacheRetention is not supported by GPT-6 and later models; use promptCacheOptions instead"))
		}
	}

	// Build input items from messages.
	input, inputWarnings, err := m.convertResponsesInput(opts.Messages, chatOptions, body, opts.Tools, opts.Store)
	if err != nil {
		return nil, warnings, err
	}
	warnings = append(warnings, inputWarnings...)

	// Post-processing: if store=false, drop any reasoning items that lack
	// encrypted_content (they can't be round-tripped without storage).
	if opts.Store != nil && !*opts.Store {
		filtered, dropped := dropUnencryptedReasoning(input)
		if dropped {
			warnings = append(warnings, Warning{
				Type:    "other",
				Message: "Reasoning items without encrypted_content were dropped because store=false.",
			})
		}
		input = filtered
	}

	// Reject configuration updates whose effort value is unsupported by the
	// selected model (message-level updates throw upstream).
	for _, raw := range input {
		item, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if t, _ := item["type"].(string); t != "configuration_update" {
			continue
		}
		effort := ""
		if rm, ok := item["reasoning"].(map[string]any); ok {
			effort, _ = rm["effort"].(string)
		}
		if effort != "" {
			if reason := responsesUpdateEffortUnsupportedReason(m.modelID, effort, caps.SupportedReasoningEfforts); reason != "" {
				return nil, warnings, UnsupportedFunctionalityError{Functionality: "Message-level reasoningEffortUpdate"}
			}
		}
	}

	// Request-level reasoningEffortUpdate prepends a configuration_update item
	// unless unsupported (warn + omit) or already first with the same effort.
	if rawUpdate, ok := chatOptions["reasoningEffortUpdate"]; ok && rawUpdate != nil {
		effort, isString := rawUpdate.(string)
		unsupportedReason := responsesConfigUpdateUnsupportedReason(caps, chatOptions)
		if unsupportedReason == "" {
			if !isString || effort == "" || !isResponsesReasoningEffortUpdateValue(effort) {
				unsupportedReason = "Unsupported reasoningEffortUpdate value: must be one of none, low, medium, high, xhigh, max"
			} else {
				unsupportedReason = responsesUpdateEffortUnsupportedReason(m.modelID, effort, caps.SupportedReasoningEfforts)
			}
		}
		if unsupportedReason != "" {
			warnings = append(warnings, responsesWarning("unsupported", "reasoningEffortUpdate", unsupportedReason))
		} else {
			alreadyFirst := false
			if len(input) > 0 {
				if first, ok := input[0].(map[string]any); ok {
					if ft, _ := first["type"].(string); ft == "configuration_update" {
						if rm, ok := first["reasoning"].(map[string]any); ok {
							if fe, ok := rm["effort"].(string); ok && fe == effort {
								alreadyFirst = true
							}
						}
					}
				}
			}
			if !alreadyFirst {
				updateItem := map[string]any{
					"type":      "configuration_update",
					"reasoning": map[string]any{"effort": effort},
				}
				input = append([]any{updateItem}, input...)
			}
		}
	}

	// Adjacent configuration updates are rejected by OpenAI.
	for i := 1; i < len(input); i++ {
		prev, prevOK := input[i-1].(map[string]any)
		cur, curOK := input[i].(map[string]any)
		if prevOK && curOK {
			pt, _ := prev["type"].(string)
			ct, _ := cur["type"].(string)
			if pt == "configuration_update" && ct == "configuration_update" {
				return nil, warnings, UnsupportedFunctionalityError{Functionality: "Adjacent configuration updates"}
			}
		}
	}

	// A compaction trigger is always terminal: it applies after
	// store=false filtering so it is the last input item.
	if v, ok := chatOptions["compactionTrigger"]; ok {
		trigger, triggerWarnings, ok := normalizeCompactionTrigger(v)
		warnings = append(warnings, triggerWarnings...)
		if ok {
			input = append(input, trigger)
		}
	}

	body["input"] = input

	// Tools (keep ProviderOptions for deferLoading / async / namespace options).
	toolsIn := opts.Tools
	toolsPayload, toolWarnings, err := m.convertResponsesTools(toolsIn)
	if err != nil {
		return nil, warnings, err
	}
	warnings = append(warnings, toolWarnings...)
	if len(toolsPayload) > 0 {
		body["tools"] = toolsPayload
	}

	// Auto-add SDK include values based on the request context (after tools
	// are known so we can check for web_search and code_interpreter).
	autoInclude := buildAutoInclude(chatOptions, toolsIn, opts.Store, isReasoning)
	if m.provider != nil && m.provider.supportsWebSearchSourcesInclude != nil && !*m.provider.supportsWebSearchSourcesInclude {
		filtered := make([]string, 0, len(autoInclude))
		for _, inc := range autoInclude {
			if inc != "web_search_call.action.sources" {
				filtered = append(filtered, inc)
			}
		}
		autoInclude = filtered
	}
	if len(autoInclude) > 0 {
		existing, _ := responsesStringSlice(body["include"])
		body["include"] = mergeIncludes(existing, autoInclude)
	}

	// Effective reasoning effort after applying positioned configuration updates.
	effectiveEffort := ""
	if hasResolvedEffort {
		effectiveEffort = resolvedEffort
	}
	for _, raw := range input {
		item, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if t, _ := item["type"].(string); t != "configuration_update" {
			continue
		}
		if rm, ok := item["reasoning"].(map[string]any); ok {
			if e, ok := rm["effort"].(string); ok && e != "" {
				effectiveEffort = e
			}
		}
	}

	allowNonReasoningSampling := effectiveEffort == "none" && caps.SupportsNonReasoningParameters
	keepSampling := !isReasoning || allowNonReasoningSampling
	if keepSampling {
		if opts.Temperature != nil {
			body["temperature"] = *opts.Temperature
		}
		if opts.TopP != nil {
			body["top_p"] = *opts.TopP
		}
	} else {
		if opts.Temperature != nil {
			warnings = append(warnings, responsesWarning("unsupported", "temperature", "temperature is not supported for reasoning models"))
		}
		if opts.TopP != nil {
			warnings = append(warnings, responsesWarning("unsupported", "topP", "topP is not supported for reasoning models"))
		}
	}

	if isReasoning && !allowNonReasoningSampling && caps.LogprobsRequireNonReasoning {
		removedLogprobs := false
		if _, has := body["top_logprobs"]; has {
			delete(body, "top_logprobs")
			removedLogprobs = true
		}
		if _, has := body["logprobs"]; has {
			delete(body, "logprobs")
			removedLogprobs = true
		}
		if incRaw, has := body["include"]; has {
			if incList, ok := responsesStringSlice(incRaw); ok {
				filtered := make([]string, 0, len(incList))
				for _, s := range incList {
					if s == "message.output_text.logprobs" {
						removedLogprobs = true
						continue
					}
					filtered = append(filtered, s)
				}
				if len(filtered) == 0 {
					delete(body, "include")
				} else {
					body["include"] = filtered
				}
			}
		}
		if removedLogprobs {
			warnings = append(warnings, responsesWarning("unsupported", "logprobs", "logprobs is not supported for reasoning models"))
		}
	}

	if opts.ToolChoice != nil {
		choice, err := m.convertResponsesToolChoice(*opts.ToolChoice, toolsIn)
		if err != nil {
			return nil, warnings, err
		}
		if choice != nil {
			body["tool_choice"] = choice
		}
	}
	return body, warnings, nil
}

// mergeResponsesOpenAIOptions merges the openai / openai-compatible /
// openaiCompatible provider option bags into a single map.
func mergeResponsesOpenAIOptions(opts ProviderOptions) (map[string]any, []Warning) {
	return mergeChatOpenAIOptions(opts)
}

func buildResponsesStructuredFormat(s *StructuredOutput, strict bool) (map[string]any, []Warning, error) {
	name := s.Name
	if name == "" {
		name = "response"
	}
	var normalizedSchema any = s.Schema
	var warnings []Warning
	if s.Schema != nil {
		schema, ws, err := normalizeOpenAIJSONSchema(s.Schema)
		warnings = append(warnings, ws...)
		if err != nil {
			return nil, warnings, err
		}
		normalizedSchema = schema
	}
	format := map[string]any{
		"type":   "json_schema",
		"strict": strict,
		"name":   name,
		"schema": normalizedSchema,
	}
	if s.Description != "" {
		format["description"] = s.Description
	}
	return format, warnings, nil
}

func buildResponsesJSONFormat(r *ResponseFormat, strict bool) (map[string]any, []Warning, error) {
	if r.Schema == nil {
		return map[string]any{"type": "json_object"}, nil, nil
	}
	name := r.Name
	if name == "" {
		name = "response"
	}
	normalizedSchema, warnings, err := normalizeOpenAIJSONSchema(r.Schema)
	if err != nil {
		return nil, warnings, err
	}
	format := map[string]any{
		"type":   "json_schema",
		"strict": strict,
		"name":   name,
		"schema": normalizedSchema,
	}
	if r.Description != "" {
		format["description"] = r.Description
	}
	return format, warnings, nil
}

// canonicalResponsesProviderToolKind maps an openai.<kind> suffix (snake_case
// or camelCase alias) to its canonical snake_case kind.
func canonicalResponsesProviderToolKind(kind string) string {
	switch kind {
	case "web_search", "webSearch":
		return "web_search"
	case "web_search_preview", "webSearchPreview":
		return "web_search_preview"
	case "code_interpreter", "codeInterpreter":
		return "code_interpreter"
	case "file_search", "fileSearch":
		return "file_search"
	case "image_generation", "imageGeneration":
		return "image_generation"
	case "local_shell", "localShell":
		return "local_shell"
	case "apply_patch", "applyPatch":
		return "apply_patch"
	case "tool_search", "toolSearch":
		return "tool_search"
	default:
		return kind
	}
}

// responsesProviderToolKind extracts the canonical snake_case kind of an
// openai.<kind> provider tool.
func responsesProviderToolKind(t Tool) (string, bool) {
	if t.Type != "provider" || !strings.HasPrefix(t.ID, "openai.") {
		return "", false
	}
	kind := strings.TrimPrefix(t.ID, "openai.")
	if kind == "" {
		return "", false
	}
	return canonicalResponsesProviderToolKind(kind), true
}

func hasResponsesProviderTool(tools []Tool, canonicalKind string) bool {
	for _, t := range tools {
		if kind, ok := responsesProviderToolKind(t); ok && kind == canonicalKind {
			return true
		}
	}
	return false
}

func (m *openaiResponsesModel) convertResponsesToolChoice(choice ToolChoice, tools []Tool) (any, error) {
	switch choice.Type {
	case "auto", "none", "required":
		return choice.Type, nil
	case "tool":
		// Prefer an exact tool Name match.
		for _, t := range tools {
			if t.Name == "" || t.Name != choice.ToolName {
				continue
			}
			if kind, ok := responsesProviderToolKind(t); ok {
				return responsesProviderToolChoiceShape(kind, t, choice.ToolName), nil
			}
			if t.Type == "function" {
				return map[string]any{"type": "function", "name": t.Name}, nil
			}
		}
		// Then match provider tools by ID-derived canonical kind (or raw suffix).
		for _, t := range tools {
			kind, ok := responsesProviderToolKind(t)
			if !ok {
				continue
			}
			rawKind := strings.TrimPrefix(t.ID, "openai.")
			if choice.ToolName == kind || choice.ToolName == rawKind {
				return responsesProviderToolChoiceShape(kind, t, choice.ToolName), nil
			}
		}
		return map[string]any{"type": "function", "name": choice.ToolName}, nil
	}
	return nil, nil
}

func responsesProviderToolChoiceShape(kind string, t Tool, fallbackName string) map[string]any {
	switch kind {
	case "custom":
		name := ""
		if args, err := coerceProviderArgs(t.Args); err == nil {
			name, _ = args["name"].(string)
		}
		if name == "" {
			name = t.Name
		}
		if name == "" {
			name = fallbackName
		}
		return map[string]any{"type": "custom", "name": name}
	case "web_search", "web_search_preview", "code_interpreter", "file_search",
		"image_generation", "shell", "local_shell", "apply_patch", "computer",
		"programmatic_tool_calling", "tool_search", "mcp":
		return map[string]any{"type": kind}
	default:
		return map[string]any{"type": "function", "name": fallbackName}
	}
}

// parseResponsesResponse turns an OpenAI Responses API response body into
// a ResponsesGenerateResult.
func (m *openaiResponsesModel) parseResponsesResponse(body, requestBody []byte) (*ResponsesGenerateResult, error) {
	var raw map[string]any
	if err := jsonUnmarshalStrict(body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse response: " + err.Error()}
	}
	result := &ResponsesGenerateResult{
		Request:  RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{Body: body, ModelID: m.modelID},
	}
	if errRaw, hasErr := raw["error"]; hasErr && errRaw != nil {
		apiErr := &APICallError{Status: 400, Body: body, Message: "response failed"}
		if em, ok := errRaw.(map[string]any); ok {
			if s, ok := em["message"].(string); ok && s != "" {
				apiErr.Message = s
			}
			apiErr.Type, _ = em["type"].(string)
			apiErr.Code = em["code"]
			apiErr.Param = em["param"]
			if st, ok := openAIErrorTypeStatusCode(apiErr.Type); ok && st != 0 {
				apiErr.Status = st
			}
		} else if s := stringifyJSONValue(errRaw); s != "" {
			apiErr.Message = s
		}
		return nil, apiErr
	}
	if id, ok := raw["id"].(string); ok {
		result.Response.ID = id
	}
	if model, ok := raw["model"].(string); ok && model != "" {
		result.Response.ModelID = model
	}
	now := time.Now()
	result.Response.Timestamp = &now
	if v, ok := raw["created_at"].(float64); ok {
		ts := time.Unix(int64(v), 0)
		result.Response.Timestamp = &ts
	}
	if usage, ok := raw["usage"].(map[string]any); ok {
		result.Usage = parseResponsesUsage(usage)
	}
	outputs, ok := raw["output"].([]any)
	if !ok || len(outputs) == 0 {
		var detail map[string]any
		if status, ok := raw["status"].(string); ok && status != "" {
			detail = map[string]any{"status": status}
		}
		if inc, ok := raw["incomplete_details"].(map[string]any); ok && len(inc) > 0 {
			if detail == nil {
				detail = map[string]any{}
			}
			detail["incomplete_details"] = inc
		}
		msg := "response has no output content"
		if len(detail) > 0 {
			if b, err := json.Marshal(detail); err == nil {
				msg += " (" + string(b) + ")"
			}
		}
		return nil, InvalidResponseDataError{Message: msg, Data: detail}
	}
	outputs = expandParallelWrapperOutputs(outputs)
	hasToolCall := false
	hasRefusal := false
	for _, o := range outputs {
		item, ok := o.(map[string]any)
		if !ok {
			continue
		}
		if responsesItemIsClientToolCall(item) {
			hasToolCall = true
		}
		if t, _ := item["type"].(string); t == "message" {
			if contentList, ok := item["content"].([]any); ok {
				for _, c := range contentList {
					if cp, ok := c.(map[string]any); ok {
						if ct, _ := cp["type"].(string); ct == "refusal" {
							hasRefusal = true
						}
					}
				}
			}
		}
	}

	// Structured output text is populated only when structured/JSON output was
	// requested and a phase == "final_answer" message exists.
	if responsesRequestWantsStructuredOutput(requestBody) {
		for _, o := range outputs {
			item, ok := o.(map[string]any)
			if !ok {
				continue
			}
			if t, _ := item["type"].(string); t != "message" {
				continue
			}
			if phase, _ := item["phase"].(string); phase != "final_answer" {
				continue
			}
			var msgText strings.Builder
			if contentList, ok := item["content"].([]any); ok {
				for _, c := range contentList {
					cp, ok := c.(map[string]any)
					if !ok {
						continue
					}
					switch ct, _ := cp["type"].(string); ct {
					case "output_text":
						text, _ := cp["text"].(string)
						msgText.WriteString(text)
					case "refusal":
						refusal, _ := cp["refusal"].(string)
						msgText.WriteString(refusal)
					}
				}
			}
			result.StructuredOutputText = msgText.String()
		}
	}

	incompleteReason := ""
	if inc, ok := raw["incomplete_details"].(map[string]any); ok {
		incompleteReason, _ = inc["reason"].(string)
	}
	result.FinishReason = mapResponsesIncompleteDetailsFinishReason(incompleteReason, hasToolCall, hasRefusal)
	// Spec-mandated response-level provider metadata.
	if result.ProviderMetadata == nil {
		result.ProviderMetadata = ProviderMetadata{}
	}
	openaiPM := map[string]any{}
	if id, ok := raw["id"].(string); ok {
		openaiPM["responseId"] = id
	}
	if st, ok := raw["service_tier"].(string); ok && st != "" {
		openaiPM["serviceTier"] = st
	}
	if it, ok := raw["input_transformations"]; ok && it != nil {
		openaiPM["inputTransformations"] = it
	}
	if pcd, ok := raw["prompt_cache_diagnostics"]; ok && pcd != nil {
		openaiPM["promptCacheDiagnostics"] = pcd
	}
	if len(openaiPM) > 0 {
		result.ProviderMetadata["openai"] = openaiPM
	}
	content, pm, warns := m.parseResponsesOutputs(outputs)
	result.Content = append(result.Content, content...)
	result.Warnings = append(result.Warnings, warns...)
	for k, v := range pm {
		result.ProviderMetadata[k] = v
	}
	return result, nil
}

func responsesRequestWantsStructuredOutput(requestBody []byte) bool {
	if len(requestBody) == 0 {
		return false
	}
	var body map[string]any
	if err := json.Unmarshal(requestBody, &body); err != nil || body == nil {
		return false
	}
	text, _ := body["text"].(map[string]any)
	format, _ := text["format"].(map[string]any)
	typ, _ := format["type"].(string)
	return typ == "json_schema" || typ == "json_object"
}

func responsesUsageInt(v any) (int, bool) {
	switch n := v.(type) {
	case float64:
		return int(n), true
	case int:
		return n, true
	case int64:
		return int(n), true
	}
	return 0, false
}

func parseResponsesUsage(usage map[string]any) Usage {
	if usage == nil {
		return Usage{}
	}
	u := Usage{Raw: mustJSON(usage)}
	inputTotal, hasInputTotal := responsesUsageInt(usage["input_tokens"])
	if hasInputTotal {
		u.InputTokens.Total = &inputTotal
	}
	if v, ok := responsesUsageInt(usage["output_tokens"]); ok {
		u.OutputTokens.Total = &v
	}
	if v, ok := responsesUsageInt(usage["total_tokens"]); ok {
		if u.InputTokens.Total == nil {
			u.InputTokens.Total = &v
		}
	}
	reasoningTokens := 0
	if details, ok := usage["output_tokens_details"].(map[string]any); ok {
		if r, ok := responsesUsageInt(details["reasoning_tokens"]); ok {
			reasoningTokens = r
			u.OutputTokens.Reasoning = &r
		}
	}
	if u.OutputTokens.Total != nil {
		textTokens := *u.OutputTokens.Total - reasoningTokens
		u.OutputTokens.Text = &textTokens
	}
	cachedTokens := 0
	cacheWriteTokens := 0
	if details, ok := usage["input_tokens_details"].(map[string]any); ok {
		if c, ok := responsesUsageInt(details["cached_tokens"]); ok {
			cachedTokens = c
		}
		if cw, ok := responsesUsageInt(details["cache_write_tokens"]); ok {
			cacheWriteTokens = cw
			u.InputTokens.CacheWrite = &cw
		}
	}
	u.InputTokens.CacheRead = &cachedTokens
	if hasInputTotal {
		noCache := inputTotal - cachedTokens - cacheWriteTokens
		u.InputTokens.NoCache = &noCache
	}
	return u
}

func mapResponsesIncompleteDetailsFinishReason(reason string, hasToolCall, hasRefusal bool) FinishReason {
	switch reason {
	case "max_output_tokens":
		return FinishReason{Unified: "length", Raw: reason}
	case "content_filter":
		return FinishReason{Unified: "content-filter", Raw: reason}
	case "":
		if hasToolCall {
			return FinishReason{Unified: "tool-calls", Raw: reason}
		}
		if hasRefusal {
			return FinishReason{Unified: "content-filter", Raw: reason}
		}
		return FinishReason{Unified: "stop", Raw: reason}
	default:
		if hasToolCall {
			return FinishReason{Unified: "tool-calls", Raw: reason}
		}
		return FinishReason{Unified: "other", Raw: reason}
	}
}

// mapResponseToolCaller converts a wire `caller` value
// ({type:"direct"} or {type:"program",caller_id}) into SDK shape
// ({type:"direct"} or {type:"program",callerId}). It returns nil when
// the value carries no recognized caller.
func mapResponseToolCaller(v any) map[string]any {
	m, ok := v.(map[string]any)
	if !ok {
		return nil
	}
	t, _ := m["type"].(string)
	switch t {
	case "direct":
		return map[string]any{"type": "direct"}
	case "program":
		id, _ := m["caller_id"].(string)
		if id == "" {
			id, _ = m["callerId"].(string)
		}
		if id == "" {
			return nil
		}
		return map[string]any{"type": "program", "callerId": id}
	}
	return nil
}

// wireResponseToolCaller converts an SDK-shape caller value back to its
// wire form ({type:"program",caller_id}).
func wireResponseToolCaller(v any) map[string]any {
	m, ok := v.(map[string]any)
	if !ok {
		return nil
	}
	t, _ := m["type"].(string)
	switch t {
	case "direct":
		return map[string]any{"type": "direct"}
	case "program":
		id, _ := m["callerId"].(string)
		if id == "" {
			id, _ = m["caller_id"].(string)
		}
		if id == "" {
			return nil
		}
		return map[string]any{"type": "program", "caller_id": id}
	}
	return nil
}

// responseToolCaller extracts the SDK-shape caller from a tool call or
// result part, checking ProviderOptions["openai"]["caller"] first and
// then ProviderMetadata["openai"]["caller"].
func responseToolCaller(provOpts, provMeta ProviderMetadata) map[string]any {
	if openaiOpts, ok := provOpts["openai"].(map[string]any); ok {
		if caller := wireResponseToolCaller(openaiOpts["caller"]); caller != nil {
			return caller
		}
	}
	if openaiMeta, ok := provMeta["openai"].(map[string]any); ok {
		if caller := wireResponseToolCaller(openaiMeta["caller"]); caller != nil {
			return caller
		}
	}
	return nil
}

// mapComputerCallInput converts a wire computer_call item into the SDK
// input shape ({actions, pendingSafetyChecks, status}).
func mapComputerCallInput(item map[string]any) map[string]any {
	var actions []any
	if list, ok := item["actions"].([]any); ok {
		for _, a := range list {
			if am, ok := a.(map[string]any); ok {
				actions = append(actions, mapComputerAction(am))
			}
		}
	} else if single, ok := item["action"].(map[string]any); ok {
		actions = []any{mapComputerAction(single)}
	}
	if actions == nil {
		actions = []any{}
	}
	var checks []any
	if list, ok := item["pending_safety_checks"].([]any); ok {
		for _, c := range list {
			if cm, ok := c.(map[string]any); ok {
				check := map[string]any{}
				if id, ok := cm["id"].(string); ok {
					check["id"] = id
				}
				if code, ok := cm["code"].(string); ok && code != "" {
					check["code"] = code
				}
				if msg, ok := cm["message"].(string); ok && msg != "" {
					check["message"] = msg
				}
				checks = append(checks, check)
			}
		}
	}
	if checks == nil {
		checks = []any{}
	}
	status, _ := item["status"].(string)
	return map[string]any{"actions": actions, "pendingSafetyChecks": checks, "status": status}
}

// mapComputerAction converts a single wire computer action into SDK
// shape (scroll_x/scroll_y become scrollX/scrollY).
func mapComputerAction(a map[string]any) map[string]any {
	out := make(map[string]any, len(a))
	for k, v := range a {
		out[k] = v
	}
	if out["type"] == "scroll" {
		if v, ok := out["scroll_x"]; ok {
			out["scrollX"] = v
			delete(out, "scroll_x")
		}
		if v, ok := out["scroll_y"]; ok {
			out["scrollY"] = v
			delete(out, "scroll_y")
		}
	}
	return out
}

// wireComputerAction converts an SDK-shape computer action back to its
// wire form (scrollX/scrollY become scroll_x/scroll_y).
func wireComputerAction(a map[string]any) map[string]any {
	out := make(map[string]any, len(a))
	for k, v := range a {
		out[k] = v
	}
	if out["type"] == "scroll" {
		if v, ok := out["scrollX"]; ok {
			out["scroll_x"] = v
			delete(out, "scrollX")
		}
		if v, ok := out["scrollY"]; ok {
			out["scroll_y"] = v
			delete(out, "scrollY")
		}
	}
	return out
}

// parseResponsesOutputs converts the output array into Content parts.
func (m *openaiResponsesModel) parseResponsesOutputs(outputs []any) ([]Content, ProviderMetadata, []Warning) {
	outputs = expandParallelWrapperOutputs(outputs)
	var out []Content
	pm := ProviderMetadata{}
	var warns []Warning
	seenSourceURLs := map[string]bool{}
	seenFileIDs := map[string]bool{}
	hasWebSearchActionSources := false
	hasFileSearchResults := false
	for _, o := range outputs {
		item, ok := o.(map[string]any)
		if !ok {
			continue
		}
		switch t, _ := item["type"].(string); t {
		case "web_search_call":
			if action, ok := item["action"].(map[string]any); ok {
				if sources, ok := action["sources"].([]any); ok {
					for _, s := range sources {
						if sm, ok := s.(map[string]any); ok {
							if st, _ := sm["type"].(string); st == "url" {
								hasWebSearchActionSources = true
								break
							}
						}
					}
				}
			}
		case "file_search_call":
			if results, ok := item["results"].([]any); ok && len(results) > 0 {
				hasFileSearchResults = true
			}
		}
	}
	var hostedToolSearchIDs []string
	for _, o := range outputs {
		item, ok := o.(map[string]any)
		if !ok {
			continue
		}
		t, _ := item["type"].(string)
		switch t {
		case "message":
			itemID, _ := item["id"].(string)
			phase, _ := item["phase"].(string)
			annotationsAny, _ := item["annotations"].([]any)
			annotations := make([]map[string]any, 0, len(annotationsAny))
			for _, a := range annotationsAny {
				if am, ok := a.(map[string]any); ok {
					annotations = append(annotations, am)
				}
			}
			if content, ok := item["content"].([]any); ok {
				for _, c := range content {
					cp, ok := c.(map[string]any)
					if !ok {
						continue
					}
					// Part-level annotations win; fall back to item-level.
					partAnnotations := responsesAnnotationsSlice(cp["annotations"])
					if len(partAnnotations) == 0 {
						partAnnotations = annotations
					}
					ct, _ := cp["type"].(string)
					switch ct {
					case "output_text":
						text, _ := cp["text"].(string)
						tc := TextContent{Text: text}
						if itemID != "" || phase != "" || len(partAnnotations) > 0 {
							pm := ProviderMetadata{"openai": map[string]any{}}
							if itemID != "" {
								pm["openai"].(map[string]any)["itemId"] = itemID
							}
							if phase != "" {
								pm["openai"].(map[string]any)["phase"] = phase
							}
							if len(partAnnotations) > 0 {
								pm["openai"].(map[string]any)["annotations"] = partAnnotations
							}
							tc.ProviderOptions = pm
						}
						out = append(out, tc)
						// Use citation-derived sources only when retrieval sources
						// for that category are unavailable.
						for _, ann := range partAnnotations {
							annType, _ := ann["type"].(string)
							switch annType {
							case "url_citation":
								if hasWebSearchActionSources {
									continue
								}
								urlStr, _ := ann["url"].(string)
								if urlStr == "" || seenSourceURLs[urlStr] {
									continue
								}
								seenSourceURLs[urlStr] = true
								title, _ := ann["title"].(string)
								out = append(out, SourceContent{SourceType: "url", ID: urlStr, URL: urlStr, Title: title})
							case "file_citation", "container_file_citation", "file_path":
								if annType == "file_citation" && hasFileSearchResults {
									continue
								}
								fileID, _ := ann["file_id"].(string)
								title, _ := ann["filename"].(string)
								if annType == "file_path" || title == "" {
									title = fileID
								}
								srcID := fileID
								if srcID == "" {
									srcID = title
								}
								if srcID == "" || seenFileIDs[srcID] {
									continue
								}
								seenFileIDs[srcID] = true
								out = append(out, SourceContent{SourceType: "document", ID: srcID, Title: title})
							}
						}
					case "refusal":
						refusal, _ := cp["refusal"].(string)
						tc := TextContent{Text: refusal}
						om := map[string]any{}
						if itemID != "" {
							om["itemId"] = itemID
						}
						if phase != "" {
							om["phase"] = phase
						}
						if len(om) > 0 {
							tc.ProviderOptions = ProviderMetadata{"openai": om}
						}
						out = append(out, tc)
					}
				}
			}
		case "function_call":
			name, _ := item["name"].(string)
			args, _ := item["arguments"].(string)
			callID, _ := item["call_id"].(string)
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   name,
				Input:      json.RawMessage(args),
			}
			openaiMeta := map[string]any{}
			if id, _ := item["id"].(string); id != "" {
				openaiMeta["itemId"] = id
			}
			if av, ok := item["async"].(bool); ok {
				openaiMeta["async"] = av
			}
			if ns, ok := item["namespace"].(string); ok && ns != "" {
				openaiMeta["namespace"] = ns
			}
			if caller := mapResponseToolCaller(item["caller"]); caller != nil {
				openaiMeta["caller"] = caller
			}
			if len(openaiMeta) > 0 {
				embed.ProviderMetadata = ProviderMetadata{"openai": openaiMeta}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: embed,
			})
		case "program":
			callID, _ := item["call_id"].(string)
			code, _ := item["code"].(string)
			fingerprint, _ := item["fingerprint"].(string)
			id, _ := item["id"].(string)
			inputBytes, _ := json.Marshal(map[string]any{"code": code, "fingerprint": fingerprint})
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   "programmatic_tool_calling",
				Input:      inputBytes,
			}
			if id != "" {
				embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": id}}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: embed,
				ProviderExecuted:     true,
			})
		case "program_output":
			callID, _ := item["call_id"].(string)
			result, _ := item["result"].(string)
			status, _ := item["status"].(string)
			value, _ := json.Marshal(map[string]any{"result": result, "status": status})
			id, _ := item["id"].(string)
			tres := ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: callID,
					Output:     ToolResultOutput{Type: "json", Value: value},
				},
				ToolName: "programmatic_tool_calling",
			}
			if id != "" {
				tres.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": id}}
			}
			out = append(out, tres)
		case "computer_call":
			callID, _ := item["call_id"].(string)
			id, _ := item["id"].(string)
			if callID == "" {
				// No call id: this is a computer_use tool call, not a
				// computer call (upstream
				// openai-responses-language-model.ts maps it to the
				// computer_use tool with toolCallId=item id and empty
				// input, plus a synthetic computer_use_tool_result).
				status, _ := item["status"].(string)
				out = append(out, ToolCallContent{
					ToolCallContentEmbed: ToolCallContentEmbed{
						ToolCallID: id,
						ToolName:   "computer_use",
						Input:      json.RawMessage(""),
					},
					ProviderExecuted: true,
				})
				statusBytes, _ := json.Marshal(map[string]any{"type": "computer_use_tool_result", "status": status})
				out = append(out, ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: id,
						Output:     ToolResultOutput{Type: "json", Value: statusBytes},
					},
					ToolName: "computer_use",
				})
				continue
			}
			inputBytes, _ := json.Marshal(mapComputerCallInput(item))
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   "computer",
				Input:      inputBytes,
			}
			if id != "" {
				embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": id}}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: embed,
				ProviderExecuted:     false,
			})
		case "custom_tool_call":
			name, _ := item["name"].(string)
			input, _ := item["input"].(string)
			callID, _ := item["call_id"].(string)
			encodedInput, _ := json.Marshal(input)
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   name,
				Input:      json.RawMessage(encodedInput),
			}
			openaiMeta := map[string]any{}
			if id, _ := item["id"].(string); id != "" {
				openaiMeta["itemId"] = id
			}
			if av, ok := item["async"].(bool); ok {
				openaiMeta["async"] = av
			}
			if len(openaiMeta) > 0 {
				embed.ProviderMetadata = ProviderMetadata{"openai": openaiMeta}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: embed,
			})
		case "reasoning":
			var summary strings.Builder
			if sm, ok := item["summary"].([]any); ok {
				for _, s := range sm {
					if sm, ok := s.(map[string]any); ok {
						if text, ok := sm["text"].(string); ok {
							summary.WriteString(text)
						}
					}
				}
			}
			id, _ := item["id"].(string)
			encrypted, _ := item["encrypted_content"].(string)
			out = append(out, ReasoningContent{
				Text:             summary.String(),
				ItemID:           id,
				EncryptedContent: encrypted,
			})
		case "web_search_call":
			callID, _ := item["id"].(string)
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID:       callID,
					ToolName:         "web_search",
					Input:            json.RawMessage("{}"),
					ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": callID}},
				},
				ProviderExecuted: true,
			})
			status, _ := item["status"].(string)
			var wsOutput ToolResultOutput
			if status != "completed" {
				wsOutput = ToolResultOutput{Type: "error-json", Value: map[string]any{"status": status}}
			} else {
				wsOutput = ToolResultOutput{Type: "json", Value: mapWebSearchOutputSDK(item)}
			}
			out = append(out, ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: callID,
					Output:     wsOutput,
				},
				ToolName:         "web_search",
				ProviderMetadata: ProviderMetadata{"openai": map[string]any{"itemId": callID}},
			})
			if action, ok := item["action"].(map[string]any); ok {
				if sources, ok := action["sources"].([]any); ok {
					for _, s := range sources {
						sm, ok := s.(map[string]any)
						if !ok {
							continue
						}
						urlStr, _ := sm["url"].(string)
						if urlStr == "" {
							continue
						}
						if st, _ := sm["type"].(string); st != "" && st != "url" {
							continue
						}
						if seenSourceURLs[urlStr] {
							continue
						}
						seenSourceURLs[urlStr] = true
						title, _ := sm["title"].(string)
						out = append(out, SourceContent{SourceType: "url", ID: urlStr, URL: urlStr, Title: title})
					}
				}
			}
		case "file_search_call":
			callID, _ := item["id"].(string)
			queries, _ := item["queries"].([]any)
			results, _ := item["results"].([]any)
			combined := map[string]any{"queries": queries, "results": results}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: callID,
					ToolName:   "file_search",
					Input:      json.RawMessage("{}"),
				},
				ProviderExecuted: true,
			})
			out = append(out, ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: callID,
					Output:     ToolResultOutput{Type: "json", Value: combined},
				},
				ToolName: "file_search",
			})
			for _, r := range results {
				rm, ok := r.(map[string]any)
				if !ok {
					continue
				}
				fileID, _ := rm["file_id"].(string)
				if fileID == "" || seenFileIDs[fileID] {
					continue
				}
				seenFileIDs[fileID] = true
				filename, _ := rm["filename"].(string)
				out = append(out, SourceContent{SourceType: "document", ID: fileID, Title: filename})
			}
		case "code_interpreter_call":
			callID, _ := item["id"].(string)
			code, _ := item["code"].(string)
			containerID, _ := item["container_id"].(string)
			inputBytes, _ := json.Marshal(map[string]any{"code": code, "containerId": containerID})
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: callID,
					ToolName:   "code_interpreter",
					Input:      inputBytes,
				},
				ProviderExecuted: true,
			})
			if outputs, ok := item["outputs"]; ok && outputs != nil {
				out = append(out, ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: callID,
						Output:     ToolResultOutput{Type: "json", Value: map[string]any{"outputs": outputs}},
					},
					ToolName: "code_interpreter",
				})
			}
		case "image_generation_call":
			callID, _ := item["id"].(string)
			result, _ := item["result"].(string)
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: callID,
					ToolName:   "image_generation",
					Input:      json.RawMessage("{}"),
				},
				ProviderExecuted: true,
			})
			// Per spec: ToolResultContent{Output.Value: <base64 string>}
			out = append(out, ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: callID,
					Output:     ToolResultOutput{Type: "json", Value: result},
				},
				ToolName: "image_generation",
			})
		case "mcp_call":
			callID, _ := item["id"].(string)
			name, _ := item["name"].(string)
			serverLabel, _ := item["server_label"].(string)
			args, _ := item["arguments"].(string)
			inputBytes, _ := json.Marshal(map[string]any{
				"arguments":    args,
				"name":         name,
				"server_label": serverLabel,
			})
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: callID,
					ToolName:   "mcp",
					Input:      inputBytes,
				},
				ProviderExecuted: true,
				Dynamic:          true,
			})
			if output, ok := item["output"]; ok && output != nil {
				out = append(out, ToolResultContent{
					ToolResultContent: openaicompatible.ToolResultContent{
						ToolCallID: callID,
						Output:     ToolResultOutput{Type: "json", Value: output},
					},
					ToolName: "mcp",
				})
			}
		case "mcp_approval_request":
			id, _ := item["id"].(string)
			name, _ := item["name"].(string)
			serverLabel, _ := item["server_label"].(string)
			args, _ := item["arguments"].(string)
			inputBytes, _ := json.Marshal(map[string]any{
				"arguments":    args,
				"name":         name,
				"server_label": serverLabel,
			})
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: id,
					ToolName:   "mcp",
					Input:      inputBytes,
				},
				ProviderExecuted: true,
				Dynamic:          true,
			})
		case "local_shell_call":
			callID, _ := item["call_id"].(string)
			action, _ := json.Marshal(item["action"])
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   "local_shell",
				Input:      action,
			}
			if id, _ := item["id"].(string); id != "" {
				embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": id}}
			}
			out = append(out, ToolCallContent{ToolCallContentEmbed: embed})
		case "shell_call":
			id, _ := item["id"].(string)
			callID, _ := item["call_id"].(string)
			action, _ := json.Marshal(mapShellCallInput(item))
			providerExecuted := false
			if env, ok := item["action"].(map[string]any); ok {
				if _, ok := env["container_id"]; ok {
					providerExecuted = true
				}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: ToolCallContentEmbed{
					ToolCallID: callID,
					ToolName:   "shell",
					Input:      action,
					ProviderMetadata: ProviderMetadata{
						"openai": map[string]any{"itemId": id},
					},
				},
				ProviderExecuted: providerExecuted,
			})
		case "apply_patch_call":
			callID, _ := item["call_id"].(string)
			op, _ := json.Marshal(item["operation"])
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   "apply_patch",
				Input:      op,
			}
			if id, _ := item["id"].(string); id != "" {
				embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": id}}
			}
			out = append(out, ToolCallContent{ToolCallContentEmbed: embed})
		case "tool_search_call":
			rawCallID, _ := item["call_id"].(string)
			itemID, _ := item["id"].(string)
			execution, _ := item["execution"].(string)
			providerExecuted := execution == "server" || rawCallID == ""
			callID := rawCallID
			if callID == "" {
				callID = itemID
			}
			if providerExecuted && callID != "" {
				hostedToolSearchIDs = append(hostedToolSearchIDs, callID)
			}
			input := toolSearchArgumentsJSON(item["arguments"])
			embed := ToolCallContentEmbed{
				ToolCallID: callID,
				ToolName:   "tool_search",
				Input:      input,
			}
			if itemID != "" {
				embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": itemID}}
			}
			out = append(out, ToolCallContent{
				ToolCallContentEmbed: embed,
				ProviderExecuted:     providerExecuted,
			})
		case "tool_search_output":
			callID, _ := item["call_id"].(string)
			if callID == "" {
				if len(hostedToolSearchIDs) > 0 {
					callID = hostedToolSearchIDs[0]
					hostedToolSearchIDs = hostedToolSearchIDs[1:]
				} else {
					callID, _ = item["id"].(string)
				}
			} else if len(hostedToolSearchIDs) > 0 {
				// Consume matching hosted call ID if present so a following
				// server-executed result without call_id pairs correctly.
				if hostedToolSearchIDs[0] == callID {
					hostedToolSearchIDs = hostedToolSearchIDs[1:]
				}
			}
			itemID, _ := item["id"].(string)
			tres := ToolResultContent{
				ToolResultContent: openaicompatible.ToolResultContent{
					ToolCallID: callID,
					Output:     ToolResultOutput{Type: "json", Value: map[string]any{"tools": item["tools"]}},
				},
				ToolName: "tool_search",
			}
			if itemID != "" {
				tres.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": itemID}}
			}
			out = append(out, tres)
		case "compaction":
			id, _ := item["id"].(string)
			encrypted, _ := item["encrypted_content"].(string)
			out = append(out, CompactionContent{ItemID: id, EncryptedContent: encrypted})
		default:
			warns = append(warns, Warning{Type: "other", Message: "unknown output type: " + t})
		}
	}
	return out, pm, warns
}

func responsesAnnotationsSlice(raw any) []map[string]any {
	list, ok := raw.([]any)
	if !ok || len(list) == 0 {
		return nil
	}
	out := make([]map[string]any, 0, len(list))
	for _, a := range list {
		if am, ok := a.(map[string]any); ok {
			out = append(out, am)
		}
	}
	return out
}

// toolSearchArgumentsJSON converts tool_search arguments (a JSON object map
// or a JSON string) into valid JSON bytes for ToolCallContent.Input.
func toolSearchArgumentsJSON(v any) json.RawMessage {
	switch av := v.(type) {
	case string:
		if av != "" && json.Valid([]byte(av)) {
			return json.RawMessage(av)
		}
		if av != "" {
			b, _ := json.Marshal(av)
			return json.RawMessage(b)
		}
	case nil:
	default:
		if b, err := json.Marshal(av); err == nil {
			return json.RawMessage(b)
		}
	}
	return json.RawMessage("{}")
}

// expandParallelWrapperOutputs expands the Azure parallel-dispatch
// wrapper: a single output object carrying nested calls in a "calls" (or
// "tool_calls") array. Nested calls replace the wrapper in place so
// downstream parsing sees ordinary output items. Unwrapped items pass
// through untouched. Expansion is recursive to handle nested wrappers.
func expandParallelWrapperOutputs(outputs []any) []any {
	out := make([]any, 0, len(outputs))
	for _, o := range outputs {
		item, ok := o.(map[string]any)
		if !ok {
			out = append(out, o)
			continue
		}
		if nested, ok := parallelWrapperCalls(item); ok {
			out = append(out, expandParallelWrapperOutputs(nested)...)
			continue
		}
		out = append(out, o)
	}
	return out
}

// parallelWrapperCalls returns the nested calls of a parallel-dispatch
// wrapper object: an item holding a "calls" or "tool_calls" array whose
// elements are all objects carrying a string "type".
func parallelWrapperCalls(item map[string]any) ([]any, bool) {
	for _, key := range []string{"calls", "tool_calls"} {
		raw, ok := item[key].([]any)
		if !ok || len(raw) == 0 {
			continue
		}
		nested := make([]any, 0, len(raw))
		for _, n := range raw {
			nm, ok := n.(map[string]any)
			if !ok {
				break
			}
			if _, ok := nm["type"].(string); !ok {
				break
			}
			nested = append(nested, nm)
		}
		if len(nested) == len(raw) {
			return nested, true
		}
	}
	return nil, false
}

// mustJSON marshals v to a json.RawMessage (panics on marshal error - only
// used for trusted map[string]any inputs).
func mustJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	return b
}

// convertResponsesInput converts a chat-style []Message into a Responses
// `input` array. It applies the rules in the spec. tools carries the
// request's declared tools, used to detect the native tool_search and
// shell provider tools for replay decisions.
func (m *openaiResponsesModel) convertResponsesInput(messages []Message, chatOptions map[string]any, body map[string]any, tools []Tool, store *bool) ([]any, []Warning, error) {
	mode := "system"
	if v, ok := chatOptions["systemMessageMode"].(string); ok && v != "" {
		mode = v
	}
	caps := ModelCapabilitiesForID(m.modelID)
	configurationUpdateUnsupportedReason := responsesConfigUpdateUnsupportedReason(caps, chatOptions)
	hasProviderToolSearch := hasNativeToolSearch(tools)
	var out []any
	var warnings []Warning

	// Pre-pass: collect programmatic tool call IDs (caller.type == "program")
	// and reject execution-denied results for programmatic tool calls.
	programmaticCallIDs := map[string]bool{}
	for _, msg := range messages {
		am, ok := msg.(AssistantMessage)
		if !ok {
			continue
		}
		for _, content := range am.Content {
			switch tc := content.(type) {
			case ToolCallContent:
				if isProgramToolCaller(tc.ProviderOptions, tc.ProviderMetadata) {
					programmaticCallIDs[tc.ToolCallID] = true
				}
			case openaicompatible.ToolCallContent:
				if isProgramToolCaller(tc.ProviderOptions, tc.ProviderMetadata) {
					programmaticCallIDs[tc.ToolCallID] = true
				}
			}
		}
	}
	for _, msg := range messages {
		tm, ok := msg.(ToolMessage)
		if !ok {
			continue
		}
		for _, content := range tm.Content {
			part, ok := content.(ToolResultContent)
			if !ok || part.Output.Type != "execution-denied" || toolResultApprovalID(part) != "" {
				continue
			}
			if programmaticCallIDs[part.ToolCallID] || isProgramToolCaller(part.ProviderOptions, part.ProviderMetadata) {
				return nil, warnings, UnsupportedFunctionalityError{Functionality: "execution-denied results for programmatic tool calls"}
			}
		}
	}

	// Pre-pass: with store=false and no conversation, combine provider-executed
	// code_interpreter calls with their tool results into single native items
	// at call position. Consumed results are tracked by exact (msgIdx, contentIdx)
	// coordinate so unrelated results are never dropped.
	var ciCombined map[string]map[string]any
	var consumedResults map[responsesContentCoord]bool
	if store != nil && !*store && body["conversation"] == nil {
		ciCombined = map[string]map[string]any{}
		consumedResults = map[responsesContentCoord]bool{}
		type ciResultCandidate struct {
			coord responsesContentCoord
			part  ToolResultContent
		}
		for i, msg := range messages {
			am, ok := msg.(AssistantMessage)
			if !ok {
				continue
			}
			var candidates []ciResultCandidate
			for j := i + 1; j < len(messages); j++ {
				tm, isToolMsg := messages[j].(ToolMessage)
				if !isToolMsg {
					continue
				}
				for k, content := range tm.Content {
					if tr, ok := content.(ToolResultContent); ok {
						candidates = append(candidates, ciResultCandidate{
							coord: responsesContentCoord{msgIdx: j, contentIdx: k},
							part:  tr,
						})
					}
				}
			}
			for _, content := range am.Content {
				call, ok := content.(ToolCallContent)
				if !ok || !call.ProviderExecuted || !isCodeInterpreterToolCall(call, tools) {
					continue
				}
				if ciCombined[call.ToolCallID] != nil {
					continue
				}
				var outputsVal any
				foundCoord := responsesContentCoord{}
				found := false
				for _, cand := range candidates {
					if consumedResults[cand.coord] || cand.part.ToolCallID != call.ToolCallID {
						continue
					}
					if cand.part.ToolName != "" && cand.part.ToolName != call.ToolName {
						continue
					}
					v, ok := codeInterpreterOutputsValue(cand.part.Output)
					if !ok {
						continue
					}
					outputsVal = v
					foundCoord = cand.coord
					found = true
					break
				}
				if !found {
					continue
				}
				var callInput map[string]any
				if len(call.Input) > 0 {
					if err := json.Unmarshal(call.Input, &callInput); err != nil {
						continue
					}
				}
				if callInput == nil {
					callInput = map[string]any{}
				}
				var codeVal any
				if c, ok := callInput["code"]; ok {
					codeVal = c
				}
				containerID, _ := callInput["containerId"].(string)
				if containerID == "" {
					containerID, _ = callInput["container_id"].(string)
				}
				itemID := responseItemIDFromMaps(call.ProviderOptions, call.ProviderMetadata)
				if itemID == "" {
					itemID = call.ToolCallID
				}
				ciCombined[call.ToolCallID] = map[string]any{
					"type":         "code_interpreter_call",
					"id":           itemID,
					"status":       "completed",
					"code":         codeVal,
					"container_id": containerID,
					"outputs":      outputsVal,
				}
				consumedResults[foundCoord] = true
			}
		}
	}

	hasConversation := body["conversation"] != nil
	hasPreviousResponseID := body["previous_response_id"] != nil
	allowedToolNames := responsesAllowedToolNameSet(chatOptions["allowedTools"])

	for msgIdx, msg := range messages {
		switch part := msg.(type) {
		case SystemMessage:
			openaiOpts := partOpenAIOptions(part.ProviderOptions)
			effortRaw := openaiOpts["reasoningEffortUpdate"]
			textFormatRaw := openaiOpts["textFormatUpdate"]
			additionalToolsRaw := openaiOpts["additionalTools"]
			hasEffort := effortRaw != nil
			hasTextFormat := textFormatRaw != nil
			hasAdditionalTools := additionalToolsRaw != nil
			if hasEffort || hasTextFormat || hasAdditionalTools {
				hasConfigurationUpdate := hasEffort || hasTextFormat
				feature := "additionalTools"
				if hasEffort {
					feature = "reasoningEffortUpdate"
				} else if hasTextFormat {
					feature = "textFormatUpdate"
				}
				unsupportedReason := ""
				if part.Content != "" {
					unsupportedReason = "Message-level " + feature + " requires empty system message content."
				} else if hasConfigurationUpdate {
					unsupportedReason = configurationUpdateUnsupportedReason
				}
				if unsupportedReason != "" {
					return nil, warnings, UnsupportedFunctionalityError{Functionality: "Message-level " + feature}
				}
				if hasConfigurationUpdate {
					ci := map[string]any{"type": "configuration_update"}
					if hasEffort {
						effort, isStr := effortRaw.(string)
						if !isStr || effort == "" || !isResponsesReasoningEffortUpdateValue(effort) ||
							responsesUpdateEffortUnsupportedReason(m.modelID, effort, caps.SupportedReasoningEfforts) != "" {
							return nil, warnings, UnsupportedFunctionalityError{Functionality: "Message-level reasoningEffortUpdate"}
						}
						ci["reasoning"] = map[string]any{"effort": effort}
					}
					if hasTextFormat {
						format, formatWarnings, err := normalizeResponsesTextFormat(textFormatRaw)
						warnings = append(warnings, formatWarnings...)
						if err != nil {
							return nil, warnings, err
						}
						if format == nil {
							return nil, warnings, UnsupportedFunctionalityError{Functionality: "Message-level textFormatUpdate"}
						}
						ci["text"] = map[string]any{"format": format}
					}
					out = append(out, ci)
				}
				if hasAdditionalTools {
					if rawList, ok := schemaAsAnySlice(additionalToolsRaw); ok && len(rawList) > 0 {
						out = append(out, map[string]any{
							"type":  "additional_tools",
							"role":  "developer",
							"tools": rawList,
						})
					}
				}
				continue
			}
			if mode == "remove" {
				warnings = append(warnings, Warning{Type: "other", Message: "system messages are dropped under systemMessageMode=remove"})
				continue
			}
			if mode == "developer" {
				out = append(out, map[string]any{
					"role":    "developer",
					"content": part.Content,
				})
				continue
			}
			out = append(out, map[string]any{
				"role":    "system",
				"content": part.Content,
			})
		case UserMessage:
			converted, err := m.convertResponsesUserMessage(part)
			if err != nil {
				return nil, warnings, err
			}
			out = append(out, converted)
		case AssistantMessage:
			converted, warns, err := m.convertResponsesAssistantMessage(part, tools, store, ciCombined, hasConversation, hasPreviousResponseID)
			warnings = append(warnings, warns...)
			if err != nil {
				return nil, warnings, err
			}
			out = append(out, converted...)
		case ToolMessage:
			converted, warns, err := m.convertResponsesToolMessage(part, msgIdx, tools, hasProviderToolSearch, store, consumedResults)
			warnings = append(warnings, warns...)
			if err != nil {
				return nil, warnings, err
			}
			out = append(out, converted...)
		default:
			return nil, warnings, InvalidPromptError{Message: fmt.Sprintf("unsupported message type %T", msg)}
		}
	}

	out, additionalWarnings := filterResponsesAdditionalToolsItems(out, tools, allowedToolNames)
	warnings = append(warnings, additionalWarnings...)
	return out, warnings, nil
}

func (m *openaiResponsesModel) convertResponsesUserMessage(msg UserMessage) (map[string]any, error) {
	if len(msg.Content) == 1 {
		if text, ok := msg.Content[0].(TextContent); ok {
			return map[string]any{
				"role":    "user",
				"content": []map[string]any{{"type": "input_text", "text": text.Text}},
			}, nil
		}
	}
	parts := make([]map[string]any, 0, len(msg.Content))
	for _, content := range msg.Content {
		part, err := m.convertResponsesUserContent(content)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	return map[string]any{"role": "user", "content": parts}, nil
}

func (m *openaiResponsesModel) convertResponsesUserContent(content UserContent) (map[string]any, error) {
	switch part := content.(type) {
	case TextContent:
		return map[string]any{"type": "input_text", "text": part.Text}, nil
	case FileContent:
		return m.convertResponsesUserFileContent(part)
	default:
		return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported user content type %T", content)}
	}
}

func (m *openaiResponsesModel) convertResponsesUserFileContent(part FileContent) (map[string]any, error) {
	mediaType := part.MediaType
	prefixes := m.provider.fileIDPrefixes
	if prefixes == nil {
		prefixes = []string{"file-"}
	}
	if v, ok := part.ProviderOptions["openai"].(map[string]any); ok {
		if p, ok := v["fileIdPrefixes"].([]string); ok {
			prefixes = p
		}
	}
	isImage := strings.HasPrefix(mediaType, "image/")
	// Reference data.
	if s, ok := part.Data.(string); ok && s == "reference" {
		resolved, err := m.resolveFileReference(part)
		if err != nil {
			return nil, err
		}
		if isImage {
			img := map[string]any{"type": "input_image", "file_id": resolved}
			if detail := imageDetailFromOptions(part.ProviderOptions); detail != "" {
				img["detail"] = detail
			}
			return img, nil
		}
		return map[string]any{"type": "input_file", "file_id": resolved}, nil
	}
	// URL data.
	if u, ok := part.Data.(*url.URL); ok {
		if isImage {
			img := map[string]any{"type": "input_image", "image_url": u.String()}
			if detail := imageDetailFromOptions(part.ProviderOptions); detail != "" {
				img["detail"] = detail
			}
			return img, nil
		}
		return map[string]any{"type": "input_file", "file_url": u.String()}, nil
	}
	// Base64 data.
	data, err := base64Data(part.Data)
	if err != nil {
		return nil, err
	}
	if isImage {
		// Check for fileIdPrefixes.
		for _, p := range prefixes {
			if strings.HasPrefix(data, p) {
				img := map[string]any{"type": "input_image", "file_id": data}
				if detail := imageDetailFromOptions(part.ProviderOptions); detail != "" {
					img["detail"] = detail
				}
				return img, nil
			}
		}
		img := map[string]any{"type": "input_image", "image_url": "data:" + mediaType + ";base64," + data}
		if detail := imageDetailFromOptions(part.ProviderOptions); detail != "" {
			img["detail"] = detail
		}
		return img, nil
	}
	// Non-image data.
	for _, p := range prefixes {
		if strings.HasPrefix(data, p) {
			return map[string]any{"type": "input_file", "file_id": data}, nil
		}
	}
	if mediaType == "application/pdf" {
		filename := part.Filename
		if filename == "" {
			filename = "part.pdf"
		}
		return map[string]any{
			"type":      "input_file",
			"filename":  filename,
			"file_data": "data:application/pdf;base64," + data,
		}, nil
	}
	passThrough := m.provider.passThroughUnsupportedFiles
	if v, ok := part.ProviderOptions["openai"].(map[string]any); ok {
		if b, ok := v["passThroughUnsupportedFiles"].(bool); ok {
			passThrough = b
		}
	}
	if !passThrough {
		return nil, UnsupportedFunctionalityError{Functionality: "file part media type " + mediaType}
	}
	filename := part.Filename
	if filename == "" {
		filename = "part"
	}
	return map[string]any{
		"type":      "input_file",
		"filename":  filename,
		"file_data": "data:" + mediaType + ";base64," + data,
	}, nil
}

func (m *openaiResponsesModel) resolveFileReference(part FileContent) (string, error) {
	if part.ProviderOptions == nil {
		return "", InvalidPromptError{Message: "file part has Data: \"reference\" but no providerOptions[\"openai\"].reference"}
	}
	openaiOpts, ok := part.ProviderOptions["openai"].(map[string]any)
	if !ok {
		return "", InvalidPromptError{Message: "file part has Data: \"reference\" but no providerOptions[\"openai\"].reference"}
	}
	ref, ok := openaiOpts["reference"].(string)
	if !ok || ref == "" {
		return "", InvalidPromptError{Message: "file part has Data: \"reference\" but no providerOptions[\"openai\"].reference"}
	}
	return ref, nil
}

func (m *openaiResponsesModel) convertResponsesAssistantMessage(msg AssistantMessage, tools []Tool, store *bool, ciCombined map[string]map[string]any, hasConversation, hasPreviousResponseID bool) ([]any, []Warning, error) {
	var warnings []Warning
	var out []any
	hasShellTool := hasShellToolDeclared(tools)
	hasLocalShellTool := hasResponsesProviderTool(tools, "local_shell")
	hasApplyPatchTool := hasResponsesProviderTool(tools, "apply_patch")
	for _, content := range msg.Content {
		switch part := content.(type) {
		case TextContent:
			if hasConversation {
				if id := responseItemIDFromMaps(part.ProviderOptions, nil); id != "" {
					continue
				}
			}
			item := map[string]any{
				"role":    "assistant",
				"content": part.Text,
			}
			if openaiOpts := partOpenAIOptions(part.ProviderOptions); openaiOpts != nil {
				if phase, ok := openaiOpts["phase"].(string); ok && phase != "" {
					item["phase"] = phase
				}
			}
			out = append(out, item)
		case ReasoningContent:
			if (hasConversation || hasPreviousResponseID) && part.ItemID != "" {
				continue
			}
			// Non-OpenAI reasoning parts (no ItemID, no EncryptedContent) are
			// dropped with a warning.
			if part.ItemID == "" && part.EncryptedContent == "" {
				warnings = append(warnings, Warning{
					Type:    "other",
					Message: "Non-OpenAI reasoning parts are not supported. Skipping.",
				})
				continue
			}
			// Encrypted reasoning content is preserved.
			item := map[string]any{"type": "reasoning"}
			if part.ItemID != "" {
				item["id"] = part.ItemID
			}
			if part.EncryptedContent != "" {
				item["encrypted_content"] = part.EncryptedContent
			}
			if len(part.Summary) > 0 {
				summary := make([]map[string]any, 0, len(part.Summary))
				for _, s := range part.Summary {
					summary = append(summary, map[string]any{"type": "summary_text", "text": s})
				}
				item["summary"] = summary
			}
			out = append(out, item)
		case openaicompatible.ToolCallContent:
			id := responseItemIDFromMaps(part.ProviderOptions, part.ProviderMetadata)
			if hasConversation && id != "" {
				continue
			}
			item := map[string]any{
				"type":      "function_call",
				"call_id":   part.ToolCallID,
				"name":      part.ToolName,
				"arguments": stringifyResponsesToolCallArguments(part.Input),
			}
			if id != "" {
				item["id"] = id
			}
			if av, ok := responseAsyncOption(part.ProviderOptions, part.ProviderMetadata); ok {
				item["async"] = av
			}
			if ns, ok := responseNamespaceOption(part.ProviderOptions, part.ProviderMetadata); ok {
				item["namespace"] = ns
			}
			if caller := responseToolCaller(part.ProviderOptions, part.ProviderMetadata); caller != nil {
				item["caller"] = caller
			}
			out = append(out, item)
		case ToolCallContent:
			if ciItem, ok := ciCombined[part.ToolCallID]; ok && ciItem != nil {
				out = append(out, ciItem)
				continue
			}
			itemID := responseItemID(part.ToolCallContentEmbed)
			if hasConversation && itemID != "" {
				continue
			}
			// With previous_response_id and store enabled, items already in
			// the stored chain are not resent.
			if hasPreviousResponseID && (store == nil || *store) && itemID != "" &&
				(isStoredProviderItem(part.ToolName, part.ProviderExecuted) || isCustomResponsesToolName(part.ToolName, tools)) {
				continue
			}
			// Stored items round-trip as references: when the stored
			// chain supplies the item id, a provider tool call is resent
			// as an item_reference instead of being reconstructed in
			// full; full reconstruction happens only when store==false
			// (upstream convert-to-openai-responses-input.ts: store &&
			// id → item_reference). Plain client function calls are
			// never references: the matching function_call_output can
			// only pair by call_id.
			if (store == nil || *store) && isStoredProviderItem(part.ToolName, part.ProviderExecuted) {
				if itemID != "" {
					out = append(out, map[string]any{"type": "item_reference", "id": itemID})
					continue
				}
			}
			// With store=false a provider-executed shell call must be
			// replayed as a native shell_call item: replaying it as a
			// generic function_call would orphan the paired
			// shell_call_output on follow-ups.
			if store != nil && !*store && part.ProviderExecuted && part.ToolName == "shell" {
				shellItem, shellWarnings, ok := nativeShellCallItem(part, hasShellTool)
				warnings = append(warnings, shellWarnings...)
				if ok {
					out = append(out, shellItem)
				}
				continue
			}
			if part.ToolName == "shell" && hasShellTool {
				if shellItem, _, ok := nativeShellCallItem(part, true); ok {
					out = append(out, shellItem)
					continue
				}
			}
			if store != nil && !*store && part.ToolName == "local_shell" && hasLocalShellTool {
				if lsItem, ok := nativeLocalShellCallItem(part, itemID); ok {
					out = append(out, lsItem)
					continue
				}
			}
			if store != nil && !*store && part.ToolName == "apply_patch" && hasApplyPatchTool {
				if apItem, ok := nativeApplyPatchCallItem(part, itemID); ok {
					out = append(out, apItem)
					continue
				}
			}
			if part.ToolName == "computer" {
				if callItem, ok := wireComputerCallItem(part); ok {
					out = append(out, callItem)
					continue
				}
			}
			if part.ToolName == "programmatic_tool_calling" {
				if programItem, ok := wireProgramItem(part); ok {
					out = append(out, programItem)
					continue
				}
			}
			if isCustomResponsesToolName(part.ToolName, tools) {
				var rawInput string
				if err := json.Unmarshal(part.Input, &rawInput); err != nil {
					rawInput = string(part.Input)
				}
				customItem := map[string]any{
					"type":    "custom_tool_call",
					"call_id": part.ToolCallID,
					"name":    part.ToolName,
					"input":   rawInput,
				}
				if itemID != "" {
					customItem["id"] = itemID
				}
				if av, ok := responseAsyncOption(part.ProviderOptions, part.ProviderMetadata); ok {
					customItem["async"] = av
				}
				out = append(out, customItem)
				continue
			}
			item := map[string]any{
				"type":      "function_call",
				"call_id":   part.ToolCallID,
				"name":      part.ToolName,
				"arguments": stringifyResponsesToolCallArguments(part.Input),
			}
			if itemID != "" {
				item["id"] = itemID
			}
			if av, ok := responseAsyncOption(part.ProviderOptions, part.ProviderMetadata); ok {
				item["async"] = av
			}
			if ns, ok := responseNamespaceOption(part.ProviderOptions, part.ProviderMetadata); ok {
				item["namespace"] = ns
			}
			if caller := responseToolCaller(part.ProviderOptions, part.ProviderMetadata); caller != nil {
				item["caller"] = caller
			}
			out = append(out, item)
		case ToolApprovalResponse:
			item := map[string]any{
				"type":                "mcp_approval_response",
				"approval_request_id": part.ApprovalID,
				"approve":             part.Approve,
			}
			if part.Reason != "" {
				item["reason"] = part.Reason
			}
			out = append(out, item)
		default:
			return nil, warnings, InvalidPromptError{Message: fmt.Sprintf("unsupported assistant content type %T", content)}
		}
	}
	return out, warnings, nil
}

func responseNamespaceOption(provOpts, provMeta ProviderMetadata) (string, bool) {
	for _, m := range []map[string]any{partOpenAIOptions(provOpts), partOpenAIOptions(provMeta)} {
		if m == nil {
			continue
		}
		if ns, ok := m["namespace"].(string); ok && ns != "" {
			return ns, true
		}
	}
	return "", false
}

func nativeLocalShellCallItem(part ToolCallContent, itemID string) (map[string]any, bool) {
	var rawInput map[string]any
	if len(part.Input) > 0 {
		if err := json.Unmarshal(part.Input, &rawInput); err != nil || rawInput == nil {
			return nil, false
		}
	}
	src := rawInput
	if nested, ok := schemaAsStringMap(rawInput["action"]); ok {
		src = nested
	}
	action := map[string]any{}
	for k, v := range src {
		switch k {
		case "timeoutMs", "timeout_ms":
			action["timeout_ms"] = v
		case "workingDirectory", "working_directory":
			action["working_directory"] = v
		default:
			action[k] = v
		}
	}
	item := map[string]any{
		"type":    "local_shell_call",
		"call_id": part.ToolCallID,
		"action":  action,
	}
	if itemID != "" {
		item["id"] = itemID
	}
	return item, true
}

func nativeApplyPatchCallItem(part ToolCallContent, itemID string) (map[string]any, bool) {
	var rawInput map[string]any
	if len(part.Input) > 0 {
		if err := json.Unmarshal(part.Input, &rawInput); err != nil || rawInput == nil {
			return nil, false
		}
	}
	var op any = rawInput
	if nested, ok := rawInput["operation"]; ok && nested != nil {
		op = nested
	}
	item := map[string]any{
		"type":      "apply_patch_call",
		"call_id":   part.ToolCallID,
		"status":    "completed",
		"operation": op,
	}
	if itemID != "" {
		item["id"] = itemID
	}
	return item, true
}

// nativeShellCallItem replays a provider-executed shell tool call as a
// native shell_call input item. It requires the shell tool to be declared,
// the round-tripped item id, and a commands array in the action (upstream
// shellInputSchema); otherwise it warns and reports ok=false so the call
// is skipped instead of replayed in a shape the API would reject.
func nativeShellCallItem(part ToolCallContent, hasShellTool bool) (map[string]any, []Warning, bool) {
	if !hasShellTool {
		return nil, []Warning{{Type: "other", Message: "shell tool call replayed without a declared shell tool; skipping"}}, false
	}
	id := responseItemID(part.ToolCallContentEmbed)
	if id == "" {
		return nil, []Warning{{Type: "other", Message: "shell tool call has no item id; skipping"}}, false
	}
	var rawInput map[string]any
	if len(part.Input) > 0 {
		if err := json.Unmarshal(part.Input, &rawInput); err != nil {
			return nil, []Warning{{Type: "other", Message: "shell tool call has invalid action JSON; skipping"}}, false
		}
	}
	if rawInput == nil {
		rawInput = map[string]any{}
	}
	src := rawInput
	if nested, ok := schemaAsStringMap(rawInput["action"]); ok {
		src = nested
	}
	action := map[string]any{}
	for k, v := range src {
		switch k {
		case "timeoutMs", "timeout_ms", "maxOutputLength", "max_output_length":
			continue
		default:
			action[k] = v
		}
	}
	commands, ok := schemaAsAnySlice(action["commands"])
	if !ok || len(commands) == 0 {
		return nil, []Warning{{Type: "other", Message: "shell tool call action has no commands array; skipping"}}, false
	}
	action["commands"] = commands
	if tv := firstNonNilMapValue(rawInput, src, "timeoutMs", "timeout_ms"); tv != nil {
		action["timeout_ms"] = tv
	}
	item := map[string]any{
		"type":    "shell_call",
		"id":      id,
		"call_id": part.ToolCallID,
		"status":  "completed",
		"action":  action,
	}
	if mv := firstNonNilMapValue(rawInput, src, "maxOutputLength", "max_output_length"); mv != nil {
		action["max_output_length"] = mv
	}
	return item, nil, true
}

func firstNonNilMapValue(m1, m2 map[string]any, keys ...string) any {
	for _, m := range []map[string]any{m1, m2} {
		for _, k := range keys {
			if m == nil {
				continue
			}
			if v, ok := m[k]; ok && v != nil {
				return v
			}
		}
	}
	return nil
}

// isStoredProviderItem reports whether a tool call may round-trip as an
// item_reference when the stored chain supplies its item id: any
// provider-executed call, or a call to a provider-defined tool. Plain
// client function calls are excluded.
func isStoredProviderItem(toolName string, providerExecuted bool) bool {
	if providerExecuted {
		return true
	}
	switch toolName {
	case "shell", "local_shell", "apply_patch", "computer", "programmatic_tool_calling":
		return true
	}
	return false
}

// hasShellToolDeclared reports whether the request declares the native
// shell provider tool. Only then is a provider-executed shell call
// replayed as a native shell_call item.
func hasShellToolDeclared(tools []Tool) bool {
	return hasResponsesProviderTool(tools, "shell")
}

// responseItemID returns the wire item id round-tripped from a tool
// call's provider metadata (top-level or openai-nested), or "".
func responseItemID(part ToolCallContentEmbed) string {
	return responseItemIDFromMaps(part.ProviderOptions, part.ProviderMetadata)
}

func responseItemIDFromMaps(provOpts, provMeta ProviderMetadata) string {
	if openaiOpts, ok := provOpts["openai"].(map[string]any); ok {
		if id, ok := openaiOpts["itemId"].(string); ok && id != "" {
			return id
		}
	}
	if openaiPM, ok := provMeta["openai"].(map[string]any); ok {
		if id, ok := openaiPM["itemId"].(string); ok && id != "" {
			return id
		}
	}
	if id, ok := provMeta["itemId"].(string); ok && id != "" {
		return id
	}
	return ""
}

// wireComputerCallItem encodes an assistant computer tool call as a
// computer_call input item. The call input carries the SDK-shape
// {actions, pendingSafetyChecks, status} payload.
func wireComputerCallItem(part ToolCallContent) (map[string]any, bool) {
	var input map[string]any
	if len(part.Input) > 0 {
		if err := json.Unmarshal(part.Input, &input); err != nil {
			return nil, false
		}
	}
	if input == nil {
		input = map[string]any{}
	}
	var actions []any
	if list, ok := input["actions"].([]any); ok {
		for _, a := range list {
			if am, ok := a.(map[string]any); ok {
				actions = append(actions, wireComputerAction(am))
			}
		}
	}
	if actions == nil {
		actions = []any{}
	}
	var checks []any
	if list, ok := input["pendingSafetyChecks"].([]any); ok {
		for _, c := range list {
			if cm, ok := c.(map[string]any); ok {
				checks = append(checks, wireSafetyCheck(cm))
			}
		}
	}
	if checks == nil {
		checks = []any{}
	}
	status, _ := input["status"].(string)
	item := map[string]any{
		"type":                  "computer_call",
		"call_id":               part.ToolCallID,
		"status":                status,
		"actions":               actions,
		"pending_safety_checks": checks,
	}
	if id := responseItemID(part.ToolCallContentEmbed); id != "" {
		item["id"] = id
	}
	return item, true
}

// wireSafetyCheck converts an SDK-shape safety check ({id, code,
// message}) to its wire form.
func wireSafetyCheck(cm map[string]any) map[string]any {
	check := map[string]any{}
	if id, ok := cm["id"].(string); ok {
		check["id"] = id
	}
	if code, ok := cm["code"].(string); ok && code != "" {
		check["code"] = code
	}
	if msg, ok := cm["message"].(string); ok && msg != "" {
		check["message"] = msg
	}
	return check
}

// wireProgramItem encodes an assistant programmatic_tool_calling tool
// call as a program input item.
func wireProgramItem(part ToolCallContent) (map[string]any, bool) {
	var input map[string]any
	if len(part.Input) > 0 {
		if err := json.Unmarshal(part.Input, &input); err != nil {
			return nil, false
		}
	}
	if input == nil {
		return nil, false
	}
	code, _ := input["code"].(string)
	fingerprint, _ := input["fingerprint"].(string)
	item := map[string]any{
		"type":        "program",
		"call_id":     part.ToolCallID,
		"code":        code,
		"fingerprint": fingerprint,
	}
	// The wire id is only the round-tripped item id; never alias call_id
	// into id when no item id was supplied.
	if id := responseItemID(part.ToolCallContentEmbed); id != "" {
		item["id"] = id
	}
	return item, true
}

// toolResultJSON decodes a tool result's JSON output value into a map.
func toolResultJSON(part ToolResultContent) map[string]any {
	return toolResultValueMap(part.Output)
}

func toolResultValueMap(output ToolResultOutput) map[string]any {
	if m, ok := output.Value.(map[string]any); ok {
		return m
	}
	var raw []byte
	switch v := output.Value.(type) {
	case nil:
		return nil
	case json.RawMessage:
		raw = []byte(v)
	case []byte:
		raw = v
	case string:
		raw = []byte(v)
	default:
		raw, _ = json.Marshal(v)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil
	}
	return m
}

// wireComputerCallOutput encodes a computer tool result as a
// computer_call_output input item.
func wireComputerCallOutput(part ToolResultContent) map[string]any {
	item := map[string]any{
		"type":    "computer_call_output",
		"call_id": part.ToolCallID,
	}
	payload := toolResultJSON(part)
	if payload == nil {
		return item
	}
	output, _ := payload["output"].(map[string]any)
	if output == nil {
		return item
	}
	shot := map[string]any{"type": "computer_screenshot"}
	if v, ok := output["imageUrl"].(string); ok && v != "" {
		shot["image_url"] = v
	} else if v, ok := output["image_url"].(string); ok && v != "" {
		shot["image_url"] = v
	}
	if v, ok := output["fileId"].(string); ok && v != "" {
		shot["file_id"] = v
	} else if v, ok := output["file_id"].(string); ok && v != "" {
		shot["file_id"] = v
	}
	if v, ok := output["detail"].(string); ok && v != "" {
		shot["detail"] = v
	}
	item["output"] = shot
	if list, ok := payload["acknowledgedSafetyChecks"].([]any); ok {
		var checks []any
		for _, c := range list {
			if cm, ok := c.(map[string]any); ok {
				checks = append(checks, wireSafetyCheck(cm))
			}
		}
		if checks != nil {
			item["acknowledged_safety_checks"] = checks
		}
	}
	return item
}

// wireProgramOutput encodes a programmatic_tool_calling tool result as
// a program_output input item. The wire id is only the round-tripped item
// id; it is omitted when none was supplied (never alias call_id into id).
func wireProgramOutput(part ToolResultContent) map[string]any {
	item := map[string]any{
		"type":    "program_output",
		"call_id": part.ToolCallID,
	}
	if openaiOpts, ok := part.ProviderOptions["openai"].(map[string]any); ok {
		if v, ok := openaiOpts["itemId"].(string); ok && v != "" {
			item["id"] = v
		}
	}
	if _, has := item["id"]; !has {
		if openaiMeta, ok := part.ProviderMetadata["openai"].(map[string]any); ok {
			if v, ok := openaiMeta["itemId"].(string); ok && v != "" {
				item["id"] = v
			}
		}
	}
	if payload := toolResultJSON(part); payload != nil {
		if v, ok := payload["result"].(string); ok {
			item["result"] = v
		}
		if v, ok := payload["status"].(string); ok {
			item["status"] = v
		}
	}
	return item
}

// hasNativeToolSearch reports whether the request declares the native
// tool_search provider tool. Only then is a ToolMessage result named
// "tool_search" treated as a client-executed native tool search.
func hasNativeToolSearch(tools []Tool) bool {
	return hasResponsesProviderTool(tools, "tool_search")
}

// responsesContentCoord identifies a specific tool result part inside a
// specific message so consumed results are skipped by exact position.
type responsesContentCoord struct {
	msgIdx     int
	contentIdx int
}

func toolResultApprovalID(part ToolResultContent) string {
	for _, pm := range []ProviderMetadata{part.ProviderOptions, part.ProviderMetadata} {
		if om := partOpenAIOptions(pm); om != nil {
			if s, ok := om["approvalId"].(string); ok && s != "" {
				return s
			}
		}
	}
	return ""
}

func codeInterpreterOutputsValue(output ToolResultOutput) (any, bool) {
	if output.Type != "json" || output.Value == nil {
		return nil, false
	}
	var decoded any
	switch v := output.Value.(type) {
	case map[string]any, []any:
		decoded = v
	case string:
		if json.Unmarshal([]byte(v), &decoded) != nil {
			return nil, false
		}
	case []byte:
		if json.Unmarshal(v, &decoded) != nil {
			return nil, false
		}
	case json.RawMessage:
		if json.Unmarshal(v, &decoded) != nil {
			return nil, false
		}
	default:
		data, err := json.Marshal(v)
		if err != nil || json.Unmarshal(data, &decoded) != nil {
			return nil, false
		}
	}
	if m, ok := decoded.(map[string]any); ok {
		outputs, has := m["outputs"]
		return outputs, has && outputs != nil
	}
	if arr, ok := decoded.([]any); ok {
		return arr, true
	}
	return nil, false
}

func (m *openaiResponsesModel) convertResponsesToolMessage(msg ToolMessage, msgIdx int, tools []Tool, hasProviderToolSearch bool, store *bool, consumed map[responsesContentCoord]bool) ([]any, []Warning, error) {
	var out []any
	var warnings []Warning
	droppedBreakpoint := false
	storeEnabled := store == nil || *store

	hasLocalShellTool := hasResponsesProviderTool(tools, "local_shell")
	hasShellTool := hasShellToolDeclared(tools)
	hasApplyPatchTool := hasResponsesProviderTool(tools, "apply_patch")
	hasComputerTool := hasResponsesProviderTool(tools, "computer")

	appendAdditionalTools := func(part ToolResultContent) {
		openaiOpts := partOpenAIOptions(part.ProviderOptions)
		var raw any
		if openaiOpts != nil {
			raw = openaiOpts["additionalTools"]
		}
		if raw == nil && part.ProviderMetadata != nil {
			if om, ok := part.ProviderMetadata["openai"].(map[string]any); ok {
				raw = om["additionalTools"]
			}
		}
		if raw == nil {
			return
		}
		if rawList, ok := schemaAsAnySlice(raw); ok && len(rawList) > 0 {
			out = append(out, map[string]any{
				"type":  "additional_tools",
				"role":  "developer",
				"tools": rawList,
			})
		}
	}

	// fillScalarOrContentOutput populates item["output"] from part.Output and
	// returns whether a prompt-cache breakpoint was dropped.
	fillScalarOrContentOutput := func(item map[string]any, part ToolResultContent) (bool, []Warning) {
		if part.Output.Type == "content" {
			contentParts, contentWarns := convertResponsesToolContentOutput(part, m.modelID)
			if contentParts != nil {
				item["output"] = contentParts
				return false, contentWarns
			}
			item["output"] = stringifyToolResult(part.Output)
			return false, contentWarns
		}
		item["output"] = stringifyToolResult(part.Output)
		return applyToolResultBreakpoint(item, part, m.modelID), nil
	}

	appendFunctionCallOutput := func(part ToolResultContent) {
		item := map[string]any{
			"type":    "function_call_output",
			"call_id": part.ToolCallID,
		}
		dropped, w := fillScalarOrContentOutput(item, part)
		warnings = append(warnings, w...)
		if dropped {
			droppedBreakpoint = true
		}
		if caller := responseToolCaller(part.ProviderOptions, part.ProviderMetadata); caller != nil {
			item["caller"] = caller
		}
		out = append(out, item)
		appendAdditionalTools(part)
	}

	for contentIdx, content := range msg.Content {
		part, ok := content.(ToolResultContent)
		if !ok {
			return nil, warnings, InvalidPromptError{Message: fmt.Sprintf("unsupported tool content type %T", content)}
		}
		if consumed != nil && consumed[responsesContentCoord{msgIdx: msgIdx, contentIdx: contentIdx}] {
			continue
		}
		if part.Output.Type == "tool-approval-response" {
			// Mapped separately for the Responses API; spec says the
			// mcp_approval_response item is added in the assistant
			// message conversion, not tool result.
			continue
		}
		// Skip execution-denied with approvalId: already handled via
		// mcp_approval_response.
		if part.Output.Type == "execution-denied" && toolResultApprovalID(part) != "" {
			continue
		}
		switch part.ToolName {
		case "local_shell":
			if hasLocalShellTool && part.Output.Type == "json" {
				item := map[string]any{
					"type":    "local_shell_call_output",
					"call_id": part.ToolCallID,
				}
				if payload := toolResultValueMap(part.Output); payload != nil {
					if v, ok := payload["output"]; ok && v != nil {
						item["output"] = v
					}
				}
				if _, has := item["output"]; !has {
					item["output"] = stringifyToolResult(part.Output)
				}
				out = append(out, item)
				continue
			}
			appendFunctionCallOutput(part)
		case "shell":
			if hasShellTool && (part.Output.Type == "json" || (part.Output.Type == "content" && buildShellCallOutputArray(part.Output) != nil)) {
				item := map[string]any{
					"type":    "shell_call_output",
					"call_id": part.ToolCallID,
				}
				if part.Output.Type == "json" {
					if payload := toolResultValueMap(part.Output); payload != nil {
						if rawOut, ok := payload["output"]; ok && rawOut != nil {
							item["output"] = mapShellOutputItems(rawOut)
							if mv := firstNonNilMapValue(payload, nil, "maxOutputLength", "max_output_length"); mv != nil {
								item["max_output_length"] = mv
							}
						}
					}
				}
				if _, has := item["output"]; !has {
					if arr := buildShellCallOutputArray(part.Output); arr != nil {
						item["output"] = arr
					} else {
						item["output"] = stringifyToolResult(part.Output)
					}
				}
				out = append(out, item)
				continue
			}
			appendFunctionCallOutput(part)
		case "apply_patch":
			if hasApplyPatchTool && part.Output.Type == "json" {
				status := "completed"
				outputVal := stringifyToolResult(part.Output)
				if payload := toolResultValueMap(part.Output); payload != nil {
					if st, ok := payload["status"].(string); ok && st != "" {
						status = st
					}
					if v, ok := payload["output"]; ok && v != nil {
						outputVal = v
					}
				}
				out = append(out, map[string]any{
					"type":    "apply_patch_call_output",
					"call_id": part.ToolCallID,
					"status":  status,
					"output":  outputVal,
				})
				continue
			}
			appendFunctionCallOutput(part)
		case "computer":
			if hasComputerTool && part.Output.Type == "json" {
				out = append(out, wireComputerCallOutput(part))
				continue
			}
			appendFunctionCallOutput(part)
		case "programmatic_tool_calling":
			out = append(out, wireProgramOutput(part))
		case "tool_search":
			if hasProviderToolSearch {
				toolsVal := part.Output.Value
				if payload := toolResultValueMap(part.Output); payload != nil {
					if v, ok := payload["tools"]; ok {
						toolsVal = v
					}
				}
				out = append(out, map[string]any{
					"type":      "tool_search_output",
					"execution": "client",
					"call_id":   part.ToolCallID,
					"status":    "completed",
					"tools":     toolsVal,
				})
				continue
			}
			appendFunctionCallOutput(part)
		default:
			if isCustomResponsesToolName(part.ToolName, tools) {
				item := map[string]any{
					"type":    "custom_tool_call_output",
					"call_id": part.ToolCallID,
				}
				dropped, w := fillScalarOrContentOutput(item, part)
				warnings = append(warnings, w...)
				if dropped {
					droppedBreakpoint = true
				}
				out = append(out, item)
				appendAdditionalTools(part)
				continue
			}
			if isWebSearchToolResultName(part.ToolName, tools) {
				if storeEnabled {
					// The stored web_search_call is already replayed via the
					// assistant's item_reference (or lives in the stored chain);
					// emitting another web_search_call or an orphan
					// function_call_output would duplicate/conflict with it.
					appendAdditionalTools(part)
					continue
				}
				itemID := responseItemIDFromMaps(part.ProviderOptions, part.ProviderMetadata)
				if itemID == "" {
					itemID = part.ToolCallID
				}
				if wsItem := convertWebSearchToolResultOutput(part.Output, itemID); wsItem != nil {
					out = append(out, wsItem)
					appendAdditionalTools(part)
					continue
				}
				warnings = append(warnings, Warning{
					Type:    "other",
					Message: "web_search tool result is not a valid JSON web_search output and was omitted because store=false",
				})
				appendAdditionalTools(part)
				continue
			}
			appendFunctionCallOutput(part)
		}
	}
	if droppedBreakpoint {
		warnings = append(warnings, responsesWarning("unsupported", "promptCacheBreakpoint",
			"This model does not support prompt cache breakpoints, so they were not sent."))
	}
	return out, warnings, nil
}

// applyToolResultBreakpoint forwards a prompt-cache-breakpoint marker from
// a scalar tool result's ProviderOptions["openai"] onto the wire output,
// unless the model is known not to support prompt cache breakpoints. It
// returns true when a breakpoint was omitted for model incompatibility.
func applyToolResultBreakpoint(item map[string]any, part ToolResultContent, modelID string) bool {
	if part.Output.Type == "content" {
		return false
	}
	openaiOpts := partOpenAIOptions(part.ProviderOptions)
	if openaiOpts == nil {
		return false
	}
	marker := responsesBreakpointMarker(openaiOpts)
	if marker == nil {
		return false
	}
	if !responsesSupportsPromptCacheBreakpoints(modelID) {
		return true
	}
	text, ok := item["output"].(string)
	if !ok {
		return false
	}
	item["output"] = []any{map[string]any{
		"type":                    "input_text",
		"text":                    text,
		"prompt_cache_breakpoint": marker,
	}}
	return false
}

// responsesSupportsPromptCacheBreakpoints mirrors upstream promptCache
// breakpoints capability gating: models known to predate GPT-5.6 do not
// support breakpoints; GPT-5.6+ and unknown/custom model IDs pass through.
func responsesSupportsPromptCacheBreakpoints(modelID string) bool {
	lower := normalizeModelIDForCapabilities(modelID)
	if lower == "" {
		return true
	}
	if strings.HasPrefix(lower, "gpt-4") {
		return false
	}
	if major, minor, ok := parseGptVersion(lower); ok {
		return major > 5 || (major == 5 && minor >= 6)
	}
	if _, ok := parseOSeriesVersion(lower); ok {
		return false
	}
	return true
}

func responsesBreakpointMarker(openaiOpts map[string]any) any {
	if v, ok := openaiOpts["promptCacheBreakpoint"]; ok && v != nil {
		return v
	}
	if v, ok := openaiOpts["breakpoint"]; ok && v != nil {
		return v
	}
	return nil
}

func stringifyToolResult(output ToolResultOutput) any {
	switch output.Type {
	case "text":
		if s, ok := output.Value.(string); ok {
			return s
		}
		return stringifyJSONValue(output.Value)
	case "error-text", "error-json":
		return stringifyJSONValue(map[string]any{"error": output.Value})
	case "execution-denied":
		if output.Reason != "" {
			return output.Reason
		}
		return "Tool call execution denied."
	case "json", "content":
		return stringifyJSONValue(output.Value)
	}
	return stringifyJSONValue(output.Value)
}

func buildShellCallOutputArray(output ToolResultOutput) []map[string]any {
	if output.Type != "content" {
		return nil
	}
	if arr, ok := output.Value.([]any); ok {
		out := make([]map[string]any, 0, len(arr))
		for _, item := range arr {
			if m, ok := item.(map[string]any); ok {
				out = append(out, m)
			}
		}
		return out
	}
	return nil
}

func (m *openaiResponsesModel) convertResponsesTools(tools []Tool) ([]map[string]any, []Warning, error) {
	var warnings []Warning
	var out []map[string]any
	caps := ModelCapabilitiesForID(m.modelID)
	for _, t := range tools {
		if t.Type == "function" {
			if openaiOpts, ok := t.ProviderOptions["openai"].(map[string]any); ok {
				if omit, ok := openaiOpts["omitFromRequestTools"].(bool); ok && omit {
					continue
				}
			}
			payload, warns, err := buildResponsesFunctionToolForCaps(t, caps.SupportsAsyncToolCalling)
			warnings = append(warnings, warns...)
			if err != nil {
				return nil, warnings, err
			}
			out = append(out, payload)
			continue
		}
		if t.Type == "provider" {
			payload, warns, err := buildResponsesProviderToolForCaps(t, caps.SupportsAsyncToolCalling)
			warnings = append(warnings, warns...)
			if err != nil {
				return nil, warnings, err
			}
			if payload == nil {
				continue
			}
			out = append(out, payload)
			continue
		}
		return nil, warnings, InvalidPromptError{Message: "unsupported tool type " + t.Type}
	}
	return out, warnings, nil
}

func buildResponsesFunctionTool(t Tool) (map[string]any, []Warning, error) {
	return buildResponsesFunctionToolForCaps(t, true)
}

func buildResponsesFunctionToolForCaps(t Tool, supportsAsyncToolCalling bool) (map[string]any, []Warning, error) {
	tool := map[string]any{
		"type": "function",
		"name": t.Name,
	}
	var warnings []Warning
	if t.Description != "" {
		tool["description"] = t.Description
	}
	// Upstream defaults Responses function tool strict mode to false; explicit
	// true requires parameters to be an object schema ({} when omitted).
	strict := false
	if t.Strict != nil {
		strict = *t.Strict
	}
	tool["strict"] = strict
	schema := t.InputSchema
	if schema != nil {
		if raw, err := json.Marshal(schema); err != nil || string(raw) == "null" {
			schema = nil
		}
	}
	if schema != nil {
		normalized, normWarns, err := normalizeOpenAIJSONSchema(schema)
		warnings = append(warnings, normWarns...)
		if err != nil {
			return nil, warnings, err
		}
		tool["parameters"] = normalized
	} else if strict {
		tool["parameters"] = map[string]any{}
	}
	if t.ProviderOptions != nil {
		if openaiOpts, ok := t.ProviderOptions["openai"].(map[string]any); ok {
			if v, ok := openaiOpts["deferLoading"].(bool); ok {
				tool["defer_loading"] = v
			}
			if v, ok := openaiOpts["allowedCallers"]; ok && v != nil {
				tool["allowed_callers"] = v
			}
			if v, ok := openaiOpts["outputSchema"]; ok && v != nil {
				normalizedOut, outWarns, err := normalizeOpenAIJSONSchema(v)
				warnings = append(warnings, outWarns...)
				if err != nil {
					return nil, warnings, err
				}
				tool["output_schema"] = normalizedOut
			}
			if av, ok := openaiOpts["async"].(bool); ok {
				if av && !supportsAsyncToolCalling {
					warnings = append(warnings, responsesWarning("unsupported",
						"async tool calling for \""+t.Name+"\"",
						"Async tool calling is only supported by GPT-6 and later models."))
				} else {
					tool["async"] = av
				}
			}
		}
	}
	return tool, warnings, nil
}

func buildResponsesProviderTool(t Tool) (map[string]any, []Warning, error) {
	return buildResponsesProviderToolForCaps(t, true)
}

func buildResponsesProviderToolForCaps(t Tool, supportsAsyncToolCalling bool) (map[string]any, []Warning, error) {
	if len(t.ID) < len("openai.")+1 || t.ID[:len("openai.")] != "openai." {
		return nil, nil, InvalidPromptError{Message: "provider tool ID must be openai.<kind>"}
	}
	kind := canonicalResponsesProviderToolKind(t.ID[len("openai."):])
	args, err := coerceProviderArgs(t.Args)
	if err != nil {
		return nil, nil, err
	}
	switch kind {
	case "file_search":
		tool := map[string]any{"type": "file_search"}
		if v, ok := stringSliceValue(firstPresentArg(args, "vectorStoreIDs", "vectorStoreIds", "vector_store_ids")); ok {
			tool["vector_store_ids"] = v
		}
		if v, ok := responsesUsageInt(firstPresentArg(args, "maxNumResults", "max_num_results")); ok {
			tool["max_num_results"] = v
		}
		if v, ok := schemaAsStringMap(args["ranking"]); ok && v != nil {
			ro := map[string]any{}
			if r, ok := v["ranker"]; ok && r != nil {
				ro["ranker"] = r
			}
			if st := firstPresentArg(v, "scoreThreshold", "score_threshold"); st != nil {
				ro["score_threshold"] = st
			}
			tool["ranking_options"] = ro
		}
		if v, ok := args["filters"]; ok {
			tool["filters"] = v
		}
		return tool, nil, nil
	case "web_search":
		tool := map[string]any{"type": "web_search"}
		if v, ok := args["externalWebAccess"].(bool); ok {
			tool["external_web_access"] = v
		}
		if v, ok := schemaAsStringMap(args["filters"]); ok && v != nil {
			tool["filters"] = normalizeWebSearchFilters(v)
		}
		if v, ok := args["searchContextSize"].(string); ok && v != "" {
			tool["search_context_size"] = v
		}
		if v, ok := schemaAsStringMap(args["userLocation"]); ok && v != nil {
			tool["user_location"] = v
		}
		if v, ok := stringSliceValue(firstPresentArg(args, "searchContentTypes", "search_content_types")); ok {
			tool["search_content_types"] = v
		}
		if v, ok := schemaAsStringMap(args["imageSettings"]); ok && v != nil {
			is := map[string]any{}
			if c, ok := v["caption"].(bool); ok {
				is["caption"] = c
			}
			if mr, ok := responsesUsageInt(firstPresentArg(v, "maxResults", "max_results")); ok {
				is["max_results"] = mr
			}
			if len(is) > 0 {
				tool["image_settings"] = is
			}
		}
		return tool, nil, nil
	case "web_search_preview":
		tool := map[string]any{"type": "web_search_preview"}
		if v, ok := args["searchContextSize"].(string); ok && v != "" {
			tool["search_context_size"] = v
		}
		if v, ok := schemaAsStringMap(args["userLocation"]); ok && v != nil {
			tool["user_location"] = v
		}
		return tool, nil, nil
	case "code_interpreter":
		tool := map[string]any{"type": "code_interpreter"}
		if c, ok := args["container"]; ok {
			tool["container"] = c
		}
		return tool, nil, nil
	case "image_generation":
		tool := map[string]any{"type": "image_generation"}
		for _, mapping := range []struct {
			wire, key string
		}{
			{"action", "action"},
			{"background", "background"},
			{"input_fidelity", "inputFidelity"},
			{"model", "model"},
			{"moderation", "moderation"},
			{"output_format", "outputFormat"},
			{"quality", "quality"},
			{"size", "size"},
		} {
			if v, ok := args[mapping.key].(string); ok && v != "" {
				tool[mapping.wire] = v
			}
		}
		if v, ok := responsesUsageInt(args["outputCompression"]); ok {
			tool["output_compression"] = v
		}
		if v, ok := schemaAsStringMap(args["inputImageMask"]); ok && v != nil {
			mask := map[string]any{}
			if fid, ok := firstPresentArg(v, "fileId", "file_id").(string); ok && fid != "" {
				mask["file_id"] = fid
			}
			if u, ok := firstPresentArg(v, "imageUrl", "image_url").(string); ok && u != "" {
				mask["image_url"] = u
			}
			tool["input_image_mask"] = mask
		}
		if v, ok := args["partialImages"]; ok {
			tool["partial_images"] = v
		}
		return tool, nil, nil
	case "local_shell":
		return map[string]any{"type": "local_shell"}, nil, nil
	case "shell":
		tool := map[string]any{"type": "shell"}
		if v, ok := args["environment"]; ok && v != nil {
			if env, ok := mapShellEnvironmentWire(v); ok {
				tool["environment"] = env
			}
		}
		return tool, nil, nil
	case "apply_patch":
		return map[string]any{"type": "apply_patch"}, nil, nil
	case "computer":
		tool := map[string]any{"type": "computer"}
		if v, ok := args["displayWidth"].(float64); ok {
			tool["display_width"] = int(v)
		} else if v, ok := args["displayWidth"].(int); ok {
			tool["display_width"] = v
		}
		if v, ok := args["displayHeight"].(float64); ok {
			tool["display_height"] = int(v)
		} else if v, ok := args["displayHeight"].(int); ok {
			tool["display_height"] = v
		}
		if v, ok := args["environment"].(string); ok && v != "" {
			tool["environment"] = v
		}
		return tool, nil, nil
	case "programmatic_tool_calling":
		return map[string]any{"type": "programmatic_tool_calling"}, nil, nil
	case "mcp":
		tunnelID, _ := args["tunnelId"].(string)
		serverURL, _ := args["serverUrl"].(string)
		connectorID, _ := args["connectorId"].(string)
		if tunnelID != "" && (serverURL != "" || connectorID != "") {
			return nil, nil, InvalidPromptError{Message: "mcp tunnelId cannot be combined with serverUrl or connectorId"}
		}
		tool := map[string]any{"type": "mcp"}
		if v, ok := args["serverLabel"].(string); ok && v != "" {
			tool["server_label"] = v
		}
		if v, ok := args["serverUrl"].(string); ok && v != "" {
			tool["server_url"] = v
		}
		if tunnelID != "" {
			tool["tunnel_id"] = tunnelID
		}
		var toolWarns []Warning
		if v, ok := args["allowedTools"]; ok {
			normalized, warns := normalizeMCPAllowedTools(v)
			toolWarns = append(toolWarns, warns...)
			if normalized != nil {
				tool["allowed_tools"] = normalized
			}
		}
		for _, key := range []string{"authorization", "connectorId", "headers", "requireApproval", "serverDescription"} {
			if v, ok := args[key]; ok && v != nil {
				tool[camelToSnake(key)] = v
			}
		}
		return tool, toolWarns, nil
	case "custom":
		nameVal := args["name"]
		if nameVal == nil || nameVal == "" {
			nameVal = t.Name
		}
		tool := map[string]any{"type": "custom", "name": nameVal}
		if v, ok := args["description"].(string); ok && v != "" {
			tool["description"] = v
		}
		if v, ok := args["format"]; ok {
			tool["format"] = v
		}
		var toolWarns []Warning
		if av, ok := args["async"].(bool); ok {
			nameStr, _ := nameVal.(string)
			if av && !supportsAsyncToolCalling {
				toolWarns = append(toolWarns, responsesWarning("unsupported",
					"async tool calling for \""+nameStr+"\"",
					"Async tool calling is only supported by GPT-6 and later models."))
			} else {
				tool["async"] = av
			}
		}
		return tool, toolWarns, nil
	case "tool_search":
		tool := map[string]any{"type": "tool_search"}
		if v, ok := args["execution"].(string); ok && v != "" {
			tool["execution"] = v
		}
		if v, ok := args["description"]; ok {
			tool["description"] = v
		}
		if v, ok := args["parameters"]; ok {
			tool["parameters"] = v
		}
		return tool, nil, nil
	default:
		return nil, nil, InvalidPromptError{Message: "unsupported provider tool kind " + kind}
	}
}

func firstPresentArg(m map[string]any, keys ...string) any {
	for _, k := range keys {
		if v, ok := m[k]; ok && v != nil {
			return v
		}
	}
	return nil
}

// mapShellEnvironmentWire converts a shell environment from SDK camelCase
// keys (type containerAuto/containerReference, containerId, fileIds,
// memoryLimit, networkPolicy.allowedDomains, skills, etc.) to wire shape.
func mapShellEnvironmentWire(v any) (map[string]any, bool) {
	m, ok := schemaAsStringMap(v)
	if !ok || m == nil {
		return nil, false
	}
	out := map[string]any{}
	typ, _ := m["type"].(string)
	switch typ {
	case "containerAuto", "container_auto":
		out["type"] = "container_auto"
	case "containerReference", "container_reference":
		out["type"] = "container_reference"
	case "", "local":
		if typ == "local" {
			out["type"] = "local"
		}
	default:
		out["type"] = typ
	}
	if cid := firstPresentArg(m, "containerId", "container_id"); cid != nil {
		out["container_id"] = cid
	}
	if fids := firstPresentArg(m, "fileIds", "file_ids"); fids != nil {
		out["file_ids"] = fids
	}
	if ml := firstPresentArg(m, "memoryLimit", "memory_limit"); ml != nil {
		out["memory_limit"] = ml
	}
	if np := firstPresentArg(m, "networkPolicy", "network_policy"); np != nil {
		if npm, ok := schemaAsStringMap(np); ok && npm != nil {
			policy := map[string]any{}
			if pt, ok := npm["type"].(string); ok && pt != "" {
				policy["type"] = pt
			}
			if ad := firstPresentArg(npm, "allowedDomains", "allowed_domains"); ad != nil {
				policy["allowed_domains"] = ad
			}
			if dd := firstPresentArg(npm, "deniedDomains", "denied_domains"); dd != nil {
				policy["denied_domains"] = dd
			}
			if bd := firstPresentArg(npm, "blockedDomains", "blocked_domains"); bd != nil {
				policy["blocked_domains"] = bd
			}
			if ds := firstPresentArg(npm, "domainSecrets", "domain_secrets"); ds != nil {
				policy["domain_secrets"] = ds
			}
			out["network_policy"] = policy
		}
	}
	if rawSkills, has := m["skills"]; has && rawSkills != nil {
		if list, ok := schemaAsAnySlice(rawSkills); ok {
			skills := make([]any, 0, len(list))
			for _, s := range list {
				sm, ok := schemaAsStringMap(s)
				if !ok {
					continue
				}
				switch t, _ := sm["type"].(string); t {
				case "skillReference", "skill_reference":
					sk := map[string]any{"type": "skill_reference"}
					skillID := firstPresentArg(sm, "skill_id", "skillId")
					if skillID == nil && sm["providerReference"] != nil {
						if ref := resolveProviderReferenceValue(sm["providerReference"]); ref != "" {
							skillID = ref
						}
					}
					if skillID != nil {
						sk["skill_id"] = skillID
					}
					ver := any("latest")
					if v, ok := sm["version"].(string); ok && v != "" {
						ver = v
					}
					sk["version"] = ver
					skills = append(skills, sk)
				case "inline":
					source, _ := schemaAsStringMap(sm["source"])
					mediaType := "application/zip"
					if source != nil {
						if mt, ok := firstPresentArg(source, "mediaType", "media_type").(string); ok && mt != "" {
							mediaType = mt
						}
					}
					var dataVal any
					if source != nil {
						dataVal = source["data"]
					}
					skills = append(skills, map[string]any{
						"type":        "inline",
						"name":        sm["name"],
						"description": sm["description"],
						"source": map[string]any{
							"type":       "base64",
							"media_type": mediaType,
							"data":       dataVal,
						},
					})
				default:
					// Local skill form ({name, description, path}).
					skills = append(skills, sm)
				}
			}
			out["skills"] = skills
		}
	} else if localSkills, has := m["localSkills"]; has && localSkills != nil {
		out["skills"] = localSkills
	}
	return out, true
}

// normalizeMCPAllowedTools normalizes the MCP allowedTools argument into
// wire shape: either a plain array of tool names, or
// {"tool_names": [...]}. It accepts []string / []any slices as well as
// struct / map forms carrying tool_names (or toolNames). Unrecognized
// shapes are omitted with a warning instead of passing through.
// Returned slices are copies, never aliases of the caller's input.
func normalizeMCPAllowedTools(v any) (any, []Warning) {
	unrecognized := []Warning{{Type: "other", Message: "ignoring unsupported allowedTools value; omitting allowed_tools"}}
	if v == nil {
		return nil, nil
	}
	if names, ok := stringSliceValue(v); ok {
		return append(make([]string, 0, len(names)), names...), nil
	}
	var m map[string]any
	switch t := v.(type) {
	case map[string]any:
		m = t
	default:
		raw, err := json.Marshal(v)
		if err != nil {
			return nil, unrecognized
		}
		var decoded map[string]any
		if err := json.Unmarshal(raw, &decoded); err != nil {
			return nil, unrecognized
		}
		m = decoded
	}
	out := map[string]any{}
	for _, key := range []string{"tool_names", "toolNames"} {
		if names, ok := m[key]; ok {
			if list, ok := stringSliceValue(names); ok {
				out["tool_names"] = append(make([]string, 0, len(list)), list...)
				break
			}
		}
	}
	for _, key := range []string{"readOnly", "read_only"} {
		if ro, ok := m[key].(bool); ok {
			out["read_only"] = ro
			break
		}
	}
	if len(out) == 0 {
		return nil, unrecognized
	}
	return out, nil
}

// normalizeWebSearchFilters maps the SDK's camelCase web_search filter
// keys to the API's snake_case wire names (allowed_domains,
// blocked_domains). Maps carrying neither key pass through untouched.
func normalizeWebSearchFilters(m map[string]any) map[string]any {
	allowed, hasAllowed := webSearchFilterList(m, "allowedDomains", "allowed_domains")
	blocked, hasBlocked := webSearchFilterList(m, "blockedDomains", "blocked_domains")
	if !hasAllowed && !hasBlocked {
		return m
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	if hasAllowed {
		out["allowed_domains"] = allowed
		delete(out, "allowedDomains")
	}
	if hasBlocked {
		out["blocked_domains"] = blocked
		delete(out, "blockedDomains")
	}
	return out
}

// webSearchFilterList returns the string list under the first present key.
func webSearchFilterList(m map[string]any, keys ...string) ([]string, bool) {
	for _, k := range keys {
		if v, ok := m[k]; ok {
			if list, ok := stringSliceValue(v); ok {
				return list, true
			}
		}
	}
	return nil, false
}

// stringSliceValue returns v as a []string when v is a slice or array of
// strings ([]string or []any with all-string elements).
func stringSliceValue(v any) ([]string, bool) {
	switch t := v.(type) {
	case []string:
		return t, true
	case []any:
		out := make([]string, 0, len(t))
		for _, x := range t {
			s, ok := x.(string)
			if !ok {
				return nil, false
			}
			out = append(out, s)
		}
		return out, true
	}
	return nil, false
}

func camelToSnake(s string) string {
	var b strings.Builder
	for i, r := range s {
		if i > 0 && r >= 'A' && r <= 'Z' {
			b.WriteByte('_')
		}
		if r >= 'A' && r <= 'Z' {
			b.WriteRune(r + 32)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// ensure encoding/json is referenced
var _ = json.RawMessage(nil)

// coerceProviderArgs normalizes a tool's Args into a map[string]any. It
// accepts either an already-decoded map, a JSON-encoded string, or a
// typed struct (e.g. FileSearchArgs) produced by the openai/tools
// subpackage factories. Typed structs are converted via a JSON
// round-trip, so the resulting keys are the JSON field names (which
// match the openaicompatible convention).
func coerceProviderArgs(args any) (map[string]any, error) {
	if args == nil {
		return map[string]any{}, nil
	}
	switch v := args.(type) {
	case map[string]any:
		return v, nil
	case map[string]string:
		out := make(map[string]any, len(v))
		for k, val := range v {
			out[k] = val
		}
		return out, nil
	case string:
		var m map[string]any
		if err := json.Unmarshal([]byte(v), &m); err != nil {
			return nil, InvalidPromptError{Message: "tool Args string is not valid JSON: " + err.Error()}
		}
		return m, nil
	default:
		raw, err := json.Marshal(args)
		if err != nil {
			return nil, InvalidPromptError{Message: "tool Args not marshalable: " + err.Error()}
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			return nil, InvalidPromptError{Message: "tool Args not unmarshalable as object: " + err.Error()}
		}
		return m, nil
	}
}

// buildAutoInclude returns the SDK-auto-added include values based on
// the request context: logprobs (when logprobs requested), web-search
// sources (when web_search tool is present), code-interpreter outputs
// (when code_interpreter tool is present), and reasoning.encrypted_content
// (when store=false for a reasoning model).
func buildAutoInclude(chatOptions map[string]any, tools []Tool, store *bool, reasoningCap ...bool) []string {
	var out []string
	isReasoning := len(reasoningCap) > 0 && reasoningCap[0]
	if v, ok := chatOptions["logprobs"]; ok {
		switch lv := v.(type) {
		case bool:
			if lv {
				out = append(out, "message.output_text.logprobs")
			}
		case int, int64, float64:
			out = append(out, "message.output_text.logprobs")
		}
	}
	hasWebSearch := false
	hasImageWebSearch := false
	hasCodeInterpreter := false
	for _, t := range tools {
		kind, ok := responsesProviderToolKind(t)
		if !ok {
			continue
		}
		switch kind {
		case "web_search", "web_search_preview":
			hasWebSearch = true
			if kind == "web_search" {
				if args, err := coerceProviderArgs(t.Args); err == nil {
					if types, ok := stringSliceValue(firstPresentArg(args, "searchContentTypes", "search_content_types")); ok && slices.Contains(types, "image") {
						hasImageWebSearch = true
					}
				}
			}
		case "code_interpreter":
			hasCodeInterpreter = true
		}
	}
	includeWebSources := true
	if v, ok := chatOptions["includeWebSearchSources"].(bool); ok && !v {
		includeWebSources = false
	}
	if hasWebSearch && includeWebSources {
		out = append(out, "web_search_call.action.sources")
	}
	if hasImageWebSearch {
		out = append(out, "web_search_call.results")
	}
	if hasCodeInterpreter {
		out = append(out, "code_interpreter_call.outputs")
	}
	if store != nil && !*store && isReasoning {
		// Encrypted reasoning content is needed when store=false to round-trip
		// reasoning models.
		out = append(out, "reasoning.encrypted_content")
	}
	return out
}

// mergeIncludes returns the union of include values, preserving order,
// without duplicates.
func mergeIncludes(a, b []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(a)+len(b))
	for _, s := range a {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, s := range b {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

// dropUnencryptedReasoning removes reasoning items that have no
// encrypted_content and reports whether any were dropped.
func dropUnencryptedReasoning(input []any) ([]any, bool) {
	dropped := false
	out := make([]any, 0, len(input))
	for _, item := range input {
		m, ok := item.(map[string]any)
		if !ok {
			out = append(out, item)
			continue
		}
		if t, _ := m["type"].(string); t == "reasoning" {
			if _, has := m["encrypted_content"]; !has {
				dropped = true
				continue
			}
		}
		out = append(out, item)
	}
	return out, dropped
}

func partOpenAIOptions(provOpts ProviderMetadata) map[string]any {
	if provOpts == nil {
		return nil
	}
	for _, key := range []string{"openai", "openai-compatible", "openaiCompatible"} {
		if m, ok := provOpts[key].(map[string]any); ok {
			return m
		}
	}
	return nil
}

func responsesStringSlice(v any) ([]string, bool) {
	switch t := v.(type) {
	case []string:
		return append([]string(nil), t...), true
	case []any:
		out := make([]string, 0, len(t))
		for _, x := range t {
			s, ok := x.(string)
			if !ok {
				return nil, false
			}
			out = append(out, s)
		}
		return out, true
	}
	return nil, false
}

func hasSystemMessageControls(sm SystemMessage) bool {
	openaiOpts := partOpenAIOptions(sm.ProviderOptions)
	if openaiOpts == nil {
		return false
	}
	return openaiOpts["reasoningEffortUpdate"] != nil ||
		openaiOpts["textFormatUpdate"] != nil ||
		openaiOpts["additionalTools"] != nil
}

func isResponsesReasoningEffortUpdateValue(e string) bool {
	switch e {
	case "none", "low", "medium", "high", "xhigh", "max":
		return true
	}
	return false
}

func responsesConfigUpdateUnsupportedReason(caps Capabilities, chatOptions map[string]any) string {
	if !caps.SupportsConfigurationUpdate {
		return "Configuration updates are only supported by GPT-6 and later models"
	}
	if mode, _ := chatOptions["reasoningMode"].(string); mode == "pro" {
		return "Configuration updates require standard reasoning mode without automatic compaction or automatic truncation"
	}
	if v, ok := chatOptions["contextManagement"]; ok && v != nil {
		return "Configuration updates require standard reasoning mode without automatic compaction or automatic truncation"
	}
	if trunc, _ := chatOptions["truncation"].(string); trunc == "auto" {
		return "Configuration updates require standard reasoning mode without automatic compaction or automatic truncation"
	}
	return ""
}

func responsesUpdateEffortUnsupportedReason(modelID, effort string, supported []string) string {
	if effort == "" || supported == nil {
		return ""
	}
	for _, s := range supported {
		if s == effort {
			return ""
		}
	}
	return fmt.Sprintf("%s only supports the following reasoning efforts: %s", modelID, strings.Join(supported, ", "))
}

// resolveResponsesEffort resolves reasoning effort per upstream
// resolveOpenAIReasoningEffort / mapReasoningToProviderEffort:
// providerOptions reasoningEffort wins verbatim; otherwise the top-level
// reasoning effort maps to the closest supported effort (never rounding down
// into "none" for a non-none effort, and unsupported "none" mapping to the
// lowest supported effort), or passes through unchanged when supported is nil.
func resolveResponsesEffort(chatOptions map[string]any, reasoning *ReasoningConfig, supported []string) (string, bool, []Warning) {
	if pe, ok := chatOptions["reasoningEffort"].(string); ok && pe != "" {
		return pe, true, nil
	}
	if reasoning == nil || reasoning.Effort == nil {
		return "", false, nil
	}
	req := *reasoning.Effort
	if req == "" || req == "provider-default" {
		return "", false, nil
	}
	if supported == nil {
		return req, true, nil
	}
	levels := []string{"minimal", "low", "medium", "high", "xhigh", "max"}
	idx := -1
	for i, l := range levels {
		if l == req {
			idx = i
			break
		}
	}
	candidates := []string{req}
	upper := idx
	if upper < 0 {
		upper = 0
	}
	for i := upper - 1; i >= 0; i-- {
		candidates = append(candidates, levels[i])
	}
	lowerStart := idx + 1
	if lowerStart < 0 {
		lowerStart = 0
	}
	for i := lowerStart; i < len(levels); i++ {
		candidates = append(candidates, levels[i])
	}
	supportedSet := make(map[string]bool, len(supported))
	for _, s := range supported {
		supportedSet[s] = true
	}
	mapped := ""
	for _, c := range candidates {
		if supportedSet[c] {
			mapped = c
			break
		}
	}
	if mapped == "" {
		return "", false, []Warning{responsesWarning("unsupported", "reasoning",
			fmt.Sprintf("reasoning %q is not supported by this model.", req))}
	}
	if mapped != req {
		return mapped, true, []Warning{responsesWarning("compatibility", "reasoning",
			fmt.Sprintf("reasoning %q is not directly supported by this model. mapped to effort %q.", req, mapped))}
	}
	return mapped, true, nil
}

func normalizeResponsesPromptCacheOptions(v any) map[string]any {
	m, ok := schemaAsStringMap(v)
	if !ok || m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, val := range m {
		if k == "comparisonResponseId" || k == "comparison_response_id" || val == nil {
			continue
		}
		out[k] = val
	}
	if cid := firstNonNilMapValue(m, nil, "comparisonResponseId", "comparison_response_id"); cid != nil {
		out["comparison_response_id"] = cid
	}
	return out
}

func normalizeResponsesTextFormat(raw any) (map[string]any, []Warning, error) {
	m, ok := schemaAsStringMap(raw)
	if !ok || m == nil {
		return nil, nil, nil
	}
	typ, _ := m["type"].(string)
	switch typ {
	case "text":
		return map[string]any{"type": "text"}, nil, nil
	case "json_schema":
		name, _ := m["name"].(string)
		schemaVal, hasSchema := m["schema"]
		if name == "" || !hasSchema || schemaVal == nil {
			return nil, nil, nil
		}
		normSchema, warns, err := normalizeOpenAIJSONSchema(schemaVal)
		if err != nil {
			return nil, warns, err
		}
		format := map[string]any{
			"type":   "json_schema",
			"name":   name,
			"schema": normSchema,
		}
		if d, ok := m["description"]; ok && d != nil {
			format["description"] = d
		}
		if s, ok := m["strict"]; ok && s != nil {
			format["strict"] = s
		}
		return format, warns, nil
	}
	return nil, nil, nil
}

func normalizeResponsesContextManagement(v any) any {
	list, ok := schemaAsAnySlice(v)
	if !ok {
		return v
	}
	out := make([]any, 0, len(list))
	for _, item := range list {
		m, ok := schemaAsStringMap(item)
		if !ok || m == nil {
			out = append(out, item)
			continue
		}
		entry := map[string]any{}
		for k, val := range m {
			if k == "compactThreshold" || k == "compact_threshold" {
				continue
			}
			entry[k] = val
		}
		if ct := firstPresentArg(m, "compactThreshold", "compact_threshold"); ct != nil {
			entry["compact_threshold"] = ct
		}
		out = append(out, entry)
	}
	return out
}

func responsesItemIsClientToolCall(item map[string]any) bool {
	if item == nil {
		return false
	}
	t, _ := item["type"].(string)
	switch t {
	case "function_call", "custom_tool_call", "apply_patch_call":
		return true
	case "computer_call":
		callID, _ := item["call_id"].(string)
		return callID != ""
	case "tool_search_call":
		callID, _ := item["call_id"].(string)
		return item["execution"] != "server" && callID != ""
	}
	return false
}

func stringifyResponsesToolCallArguments(input json.RawMessage) string {
	s := string(input)
	if json.Valid([]byte(s)) {
		return s
	}
	return stringifyJSONValue(s)
}

func responseAsyncOption(provOpts, provMeta ProviderMetadata) (any, bool) {
	if om := partOpenAIOptions(provOpts); om != nil {
		if b, ok := om["async"].(bool); ok {
			return b, true
		}
	}
	if om := partOpenAIOptions(provMeta); om != nil {
		if b, ok := om["async"].(bool); ok {
			return b, true
		}
	}
	return nil, false
}

func isProgramToolCaller(provOpts, provMeta ProviderMetadata) bool {
	if caller := responseToolCaller(provOpts, provMeta); caller != nil {
		if t, _ := caller["type"].(string); t == "program" {
			return true
		}
	}
	for _, m := range []map[string]any{partOpenAIOptions(provOpts), partOpenAIOptions(provMeta)} {
		if m == nil {
			continue
		}
		if cm, ok := m["caller"].(map[string]any); ok {
			if t, _ := cm["type"].(string); t == "program" {
				return true
			}
		}
	}
	return false
}

func isCodeInterpreterToolCall(call ToolCallContent, tools []Tool) bool {
	if call.ToolName == "code_interpreter" {
		return true
	}
	for _, t := range tools {
		if kind, ok := responsesProviderToolKind(t); !ok || kind != "code_interpreter" {
			continue
		}
		name := t.Name
		if args, err := coerceProviderArgs(t.Args); err == nil {
			if n, ok := args["name"].(string); ok && n != "" {
				name = n
			}
		}
		if name == call.ToolName {
			return true
		}
	}
	return false
}

func isCustomResponsesToolName(toolName string, tools []Tool) bool {
	for _, t := range tools {
		if kind, ok := responsesProviderToolKind(t); !ok || kind != "custom" {
			continue
		}
		name := t.Name
		if args, err := coerceProviderArgs(t.Args); err == nil {
			if n, ok := args["name"].(string); ok && n != "" {
				name = n
			}
		}
		if name == toolName && name != "" {
			return true
		}
	}
	return false
}

func isWebSearchToolResultName(toolName string, tools []Tool) bool {
	if toolName == "web_search" || toolName == "web_search_preview" {
		return true
	}
	for _, t := range tools {
		kind, ok := responsesProviderToolKind(t)
		if !ok || (kind != "web_search" && kind != "web_search_preview") {
			continue
		}
		name := t.Name
		if name == "" {
			name = kind
		}
		if name == toolName {
			return true
		}
	}
	return false
}

func mapShellCallInput(item map[string]any) map[string]any {
	inputMap := map[string]any{}
	if action, ok := schemaAsStringMap(item["action"]); ok {
		for k, v := range action {
			inputMap[k] = v
		}
		if v, ok := action["timeout_ms"]; ok && v != nil {
			inputMap["timeoutMs"] = v
		}
		if v, ok := action["max_output_length"]; ok && v != nil {
			inputMap["maxOutputLength"] = v
		}
	}
	if v, ok := item["max_output_length"]; ok && v != nil {
		inputMap["maxOutputLength"] = v
	}
	return inputMap
}

func mapShellOutputItems(raw any) any {
	arr, ok := schemaAsAnySlice(raw)
	if !ok {
		return raw
	}
	out := make([]any, 0, len(arr))
	for _, item := range arr {
		im, ok := schemaAsStringMap(item)
		if !ok {
			continue
		}
		entry := make(map[string]any, len(im))
		for k, v := range im {
			entry[k] = v
		}
		if oc, ok := schemaAsStringMap(im["outcome"]); ok {
			ocOut := map[string]any{"type": oc["type"]}
			if t, _ := oc["type"].(string); t == "exit" {
				if ec := firstNonNilMapValue(oc, nil, "exit_code", "exitCode"); ec != nil {
					ocOut["exit_code"] = ec
				}
			}
			entry["outcome"] = ocOut
		}
		out = append(out, entry)
	}
	return out
}

func mapWebSearchResultsSDK(results []any) []any {
	if results == nil {
		return nil
	}
	out := make([]any, 0, len(results))
	for _, r := range results {
		rm, ok := schemaAsStringMap(r)
		if !ok {
			continue
		}
		typ, _ := rm["type"].(string)
		switch typ {
		case "image_result", "imageResult":
			entry := map[string]any{
				"type":             "imageResult",
				"imageUrl":         firstNonNilMapValue(rm, nil, "imageUrl", "image_url"),
				"sourceWebsiteUrl": firstNonNilMapValue(rm, nil, "sourceWebsiteUrl", "source_website_url"),
			}
			for _, pair := range [][2]string{
				{"thumbnailUrl", "thumbnail_url"},
				{"caption", "caption"},
				{"imageWidth", "image_width"},
				{"imageHeight", "image_height"},
				{"thumbnailWidth", "thumbnail_width"},
				{"thumbnailHeight", "thumbnail_height"},
			} {
				if v := firstNonNilMapValue(rm, nil, pair[0], pair[1]); v != nil {
					entry[pair[0]] = v
				}
			}
			out = append(out, entry)
		case "text_result", "textResult":
			entry := map[string]any{"type": "textResult"}
			for _, k := range []string{"url", "title", "snippet"} {
				if v, ok := rm[k]; ok && v != nil {
					entry[k] = v
				}
			}
			out = append(out, entry)
		}
	}
	return out
}

func webSearchResultsToWire(results []any) []any {
	if results == nil {
		return nil
	}
	out := make([]any, 0, len(results))
	for _, r := range results {
		rm, ok := schemaAsStringMap(r)
		if !ok {
			continue
		}
		typ, _ := rm["type"].(string)
		switch typ {
		case "imageResult", "image_result":
			entry := map[string]any{
				"type":               "image_result",
				"image_url":          firstNonNilMapValue(rm, nil, "imageUrl", "image_url"),
				"source_website_url": firstNonNilMapValue(rm, nil, "sourceWebsiteUrl", "source_website_url"),
			}
			for _, pair := range [][2]string{
				{"thumbnail_url", "thumbnailUrl"},
				{"caption", "caption"},
				{"image_width", "imageWidth"},
				{"image_height", "imageHeight"},
				{"thumbnail_width", "thumbnailWidth"},
				{"thumbnail_height", "thumbnailHeight"},
			} {
				if v := firstNonNilMapValue(rm, nil, pair[0], pair[1]); v != nil {
					entry[pair[0]] = v
				}
			}
			out = append(out, entry)
		case "textResult", "text_result":
			entry := map[string]any{"type": "text_result"}
			for _, k := range []string{"url", "title", "snippet"} {
				if v, ok := rm[k]; ok && v != nil {
					entry[k] = v
				}
			}
			out = append(out, entry)
		}
	}
	return out
}

func mapWebSearchOutputSDK(item map[string]any) map[string]any {
	var mappedResults []any
	if rawResults, ok := item["results"].([]any); ok {
		mappedResults = mapWebSearchResultsSDK(rawResults)
	}
	actionRaw, hasAction := item["action"].(map[string]any)
	if !hasAction || actionRaw == nil {
		out := map[string]any{}
		if mappedResults != nil {
			out["results"] = mappedResults
		}
		return out
	}
	actionType, _ := actionRaw["type"].(string)
	out := map[string]any{}
	switch actionType {
	case "search":
		act := map[string]any{"type": "search"}
		if q, ok := actionRaw["query"]; ok && q != nil {
			act["query"] = q
		}
		if qs, ok := actionRaw["queries"]; ok && qs != nil {
			act["queries"] = qs
		}
		out["action"] = act
		if sources, ok := actionRaw["sources"]; ok && sources != nil {
			out["sources"] = sources
		}
	case "open_page":
		out["action"] = map[string]any{"type": "openPage", "url": actionRaw["url"]}
	case "find_in_page":
		out["action"] = map[string]any{"type": "findInPage", "url": actionRaw["url"], "pattern": actionRaw["pattern"]}
	default:
		if mappedResults != nil {
			out["results"] = mappedResults
		}
		return out
	}
	if mappedResults != nil {
		out["results"] = mappedResults
	}
	return out
}

func convertWebSearchToolResultOutput(output ToolResultOutput, id string) map[string]any {
	if output.Type != "json" {
		return nil
	}
	val := toolResultValueMap(output)
	if val == nil {
		return nil
	}
	var action map[string]any
	if actionRaw, ok := val["action"]; ok && actionRaw != nil {
		action, _ = schemaAsStringMap(actionRaw)
	}
	var mappedResults []any
	hasResultsKey := false
	if rawResults, ok := val["results"]; ok && rawResults != nil {
		if list, ok := schemaAsAnySlice(rawResults); ok {
			hasResultsKey = true
			mappedResults = webSearchResultsToWire(list)
		}
	}
	if action == nil {
		if hasResultsKey && mappedResults != nil {
			return map[string]any{
				"type":    "web_search_call",
				"id":      id,
				"status":  "completed",
				"results": mappedResults,
			}
		}
		return nil
	}
	actionType, _ := action["type"].(string)
	item := map[string]any{
		"type":   "web_search_call",
		"id":     id,
		"status": "completed",
	}
	switch actionType {
	case "search":
		act := map[string]any{"type": "search"}
		if q, ok := action["query"]; ok && q != nil {
			act["query"] = q
		}
		if qs, ok := action["queries"]; ok && qs != nil {
			act["queries"] = qs
		}
		sources := val["sources"]
		if sources == nil {
			sources = action["sources"]
		}
		if sources != nil {
			act["sources"] = sources
		}
		item["action"] = act
	case "openPage", "open_page":
		item["action"] = map[string]any{"type": "open_page", "url": action["url"]}
	case "findInPage", "find_in_page":
		item["action"] = map[string]any{"type": "find_in_page", "url": action["url"], "pattern": action["pattern"]}
	default:
		return nil
	}
	if hasResultsKey && mappedResults != nil {
		item["results"] = mappedResults
	}
	return item
}

func resolveProviderReferenceValue(ref any) string {
	switch v := ref.(type) {
	case string:
		return v
	case map[string]any:
		if openaiRef, ok := v["openai"]; ok {
			if id := resolveProviderReferenceValue(openaiRef); id != "" {
				return id
			}
		}
		for _, k := range []string{"fileId", "file_id", "id", "reference"} {
			if sub, ok := v[k]; ok {
				if id := resolveProviderReferenceValue(sub); id != "" {
					return id
				}
			}
		}
	case map[string]string:
		if s := v["openai"]; s != "" {
			return s
		}
	}
	return ""
}

func convertResponsesToolContentOutput(part ToolResultContent, modelID string) ([]any, []Warning) {
	rawList, ok := schemaAsAnySlice(part.Output.Value)
	if !ok {
		return nil, []Warning{{Type: "other", Message: "unsupported tool content output value; expected an array"}}
	}
	supportsBP := responsesSupportsPromptCacheBreakpoints(modelID)
	out := make([]any, 0, len(rawList))
	droppedBP := false
	var warnings []Warning
	warnDropped := func(msg string) {
		warnings = append(warnings, Warning{Type: "other", Message: msg})
	}

	appendWithBP := func(entry map[string]any, bpMarker any) {
		if bpMarker != nil {
			entry["prompt_cache_breakpoint"] = bpMarker
		}
		out = append(out, entry)
	}

	for _, rawItem := range rawList {
		var m map[string]any
		switch v := rawItem.(type) {
		case map[string]any:
			m = v
		case FileContent:
			m = map[string]any{
				"type":            "file",
				"mediaType":       v.MediaType,
				"filename":        v.Filename,
				"data":            v.Data,
				"providerOptions": v.ProviderOptions,
			}
		case TextContent:
			m = map[string]any{
				"type":            "text",
				"text":            v.Text,
				"providerOptions": v.ProviderOptions,
			}
		default:
			warnDropped(fmt.Sprintf("unsupported tool content part type %T", rawItem))
			continue
		}

		typ, _ := m["type"].(string)
		itemOpts, _ := schemaAsStringMap(m["providerOptions"])
		if itemOpts == nil {
			itemOpts, _ = schemaAsStringMap(m["ProviderOptions"])
		}
		openaiItemOpts := partOpenAIOptions(ProviderMetadata(itemOpts))
		var bpMarker any
		if openaiItemOpts != nil {
			bpMarker = responsesBreakpointMarker(openaiItemOpts)
		}
		if bpMarker != nil {
			if supportsBP {
				// keep marker
			} else {
				droppedBP = true
				bpMarker = nil
			}
		}

		if typ == "text" {
			text, _ := m["text"].(string)
			appendWithBP(map[string]any{"type": "input_text", "text": text}, bpMarker)
			continue
		}

		mediaType, _ := m["mediaType"].(string)
		if mediaType == "" {
			mediaType, _ = m["media_type"].(string)
		}
		filename, _ := m["filename"].(string)
		isImage := strings.HasPrefix(mediaType, "image/") || typ == "input_image" || typ == "image"
		imageDetail := ""
		if openaiItemOpts != nil {
			imageDetail, _ = openaiItemOpts["imageDetail"].(string)
		}
		if imageDetail == "" {
			imageDetail, _ = m["detail"].(string)
		}

		makeImageURL := func(imageURL string) map[string]any {
			entry := map[string]any{"type": "input_image", "image_url": imageURL}
			if imageDetail != "" {
				entry["detail"] = imageDetail
			}
			return entry
		}
		makeImageFileID := func(id string) map[string]any {
			entry := map[string]any{"type": "input_image", "file_id": id}
			if imageDetail != "" {
				entry["detail"] = imageDetail
			}
			return entry
		}

		// Uploaded-file reference.
		if fileID := resolveToolContentReference(m, openaiItemOpts); fileID != "" {
			if isImage {
				appendWithBP(makeImageFileID(fileID), bpMarker)
			} else {
				appendWithBP(map[string]any{"type": "input_file", "file_id": fileID}, bpMarker)
			}
			continue
		}

		// Already wire-shaped input_image / input_file URL or file_data items.
		if typ == "input_image" || typ == "image" {
			if imageURL, ok := m["image_url"].(string); ok && imageURL != "" {
				appendWithBP(makeImageURL(imageURL), bpMarker)
				continue
			}
			if u, ok := m["image_url"].(*url.URL); ok && u != nil {
				appendWithBP(makeImageURL(u.String()), bpMarker)
				continue
			}
			warnDropped("unsupported input_image tool content part: missing image_url or file_id")
			continue
		}
		if typ == "input_file" {
			if fileURL, ok := m["file_url"].(string); ok && fileURL != "" {
				appendWithBP(map[string]any{"type": "input_file", "file_url": fileURL}, bpMarker)
				continue
			}
			if u, ok := m["file_url"].(*url.URL); ok && u != nil {
				appendWithBP(map[string]any{"type": "input_file", "file_url": u.String()}, bpMarker)
				continue
			}
			if fd, ok := m["file_data"].(string); ok && fd != "" {
				fn := filename
				if fn == "" {
					fn = "data"
				}
				appendWithBP(map[string]any{"type": "input_file", "filename": fn, "file_data": fd}, bpMarker)
				continue
			}
			warnDropped("unsupported input_file tool content part: missing file_url or file_id")
			continue
		}
		if typ != "file" {
			warnDropped(fmt.Sprintf("unsupported tool content part type: %s", typ))
			continue
		}

		appendURL := func(rawURL string) {
			if rawURL == "" {
				warnDropped("unsupported file tool content part: empty URL")
				return
			}
			if isImage {
				appendWithBP(makeImageURL(rawURL), bpMarker)
			} else {
				appendWithBP(map[string]any{"type": "input_file", "file_url": rawURL}, bpMarker)
			}
		}
		appendBase64 := func(b64 string, mime string) {
			if b64 == "" {
				warnDropped("unsupported file tool content part: empty data")
				return
			}
			if strings.HasPrefix(b64, "data:") {
				if idx := strings.IndexByte(b64, ','); idx > 0 {
					header := b64[:idx]
					if mime == "" {
						mime = strings.TrimSuffix(strings.TrimPrefix(header, "data:"), ";base64")
					}
					b64 = b64[idx+1:]
				}
			}
			if mime == "" {
				if isImage {
					mime = "image/jpeg"
				} else {
					mime = "application/octet-stream"
				}
			}
			if isImage {
				appendWithBP(makeImageURL("data:"+mime+";base64,"+b64), bpMarker)
			} else {
				fn := filename
				if fn == "" {
					fn = "data"
				}
				appendWithBP(map[string]any{"type": "input_file", "filename": fn, "file_data": "data:" + mime + ";base64," + b64}, bpMarker)
			}
		}
		base64String := func(v any) (string, bool) {
			switch b := v.(type) {
			case string:
				return b, b != ""
			case []byte:
				return base64.StdEncoding.EncodeToString(b), len(b) > 0
			}
			return "", false
		}

		dataVal := m["data"]
		if dataVal == nil {
			dataVal = m["Data"]
		}
		switch dv := dataVal.(type) {
		case *url.URL:
			if dv != nil {
				appendURL(dv.String())
			} else {
				warnDropped("unsupported file tool content part: nil URL")
			}
		case string:
			if strings.HasPrefix(dv, "http://") || strings.HasPrefix(dv, "https://") {
				appendURL(dv)
			} else if dv != "" {
				appendBase64(dv, mediaType)
			} else {
				warnDropped("unsupported file tool content part: empty data string")
			}
		case []byte:
			appendBase64(base64.StdEncoding.EncodeToString(dv), mediaType)
		default:
			if dm, ok := schemaAsStringMap(dataVal); ok && dm != nil {
				switch dt, _ := dm["type"].(string); dt {
				case "url":
					urlStr, _ := dm["url"].(string)
					appendURL(urlStr)
				case "data":
					if b64, ok := base64String(dm["data"]); ok {
						appendBase64(b64, mediaType)
					} else {
						warnDropped("unsupported file tool content part data: expected base64 string or []byte")
					}
				default:
					warnDropped(fmt.Sprintf("unsupported file tool content part data type: %s", dt))
				}
			} else {
				warnDropped(fmt.Sprintf("unsupported file tool content part data type %T", dataVal))
			}
		}
	}
	if len(out) == 0 {
		out = nil
	}
	if droppedBP {
		warnings = append(warnings, responsesWarning("unsupported", "promptCacheBreakpoint",
			"This model does not support prompt cache breakpoints, so they were not sent."))
	}
	return out, warnings
}

func resolveToolContentReference(m map[string]any, openaiItemOpts map[string]any) string {
	lookupOptsRef := func() string {
		if openaiItemOpts == nil {
			return ""
		}
		return resolveProviderReferenceValue(openaiItemOpts["reference"])
	}
	dataVal := m["data"]
	if dataVal == nil {
		dataVal = m["Data"]
	}
	if s, ok := dataVal.(string); ok && s == "reference" {
		if id := lookupOptsRef(); id != "" {
			return id
		}
		if ref := m["reference"]; ref != nil {
			if id := resolveProviderReferenceValue(ref); id != "" {
				return id
			}
		}
		for _, k := range []string{"file_id", "fileId"} {
			if id, ok := m[k].(string); ok && id != "" {
				return id
			}
		}
		return ""
	}
	if dm, ok := dataVal.(map[string]any); ok {
		dt, _ := dm["type"].(string)
		if dt == "reference" || dm["reference"] != nil {
			if id := resolveProviderReferenceValue(dm["reference"]); id != "" {
				return id
			}
			if id := lookupOptsRef(); id != "" {
				return id
			}
			if ref := m["reference"]; ref != nil {
				return resolveProviderReferenceValue(ref)
			}
		}
	}
	typ, _ := m["type"].(string)
	if (typ == "input_image" || typ == "input_file") && m["file_id"] != nil {
		if id, ok := m["file_id"].(string); ok {
			return id
		}
	}
	return ""
}

type responsesAdditionalToolRegistry struct {
	functionDefs    map[string]map[string]any
	customDefs      map[string]map[string]any
	namespaces      map[string][]string
	nsDescriptions  map[string]string
	namespacedFuncs map[string]bool
	allowedCallers  map[string]bool
}

func toAdditionalFunctionToolDef(def map[string]any) map[string]any {
	out := map[string]any{}
	for _, k := range []string{"type", "name", "description", "parameters", "strict", "defer_loading"} {
		if v, ok := def[k]; ok {
			out[k] = v
		}
	}
	// Never include async (or allowed_callers/output_schema) in additional_tools.
	delete(out, "async")
	return out
}

func buildResponsesAdditionalToolRegistry(tools []Tool) *responsesAdditionalToolRegistry {
	reg := &responsesAdditionalToolRegistry{
		functionDefs:    map[string]map[string]any{},
		customDefs:      map[string]map[string]any{},
		namespaces:      map[string][]string{},
		nsDescriptions:  map[string]string{},
		namespacedFuncs: map[string]bool{},
		allowedCallers:  map[string]bool{},
	}
	for _, t := range tools {
		if t.Type == "function" {
			if t.Name == "" {
				continue
			}
			openaiOpts, _ := t.ProviderOptions["openai"].(map[string]any)
			if _, exists := reg.functionDefs[t.Name]; !exists {
				if def, _, err := buildResponsesFunctionTool(t); err == nil {
					reg.functionDefs[t.Name] = toAdditionalFunctionToolDef(def)
				}
			}
			if openaiOpts == nil {
				continue
			}
			if openaiOpts["allowedCallers"] != nil {
				reg.allowedCallers[t.Name] = true
			}
			if ns, ok := openaiOpts["namespace"].(map[string]any); ok {
				if nsName, _ := ns["name"].(string); nsName != "" {
					reg.namespacedFuncs[t.Name] = true
					already := false
					for _, n := range reg.namespaces[nsName] {
						if n == t.Name {
							already = true
							break
						}
					}
					if !already {
						reg.namespaces[nsName] = append(reg.namespaces[nsName], t.Name)
					}
					if desc, ok := ns["description"].(string); ok && reg.nsDescriptions[nsName] == "" {
						reg.nsDescriptions[nsName] = desc
					}
				}
			}
		} else if kind, ok := responsesProviderToolKind(t); ok && kind == "custom" {
			name := t.Name
			if args, err := coerceProviderArgs(t.Args); err == nil {
				if n, ok := args["name"].(string); ok && n != "" {
					name = n
				}
			}
			if name != "" {
				if _, exists := reg.customDefs[name]; !exists {
					if def, _, err := buildResponsesProviderTool(t); err == nil && def != nil {
						delete(def, "async")
						reg.customDefs[name] = def
					}
				}
			}
		}
	}
	return reg
}

func responsesAllowedToolNameSet(v any) map[string]bool {
	if v == nil {
		return nil
	}
	m, ok := schemaAsStringMap(v)
	if !ok || m == nil {
		return nil
	}
	names, ok := stringSliceValue(firstPresentArg(m, "toolNames", "tool_names"))
	if !ok {
		return nil
	}
	set := make(map[string]bool, len(names))
	for _, n := range names {
		set[n] = true
	}
	return set
}

func filterResponsesAdditionalToolsItems(input []any, tools []Tool, allowedToolNames map[string]bool) ([]any, []Warning) {
	// Fast path: no additional_tools items present.
	hasAny := false
	for _, raw := range input {
		if m, ok := raw.(map[string]any); ok {
			if t, _ := m["type"].(string); t == "additional_tools" {
				hasAny = true
				break
			}
		}
	}
	if !hasAny {
		return input, nil
	}

	reg := buildResponsesAdditionalToolRegistry(tools)
	out := make([]any, 0, len(input))
	var droppedNames []string
	droppedSeen := map[string]bool{}
	recordDropped := func(name string) {
		if name == "" || droppedSeen[name] {
			return
		}
		droppedSeen[name] = true
		droppedNames = append(droppedNames, name)
	}
	var warnings []Warning
	seenWarnSigs := map[string]bool{}
	warnRestricted := func(feature, details string) {
		sig := feature + "\x00" + details
		if seenWarnSigs[sig] {
			return
		}
		seenWarnSigs[sig] = true
		warnings = append(warnings, responsesWarning("unsupported", feature, details))
	}

	for _, raw := range input {
		m, ok := raw.(map[string]any)
		if !ok {
			out = append(out, raw)
			continue
		}
		if t, _ := m["type"].(string); t != "additional_tools" {
			out = append(out, raw)
			continue
		}
		rawList, _ := schemaAsAnySlice(m["tools"])
		filtered := make([]any, 0, len(rawList))
		seenDefs := map[string]bool{}
		addDef := func(def map[string]any) {
			sig := string(mustJSON(def))
			if seenDefs[sig] {
				return
			}
			seenDefs[sig] = true
			filtered = append(filtered, def)
		}
		for _, entryRaw := range rawList {
			em, ok := schemaAsStringMap(entryRaw)
			if !ok {
				continue
			}
			typ, _ := em["type"].(string)
			name, _ := em["name"].(string)
			switch typ {
			case "function":
				def, registered := reg.functionDefs[name]
				if !registered || name == "" {
					recordDropped(name)
					continue
				}
				if reg.namespacedFuncs[name] {
					warnRestricted(`additionalTools entry "`+name+`"`,
						`tool "`+name+`" belongs to an OpenAI tool namespace and is only loaded as part of that namespace; the entry is not loaded`)
					continue
				}
				if allowedToolNames != nil && !allowedToolNames[name] {
					warnRestricted(`additionalTools entry "`+name+`"`,
						"the tool is not part of allowedTools for this request; the entry is not loaded")
					continue
				}
				if reg.allowedCallers[name] {
					warnRestricted(`additionalTools entry "`+name+`"`,
						"the registered tool restricts allowed callers, which a definition loaded from history cannot express; the entry is not loaded")
					continue
				}
				addDef(def)
			case "custom":
				if def, ok := reg.customDefs[name]; ok && name != "" {
					if allowedToolNames != nil && !allowedToolNames[name] {
						warnRestricted(`additionalTools entry "`+name+`"`,
							"the tool is not part of allowedTools for this request; the entry is not loaded")
						continue
					}
					addDef(def)
				} else {
					recordDropped(name)
				}
			case "namespace":
				members, ok := reg.namespaces[name]
				if !ok {
					recordDropped(name)
					continue
				}
				if allowedToolNames != nil {
					warnRestricted(`additionalTools namespace "`+name+`"`,
						"tool namespaces cannot be loaded while allowedTools restricts the callable tools; the entry is not loaded")
					continue
				}
				memberSet := map[string]bool{}
				for _, mn := range members {
					memberSet[mn] = true
				}
				// Only load explicitly named members; never treat an empty or
				// missing "tools" list as "load the whole namespace".
				var wanted []string
				if emTools, ok := schemaAsAnySlice(em["tools"]); ok {
					for _, et := range emTools {
						emMap, ok := schemaAsStringMap(et)
						if !ok {
							continue
						}
						innerName, _ := emMap["name"].(string)
						if memberSet[innerName] {
							wanted = append(wanted, innerName)
						} else {
							recordDropped(innerName)
						}
					}
				}
				innerTools := make([]any, 0, len(wanted))
				seenMembers := map[string]bool{}
				for _, wn := range wanted {
					if seenMembers[wn] {
						continue
					}
					seenMembers[wn] = true
					if reg.allowedCallers[wn] {
						warnRestricted(`additionalTools namespace "`+name+`"`,
							`tool "`+wn+`" restricts allowed callers, which a definition loaded from history cannot express; it is not loaded`)
						continue
					}
					if def, ok := reg.functionDefs[wn]; ok {
						innerTools = append(innerTools, def)
					}
				}
				if len(innerTools) == 0 {
					continue
				}
				nsDef := map[string]any{
					"type":  "namespace",
					"name":  name,
					"tools": innerTools,
				}
				if desc := reg.nsDescriptions[name]; desc != "" {
					nsDef["description"] = desc
				}
				addDef(nsDef)
			default:
				recordDropped(name)
			}
		}
		if len(filtered) > 0 {
			out = append(out, map[string]any{
				"type":  "additional_tools",
				"role":  "developer",
				"tools": filtered,
			})
		}
	}

	if len(droppedNames) > 0 {
		warnings = append(warnings, responsesWarning("unsupported", "additionalTools",
			"additional tool definitions are only sent for tools registered in the request; dropped the definitions of unregistered tools: "+formatResponsesDroppedNames(droppedNames)))
	}
	return out, warnings
}

func formatResponsesDroppedNames(names []string) string {
	maxNames := 5
	maxNameLen := 80
	limit := len(names)
	if limit > maxNames {
		limit = maxNames
	}
	formatted := make([]string, 0, limit)
	for _, n := range names[:limit] {
		if len(n) > maxNameLen {
			n = n[:maxNameLen] + "..."
		}
		formatted = append(formatted, string(mustJSON(n)))
	}
	joined := strings.Join(formatted, ", ")
	if len(names) > maxNames {
		joined += fmt.Sprintf(" and %d more", len(names)-maxNames)
	}
	return joined
}
