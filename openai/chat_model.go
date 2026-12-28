package openai

import (
	"context"
	"fmt"
	"regexp"
	"slices"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

// openaiChatLanguageModel wraps the openaicompatible chat language model
// and applies OpenAI-specific request building, per-model capability
// branching, and provider-tool serialization.
type openaiChatLanguageModel struct {
	provider *openaiProvider
	modelID  string
}

func newChatLanguageModel(provider *openaiProvider, modelID string) LanguageModel {
	return &openaiChatLanguageModel{provider: provider, modelID: modelID}
}

func (m *openaiChatLanguageModel) ModelID() string  { return m.modelID }
func (m *openaiChatLanguageModel) Provider() string { return "openai.chat" }

func (m *openaiChatLanguageModel) SupportURLs() map[string][]*regexp.Regexp {
	return map[string][]*regexp.Regexp{}
}

// DoGenerate implements LanguageModel.
func (m *openaiChatLanguageModel) DoGenerate(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	return m.doGenerateChat(ctx, opts)
}

// DoStream implements LanguageModel.
func (m *openaiChatLanguageModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	return m.doStreamChat(ctx, opts)
}

// doGenerateChat implements the non-streaming chat call.
func (m *openaiChatLanguageModel) doGenerateChat(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts)
	if err != nil {
		return nil, err
	}
	body, err := jsonMarshal(config.Body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointChatCompletions, body, opts.Headers)
	if err != nil {
		return nil, err
	}
	result, err := m.parseChatResponse(resp.Body, body, opts.ProviderOptions)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(config.Warnings, result.Warnings...)
	return &result, nil
}

// doStreamChat implements the streaming chat call.
func (m *openaiChatLanguageModel) doStreamChat(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts.GenerateOptions)
	if err != nil {
		return nil, err
	}
	body := config.Body
	body["stream"] = true
	body["stream_options"] = map[string]any{"include_usage": true}
	bodyBytes, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	reqBody := append([]byte(nil), bodyBytes...)
	resp, err := m.provider.executeStream(ctx, endpointChatCompletions, bodyBytes, opts.Headers)
	if err != nil {
		return nil, err
	}
	parts := make(chan StreamPart)
	sresp := &StreamResponse{Headers: resp.Headers.Clone()}
	result := &StreamResult{Stream: parts, Parts: parts, Request: RequestMetadata{Body: reqBody}, Response: sresp}
	go m.runChatStream(ctx, resp, parts, sresp, config.Warnings, opts)
	return result, nil
}

// buildChatRequest builds the OpenAI chat completion request body. The
// logic is similar to openaicompatible.buildChatRequest but applies
// OpenAI-specific per-model parameter stripping.
func (m *openaiChatLanguageModel) buildChatRequest(opts GenerateOptions) (chatRequestConfig, error) {
	caps := ModelCapabilitiesForID(m.modelID)
	providerOptions := cloneProviderOptions(opts.ProviderOptions)
	chatOptions, deprecatedWarnings := mergeChatOpenAIOptions(providerOptions)
	warnings := append([]Warning(nil), deprecatedWarnings...)
	body := map[string]any{"model": m.modelID}

	// Resolve reasoning effort first so parameter stripping can honor the
	// effective effort (e.g. "none" forced by function-tool compatibility).
	resolvedEffort, hasResolvedEffort, reasoningWarnings, err := resolveChatReasoningEffort(m.modelID, caps, chatOptions, opts)
	warnings = append(warnings, reasoningWarnings...)
	if err != nil {
		return chatRequestConfig{}, err
	}

	// Per-model parameter stripping.
	// Temperature is kept only when:
	//   - model is not reasoning at all, OR
	//   - model is gpt-5.1 family (SupportsNonReasoningParameters) AND reasoningEffort == "none"
	isNoneEffort := caps.SupportsNonReasoningParameters && hasResolvedEffort && resolvedEffort == "none"
	stripTemperature := caps.StripsTemperatureAlways ||
		(caps.IsReasoningModel && !isNoneEffort)
	stripTopP := caps.IsReasoningModel && !isNoneEffort
	stripLogprobs := caps.IsReasoningModel && !isNoneEffort
	stripLogitBias := caps.IsReasoningModel
	stripFreq := caps.IsReasoningModel
	stripPresence := caps.IsReasoningModel
	useMaxCompletion := caps.IsReasoningModel

	if !stripTemperature && opts.Temperature != nil {
		body["temperature"] = *opts.Temperature
	}
	if !stripTopP && opts.TopP != nil {
		body["top_p"] = *opts.TopP
	}
	if !stripFreq && opts.FrequencyPenalty != nil {
		body["frequency_penalty"] = *opts.FrequencyPenalty
	}
	if !stripPresence && opts.PresencePenalty != nil {
		body["presence_penalty"] = *opts.PresencePenalty
	}
	if !stripLogitBias {
		if v, ok := chatOptions["logitBias"]; ok {
			body["logit_bias"] = v
		}
	} else if v, ok := chatOptions["logitBias"]; ok {
		warnings = append(warnings, Warning{Type: "other", Message: "logitBias is not supported on reasoning models"})
		_ = v
	}

	// Max tokens: rename for reasoning models.
	if opts.MaxOutputTokens != nil {
		if useMaxCompletion {
			body["max_completion_tokens"] = *opts.MaxOutputTokens
		} else {
			body["max_tokens"] = *opts.MaxOutputTokens
		}
	}

	if opts.TopK != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "topK"})
	}
	if len(opts.StopSequences) > 0 {
		body["stop"] = append([]string(nil), opts.StopSequences...)
	}
	if opts.Seed != nil {
		body["seed"] = *opts.Seed
	}

	// OpenAI-specific provider options.
	if v, ok := chatOptions["user"]; ok {
		body["user"] = v
	}
	if hasResolvedEffort {
		body["reasoning_effort"] = resolvedEffort
	}
	if v := providerOptions["openai"]["reasoningSummary"]; v != nil {
		msg := "reasoningSummary is only supported by the Responses API, not the Chat Completions API"
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "reasoningSummary", Details: msg, Message: msg})
	}
	if v, ok := chatOptions["textVerbosity"]; ok {
		body["verbosity"] = v
	}
	if v, ok := chatOptions["maxCompletionTokens"]; ok {
		body["max_completion_tokens"] = v
	}
	if v, ok := chatOptions["store"]; ok {
		body["store"] = v
	}
	if v, ok := chatOptions["metadata"]; ok {
		body["metadata"] = v
	}
	if v, ok := chatOptions["prediction"]; ok {
		body["prediction"] = v
	}
	if v, ok := chatOptions["serviceTier"]; ok {
		tier, _ := v.(string)
		if tier != "" {
			if tier == "flex" && !caps.SupportsFlexProcessing {
				warnings = append(warnings, Warning{Type: "other", Message: "service_tier \"flex\" is not supported on this model"})
			} else if (tier == "priority" || tier == "fast" || tier == "ultrafast") && !caps.SupportsPriorityProcessing {
				// ultrafast is access-controlled (upstream narrows availability
				// to gpt-5.6-sol); gate on the priority capability as the
				// closest local proxy.
				warnings = append(warnings, Warning{Type: "other", Message: "service_tier \"" + tier + "\" is not supported on this model"})
			} else {
				body["service_tier"] = tier
			}
		}
	}
	if v, ok := chatOptions["promptCacheKey"]; ok {
		body["prompt_cache_key"] = v
	}
	if v, ok := chatOptions["promptCacheOptions"]; ok {
		body["prompt_cache_options"] = v
	}
	if v, ok := chatOptions["promptCacheRetention"]; ok {
		retention, _ := v.(string)
		if isGPT6OrLaterModel(m.modelID) && v != nil {
			msg := "promptCacheRetention is not supported by GPT-6 and later models; use promptCacheOptions instead"
			warnings = append(warnings, Warning{Type: "unsupported", Feature: "promptCacheRetention", Details: msg, Message: msg})
		} else if retention != "" && !caps.SupportsNonReasoningParameters && retention == "24h" {
			warnings = append(warnings, Warning{Type: "other", Message: "promptCacheRetention \"24h\" is only supported on gpt-5.1 family"})
		} else if retention != "" {
			body["prompt_cache_retention"] = retention
		}
	}
	if v, ok := chatOptions["safetyIdentifier"]; ok {
		body["safety_identifier"] = v
	}
	if v, ok := chatOptions["systemMessageMode"]; ok {
		// Stored for downstream message conversion.
		body["__systemMessageMode"] = v
	}
	if v, ok := chatOptions["parallelToolCalls"]; ok {
		body["parallel_tool_calls"] = v
	}
	if v, ok := chatOptions["logprobs"]; ok {
		// OpenAI chat: top_logprobs is an integer, logprobs is a bool.
		// We accept any; bool -> logprobs, int -> top_logprobs.
		if stripLogprobs {
			warnings = append(warnings, Warning{Type: "other", Message: "logprobs is not supported on reasoning models"})
		} else {
			switch t := v.(type) {
			case bool:
				if t {
					body["logprobs"] = true
				}
			case int:
				if t > 0 {
					body["logprobs"] = true
					body["top_logprobs"] = t
				}
			case int64:
				if t > 0 {
					body["logprobs"] = true
					body["top_logprobs"] = int(t)
				}
			case float64:
				if t > 0 {
					body["logprobs"] = true
					body["top_logprobs"] = int(t)
				}
			}
		}
	}

	// Response format.
	responseFormat, formatWarnings, err := m.chatResponseFormat(opts, chatOptions)
	warnings = append(warnings, formatWarnings...)
	if err != nil {
		return chatRequestConfig{}, err
	}
	if responseFormat != nil {
		body["response_format"] = responseFormat
	}

	// Messages.
	messages, msgWarnings, err := m.convertChatMessagesWithWarnings(opts.Messages, chatOptions, body)
	warnings = append(warnings, msgWarnings...)
	if err != nil {
		return chatRequestConfig{}, err
	}
	delete(body, "__systemMessageMode")
	body["messages"] = messages

	// Tools.
	toolsIn := make([]Tool, 0, len(opts.Tools))
	for _, t := range opts.Tools {
		toolsIn = append(toolsIn, Tool{
			Type:        t.Type,
			ID:          t.ID,
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.InputSchema,
			Strict:      t.Strict,
			Args:        t.Args,
		})
	}
	tools, toolWarnings, err := m.convertChatTools(toolsIn)
	if err != nil {
		return chatRequestConfig{}, err
	}
	warnings = append(warnings, toolWarnings...)
	if len(tools) > 0 {
		body["tools"] = tools
		toolChoice, err := m.convertChatToolChoice(opts.ToolChoice, toolsIn)
		if err != nil {
			return chatRequestConfig{}, err
		}
		if toolChoice != nil {
			body["tool_choice"] = toolChoice
		}
	}

	return chatRequestConfig{Body: body, Warnings: warnings}, nil
}

type chatRequestConfig struct {
	Body     map[string]any
	Warnings []Warning
}

// chatResponseFormat builds the response_format payload for chat.
func (m *openaiChatLanguageModel) chatResponseFormat(opts GenerateOptions, chatOptions map[string]any) (map[string]any, []Warning, error) {
	var warnings []Warning
	var schema any
	name := ""
	description := ""
	isJSON := false
	if opts.StructuredOutput != nil {
		isJSON = true
		schema = opts.StructuredOutput.Schema
		name = opts.StructuredOutput.Name
		description = opts.StructuredOutput.Description
		if opts.ResponseFormat != nil {
			warnings = append(warnings, Warning{Type: "other", Message: "StructuredOutput takes precedence over ResponseFormat."})
		}
	} else if opts.ResponseFormat != nil && opts.ResponseFormat.Type == "json" {
		isJSON = true
		schema = opts.ResponseFormat.Schema
		name = opts.ResponseFormat.Name
		description = opts.ResponseFormat.Description
	}
	if !isJSON {
		return nil, warnings, nil
	}
	if schema != nil {
		normalizedSchema, schemaWarnings, err := normalizeOpenAIJSONSchema(schema)
		warnings = append(warnings, schemaWarnings...)
		if err != nil {
			return nil, warnings, err
		}
		if name == "" {
			name = "response"
		}
		strict := true
		if v, ok := chatOptions["strictJsonSchema"]; ok {
			if b, ok := v.(bool); ok {
				strict = b
			}
		}
		jsonSchema := map[string]any{"schema": normalizedSchema, "strict": strict, "name": name}
		if description != "" {
			jsonSchema["description"] = description
		}
		return map[string]any{"type": "json_schema", "json_schema": jsonSchema}, warnings, nil
	}
	return map[string]any{"type": "json_object"}, warnings, nil
}

// chatReasoningLevels lists reasoning effort levels in ascending order for
// closest-level mapping on Chat Completions.
var chatReasoningLevels = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// resolveChatReasoningEffort resolves reasoning_effort for Chat Completions:
//   - Provider reasoningEffort is validated against caps.SupportedReasoningEfforts
//     when non-nil: unsupported values emit an unsupported warning (feature
//     "reasoningEffort") and are omitted.
//   - "max" is Responses-only and excluded from Chat supported efforts; a
//     requested "max" maps to the nearest supported lower effort (or higher if
//     no lower exists) with a compatibility warning (feature "reasoning").
//   - Models that reject function tools together with reasoning on Chat are
//     forced to reasoning_effort "none" (with a compatibility warning) when the
//     caller did not set reasoningEffort and supplied function tools, provided
//     the model supports "none"; otherwise UnsupportedFunctionalityError is
//     returned.
func resolveChatReasoningEffort(modelID string, caps Capabilities, chatOptions map[string]any, opts GenerateOptions) (string, bool, []Warning, error) {
	var warnings []Warning

	providerEffort, providerEffortSet := chatOptions["reasoningEffort"].(string)
	if providerEffort == "" {
		providerEffortSet = false
	}

	hasFunctionTools := false
	for _, t := range opts.Tools {
		if t.Type == "function" {
			hasFunctionTools = true
			break
		}
	}

	if !caps.SupportsChatFunctionToolsWithReasoning && !providerEffortSet && hasFunctionTools {
		if !slices.Contains(caps.SupportedReasoningEfforts, "none") {
			return "", false, nil, UnsupportedFunctionalityError{
				Functionality: fmt.Sprintf("function tools with %s in the Chat Completions API; use the Responses API instead", modelID),
			}
		}
		msg := modelID + " does not support function tools with reasoning in the Chat Completions API. reasoning effort set to \"none\". Use the Responses API to combine reasoning with function tools."
		warnings = append(warnings, Warning{Type: "compatibility", Feature: "reasoning", Details: msg, Message: msg})
		return "none", true, warnings, nil
	}

	if !providerEffortSet {
		return "", false, nil, nil
	}

	if caps.SupportedReasoningEfforts != nil && !slices.Contains(caps.SupportedReasoningEfforts, providerEffort) {
		msg := fmt.Sprintf("reasoningEffort %q is not supported by model %s", providerEffort, modelID)
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "reasoningEffort", Details: msg, Message: msg})
		return "", false, warnings, nil
	}

	if providerEffort != "max" {
		return providerEffort, true, warnings, nil
	}

	// "max" is Responses-only on Chat: map down to the nearest supported level.
	chatSupported := filterChatSupportedEfforts(caps.SupportedReasoningEfforts)
	mapped, ok := closestChatReasoningEffort(providerEffort, chatSupported)
	if !ok {
		msg := fmt.Sprintf("reasoningEffort %q is not supported by model %s", providerEffort, modelID)
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "reasoningEffort", Details: msg, Message: msg})
		return "", false, warnings, nil
	}
	msg := fmt.Sprintf("reasoning %q is not directly supported by this model. mapped to effort %q.", providerEffort, mapped)
	warnings = append(warnings, Warning{Type: "compatibility", Feature: "reasoning", Details: msg, Message: msg})
	return mapped, true, warnings, nil
}

// filterChatSupportedEfforts removes Responses-only "max" from a supported
// efforts list, preserving nil (unknown) as nil.
func filterChatSupportedEfforts(efforts []string) []string {
	if efforts == nil {
		return nil
	}
	out := make([]string, 0, len(efforts))
	for _, e := range efforts {
		if e != "max" {
			out = append(out, e)
		}
	}
	return out
}

// closestChatReasoningEffort returns the closest allowed effort to requested:
// the nearest lower level first, then the nearest higher level. "max" is never
// returned because Chat Completions does not support it.
func closestChatReasoningEffort(requested string, supported []string) (string, bool) {
	reqIdx := slices.Index(chatReasoningLevels, requested)
	if reqIdx == -1 {
		return "", false
	}
	isAllowed := func(level string) bool {
		if level == "max" {
			return false
		}
		return supported == nil || slices.Contains(supported, level)
	}
	for i := reqIdx - 1; i >= 0; i-- {
		if isAllowed(chatReasoningLevels[i]) {
			return chatReasoningLevels[i], true
		}
	}
	for i := reqIdx + 1; i < len(chatReasoningLevels); i++ {
		if isAllowed(chatReasoningLevels[i]) {
			return chatReasoningLevels[i], true
		}
	}
	return "", false
}

// mergeChatOpenAIOptions returns a merged map of OpenAI chat provider
// options from the caller-supplied ProviderOptions.
func mergeChatOpenAIOptions(opts ProviderOptions) (map[string]any, []Warning) {
	return mergeProviderOptionsOpenAI(opts)
}

// convertChatMessages, convertChatTools, convertChatToolChoice, parseChatResponse,
// runChatStream are implemented in chat_messages.go, chat_tools.go, chat_stream.go.
func init() {
	// Surface a panic if the openaicompatible package is missing the
	// message types the chat model depends on.
	_ = (openaicompatible.Message)(nil)
	_ = regexp.MustCompile("")
}
