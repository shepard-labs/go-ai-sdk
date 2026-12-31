package cohere

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"sync/atomic"
)

const minReasoningBudget = 1024

var fallbackSourceIDCounter atomic.Uint64

type chatRequestConfig struct {
	Body     map[string]any
	Warnings []Warning
}

func (m *cohereChatLanguageModel) DoGenerate(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts)
	if err != nil {
		return nil, err
	}
	bodyBytes, err := json.Marshal(config.Body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointChat, bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}
	result, err := m.parseGenerateResponse(resp, bodyBytes)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(config.Warnings, result.Warnings...)
	return result, nil
}

func (m *cohereChatLanguageModel) buildChatRequest(opts GenerateOptions) (chatRequestConfig, error) {
	prompt, err := convertToCohereChatPrompt(opts.Messages)
	if err != nil {
		return chatRequestConfig{}, err
	}
	tools, toolChoice, toolWarnings, err := prepareTools(opts.Tools, opts.ToolChoice)
	if err != nil {
		return chatRequestConfig{}, err
	}
	lang, err := parseLanguageOptions(opts.ProviderOptions)
	if err != nil {
		return chatRequestConfig{}, err
	}
	body := map[string]any{"model": m.modelID, "messages": prompt.Messages}
	if opts.FrequencyPenalty != nil {
		body["frequency_penalty"] = *opts.FrequencyPenalty
	}
	if opts.PresencePenalty != nil {
		body["presence_penalty"] = *opts.PresencePenalty
	}
	if opts.MaxOutputTokens != nil {
		body["max_tokens"] = *opts.MaxOutputTokens
	}
	if opts.Temperature != nil {
		body["temperature"] = *opts.Temperature
	}
	if opts.TopP != nil {
		body["p"] = *opts.TopP
	}
	if opts.TopK != nil {
		body["k"] = *opts.TopK
	}
	if opts.Seed != nil {
		body["seed"] = *opts.Seed
	}
	if len(opts.StopSequences) > 0 {
		body["stop_sequences"] = slices.Clone(opts.StopSequences)
	}
	warnings := slices.Clone(toolWarnings)
	warnings = append(warnings, prompt.Warnings...)
	if rf, rw := cohereResponseFormat(opts); rf != nil {
		body["response_format"] = rf
		warnings = append(warnings, rw...)
	} else {
		warnings = append(warnings, rw...)
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}
	if toolChoice != nil {
		body["tool_choice"] = *toolChoice
	}
	if len(prompt.Documents) > 0 {
		body["documents"] = prompt.Documents
	}
	if lang.SafetyMode != "" {
		body["safety_mode"] = lang.SafetyMode
	}
	if lang.CitationOptions != nil {
		co := map[string]any{}
		if lang.CitationOptions.Mode != "" {
			co["mode"] = lang.CitationOptions.Mode
		}
		body["citation_options"] = co
	}
	if lang.StrictTools != nil {
		body["strict_tools"] = *lang.StrictTools
	}
	if lang.Logprobs != nil {
		body["logprobs"] = *lang.Logprobs
	}
	if lang.Priority != nil {
		body["priority"] = *lang.Priority
	}
	if thinking := resolveCohereThinking(languageModelCapabilities(m.modelID), opts.Reasoning, lang, &warnings); thinking != nil {
		body["thinking"] = thinking
	}
	return chatRequestConfig{Body: body, Warnings: warnings}, nil
}

func resolveCohereThinking(caps LanguageModelCapabilities, reasoning string, lang CohereLanguageModelOptions, warnings *[]Warning) map[string]any {
	if lang.Thinking != nil {
		thinkingType := lang.Thinking.Type
		if thinkingType == "" {
			thinkingType = caps.DefaultThinkingType
			if thinkingType == "" {
				thinkingType = defaultThinkingType
			}
		}
		th := map[string]any{"type": thinkingType}
		if lang.Thinking.TokenBudget != nil {
			th["token_budget"] = *lang.Thinking.TokenBudget
		}
		return th
	}

	if !isCustomReasoning(reasoning) {
		return nil
	}

	if reasoning == "none" {
		return map[string]any{"type": "disabled"}
	}

	tokenBudget, ok := mapCohereReasoningToBudget(reasoning, caps.ReasoningMaxOutputTokens, caps.MaxReasoningBudget, warnings)
	if !ok {
		return nil
	}

	return map[string]any{"type": "enabled", "token_budget": tokenBudget}
}

func isCustomReasoning(reasoning string) bool {
	return reasoning != "" && reasoning != "provider-default"
}

func mapCohereReasoningToBudget(reasoning string, maxOutputTokens, maxReasoningBudget int, warnings *[]Warning) (int, bool) {
	var percentage float64
	switch reasoning {
	case "minimal":
		percentage = 0.02
	case "low":
		percentage = 0.1
	case "medium":
		percentage = 0.3
	case "high":
		percentage = 0.6
	case "xhigh":
		percentage = 0.9
	case "max":
		percentage = 0.95
	default:
		*warnings = append(*warnings, Warning{
			Type:    "unsupported",
			Feature: "reasoning",
			Details: fmt.Sprintf("reasoning %q is not supported by this model.", reasoning),
		})
		return 0, false
	}

	if maxOutputTokens <= 0 {
		maxOutputTokens = defaultReasoningMaxOutputTokens
	}
	if maxReasoningBudget <= 0 {
		maxReasoningBudget = defaultReasoningMaxBudget
	}
	budget := int(math.Round(float64(maxOutputTokens) * percentage))
	return min(maxReasoningBudget, max(minReasoningBudget, budget)), true
}

func cohereResponseFormat(opts GenerateOptions) (map[string]any, []Warning) {
	var warnings []Warning
	var schema any
	ok := false
	if opts.StructuredOutput != nil {
		ok = true
		schema = opts.StructuredOutput.Schema
		if opts.ResponseFormat != nil {
			warnings = append(warnings, Warning{Type: "other", Message: "StructuredOutput takes precedence over ResponseFormat."})
		}
	} else if opts.ResponseFormat != nil && opts.ResponseFormat.Type == "json" {
		ok = true
		schema = opts.ResponseFormat.Schema
	}
	if !ok {
		return nil, warnings
	}
	out := map[string]any{"type": "json_object"}
	if schema != nil {
		out["json_schema"] = schema
	}
	return out, warnings
}

func (m *cohereChatLanguageModel) parseGenerateResponse(resp *apiResponse, requestBody []byte) (*GenerateResult, error) {
	var decoded cohereChatResponse
	if err := json.Unmarshal(resp.Body, &decoded); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	usage, usageRaw, err := parseCohereUsage(decoded.Usage)
	if err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	content := make([]Content, 0)
	for _, item := range decoded.Message.Content {
		if item.Type == "text" && item.Text != "" {
			content = append(content, TextContent{Text: item.Text})
			continue
		}
		if item.Type == "thinking" && item.Thinking != "" {
			content = append(content, ReasoningContent{Text: item.Thinking})
		}
	}
	for _, citation := range decoded.Message.Citations {
		if src, ok := mapCohereCitationToSource(citation, m.provider.generateID); ok {
			content = append(content, src)
		}
	}
	for _, call := range decoded.Message.ToolCalls {
		args := call.Function.Arguments
		if args == "null" {
			args = "{}"
		}
		content = append(content, ToolCallContent{ToolCallID: call.ID, ToolName: call.Function.Name, Input: json.RawMessage(args)})
	}
	id := ""
	if decoded.ID != nil {
		id = *decoded.ID
	} else if decoded.GenerationID != nil {
		id = *decoded.GenerationID
	}
	var logprobs []CohereLogprob
	hasLogprobs := false
	if decoded.Logprobs != nil {
		logprobs = *decoded.Logprobs
		hasLogprobs = true
	}
	return &GenerateResult{
		Content:          content,
		FinishReason:     FinishReason{Unified: mapCohereFinishReason(decoded.FinishReason), Raw: decoded.FinishReason},
		Usage:            convertCohereUsage(usage, usageRaw),
		ProviderMetadata: getCohereChatProviderMetadata(logprobs, hasLogprobs, usage),
		Request:          RequestMetadata{Body: bytes.Clone(requestBody)},
		Response:         ResponseMetadata{ID: id, Headers: cloneHeader(resp.Headers), Body: bytes.Clone(resp.Body)},
	}, nil
}

func mapCohereCitationToSource(c cohereCitation, gen IDGenerator) (SourceContent, bool) {
	var doc map[string]any
	for _, src := range c.Sources {
		if src.Document != nil {
			doc = src.Document
			break
		}
	}
	if doc == nil {
		return SourceContent{}, false
	}

	id := ""
	if gen != nil {
		id = gen()
	} else {
		id = defaultSourceID()
	}

	title := "Document"
	if t, ok := doc["title"].(string); ok && t != "" {
		title = t
	}

	meta := map[string]any{}
	if c.Start != nil {
		meta["start"] = *c.Start
	}
	if c.End != nil {
		meta["end"] = *c.End
	}
	if c.Text != nil {
		meta["text"] = *c.Text
	}
	if c.Sources != nil {
		meta["sources"] = c.Sources
	}
	if c.Type != nil {
		meta["citationType"] = *c.Type
	}

	return SourceContent{
		SourceType:       "document",
		ID:               id,
		MediaType:        "text/plain",
		Title:            title,
		ProviderMetadata: ProviderMetadata{"cohere": meta},
	}, true
}

func defaultSourceID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err == nil {
		return hex.EncodeToString(b[:])
	}
	return "src-" + strconv.FormatUint(fallbackSourceIDCounter.Add(1), 10)
}
