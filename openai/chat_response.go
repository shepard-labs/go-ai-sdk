package openai

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// parseChatResponse converts a buffered OpenAI chat-completion response
// into a GenerateResult. It maps each choice into Content parts, derives
// the finish reason, and parses usage.
func (m *openaiChatLanguageModel) parseChatResponse(body []byte, requestBody []byte, providerOptions ProviderOptions) (GenerateResult, error) {
	var raw map[string]any
	if err := jsonUnmarshalStrict(body, &raw); err != nil {
		return GenerateResult{}, InvalidResponseDataError{Message: "failed to parse response: " + err.Error()}
	}
	result := GenerateResult{
		Request:  RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{Body: body, ModelID: m.modelID},
	}
	if id, ok := raw["id"].(string); ok {
		result.Response.ID = id
	}
	if model, ok := raw["model"].(string); ok && model != "" {
		result.Response.ModelID = model
	}
	now := time.Now()
	result.Response.Timestamp = &now
	if v, ok := raw["created"].(float64); ok {
		ts := time.Unix(int64(v), 0)
		result.Response.Timestamp = &ts
	} else if v, ok := raw["created"].(int64); ok {
		ts := time.Unix(v, 0)
		result.Response.Timestamp = &ts
	}
	choices, _ := raw["choices"].([]any)
	if len(choices) == 0 {
		return GenerateResult{}, InvalidResponseDataError{Message: "chat completion response contains no choices", Data: string(body)}
	}
	// First-pass: collect logprobs from the first choice (per spec).
	var firstLogprobs any
	for _, c := range choices {
		choice, ok := c.(map[string]any)
		if !ok {
			continue
		}
		if firstLogprobs == nil {
			if lp, ok := choice["logprobs"]; ok {
				firstLogprobs = lp
			}
		}
		msg, hasMsg := choice["message"].(map[string]any)
		refusal, _ := msg["refusal"].(string)
		hasRefusal := hasMsg && refusal != ""
		if fr, ok := choice["finish_reason"].(string); ok && fr != "" {
			result.FinishReason = chatFinishReasonFromStringRefusal(fr, hasRefusal)
		}
		if hasMsg {
			// Text precedence: content, else audio transcript (audio
			// completions return content null with the spoken words in
			// message.audio.transcript).
			text := ""
			if content, ok := msg["content"].(string); ok && content != "" {
				text = content
			} else if audio, ok := msg["audio"].(map[string]any); ok {
				text, _ = audio["transcript"].(string)
			}
			if text != "" {
				result.Content = append(result.Content, TextContent{Text: text})
			}
			// Refusals surface as text after any content (upstream
			// f6dbf04b); both are kept when both are present.
			if hasRefusal {
				result.Content = append(result.Content, TextContent{Text: refusal})
			}
			if reasoning, ok := msg["reasoning_content"].(string); ok && reasoning != "" {
				result.Content = append(result.Content, ReasoningContent{Text: reasoning})
			}
			if annotations, ok := msg["annotations"].([]any); ok {
				for _, a := range annotations {
					am, ok := a.(map[string]any)
					if !ok {
						continue
					}
					typ, _ := am["type"].(string)
					switch typ {
					case "url_citation":
						parts, _ := am["url_citation"].(map[string]any)
						if parts == nil {
							parts = am
						}
						result.Content = append(result.Content, SourceContent{
							SourceType: typ,
							ID:         stringValue(parts["uuid"]),
							URL:        stringValue(parts["url"]),
							Title:      stringValue(parts["title"]),
						})
					}
				}
			}
			if toolCalls, ok := msg["tool_calls"].([]any); ok {
				for _, tc := range toolCalls {
					tcm, ok := tc.(map[string]any)
					if !ok {
						continue
					}
					call, err := convertChatToolCallFromResponse(tcm)
					if err != nil {
						return result, err
					}
					result.Content = append(result.Content, call)
				}
			}
		}
	}
	// Per-spec providerMetadata["openai"] keys: responseId / modelId / logprobs
	// are populated even when usage is absent or null; prediction token
	// details require the usage block.
	om := map[string]any{}
	if id, ok := raw["id"].(string); ok && id != "" {
		om["responseId"] = id
	}
	if model, ok := raw["model"].(string); ok && model != "" {
		om["modelId"] = model
	}
	if lp, ok := firstLogprobs.(map[string]any); ok {
		// Content logprobs followed by refusal logprobs, in emission
		// order (upstream 646a7e3c). Explicitly empty logprobs are
		// reported as an empty array.
		contentLP, hasContent := lp["content"]
		refusalLP, hasRefusalLP := lp["refusal"]
		if (hasContent && contentLP != nil) || (hasRefusalLP && refusalLP != nil) {
			combined := []any{}
			if arr, ok := contentLP.([]any); ok {
				combined = append(combined, arr...)
			}
			if arr, ok := refusalLP.([]any); ok {
				combined = append(combined, arr...)
			}
			om["logprobs"] = combined
		}
	} else if firstLogprobs != nil {
		om["logprobs"] = firstLogprobs
	}
	if usage, ok := raw["usage"].(map[string]any); ok {
		var shape chatUsageShape
		encoded, _ := json.Marshal(usage)
		_ = json.Unmarshal(encoded, &shape)
		// Cache / reasoning details.
		if pd, ok := usage["prompt_tokens_details"].(map[string]any); ok {
			if v, ok := pd["cached_tokens"].(float64); ok {
				shape.PromptTokens -= int(v) // cached_tokens subset of prompt.
			}
		}
		result.Usage = buildChatUsage(encoded, shape)
		if cd, ok := usage["completion_tokens_details"].(map[string]any); ok {
			if v, ok := cd["accepted_prediction_tokens"].(float64); ok {
				om["acceptedPredictionTokens"] = int(v)
			}
			if v, ok := cd["rejected_prediction_tokens"].(float64); ok {
				om["rejectedPredictionTokens"] = int(v)
			}
		}
	}
	if len(om) > 0 {
		result.ProviderMetadata = ProviderMetadata{"openai": om}
	}
	return result, nil
}

// convertChatToolCallFromResponse maps a single tool_call from the API
// response into a ToolCallContent.
func convertChatToolCallFromResponse(tc map[string]any) (ToolCallContent, error) {
	id, _ := tc["id"].(string)
	if id == "" {
		return ToolCallContent{}, InvalidResponseDataError{Message: "tool_call missing id"}
	}
	fn, _ := tc["function"].(map[string]any)
	name, _ := fn["name"].(string)
	args, _ := fn["arguments"].(string)
	var raw json.RawMessage
	switch trimmed := strings.TrimSpace(args); {
	case trimmed == "" || trimmed == "null":
		raw = json.RawMessage("{}")
	case !json.Valid([]byte(args)):
		return ToolCallContent{}, InvalidResponseDataError{Message: "tool_call has invalid arguments JSON", Data: args}
	default:
		raw = json.RawMessage(args)
	}
	provExec := false
	if v, ok := tc["provider_executed"].(bool); ok {
		provExec = v
	}
	dynamic := false
	if v, ok := tc["dynamic"].(bool); ok {
		dynamic = v
	}
	if name == "" {
		return ToolCallContent{}, InvalidResponseDataError{Message: "tool_call missing function.name"}
	}
	return ToolCallContent{
		ToolCallContentEmbed: ToolCallContentEmbed{
			ToolCallID: id,
			ToolName:   name,
			Input:      raw,
		},
		ProviderExecuted: provExec,
		Dynamic:          dynamic,
	}, nil
}

func convertProviderMetadata(raw map[string]any) (ProviderMetadata, error) {
	pm := ProviderMetadata{}
	if v, ok := raw["openai"].(map[string]any); ok {
		pm["openai"] = v
	}
	if v, ok := raw["anthropic"].(map[string]any); ok {
		pm["anthropic"] = v
	}
	if v, ok := raw["google"].(map[string]any); ok {
		pm["google"] = v
	}
	if len(pm) == 0 {
		return nil, nil
	}
	return pm, nil
}

// stringValue returns the string value of v if it is a string, else "".
func stringValue(v any) string {
	s, _ := v.(string)
	return s
}

// keep fmt import alive
var _ = fmt.Sprintf
