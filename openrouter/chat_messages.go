package openrouter

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
)

type apiMessage struct {
	Role             string            `json:"role"`
	Content          any               `json:"content"`
	Reasoning        string            `json:"reasoning,omitempty"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details,omitempty"`
	ToolCalls        []apiToolCall     `json:"tool_calls,omitempty"`
	ToolCallID       string            `json:"tool_call_id,omitempty"`
	Name             string            `json:"name,omitempty"`
	CacheControl     *CacheControl     `json:"cache_control,omitempty"`
	Annotations      any               `json:"annotations,omitempty"`
}

type apiPart struct {
	Type         string         `json:"type"`
	Text         *string        `json:"text,omitempty"`
	ImageURL     *apiURLPayload `json:"image_url,omitempty"`
	VideoURL     *apiURLPayload `json:"video_url,omitempty"`
	InputAudio   *apiAudio      `json:"input_audio,omitempty"`
	File         *apiFile       `json:"file,omitempty"`
	CacheControl *CacheControl  `json:"cache_control,omitempty"`
}

type apiURLPayload struct {
	URL        string `json:"url"`
	Detail     string `json:"detail,omitempty"`
	Processing string `json:"processing,omitempty"`
}
type apiAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}
type apiFile struct {
	Filename string `json:"filename,omitempty"`
	FileData string `json:"file_data"`
}
type apiToolCall struct {
	Index    *int            `json:"index,omitempty"`
	ID       string          `json:"id"`
	Type     string          `json:"type"`
	Function apiFunctionCall `json:"function"`
}
type apiFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func convertChatMessages(messages []Message) ([]apiMessage, error) {
	seenReasoning := map[string]struct{}{}
	out := make([]apiMessage, 0, len(messages))
	for _, message := range messages {
		switch msg := message.(type) {
		case SystemMessage:
			part := apiPart{Type: "text", Text: new(msg.Content)}
			if cc := cacheControlFromOptions(msg.ProviderOptions); cc != nil {
				part.CacheControl = cc
			}
			out = append(out, apiMessage{Role: "system", Content: []apiPart{part}})
		case UserMessage:
			content, err := convertUserContent(msg.Content, cacheControlFromOptions(msg.ProviderOptions))
			if err != nil {
				return nil, err
			}
			out = append(out, apiMessage{Role: "user", Content: content})
		case AssistantMessage:
			converted, err := convertAssistantMessage(msg, seenReasoning)
			if err != nil {
				return nil, err
			}
			out = append(out, converted)
		case ToolMessage:
			msgs, err := convertToolMessage(msg)
			if err != nil {
				return nil, err
			}
			out = append(out, msgs...)
		default:
			return nil, InvalidPromptError{Message: "unknown message type"}
		}
	}
	return out, nil
}

func convertUserContent(contents []UserContent, msgCC *CacheControl) (any, error) {
	if len(contents) == 1 {
		if t, ok := contents[0].(TextContent); ok && msgCC == nil && cacheControlFromOptions(t.ProviderOptions) == nil {
			return t.Text, nil
		}
	}
	parts := make([]apiPart, 0, len(contents))
	lastText := -1
	for _, content := range contents {
		switch c := content.(type) {
		case TextContent:
			parts = append(parts, apiPart{Type: "text", Text: new(c.Text), CacheControl: cacheControlFromOptions(c.ProviderOptions)})
			lastText = len(parts) - 1
		case FileContent:
			part, err := fileContentPart(c)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		default:
			return nil, InvalidPromptError{Message: "unsupported user content"}
		}
	}
	if msgCC != nil && lastText >= 0 && parts[lastText].CacheControl == nil {
		parts[lastText].CacheControl = msgCC
	}
	return parts, nil
}

func fileContentPart(c FileContent) (apiPart, error) {
	url, media := fileURL(c)
	cc := cacheControlFromOptions(c.ProviderOptions)
	if strings.HasPrefix(media, "image/") || strings.HasPrefix(url, "data:image/") || looksImageURL(url) {
		return apiPart{
			Type:         "image_url",
			ImageURL:     &apiURLPayload{URL: url, Detail: imageDetailFromOptions(c.ProviderOptions)},
			CacheControl: cc,
		}, nil
	}
	if strings.HasPrefix(media, "video/") || strings.HasPrefix(url, "data:video/") {
		return apiPart{
			Type:         "video_url",
			VideoURL:     &apiURLPayload{URL: url, Processing: videoProcessingFromOptions(c.ProviderOptions)},
			CacheControl: cc,
		}, nil
	}
	if strings.HasPrefix(media, "audio/") || strings.HasPrefix(url, "data:audio/") {
		audioMedia := media
		if !strings.HasPrefix(audioMedia, "audio/") {
			audioMedia = getMediaTypeFromDataURL(url, "audio/mpeg")
		}
		format := strings.TrimPrefix(audioMedia, "audio/")
		if format == "mpeg" {
			format = "mp3"
		}
		return apiPart{
			Type:         "input_audio",
			InputAudio:   &apiAudio{Data: getBase64FromDataURL(url), Format: format},
			CacheControl: cc,
		}, nil
	}
	filename := c.Filename
	if opts := c.ProviderOptions.OpenRouter(); opts != nil {
		if v, ok := opts["filename"].(string); ok {
			filename = v
		}
	}
	if strings.HasPrefix(url, "http://") || strings.HasPrefix(url, "https://") {
		return apiPart{Type: "file", File: &apiFile{Filename: filename, FileData: url}}, nil
	}
	return apiPart{Type: "file", File: &apiFile{Filename: filename, FileData: url}, CacheControl: cc}, nil
}

func imageDetailFromOptions(opts ProviderOptions) string {
	or := opts.OpenRouter()
	if or == nil {
		return ""
	}
	detail, _ := or["imageDetail"].(string)
	switch detail {
	case "auto", "low", "high":
		return detail
	default:
		return ""
	}
}

func videoProcessingFromOptions(opts ProviderOptions) string {
	or := opts.OpenRouter()
	if or == nil {
		return ""
	}
	processing, _ := or["videoProcessing"].(string)
	switch processing {
	case "agentic", "static":
		return processing
	default:
		return ""
	}
}

func fileURL(c FileContent) (string, string) {
	media := c.MediaType
	if media == "" {
		media = "application/pdf"
	}
	switch v := c.Data.(type) {
	case string:
		if strings.HasPrefix(v, "http://") || strings.HasPrefix(v, "https://") || strings.HasPrefix(v, "data:") {
			return v, media
		}
		return "data:" + media + ";base64," + v, media
	case []byte:
		return "data:" + media + ";base64," + base64.StdEncoding.EncodeToString(v), media
	default:
		return fmt.Sprint(v), media
	}
}

func convertAssistantMessage(msg AssistantMessage, seen map[string]struct{}) (apiMessage, error) {
	out := apiMessage{Role: "assistant", CacheControl: cacheControlFromOptions(msg.ProviderOptions)}
	var text, reasoning strings.Builder
	var textParts []apiPart
	var toolCallReasoning []ReasoningDetail
	var reasoningPartDetails []ReasoningDetail
	hasPartCacheControl := false
	for _, c := range msg.Content {
		switch p := c.(type) {
		case TextContent:
			text.WriteString(p.Text)
			partCC := cacheControlFromOptions(p.ProviderOptions)
			if partCC != nil {
				hasPartCacheControl = true
			}
			textParts = append(textParts, apiPart{Type: "text", Text: new(p.Text), CacheControl: partCC})
		case ReasoningContent:
			reasoning.WriteString(p.Text)
			if rd, ok := reasoningDetailsFromMetadata(p.ProviderMetadata); ok && len(rd) > 0 {
				reasoningPartDetails = append(reasoningPartDetails, rd...)
			}
		case ToolCallContent:
			args, _ := json.Marshal(p.Input)
			if len(args) == 0 || string(args) == "null" {
				args = []byte("{}")
			}
			out.ToolCalls = append(out.ToolCalls, apiToolCall{ID: p.ToolCallID, Type: "function", Function: apiFunctionCall{Name: p.ToolName, Arguments: string(args)}})
			if len(toolCallReasoning) == 0 {
				if rd, ok := reasoningDetailsFromMetadata(p.ProviderMetadata); ok && len(rd) > 0 {
					toolCallReasoning = rd
				}
			}
		}
	}
	// Select reasoning_details by upstream priority BEFORE deduplicating against
	// `seen`, so lower-priority part metadata cannot consume IDs needed by
	// higher-priority message-level or tool-call reasoning_details.
	var candidateDetails []ReasoningDetail
	if rd, ok := reasoningDetailsFromOptions(msg.ProviderOptions); ok {
		candidateDetails = rd
	} else if len(toolCallReasoning) > 0 {
		candidateDetails = toolCallReasoning
	} else if len(reasoningPartDetails) > 0 {
		candidateDetails = reasoningPartDetails
	}
	if len(candidateDetails) > 0 {
		out.ReasoningDetails = filterReasoningDetails(candidateDetails, seen)
	}
	if annotations, ok := msg.ProviderOptions.OpenRouter()["annotations"]; ok {
		out.Annotations = annotations
	}
	if hasPartCacheControl {
		out.Content = textParts
	} else if text.Len() > 0 {
		out.Content = text.String()
	} else {
		out.Content = nil
	}
	if reasoning.Len() > 0 && len(out.ReasoningDetails) > 0 {
		out.Reasoning = reasoning.String()
	}
	return out, nil
}

func convertToolMessage(msg ToolMessage) ([]apiMessage, error) {
	out := make([]apiMessage, 0, len(msg.Content))
	for _, c := range msg.Content {
		tr, ok := c.(ToolResultContent)
		if !ok {
			return nil, InvalidPromptError{Message: "unsupported tool content"}
		}
		var content any
		switch v := tr.Output.(type) {
		case string:
			content = v
		case []UserContent:
			converted, err := convertUserContent(v, nil)
			if err != nil {
				return nil, err
			}
			content = converted
		default:
			b, _ := json.Marshal(v)
			content = string(b)
		}
		cc := cacheControlFromOptions(msg.ProviderOptions)
		if cc == nil {
			cc = cacheControlFromOptions(tr.ProviderOptions)
		}
		out = append(out, apiMessage{Role: "tool", Content: content, ToolCallID: tr.ToolCallID, Name: tr.ToolName, CacheControl: cc})
	}
	return out, nil
}

func cacheControlFromOptions(opts ProviderOptions) *CacheControl {
	for _, key := range []string{"openrouter", "anthropic"} {
		m := opts[key]
		if m == nil {
			continue
		}
		for _, ccKey := range []string{"cacheControl", "cache_control"} {
			if v, ok := m[ccKey]; ok {
				switch c := v.(type) {
				case CacheControl:
					if c.Type != "" {
						return &c
					}
					continue
				case *CacheControl:
					if c != nil && c.Type != "" {
						return c
					}
					continue
				}
				b, _ := json.Marshal(v)
				var cc CacheControl
				if json.Unmarshal(b, &cc) == nil && cc.Type != "" {
					return &cc
				}
			}
		}
	}
	return nil
}

func cacheControlFromMetadata(md ProviderMetadata) *CacheControl {
	if len(md) == 0 {
		return nil
	}
	opts := make(ProviderOptions, len(md))
	for k, v := range md {
		if m, ok := v.(map[string]any); ok {
			opts[k] = m
		}
	}
	return cacheControlFromOptions(opts)
}

func reasoningDetailsFromOptions(opts ProviderOptions) ([]ReasoningDetail, bool) {
	if opts.OpenRouter() == nil {
		return nil, false
	}
	v, ok := opts.OpenRouter()["reasoning_details"]
	if !ok {
		return nil, false
	}
	return decodeReasoningDetails(v), true
}

func reasoningDetailsFromMetadata(md ProviderMetadata) ([]ReasoningDetail, bool) {
	v, ok := md["openrouter"].(map[string]any)
	if !ok {
		return nil, false
	}
	raw, ok := v["reasoning_details"]
	if !ok {
		return nil, false
	}
	return decodeReasoningDetails(raw), true
}

func decodeReasoningDetails(v any) []ReasoningDetail {
	b, _ := json.Marshal(v)
	var out []ReasoningDetail
	_ = json.Unmarshal(b, &out)
	return out
}

func filterReasoningDetails(in []ReasoningDetail, seen map[string]struct{}) []ReasoningDetail {
	out := make([]ReasoningDetail, 0, len(in))
	for _, d := range in {
		if d.Type == "" {
			continue
		}
		if d.Type == "reasoning.text" && d.Signature == "" && (strings.Contains(d.Format, "anthropic") || strings.Contains(d.Format, "gemini")) {
			continue
		}
		key := d.ID
		if key == "" {
			key = d.Type + ":" + d.Format + ":" + d.Data + ":" + d.Signature + ":" + d.Text + ":" + d.Summary
		}
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, d)
	}
	return out
}

func looksImageURL(s string) bool {
	l := strings.ToLower(s)
	return strings.HasSuffix(l, ".jpg") || strings.HasSuffix(l, ".jpeg") || strings.HasSuffix(l, ".png") || strings.HasSuffix(l, ".gif") || strings.HasSuffix(l, ".webp")
}
