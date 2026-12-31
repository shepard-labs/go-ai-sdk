package openaicompatible

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"reflect"
	"strings"
)

var chatRecognizedOptions = map[string]struct{}{
	"user":             {},
	"reasoningEffort":  {},
	"textVerbosity":    {},
	"strictJsonSchema": {},
}

type chatRequestConfig struct {
	Body     map[string]any
	Warnings []Warning
}

// PrepareRequest builds the Chat Completions request body and pre-flight
// warnings, applying any configured request body transform, without making an
// HTTP call.
func (m *openAICompatibleChatLanguageModel) PrepareRequest(opts GenerateOptions) (*PreparedChatRequest, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts)
	if err != nil {
		return nil, err
	}
	warnings := config.Warnings
	body := m.applyRequestBodyTransform(config.Body, &warnings)
	return &PreparedChatRequest{Body: body, Warnings: warnings}, nil
}

// ConvertResponse parses a Chat Completions JSON response body into a
// [GenerateResult] without making an HTTP call.
func (m *openAICompatibleChatLanguageModel) ConvertResponse(body []byte, providerOptions ProviderOptions) (*GenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	return m.parseChatResponseBody(body, nil, nil, providerOptions)
}

func (m *openAICompatibleChatLanguageModel) applyRequestBodyTransform(body map[string]any, warnings *[]Warning) map[string]any {
	if m.provider.transformRequestBodyWithWarnings != nil {
		body = m.provider.transformRequestBodyWithWarnings(body, warnings)
	} else if m.provider.transformRequestBody != nil {
		body = m.provider.transformRequestBody(body)
	}
	if body == nil {
		body = map[string]any{}
	}
	return body
}

func (m *openAICompatibleChatLanguageModel) doGenerateChat(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	prepared, err := m.PrepareRequest(opts)
	if err != nil {
		return nil, err
	}
	bodyBytes, err := json.Marshal(prepared.Body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointChatCompletions, bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}
	result, err := m.parseChatResponse(resp, bodyBytes, opts.ProviderOptions)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(prepared.Warnings, result.Warnings...)
	return result, nil
}

func (m *openAICompatibleChatLanguageModel) buildChatRequest(opts GenerateOptions) (chatRequestConfig, error) {
	providerOptions := cloneProviderOptions(opts.ProviderOptions)
	chatOptions, deprecatedWarnings := mergeChatProviderOptions(m.provider.name, providerOptions)
	passthrough := chatPassthroughOptions(m.provider.name, providerOptions)
	warnings := append([]Warning(nil), deprecatedWarnings...)
	body := map[string]any{"model": m.modelID}
	for k, v := range passthrough {
		body[k] = v
	}
	if value, ok := stringOption(chatOptions, "user"); ok {
		body["user"] = value
	}
	if opts.MaxOutputTokens != nil {
		body["max_tokens"] = *opts.MaxOutputTokens
	}
	if opts.Temperature != nil {
		body["temperature"] = *opts.Temperature
	}
	if opts.TopK != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "topK"})
	}
	if opts.TopP != nil {
		body["top_p"] = *opts.TopP
	}
	if opts.FrequencyPenalty != nil {
		body["frequency_penalty"] = *opts.FrequencyPenalty
	}
	if opts.PresencePenalty != nil {
		body["presence_penalty"] = *opts.PresencePenalty
	}
	if len(opts.StopSequences) > 0 {
		body["stop"] = append([]string(nil), opts.StopSequences...)
	}
	if opts.Seed != nil {
		body["seed"] = *opts.Seed
	}
	if effort, explicitNil, set := reasoningEffortOption(chatOptions); set {
		if explicitNil {
			body["reasoning_effort"] = nil
		} else {
			body["reasoning_effort"] = effort
		}
	} else if _, hasRawReasoningEffort := passthrough["reasoning_effort"]; !hasRawReasoningEffort && opts.Reasoning != "" && opts.Reasoning != ReasoningProviderDefault {
		if m.provider.mapReasoning != nil {
			if mapped := m.provider.mapReasoning(opts.Reasoning, &warnings); mapped != "" && mapped != string(ReasoningProviderDefault) {
				body["reasoning_effort"] = mapped
			}
		} else {
			body["reasoning_effort"] = string(opts.Reasoning)
		}
	}
	if value, ok := stringOption(chatOptions, "textVerbosity"); ok {
		body["verbosity"] = value
	}
	responseFormat, formatWarnings := m.chatResponseFormat(opts, chatOptions)
	warnings = append(warnings, formatWarnings...)
	if responseFormat != nil {
		body["response_format"] = responseFormat
	}
	messages, err := convertChatMessages(
		opts.Messages,
		metadataKeyForProviderOptions(m.provider.name, providerOptions),
		m.provider.name,
		m.provider.supportsMultiPartToolContent,
	)
	if err != nil {
		return chatRequestConfig{}, err
	}
	body["messages"] = messages
	tools, toolWarnings := convertChatTools(opts.Tools)
	warnings = append(warnings, toolWarnings...)
	if len(tools) > 0 {
		body["tools"] = tools
		toolChoice, err := convertChatToolChoice(opts.ToolChoice)
		if err != nil {
			return chatRequestConfig{}, err
		}
		if toolChoice != nil {
			body["tool_choice"] = toolChoice
		}
	}
	return chatRequestConfig{Body: body, Warnings: warnings}, nil
}

func chatPassthroughOptions(name string, opts ProviderOptions) map[string]any {
	out := map[string]any{}
	merge := func(key string) {
		for k, v := range opts[key] {
			if _, recognized := chatRecognizedOptions[k]; recognized {
				continue
			}
			out[k] = v
		}
	}
	merge(name)
	merge(toCamelCase(name))
	return out
}

func reasoningEffortOption(opts map[string]any) (value string, explicitNil bool, set bool) {
	val, exists := opts["reasoningEffort"]
	if !exists {
		return "", false, false
	}
	switch v := val.(type) {
	case nil:
		return "", true, true
	case string:
		if v == "" || v == string(ReasoningProviderDefault) {
			return "", false, false
		}
		return v, false, true
	case *string:
		if v == nil || *v == "" || *v == string(ReasoningProviderDefault) {
			return "", false, false
		}
		return *v, false, true
	case ReasoningEffort:
		if v == "" || v == ReasoningProviderDefault {
			return "", false, false
		}
		return string(v), false, true
	case *ReasoningEffort:
		if v == nil || *v == "" || *v == ReasoningProviderDefault {
			return "", false, false
		}
		return string(*v), false, true
	default:
		return "", false, false
	}
}

func stringOption(opts map[string]any, key string) (string, bool) {
	value, ok := opts[key]
	if !ok {
		return "", false
	}
	s, ok := value.(string)
	return s, ok && s != ""
}

func boolOption(opts map[string]any, key string, fallback bool) bool {
	value, ok := opts[key]
	if !ok {
		return fallback
	}
	if b, ok := value.(bool); ok {
		return b
	}
	if b, ok := value.(*bool); ok && b != nil {
		return *b
	}
	return fallback
}

func (m *openAICompatibleChatLanguageModel) chatResponseFormat(opts GenerateOptions, chatOptions map[string]any) (map[string]any, []Warning) {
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
		return nil, warnings
	}
	if schema != nil && m.provider.supportsStructuredOutputs {
		if name == "" {
			name = "response"
		}
		jsonSchema := map[string]any{"schema": schema, "strict": boolOption(chatOptions, "strictJsonSchema", true), "name": name}
		if description != "" {
			jsonSchema["description"] = description
		}
		return map[string]any{"type": "json_schema", "json_schema": jsonSchema}, warnings
	}
	if schema != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "responseFormat", Details: "JSON response format schema is only supported with structuredOutputs"})
	}
	return map[string]any{"type": "json_object"}, warnings
}

func convertChatMessages(messages []Message, metadataKey, providerName string, supportsMultiPartToolContent bool) ([]map[string]any, error) {
	converted := make([]map[string]any, 0, len(messages))
	for _, message := range messages {
		switch msg := message.(type) {
		case SystemMessage:
			out := providerMetadataForPrompt(msg.ProviderOptions)
			out["role"] = "system"
			out["content"] = msg.Content
			converted = append(converted, out)
		case UserMessage:
			out, err := convertUserMessage(msg, providerName)
			if err != nil {
				return nil, err
			}
			converted = append(converted, out)
		case AssistantMessage:
			out, err := convertAssistantMessage(msg, metadataKey, providerName)
			if err != nil {
				return nil, err
			}
			converted = append(converted, out)
		case ToolMessage:
			outs, err := convertToolMessage(msg, providerName, supportsMultiPartToolContent)
			if err != nil {
				return nil, err
			}
			converted = append(converted, outs...)
		default:
			return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported message type %T", message)}
		}
	}
	return converted, nil
}

func providerMetadataForPrompt(metadata ProviderMetadata) map[string]any {
	out := map[string]any{}
	if metadata == nil {
		return out
	}
	if values, ok := metadata["openaiCompatible"].(map[string]any); ok {
		for k, v := range values {
			out[k] = v
		}
	}
	return out
}

func convertUserMessage(msg UserMessage, providerName string) (map[string]any, error) {
	if len(msg.Content) == 1 {
		switch text := msg.Content[0].(type) {
		case TextContent:
			out := providerMetadataForPrompt(text.ProviderOptions)
			out["role"] = "user"
			out["content"] = text.Text
			return out, nil
		case *TextContent:
			if text != nil {
				out := providerMetadataForPrompt(text.ProviderOptions)
				out["role"] = "user"
				out["content"] = text.Text
				return out, nil
			}
		}
	}
	out := providerMetadataForPrompt(msg.ProviderOptions)
	out["role"] = "user"
	parts := make([]map[string]any, 0, len(msg.Content))
	for _, content := range msg.Content {
		part, err := convertUserContent(content, providerName)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	out["content"] = parts
	return out, nil
}

func convertUserContent(content UserContent, providerName string) (map[string]any, error) {
	switch part := content.(type) {
	case TextContent:
		out := providerMetadataForPrompt(part.ProviderOptions)
		out["type"] = "text"
		out["text"] = part.Text
		return out, nil
	case *TextContent:
		if part == nil {
			return nil, InvalidPromptError{Message: "unsupported user content type <nil>"}
		}
		out := providerMetadataForPrompt(part.ProviderOptions)
		out["type"] = "text"
		out["text"] = part.Text
		return out, nil
	case FileContent:
		return convertUserFileContent(part, providerName)
	case *FileContent:
		if part == nil {
			return nil, InvalidPromptError{Message: "unsupported user content type <nil>"}
		}
		return convertUserFileContent(*part, providerName)
	default:
		return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported user content type %T", content)}
	}
}

func convertUserFileContent(part FileContent, providerName string) (map[string]any, error) {
	metadata := providerMetadataForPrompt(part.ProviderOptions)
	mediaType := part.MediaType

	switch ref := part.Data.(type) {
	case FileReference:
		return convertFileReference(metadata, ref.Reference, providerName)
	case *FileReference:
		if ref == nil {
			return nil, InvalidPromptError{Message: "unsupported file data type <nil>"}
		}
		return convertFileReference(metadata, ref.Reference, providerName)
	case InlineTextData:
		return convertInlineTextFile(metadata, mediaType, ref.Text)
	case *InlineTextData:
		if ref == nil {
			return nil, InvalidPromptError{Message: "unsupported file data type <nil>"}
		}
		return convertInlineTextFile(metadata, mediaType, ref.Text)
	}

	switch {
	case strings.HasPrefix(mediaType, "image/"):
		urlValue, err := fileDataURL(part.Data, mediaType)
		if err != nil {
			return nil, err
		}
		metadata["type"] = "image_url"
		metadata["image_url"] = map[string]any{"url": urlValue}
		return metadata, nil
	case strings.HasPrefix(mediaType, "video/"):
		urlValue, err := fileDataURL(part.Data, mediaType)
		if err != nil {
			return nil, err
		}
		metadata["type"] = "video_url"
		metadata["video_url"] = map[string]any{"url": urlValue}
		return metadata, nil
	case strings.HasPrefix(mediaType, "audio/"):
		if isURLData(part.Data) {
			return nil, UnsupportedFunctionalityError{Functionality: "audio file parts with URLs"}
		}
		format := ""
		switch mediaType {
		case "audio/wav":
			format = "wav"
		case "audio/mp3", "audio/mpeg":
			format = "mp3"
		default:
			return nil, UnsupportedFunctionalityError{Functionality: "audio media type " + mediaType}
		}
		data, err := base64Data(part.Data)
		if err != nil {
			return nil, err
		}
		metadata["type"] = "input_audio"
		metadata["input_audio"] = map[string]any{"data": data, "format": format}
		return metadata, nil
	case mediaType == "application/pdf":
		if isURLData(part.Data) {
			return nil, UnsupportedFunctionalityError{Functionality: "PDF file parts with URLs"}
		}
		data, err := base64Data(part.Data)
		if err != nil {
			return nil, err
		}
		filename := part.Filename
		if filename == "" {
			filename = "document.pdf"
		}
		metadata["type"] = "file"
		metadata["file"] = map[string]any{"filename": filename, "file_data": "data:application/pdf;base64," + data}
		return metadata, nil
	case strings.HasPrefix(mediaType, "text/"):
		text, err := textFileData(part.Data)
		if err != nil {
			return nil, err
		}
		metadata["type"] = "text"
		metadata["text"] = text
		return metadata, nil
	default:
		return nil, UnsupportedFunctionalityError{Functionality: "file part media type " + mediaType}
	}
}

func convertFileReference(metadata map[string]any, refMap map[string]string, providerName string) (map[string]any, error) {
	fileID := ""
	if refMap != nil {
		fileID = refMap[providerName]
	}
	if fileID == "" {
		return nil, NoSuchProviderReferenceError{Provider: providerName, Reference: refMap}
	}
	metadata["type"] = "file"
	metadata["file"] = map[string]any{"file_id": fileID}
	return metadata, nil
}

func convertInlineTextFile(metadata map[string]any, mediaType, text string) (map[string]any, error) {
	if !strings.HasPrefix(mediaType, "text/") {
		return nil, UnsupportedFunctionalityError{Functionality: "text file parts"}
	}
	metadata["type"] = "text"
	metadata["text"] = text
	return metadata, nil
}

func isURLData(data any) bool {
	u, ok := data.(*url.URL)
	return ok && u != nil
}

func fileDataURL(data any, mediaType string) (string, error) {
	if u, ok := data.(*url.URL); ok && u != nil {
		return u.String(), nil
	}
	switch mediaType {
	case "image/*":
		mediaType = "image/jpeg"
	case "video/*":
		mediaType = "video/mp4"
	}
	encoded, err := base64Data(data)
	if err != nil {
		return "", err
	}
	return "data:" + mediaType + ";base64," + encoded, nil
}

func base64Data(data any) (string, error) {
	switch v := data.(type) {
	case []byte:
		return base64.StdEncoding.EncodeToString(v), nil
	case string:
		return v, nil
	default:
		return "", InvalidPromptError{Message: fmt.Sprintf("unsupported file data type %T", data)}
	}
}

func textFileData(data any) (string, error) {
	switch v := data.(type) {
	case *url.URL:
		if v == nil {
			return "", InvalidPromptError{Message: "unsupported file data type <nil>"}
		}
		return v.String(), nil
	case []byte:
		return string(v), nil
	case string:
		decoded, err := base64.StdEncoding.DecodeString(v)
		if err != nil {
			return "", err
		}
		return string(decoded), nil
	default:
		return "", InvalidPromptError{Message: fmt.Sprintf("unsupported file data type %T", data)}
	}
}

func convertAssistantMessage(msg AssistantMessage, metadataKey, providerName string) (map[string]any, error) {
	out := providerMetadataForPrompt(msg.ProviderOptions)
	out["role"] = "assistant"
	var text strings.Builder
	var reasoning strings.Builder
	var toolCalls []map[string]any
	for _, content := range msg.Content {
		switch part := content.(type) {
		case TextContent:
			text.WriteString(part.Text)
		case ReasoningContent:
			reasoning.WriteString(part.Text)
		case ToolCallContent:
			toolCalls = append(toolCalls, convertAssistantToolCall(part, metadataKey, providerName))
		default:
			return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported assistant content type %T", content)}
		}
	}
	if len(toolCalls) > 0 {
		if text.Len() == 0 {
			out["content"] = nil
		} else {
			out["content"] = text.String()
		}
		out["tool_calls"] = toolCalls
	} else {
		out["content"] = text.String()
	}
	if reasoning.Len() > 0 {
		out["reasoning_content"] = reasoning.String()
	}
	return out, nil
}

func convertAssistantToolCall(part ToolCallContent, metadataKey, providerName string) map[string]any {
	out := providerMetadataForPrompt(part.ProviderOptions)
	out["id"] = part.ToolCallID
	out["type"] = "function"
	out["function"] = map[string]any{"name": part.ToolName, "arguments": string(part.Input)}
	if part.ProviderOptions != nil {
		keys := [4]string{metadataKey, providerName, toCamelCase(providerName), "google"}
		seen := make(map[string]struct{}, len(keys))
		for _, key := range keys {
			if key == "" {
				continue
			}
			if _, dup := seen[key]; dup {
				continue
			}
			seen[key] = struct{}{}
			if signature, ok := thoughtSignatureOption(part.ProviderOptions, key); ok {
				out["extra_content"] = map[string]any{"google": map[string]any{"thought_signature": signature}}
				break
			}
		}
	}
	return out
}

func thoughtSignatureOption(opts ProviderMetadata, key string) (string, bool) {
	if opts == nil || key == "" {
		return "", false
	}
	var values map[string]any
	switch v := opts[key].(type) {
	case map[string]any:
		values = v
	case ProviderMetadata:
		values = v
	default:
		return "", false
	}
	signature, exists := values["thoughtSignature"]
	if !exists || signature == nil {
		return "", false
	}
	return thoughtSignatureString(signature)
}

func thoughtSignatureString(signature any) (string, bool) {
	if signature == nil {
		return "", false
	}
	switch v := signature.(type) {
	case string:
		return v, v != ""
	case *string:
		if v == nil || *v == "" {
			return "", false
		}
		return *v, true
	}
	rv := reflect.ValueOf(signature)
	if !rv.IsValid() {
		return "", false
	}
	switch rv.Kind() {
	case reflect.Pointer, reflect.Interface, reflect.Slice, reflect.Map, reflect.Func, reflect.Chan:
		if rv.IsNil() {
			return "", false
		}
	}
	if s, ok := signature.(fmt.Stringer); ok {
		str := s.String()
		return str, str != ""
	}
	if rv.Kind() == reflect.Pointer || rv.Kind() == reflect.UnsafePointer || rv.Kind() == reflect.Func || rv.Kind() == reflect.Chan {
		return "", false
	}
	str := fmt.Sprint(signature)
	if str == "" || str == "<nil>" {
		return "", false
	}
	return str, true
}

func convertToolMessage(msg ToolMessage, providerName string, supportsMultiPartToolContent bool) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(msg.Content))
	for _, content := range msg.Content {
		part, ok := content.(ToolResultContent)
		if !ok {
			return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported tool content type %T", content)}
		}
		if part.Output.Type == "tool-approval-response" {
			continue
		}
		value, err := convertToolResultOutput(part.Output, providerName, supportsMultiPartToolContent)
		if err != nil {
			return nil, err
		}
		message := providerMetadataForPrompt(part.ProviderOptions)
		message["role"] = "tool"
		message["tool_call_id"] = part.ToolCallID
		message["content"] = value
		out = append(out, message)
	}
	return out, nil
}

func convertToolResultOutput(output ToolResultOutput, providerName string, supportsMultiPartToolContent bool) (any, error) {
	switch output.Type {
	case "text", "error-text":
		if value, ok := output.Value.(string); ok {
			return value, nil
		}
		return fmt.Sprint(output.Value), nil
	case "execution-denied":
		if output.Reason != "" {
			return output.Reason, nil
		}
		return "Tool execution denied.", nil
	case "content":
		if supportsMultiPartToolContent {
			return convertMultiPartToolContent(output.Value, providerName)
		}
		bytes, err := json.Marshal(output.Value)
		return string(bytes), err
	case "json", "error-json":
		bytes, err := json.Marshal(output.Value)
		return string(bytes), err
	default:
		return "", InvalidPromptError{Message: "unsupported tool result output type " + output.Type}
	}
}

func convertMultiPartToolContent(value any, providerName string) ([]map[string]any, error) {
	switch items := value.(type) {
	case []UserContent:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			part, err := convertUserContent(item, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	case []TextContent:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			part, err := convertUserContent(item, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	case []*TextContent:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			part, err := convertUserContent(item, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	case []FileContent:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			part, err := convertUserContent(item, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	case []*FileContent:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			part, err := convertUserContent(item, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	case []any:
		parts := make([]map[string]any, 0, len(items))
		for _, item := range items {
			content, ok := item.(UserContent)
			if !ok {
				return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported multi-part tool content item %T", item)}
			}
			part, err := convertUserContent(content, providerName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		}
		return parts, nil
	default:
		return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported multi-part tool content value %T", value)}
	}
}

func convertChatTools(tools []Tool) ([]map[string]any, []Warning) {
	converted := make([]map[string]any, 0, len(tools))
	var warnings []Warning
	for _, tool := range tools {
		switch tool.Type {
		case "function", "":
			function := map[string]any{"name": tool.Name, "parameters": tool.InputSchema}
			if tool.Description != "" {
				function["description"] = tool.Description
			}
			if tool.Strict != nil {
				function["strict"] = *tool.Strict
			}
			converted = append(converted, map[string]any{"type": "function", "function": function})
		case "provider":
			warnings = append(warnings, Warning{Type: "unsupported", Feature: "provider-defined tool " + tool.ID})
		}
	}
	return converted, warnings
}

func convertChatToolChoice(choice *ToolChoice) (any, error) {
	if choice == nil {
		return nil, nil
	}
	switch choice.Type {
	case "auto", "none", "required":
		return choice.Type, nil
	case "tool":
		return map[string]any{"type": "function", "function": map[string]any{"name": choice.ToolName}}, nil
	default:
		return nil, UnsupportedFunctionalityError{Functionality: "tool choice type: " + choice.Type}
	}
}

func (m *openAICompatibleChatLanguageModel) parseChatResponse(resp *apiResponse, requestBody []byte, providerOptions ProviderOptions) (*GenerateResult, error) {
	return m.parseChatResponseBody(resp.Body, resp.Headers, requestBody, providerOptions)
}

func (m *openAICompatibleChatLanguageModel) parseChatResponseBody(body []byte, headers http.Header, requestBody []byte, providerOptions ProviderOptions) (*GenerateResult, error) {
	var decoded chatCompletionResponse
	if err := json.Unmarshal(body, &decoded); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(body)}
	}
	if len(decoded.Choices) == 0 {
		return nil, InvalidResponseDataError{Message: "Response did not contain any choices.", Data: string(body)}
	}
	var decodedMap map[string]any
	if err := json.Unmarshal(body, &decodedMap); err != nil {
		decodedMap = map[string]any{}
	}
	var usage *OpenAICompatibleTokenUsage
	if len(decoded.Usage) > 0 && string(decoded.Usage) != "null" {
		var usageShape chatUsageShape
		if err := json.Unmarshal(decoded.Usage, &usageShape); err != nil {
			return nil, InvalidResponseDataError{Message: err.Error(), Data: string(decoded.Usage)}
		}
		usage = usageShape.toPublic()
		usage.Raw = cloneRawMessage(decoded.Usage)
	}
	metadata := predictionTokenMetadata(m.provider.name, providerOptions, usage)
	if m.provider.metadataExtractor != nil {
		extracted, err := m.provider.metadataExtractor.ExtractMetadata(append([]byte(nil), body...), decodedMap)
		if err != nil {
			return nil, err
		}
		mergeProviderMetadata(metadata, extracted)
	}
	choice := decoded.Choices[0]
	content, contentWarnings, hasRefusal := chatResponseContent(
		choice.Message,
		metadataKeyForProviderOptions(m.provider.name, providerOptions),
		m.provider.nextToolCallID,
	)
	convertedUsage := defaultChatUsage(usage)
	if usage != nil && m.provider.convertUsage != nil {
		convertedUsage = m.provider.convertUsage(*usage)
	}
	var reqMeta RequestMetadata
	if requestBody != nil {
		reqMeta = RequestMetadata{Body: append([]byte(nil), requestBody...)}
	}
	return &GenerateResult{
		Content:          content,
		Warnings:         contentWarnings,
		FinishReason:     finishReasonFromOpenAIWithRefusal(choice.FinishReason, hasRefusal),
		Usage:            convertedUsage,
		ProviderMetadata: metadata,
		Request:          reqMeta,
		Response:         responseMetadata(decoded.ID, decoded.Model, decoded.Created, headers, body),
	}, nil
}

func chatResponseContent(message chatResponseMessage, metadataKey string, nextID func() string) ([]Content, []Warning, bool) {
	var content []Content
	var warnings []Warning
	text, thinking, unrecognized := parseChatContentValue(message.Content)
	if unrecognized {
		warnings = append(warnings, Warning{Type: "other", Feature: "responseContent", Details: "Unrecognized message content shape was dropped."})
	}
	reasoning := message.ReasoningContent
	if reasoning == "" {
		reasoning = message.Reasoning
	}
	if thinking != "" {
		reasoning += thinking
	}
	if reasoning != "" {
		content = append(content, ReasoningContent{Text: reasoning})
	}
	if text != "" {
		content = append(content, TextContent{Text: text})
	}
	refusal := parseRefusalValue(message.Refusal)
	hasRefusal := refusal != ""
	if hasRefusal {
		content = append(content, TextContent{Text: refusal})
	}
	usedIDs := make(map[string]struct{}, len(message.ToolCalls))
	for _, toolCall := range message.ToolCalls {
		if id := strings.TrimSpace(toolCall.ID); id != "" {
			usedIDs[id] = struct{}{}
		}
	}
	for _, toolCall := range message.ToolCalls {
		id := strings.TrimSpace(toolCall.ID)
		if id == "" {
			id = allocateUniqueToolCallID(usedIDs, nextID)
		}
		providerMetadata := ProviderMetadata(nil)
		if toolCall.ExtraContent.Google.ThoughtSignature != nil {
			providerMetadata = ProviderMetadata{metadataKey: map[string]any{"thoughtSignature": *toolCall.ExtraContent.Google.ThoughtSignature}}
		}
		content = append(content, ToolCallContent{ToolCallID: id, ToolName: toolCall.Function.Name, Input: json.RawMessage(toolCall.Function.Arguments), ProviderMetadata: providerMetadata})
	}
	return content, warnings, hasRefusal
}

func allocateUniqueToolCallID(used map[string]struct{}, nextID func() string) string {
	base := ""
	if nextID != nil {
		base = strings.TrimSpace(nextID())
	}
	if base != "" {
		if _, exists := used[base]; !exists {
			used[base] = struct{}{}
			return base
		}
		for suffix := 2; ; suffix++ {
			candidate := fmt.Sprintf("%s_%d", base, suffix)
			if _, exists := used[candidate]; !exists {
				used[candidate] = struct{}{}
				return candidate
			}
		}
	}
	for {
		candidate := fmt.Sprintf("call_%d", toolCallIDCounter.Add(1))
		if _, exists := used[candidate]; !exists {
			used[candidate] = struct{}{}
			return candidate
		}
	}
}

func parseRefusalValue(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var str string
	if err := json.Unmarshal(raw, &str); err != nil {
		return ""
	}
	return str
}

func mergeProviderMetadata(dst, src ProviderMetadata) {
	if src == nil {
		return
	}
	for k, v := range src {
		if dstInner, ok := dst[k].(map[string]any); ok {
			if srcInner, ok := v.(map[string]any); ok {
				for innerK, innerV := range srcInner {
					dstInner[innerK] = innerV
				}
				continue
			}
		}
		dst[k] = v
	}
}

type chatCompletionResponse struct {
	ID      string          `json:"id"`
	Created *int64          `json:"created"`
	Model   string          `json:"model"`
	Choices []chatChoice    `json:"choices"`
	Usage   json.RawMessage `json:"usage"`
}

type chatUsageShape struct {
	PromptTokens        *int `json:"prompt_tokens"`
	CompletionTokens    *int `json:"completion_tokens"`
	TotalTokens         *int `json:"total_tokens"`
	PromptTokensDetails *struct {
		CachedTokens     *int `json:"cached_tokens"`
		CacheWriteTokens *int `json:"cache_write_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails *struct {
		ReasoningTokens          *int `json:"reasoning_tokens"`
		AcceptedPredictionTokens *int `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens *int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *chatUsageShape) toPublic() *OpenAICompatibleTokenUsage {
	if u == nil {
		return nil
	}
	out := &OpenAICompatibleTokenUsage{PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens, TotalTokens: u.TotalTokens}
	if u.PromptTokensDetails != nil {
		out.PromptTokensDetails = &PromptTokensDetails{
			CachedTokens:     u.PromptTokensDetails.CachedTokens,
			CacheWriteTokens: u.PromptTokensDetails.CacheWriteTokens,
		}
	}
	if u.CompletionTokensDetails != nil {
		out.CompletionTokensDetails = &struct {
			ReasoningTokens          *int
			AcceptedPredictionTokens *int
			RejectedPredictionTokens *int
		}{ReasoningTokens: u.CompletionTokensDetails.ReasoningTokens, AcceptedPredictionTokens: u.CompletionTokensDetails.AcceptedPredictionTokens, RejectedPredictionTokens: u.CompletionTokensDetails.RejectedPredictionTokens}
	}
	return out
}

type chatChoice struct {
	Message      chatResponseMessage `json:"message"`
	FinishReason string              `json:"finish_reason"`
}

type chatResponseMessage struct {
	Content          json.RawMessage     `json:"content"`
	Refusal          json.RawMessage     `json:"refusal"`
	ReasoningContent string              `json:"reasoning_content"`
	Reasoning        string              `json:"reasoning"`
	ToolCalls        []chatToolCallShape `json:"tool_calls"`
}

// parseChatContentValue reads a message or delta content value that may be
// either a plain string or an array of thinking/text parts. Thinking parts
// contribute reasoning text, text parts contribute text. Shapes that are
// neither (nor a null/empty payload) and unknown part types report
// unrecognized=true so callers can warn instead of silently dropping them.
func parseChatContentValue(raw json.RawMessage) (text, thinking string, unrecognized bool) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", "", false
	}
	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		return str, "", false
	}
	var parts []map[string]any
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", "", true
	}
	var textBuilder, thinkingBuilder strings.Builder
	for _, part := range parts {
		partType, _ := part["type"].(string)
		switch partType {
		case "text":
			if value, _ := part["text"].(string); value != "" {
				textBuilder.WriteString(value)
			}
		case "thinking":
			if nestedParts, ok := part["thinking"].([]any); ok {
				for _, item := range nestedParts {
					nested, ok := item.(map[string]any)
					if !ok {
						continue
					}
					if nestedType, _ := nested["type"].(string); nestedType == "text" {
						if value, _ := nested["text"].(string); value != "" {
							thinkingBuilder.WriteString(value)
						}
					}
				}
				continue
			}
			value, _ := part["thinking"].(string)
			if value == "" {
				value, _ = part["text"].(string)
			}
			if value != "" {
				thinkingBuilder.WriteString(value)
			}
		default:
			// Unknown part types are dropped with a warning, not silently.
			unrecognized = true
		}
	}
	return textBuilder.String(), thinkingBuilder.String(), unrecognized
}

type chatToolCallShape struct {
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
	ExtraContent struct {
		Google struct {
			ThoughtSignature *string `json:"thought_signature"`
		} `json:"google"`
	} `json:"extra_content"`
}
