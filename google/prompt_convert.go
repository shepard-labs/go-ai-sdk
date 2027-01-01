package google

// prompt_convert.go mirrors the upstream convert-to-google-messages.ts module.
// It walks the [GenerateOptions.Messages] slice, hoists system messages into a
// top-level systemInstruction, maps roles to "user" / "model", and converts
// each part of a content message into a wire [internal.APIPart].
//
// Special cases:
//
//   - System messages must be at the beginning of the conversation; a system
//     message that follows a non-system message produces an InvalidPromptError.
//   - Gemma models receive the joined system text prepended to the first user
//     message's parts (with a trailing "\n\n"); the top-level
//     systemInstruction is omitted.
//   - Assistant ToolResultContent (client-side) is dropped — tool results are
//     not echoed in the model role.
//   - Server tool responses (those with serverToolCallId / serverToolType in
//     provider options) are appended to the last "model" content rather than
//     pushed as a new "user" content.
//   - Thought signatures on assistant parts are round-tripped into
//     part.thoughtSignature.
//   - For Gemma and pre-Gemini-3 models, tool-result content is collapsed to a
//     single functionResponse with response.content = <text>; image parts are
//     emitted as sibling top-level inlineData parts.
//   - For Gemini 3+, tool-result content of type "content" may carry
//     []ContentPart that is split into response.content (text) and
//     functionResponse.parts[] (inlineData).

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"strings"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

var (
	base64DataURLPattern    = regexp.MustCompile(`(?s)^data:([^;,]+);base64,(.+)$`)
	gsURLPattern            = regexp.MustCompile(`^gs://.*$`)
	gcsFunctionResponseMIME = map[string]bool{
		"image/png":       true,
		"image/jpeg":      true,
		"image/webp":      true,
		"application/pdf": true,
		"text/plain":      true,
	}
)

// PromptConvertOptions configures endpoint-dependent behavior when converting
// SDK messages to Gemini wire contents.
type PromptConvertOptions struct {
	// IncludeFunctionCallIDs controls whether functionCall.id and
	// functionResponse.id are emitted on the wire. Gemini Developer API
	// accepts them; Vertex AI rejects them. Defaults to true in ConvertPrompt.
	IncludeFunctionCallIDs bool
	// IsVertexLike reports whether the request targets Vertex AI (or uses
	// vertex provider options). When true, supported gs:// tool-result file
	// URLs are forwarded natively as functionResponse.parts[].fileData on
	// Gemini 3+, while Google Generative Language Files API URLs are not.
	// When unset and IncludeFunctionCallIDs is false, Vertex behavior is
	// inferred so callers passing only IncludeFunctionCallIDs: !isVertex get
	// both rules.
	IsVertexLike bool
}

func (o PromptConvertOptions) isVertexLike() bool {
	return o.IsVertexLike || !o.IncludeFunctionCallIDs
}

// ConvertPrompt walks opts.Messages and returns the wire contents, optional
// top-level system instruction, and any non-fatal warnings (e.g. dropped
// unknown parts).
func ConvertPrompt(modelID string, opts GenerateOptions) ([]internal.APIContent, *internal.APIContent, []Warning, error) {
	return ConvertPromptWithOptions(modelID, opts, PromptConvertOptions{
		IncludeFunctionCallIDs: true,
	})
}

// ConvertPromptWithOptions walks opts.Messages using the supplied endpoint
// options and returns the wire contents, optional top-level system
// instruction, and any non-fatal warnings (e.g. dropped unknown parts).
func ConvertPromptWithOptions(modelID string, opts GenerateOptions, pOpts PromptConvertOptions) ([]internal.APIContent, *internal.APIContent, []Warning, error) {
	contents, system, warnings, err := convertToGoogleMessages(modelID, opts.Messages, pOpts)
	if err != nil {
		return nil, nil, warnings, err
	}
	return contents, system, warnings, nil
}

// convertToGoogleMessages is the main prompt-conversion entry point.
func convertToGoogleMessages(modelID string, messages []Message, pOpts PromptConvertOptions) ([]internal.APIContent, *internal.APIContent, []Warning, error) {
	cap := ModelCapabilitiesForID(modelID)
	supportsFunctionResponseParts := isGemini3(modelID)
	gemma := isGemma(modelID)
	codeExecCallIDs := make(map[string]bool)

	var systemTexts []string
	var systemSeen bool
	// currentUserOrModel is the role of the most recent content we have not
	// finalized; "user" or "model". Empty at the start.
	var currentRole string
	var currentParts []internal.APIPart
	var contents []internal.APIContent
	var warnings []Warning

	flushCurrent := func() {
		if currentRole == "" {
			return
		}
		if len(currentParts) == 0 {
			// Reset state but do not emit an empty content turn.
			currentRole = ""
			return
		}
		contents = append(contents, internal.APIContent{Role: currentRole, Parts: append([]internal.APIPart(nil), currentParts...)})
		currentParts = nil
		currentRole = ""
	}

	appendPart := func(role string, part internal.APIPart) {
		if currentRole != role {
			flushCurrent()
			currentRole = role
		}
		currentParts = append(currentParts, part)
	}

	for _, message := range messages {
		switch msg := message.(type) {
		case SystemMessage:
			if systemSeen || len(contents) > 0 || currentRole != "" {
				return nil, nil, warnings, InvalidPromptError{Message: "system messages are only supported at the beginning of the conversation"}
			}
			systemSeen = true
			if msg.Content != "" {
				systemTexts = append(systemTexts, msg.Content)
			}
		case UserMessage:
			parts, ws, err := convertUserParts(modelID, msg.Content, cap)
			if err != nil {
				return nil, nil, append(warnings, ws...), err
			}
			warnings = append(warnings, ws...)
			if gemma && len(systemTexts) > 0 {
				// Prepend joined system text to the first user content.
				prelude := internal.APIPart{Text: strings.Join(systemTexts, "\n\n") + "\n\n"}
				parts = append([]internal.APIPart{prelude}, parts...)
				systemTexts = nil
			}
			for _, p := range parts {
				appendPart("user", p)
			}
		case AssistantMessage:
			parts, ws, err := convertAssistantParts(modelID, msg.Content, pOpts, codeExecCallIDs)
			if err != nil {
				return nil, nil, append(warnings, ws...), err
			}
			warnings = append(warnings, ws...)
			for _, p := range parts {
				appendPart("model", p)
			}
		case ToolMessage:
			codeExecParts, userParts, ws, err := convertToolParts(modelID, msg.Content, supportsFunctionResponseParts, pOpts, codeExecCallIDs)
			if err != nil {
				return nil, nil, append(warnings, ws...), err
			}
			warnings = append(warnings, ws...)
			// Decide whether the parts belong in a new "user" content (default)
			// or are appended to the last "model" content (server tool response
			// or native codeExecutionResult replay).
			server := isServerToolResponse(msg)
			if server {
				// Flush any pending content so the model content we want to
				// append to is in `contents` (not in `currentParts`).
				flushCurrent()
				if len(contents) > 0 && contents[len(contents)-1].Role == "model" {
					// Append to the last "model" content.
					last := &contents[len(contents)-1]
					last.Parts = append(last.Parts, codeExecParts...)
					last.Parts = append(last.Parts, userParts...)
					continue
				}
				// No prior model content; fall through to a new user content.
				userParts = append(codeExecParts, userParts...)
			} else if len(codeExecParts) > 0 {
				flushCurrent()
				if len(contents) > 0 && contents[len(contents)-1].Role == "model" {
					last := &contents[len(contents)-1]
					last.Parts = append(last.Parts, codeExecParts...)
				} else {
					userParts = append(codeExecParts, userParts...)
				}
			}
			for _, p := range userParts {
				appendPart("user", p)
			}
		default:
			return nil, nil, warnings, InvalidPromptError{Message: fmt.Sprintf("unsupported message type %T", message)}
		}
	}
	flushCurrent()

	// Build the systemInstruction content.
	var systemContent *internal.APIContent
	if gemma {
		// Gemma: no systemInstruction; system text was prepended to the first
		// user message (or dropped entirely).
		systemContent = nil
	} else if len(systemTexts) > 0 {
		systemContent = &internal.APIContent{
			Role:  "user",
			Parts: []internal.APIPart{{Text: strings.Join(systemTexts, "\n\n")}},
		}
	}

	return contents, systemContent, warnings, nil
}

// convertUserParts converts a slice of [UserContent] into wire [internal.APIPart]s.
func convertUserParts(modelID string, content []UserContent, cap ModelCapabilities) ([]internal.APIPart, []Warning, error) {
	var out []internal.APIPart
	var warnings []Warning
	for _, c := range content {
		parts, ws, err := convertUserPart(c)
		if err != nil {
			return nil, warnings, err
		}
		warnings = append(warnings, ws...)
		out = append(out, parts...)
	}
	return out, warnings, nil
}

func convertUserPart(content UserContent) ([]internal.APIPart, []Warning, error) {
	switch part := content.(type) {
	case TextContent:
		return []internal.APIPart{textPartWithSignature(part.Text, part.ProviderOptions)}, nil, nil
	case ImageContent:
		return imageParts(part)
	case AudioContent:
		return audioDocumentVideoParts("audio", part.Source, part.ProviderOptions)
	case DocumentContent:
		return audioDocumentVideoParts("document", part.Source, part.ProviderOptions)
	case VideoContent:
		return audioDocumentVideoParts("video", part.Source, part.ProviderOptions)
	case FileContent:
		return fileContentParts(part)
	default:
		return nil, nil, nil
	}
}

// imageParts converts an ImageContent into one or two wire parts (inline data
// for "data" sources, file data for "url" / "reference" sources).
func imageParts(part ImageContent) ([]internal.APIPart, []Warning, error) {
	src := part.Source
	if src.Type == "url" || src.Type == "reference" {
		uri := src.URL
		return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
			FileData: &internal.APIFileData{MimeType: src.MediaType, FileURI: uri},
		}, part.ProviderOptions), part.ProviderOptions)}, nil, nil
	}
	data := src.Data
	if data == "" && src.URL != "" {
		// Allow callers to supply base64 in URL.
		data = src.URL
	}
	return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
		InlineData: &internal.APIInlineData{MimeType: src.MediaType, Data: data},
	}, part.ProviderOptions), part.ProviderOptions)}, nil, nil
}

// audioDocumentVideoParts handles audio/document/video content where the wire
// shape is the same as ImageContent.
func audioDocumentVideoParts(kind string, src ImageSource, po ProviderOptions) ([]internal.APIPart, []Warning, error) {
	_ = kind
	if src.Type == "url" || src.Type == "reference" {
		return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
			FileData: &internal.APIFileData{MimeType: src.MediaType, FileURI: src.URL},
		}, po), po)}, nil, nil
	}
	return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
		InlineData: &internal.APIInlineData{MimeType: src.MediaType, Data: src.Data},
	}, po), po)}, nil, nil
}

// fileContentParts converts a FileContent (data/bytes/url) to wire parts.
func fileContentParts(part FileContent) ([]internal.APIPart, []Warning, error) {
	po := part.ProviderOptions
	if u, ok := part.Data.(*url.URL); ok {
		return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
			FileData: &internal.APIFileData{MimeType: part.MediaType, FileURI: formatFileURI(u)},
		}, po), po)}, nil, nil
	}
	if s, ok := part.Data.(string); ok {
		if isLikelyURL(s) {
			return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
				FileData: &internal.APIFileData{MimeType: part.MediaType, FileURI: s},
			}, po), po)}, nil, nil
		}
		// Heuristic: base64 if non-empty and not raw URL.
		return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
			InlineData: &internal.APIInlineData{MimeType: part.MediaType, Data: s},
		}, po), po)}, nil, nil
	}
	if b, ok := part.Data.([]byte); ok {
		return []internal.APIPart{attachFilePartOptions(thoughtSignatureWrap(internal.APIPart{
			InlineData: &internal.APIInlineData{MimeType: part.MediaType, Data: base64.StdEncoding.EncodeToString(b)},
		}, po), po)}, nil, nil
	}
	return nil, nil, InvalidPromptError{Message: fmt.Sprintf("unsupported FileContent.Data type %T", part.Data)}
}

// formatFileURI returns the wire fileUri for a *url.URL, preserving literal
// characters (such as spaces) in gs:// object names instead of percent-encoding
// them via url.URL.String().
func formatFileURI(u *url.URL) string {
	if u == nil {
		return ""
	}
	if strings.EqualFold(u.Scheme, "gs") {
		if u.Opaque != "" {
			return u.Scheme + ":" + u.Opaque
		}
		path := u.Path
		if u.RawPath != "" {
			path = u.RawPath
		}
		out := u.Scheme + "://" + u.Host + path
		if u.RawQuery != "" {
			out += "?" + u.RawQuery
		}
		if u.Fragment != "" {
			out += "#" + u.Fragment
		}
		return out
	}
	return u.String()
}

func isLikelyURL(s string) bool {
	return strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://") || strings.HasPrefix(s, "gs://")
}

// attachFilePartOptions copies any supported per-file provider options onto
// the wire part.
func attachFilePartOptions(part internal.APIPart, po ProviderOptions) internal.APIPart {
	opts := ParseFilePartOptions(po)
	if opts == nil {
		return part
	}
	if opts.MediaResolution != nil {
		part.MediaResolution = opts.MediaResolution
	}
	if opts.MediaProcessing != "" {
		part.MediaProcessing = opts.MediaProcessing
	}
	if opts.DocumentMetadata != nil {
		part.DocumentMetadata = opts.DocumentMetadata
	}
	if opts.SpreadsheetMetadata != nil {
		part.SpreadsheetMetadata = opts.SpreadsheetMetadata
	}
	if opts.AudioMetadata != nil {
		part.AudioMetadata = opts.AudioMetadata
	}
	if opts.VideoMetadata != nil {
		part.VideoMetadata = opts.VideoMetadata
	}
	if opts.ImageMetadata != nil {
		part.ImageMetadata = opts.ImageMetadata
	}
	return part
}

// convertAssistantParts converts assistant content into wire parts. Client-side
// tool results inside assistant content are dropped (return nil).
func convertAssistantParts(modelID string, content []AssistantContent, pOpts PromptConvertOptions, codeExecCallIDs map[string]bool) ([]internal.APIPart, []Warning, error) {
	var out []internal.APIPart
	var warnings []Warning
	modelResponseHasSignedFunctionCall := false
	for _, c := range content {
		switch part := c.(type) {
		case TextContent:
			out = append(out, textPartWithSignature(part.Text, part.ProviderOptions))
		case ReasoningContent:
			thought := true
			p := internal.APIPart{
				Text:    part.Text,
				Thought: &thought,
			}
			if sig := thoughtSignatureFrom(part.ProviderOptions, "thoughtSignature", part.Signature); sig != "" {
				p.ThoughtSignature = sig
			}
			out = append(out, p)
		case ToolCallContent:
			p, ws, err := assistantToolCallPart(modelID, part, pOpts, codeExecCallIDs, &modelResponseHasSignedFunctionCall)
			if err != nil {
				return nil, warnings, err
			}
			warnings = append(warnings, ws...)
			out = append(out, p)
		case ExecutableCodeContent:
			out = append(out, internal.APIPart{
				ExecutableCode: &internal.APIExecutableCode{Language: part.Language, Code: part.Code},
			})
		case CodeExecutionResultContent:
			out = append(out, internal.APIPart{
				CodeExecutionResult: &internal.APICodeExecutionResult{Outcome: part.Outcome, Output: part.Output},
			})
		default:
			// ToolResultContent only implements ToolContent; it cannot appear
			// here. Upstream also drops assistant-side tool results.
			warnings = append(warnings, Warning{Type: "other", Feature: fmt.Sprintf("%T", c), Message: "unrecognized assistant content; dropped"})
		}
	}
	return out, warnings, nil
}

// assistantToolCallPart converts a single ToolCallContent into a wire part
// (executableCode for provider-executed code_execution, toolCall for
// server-side, or functionCall for client-side).
func assistantToolCallPart(modelID string, part ToolCallContent, pOpts PromptConvertOptions, codeExecCallIDs map[string]bool, modelResponseHasSignedFunctionCall *bool) (internal.APIPart, []Warning, error) {
	if part.ProviderExecuted && part.ToolName == "code_execution" {
		execCode, err := parseCodeExecutionInput(part.Input)
		if err != nil {
			return internal.APIPart{}, nil, err
		}
		if part.ToolCallID != "" {
			codeExecCallIDs[part.ToolCallID] = true
		}
		return internal.APIPart{ExecutableCode: execCode}, nil, nil
	}

	var warnings []Warning
	// Server tool call: Tool has Type=="provider" with serverToolType metadata
	// OR the input ToolCallContent has a serverToolCallId.
	serverType, isServer := serverToolTypeFromMetadata(part.ProviderMetadata)
	sig := thoughtSignatureFromMetadata(part.ProviderMetadata)
	hadSig := sig != ""

	// Gemini 3 signs only the first standard function call in a parallel
	// model response; subsequent unsigned standard calls in the same turn
	// legitimately have no signature. Server tool calls do not seed this flag.
	shouldSkipMissingSignatureMitigation := !isServer && !hadSig && modelResponseHasSignedFunctionCall != nil && *modelResponseHasSignedFunctionCall
	if isGemini3(modelID) && !hadSig && !shouldSkipMissingSignatureMitigation {
		sig = SkipThoughtSignatureValidator
		warnings = append(warnings, Warning{
			Type:    "other",
			Feature: "thoughtSignature",
			Message: fmt.Sprintf("injected SkipThoughtSignatureValidator sentinel for tool call %q on Gemini 3+; see https://ai.google.dev/gemini-api/docs/thought-signatures", part.ToolName),
		})
	}
	if !isServer && hadSig && modelResponseHasSignedFunctionCall != nil {
		*modelResponseHasSignedFunctionCall = true
	}

	if isServer {
		toolCall := &internal.APIServerToolCall{
			ToolType: serverType,
			ID:       part.ToolCallID,
		}
		if len(part.Input) > 0 {
			toolCall.Args = part.Input
		}
		wire := internal.APIPart{ToolCall: toolCall}
		if sig != "" {
			wire.ThoughtSignature = sig
		}
		return wire, warnings, nil
	}
	fc := &internal.APIFunctionCall{Name: part.ToolName}
	if pOpts.IncludeFunctionCallIDs && part.ToolCallID != "" {
		fc.ID = part.ToolCallID
	}
	if len(part.Input) > 0 {
		fc.Args = part.Input
	}
	wire := internal.APIPart{FunctionCall: fc}
	if sig != "" {
		wire.ThoughtSignature = sig
	}
	return wire, warnings, nil
}

func parseCodeExecutionInput(raw json.RawMessage) (*internal.APIExecutableCode, error) {
	data := raw
	if len(data) == 0 {
		return nil, InvalidPromptError{Message: "code_execution tool call input is empty"}
	}
	// Handle double-encoded JSON string input (matching upstream).
	var encoded string
	if err := json.Unmarshal(data, &encoded); err == nil {
		data = json.RawMessage(encoded)
	}
	var parsed struct {
		Language *string `json:"language"`
		Code     *string `json:"code"`
	}
	if err := json.Unmarshal(data, &parsed); err != nil {
		return nil, InvalidPromptError{Message: fmt.Sprintf("invalid code_execution tool call input: %v", err)}
	}
	if parsed.Language == nil || parsed.Code == nil {
		return nil, InvalidPromptError{Message: "code_execution tool call input requires string language and code fields"}
	}
	return &internal.APIExecutableCode{
		Language: *parsed.Language,
		Code:     *parsed.Code,
	}, nil
}

func parseCodeExecutionOutput(val any) (*internal.APICodeExecutionResult, error) {
	if val == nil {
		return nil, InvalidPromptError{Message: "code_execution tool result output is nil"}
	}
	data, err := json.Marshal(val)
	if err != nil {
		return nil, InvalidPromptError{Message: fmt.Sprintf("invalid code_execution tool result output: %v", err)}
	}
	var parsed struct {
		Outcome *string `json:"outcome"`
		Output  *string `json:"output"`
	}
	if err := json.Unmarshal(data, &parsed); err != nil {
		return nil, InvalidPromptError{Message: fmt.Sprintf("invalid code_execution tool result output: %v", err)}
	}
	if parsed.Outcome == nil || parsed.Output == nil {
		return nil, InvalidPromptError{Message: "code_execution tool result output requires string outcome and output fields"}
	}
	return &internal.APICodeExecutionResult{
		Outcome: *parsed.Outcome,
		Output:  *parsed.Output,
	}, nil
}

// isServerToolResponse reports whether the tool message's provider options
// indicate a server-side (provider-executed) tool result.
func isServerToolResponse(msg ToolMessage) bool {
	if hasServerToolMarker(msg.ProviderOptions) {
		return true
	}
	for _, c := range msg.Content {
		if tr, ok := c.(ToolResultContent); ok {
			if hasServerToolMarker(tr.ProviderOptions) {
				return true
			}
		}
	}
	return false
}

func hasServerToolMarker(po ProviderOptions) bool {
	if po == nil {
		return false
	}
	for _, ns := range []string{"google", "googleVertex", "vertex"} {
		raw, ok := po[ns]
		if !ok {
			continue
		}
		if _, ok := raw["serverToolCallId"]; ok {
			return true
		}
		if _, ok := raw["serverToolType"]; ok {
			return true
		}
	}
	return false
}

// convertToolParts converts tool-result contents into native codeExecutionResult
// parts (to append to the preceding "model" content) and remaining wire parts
// (for the "user" content or server tool response).
func convertToolParts(modelID string, content []ToolContent, supportsFunctionResponseParts bool, pOpts PromptConvertOptions, codeExecCallIDs map[string]bool) ([]internal.APIPart, []internal.APIPart, []Warning, error) {
	var codeExecParts []internal.APIPart
	var out []internal.APIPart
	var warnings []Warning
	for _, c := range content {
		tr, ok := c.(ToolResultContent)
		if !ok {
			warnings = append(warnings, Warning{Type: "other", Feature: fmt.Sprintf("%T", c), Message: "unrecognized tool content; dropped"})
			continue
		}
		serverType, isServer := serverToolTypeFromMetadata(tr.ProviderOptions)
		if tr.Output.Type == "json" && (codeExecCallIDs[tr.ToolCallID] || (isServer && serverType == "code_execution")) {
			res, err := parseCodeExecutionOutput(tr.Output.Value)
			if err != nil {
				return nil, nil, warnings, err
			}
			codeExecParts = append(codeExecParts, internal.APIPart{CodeExecutionResult: res})
			continue
		}
		parts, ws, err := toolResultParts(modelID, tr, supportsFunctionResponseParts, pOpts)
		if err != nil {
			return nil, nil, append(warnings, ws...), err
		}
		warnings = append(warnings, ws...)
		out = append(out, parts...)
	}
	return codeExecParts, out, warnings, nil
}

func toolResultParts(modelID string, tr ToolResultContent, supportsFunctionResponseParts bool, pOpts PromptConvertOptions) ([]internal.APIPart, []Warning, error) {
	_ = modelID
	// Server tool response? Check both ProviderOptions (caller-set) and
	// ProviderMetadata (read-back from a prior response).
	if serverType, isServer := serverToolTypeFromMetadata(tr.ProviderOptions); isServer {
		wire := internal.APIPart{
			ToolResponse: &internal.APIServerToolResponse{
				ToolType: serverType,
				ID:       tr.ToolCallID,
			},
		}
		if raw, ok := marshalToolResultValue(tr.Output); ok {
			wire.ToolResponse.Response = raw
		}
		if sig := thoughtSignatureFrom(tr.ProviderOptions, "thoughtSignature", ""); sig != "" {
			wire.ThoughtSignature = sig
		}
		return []internal.APIPart{wire}, nil, nil
	}

	// Client-side function response.
	if supportsFunctionResponseParts && tr.Output.Type == "content" {
		return gemini3FunctionResponseWithContent(tr, pOpts)
	}
	return legacyFunctionResponse(tr, pOpts)
}

func parseBase64DataURL(value string) (*internal.APIInlineData, bool) {
	match := base64DataURLPattern.FindStringSubmatch(value)
	if match == nil {
		return nil, false
	}
	return &internal.APIInlineData{
		MimeType: match[1],
		Data:     match[2],
	}, true
}

func isFullMediaType(mt string) bool {
	if mt == "" || strings.ContainsAny(mt, " \t\r\n") {
		return false
	}
	parts := strings.SplitN(mt, "/", 2)
	return len(parts) == 2 && parts[0] != "" && parts[1] != ""
}

func baseMediaType(mt string) string {
	base, _, _ := strings.Cut(mt, ";")
	return strings.ToLower(strings.TrimSpace(base))
}

func isSupportedToolResultFileURI(uri, mimeType string, pOpts PromptConvertOptions) bool {
	if !isFullMediaType(mimeType) {
		return false
	}
	if pOpts.isVertexLike() {
		return gsURLPattern.MatchString(uri) && gcsFunctionResponseMIME[baseMediaType(mimeType)]
	}
	return googleFilesURLPattern.MatchString(uri)
}

// gemini3FunctionResponseWithContent splits a "content" output into
// response.content (joined text) and functionResponse.parts[] (inlineData for
// data payloads / base64 data URLs, fileData for supported Google Files API or
// Vertex GCS URLs, JSON-stringified text otherwise).
func gemini3FunctionResponseWithContent(tr ToolResultContent, pOpts PromptConvertOptions) ([]internal.APIPart, []Warning, error) {
	partsAny, ok := tr.Output.Value.([]ContentPart)
	if !ok {
		// Fall back to legacy path.
		return legacyFunctionResponse(tr, pOpts)
	}
	var textChunks []string
	var frParts []internal.APIPart
	for _, p := range partsAny {
		if p.Text != "" {
			textChunks = append(textChunks, p.Text)
		}
		if p.InlineData != nil {
			part := internal.APIPart{
				InlineData: &internal.APIInlineData{MimeType: p.InlineData.MimeType, Data: p.InlineData.Data},
			}
			frParts = append(frParts, attachFilePartOptions(part, p.ProviderOptions))
		}
		if p.FileData != nil {
			if inline, ok := parseBase64DataURL(p.FileData.FileURI); ok {
				part := internal.APIPart{InlineData: inline}
				frParts = append(frParts, attachFilePartOptions(part, p.ProviderOptions))
			} else if isSupportedToolResultFileURI(p.FileData.FileURI, p.FileData.MimeType, pOpts) {
				part := internal.APIPart{
					FileData: &internal.APIFileData{MimeType: p.FileData.MimeType, FileURI: p.FileData.FileURI},
				}
				frParts = append(frParts, attachFilePartOptions(part, p.ProviderOptions))
			} else {
				// Unsupported URLs are JSON-stringified as text per upstream.
				b, _ := json.Marshal(map[string]any{"fileData": map[string]any{"fileUri": p.FileData.FileURI, "mimeType": p.FileData.MimeType}})
				textChunks = append(textChunks, string(b))
			}
		}
	}
	content := "Tool executed successfully."
	if len(textChunks) > 0 {
		content = strings.Join(textChunks, "\n")
	}
	resp := map[string]any{"content": content}
	raw, _ := json.Marshal(resp)
	fr := &internal.APIFunctionResponse{
		Name:     tr.ToolCallID,
		Response: raw,
	}
	if pOpts.IncludeFunctionCallIDs && tr.ToolCallID != "" {
		fr.ID = tr.ToolCallID
	}
	if len(frParts) > 0 {
		fr.Parts = frParts
	}
	return []internal.APIPart{{FunctionResponse: fr}}, nil, nil
}

// legacyFunctionResponse formats non-Gemini-3 multimodal "content" outputs as
// sibling top-level inlineData parts (+ marker text) and functionResponse
// parts, and formats scalar/error/json outputs under response.content or
// response.error.
func legacyFunctionResponse(tr ToolResultContent, pOpts PromptConvertOptions) ([]internal.APIPart, []Warning, error) {
	if tr.Output.Type == "content" {
		if partsAny, ok := tr.Output.Value.([]ContentPart); ok {
			var out []internal.APIPart
			for _, p := range partsAny {
				if p.Text != "" {
					resp := map[string]any{"content": p.Text}
					raw, _ := json.Marshal(resp)
					fr := &internal.APIFunctionResponse{
						Name:     tr.ToolCallID,
						Response: raw,
					}
					if pOpts.IncludeFunctionCallIDs && tr.ToolCallID != "" {
						fr.ID = tr.ToolCallID
					}
					out = append(out, internal.APIPart{FunctionResponse: fr})
				}
				if p.InlineData != nil {
					out = append(out,
						internal.APIPart{
							InlineData: &internal.APIInlineData{MimeType: p.InlineData.MimeType, Data: p.InlineData.Data},
						},
						internal.APIPart{Text: legacyFileSuccessMessage(p.InlineData.MimeType)},
					)
				}
				if p.FileData != nil {
					if inline, ok := parseBase64DataURL(p.FileData.FileURI); ok {
						out = append(out,
							internal.APIPart{InlineData: inline},
							internal.APIPart{Text: legacyFileSuccessMessage(inline.MimeType)},
						)
					} else {
						b, _ := json.Marshal(map[string]any{"fileData": map[string]any{"fileUri": p.FileData.FileURI, "mimeType": p.FileData.MimeType}})
						out = append(out, internal.APIPart{Text: string(b)})
					}
				}
			}
			return out, nil, nil
		}
	}

	var resp map[string]any
	switch tr.Output.Type {
	case "text":
		resp = map[string]any{"content": stringOrSprint(tr.Output.Value)}
	case "error-text":
		resp = map[string]any{"error": stringOrSprint(tr.Output.Value)}
	case "execution-denied":
		resp = map[string]any{"error": executionDeniedMessage(tr.Output)}
	case "json":
		val, err := serializeFunctionResponseContent(tr.Output.Value)
		if err != nil {
			return nil, nil, err
		}
		resp = map[string]any{"content": val}
	case "error-json":
		val, err := serializeFunctionResponseContent(tr.Output.Value)
		if err != nil {
			return nil, nil, err
		}
		resp = map[string]any{"error": val}
	default:
		resp = map[string]any{"content": ""}
	}

	raw, err := json.Marshal(resp)
	if err != nil {
		return nil, nil, err
	}
	fr := &internal.APIFunctionResponse{
		Name:     tr.ToolCallID,
		Response: raw,
	}
	if pOpts.IncludeFunctionCallIDs && tr.ToolCallID != "" {
		fr.ID = tr.ToolCallID
	}
	return []internal.APIPart{{FunctionResponse: fr}}, nil, nil
}

func legacyFileSuccessMessage(mimeType string) string {
	kind := "file"
	if strings.HasPrefix(baseMediaType(mimeType), "image/") {
		kind = "image"
	}
	return "Tool executed successfully and returned this " + kind + " as a response"
}

func stringOrSprint(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if v == nil {
		return ""
	}
	return fmt.Sprint(v)
}

func executionDeniedMessage(out ToolResultOutput) string {
	if out.Reason != "" {
		return out.Reason
	}
	if s, ok := out.Value.(string); ok && s != "" {
		return s
	}
	return "Tool call execution denied."
}

// containsJSONSchemaReference reports whether v contains a "$ref" object key.
// Google reserves {"$ref": displayName} in structured function responses for
// multimodal parts, so values containing "$ref" must be JSON-stringified.
func containsJSONSchemaReference(v any) bool {
	switch val := v.(type) {
	case map[string]any:
		for k, nested := range val {
			if k == "$ref" || containsJSONSchemaReference(nested) {
				return true
			}
		}
	case []any:
		for _, item := range val {
			if containsJSONSchemaReference(item) {
				return true
			}
		}
	}
	return false
}

func serializeFunctionResponseContent(v any) (any, error) {
	if v == nil {
		return nil, nil
	}
	if containsJSONSchemaReference(v) {
		b, err := json.Marshal(v)
		if err != nil {
			return nil, err
		}
		return string(b), nil
	}
	// Verify JSON-serializability and preserve structured JSON as-is.
	if _, err := json.Marshal(v); err != nil {
		return nil, err
	}
	return v, nil
}

func marshalToolResultValue(out ToolResultOutput) (json.RawMessage, bool) {
	switch out.Type {
	case "text":
		b, _ := json.Marshal(map[string]any{"content": stringOrSprint(out.Value)})
		return b, true
	case "error-text":
		b, _ := json.Marshal(map[string]any{"error": stringOrSprint(out.Value)})
		return b, true
	case "execution-denied":
		b, _ := json.Marshal(map[string]any{"error": executionDeniedMessage(out)})
		return b, true
	case "json":
		b, err := json.Marshal(out.Value)
		if err != nil {
			return nil, false
		}
		return b, true
	case "error-json":
		val, err := serializeFunctionResponseContent(out.Value)
		if err != nil {
			return nil, false
		}
		b, err := json.Marshal(map[string]any{"error": val})
		if err != nil {
			return nil, false
		}
		return b, true
	}
	return nil, false
}

// textPartWithSignature returns a TextPart possibly carrying a thoughtSignature.
func textPartWithSignature(text string, po ProviderOptions) internal.APIPart {
	p := internal.APIPart{Text: text}
	if sig := thoughtSignatureFrom(po, "thoughtSignature", ""); sig != "" {
		p.ThoughtSignature = sig
	}
	return p
}

// thoughtSignatureWrap attaches a thoughtSignature to a part built from
// per-part provider options.
func thoughtSignatureWrap(part internal.APIPart, po ProviderOptions) internal.APIPart {
	if sig := thoughtSignatureFrom(po, "thoughtSignature", ""); sig != "" {
		part.ThoughtSignature = sig
	}
	return part
}

// thoughtSignatureFrom reads a thoughtSignature from a provider options map.
// It checks the "google" key first, then falls back to "googleVertex" and
// "vertex" for cross-namespace callers. When the per-field value is the
// literal string from a struct (e.g. ReasoningContent.Signature), that
// override is preferred.
func thoughtSignatureFrom(po ProviderOptions, key, fallback string) string {
	if fallback != "" {
		return fallback
	}
	if po == nil {
		return ""
	}
	for _, ns := range []string{"google", "googleVertex", "vertex"} {
		raw, ok := po[ns]
		if !ok {
			continue
		}
		if v, ok := raw[key]; ok {
			if s, ok := v.(string); ok {
				return s
			}
		}
	}
	return ""
}

// thoughtSignatureFromMetadata reads a thoughtSignature from a ProviderMetadata
// map. ProviderMetadata is the SDK's read-back metadata type (map[string]any).
func thoughtSignatureFromMetadata(pm ProviderMetadata) string {
	if pm == nil {
		return ""
	}
	for _, ns := range []string{"google", "googleVertex", "vertex"} {
		raw, ok := pm[ns].(map[string]any)
		if !ok {
			continue
		}
		if s, ok := raw["thoughtSignature"].(string); ok {
			return s
		}
	}
	return ""
}

// serverToolTypeFromMetadata returns the serverToolType and a boolean
// indicating presence. Accepts ProviderOptions (caller input) or ProviderMetadata
// (read-back values).
func serverToolTypeFromMetadata(m any) (string, bool) {
	po, _ := m.(ProviderOptions)
	if po != nil {
		for _, ns := range []string{"google", "googleVertex", "vertex"} {
			raw, ok := po[ns]
			if !ok {
				continue
			}
			if v, ok := raw["serverToolType"].(string); ok && v != "" {
				return v, true
			}
		}
	}
	pm, _ := m.(ProviderMetadata)
	if pm != nil {
		for _, ns := range []string{"google", "googleVertex", "vertex"} {
			raw, ok := pm[ns].(map[string]any)
			if !ok {
				continue
			}
			if v, ok := raw["serverToolType"].(string); ok && v != "" {
				return v, true
			}
		}
	}
	return "", false
}
