package anthropic

import (
	"encoding/json"
	"fmt"
	"strings"
)

type apiMessage struct {
	Role         string                  `json:"role"`
	Content      []apiContentBlock       `json:"content"`
	ClearAt      string                  `json:"clear_at,omitempty"`
	OutputConfig *apiMessageOutputConfig `json:"output_config,omitempty"`
}

type apiMessageOutputConfig struct {
	Effort string `json:"effort,omitempty"`
}

type apiFallbackEndpoint struct {
	Model string `json:"model,omitempty"`
}

// apiToolChangeTool is the `tool` payload of a mid-conversation tool_addition or
// tool_removal content block: either a tool_reference (by name) or a
// tool_definition (by value).
type apiToolChangeTool struct {
	Type       string   `json:"type"`
	Name       string   `json:"name,omitempty"`
	Definition *apiTool `json:"definition,omitempty"`
}

type apiContentBlock struct {
	Type             string                     `json:"type"`
	Text             string                     `json:"text,omitempty"`
	Thinking         string                     `json:"thinking,omitempty"`
	Signature        string                     `json:"signature,omitempty"`
	Data             string                     `json:"data,omitempty"`
	ID               string                     `json:"id,omitempty"`
	Name             string                     `json:"name,omitempty"`
	Input            any                        `json:"input,omitempty"`
	Content          any                        `json:"content,omitempty"`
	ToolUseID        string                     `json:"tool_use_id,omitempty"`
	IsError          bool                       `json:"is_error,omitempty"`
	ServerName       string                     `json:"server_name,omitempty"`
	Source           *apiBlockSource            `json:"source,omitempty"`
	CacheControl     *CacheControl              `json:"cache_control,omitempty"`
	Citations        []Citation                 `json:"citations,omitempty"`
	ErrorCode        string                     `json:"error_code,omitempty"`
	RetrievedAt      string                     `json:"retrieved_at,omitempty"`
	EncryptedContent string                     `json:"encrypted_content,omitempty"`
	PageAge          string                     `json:"page_age,omitempty"`
	Stdout           string                     `json:"stdout,omitempty"`
	EncryptedStdout  string                     `json:"encrypted_stdout,omitempty"`
	Stderr           string                     `json:"stderr,omitempty"`
	ReturnCode       int                        `json:"return_code,omitempty"`
	ToolReferences   []ToolReference            `json:"tool_references,omitempty"`
	URL              string                     `json:"url,omitempty"`
	Title            string                     `json:"title,omitempty"`
	MediaType        string                     `json:"media_type,omitempty"`
	Filename         string                     `json:"filename,omitempty"`
	ProviderExecuted bool                       `json:"provider_executed,omitempty"`
	Dynamic          bool                       `json:"dynamic,omitempty"`
	Caller           *ToolCallCallerInfo        `json:"caller,omitempty"`
	ToolsetName      string                     `json:"toolset_name,omitempty"`
	Tool             *apiToolChangeTool         `json:"tool,omitempty"`
	MCPServerName    string                     `json:"mcp_server_name,omitempty"`
	Tools            []map[string]any           `json:"tools,omitempty"`
	From             *apiFallbackEndpoint       `json:"from,omitempty"`
	To               *apiFallbackEndpoint       `json:"to,omitempty"`
	Raw              map[string]json.RawMessage `json:"-"`
	ProviderMetadata ProviderMetadata           `json:"-"`
}

func (b apiContentBlock) MarshalJSON() ([]byte, error) {
	type plain apiContentBlock
	typed, err := json.Marshal(plain(b))
	if err != nil {
		return nil, err
	}
	var out map[string]json.RawMessage
	if err := json.Unmarshal(typed, &out); err != nil {
		return nil, err
	}
	for key, value := range b.Raw {
		if isReservedReplayKey(b.Type, key) {
			continue
		}
		if _, exists := out[key]; !exists {
			out[key] = value
		}
	}
	return json.Marshal(out)
}

func (b *apiContentBlock) UnmarshalJSON(data []byte) error {
	type plain apiContentBlock
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*b = apiContentBlock(decoded)
	return json.Unmarshal(data, &b.Raw)
}

var commonReplayReservedKeys = map[string]struct{}{
	"type": {}, "provider_metadata": {},
}

var replayReservedKeysByType = map[string]map[string]struct{}{
	"text":                                   {"text": {}, "citations": {}, "cache_control": {}},
	"thinking":                               {"thinking": {}, "signature": {}},
	"redacted_thinking":                      {"data": {}},
	"compaction":                             {"text": {}, "signature": {}},
	"fallback":                               {"from": {}, "to": {}},
	"image":                                  {"source": {}, "cache_control": {}},
	"document":                               {"source": {}, "citations": {}, "cache_control": {}},
	"content_reference":                      {"id": {}},
	"tool_use":                               {"id": {}, "name": {}, "input": {}, "toolset_name": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"server_tool_use":                        {"id": {}, "name": {}, "input": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"mcp_tool_use":                           {"id": {}, "name": {}, "server_name": {}, "input": {}, "dynamic": {}, "cache_control": {}},
	"tool_result":                            {"tool_use_id": {}, "content": {}, "is_error": {}, "toolset_name": {}, "cache_control": {}},
	"mcp_tool_result":                        {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"web_fetch_tool_result":                  {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"web_search_tool_result":                 {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"code_execution_tool_result":             {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"bash_code_execution_tool_result":        {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"text_editor_code_execution_tool_result": {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"tool_search_tool_result":                {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"advisor_tool_result":                    {"tool_use_id": {}, "content": {}, "is_error": {}, "dynamic": {}, "caller": {}, "cache_control": {}},
	"web_fetch_error":                        {"error_code": {}},
	"web_fetch_result":                       {"url": {}, "retrieved_at": {}, "content": {}},
	"web_search_error":                       {"error_code": {}},
	"web_search_result":                      {"url": {}, "title": {}, "encrypted_content": {}, "page_age": {}},
	"code_execution_error":                   {"error_code": {}},
	"code_execution_result":                  {"stdout": {}, "stderr": {}, "return_code": {}, "content": {}},
	"encrypted_code_execution_result":        {"encrypted_stdout": {}, "stderr": {}, "return_code": {}, "content": {}},
	"bash_code_execution_error":              {"error_code": {}},
	"bash_code_execution_result":             {"stdout": {}, "stderr": {}, "return_code": {}, "content": {}},
	"tool_search_error":                      {"error_code": {}},
	"tool_search_result":                     {"tool_references": {}},
	"advisor_error":                          {"error_code": {}},
	"advisor_result":                         {"text": {}},
	"advisor_redacted_result":                {"encrypted_content": {}},
	"tool_addition":                          {"tool": {}, "cache_control": {}},
	"tool_removal":                           {"tool": {}, "cache_control": {}},
	"mcp_tool_listing":                       {"mcp_server_name": {}, "tools": {}},
	"file":                                   {"file_id": {}, "media_type": {}, "data": {}, "url": {}},
	"base64":                                 {"file_id": {}, "media_type": {}, "data": {}, "url": {}},
	"url":                                    {"file_id": {}, "media_type": {}, "data": {}, "url": {}},
}

func isReservedReplayKey(blockType, key string) bool {
	if _, ok := commonReplayReservedKeys[key]; ok {
		return true
	}
	_, ok := replayReservedKeysByType[blockType][key]
	return ok
}

type apiBlockSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
	FileID    string `json:"file_id,omitempty"`
}

func convertPrompt(messages []Message, midConversationSystemMessages ...bool) ([]apiContentBlock, []apiMessage) {
	keepMidConversationSystem := len(midConversationSystemMessages) > 0 && midConversationSystemMessages[0]
	system, converted, _, _, _ := convertPromptWithToolChanges(messages, keepMidConversationSystem, nil)
	return system, converted
}

const initialToolChangesWarning = "tool changes on the initial system message are not supported by Anthropic. Configure the initial tool set via the tools option instead. The tool changes have been ignored."

type inlineToolDefinition struct {
	sdkName    string
	definition apiTool
}

type promptToolChangeMeta struct {
	betas                []string
	emittedTools         []Tool
	emittedDefinitions   []inlineToolDefinition
	customToProviderName map[string]string
}

func convertPromptWithToolChanges(messages []Message, keepMidConversationSystem bool, declaredTools []Tool) ([]apiContentBlock, []apiMessage, []Warning, promptToolChangeMeta, error) {
	customToProvider := buildCustomToProviderToolNames(inlineToolsFromPrompt(messages), declaredTools)
	toProviderName := func(name string) string {
		if providerName, ok := customToProvider[name]; ok {
			return providerName
		}
		return name
	}
	meta := promptToolChangeMeta{customToProviderName: customToProvider}
	var system []apiContentBlock
	var converted []apiMessage
	var warnings []Warning
	systemSeen := false
	for i, message := range messages {
		switch msg := message.(type) {
		case SystemMessage:
			// By default the first system message is hoisted wherever it appears
			// unless it carries inline-only options (tool changes, clearAt, effort).
			// With midConversationSystemMessages, only a leading system message is
			// hoisted; one after user or assistant messages stays inline.
			hoist := !systemSeen && (len(converted) == 0 || (!keepMidConversationSystem && len(msg.ToolChanges) == 0 && msg.ClearAt == "" && msg.Effort == ""))
			systemSeen = true
			if hoist {
				if msg.Content != "" || (len(msg.ToolChanges) == 0 && msg.ClearAt == "" && msg.Effort == "") {
					system = append(system, apiContentBlock{Type: "text", Text: msg.Content, CacheControl: msg.CacheControl})
				}
				if msg.ClearAt != "" || msg.Effort != "" {
					content := []apiContentBlock{}
					if msg.Content == "" && msg.CacheControl != nil {
						content = append(content, apiContentBlock{Type: "text", CacheControl: msg.CacheControl})
					}
					inline := apiMessage{Role: "system", Content: content}
					if msg.ClearAt != "" {
						inline.ClearAt = msg.ClearAt
					}
					if msg.Effort != "" {
						inline.OutputConfig = &apiMessageOutputConfig{Effort: msg.Effort}
					}
					converted = append(converted, inline)
					if msg.Content == "" && msg.ClearAt == "" {
						// Leading effort-only system message: upstream emits only
						// the output-config beta, not the inline system beta.
						meta.betas = append(meta.betas, "mid-conversation-output-config-2026-07-01")
					} else {
						meta.betas = append(meta.betas, "mid-conversation-system-2026-04-07")
						if msg.ClearAt != "" {
							meta.betas = append(meta.betas, "mid-conversation-system-clear-at-2026-08-21")
						}
						if msg.Effort != "" {
							meta.betas = append(meta.betas, "mid-conversation-output-config-2026-07-01")
						}
					}
				}
				if len(msg.ToolChanges) > 0 {
					// Anthropic rejects tool changes in the top-level system
					// prompt, so they are dropped with a warning.
					blocks, _, _, changeWarnings, err := convertToolChanges(msg.ToolChanges, toProviderName)
					if err != nil {
						return nil, nil, warnings, promptToolChangeMeta{}, err
					}
					warnings = append(warnings, changeWarnings...)
					if len(blocks) > 0 {
						warnings = append(warnings, Warning{Type: "other", Message: initialToolChangesWarning})
					}
				}
			} else {
				content := []apiContentBlock{}
				emitsText := msg.Content != "" || (msg.CacheControl != nil && len(msg.ToolChanges) == 0)
				if emitsText {
					content = append(content, apiContentBlock{Type: "text", Text: msg.Content, CacheControl: msg.CacheControl})
				}
				changeCount := 0
				hasInlineDefinition := false
				if len(msg.ToolChanges) > 0 {
					blocks, inlineTools, defs, changeWarnings, err := convertToolChanges(msg.ToolChanges, toProviderName)
					if err != nil {
						return nil, nil, warnings, promptToolChangeMeta{}, err
					}
					warnings = append(warnings, changeWarnings...)
					content = append(content, blocks...)
					changeCount = len(blocks)
					hasInlineDefinition = len(defs) > 0
					meta.emittedTools = append(meta.emittedTools, inlineTools...)
					meta.emittedDefinitions = append(meta.emittedDefinitions, defs...)
				}
				if !emitsText && msg.CacheControl != nil && len(content) > 0 {
					last := &content[len(content)-1]
					definesOwnCacheControl := last.Type == "tool_addition" && last.Tool != nil && last.Tool.Type == "tool_definition" && last.Tool.Definition != nil && last.Tool.Definition.CacheControl != nil
					if !definesOwnCacheControl {
						last.CacheControl = msg.CacheControl
					}
				}
				// Every change was ignored and nothing else is left to send.
				if len(msg.ToolChanges) > 0 && len(content) == 0 && msg.ClearAt == "" && msg.Effort == "" {
					continue
				}
				inline := apiMessage{Role: "system", Content: content}
				if msg.ClearAt != "" {
					inline.ClearAt = msg.ClearAt
				}
				if msg.Effort != "" {
					inline.OutputConfig = &apiMessageOutputConfig{Effort: msg.Effort}
				}
				converted = append(converted, inline)
				meta.betas = append(meta.betas, "mid-conversation-system-2026-04-07")
				// The inline tools beta also covers changes by reference on the
				// same inline system message (upstream 457dc40).
				if hasInlineDefinition {
					meta.betas = append(meta.betas, "inline-tools-2026-09-15")
				} else if changeCount > 0 {
					meta.betas = append(meta.betas, "mid-conversation-tool-changes-2026-07-01")
				}
				if msg.ClearAt != "" {
					meta.betas = append(meta.betas, "mid-conversation-system-clear-at-2026-08-21")
				}
				if msg.Effort != "" {
					meta.betas = append(meta.betas, "mid-conversation-output-config-2026-07-01")
				}
			}
		case UserMessage:
			converted = append(converted, apiMessage{Role: "user", Content: convertUserContent(msg.Content)})
		case AssistantMessage:
			converted = append(converted, apiMessage{Role: "assistant", Content: convertAssistantContent(msg.Content, assistantContentOptions{
				cacheControl:  msg.CacheControl,
				isLastMessage: i == len(messages)-1,
			})})
		}
	}
	return system, converted, warnings, meta, nil
}

func inlineToolsFromPrompt(messages []Message) []Tool {
	var inlineTools []Tool
	for _, message := range messages {
		msg, ok := message.(SystemMessage)
		if !ok {
			continue
		}
		for _, change := range msg.ToolChanges {
			switch tc := change.(type) {
			case ToolAdditionByValue:
				if !isComputerToolChangeTool(tc.Tool) {
					inlineTools = append(inlineTools, tc.Tool)
				}
			case *ToolAdditionByValue:
				if tc != nil && !isComputerToolChangeTool(tc.Tool) {
					inlineTools = append(inlineTools, tc.Tool)
				}
			}
		}
	}
	return inlineTools
}

func isComputerToolChangeTool(tool Tool) bool {
	return strings.HasPrefix(tool.ID, "anthropic.computer_")
}

func buildCustomToProviderToolNames(inlineTools, declaredTools []Tool) map[string]string {
	out := make(map[string]string)
	// Later entries win on SDK name collisions, so declared tools are applied
	// last and an inline tool cannot take over their mapping (upstream 457dc40).
	// Declared function tools (empty ID) clear any earlier provider alias.
	for _, group := range [][]Tool{inlineTools, declaredTools} {
		for _, tool := range group {
			if tool.Name == "" {
				continue
			}
			if tool.ID == "" {
				delete(out, tool.Name)
				continue
			}
			if providerName, ok := providerToolWireNames[tool.ID]; ok {
				out[tool.Name] = providerName
			}
		}
	}
	return out
}

func convertToolChanges(changes []ToolChange, toProviderName func(string) string) ([]apiContentBlock, []Tool, []inlineToolDefinition, []Warning, error) {
	var blocks []apiContentBlock
	var inlineTools []Tool
	var defs []inlineToolDefinition
	var warnings []Warning
	for _, change := range changes {
		switch tc := change.(type) {
		case *ToolAdditionByName:
			if tc == nil {
				continue
			}
			change = *tc
		case *ToolAdditionByValue:
			if tc == nil {
				continue
			}
			change = *tc
		case *ToolRemovalByName:
			if tc == nil {
				continue
			}
			change = *tc
		}
		switch tc := change.(type) {
		case ToolAdditionByValue:
			tool := tc.Tool
			if isComputerToolChangeTool(tool) {
				warnings = append(warnings, Warning{
					Type: "other",
					Message: fmt.Sprintf(
						"The tool '%s' cannot be added by value in a tool change. Declare it in the tools option and add it by reference with toolName. The tool change has been ignored.",
						tool.Name,
					),
				})
				continue
			}
			definition, toolWarnings, ok, convErr := convertInlineToolDefinition(tool)
			warnings = append(warnings, toolWarnings...)
			if convErr != nil {
				return nil, nil, nil, warnings, convErr
			}
			if !ok {
				continue
			}
			blocks = append(blocks, apiContentBlock{
				Type: "tool_addition",
				Tool: &apiToolChangeTool{Type: "tool_definition", Definition: &definition},
			})
			inlineTools = append(inlineTools, tool)
			defs = append(defs, inlineToolDefinition{sdkName: tool.Name, definition: definition})
		case ToolAdditionByName:
			blocks = append(blocks, apiContentBlock{
				Type: "tool_addition",
				Tool: &apiToolChangeTool{Type: "tool_reference", Name: toProviderName(tc.ToolName)},
			})
		case ToolRemovalByName:
			blocks = append(blocks, apiContentBlock{
				Type: "tool_removal",
				Tool: &apiToolChangeTool{Type: "tool_reference", Name: toProviderName(tc.ToolName)},
			})
		}
	}
	return blocks, inlineTools, defs, warnings, nil
}

func convertUserContent(contents []UserContent) []apiContentBlock {
	blocks := make([]apiContentBlock, 0, len(contents))
	for _, content := range contents {
		switch c := content.(type) {
		case TextContent:
			blocks = append(blocks, apiContentBlock{Type: "text", Text: c.Text})
		case CacheControlledTextContent:
			blocks = append(blocks, apiContentBlock{Type: "text", Text: c.Text, CacheControl: c.CacheControl})
		case ImageContent:
			blocks = append(blocks, apiContentBlock{Type: "image", Source: imageSourceToAPI(c.Source)})
		case CacheControlledImageContent:
			blocks = append(blocks, apiContentBlock{Type: "image", Source: imageSourceToAPI(c.Source), CacheControl: c.CacheControl})
		case DocumentContent:
			blocks = append(blocks, apiContentBlock{Type: "document", Source: documentSourceToAPI(c.Source)})
		case CacheControlledDocumentContent:
			blocks = append(blocks, apiContentBlock{Type: "document", Source: documentSourceToAPI(c.Source), CacheControl: c.CacheControl})
		case ToolResultContent:
			blocks = append(blocks, convertToolResultContent(c))
		}
	}
	return blocks
}

type assistantContentOptions struct {
	cacheControl  *CacheControl
	isLastMessage bool
}

func convertAssistantContent(contents []AssistantContent, opts ...assistantContentOptions) []apiContentBlock {
	var opt assistantContentOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	blocks := make([]apiContentBlock, 0, len(contents))
	for _, content := range contents {
		switch c := content.(type) {
		case TextContent:
			if c.Text == "" {
				continue
			}
			blocks = append(blocks, apiContentBlock{Type: "text", Text: c.Text, Citations: c.Citations, Raw: c.Raw})
		case CacheControlledTextContent:
			if c.Text == "" {
				continue
			}
			blocks = append(blocks, apiContentBlock{Type: "text", Text: c.Text, CacheControl: c.CacheControl})
		case ThinkingContent:
			blocks = append(blocks, apiContentBlock{Type: "thinking", Thinking: c.Thinking, Signature: c.Signature})
		case RedactedThinkingContent:
			blocks = append(blocks, apiContentBlock{Type: "redacted_thinking", Data: c.Data})
		case CompactionContent:
			blocks = append(blocks, apiContentBlock{Type: "compaction", Text: c.Text, Signature: c.Signature})
		case FallbackContent:
			block := apiContentBlock{Type: "fallback"}
			if c.FromModel != "" {
				block.From = &apiFallbackEndpoint{Model: c.FromModel}
			}
			if c.ToModel != "" {
				block.To = &apiFallbackEndpoint{Model: c.ToModel}
			}
			blocks = append(blocks, block)
		case MCPToolListingContent:
			blocks = append(blocks, apiContentBlock{Type: "mcp_tool_listing", MCPServerName: c.MCPServerName, Tools: c.Tools, Raw: c.Raw})
		case ToolCallContent:
			blockType := "tool_use"
			if c.ProviderExecuted {
				blockType = "server_tool_use"
			}
			block := apiContentBlock{Type: blockType, ID: c.ToolCallID, Name: c.ToolName, Input: normalizedToolInput(c.Input), Dynamic: c.Dynamic, Caller: c.Caller, Raw: c.Raw, CacheControl: c.CacheControl}
			if blockType == "tool_use" {
				block.ToolsetName = c.ToolsetName
			}
			blocks = append(blocks, block)
		case ServerToolUseContent:
			blocks = append(blocks, apiContentBlock{Type: "server_tool_use", ID: c.ID, Name: c.Name, Input: normalizedToolInput(c.Input), Dynamic: c.Dynamic, Caller: c.Caller, Raw: c.Raw, CacheControl: c.CacheControl})
		case MCPToolUseContent:
			blocks = append(blocks, apiContentBlock{Type: "mcp_tool_use", ID: c.ID, Name: c.Name, ServerName: c.ServerName, Input: normalizedToolInput(c.Input), Dynamic: c.Dynamic, Raw: c.Raw, CacheControl: c.CacheControl})
		case ToolResultContent:
			blocks = append(blocks, convertToolResultContent(c))
		}
	}
	if len(blocks) == 0 {
		return blocks
	}
	// Message-level cache control falls back onto the last surviving text,
	// compaction, or tool block when that block has no part-level cache control
	// of its own. Thinking/redacted-thinking (canCache: false upstream) never
	// carry it. Apply before reordering so moving a part-level breakpoint within
	// a mixed tool run cannot also trigger a second fallback breakpoint.
	last := &blocks[len(blocks)-1]
	if last.CacheControl == nil && opt.cacheControl != nil && isAssistantCacheableBlock(*last) {
		last.CacheControl = opt.cacheControl
	}
	blocks = orderMixedToolBlocks(blocks)
	if opt.isLastMessage {
		blocks = trimFinalAssistantText(blocks, opt.cacheControl)
	}
	return blocks
}

func isAssistantCacheableBlock(block apiContentBlock) bool {
	return block.Type == "text" || block.Type == "compaction" || isToolReplayBlock(block)
}

// trimFinalAssistantText trims the final text part of a last-position assistant
// message. Whitespace-only trailing text parts collapse to empty after trimming
// and are dropped rather than serialized as a text block without "text".
func trimFinalAssistantText(blocks []apiContentBlock, msgCache *CacheControl) []apiContentBlock {
	for len(blocks) > 0 && blocks[len(blocks)-1].Type == "text" {
		last := &blocks[len(blocks)-1]
		last.Text = strings.TrimSpace(last.Text)
		if last.Text != "" {
			break
		}
		blocks = blocks[:len(blocks)-1]
		if msgCache != nil {
			for i := len(blocks) - 1; i >= 0; i-- {
				if isAssistantCacheableBlock(blocks[i]) {
					if blocks[i].CacheControl == nil {
						blocks[i].CacheControl = msgCache
					}
					break
				}
			}
		}
	}
	return blocks
}

func orderMixedToolBlocks(blocks []apiContentBlock) []apiContentBlock {
	for start := 0; start < len(blocks); {
		if !isToolReplayBlock(blocks[start]) {
			start++
			continue
		}
		end := start
		for end < len(blocks) && isToolReplayBlock(blocks[end]) {
			end++
		}
		var provider, client []apiContentBlock
		for _, block := range blocks[start:end] {
			if isProviderReplayBlock(block.Type) {
				provider = append(provider, block)
			} else {
				client = append(client, block)
			}
		}
		copy(blocks[start:end], append(provider, client...))
		start = end
	}
	return blocks
}

func isToolReplayBlock(block apiContentBlock) bool {
	return block.Type == "tool_use" || block.Type == "tool_result" || isProviderReplayBlock(block.Type)
}

func isProviderReplayBlock(blockType string) bool {
	return blockType == "server_tool_use" || blockType == "mcp_tool_use" || (blockType != "tool_result" && len(blockType) > len("_tool_result") && blockType[len(blockType)-len("_tool_result"):] == "_tool_result")
}

func convertToolResultContent(c ToolResultContent) apiContentBlock {
	typed := convertToolResultValue(c.Result)
	content := typed
	if len(c.RawContent) != 0 {
		content = mergeReplayValue(rawJSONToAny(c.RawContent), typed)
	}
	return apiContentBlock{Type: valueOrDefault(c.Type, "tool_result"), ToolUseID: c.ToolCallID, Content: content, IsError: c.IsError, ToolsetName: c.ToolsetName, Dynamic: c.Dynamic, Caller: c.Caller, Raw: c.Raw, CacheControl: c.CacheControl}
}

func mergeReplayValue(raw, typed any) any {
	switch typedValue := typed.(type) {
	case []apiContentBlock:
		rawValues, ok := raw.([]any)
		if !ok {
			return raw
		}
		merged := make([]any, len(typedValue))
		for i, block := range typedValue {
			var rawValue any
			if i < len(rawValues) {
				rawValue = rawValues[i]
			}
			merged[i] = mergeReplayBlock(rawValue, block)
		}
		return merged
	default:
		return typed
	}
}

func mergeReplayBlock(raw any, typed apiContentBlock) any {
	typedJSON, _ := json.Marshal(typed)
	var typedMap map[string]any
	_ = json.Unmarshal(typedJSON, &typedMap)
	return mergeCanonicalReplayValue(raw, typedMap)
}

func mergeCanonicalReplayValue(raw, typed any) any {
	switch typedValue := typed.(type) {
	case map[string]any:
		rawMap, _ := raw.(map[string]any)
		blockType, _ := typedValue["type"].(string)
		out := make(map[string]any, len(rawMap)+len(typedValue))
		for key, value := range rawMap {
			if !isReservedReplayKey(blockType, key) {
				out[key] = value
			}
		}
		for key, value := range typedValue {
			out[key] = mergeCanonicalReplayValue(rawMap[key], value)
		}
		return out
	case []any:
		rawValues, _ := raw.([]any)
		out := make([]any, len(typedValue))
		for i, value := range typedValue {
			var rawValue any
			if i < len(rawValues) {
				rawValue = rawValues[i]
			}
			out[i] = mergeCanonicalReplayValue(rawValue, value)
		}
		return out
	default:
		return typed
	}
}

func convertToolResultParts(parts []ToolResultPart) []apiContentBlock {
	blocks := make([]apiContentBlock, 0, len(parts))
	for _, part := range parts {
		switch p := part.(type) {
		case ToolResultUnknown:
			blocks = append(blocks, apiContentBlock{Type: p.Type, Raw: p.Raw})
		case ToolResultText:
			blocks = append(blocks, apiContentBlock{Type: "text", Text: p.Text})
		case ToolResultImage:
			blocks = append(blocks, apiContentBlock{Type: "image", Source: imageSourceToAPI(p.Source)})
		case ToolResultDocument:
			blocks = append(blocks, apiContentBlock{Type: "document", Source: documentSourceToAPI(p.Source)})
		case ToolResultReference:
			blocks = append(blocks, apiContentBlock{Type: "content_reference", ID: p.ID})
		case WebFetchError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case WebFetchResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, URL: p.URL, RetrievedAt: p.RetrievedAt, Content: apiContentBlock{Type: "document", Source: documentSourceToAPI(p.Content.Source)}})
		case WebSearchError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case WebSearchResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, URL: p.URL, Title: p.Title, EncryptedContent: p.EncryptedContent, PageAge: p.PageAge})
		case CodeExecutionError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case CodeExecutionResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, Stdout: p.Stdout, Stderr: p.Stderr, ReturnCode: p.ReturnCode, Content: p.Content})
		case EncryptedCodeExecutionResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, EncryptedStdout: p.EncryptedStdout, Stderr: p.Stderr, ReturnCode: p.ReturnCode, Content: p.Content})
		case BashCodeExecutionError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case BashCodeExecutionResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, Stdout: p.Stdout, Stderr: p.Stderr, ReturnCode: p.ReturnCode, Content: p.Content})
		case ToolSearchError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case ToolSearchResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ToolReferences: p.ToolReferences})
		case AdvisorError:
			blocks = append(blocks, apiContentBlock{Type: p.Type, ErrorCode: p.ErrorCode})
		case AdvisorResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, Text: p.Text})
		case AdvisorRedactedResult:
			blocks = append(blocks, apiContentBlock{Type: p.Type, EncryptedContent: p.EncryptedContent})
		}
	}
	return blocks
}

func rawJSONToAny(raw json.RawMessage) any {
	if len(raw) == 0 {
		return nil
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return string(raw)
	}
	return value
}

func normalizedToolInput(raw json.RawMessage) any {
	// Absent input keeps the empty-object default (mirrors undefined dropping out of rawInvalidInput).
	if len(raw) == 0 {
		return map[string]any{}
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		// Bytes that are not valid JSON are preserved verbatim as a string.
		return map[string]any{"rawInvalidInput": string(raw)}
	}
	if object, ok := value.(map[string]any); ok {
		return object
	}
	if s, ok := value.(string); ok {
		var parsed any
		if err := json.Unmarshal([]byte(s), &parsed); err == nil {
			if object, ok := parsed.(map[string]any); ok {
				return object
			}
		}
	}
	return map[string]any{"rawInvalidInput": value}
}

func convertToolResultValue(parts []ToolResultPart) any {
	if len(parts) == 1 {
		if text, ok := parts[0].(ToolResultText); ok {
			return []apiContentBlock{{Type: "text", Text: text.Text}}
		}
	}
	return convertToolResultParts(parts)
}

func imageSourceToAPI(source ImageSource) *apiBlockSource {
	if source.FileID != "" {
		return &apiBlockSource{Type: "file", FileID: source.FileID}
	}
	return &apiBlockSource{Type: valueOrDefault(source.Type, "base64"), MediaType: source.MediaType, Data: source.Data, URL: source.URL}
}

func documentSourceToAPI(source DocumentSource) *apiBlockSource {
	if source.FileID != "" {
		return &apiBlockSource{Type: "file", FileID: source.FileID}
	}
	return &apiBlockSource{Type: valueOrDefault(source.Type, "base64"), MediaType: source.MediaType, Data: source.Data, URL: source.URL}
}

func promptUsesFileIDSource(messages []Message) bool {
	for _, message := range messages {
		switch msg := message.(type) {
		case UserMessage:
			for _, content := range msg.Content {
				switch c := content.(type) {
				case ImageContent:
					if c.Source.FileID != "" {
						return true
					}
				case CacheControlledImageContent:
					if c.Source.FileID != "" {
						return true
					}
				case DocumentContent:
					if c.Source.FileID != "" {
						return true
					}
				case CacheControlledDocumentContent:
					if c.Source.FileID != "" {
						return true
					}
				case ToolResultContent:
					if toolResultPartsUseFileID(c.Result) {
						return true
					}
				}
			}
		case AssistantMessage:
			for _, content := range msg.Content {
				if c, ok := content.(ToolResultContent); ok && toolResultPartsUseFileID(c.Result) {
					return true
				}
			}
		}
	}
	return false
}

func toolResultPartsUseFileID(parts []ToolResultPart) bool {
	for _, part := range parts {
		switch p := part.(type) {
		case ToolResultImage:
			if p.Source.FileID != "" {
				return true
			}
		case ToolResultDocument:
			if p.Source.FileID != "" {
				return true
			}
		case WebFetchResult:
			if p.Content.Source.FileID != "" {
				return true
			}
		}
	}
	return false
}
