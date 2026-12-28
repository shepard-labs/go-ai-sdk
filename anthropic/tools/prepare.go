package tools

import anthropic "github.com/shepard-labs/go-ai-sdk/anthropic"

func PrepareTools(input []anthropic.Tool, opts anthropic.ToolOptions) []anthropic.Tool {
	prepared := make([]anthropic.Tool, len(input))
	for i, tool := range input {
		if opts.DeferLoading != nil {
			tool.DeferLoading = opts.DeferLoading
		}
		if opts.AllowedCallers != nil {
			tool.AllowedCallers = append([]anthropic.ToolCallCaller(nil), opts.AllowedCallers...)
		}
		if opts.EagerInputStreaming != nil {
			tool.EagerInputStreaming = opts.EagerInputStreaming
		}
		prepared[i] = tool
	}
	return prepared
}

var ToolNameMapping = anthropic.ToolNameMapping{
	"anthropic.code_execution_20250522":    "code_execution",
	"anthropic.code_execution_20250825":    "code_execution",
	"anthropic.code_execution_20260120":    "code_execution",
	"anthropic.computer_20251124":          "computer",
	"anthropic.text_editor_20250728":       "str_replace_based_edit_tool",
	"anthropic.bash_20241022":              "bash",
	"anthropic.bash_20250124":              "bash",
	"anthropic.memory_20250818":            "memory",
	"anthropic.web_search_20250305":        "web_search",
	"anthropic.web_search_20260209":        "web_search",
	"anthropic.web_fetch_20250910":         "web_fetch",
	"anthropic.web_fetch_20260209":         "web_fetch",
	"anthropic.web_fetch_20260318":         "web_fetch",
	"anthropic.web_search_20260318":        "web_search",
	"anthropic.tool_search_regex_20251119": "tool_search_tool_regex",
	"anthropic.tool_search_bm25_20251119":  "tool_search_tool_bm25",
	"anthropic.advisor_20260301":           "advisor",
}

func Bash_20241022() anthropic.Tool { return providerTool("anthropic.bash_20241022", "bash_20241022") }
func Bash_20250124() anthropic.Tool { return providerTool("anthropic.bash_20250124", "bash_20250124") }

func CodeExecution_20250522() anthropic.Tool {
	return providerTool("anthropic.code_execution_20250522", "code_execution_20250522")
}
func CodeExecution_20250825() anthropic.Tool {
	return providerTool("anthropic.code_execution_20250825", "code_execution_20250825")
}
func CodeExecution_20260120() anthropic.Tool {
	return providerTool("anthropic.code_execution_20260120", "code_execution_20260120")
}

func Computer_20251124(displayWidthPx, displayHeightPx, displayNumber int, enableZoom bool) anthropic.Tool {
	tool := providerTool("anthropic.computer_20251124", "computer_20251124")
	tool.DisplayWidthPx = &displayWidthPx
	tool.DisplayHeightPx = &displayHeightPx
	tool.DisplayNumber = &displayNumber
	tool.EnableZoom = &enableZoom
	return tool
}

func TextEditor_20250728(maxCharacters *int) anthropic.Tool {
	tool := providerTool("anthropic.text_editor_20250728", "text_editor_20250728")
	tool.MaxCharacters = maxCharacters
	return tool
}

func Memory_20250818() anthropic.Tool {
	return providerTool("anthropic.memory_20250818", "memory_20250818")
}

func WebFetch_20250910(maxUses *int, allowedDomains, blockedDomains []string, citations *anthropic.CitationsConfig, maxContentTokens *int, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := providerTool("anthropic.web_fetch_20250910", "web_fetch_20250910")
	tool.MaxUses = maxUses
	tool.AllowedDomains = allowedDomains
	tool.BlockedDomains = blockedDomains
	tool.Citations = citations
	tool.MaxContentTokens = maxContentTokens
	if len(allowedCallers) > 0 {
		tool.AllowedCallers = append([]anthropic.ToolCallCaller(nil), allowedCallers...)
	}
	return tool
}

func WebFetch_20260209(maxUses *int, allowedDomains, blockedDomains []string, citations *anthropic.CitationsConfig, maxContentTokens *int, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := WebFetch_20250910(maxUses, allowedDomains, blockedDomains, citations, maxContentTokens, allowedCallers...)
	tool.ID = "anthropic.web_fetch_20260209"
	tool.Name = "web_fetch_20260209"
	return tool
}

func WebFetch_20260318(maxUses *int, allowedDomains, blockedDomains []string, citations *anthropic.CitationsConfig, maxContentTokens *int, useCache *bool, responseInclusion string, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := WebFetch_20250910(maxUses, allowedDomains, blockedDomains, citations, maxContentTokens, allowedCallers...)
	tool.ID = "anthropic.web_fetch_20260318"
	tool.Name = "web_fetch_20260318"
	tool.UseCache = useCache
	tool.ResponseInclusion = responseInclusion
	return tool
}

func WebSearch_20250305(maxUses *int, allowedDomains, blockedDomains []string, userLocation *anthropic.UserLocation, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := providerTool("anthropic.web_search_20250305", "web_search_20250305")
	tool.MaxUses = maxUses
	tool.AllowedDomains = allowedDomains
	tool.BlockedDomains = blockedDomains
	tool.UserLocation = userLocation
	if len(allowedCallers) > 0 {
		tool.AllowedCallers = append([]anthropic.ToolCallCaller(nil), allowedCallers...)
	}
	return tool
}

func WebSearch_20260209(maxUses *int, allowedDomains, blockedDomains []string, userLocation *anthropic.UserLocation, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := WebSearch_20250305(maxUses, allowedDomains, blockedDomains, userLocation, allowedCallers...)
	tool.ID = "anthropic.web_search_20260209"
	tool.Name = "web_search_20260209"
	return tool
}

func WebSearch_20260318(maxUses *int, allowedDomains, blockedDomains []string, userLocation *anthropic.UserLocation, responseInclusion string, allowedCallers ...anthropic.ToolCallCaller) anthropic.Tool {
	tool := WebSearch_20250305(maxUses, allowedDomains, blockedDomains, userLocation, allowedCallers...)
	tool.ID = "anthropic.web_search_20260318"
	tool.Name = "web_search_20260318"
	tool.ResponseInclusion = responseInclusion
	return tool
}

func ComputerToolset_20260801(configs map[string]anthropic.MCPToolConfig) anthropic.Tool {
	tool := providerTool("anthropic.computer_toolset_20260801", "")
	tool.Type = "computer_toolset_20260801"
	tool.Configs = configs
	return tool
}

func ToolSearchRegex_20251119() anthropic.Tool {
	return providerTool("anthropic.tool_search_regex_20251119", "tool_search_regex_20251119")
}
func ToolSearchBm25_20251119() anthropic.Tool {
	return providerTool("anthropic.tool_search_bm25_20251119", "tool_search_bm25_20251119")
}

func Advisor_20260301(model string, maxUses *int, caching *anthropic.CachingConfig) anthropic.Tool {
	tool := providerTool("anthropic.advisor_20260301", "advisor_20260301")
	tool.AdvisorModel = model
	tool.AdvisorMaxUses = maxUses
	tool.AdvisorCaching = caching
	return tool
}

func providerTool(id, name string) anthropic.Tool {
	return anthropic.Tool{ID: id, Name: name, Type: id, ProviderExecuted: true}
}
