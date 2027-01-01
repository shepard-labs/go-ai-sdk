package google

// chat.go implements the Google Generative AI language model (non-streaming).
//
// Mirrors the upstream google-language-model.ts doGenerate path:
//
//   1. getArgs(opts) — merge provider options into a typed GoogleOptions
//      view + a passthrough map; resolve thinking config; resolve
//      safetySettings with the top-level Threshold default.
//   2. ConvertPrompt(opts) → []APIContent + optional systemInstruction.
//   3. buildChatRequest — assemble the body map.
//   4. POST :generateContent via executeJSON.
//   5. parseGenerateResponse — decode the response into a GenerateResult.

import (
	"context"
	"encoding/json"
	"net/http"
	"regexp"
	"strconv"
	"strings"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
	"github.com/shepard-labs/go-ai-sdk/google/tools"
)

const maxContinuationHops = 16

func isFunctionTool(t Tool) bool {
	if tools.IsProviderTool(tools.ToolView{Type: t.Type, ID: t.ID}) {
		return false
	}
	return t.Type == "function" || t.Type == ""
}

// mergeContinuationGoogleMeta merges an earlier continuation hop's public
// providerMetadata["google"] map into dst (which accumulates across hops).
// Scalar/object fields keep the latest value while slice fields concatenate in
// hop order.
func mergeContinuationGoogleMeta(dst, src map[string]any) {
	for k, v := range src {
		switch k {
		case "sources", "safetyRatings", "unknownParts":
			prev, okPrev := dst[k].([]map[string]any)
			cur, okCur := v.([]map[string]any)
			if okPrev && okCur {
				dst[k] = append(prev, cur...)
				continue
			}
			dst[k] = v
		case "groundingMetadata", "urlContextMetadata", "citationMetadata", "promptFeedback", "finishMessage":
			dst[k] = v
		}
	}
}

// googleLanguageModel implements the LanguageModel interface.
type googleLanguageModel struct {
	provider *googleProvider
	modelID  string
}

func (m *googleLanguageModel) ModelID() string  { return m.modelID }
func (m *googleLanguageModel) Provider() string { return m.provider.name + ".chat" }

func (m *googleLanguageModel) SupportURLs() map[string][]*regexp.Regexp {
	return cloneRegexpMap(m.provider.SupportURLsForModel(m.modelID))
}

var configurableSafetySettingCategories = []string{
	"HARM_CATEGORY_HATE_SPEECH",
	"HARM_CATEGORY_DANGEROUS_CONTENT",
	"HARM_CATEGORY_HARASSMENT",
	"HARM_CATEGORY_SEXUALLY_EXPLICIT",
}

var canonicalThinkingLevelOrder = []string{"minimal", "low", "medium", "high", "xhigh"}

// getArgsResult is the typed view returned by getArgs.
type getArgsResult struct {
	Options      GoogleOptions
	Passthrough  map[string]any
	Warnings     []Warning
	IsVertexLike bool
	IsVertex     bool
}

// getArgs merges the ProviderOptions map into a typed GoogleOptions view and
// collects the unrecognized keys into a passthrough map for body spread.
func (m *googleLanguageModel) getArgs(opts GenerateOptions) (getArgsResult, error) {
	raw := cloneProviderOptions(opts.ProviderOptions)
	vertexLike := isVertexLike(m.provider.baseURL, m.provider.useVertexAIHeaders, raw)
	typed := googleOptionsFromProviderOptions(raw, vertexLike)

	// Resolve per-request provider options that aren't covered by the
	// googleOptionsFromProviderOptions helper.
	merged := mergeGoogleNamespaces(raw, vertexLike)
	if v, ok := merged["thinkingConfig"]; ok {
		if tc, ok := thinkingConfigFromAny(v); ok {
			typed.ThinkingConfig = tc
		}
	}
	if v, ok := merged["safetySettings"]; ok {
		if ss, ok := safetySettingsFromAny(v); ok {
			typed.SafetySettings = ss
		}
	}
	if v, ok := merged["imageConfig"]; ok {
		if ic, ok := imageConfigFromAny(v); ok {
			typed.ImageConfig = ic
		}
	}
	if v, ok := merged["retrievalConfig"]; ok {
		if rc, ok := retrievalConfigFromAny(v); ok {
			typed.RetrievalConfig = rc
		}
	}

	// Expand standalone Threshold to the 4 default harm categories when
	// safetySettings is omitted (96d40bcc), or fill empty Threshold entries.
	if typed.Threshold != "" {
		if len(typed.SafetySettings) == 0 {
			typed.SafetySettings = make([]SafetySetting, 0, len(configurableSafetySettingCategories))
			for _, cat := range configurableSafetySettingCategories {
				typed.SafetySettings = append(typed.SafetySettings, SafetySetting{
					Category:  cat,
					Threshold: typed.Threshold,
				})
			}
		} else {
			for i := range typed.SafetySettings {
				if typed.SafetySettings[i].Threshold == "" {
					typed.SafetySettings[i].Threshold = typed.Threshold
				}
			}
		}
	}

	// Pull out known/recognized keys; everything else is passthrough.
	passthrough := map[string]any{}
	for k, v := range merged {
		if isRecognizedGoogleOptionKey(k) {
			continue
		}
		passthrough[k] = v
	}

	// Vertex-only header warnings.
	var warnings []Warning
	if (typed.SharedRequestType != "" || typed.RequestType != "") && !m.provider.isVertex {
		warnings = append(warnings, Warning{
			Type:    "other",
			Feature: "sharedRequestType/requestType",
			Message: "sharedRequestType / requestType are Vertex-only and will be ignored on the public Gemini API",
		})
	}

	// Provider options win (61a315e3): only map top-level opts.Reasoning when
	// providerOptions.google.thinkingConfig does not already set thinkingBudget
	// or thinkingLevel.
	hasExplicitThinking := typed.ThinkingConfig != nil &&
		(typed.ThinkingConfig.ThinkingBudget != nil || typed.ThinkingConfig.ThinkingLevel != "")
	if opts.Reasoning != "" && opts.Reasoning != "provider-default" && !hasExplicitThinking {
		resolved, rWarnings := mapReasoningForModelWithWarnings(m.modelID, opts.Reasoning, typed.ThinkingConfig, opts.MaxOutputTokens)
		typed.ThinkingConfig = resolved
		warnings = append(warnings, rWarnings...)
	}

	return getArgsResult{
		Options:      typed,
		Passthrough:  passthrough,
		Warnings:     warnings,
		IsVertexLike: vertexLike,
		IsVertex:     m.provider.isVertex,
	}, nil
}

// recognizedGoogleOptionKeys are the camelCase keys pulled out of the
// providerOptions map; everything else is forwarded as body passthrough.
var recognizedGoogleOptionKeys = map[string]struct{}{
	"responseModalities":          {},
	"thinkingConfig":              {},
	"cachedContent":               {},
	"cacheControl":                {},
	"continuationToken":           {},
	"structuredOutputs":           {},
	"safetySettings":              {},
	"audioTimestamp":              {},
	"labels":                      {},
	"mediaResolution":             {},
	"imageConfig":                 {},
	"retrievalConfig":             {},
	"streamFunctionCallArguments": {},
	"serviceTier":                 {},
	"sharedRequestType":           {},
	"requestType":                 {},
	"threshold":                   {},
	"generationConfig":            {},
}

func isRecognizedGoogleOptionKey(k string) bool {
	_, ok := recognizedGoogleOptionKeys[k]
	return ok
}

// thinkingConfigFromAny coerces an arbitrary JSON value to *ThinkingConfig.
func thinkingConfigFromAny(v any) (*ThinkingConfig, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, false
	}
	out := &ThinkingConfig{}
	if b, ok := m["includeThoughts"].(bool); ok {
		out.IncludeThoughts = &b
	}
	if n, ok := toInt(m["thinkingBudget"]); ok {
		out.ThinkingBudget = &n
	}
	if s, ok := m["thinkingLevel"].(string); ok {
		out.ThinkingLevel = s
	}
	return out, true
}

func safetySettingsFromAny(v any) ([]SafetySetting, bool) {
	arr, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out := make([]SafetySetting, 0, len(arr))
	for _, item := range arr {
		m, ok := item.(map[string]any)
		if !ok {
			return nil, false
		}
		s := SafetySetting{}
		if s2, ok := m["category"].(string); ok {
			s.Category = s2
		}
		if s2, ok := m["threshold"].(string); ok {
			s.Threshold = s2
		}
		out = append(out, s)
	}
	return out, true
}

func imageConfigFromAny(v any) (*ImageConfig, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, false
	}
	out := &ImageConfig{}
	if s, ok := m["aspectRatio"].(string); ok {
		out.AspectRatio = s
	}
	if s, ok := m["imageSize"].(string); ok {
		out.ImageSize = s
	}
	if s, ok := m["background"].(string); ok {
		out.Background = s
	}
	if s, ok := m["task"].(string); ok {
		out.Task = s
	}
	return out, true
}

func retrievalConfigFromAny(v any) (*RetrievalConfig, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, false
	}
	out := &RetrievalConfig{}
	if raw, ok := m["latLng"]; ok {
		if mm, ok := raw.(map[string]any); ok {
			ll := &LatLng{}
			if n, ok := toFloat(mm["latitude"]); ok {
				ll.Latitude = n
			}
			if n, ok := toFloat(mm["longitude"]); ok {
				ll.Longitude = n
			}
			out.LatLng = ll
		}
	}
	return out, true
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	}
	return 0, false
}

// mapReasoningForModel resolves opts.Reasoning into a ThinkingConfig,
// honoring model-specific budget/level semantics. Existing provider
// options are preserved (shallow copy).
func mapReasoningForModel(modelID, reasoning string, existing *ThinkingConfig, maxTokens *int) *ThinkingConfig {
	tc, _ := mapReasoningForModelWithWarnings(modelID, reasoning, existing, maxTokens)
	return tc
}

func mapReasoningForModelWithWarnings(modelID, reasoning string, existing *ThinkingConfig, maxTokens *int) (*ThinkingConfig, []Warning) {
	out := &ThinkingConfig{}
	if existing != nil {
		*out = *existing
	}
	var warnings []Warning
	if usesThinkingLevel(modelID) {
		levels := supportedThinkingLevelsForModel(modelID)
		mapped := mapReasoningToSupportedLevel(reasoning, levels)
		if mapped != reasoning {
			warnings = append(warnings, Warning{
				Type:    "compatibility",
				Feature: "reasoning",
				Details: "mapped " + reasoning + " to " + mapped,
				Message: "reasoning " + reasoning + " is not supported by " + modelID + "; using " + mapped,
			})
		}
		out.ThinkingLevel = mapped
		out.ThinkingBudget = nil
		return out, warnings
	}
	// Budget-based models (Gemini 2.5 and gemini-3-pro-image).
	minBudget := minThinkingBudgetForModel(modelID)
	if reasoning == "none" {
		budget := 0
		if minBudget > 0 {
			budget = minBudget
			warnings = append(warnings, Warning{
				Type:    "compatibility",
				Feature: "reasoning",
				Details: "mapped none to minimum thinkingBudget",
				Message: "model " + modelID + " cannot disable thinking; using minimum thinkingBudget",
			})
		}
		out.ThinkingBudget = &budget
		out.ThinkingLevel = ""
		return out, warnings
	}
	// Convert reasoning effort → budget fraction.
	cap := 32768
	if isGemini2Point5(modelID) {
		if isProImage(modelID) || strings.Contains(strings.ToLower(modelID), "2.5-pro") {
			cap = 32768
		} else {
			cap = 24576
		}
	}
	max := 65536
	if maxTokens != nil {
		max = *maxTokens
	}
	if max < cap {
		cap = max
	}
	var budget int
	switch reasoning {
	case "minimal", "low":
		budget = cap / 4
	case "medium":
		budget = cap / 2
	case "high":
		budget = int(float64(cap) * 0.8)
	case "xhigh":
		budget = cap
	default:
		budget = cap / 2
	}
	if budget < minBudget {
		budget = minBudget
		warnings = append(warnings, Warning{
			Type:    "compatibility",
			Feature: "reasoning",
			Details: "clamped thinkingBudget to model minimum",
			Message: "clamped thinkingBudget to minimum supported by " + modelID,
		})
	}
	if budget < 0 {
		budget = 0
	}
	if budget > max {
		budget = max
	}
	out.ThinkingBudget = &budget
	out.ThinkingLevel = ""
	return out, warnings
}

// mapReasoningToSupportedLevel matches upstream mapReasoningToProviderEffort:
// exact match if supported, otherwise closest lower level in canonical order,
// rounding up to the lowest supported level only when no lower level exists
// (including "none").
func mapReasoningToSupportedLevel(reasoning string, supported []string) string {
	if len(supported) == 0 {
		return reasoning
	}
	supportedSet := make(map[string]bool, len(supported))
	for _, s := range supported {
		supportedSet[s] = true
	}
	if supportedSet[reasoning] {
		return reasoning
	}
	if reasoning == "none" {
		return supported[0]
	}
	reqIdx := -1
	for i, lvl := range canonicalThinkingLevelOrder {
		if lvl == reasoning {
			reqIdx = i
			break
		}
	}
	if reqIdx < 0 {
		return reasoning
	}
	// Round down to closest lower supported level.
	for i := reqIdx - 1; i >= 0; i-- {
		if supportedSet[canonicalThinkingLevelOrder[i]] {
			return canonicalThinkingLevelOrder[i]
		}
	}
	// No lower level exists; round up to the lowest supported level.
	return supported[0]
}

func isProImage(modelID string) bool {
	id := strings.ToLower(modelID)
	return strings.Contains(id, "image")
}

// buildChatRequest assembles the request body as map[string]any and returns
// any extra headers to attach (e.g. Vertex LLM headers) plus any non-fatal
// warnings produced by the tool dispatcher.
func (m *googleLanguageModel) buildChatRequest(args getArgsResult, opts GenerateOptions, contents []internal.APIContent, system *internal.APIContent) (map[string]any, http.Header, []Warning, error) {
	body, headers, warnings, _, err := m.buildChatRequestWithJSONTool(args, opts, contents, system)
	return body, headers, warnings, err
}

func (m *googleLanguageModel) buildChatRequestWithJSONTool(args getArgsResult, opts GenerateOptions, contents []internal.APIContent, system *internal.APIContent) (map[string]any, http.Header, []Warning, string, error) {
	body := map[string]any{
		"contents": contentsToMaps(contents),
	}
	if system != nil {
		body["systemInstruction"] = contentToMap(*system)
	}

	var extraWarnings []Warning
	gc := map[string]any{}

	if opts.MaxOutputTokens != nil {
		gc["maxOutputTokens"] = *opts.MaxOutputTokens
	}
	if opts.Temperature != nil {
		gc["temperature"] = *opts.Temperature
	}
	if opts.TopK != nil {
		gc["topK"] = *opts.TopK
	}
	if opts.TopP != nil {
		gc["topP"] = *opts.TopP
	}
	allowPenalties := supportsPenaltiesForModel(m.modelID, args.IsVertex)
	if opts.FrequencyPenalty != nil {
		if allowPenalties {
			gc["frequencyPenalty"] = *opts.FrequencyPenalty
		} else {
			extraWarnings = append(extraWarnings, Warning{
				Type:    "unsupported",
				Feature: "frequencyPenalty",
				Message: "frequencyPenalty is not supported on non-Vertex Gemini 2.5 models",
			})
		}
	}
	if opts.PresencePenalty != nil {
		if allowPenalties {
			gc["presencePenalty"] = *opts.PresencePenalty
		} else {
			extraWarnings = append(extraWarnings, Warning{
				Type:    "unsupported",
				Feature: "presencePenalty",
				Message: "presencePenalty is not supported on non-Vertex Gemini 2.5 models",
			})
		}
	}
	if len(opts.StopSequences) > 0 {
		gc["stopSequences"] = append([]string(nil), opts.StopSequences...)
	}
	if opts.Seed != nil {
		gc["seed"] = *opts.Seed
	}

	// Prepare effective tools/toolChoice/structured-output state (32dc1d2d, 59116e69).
	effectiveTools := append([]Tool(nil), opts.Tools...)
	if opts.ToolChoice != nil && opts.ToolChoice.Type == "none" {
		// Omit provider tools before any JSON response tool fallback rewrites
		// toolChoice away from "none" (32dc1d2d).
		filtered := effectiveTools[:0]
		for _, t := range effectiveTools {
			if isFunctionTool(t) {
				filtered = append(filtered, t)
			}
		}
		effectiveTools = filtered
	}
	effectiveToolChoice := opts.ToolChoice
	effectiveRF := opts.ResponseFormat
	effectiveSO := opts.StructuredOutput
	jsonResponseToolName := ""

	var structuredSchema any
	var structuredDesc string
	isJSONOutput := false
	if effectiveSO != nil {
		isJSONOutput = true
		structuredSchema = effectiveSO.Schema
		structuredDesc = effectiveSO.Description
	} else if effectiveRF != nil && effectiveRF.Type == "json" {
		isJSONOutput = true
		structuredSchema = effectiveRF.Schema
		structuredDesc = effectiveRF.Description
	}
	hasFunctionTools := false
	for _, t := range effectiveTools {
		if isFunctionTool(t) {
			hasFunctionTools = true
			break
		}
	}
	if isJSONOutput && structuredSchema != nil && hasFunctionTools && geminiModelPattern.MatchString(m.modelID) {
		isForced := effectiveToolChoice != nil && (effectiveToolChoice.Type == "required" || effectiveToolChoice.Type == "tool")
		if !supportsNativeJSONWithTools(m.modelID) || isForced {
			name := "json"
			for suffix := 1; toolNameExists(effectiveTools, name); suffix++ {
				name = "json_" + itoa(suffix)
			}
			desc := structuredDesc
			if desc == "" {
				desc = "Respond with a JSON object."
			}
			effectiveTools = append(effectiveTools, Tool{
				Type:        "function",
				Name:        name,
				Description: desc,
				InputSchema: structuredSchema,
			})
			jsonResponseToolName = name
			effectiveRF = nil
			effectiveSO = nil
			if effectiveToolChoice != nil && effectiveToolChoice.Type == "tool" {
				// preserve forced specific tool
			} else if effectiveToolChoice != nil && effectiveToolChoice.Type == "none" {
				effectiveToolChoice = &ToolChoice{Type: "tool", ToolName: name}
			} else {
				effectiveToolChoice = &ToolChoice{Type: "required"}
			}
		}
	}

	if effectiveRF != nil || effectiveSO != nil {
		rf := effectiveRF
		so := effectiveSO
		if so != nil || (rf != nil && rf.Type == "json") {
			gc["responseMimeType"] = "application/json"
			structuredOutputs := args.Options.StructuredOutputs == nil || *args.Options.StructuredOutputs
			var schema any
			var name string
			if so != nil {
				schema = so.Schema
				name = so.Name
			} else if rf != nil {
				schema = rf.Schema
				name = rf.Name
			}
			if structuredOutputs && schema != nil {
				sanitized := internal.SanitizeResponseJSONSchema(schema)
				if name != "" {
					if mSchema, ok := sanitized.(map[string]any); ok {
						if _, hasTitle := mSchema["title"]; !hasTitle {
							mSchema["title"] = name
						}
					}
				}
				gc["responseJsonSchema"] = sanitized
			}
		}
	}

	if args.Options.ResponseModalities != nil {
		gc["responseModalities"] = append([]string(nil), args.Options.ResponseModalities...)
	}
	if args.Options.AudioTimestamp != nil {
		gc["audioTimestamp"] = *args.Options.AudioTimestamp
	}
	if args.Options.MediaResolution != "" {
		gc["mediaResolution"] = args.Options.MediaResolution
	}
	if args.Options.ImageConfig != nil {
		ic := map[string]any{}
		if args.Options.ImageConfig.AspectRatio != "" {
			ic["aspectRatio"] = args.Options.ImageConfig.AspectRatio
		}
		if args.Options.ImageConfig.ImageSize != "" {
			ic["imageSize"] = args.Options.ImageConfig.ImageSize
		}
		if args.Options.ImageConfig.Background != "" {
			ic["background"] = args.Options.ImageConfig.Background
		}
		if args.Options.ImageConfig.Task != "" {
			ic["task"] = args.Options.ImageConfig.Task
		}
		gc["imageConfig"] = ic
	}
	if args.Options.ThinkingConfig != nil {
		tc := map[string]any{}
		if args.Options.ThinkingConfig.IncludeThoughts != nil {
			tc["includeThoughts"] = *args.Options.ThinkingConfig.IncludeThoughts
		}
		if args.Options.ThinkingConfig.ThinkingBudget != nil {
			tc["thinkingBudget"] = *args.Options.ThinkingConfig.ThinkingBudget
		}
		if args.Options.ThinkingConfig.ThinkingLevel != "" {
			tc["thinkingLevel"] = args.Options.ThinkingConfig.ThinkingLevel
		}
		gc["thinkingConfig"] = tc
	}
	if len(gc) > 0 {
		body["generationConfig"] = gc
	}

	if len(args.Options.SafetySettings) > 0 {
		ss := make([]map[string]any, 0, len(args.Options.SafetySettings))
		for _, s := range args.Options.SafetySettings {
			entry := map[string]any{"category": s.Category}
			if s.Threshold != "" {
				entry["threshold"] = s.Threshold
			}
			ss = append(ss, entry)
		}
		body["safetySettings"] = ss
	}

	// Tools.
	views := make([]tools.ToolView, 0, len(effectiveTools))
	for _, t := range effectiveTools {
		views = append(views, tools.ToolView{
			Type:             t.Type,
			ID:               t.ID,
			Name:             t.Name,
			Description:      t.Description,
			InputSchema:      t.InputSchema,
			ArgsSchema:       t.ArgsSchema,
			Strict:           t.Strict,
			ProviderExecuted: t.ProviderExecuted,
			Dynamic:          t.Dynamic,
		})
	}
	var toolChoiceView *tools.ToolChoiceView
	if effectiveToolChoice != nil {
		toolChoiceView = &tools.ToolChoiceView{Type: effectiveToolChoice.Type, ToolName: effectiveToolChoice.ToolName}
	}
	apiTools, toolCfg, toolWarnings, err := tools.PrepareTools(views, tools.PrepareToolsOpts{
		ModelID:                     m.modelID,
		IsVertexProvider:            args.IsVertex,
		StreamFunctionCallArguments: args.Options.StreamFunctionCallArguments,
		ToolChoice:                  toolChoiceView,
	})
	if err != nil {
		return nil, nil, nil, "", err
	}
	convertedWarnings := make([]Warning, 0, len(toolWarnings))
	for _, w := range toolWarnings {
		convertedWarnings = append(convertedWarnings, Warning{
			Type:    w.Type,
			Feature: w.Feature,
			Details: w.Details,
			Message: w.Message,
		})
	}
	args.Warnings = append(args.Warnings, convertedWarnings...)

	if len(apiTools) > 0 {
		toolBodies := make([]map[string]any, 0, len(apiTools))
		for _, t := range apiTools {
			toolBodies = append(toolBodies, t.Body)
		}
		body["tools"] = toolBodies
	}
	if toolCfg != nil {
		cfg := map[string]any{}
		if toolCfg.FunctionCallingConfig != nil {
			fcc := map[string]any{}
			if toolCfg.FunctionCallingConfig.Mode != "" {
				fcc["mode"] = toolCfg.FunctionCallingConfig.Mode
			}
			if len(toolCfg.FunctionCallingConfig.AllowedFunctionNames) > 0 {
				fcc["allowedFunctionNames"] = append([]string(nil), toolCfg.FunctionCallingConfig.AllowedFunctionNames...)
			}
			if toolCfg.FunctionCallingConfig.StreamFunctionCallArguments != nil {
				fcc["streamFunctionCallArguments"] = *toolCfg.FunctionCallingConfig.StreamFunctionCallArguments
			}
			if len(fcc) > 0 {
				cfg["functionCallingConfig"] = fcc
			}
		}
		if toolCfg.IncludeServerSideToolInvocations != nil {
			cfg["includeServerSideToolInvocations"] = *toolCfg.IncludeServerSideToolInvocations
		}
		if len(cfg) > 0 {
			body["toolConfig"] = cfg
		}
	}

	if args.Options.CachedContent != "" {
		body["cachedContent"] = args.Options.CachedContent
	}
	if args.Options.CacheControl != nil && args.Options.CacheControl.Mode != "" {
		body["cacheControl"] = map[string]any{"mode": args.Options.CacheControl.Mode}
	}
	if args.Options.ContinuationToken != "" {
		body["continuationToken"] = args.Options.ContinuationToken
	}
	if len(args.Options.Labels) > 0 {
		body["labels"] = cloneStringMap(args.Options.Labels)
	}
	if args.Options.ServiceTier != "" && !args.IsVertex {
		body["serviceTier"] = args.Options.ServiceTier
	}

	// retrievalConfig: top-level (sibling of toolConfig).
	if args.Options.RetrievalConfig != nil && args.Options.RetrievalConfig.LatLng != nil {
		ll := args.Options.RetrievalConfig.LatLng
		toolConfig, _ := body["toolConfig"].(map[string]any)
		if toolConfig == nil {
			toolConfig = map[string]any{}
		}
		toolConfig["retrievalConfig"] = map[string]any{
			"latLng": map[string]any{
				"latitude":  ll.Latitude,
				"longitude": ll.Longitude,
			},
		}
		body["toolConfig"] = toolConfig
	}

	// Passthrough spread.
	for k, v := range args.Passthrough {
		if _, taken := body[k]; taken {
			continue
		}
		body[k] = v
	}

	// Vertex-only headers.
	headers := http.Header{}
	if args.IsVertex {
		if args.Options.SharedRequestType != "" {
			headers.Set("X-Vertex-AI-LLM-Shared-Request-Type", args.Options.SharedRequestType)
		}
		if args.Options.RequestType != "" {
			headers.Set("X-Vertex-AI-LLM-Request-Type", "shared")
		}
	}

	allWarnings := append(extraWarnings, convertedWarnings...)
	return body, headers, allWarnings, jsonResponseToolName, nil
}

func toolNameExists(list []Tool, name string) bool {
	for _, t := range list {
		if t.Name == name {
			return true
		}
	}
	return false
}

func itoa(n int) string {
	return strconv.Itoa(n)
}

func contentsToMaps(contents []internal.APIContent) []map[string]any {
	out := make([]map[string]any, 0, len(contents))
	for _, c := range contents {
		out = append(out, contentToMap(c))
	}
	return out
}

func contentToMap(c internal.APIContent) map[string]any {
	parts := make([]map[string]any, 0, len(c.Parts))
	for _, p := range c.Parts {
		parts = append(parts, partToMap(p))
	}
	return map[string]any{
		"role":  c.Role,
		"parts": parts,
	}
}

func partToMap(p internal.APIPart) map[string]any {
	out := map[string]any{}
	if p.Text != "" {
		out["text"] = p.Text
	}
	if p.Thought != nil {
		out["thought"] = *p.Thought
	}
	if p.ThoughtSignature != "" {
		out["thoughtSignature"] = p.ThoughtSignature
	}
	if p.InlineData != nil {
		out["inlineData"] = map[string]any{
			"mimeType": p.InlineData.MimeType,
			"data":     p.InlineData.Data,
		}
	}
	if p.FileData != nil {
		out["fileData"] = map[string]any{
			"mimeType": p.FileData.MimeType,
			"fileUri":  p.FileData.FileURI,
		}
	}
	if p.FunctionCall != nil {
		fc := map[string]any{"name": p.FunctionCall.Name}
		if p.FunctionCall.ID != "" {
			fc["id"] = p.FunctionCall.ID
		}
		if len(p.FunctionCall.Args) > 0 {
			fc["args"] = json.RawMessage(p.FunctionCall.Args)
		}
		if len(p.FunctionCall.PartialArgs) > 0 {
			pa := make([]any, 0, len(p.FunctionCall.PartialArgs))
			for _, a := range p.FunctionCall.PartialArgs {
				pa = append(pa, partialArgToMap(a))
			}
			fc["partialArgs"] = pa
		}
		if p.FunctionCall.WillContinue != nil {
			fc["willContinue"] = *p.FunctionCall.WillContinue
		}
		out["functionCall"] = fc
	}
	if p.FunctionResponse != nil {
		fr := map[string]any{
			"name":     p.FunctionResponse.Name,
			"response": json.RawMessage(p.FunctionResponse.Response),
		}
		if p.FunctionResponse.ID != "" {
			fr["id"] = p.FunctionResponse.ID
		}
		if len(p.FunctionResponse.Parts) > 0 {
			ps := make([]map[string]any, 0, len(p.FunctionResponse.Parts))
			for _, sub := range p.FunctionResponse.Parts {
				ps = append(ps, partToMap(sub))
			}
			fr["parts"] = ps
		}
		out["functionResponse"] = fr
	}
	if p.ToolCall != nil {
		tc := map[string]any{
			"toolType": p.ToolCall.ToolType,
			"id":       p.ToolCall.ID,
		}
		if len(p.ToolCall.Args) > 0 {
			tc["args"] = json.RawMessage(p.ToolCall.Args)
		}
		out["toolCall"] = tc
	}
	if p.ToolResponse != nil {
		tr := map[string]any{
			"toolType": p.ToolResponse.ToolType,
			"id":       p.ToolResponse.ID,
		}
		if len(p.ToolResponse.Response) > 0 {
			tr["response"] = json.RawMessage(p.ToolResponse.Response)
		}
		out["toolResponse"] = tr
	}
	if p.ExecutableCode != nil {
		out["executableCode"] = map[string]any{
			"language": p.ExecutableCode.Language,
			"code":     p.ExecutableCode.Code,
		}
	}
	if p.CodeExecutionResult != nil {
		out["codeExecutionResult"] = map[string]any{
			"outcome": p.CodeExecutionResult.Outcome,
			"output":  p.CodeExecutionResult.Output,
		}
	}
	if p.VideoMetadata != nil {
		out["videoMetadata"] = p.VideoMetadata
	}
	if p.MediaResolution != nil {
		out["mediaResolution"] = p.MediaResolution
	}
	if p.MediaProcessing != "" {
		out["mediaProcessing"] = p.MediaProcessing
	}
	if p.DocumentMetadata != nil {
		out["documentMetadata"] = p.DocumentMetadata
	}
	if p.SpreadsheetMetadata != nil {
		out["spreadsheetMetadata"] = p.SpreadsheetMetadata
	}
	if p.AudioMetadata != nil {
		out["audioMetadata"] = p.AudioMetadata
	}
	if p.ImageMetadata != nil {
		out["imageMetadata"] = p.ImageMetadata
	}
	if p.SpeechMetadata != nil {
		out["speechMetadata"] = p.SpeechMetadata
	}
	return out
}

func partialArgToMap(a internal.APIPartialArg) map[string]any {
	out := map[string]any{"jsonPath": a.JSONPath}
	if a.WillContinue {
		out["willContinue"] = true
	}
	if a.StringValue != nil {
		out["stringValue"] = *a.StringValue
	}
	if a.NumberValue != nil {
		out["numberValue"] = *a.NumberValue
	}
	if a.BoolValue != nil {
		out["boolValue"] = *a.BoolValue
	}
	if a.NullValue != nil {
		out["nullValue"] = *a.NullValue
	}
	return out
}

// isConfirmedPromptBlockReason mirrors upstream isConfirmedPromptBlockReason
// (2b391f8c): excludes empty and *_UNSPECIFIED placeholder values.
func isConfirmedPromptBlockReason(blockReason string) bool {
	return blockReason != "" &&
		blockReason != "BLOCK_REASON_UNSPECIFIED" &&
		blockReason != "BLOCKED_REASON_UNSPECIFIED"
}

func resolveServiceTier(um *internal.APIUsageMetadata, headers http.Header) string {
	if um != nil {
		if um.ServiceTier != "" {
			return um.ServiceTier
		}
		if um.TrafficType != "" {
			return um.TrafficType
		}
	}
	if headers != nil {
		if st := headers.Get("x-gemini-service-tier"); st != "" {
			return st
		}
	}
	return ""
}

// DoGenerate performs a non-streaming generation call, including automatic
// Gemini 4 long-decode continuation when finishReason == "CONTINUATION".
func (m *googleLanguageModel) DoGenerate(ctx context.Context, opts GenerateOptions) (*GenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}

	args, err := m.getArgs(opts)
	if err != nil {
		return nil, err
	}

	contents, system, convertWarnings, err := ConvertPromptWithOptions(m.modelID, opts, PromptConvertOptions{
		IncludeFunctionCallIDs: !args.IsVertex,
		IsVertexLike:           args.IsVertexLike,
	})
	if err != nil {
		return nil, err
	}
	args.Warnings = append(args.Warnings, convertWarnings...)

	body, extraHeaders, buildWarnings, jsonResponseToolName, err := m.buildChatRequestWithJSONTool(args, opts, contents, system)
	if err != nil {
		return nil, err
	}
	args.Warnings = append(args.Warnings, buildWarnings...)

	firstBodyBytes, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	perCall := cloneHeader(opts.Headers)
	for k, values := range extraHeaders {
		perCall.Del(k)
		for _, v := range values {
			perCall.Add(k, v)
		}
	}

	path := "/" + getModelPath(m.modelID) + ":generateContent"
	bodyBytes := firstBodyBytes
	var combinedContent []Content
	var accumulatedUsage *internal.APIUsageMetadata
	var firstPromptTokenCount *int
	isContinued := false
	var lastResp *apiResponse
	earlierGM := map[string]any{}
	seenTokens := map[string]struct{}{}
	continuationHops := 0

	for {
		resp, err := m.provider.executeJSON(ctx, path, bodyBytes, perCall)
		if err != nil {
			return nil, err
		}
		lastResp = resp

		var decoded internal.APIGenerateContentResponse
		if err := json.Unmarshal(resp.Body, &decoded); err != nil {
			return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
		}

		if !isContinued && decoded.UsageMetadata != nil {
			cp := decoded.UsageMetadata.PromptTokenCount
			firstPromptTokenCount = &cp
		}
		accumulatedUsage = addGoogleUsageMetadata(accumulatedUsage, decoded.UsageMetadata)

		var nextToken string
		if len(decoded.Candidates) > 0 && decoded.Candidates[0].FinishReason == "CONTINUATION" {
			nextToken = decoded.Candidates[0].ContinuationToken
			if nextToken == "" {
				nextToken = decoded.ContinuationToken
			}
		}
		if nextToken == "" {
			break
		}
		if _, dup := seenTokens[nextToken]; dup {
			return nil, InvalidResponseDataError{Message: "Google returned repeated continuationToken " + nextToken, Data: string(resp.Body)}
		}
		if continuationHops >= maxContinuationHops {
			return nil, InvalidResponseDataError{Message: "Google continuation loop exceeded maximum hops", Data: string(resp.Body)}
		}
		seenTokens[nextToken] = struct{}{}
		continuationHops++

		// Accumulate this segment's content, warnings, and metadata and continue decoding.
		segParsed, segWarnings, err := m.parseGenerateResponseWithOptions(resp.Body, bodyBytes, resp.Headers, jsonResponseToolName, nil, nil)
		if err != nil {
			return nil, err
		}
		args.Warnings = append(args.Warnings, segWarnings...)
		args.Warnings = append(args.Warnings, segParsed.Warnings...)
		combinedContent = append(combinedContent, segParsed.Content...)
		if segGM, ok := segParsed.ProviderMetadata["google"].(map[string]any); ok {
			mergeContinuationGoogleMeta(earlierGM, segGM)
		}
		isContinued = true

		body["continuationToken"] = nextToken
		bodyBytes, err = json.Marshal(body)
		if err != nil {
			return nil, err
		}
	}

	var initialPromptTokens *int
	if isContinued {
		initialPromptTokens = firstPromptTokenCount
	}
	parsed, parseWarnings, err := m.parseGenerateResponseWithOptions(lastResp.Body, firstBodyBytes, lastResp.Headers, jsonResponseToolName, accumulatedUsage, initialPromptTokens)
	if err != nil {
		return nil, err
	}
	if len(combinedContent) > 0 {
		parsed.Content = append(combinedContent, parsed.Content...)
	}
	if len(earlierGM) > 0 {
		finalGM, ok := parsed.ProviderMetadata["google"].(map[string]any)
		if !ok {
			finalGM = map[string]any{}
			if parsed.ProviderMetadata == nil {
				parsed.ProviderMetadata = ProviderMetadata{}
			}
			parsed.ProviderMetadata["google"] = finalGM
		}
		mergeContinuationGoogleMeta(earlierGM, finalGM)
		for k, v := range earlierGM {
			finalGM[k] = v
		}
	}
	parsed.Warnings = append(args.Warnings, append(parseWarnings, parsed.Warnings...)...)
	parsed.Request = RequestMetadata{Body: append([]byte(nil), firstBodyBytes...)}
	respID := ""
	if gm, ok := parsed.ProviderMetadata["google"].(map[string]any); ok {
		if id, ok := gm["responseId"].(string); ok {
			respID = id
		}
	}
	parsed.Response = ResponseMetadata{
		ID:      respID,
		ModelID: m.modelID,
		Headers: cloneHeader(lastResp.Headers),
		Body:    append([]byte(nil), lastResp.Body...),
	}
	return parsed, nil
}

// parseGenerateResponse decodes a Google :generateContent response into a
// GenerateResult. The map-style API content envelopes are decoded via the
// internal typed structs.
func (m *googleLanguageModel) parseGenerateResponse(body []byte, requestBody []byte, headers http.Header) (*GenerateResult, []Warning, error) {
	return m.parseGenerateResponseWithOptions(body, requestBody, headers, "", nil, nil)
}

func (m *googleLanguageModel) parseGenerateResponseWithOptions(
	body []byte,
	requestBody []byte,
	headers http.Header,
	jsonResponseToolName string,
	usageOverride *internal.APIUsageMetadata,
	initialPromptTokenCount *int,
) (*GenerateResult, []Warning, error) {
	var resp internal.APIGenerateContentResponse
	if err := json.Unmarshal(body, &resp); err != nil {
		return nil, nil, InvalidResponseDataError{Message: err.Error(), Data: string(body)}
	}

	var warnings []Warning

	// Provider metadata at top level.
	pm := ProviderMetadata{}
	gm := map[string]any{}
	pm["google"] = gm
	if resp.ModelVersion != "" {
		gm["modelVersion"] = resp.ModelVersion
	}
	if resp.ResponseID != "" {
		gm["responseId"] = resp.ResponseID
	}
	if resp.PromptFeedback != nil {
		gm["promptFeedback"] = promptFeedbackToPublic(resp.PromptFeedback)
	}

	usageMeta := resp.UsageMetadata
	if usageOverride != nil {
		usageMeta = usageOverride
	}
	usage := convertGoogleUsage(usageMeta)
	if usageMeta != nil {
		if len(usageMeta.PromptTokensDetails) > 0 {
			gm["promptTokensDetails"] = modalityDetailsToPublic(usageMeta.PromptTokensDetails)
		}
		if len(usageMeta.CandidatesTokensDetails) > 0 {
			gm["candidatesTokensDetails"] = modalityDetailsToPublic(usageMeta.CandidatesTokensDetails)
		}
	}
	if st := resolveServiceTier(usageMeta, headers); st != "" {
		gm["serviceTier"] = st
	}
	if initialPromptTokenCount != nil {
		gm["initialPromptTokenCount"] = *initialPromptTokenCount
	}

	confirmedPromptBlock := ""
	if resp.PromptFeedback != nil && isConfirmedPromptBlockReason(resp.PromptFeedback.BlockReason) {
		confirmedPromptBlock = resp.PromptFeedback.BlockReason
	}

	// Pick the first candidate (matches upstream behavior).
	if len(resp.Candidates) == 0 {
		var finish FinishReason
		if confirmedPromptBlock != "" {
			finish = FinishReason{Unified: "content-filter", Raw: confirmedPromptBlock}
		}
		return &GenerateResult{
			FinishReason:     finish,
			Usage:            usage,
			ProviderMetadata: pm,
			Warnings:         warnings,
			Request:          RequestMetadata{Body: append([]byte(nil), requestBody...)},
			Response:         responseMetadata(headers, append([]byte(nil), body...), resp.ResponseID, m.modelID),
		}, warnings, nil
	}
	cand := resp.Candidates[0]

	// Walk parts.
	var genID IDGenerator
	if m.provider != nil {
		genID = m.provider.generateID
	}
	contents, unknownParts, partWarnings := partsToContentsWithOptions(cand.Content.Parts, genID, jsonResponseToolName)
	warnings = append(warnings, partWarnings...)

	// Finish reason: confirmed prompt block takes precedence when candidate has no finishReason (56d492f6, 2b391f8c).
	var finish FinishReason
	if cand.FinishReason == "" && confirmedPromptBlock != "" {
		finish = FinishReason{Unified: "content-filter", Raw: confirmedPromptBlock}
	} else {
		finish = mapGoogleFinishReason(cand.FinishReason, hasClientSideToolCalls(contents))
	}

	// Provider metadata: grounding, safety, urlContext, citation, finishMessage, continuationToken.
	if cand.FinishMessage != "" {
		gm["finishMessage"] = cand.FinishMessage
	}
	if cand.FinishReason == "MAX_TOKENS" || cand.FinishReason == "CONTINUATION" {
		tok := cand.ContinuationToken
		if tok == "" {
			tok = resp.ContinuationToken
		}
		if tok != "" {
			gm["continuationToken"] = tok
		}
	}
	if cand.GroundingMetadata != nil {
		gm["groundingMetadata"] = groundingMetadataToPublic(cand.GroundingMetadata)
		sources := extractGroundingSources(cand.GroundingMetadata)
		if len(sources) > 0 {
			gm["sources"] = sourcesToPublic(sources)
		}
	}
	if cand.UrlContextMetadata != nil {
		gm["urlContextMetadata"] = urlContextMetadataToPublic(cand.UrlContextMetadata)
	}
	if cand.CitationMetadata != nil && len(cand.CitationMetadata.CitationSources) > 0 {
		gm["citationMetadata"] = citationMetadataToPublic(cand.CitationMetadata)
	}
	if len(cand.SafetyRatings) > 0 {
		gm["safetyRatings"] = safetyRatingsToPublic(cand.SafetyRatings)
	}
	if len(unknownParts) > 0 {
		gm["unknownParts"] = unknownParts
		if !hasUnknownPartsWarning(warnings) {
			warnings = append(warnings, Warning{
				Type:    "other",
				Feature: "unknown-part",
				Message: "unrecognized part keys; preserved in providerMetadata",
			})
		}
	}

	result := &GenerateResult{
		Content:          contents,
		FinishReason:     finish,
		Usage:            usage,
		ProviderMetadata: pm,
	}
	return result, warnings, nil
}

func hasClientSideToolCalls(contents []Content) bool {
	for _, c := range contents {
		if tc, ok := c.(ToolCallContent); ok {
			// Server-side tool calls carry a serverToolType in
			// ProviderMetadata; client-side calls do not.
			if !isServerToolCallContent(tc) {
				return true
			}
		}
	}
	return false
}

func isServerToolCallContent(tc ToolCallContent) bool {
	if pm, ok := tc.ProviderMetadata["google"].(map[string]any); ok {
		if _, ok := pm["serverToolType"]; ok {
			return true
		}
	}
	return false
}

func hasUnknownPartsWarning(warnings []Warning) bool {
	for _, w := range warnings {
		if w.Feature == "unknown-part" {
			return true
		}
	}
	return false
}

// partsToContents walks a slice of wire parts and converts each into a typed
// google.Content. Unknown parts are returned via unknownParts for forward
// compat.
func partsToContents(parts []internal.APIPart) ([]Content, []map[string]any, []Warning) {
	return partsToContentsWithOptions(parts, nil, "")
}

func partsToContentsWithOptions(parts []internal.APIPart, generateID IDGenerator, jsonResponseToolName string) ([]Content, []map[string]any, []Warning) {
	var out []Content
	var unknowns []map[string]any
	var warnings []Warning
	for i, p := range parts {
		c, unknown, w := partToContentWithOptions(p, generateID, jsonResponseToolName)
		if c != nil {
			out = append(out, c)
		}
		if unknown != nil {
			unknowns = append(unknowns, unknown)
		}
		warnings = append(warnings, w...)
		_ = i
	}
	return out, unknowns, warnings
}

func partToContent(p internal.APIPart) (Content, map[string]any, []Warning) {
	return partToContentWithOptions(p, nil, "")
}

func partToContentWithOptions(p internal.APIPart, generateID IDGenerator, jsonResponseToolName string) (Content, map[string]any, []Warning) {
	// Server tool call.
	if p.ToolCall != nil {
		pm := ProviderMetadata{
			"google": map[string]any{
				"serverToolType": p.ToolCall.ToolType,
			},
		}
		if p.ThoughtSignature != "" {
			pm["google"].(map[string]any)["thoughtSignature"] = p.ThoughtSignature
		}
		id := p.ToolCall.ID
		if id == "" && generateID != nil {
			id = generateID()
		}
		input := p.ToolCall.Args
		if len(input) == 0 {
			input = json.RawMessage("{}")
		}
		return ToolCallContent{
			ToolCallID:       id,
			ToolName:         p.ToolCall.ToolType,
			Input:            input,
			ProviderExecuted: true,
			ProviderMetadata: pm,
		}, nil, nil
	}
	// Server tool response (07a3cc22): use p.ToolResponse.ID directly.
	if p.ToolResponse != nil {
		pm := ProviderMetadata{
			"google": map[string]any{
				"serverToolType": p.ToolResponse.ToolType,
			},
		}
		if p.ThoughtSignature != "" {
			pm["google"].(map[string]any)["thoughtSignature"] = p.ThoughtSignature
		}
		return ToolResultContent{
			ToolCallID:       p.ToolResponse.ID,
			Output:           ToolResultOutput{Type: "json", Value: p.ToolResponse.Response},
			ProviderExecuted: true,
			ProviderMetadata: pm,
		}, nil, nil
	}
	// Function call (client-side or synthesized JSON response tool).
	if p.FunctionCall != nil {
		input := p.FunctionCall.Args
		if len(input) == 0 {
			input = json.RawMessage("{}")
		}
		if jsonResponseToolName != "" && p.FunctionCall.Name == jsonResponseToolName {
			tc := TextContent{Text: string(input)}
			if p.ThoughtSignature != "" {
				tc.ProviderOptions = ProviderOptions{"google": map[string]any{"thoughtSignature": p.ThoughtSignature}}
			}
			return tc, nil, nil
		}
		pm := ProviderMetadata{}
		if p.ThoughtSignature != "" {
			pm["google"] = map[string]any{"thoughtSignature": p.ThoughtSignature}
		}
		id := p.FunctionCall.ID
		if id == "" && generateID != nil {
			id = generateID()
		}
		return ToolCallContent{
			ToolCallID:       id,
			ToolName:         p.FunctionCall.Name,
			Input:            input,
			ProviderMetadata: pm,
		}, nil, nil
	}
	// Reasoning (text with thought: true).
	if p.Text != "" && p.Thought != nil && *p.Thought {
		rc := ReasoningContent{Text: p.Text}
		if p.ThoughtSignature != "" {
			rc.ProviderOptions = ProviderOptions{"google": map[string]any{"thoughtSignature": p.ThoughtSignature}}
			rc.Signature = p.ThoughtSignature
		}
		return rc, nil, nil
	}
	// Text.
	if p.Text != "" {
		// Suppress non-thought text when unwrapping a JSON response tool (59116e69).
		if jsonResponseToolName != "" {
			return nil, nil, nil
		}
		tc := TextContent{Text: p.Text}
		if p.ThoughtSignature != "" {
			tc.ProviderOptions = ProviderOptions{"google": map[string]any{"thoughtSignature": p.ThoughtSignature}}
		}
		return tc, nil, nil
	}
	// Inline data.
	if p.InlineData != nil {
		// Surface as ImageContent (assistant output may be image).
		return ImageContent{
			Source: ImageSource{
				Type:      "data",
				MediaType: p.InlineData.MimeType,
				Data:      p.InlineData.Data,
			},
		}, nil, nil
	}
	// File data.
	if p.FileData != nil {
		return ImageContent{
			Source: ImageSource{
				Type:      "url",
				MediaType: p.FileData.MimeType,
				URL:       p.FileData.FileURI,
			},
		}, nil, nil
	}
	// Executable code.
	if p.ExecutableCode != nil {
		return ExecutableCodeContent{
			Language: p.ExecutableCode.Language,
			Code:     p.ExecutableCode.Code,
		}, nil, nil
	}
	// Code execution result.
	if p.CodeExecutionResult != nil {
		return CodeExecutionResultContent{
			Outcome: p.CodeExecutionResult.Outcome,
			Output:  p.CodeExecutionResult.Output,
		}, nil, nil
	}
	// Unknown / forward-compat.
	return nil, partToMap(p), nil
}

// extractGroundingSources converts groundingMetadata into a flat list of
// Source entries with per-type deduplication keys (540509c0).
func extractGroundingSources(gm *internal.APIGroundingMetadata) []Source {
	srcs, _ := extractGroundingSourcesWithKeys(gm)
	return srcs
}

func extractGroundingSourcesWithKeys(gm *internal.APIGroundingMetadata) ([]Source, []string) {
	if gm == nil {
		return nil, nil
	}
	var out []Source
	var keys []string
	seen := map[string]struct{}{}
	add := func(src Source, key string) {
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		out = append(out, src)
		keys = append(keys, key)
	}
	for _, ch := range gm.GroundingChunks {
		if ch.Web != nil && ch.Web.URI != "" {
			add(Source{Type: "url", URL: ch.Web.URI, Title: ch.Web.Title}, "url:"+ch.Web.URI)
		} else if ch.Image != nil && ch.Image.SourceURI != "" {
			add(Source{Type: "url", URL: ch.Image.SourceURI, Title: ch.Image.Title}, "url:"+ch.Image.SourceURI)
		} else if ch.RetrievedContext != nil {
			uri := ch.RetrievedContext.URI
			title := ch.RetrievedContext.Title
			store := ch.RetrievedContext.FileSearchStore
			if uri != "" && (strings.HasPrefix(uri, "http://") || strings.HasPrefix(uri, "https://")) {
				add(Source{Type: "url", URL: uri, Title: title}, "url:"+uri)
			} else if uri != "" {
				if title == "" {
					title = "Unknown Document"
				}
				mt, fn := extensionToMediaType(uri)
				if mt == "" {
					mt = "application/octet-stream"
				}
				add(Source{Type: "document", URL: uri, Title: title, MediaType: mt, Filename: fn}, "document:"+uri)
			} else if store != "" {
				if title == "" {
					title = "Unknown Document"
				}
				fn := store
				if idx := strings.LastIndex(store, "/"); idx >= 0 {
					fn = store[idx+1:]
				}
				add(Source{Type: "document", Title: title, MediaType: "application/octet-stream", Filename: fn}, "file-search:"+store+":"+title)
			}
		} else if ch.Maps != nil && ch.Maps.URI != "" {
			add(Source{Type: "url", URL: ch.Maps.URI, Title: ch.Maps.Title}, "url:"+ch.Maps.URI)
		}
	}
	return out, keys
}

func extensionToMediaType(uri string) (string, string) {
	idx := strings.LastIndex(uri, ".")
	if idx < 0 || idx < strings.LastIndex(uri, "/") {
		// No extension, or the dot is in the path prefix (e.g. gs://bucket.name/foo).
		base := uri[strings.LastIndex(uri, "/")+1:]
		return "", base
	}
	ext := strings.ToLower(uri[idx:])
	base := uri[strings.LastIndex(uri, "/")+1:]
	switch ext {
	case ".pdf":
		return "application/pdf", base
	case ".txt":
		return "text/plain", base
	case ".docx":
		return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", base
	case ".doc":
		return "application/msword", base
	case ".md", ".markdown":
		return "text/markdown", base
	}
	return "", base
}

func sourcesToPublic(srcs []Source) []map[string]any {
	out := make([]map[string]any, 0, len(srcs))
	for _, s := range srcs {
		entry := map[string]any{
			"type": s.Type,
		}
		if s.URL != "" {
			entry["url"] = s.URL
		}
		if s.Title != "" {
			entry["title"] = s.Title
		}
		if s.MediaType != "" {
			entry["mediaType"] = s.MediaType
		}
		if s.Filename != "" {
			entry["filename"] = s.Filename
		}
		out = append(out, entry)
	}
	return out
}

func groundingMetadataToPublic(gm *internal.APIGroundingMetadata) map[string]any {
	out := map[string]any{}
	if len(gm.WebSearchQueries) > 0 {
		out["webSearchQueries"] = append([]string(nil), gm.WebSearchQueries...)
	}
	if len(gm.ImageSearchQueries) > 0 {
		out["imageSearchQueries"] = append([]string(nil), gm.ImageSearchQueries...)
	}
	if len(gm.RetrievalQueries) > 0 {
		out["retrievalQueries"] = append([]string(nil), gm.RetrievalQueries...)
	}
	if gm.SearchEntryPoint != nil {
		out["searchEntryPoint"] = map[string]any{"renderedContent": gm.SearchEntryPoint.RenderedContent}
	}
	if len(gm.GroundingChunks) > 0 {
		chunks := make([]map[string]any, 0, len(gm.GroundingChunks))
		for _, ch := range gm.GroundingChunks {
			entry := map[string]any{}
			if ch.Web != nil {
				web := map[string]any{}
				if ch.Web.URI != "" {
					web["uri"] = ch.Web.URI
				}
				if ch.Web.Title != "" {
					web["title"] = ch.Web.Title
				}
				entry["web"] = web
			}
			if ch.Image != nil {
				img := map[string]any{}
				if ch.Image.SourceURI != "" {
					img["sourceUri"] = ch.Image.SourceURI
				}
				if ch.Image.ImageURI != "" {
					img["imageUri"] = ch.Image.ImageURI
				}
				if ch.Image.Title != "" {
					img["title"] = ch.Image.Title
				}
				if ch.Image.Domain != "" {
					img["domain"] = ch.Image.Domain
				}
				entry["image"] = img
			}
			if ch.RetrievedContext != nil {
				rc := map[string]any{}
				if ch.RetrievedContext.URI != "" {
					rc["uri"] = ch.RetrievedContext.URI
				}
				if ch.RetrievedContext.Title != "" {
					rc["title"] = ch.RetrievedContext.Title
				}
				if ch.RetrievedContext.Text != "" {
					rc["text"] = ch.RetrievedContext.Text
				}
				if ch.RetrievedContext.FileSearchStore != "" {
					rc["fileSearchStore"] = ch.RetrievedContext.FileSearchStore
				}
				if len(ch.RetrievedContext.CustomMetadata) > 0 {
					rc["customMetadata"] = ch.RetrievedContext.CustomMetadata
				}
				entry["retrievedContext"] = rc
			}
			if ch.Maps != nil {
				mp := map[string]any{}
				if ch.Maps.URI != "" {
					mp["uri"] = ch.Maps.URI
				}
				if ch.Maps.Title != "" {
					mp["title"] = ch.Maps.Title
				}
				if ch.Maps.Text != "" {
					mp["text"] = ch.Maps.Text
				}
				if ch.Maps.PlaceID != "" {
					mp["placeId"] = ch.Maps.PlaceID
				}
				entry["maps"] = mp
			}
			chunks = append(chunks, entry)
		}
		out["groundingChunks"] = chunks
	}
	return out
}

func urlContextMetadataToPublic(um *internal.APIURLContextMetadata) map[string]any {
	if um == nil {
		return nil
	}
	entries := make([]map[string]any, 0, len(um.URLMetadata))
	for _, m := range um.URLMetadata {
		entry := map[string]any{"retrievedUrl": m.RetrievedURL}
		if m.URLRetrievalStatus != "" {
			entry["urlRetrievalStatus"] = m.URLRetrievalStatus
		}
		entries = append(entries, entry)
	}
	return map[string]any{"urlMetadata": entries}
}

func citationMetadataToPublic(cm *internal.APICitationMetadata) map[string]any {
	if cm == nil {
		return nil
	}
	sources := make([]map[string]any, 0, len(cm.CitationSources))
	for _, s := range cm.CitationSources {
		entry := map[string]any{}
		if s.StartIndex != nil {
			entry["startIndex"] = *s.StartIndex
		}
		if s.EndIndex != nil {
			entry["endIndex"] = *s.EndIndex
		}
		if s.URI != "" {
			entry["uri"] = s.URI
		}
		if s.Title != "" {
			entry["title"] = s.Title
		}
		if s.License != "" {
			entry["license"] = s.License
		}
		sources = append(sources, entry)
	}
	return map[string]any{"citationSources": sources}
}

func safetyRatingsToPublic(rs []internal.APISafetyRating) []map[string]any {
	out := make([]map[string]any, 0, len(rs))
	for _, r := range rs {
		out = append(out, map[string]any{
			"category":    r.Category,
			"probability": r.Probability,
		})
	}
	return out
}

func promptFeedbackToPublic(pf *internal.APIPromptFeedback) map[string]any {
	if pf == nil {
		return nil
	}
	out := map[string]any{}
	if pf.BlockReason != "" {
		out["blockReason"] = pf.BlockReason
	}
	if pf.BlockReasonMessage != "" {
		out["blockReasonMessage"] = pf.BlockReasonMessage
	}
	if len(pf.SafetyRatings) > 0 {
		out["safetyRatings"] = safetyRatingsToPublic(pf.SafetyRatings)
	}
	return out
}

func modalityDetailsToPublic(d []internal.APIModalityTokenCount) []map[string]any {
	out := make([]map[string]any, 0, len(d))
	for _, m := range d {
		out = append(out, map[string]any{
			"modality":   m.Modality,
			"tokenCount": m.TokenCount,
		})
	}
	return out
}
