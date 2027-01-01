package google

import (
	"regexp"
	"strconv"
	"strings"
)

var (
	gemini1ModelPattern       = regexp.MustCompile(`(?i)(^|[/.])gemini-1(?:[.-]|$)`)
	gemini2ModelPattern       = regexp.MustCompile(`(?i)(^|[/.])gemini-2(?:[.-]|$)`)
	gemini25ModelPattern      = regexp.MustCompile(`(?i)(^|[/.])gemini-2\.5(?:[.-]|$)`)
	geminiModelPattern        = regexp.MustCompile(`(?i)(^|[/.])gemini-`)
	geminiProLegacyPattern    = regexp.MustCompile(`(?i)(^|[/.])gemini-pro(?:-vision)?$`)
	geminiRobotics15Pattern   = regexp.MustCompile(`(?i)(^|[/.])gemini-robotics-er-1\.5(?:[.-]|$)`)
	gemini4XhighPattern       = regexp.MustCompile(`(?i)(^|[/.])gemini-4-(?:hydrogen|neon)(?:-|$)`)
	geminiModelNamePattern    = regexp.MustCompile(`(?i)(?:^|[/.])(gemini-[^/]*)$`)
	geminiProVersionPattern   = regexp.MustCompile(`^gemini-(\d+)(?:\.\d+)?-pro(?:$|-)`)
	geminiFlashVersionPattern = regexp.MustCompile(`^gemini-(\d+)\.(\d+)-flash(?:$|-(.*))`)
)

// ModelCapabilitiesForID returns a populated ModelCapabilities for the given
// model ID. Gemini models are classified with boundary-aware matching (`^`, `/`,
// `.`) and a forward-compatible denylist of known older generations, so unknown
// future Gemini models and aliases default to Gemini 3+ capabilities. Unknown
// non-Gemini model IDs return conservative defaults.
func ModelCapabilitiesForID(modelID string) ModelCapabilities {
	id := strings.ToLower(strings.TrimSpace(modelID))
	if id == "" {
		return ModelCapabilities{}
	}

	caps := ModelCapabilities{
		SupportsTools:             true,
		SupportsSystemInstruction: true,
		SupportsStructuredOutput:  true,
		MaxOutputTokens:           8192,
	}

	switch {
	case isGemini3(id):
		// Gemini 3+ (including Gemini 4, Helium, latest aliases, and future
		// Gemini generations): thinking levels, function-call streaming,
		// mixed tools, and file search.
		caps.SupportsThinking = true
		caps.SupportsFunctionCallStreaming = true
		caps.SupportsGoogleSearch = true
		caps.SupportsUrlContext = true
		caps.SupportsCodeExecution = true
		caps.SupportsFileSearch = true
		caps.SupportsGrounding = true
		caps.SupportsMixedTools = true
		caps.SupportsImageOutput = isImageModelID(id)
		caps.SupportsAudioOutput = isAudioOutputID(id)
		caps.MaxOutputTokens = 65536
	case isGemini2Point5(id):
		// Gemini 2.5 family — budget thinking + cached content.
		caps.SupportsThinking = true
		caps.SupportsGoogleSearch = true
		caps.SupportsUrlContext = true
		caps.SupportsCodeExecution = true
		caps.SupportsFileSearch = true
		caps.SupportsGrounding = true
		caps.SupportsCachedContent = true
		caps.SupportsImageOutput = isImageModelID(id)
		caps.SupportsAudioOutput = isAudioOutputID(id)
		caps.MaxOutputTokens = 65536
	case gemini2ModelPattern.MatchString(id):
		// Gemini 2.0 family.
		caps.SupportsThinking = true
		caps.SupportsGoogleSearch = true
		caps.SupportsUrlContext = true
		caps.SupportsCodeExecution = true
		caps.SupportsGrounding = true
		caps.MaxOutputTokens = 8192
	case geminiModelPattern.MatchString(id):
		// Pre-Gemini-2 families (Gemini 1.x, legacy gemini-pro, robotics ER 1.5).
		caps.SupportsGoogleSearch = true
		caps.MaxOutputTokens = 8192
	case strings.HasPrefix(id, "imagen-"):
		caps.SupportsImageOutput = true
		caps.MaxOutputTokens = 1024
	case strings.HasPrefix(id, "veo-"):
		caps.MaxOutputTokens = 1
	case strings.HasPrefix(id, "embedding"), strings.HasPrefix(id, "gemini-embedding"):
		caps.MaxOutputTokens = 0
	case strings.HasPrefix(id, "gemma-"):
		// Gemma does NOT support systemInstruction; the system text is
		// prepended to the first user message.
		caps.SupportsSystemInstruction = false
		caps.MaxOutputTokens = 8192
	case strings.HasPrefix(id, "deep-research-"):
		caps.SupportsGoogleSearch = true
		caps.SupportsGrounding = true
		caps.MaxOutputTokens = 65536
	}

	// Gemini image-generation models (e.g. gemini-3-pro-image, gemini-nano-banana-*)
	// do not support URL context, code execution, or mixing function tools with
	// provider-defined tools in one request.
	if isImageModelID(id) && !strings.HasPrefix(id, "imagen-") {
		caps.SupportsImageOutput = true
		caps.SupportsUrlContext = false
		caps.SupportsCodeExecution = false
		caps.SupportsMixedTools = false
	}

	// Multimodal input flags apply across most families except image/video/
	// embedding-only families (which don't accept image/audio/video input).
	if !isNonInputFamily(id) {
		caps.SupportsImages = true
		caps.SupportsAudio = isAudioInputID(id)
		caps.SupportsVideo = true
	}

	return caps
}

// isNonInputFamily reports whether the model ID belongs to a non-input family
// (image generators, video generators, embedding models) where image/audio/
// video input is not supported.
func isNonInputFamily(id string) bool {
	return strings.HasPrefix(id, "imagen-") ||
		strings.HasPrefix(id, "veo-") ||
		strings.HasPrefix(id, "embedding") ||
		strings.HasPrefix(id, "gemini-embedding")
}

func isImageModelID(id string) bool {
	s := strings.ToLower(id)
	return strings.Contains(s, "image") || strings.Contains(s, "nano-banana")
}

func isAudioOutputID(id string) bool {
	return strings.Contains(id, "tts") || strings.Contains(id, "native-audio")
}

func isAudioInputID(id string) bool {
	return !isNonInputFamily(id)
}

// isGemini3 reports whether the model has Gemini 3+ generation features (drives
// thinking levels, multimodal function responses, thought signatures, and
// modern tool defaults). Classification uses boundary-aware matching (`^`, `/`,
// `.`) and excludes only known older Gemini generations (Gemini 1.x, Gemini 2.x,
// legacy gemini-pro / gemini-pro-vision, and gemini-robotics-er-1.5), so regional
// and path-prefixed IDs, latest aliases, and future Gemini models match.
func isGemini3(modelID string) bool {
	id := strings.TrimSpace(modelID)
	return geminiModelPattern.MatchString(id) &&
		!isKnownPreGemini2Model(id) &&
		!gemini2ModelPattern.MatchString(id)
}

func isKnownPreGemini2Model(modelID string) bool {
	return gemini1ModelPattern.MatchString(modelID) ||
		geminiProLegacyPattern.MatchString(modelID) ||
		geminiRobotics15Pattern.MatchString(modelID)
}

// isGemini2Point5 reports whether the model is Gemini 2.5 (drives
// thinkingBudget vs thinkingLevel resolution).
func isGemini2Point5(modelID string) bool {
	return gemini25ModelPattern.MatchString(strings.TrimSpace(modelID))
}

// isGemma reports whether the model ID belongs to the Gemma family.
func isGemma(modelID string) bool {
	id := strings.ToLower(strings.TrimSpace(modelID))
	return strings.HasPrefix(id, "gemma-")
}

// usesThinkingLevel reports whether the model encodes thinking via thinkingLevel
// rather than thinkingBudget (Gemini 3+ level models, excluding pro-image budget
// models, matching upstream thinkingFormat resolution).
func usesThinkingLevel(modelID string) bool {
	id := strings.ToLower(strings.TrimSpace(modelID))
	return isGemini3(id) && !strings.Contains(id, "gemini-3-pro-image")
}

// normalizedGeminiModelName lowercases/trims modelID and strips any path or
// publisher prefix before matching known Gemini model catalog entries.
func normalizedGeminiModelName(modelID string) string {
	id := strings.ToLower(strings.TrimSpace(modelID))
	if m := geminiModelNamePattern.FindStringSubmatch(id); m != nil {
		return m[1]
	}
	return id
}

// supportedThinkingLevelsForModel returns the supported thinkingLevel values for
// level-thinking models. For budget-thinking models it returns nil. Listed model
// rows match google-model-catalog.ts exactly; unlisted IDs (including regional
// and path prefixes) follow the upstream fallback rules.
func supportedThinkingLevelsForModel(modelID string) []string {
	if !usesThinkingLevel(modelID) {
		return nil
	}

	// Exact listed rows in google-model-catalog.ts whose levels differ from the
	// generic unlisted fallback.
	switch normalizedGeminiModelName(modelID) {
	case "gemini-nano-banana-3", "gemini-nano-banana-2.1":
		return []string{"minimal", "medium", "high"}
	case "gemini-3.1-flash-image-preview":
		return []string{"minimal", "high"}
	case "gemini-4-argon", "gemini-4-carbon":
		return []string{"low", "medium", "high"}
	case "gemini-helium":
		return []string{"minimal", "low", "medium", "high", "xhigh"}
	}

	supportsXhigh := gemini4XhighPattern.MatchString(modelID)
	minLevel := "minimal"
	if supportsXhigh {
		minLevel = "low"
	} else {
		minLevel = minimumThinkingLevelForGemini3(modelID)
	}

	levels := make([]string, 0, 5)
	if minLevel == "minimal" {
		levels = append(levels, "minimal")
	}
	levels = append(levels, "low", "medium", "high")
	if supportsXhigh {
		levels = append(levels, "xhigh")
	}
	return levels
}

// minimumThinkingLevelForGemini3 mirrors upstream getMinimumThinkingLevelForGemini3Model.
func minimumThinkingLevelForGemini3(modelID string) string {
	modelName := ""
	if m := geminiModelNamePattern.FindStringSubmatch(modelID); m != nil {
		modelName = strings.ToLower(m[1])
	}

	if modelName == "gemini-flash-latest" {
		return "low"
	}

	if m := geminiProVersionPattern.FindStringSubmatch(modelName); m != nil {
		if major, err := strconv.Atoi(m[1]); err == nil && major >= 3 {
			return "low"
		}
	}

	// Non-lite flash: ^gemini-(\d+)\.(\d+)-flash(?:$|-(?!lite(?:-|$)))
	if m := geminiFlashVersionPattern.FindStringSubmatch(modelName); m != nil {
		suffix := m[3]
		if suffix != "lite" && !strings.HasPrefix(suffix, "lite-") {
			major, errMajor := strconv.Atoi(m[1])
			minor, errMinor := strconv.Atoi(m[2])
			if errMajor == nil && errMinor == nil {
				if major > 3 || (major == 3 && minor >= 7) {
					return "low"
				}
			}
		}
	}

	return "minimal"
}

// minThinkingBudgetForModel returns the minimum thinkingBudget for budget-based
// models: 128 for Gemini 2.5 Pro variants, 0 otherwise.
func minThinkingBudgetForModel(modelID string) int {
	if strings.Contains(strings.ToLower(modelID), "2.5-pro") {
		return 128
	}
	return 0
}

// supportsPenaltiesForModel reports whether frequency and presence penalties
// can be sent to the model. Gemini 2.5 models only accept penalties on Vertex AI.
func supportsPenaltiesForModel(modelID string, isVertex bool) bool {
	if isVertex {
		return true
	}
	return !isGemini2Point5(modelID)
}

// supportsNativeJSONWithTools reports whether JSON response formatting can be
// combined natively with function tools (Gemini 3+).
func supportsNativeJSONWithTools(modelID string) bool {
	return isGemini3(modelID)
}
