package openai

import (
	"slices"
	"strconv"
	"strings"
)

// Capabilities describes per-model behavior used to strip or rename sampling
// parameters and to drive system-message mode selection.
type Capabilities struct {
	// IsReasoningModel indicates the model uses OpenAI's reasoning endpoint
	// (o1, o3, o4-mini, gpt-5 family).
	IsReasoningModel bool
	// SystemMessageMode is one of "system", "developer", or "remove".
	SystemMessageMode string
	// SupportsFlexProcessing indicates the model accepts service_tier: "flex".
	SupportsFlexProcessing bool
	// SupportsPriorityProcessing indicates the model accepts service_tier: "priority".
	SupportsPriorityProcessing bool
	// SupportsNonReasoningParameters allows temperature / topP / logProbs when
	// reasoningEffort is "none" (upstream samplingAtReasoningEffortNone).
	SupportsNonReasoningParameters bool
	// StripsTemperatureAlways forces temperature to be dropped even when
	// reasoning models in this family would normally accept it.
	StripsTemperatureAlways bool
	// SearchPreview indicates gpt-4o-search-preview family.
	SearchPreview bool
	// AudioPreview indicates gpt-4o-audio-preview family.
	AudioPreview bool
	// SupportedReasoningEfforts lists the reasoning efforts the model
	// accepts, or nil when unknown / the model does not reason.
	SupportedReasoningEfforts []string
	// SupportsConfigurationUpdate indicates the model accepts reasoning
	// configuration updates (gpt-5.6 family and GPT-6 and later).
	SupportsConfigurationUpdate bool
	// SupportsAsyncToolCalling indicates the model supports async tool
	// calling (GPT-6 and later).
	SupportsAsyncToolCalling bool
	// SupportsChatFunctionToolsWithReasoning indicates Chat Completions
	// accepts function tools together with a reasoning effort other than
	// "none". False for standard GPT-5.4 / GPT-5.5 / GPT-5.6+ and GPT-6 models.
	SupportsChatFunctionToolsWithReasoning bool
	// SupportsPromptCacheRetention indicates the model accepts
	// prompt_cache_retention (GPT-5.1 through GPT-5.6; false for GPT-6+).
	SupportsPromptCacheRetention bool
	// LogprobsRequireNonReasoning indicates logprobs require non-reasoning
	// mode (mirrors upstream responsesLogprobsRequireNonReasoning).
	LogprobsRequireNonReasoning bool
}

// ModelCapabilitiesForID returns the capability record for a model ID. The
// function uses an allowlist: unknown / fine-tuned / proxy model IDs default
// to non-reasoning, system-mode behavior so they don't break.
func ModelCapabilitiesForID(modelID string) Capabilities {
	if modelID == "" {
		return defaultCapabilities()
	}
	caps := defaultCapabilities()

	lower := normalizeModelIDForCapabilities(modelID)
	family := familyPrefix(lower)
	gptMajor, gptMinor, isGpt := parseGptVersion(lower)
	oVersion, isOSeries := parseOSeriesVersion(lower)
	isChatLatest := isChatLatestVariant(lower)
	isNano := strings.Contains(lower, "-nano")

	// Reasoning families, including future anchored versions (gpt-5.7+,
	// o5+) that familyPrefix doesn't enumerate yet.
	if (isReasoningFamilyPrefix(family) || (isGpt && gptMajor >= 5) || isOSeries) && !isChatLatest {
		caps.IsReasoningModel = true
		caps.SystemMessageMode = "developer"
	}

	// Flex processing: o-series >= 3, or gpt major >= 5 (including 5.x),
	// excluding chat-latest variants. There is no nano exclusion, matching
	// upstream getOpenAILanguageModelCapabilities.
	if (isOSeries && oVersion >= 3) || (isGpt && gptMajor >= 5 && !isChatLatest) {
		caps.SupportsFlexProcessing = true
	}

	// Priority processing: the gpt-4 family (including gpt-4o), gpt major
	// >= 5 excluding nano and chat-latest variants, or o-series >= 3.
	if strings.HasPrefix(lower, "gpt-4") ||
		(isGpt && gptMajor >= 5 && !isChatLatest && !isNano) ||
		(isOSeries && oVersion >= 3) {
		caps.SupportsPriorityProcessing = true
	}

	// Reasoning efforts, non-reasoning sampling, chat function-tool reasoning,
	// and configuration updates per upstream openai-model-catalog.ts. An exact
	// catalog entry wins; an unlisted date snapshot inherits its base model's
	// entry; other unlisted reasoning models use upstream's generic reasoning
	// row (unknownReasoningModel).
	row, inCatalog := catalogReasoningCapabilities[lower]
	if !inCatalog {
		if base := stripDateSnapshotSuffix(lower); base != lower {
			row, inCatalog = catalogReasoningCapabilities[base]
		}
	}
	if inCatalog {
		caps.SupportedReasoningEfforts = slices.Clone(row.efforts)
		caps.SupportsNonReasoningParameters = row.nonReasoningParameters
		caps.SupportsChatFunctionToolsWithReasoning = row.chatFunctionToolsWithReasoning
		caps.SupportsConfigurationUpdate = row.configurationUpdates
	} else if caps.IsReasoningModel {
		caps.SupportedReasoningEfforts = []string{"low", "medium", "high", "xhigh", "max"}
		caps.SupportsNonReasoningParameters = false
		// Upstream unknownReasoningModel allows function tools with reasoning
		// unless the model is standard GPT-5.6+ or GPT-6+ (which reject them).
		caps.SupportsChatFunctionToolsWithReasoning = !(isGpt && (gptMajor >= 6 ||
			(isGPT56Version(gptMajor, gptMinor) && isStandardGpt56OrLaterVariant(lower, gptMajor))))
		caps.SupportsConfigurationUpdate = isGpt && gptMajor >= 6
	}

	// GPT-6 and later accept async tool calling.
	if isGpt && gptMajor >= 6 {
		caps.SupportsAsyncToolCalling = true
	}

	// prompt_cache_retention: supported on catalog GPT-5.x and earlier models
	// (including gpt-5.1 through gpt-5.6), removed on GPT-6 and later.
	caps.SupportsPromptCacheRetention = !(isGpt && gptMajor >= 6)

	// responsesLogprobsRequireNonReasoning: reasoning models require
	// non-reasoning mode for logprobs except chat-latest and these codex models.
	caps.LogprobsRequireNonReasoning = caps.IsReasoningModel && !isChatLatest && !isLogprobsNonReasoningCodex(lower)

	// Search / audio preview.
	if family == "gpt-4o-search-preview" || lower == "gpt-4o-mini-search-preview" {
		caps.StripsTemperatureAlways = true
		caps.SearchPreview = true
	}
	if family == "gpt-4o-audio-preview" {
		caps.AudioPreview = true
	}
	return caps
}

func isLogprobsNonReasoningCodex(lower string) bool {
	switch stripDateSnapshotSuffix(lower) {
	case "gpt-5.1-codex", "gpt-5.2-codex", "gpt-5.3-codex":
		return true
	}
	return false
}

// catalogReasoningCapabilities holds upstream openaiModelDefinitions rows for
// listed reasoning models (excluding *-chat-latest, which this package treats
// conservatively as non-reasoning). Dated snapshot rows listed explicitly in
// the catalog are included with their own row values (e.g. some dated GPT-5.4
// snapshots retain chatFunctionToolsWithReasoning: true).
var catalogReasoningCapabilities = func() map[string]reasoningCapabilityRow {
	effortsLowMedHigh := []string{"low", "medium", "high"}
	effortsMinimal := []string{"minimal", "low", "medium", "high"}
	effortsHigh := []string{"high"}
	efforts51 := []string{"none", "low", "medium", "high"}
	effortsXhigh := []string{"none", "low", "medium", "high", "xhigh"}
	effortsCodex52 := []string{"low", "medium", "high", "xhigh"}
	effortsPro := []string{"medium", "high", "xhigh"}
	effortsMax := []string{"none", "low", "medium", "high", "xhigh", "max"}
	effortsMaxNoNone := []string{"low", "medium", "high", "xhigh", "max"}

	oSeries := reasoningCapabilityRow{efforts: effortsLowMedHigh, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true}
	gpt5Std := reasoningCapabilityRow{efforts: effortsMinimal, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true}
	gpt51Std := reasoningCapabilityRow{efforts: efforts51, nonReasoningParameters: true, chatFunctionToolsWithReasoning: true}
	gpt5xStd := reasoningCapabilityRow{efforts: effortsXhigh, nonReasoningParameters: true, chatFunctionToolsWithReasoning: true}
	gpt54NoChatTools := reasoningCapabilityRow{efforts: effortsXhigh, nonReasoningParameters: true, chatFunctionToolsWithReasoning: false}
	gpt54Dated := reasoningCapabilityRow{efforts: effortsXhigh, nonReasoningParameters: true, chatFunctionToolsWithReasoning: true}
	gptPro := reasoningCapabilityRow{efforts: effortsPro, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true}
	gpt56Row := reasoningCapabilityRow{efforts: effortsMax, nonReasoningParameters: true, chatFunctionToolsWithReasoning: false, configurationUpdates: true}
	gpt6NoneRow := reasoningCapabilityRow{efforts: effortsMax, nonReasoningParameters: true, chatFunctionToolsWithReasoning: false, configurationUpdates: true}
	gpt6NoNoneRow := reasoningCapabilityRow{efforts: effortsMaxNoNone, nonReasoningParameters: false, chatFunctionToolsWithReasoning: false, configurationUpdates: true}

	m := map[string]reasoningCapabilityRow{
		"o1": oSeries, "o1-2024-12-17": oSeries,
		"o3": oSeries, "o3-2025-04-16": oSeries, "o3-mini": oSeries, "o3-mini-2025-01-31": oSeries,
		"o4-mini": oSeries, "o4-mini-2025-04-16": oSeries,

		"gpt-5": gpt5Std, "gpt-5-mini": gpt5Std, "gpt-5-nano": gpt5Std,
		"gpt-5-2025-08-07": gpt5Std, "gpt-5-mini-2025-08-07": gpt5Std, "gpt-5-nano-2025-08-07": gpt5Std,
		"gpt-5-pro":            {efforts: effortsHigh, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true},
		"gpt-5-pro-2025-10-06": {efforts: effortsHigh, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true},
		"gpt-5-codex":          {efforts: effortsLowMedHigh, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true},

		"gpt-5.1": gpt51Std, "gpt-5.1-2025-11-13": gpt51Std,
		"gpt-5.1-codex": gpt51Std, "gpt-5.1-codex-mini": gpt51Std,
		"gpt-5.1-codex-max": {efforts: effortsXhigh, nonReasoningParameters: true, chatFunctionToolsWithReasoning: true},

		"gpt-5.2": gpt5xStd, "gpt-5.2-2025-12-11": gpt5xStd,
		"gpt-5.2-pro": gptPro, "gpt-5.2-pro-2025-12-11": gptPro,
		"gpt-5.2-codex": {efforts: effortsCodex52, nonReasoningParameters: false, chatFunctionToolsWithReasoning: true},

		"gpt-5.3-codex": gpt5xStd,

		"gpt-5.4": gpt54NoChatTools, "gpt-5.4-mini": gpt54NoChatTools, "gpt-5.4-nano": gpt54NoChatTools,
		"gpt-5.4-pro": gptPro, "gpt-5.4-pro-2026-03-05": gptPro,
		"gpt-5.4-2026-03-05": gpt54Dated, "gpt-5.4-mini-2026-03-17": gpt54Dated, "gpt-5.4-nano-2026-03-17": gpt54Dated,

		"gpt-5.5":            gpt54NoChatTools,
		"gpt-5.5-2026-04-23": gpt54Dated,

		"gpt-5.6": gpt56Row, "gpt-5.6-luna": gpt56Row, "gpt-5.6-sol": gpt56Row, "gpt-5.6-terra": gpt56Row,

		"gpt-6-sol": gpt6NoneRow, "gpt-6-luna": gpt6NoneRow, "gpt-6.1-terra": gpt6NoneRow,
		"gpt-6-astra": gpt6NoNoneRow, "gpt-6.1-sol": gpt6NoNoneRow,
		"gpt-6.2-astra": gpt6NoNoneRow, "gpt-6.2-sol": gpt6NoNoneRow, "gpt-6.3-astra": gpt6NoNoneRow,
	}
	return m
}()

type reasoningCapabilityRow struct {
	efforts                        []string
	nonReasoningParameters         bool
	chatFunctionToolsWithReasoning bool
	configurationUpdates           bool
}

// IsReasoningModel reports whether the model ID belongs to a reasoning
// family (o1, o3, o4-mini, gpt-5 family).
func IsReasoningModel(modelID string) bool {
	return ModelCapabilitiesForID(modelID).IsReasoningModel
}

// SystemMessageMode returns "developer" for reasoning models and "system"
// otherwise.
func SystemMessageMode(modelID string) string {
	return ModelCapabilitiesForID(modelID).SystemMessageMode
}

// MaxCompletionTokensForModel returns a best-effort maximum completion
// tokens override for known reasoning models; 0 means "no specific override".
func MaxCompletionTokensForModel(modelID string) int {
	switch normalizeModelIDForCapabilities(modelID) {
	case "o1", "o1-2024-12-17":
		return 100000
	case "o3", "o3-2025-04-16", "o3-mini":
		return 100000
	case "o4-mini", "o4-mini-2025-04-16":
		return 100000
	case "gpt-5", "gpt-5-2025-08-07", "gpt-5-mini", "gpt-5-mini-2025-08-07",
		"gpt-5-nano", "gpt-5-nano-2025-08-07", "gpt-5-chat-latest",
		"gpt-5.1", "gpt-5.1-2025-11-13", "gpt-5.1-chat-latest",
		"gpt-5.2", "gpt-5.2-2025-12-11", "gpt-5.2-pro", "gpt-5.2-pro-2025-12-11",
		"gpt-5.3-chat-latest", "gpt-5.4", "gpt-5.5",
		"gpt-5.6", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
		"gpt-6-astra", "gpt-6-sol", "gpt-6-luna",
		"gpt-6.1-sol", "gpt-6.1-terra",
		"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra":
		return 128000
	}
	// Best-effort fallback for future anchored versions (gpt-5.7+, o5+).
	lower := normalizeModelIDForCapabilities(modelID)
	if major, _, ok := parseGptVersion(lower); ok && major >= 5 {
		return 128000
	}
	if _, ok := parseOSeriesVersion(lower); ok {
		return 128000
	}
	return 0
}

func defaultCapabilities() Capabilities {
	return Capabilities{
		SystemMessageMode:                      "system",
		SupportsChatFunctionToolsWithReasoning: true,
		SupportsPromptCacheRetention:           true,
	}
}

// normalizeModelIDForCapabilities lowercases a model ID and strips
// Bedrock/Azure provider prefixes: an optional region segment
// (global/us/eu/apac/us-gov/jp/au/ca) followed by "openai.", or a bare
// leading "openai." / "azure." prefix.
func normalizeModelIDForCapabilities(modelID string) string {
	lower := strings.ToLower(strings.TrimSpace(modelID))
	lower = strings.TrimPrefix(lower, "azure.")
	for _, prefix := range []string{"global.", "us.", "eu.", "apac.", "us-gov.", "jp.", "au.", "ca."} {
		if rest, ok := strings.CutPrefix(lower, prefix+"openai."); ok {
			return rest
		}
	}
	return strings.TrimPrefix(lower, "openai.")
}

// isGPT6OrLaterModel reports whether the model ID is GPT-6 or later,
// ignoring case and Bedrock/Azure prefixes.
func isGPT6OrLaterModel(modelID string) bool {
	major, _, ok := parseGptVersion(normalizeModelIDForCapabilities(modelID))
	return ok && major >= 6
}

// isGPT56OrLaterModel reports whether the model ID is GPT-5.6 or later
// (GPT-5.x with minor >= 6, or any GPT major >= 6), ignoring case and
// Bedrock/Azure prefixes.
func isGPT56OrLaterModel(modelID string) bool {
	major, minor, ok := parseGptVersion(normalizeModelIDForCapabilities(modelID))
	return ok && isGPT56Version(major, minor)
}

func isGPT56Version(major, minor int) bool {
	return major > 5 || (major == 5 && minor >= 6)
}

// gptVariant returns the suffix after the anchored gpt-<major>[.<minor>]
// version, e.g. "sol" for gpt-5.6-sol or "nano-2025-08-07" for
// gpt-5-nano-2025-08-07. It assumes lower is already normalized.
func gptVariant(lower string) string {
	rest, found := strings.CutPrefix(lower, "gpt-")
	if !found {
		return ""
	}
	i := 0
	for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
		i++
	}
	rest = rest[i:]
	if strings.HasPrefix(rest, ".") {
		j := 1
		for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
			j++
		}
		rest = rest[j:]
	}
	return strings.TrimPrefix(rest, "-")
}

func isDateSuffix(s string) bool {
	if len(s) != 10 || s[4] != '-' || s[7] != '-' {
		return false
	}
	for i, c := range s {
		if i == 4 || i == 7 {
			continue
		}
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

func hasStandardVariant(variant string, names []string) bool {
	if variant == "" || isDateSuffix(variant) {
		return true
	}
	for _, name := range names {
		if variant == name {
			return true
		}
		if rest, ok := strings.CutPrefix(variant, name+"-"); ok && isDateSuffix(rest) {
			return true
		}
	}
	return false
}

// isStandardGpt5Variant mirrors upstream: no variant, a bare date
// snapshot, or mini/nano/sol/luna/terra (optionally dated). Pro, codex,
// and chat variants are excluded.
func isStandardGpt5Variant(variant string) bool {
	return hasStandardVariant(variant, []string{"mini", "nano", "sol", "luna", "terra"})
}

func isStandardGpt56OrLaterVariant(lower string, major int) bool {
	variant := gptVariant(lower)
	if major == 5 {
		return isStandardGpt5Variant(variant)
	}
	return hasStandardVariant(variant, []string{"sol", "luna", "terra", "astra"})
}

func stripDateSnapshotSuffix(lower string) string {
	if n := len(lower); n > 11 && isDateSuffix(lower[n-10:]) && lower[n-11] == '-' {
		return lower[:n-11]
	}
	return lower
}

func familyPrefix(lowerModelID string) string {
	// Returns the longest family prefix used for capability lookups. We try
	// the multi-segment prefixes first (gpt-5.4, gpt-4o-audio-preview, etc.)
	// before falling back to the basic families.
	candidates := []string{
		"gpt-6.3", "gpt-6.2", "gpt-6.1", "gpt-6",
		"gpt-5.6", "gpt-5.5", "gpt-5.4", "gpt-5.3", "gpt-5.2", "gpt-5.1", "gpt-5",
		"gpt-4.1", "gpt-4o-mini-search-preview", "gpt-4o-search-preview",
		"gpt-4o-audio-preview", "gpt-4o-mini-audio-preview", "gpt-4o", "gpt-4",
		"gpt-3.5", "o4-mini", "o3-mini", "o3", "o1",
	}
	for _, c := range candidates {
		if strings.HasPrefix(lowerModelID, c) {
			return c
		}
	}
	return ""
}

func isReasoningFamilyPrefix(family string) bool {
	switch family {
	case "o1", "o3", "o3-mini", "o4-mini", "gpt-5", "gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4", "gpt-5.5", "gpt-5.6":
		return true
	}
	return false
}

func isChatLatestVariant(lower string) bool {
	return strings.HasSuffix(lower, "-chat-latest") ||
		lower == "gpt-5-chat-latest" ||
		lower == "gpt-5.1-chat-latest" ||
		lower == "gpt-5.2-chat-latest" ||
		lower == "gpt-5.3-chat-latest"
}

// parseGptVersion parses an anchored "gpt-<major>[.<minor>]" prefix out of
// a lowercased model ID, ignoring any trailing "-suffix" ("-nano",
// "-chat-latest", date snapshots) — mirroring upstream
// /^gpt-(\d+)(?:\.(\d+))?(?:-(.+))?$/. Anything else after the version
// (e.g. "gpt-5x-custom", "gpt-4o") reports ok=false. All indexing is
// bounds-checked so unrecognized IDs never panic.
func parseGptVersion(lower string) (major, minor int, ok bool) {
	rest, found := strings.CutPrefix(lower, "gpt-")
	if !found {
		return 0, 0, false
	}
	i := 0
	for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
		i++
	}
	if i == 0 {
		return 0, 0, false
	}
	major, _ = strconv.Atoi(rest[:i])
	rest = rest[i:]
	if rest == "" || rest[0] == '-' {
		return major, 0, true
	}
	if !strings.HasPrefix(rest, ".") {
		return 0, 0, false
	}
	j := 1
	for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
		j++
	}
	if j == 1 {
		return 0, 0, false
	}
	minor, _ = strconv.Atoi(rest[1:j])
	rest = rest[j:]
	if rest == "" || rest[0] == '-' {
		return major, minor, true
	}
	return 0, 0, false
}

// parseOSeriesVersion parses an anchored "o<digits>" prefix (o1, o3-mini,
// o4-mini, o5, ...) out of a lowercased model ID — mirroring upstream
// /^o(\d+)(?:-|$)/, so "o1x" reports ok=false. Non o-series IDs report
// ok=false; indexing is bounds-checked so unrecognized IDs never panic.
func parseOSeriesVersion(lower string) (n int, ok bool) {
	if !strings.HasPrefix(lower, "o") {
		return 0, false
	}
	rest := lower[1:]
	i := 0
	for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
		i++
	}
	if i == 0 {
		return 0, false
	}
	rest = rest[i:]
	if rest != "" && rest[0] != '-' {
		return 0, false
	}
	n, _ = strconv.Atoi(lower[1 : 1+i])
	return n, true
}

// Unknown model IDs (fine-tunes, proxies, future names outside the anchored
// parsers above) keep the conservative defaults from defaultCapabilities:
// non-reasoning, system message mode, no optional processing tiers. This is
// enforced structurally — ModelCapabilitiesForID only enables flags on
// positive family/version matches — so there is nothing to panic on.
