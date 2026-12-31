package cohere

import "slices"

// CapabilityState represents tri-state (plus conditional) capability support.
type CapabilityState string

const (
	CapabilityTrue        CapabilityState = "true"
	CapabilityFalse       CapabilityState = "false"
	CapabilityUnknown     CapabilityState = "unknown"
	CapabilityConditional CapabilityState = "conditional"
)

// CapabilitySupport describes whether a model supports a capability, optionally
// carrying a human-readable condition when support is conditional.
type CapabilitySupport struct {
	State     CapabilityState
	Condition string
}

// IsSupported reports whether the capability is supported (unconditionally or conditionally).
func (c CapabilitySupport) IsSupported() bool {
	return c.State == CapabilityTrue || c.State == CapabilityConditional
}

// IsUnsupported reports whether the capability is known to be unsupported.
func (c CapabilitySupport) IsUnsupported() bool {
	return c.State == CapabilityFalse
}

// IsUnknown reports whether capability support is unknown.
func (c CapabilitySupport) IsUnknown() bool {
	return c.State == CapabilityUnknown || c.State == ""
}

func capabilityTrue() CapabilitySupport    { return CapabilitySupport{State: CapabilityTrue} }
func capabilityFalse() CapabilitySupport   { return CapabilitySupport{State: CapabilityFalse} }
func capabilityUnknown() CapabilitySupport { return CapabilitySupport{State: CapabilityUnknown} }
func capabilityCondition(cond string) CapabilitySupport {
	return CapabilitySupport{State: CapabilityConditional, Condition: cond}
}

// ModelCapabilities holds catalog capability metadata for a Cohere model ID.
type ModelCapabilities struct {
	Provider      string
	ModelID       string
	Known         bool
	Language      *LanguageModelCapabilities
	Embedding     *EmbeddingModelCapabilities
	Reranking     *RerankingModelCapabilities
	Transcription *TranscriptionModelCapabilities
}

// LanguageModelCapabilities describes chat/language model capabilities and defaults.
type LanguageModelCapabilities struct {
	Image                    CapabilitySupport
	Audio                    CapabilitySupport
	ObjectGeneration         CapabilitySupport
	ToolUsage                CapabilitySupport
	ToolStreaming            CapabilitySupport
	Reasoning                CapabilitySupport
	MaxReasoningBudget       int
	DefaultThinkingType      string
	ReasoningMaxOutputTokens int
	Temperature              CapabilitySupport
	TopP                     CapabilitySupport
	Logprobs                 CapabilitySupport
	SafetyModes              CapabilitySupport
	Citations                CapabilitySupport
	StrictTools              CapabilitySupport
	Priority                 CapabilitySupport
}

// EmbeddingModelCapabilities describes embedding model capabilities and limits.
type EmbeddingModelCapabilities struct {
	DefaultDimensions     int
	CustomDimensions      bool
	Dimensions            []int
	EmbeddingTypes        []string
	ImageInput            CapabilitySupport
	MaxEmbeddingsPerCall  int
	SupportsParallelCalls bool
}

// RerankingModelCapabilities describes reranking model capabilities.
type RerankingModelCapabilities struct {
	TextDocuments   CapabilitySupport
	ObjectDocuments CapabilitySupport
	TopN            CapabilitySupport
	RelevantSpans   CapabilitySupport
}

// TranscriptionModelCapabilities describes audio transcription model capabilities.
type TranscriptionModelCapabilities struct {
	Transcription     CapabilitySupport
	Streaming         CapabilitySupport
	Duration          CapabilitySupport
	Segments          CapabilitySupport
	Language          CapabilitySupport
	LanguageDetection CapabilitySupport
	WordTimestamps    CapabilitySupport
	CleanTranscripts  CapabilitySupport
}

type embeddingDefaults struct {
	MaxEmbeddingsPerCall  int
	DefaultEmbeddingType  string
	DefaultInputType      string
	DefaultDimensions     int
	SupportsParallelCalls bool
}

type transcriptionConfig struct {
	DefaultLanguage       string
	DefaultResponseFormat string
	WordTimestamps        CapabilitySupport
}

const (
	defaultMaxEmbeddingsPerCall     = 96
	defaultSupportsParallelCalls    = true
	defaultEmbeddingType            = "float"
	defaultEmbeddingInputType       = "search_query"
	defaultReasoningMaxBudget       = 32768
	defaultThinkingType             = "enabled"
	defaultReasoningMaxOutputTokens = 32768
)

var (
	withoutSafetyModeOff     = capabilityCondition("'OFF' is not supported.")
	singleImageWithoutText   = capabilityCondition("One image per call, without text, and with inputType: 'image'.")
	objectDocumentsCondition = capabilityCondition("Objects are converted to JSON strings with a compatibility warning.")
	transcriptionLangCond    = capabilityCondition("Returned when a language code is requested. A language detected with 'auto' is not reported.")
	allEmbeddingTypes        = []string{"float", "int8", "uint8", "binary", "ubinary"}
)

type languageModelRow struct {
	image            CapabilitySupport
	objectGeneration CapabilitySupport
	toolUsage        CapabilitySupport
	toolStreaming    CapabilitySupport
	reasoning        CapabilitySupport
	safetyModes      CapabilitySupport
	citations        CapabilitySupport
	strictTools      CapabilitySupport
	logprobs         CapabilitySupport
}

func newLanguageModelCapabilities(row languageModelRow, priority CapabilitySupport) LanguageModelCapabilities {
	return LanguageModelCapabilities{
		Image:                    row.image,
		Audio:                    capabilityFalse(),
		ObjectGeneration:         row.objectGeneration,
		ToolUsage:                row.toolUsage,
		ToolStreaming:            row.toolStreaming,
		Reasoning:                row.reasoning,
		MaxReasoningBudget:       defaultReasoningMaxBudget,
		DefaultThinkingType:      defaultThinkingType,
		ReasoningMaxOutputTokens: defaultReasoningMaxOutputTokens,
		Temperature:              capabilityUnknown(),
		TopP:                     capabilityUnknown(),
		Logprobs:                 row.logprobs,
		SafetyModes:              row.safetyModes,
		Citations:                row.citations,
		StrictTools:              row.strictTools,
		Priority:                 priority,
	}
}

var unlistedLanguageModelCaps = newLanguageModelCapabilities(languageModelRow{
	image:            capabilityUnknown(),
	objectGeneration: capabilityUnknown(),
	toolUsage:        capabilityUnknown(),
	toolStreaming:    capabilityUnknown(),
	reasoning:        capabilityUnknown(),
	safetyModes:      capabilityUnknown(),
	citations:        capabilityUnknown(),
	strictTools:      capabilityUnknown(),
	logprobs:         capabilityUnknown(),
}, capabilityUnknown())

var languageModelCatalog = map[string]LanguageModelCapabilities{
	ModelCommandAPlus052026: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityTrue(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityTrue(),
		safetyModes:      capabilityTrue(),
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandA032025: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityFalse(),
	}, capabilityTrue()),
	ModelCommandAReasoning082025: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityTrue(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityFalse(),
	}, capabilityTrue()),
	ModelCommandAVision072025: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityTrue(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityFalse(),
		toolStreaming:    capabilityFalse(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandATranslate082025: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityFalse(),
	}, capabilityTrue()),
	ModelCommandR7B122024: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandR7BArabic022025: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandRPlus082024: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      capabilityTrue(),
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandR082024: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      capabilityTrue(),
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelCommandNightly: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityTrue(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityFalse(),
	}, capabilityTrue()),
	ModelNorthMiniCode10: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityTrue(),
		toolStreaming:    capabilityTrue(),
		reasoning:        capabilityTrue(),
		safetyModes:      capabilityTrue(),
		citations:        capabilityFalse(),
		strictTools:      capabilityTrue(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelNorthSmallTranslate10: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityFalse(),
		toolStreaming:    capabilityFalse(),
		reasoning:        capabilityFalse(),
		safetyModes:      capabilityTrue(),
		citations:        capabilityFalse(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelC4AIAyaExpanse32B: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityFalse(),
		toolStreaming:    capabilityFalse(),
		reasoning:        capabilityFalse(),
		safetyModes:      capabilityFalse(),
		citations:        capabilityFalse(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityFalse(),
	}, capabilityTrue()),
	ModelC4AIAyaVision32B: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityTrue(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityFalse(),
		toolStreaming:    capabilityFalse(),
		reasoning:        capabilityFalse(),
		safetyModes:      capabilityFalse(),
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelTinyAyaGlobal: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityUnknown(),
		toolStreaming:    capabilityUnknown(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelTinyAyaEarth: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityUnknown(),
		toolStreaming:    capabilityUnknown(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelTinyAyaFire: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityUnknown(),
		toolStreaming:    capabilityUnknown(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
	ModelTinyAyaWater: newLanguageModelCapabilities(languageModelRow{
		image:            capabilityFalse(),
		objectGeneration: capabilityFalse(),
		toolUsage:        capabilityUnknown(),
		toolStreaming:    capabilityUnknown(),
		reasoning:        capabilityFalse(),
		safetyModes:      withoutSafetyModeOff,
		citations:        capabilityTrue(),
		strictTools:      capabilityFalse(),
		logprobs:         capabilityTrue(),
	}, capabilityTrue()),
}

func newEmbeddingModelCapabilities(defaultDim int, dims []int, types []string, images CapabilitySupport) EmbeddingModelCapabilities {
	return EmbeddingModelCapabilities{
		DefaultDimensions:     defaultDim,
		CustomDimensions:      len(dims) > 1,
		Dimensions:            dims,
		EmbeddingTypes:        types,
		ImageInput:            images,
		MaxEmbeddingsPerCall:  defaultMaxEmbeddingsPerCall,
		SupportsParallelCalls: defaultSupportsParallelCalls,
	}
}

var embeddingModelCatalog = map[string]EmbeddingModelCapabilities{
	ModelEmbedV50Pro: newEmbeddingModelCapabilities(
		2048, []int{256, 512, 768, 1024, 1536, 2048}, allEmbeddingTypes, capabilityTrue(),
	),
	ModelEmbedV50Fast: newEmbeddingModelCapabilities(
		2048, []int{256, 512, 768, 1024, 1536, 2048}, allEmbeddingTypes, capabilityTrue(),
	),
	ModelEmbedV40: newEmbeddingModelCapabilities(
		1536, []int{256, 512, 1024, 1536}, allEmbeddingTypes, capabilityTrue(),
	),
	ModelEmbedEnglishV30: newEmbeddingModelCapabilities(
		1024, []int{1024}, allEmbeddingTypes, singleImageWithoutText,
	),
	ModelEmbedMultilingualV30: newEmbeddingModelCapabilities(
		1024, []int{1024}, allEmbeddingTypes, singleImageWithoutText,
	),
	ModelEmbedEnglishLightV30: newEmbeddingModelCapabilities(
		384, []int{384}, allEmbeddingTypes, singleImageWithoutText,
	),
	ModelEmbedMultilingualLightV30: newEmbeddingModelCapabilities(
		384, []int{384}, allEmbeddingTypes, singleImageWithoutText,
	),
}

func newRerankingModelCapabilities(relevantSpans CapabilitySupport, declared bool) RerankingModelCapabilities {
	support := capabilityUnknown()
	objectDocs := capabilityUnknown()
	if declared {
		support = capabilityTrue()
		objectDocs = objectDocumentsCondition
	}
	return RerankingModelCapabilities{
		TextDocuments:   support,
		ObjectDocuments: objectDocs,
		TopN:            support,
		RelevantSpans:   relevantSpans,
	}
}

var rerankingModelCatalog = map[string]RerankingModelCapabilities{
	ModelRerankV50Pro:          newRerankingModelCapabilities(capabilityTrue(), true),
	ModelRerankV50Fast:         newRerankingModelCapabilities(capabilityTrue(), true),
	ModelRerankV40Pro:          newRerankingModelCapabilities(capabilityFalse(), true),
	ModelRerankV40Fast:         newRerankingModelCapabilities(capabilityFalse(), true),
	ModelRerankV35:             newRerankingModelCapabilities(capabilityFalse(), true),
	ModelRerankEnglishV30:      newRerankingModelCapabilities(capabilityFalse(), true),
	ModelRerankMultilingualV30: newRerankingModelCapabilities(capabilityFalse(), true),
}

type transcriptionCatalogEntry struct {
	capabilities TranscriptionModelCapabilities
	config       transcriptionConfig
}

func newTranscriptionCatalogEntry(languageDetection, verboseJson, cleanTranscripts, support CapabilitySupport) transcriptionCatalogEntry {
	lang := verboseJson
	if verboseJson.State == CapabilityTrue {
		lang = transcriptionLangCond
	}
	cfg := transcriptionConfig{
		WordTimestamps: verboseJson,
	}
	if languageDetection.State != CapabilityFalse {
		cfg.DefaultLanguage = "auto"
	}
	if verboseJson.State == CapabilityTrue {
		cfg.DefaultResponseFormat = "verbose_json"
	}
	return transcriptionCatalogEntry{
		capabilities: TranscriptionModelCapabilities{
			Transcription:     support,
			Streaming:         capabilityFalse(),
			Duration:          verboseJson,
			Segments:          capabilityFalse(),
			Language:          lang,
			LanguageDetection: languageDetection,
			WordTimestamps:    verboseJson,
			CleanTranscripts:  cleanTranscripts,
		},
		config: cfg,
	}
}

var unlistedTranscriptionEntry = newTranscriptionCatalogEntry(
	capabilityUnknown(), capabilityUnknown(), capabilityUnknown(), capabilityUnknown(),
)

var transcriptionModelCatalog = map[string]transcriptionCatalogEntry{
	ModelCohereTranscribe20: newTranscriptionCatalogEntry(
		capabilityTrue(), capabilityTrue(), capabilityTrue(), capabilityTrue(),
	),
	ModelCohereTranscribe20Nano: newTranscriptionCatalogEntry(
		capabilityTrue(), capabilityTrue(), capabilityTrue(), capabilityTrue(),
	),
	ModelCohereTranscribe032026: newTranscriptionCatalogEntry(
		capabilityFalse(), capabilityFalse(), capabilityFalse(), capabilityTrue(),
	),
	ModelCohereTranscribeArabic072026: newTranscriptionCatalogEntry(
		capabilityFalse(), capabilityFalse(), capabilityFalse(), capabilityTrue(),
	),
}

// ModelCapabilitiesForID returns catalog capability metadata for any Cohere model ID.
// For unlisted model IDs, Known is false and all modality pointers are nil.
func ModelCapabilitiesForID(modelID string) ModelCapabilities {
	out := ModelCapabilities{
		Provider: "cohere",
		ModelID:  modelID,
	}
	if c, ok := languageModelCatalog[modelID]; ok {
		cp := c
		out.Known = true
		out.Language = &cp
		return out
	}
	if c, ok := embeddingModelCatalog[modelID]; ok {
		cp := c
		cp.Dimensions = slices.Clone(c.Dimensions)
		cp.EmbeddingTypes = slices.Clone(c.EmbeddingTypes)
		out.Known = true
		out.Embedding = &cp
		return out
	}
	if c, ok := rerankingModelCatalog[modelID]; ok {
		cp := c
		out.Known = true
		out.Reranking = &cp
		return out
	}
	if e, ok := transcriptionModelCatalog[modelID]; ok {
		cp := e.capabilities
		out.Known = true
		out.Transcription = &cp
		return out
	}
	return out
}

func languageModelCapabilities(modelID string) LanguageModelCapabilities {
	if c, ok := languageModelCatalog[modelID]; ok {
		return c
	}
	return unlistedLanguageModelCaps
}

func embeddingModelDefaults(modelID string) embeddingDefaults {
	d := embeddingDefaults{
		MaxEmbeddingsPerCall:  defaultMaxEmbeddingsPerCall,
		DefaultEmbeddingType:  defaultEmbeddingType,
		DefaultInputType:      defaultEmbeddingInputType,
		SupportsParallelCalls: defaultSupportsParallelCalls,
	}
	if c, ok := embeddingModelCatalog[modelID]; ok {
		d.DefaultDimensions = c.DefaultDimensions
		d.MaxEmbeddingsPerCall = c.MaxEmbeddingsPerCall
		d.SupportsParallelCalls = c.SupportsParallelCalls
	}
	return d
}

func transcriptionModelConfig(modelID string) transcriptionConfig {
	if e, ok := transcriptionModelCatalog[modelID]; ok {
		return e.config
	}
	return unlistedTranscriptionEntry.config
}
