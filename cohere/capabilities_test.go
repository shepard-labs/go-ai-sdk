package cohere

import (
	"reflect"
	"testing"
)

func TestModelCapabilitiesForIDLanguageModels(t *testing.T) {
	allLanguage := []string{
		ModelCommandAPlus052026,
		ModelCommandA032025,
		ModelCommandAReasoning082025,
		ModelCommandAVision072025,
		ModelCommandATranslate082025,
		ModelCommandR7B122024,
		ModelCommandR7BArabic022025,
		ModelCommandRPlus082024,
		ModelCommandR082024,
		ModelCommandNightly,
		ModelNorthMiniCode10,
		ModelNorthSmallTranslate10,
		ModelC4AIAyaExpanse32B,
		ModelC4AIAyaVision32B,
		ModelTinyAyaGlobal,
		ModelTinyAyaEarth,
		ModelTinyAyaFire,
		ModelTinyAyaWater,
	}
	for _, id := range allLanguage {
		caps := ModelCapabilitiesForID(id)
		if !caps.Known || caps.Provider != "cohere" || caps.ModelID != id {
			t.Fatalf("%s: unexpected metadata %#v", id, caps)
		}
		if caps.Language == nil || caps.Embedding != nil || caps.Reranking != nil || caps.Transcription != nil {
			t.Fatalf("%s: expected only Language capabilities", id)
		}
		if caps.Language.MaxReasoningBudget != 32768 || caps.Language.DefaultThinkingType != "enabled" || caps.Language.ReasoningMaxOutputTokens != 32768 {
			t.Fatalf("%s: unexpected reasoning defaults %#v", id, caps.Language)
		}
		if !caps.Language.Audio.IsUnsupported() {
			t.Fatalf("%s: expected audio unsupported", id)
		}
		if !caps.Language.Priority.IsSupported() {
			t.Fatalf("%s: expected priority supported", id)
		}
	}

	// Spot-check key capability distinctions from upstream catalog.
	plus := ModelCapabilitiesForID(ModelCommandAPlus052026).Language
	if !plus.Image.IsSupported() || !plus.Reasoning.IsSupported() || !plus.Logprobs.IsSupported() || plus.SafetyModes.State != CapabilityTrue {
		t.Fatalf("command-a-plus-05-2026 unexpected caps: %#v", plus)
	}

	cmdA := ModelCapabilitiesForID(ModelCommandA032025).Language
	if !cmdA.Reasoning.IsUnsupported() || !cmdA.Image.IsUnsupported() || !cmdA.Logprobs.IsUnsupported() || cmdA.SafetyModes.State != CapabilityConditional || cmdA.SafetyModes.Condition != "'OFF' is not supported." {
		t.Fatalf("command-a-03-2025 unexpected caps: %#v", cmdA)
	}

	reasoning := ModelCapabilitiesForID(ModelCommandAReasoning082025).Language
	if reasoning.Reasoning.State != CapabilityTrue || !reasoning.Logprobs.IsUnsupported() {
		t.Fatalf("command-a-reasoning-08-2025 unexpected caps: %#v", reasoning)
	}

	vision := ModelCapabilitiesForID(ModelCommandAVision072025).Language
	if vision.Image.State != CapabilityTrue || !vision.ToolUsage.IsUnsupported() || !vision.ToolStreaming.IsUnsupported() || !vision.StrictTools.IsUnsupported() || vision.Logprobs.State != CapabilityTrue {
		t.Fatalf("command-a-vision-07-2025 unexpected caps: %#v", vision)
	}

	northCode := ModelCapabilitiesForID(ModelNorthMiniCode10).Language
	if northCode.Reasoning.State != CapabilityTrue || !northCode.ObjectGeneration.IsUnsupported() || !northCode.Citations.IsUnsupported() || northCode.ToolStreaming.State != CapabilityTrue {
		t.Fatalf("north-mini-code-1.0 unexpected caps: %#v", northCode)
	}

	ayaExpanse := ModelCapabilitiesForID(ModelC4AIAyaExpanse32B).Language
	if !ayaExpanse.SafetyModes.IsUnsupported() || !ayaExpanse.Citations.IsUnsupported() || !ayaExpanse.Logprobs.IsUnsupported() {
		t.Fatalf("c4ai-aya-expanse-32b unexpected caps: %#v", ayaExpanse)
	}

	tinyAya := ModelCapabilitiesForID(ModelTinyAyaGlobal).Language
	if !tinyAya.ToolUsage.IsUnknown() || !tinyAya.ToolStreaming.IsUnknown() || tinyAya.Citations.State != CapabilityTrue {
		t.Fatalf("tiny-aya-global unexpected caps: %#v", tinyAya)
	}
}

func TestModelCapabilitiesForIDEmbeddingModels(t *testing.T) {
	v5 := ModelCapabilitiesForID(ModelEmbedV50Pro)
	if !v5.Known || v5.Embedding == nil {
		t.Fatalf("embed-v5.0-pro missing embedding caps")
	}
	if v5.Embedding.DefaultDimensions != 2048 || !v5.Embedding.CustomDimensions || !reflect.DeepEqual(v5.Embedding.Dimensions, []int{256, 512, 768, 1024, 1536, 2048}) || v5.Embedding.ImageInput.State != CapabilityTrue {
		t.Fatalf("embed-v5.0-pro unexpected caps: %#v", v5.Embedding)
	}
	// Mutating returned slices must not corrupt catalog state.
	v5.Embedding.Dimensions[0] = 9999
	v5.Embedding.EmbeddingTypes[0] = "mutated"
	v5Again := ModelCapabilitiesForID(ModelEmbedV50Pro)
	if v5Again.Embedding.Dimensions[0] != 256 || v5Again.Embedding.EmbeddingTypes[0] != "float" {
		t.Fatalf("catalog was mutated through returned slices: %#v", v5Again.Embedding)
	}

	v4 := ModelCapabilitiesForID(ModelEmbedV40).Embedding
	if v4.DefaultDimensions != 1536 || !v4.CustomDimensions || !reflect.DeepEqual(v4.Dimensions, []int{256, 512, 1024, 1536}) || v4.ImageInput.State != CapabilityTrue {
		t.Fatalf("embed-v4.0 unexpected caps: %#v", v4)
	}

	v3 := ModelCapabilitiesForID(ModelEmbedEnglishV30).Embedding
	if v3.DefaultDimensions != 1024 || v3.CustomDimensions || !reflect.DeepEqual(v3.Dimensions, []int{1024}) || v3.ImageInput.State != CapabilityConditional {
		t.Fatalf("embed-english-v3.0 unexpected caps: %#v", v3)
	}

	v3Light := ModelCapabilitiesForID(ModelEmbedMultilingualLightV30).Embedding
	if v3Light.DefaultDimensions != 384 || v3Light.CustomDimensions || !reflect.DeepEqual(v3Light.Dimensions, []int{384}) {
		t.Fatalf("embed-multilingual-light-v3.0 unexpected caps: %#v", v3Light)
	}

	// Verify embeddingModelDefaults for listed and unlisted models.
	cases := []struct {
		modelID string
		dim     int
	}{
		{ModelEmbedV50Pro, 2048},
		{ModelEmbedV50Fast, 2048},
		{ModelEmbedV40, 1536},
		{ModelEmbedEnglishV30, 1024},
		{ModelEmbedMultilingualV30, 1024},
		{ModelEmbedEnglishLightV30, 384},
		{ModelEmbedMultilingualLightV30, 384},
		{"custom-embed-model", 0},
	}
	p := CreateCohere(ProviderSettings{APIKey: "k"})
	for _, tc := range cases {
		d := embeddingModelDefaults(tc.modelID)
		if d.DefaultDimensions != tc.dim || d.MaxEmbeddingsPerCall != 96 || !d.SupportsParallelCalls || d.DefaultEmbeddingType != "float" || d.DefaultInputType != "search_query" {
			t.Fatalf("%s: unexpected defaults %#v", tc.modelID, d)
		}
		em := p.EmbeddingModel(tc.modelID)
		if em.MaxEmbeddingsPerCall() != 96 || !em.SupportsParallelCalls() {
			t.Fatalf("%s: unexpected model limits max=%d parallel=%v", tc.modelID, em.MaxEmbeddingsPerCall(), em.SupportsParallelCalls())
		}
	}
}

func TestModelCapabilitiesForIDRerankingModels(t *testing.T) {
	v5Pro := ModelCapabilitiesForID(ModelRerankV50Pro)
	if !v5Pro.Known || v5Pro.Reranking == nil || v5Pro.Reranking.RelevantSpans.State != CapabilityTrue || v5Pro.Reranking.ObjectDocuments.State != CapabilityConditional {
		t.Fatalf("rerank-v5.0-pro unexpected caps: %#v", v5Pro)
	}
	v5Fast := ModelCapabilitiesForID(ModelRerankV50Fast)
	if !v5Fast.Known || v5Fast.Reranking == nil || v5Fast.Reranking.RelevantSpans.State != CapabilityTrue {
		t.Fatalf("rerank-v5.0-fast expected relevantSpans true: %#v", v5Fast)
	}
	for _, id := range []string{ModelRerankV40Pro, ModelRerankV40Fast, ModelRerankV35, ModelRerankEnglishV30, ModelRerankMultilingualV30} {
		caps := ModelCapabilitiesForID(id)
		if !caps.Known || caps.Reranking == nil || caps.Reranking.RelevantSpans.State != CapabilityFalse || caps.Reranking.TextDocuments.State != CapabilityTrue {
			t.Fatalf("%s: unexpected reranking caps %#v", id, caps)
		}
	}
	unlisted := ModelCapabilitiesForID("custom-rerank")
	if unlisted.Known || unlisted.Reranking != nil {
		t.Fatalf("unlisted rerank expected unknown/nil caps: %#v", unlisted)
	}
}

func TestModelCapabilitiesForIDTranscriptionModels(t *testing.T) {
	for _, id := range []string{ModelCohereTranscribe20, ModelCohereTranscribe20Nano} {
		caps := ModelCapabilitiesForID(id)
		if !caps.Known || caps.Transcription == nil {
			t.Fatalf("%s: missing transcription caps", id)
		}
		tc := caps.Transcription
		if tc.LanguageDetection.State != CapabilityTrue || tc.WordTimestamps.State != CapabilityTrue || tc.CleanTranscripts.State != CapabilityTrue || tc.Duration.State != CapabilityTrue || tc.Language.State != CapabilityConditional || !tc.Segments.IsUnsupported() || !tc.Streaming.IsUnsupported() {
			t.Fatalf("%s: unexpected transcription caps %#v", id, tc)
		}
		cfg := transcriptionModelConfig(id)
		if cfg.DefaultLanguage != "auto" || cfg.DefaultResponseFormat != "verbose_json" || cfg.WordTimestamps.State != CapabilityTrue {
			t.Fatalf("%s: unexpected transcription config %#v", id, cfg)
		}
	}

	for _, id := range []string{ModelCohereTranscribe032026, ModelCohereTranscribeArabic072026} {
		caps := ModelCapabilitiesForID(id)
		if !caps.Known || caps.Transcription == nil {
			t.Fatalf("%s: missing transcription caps", id)
		}
		tc := caps.Transcription
		if !tc.LanguageDetection.IsUnsupported() || !tc.WordTimestamps.IsUnsupported() || !tc.CleanTranscripts.IsUnsupported() || !tc.Duration.IsUnsupported() || !tc.Language.IsUnsupported() {
			t.Fatalf("%s: unexpected transcription caps %#v", id, tc)
		}
		cfg := transcriptionModelConfig(id)
		if cfg.DefaultLanguage != "" || cfg.DefaultResponseFormat != "" || cfg.WordTimestamps.State != CapabilityFalse {
			t.Fatalf("%s: unexpected transcription config %#v", id, cfg)
		}
	}

	unlistedCfg := transcriptionModelConfig("custom-transcribe")
	if unlistedCfg.DefaultLanguage != "auto" || unlistedCfg.DefaultResponseFormat != "" || !unlistedCfg.WordTimestamps.IsUnknown() {
		t.Fatalf("unlisted transcription config unexpected: %#v", unlistedCfg)
	}
}

func TestModelCapabilitiesForIDUnlisted(t *testing.T) {
	caps := ModelCapabilitiesForID("custom-unknown-model")
	if caps.Known || caps.Provider != "cohere" || caps.ModelID != "custom-unknown-model" {
		t.Fatalf("unexpected unlisted metadata: %#v", caps)
	}
	if caps.Language != nil || caps.Embedding != nil || caps.Reranking != nil || caps.Transcription != nil {
		t.Fatalf("expected all modality pointers nil for unlisted model: %#v", caps)
	}

	lang := languageModelCapabilities("custom-unknown-model")
	if !lang.Reasoning.IsUnknown() || !lang.Image.IsUnknown() || !lang.ToolUsage.IsUnknown() || !lang.Priority.IsUnknown() || lang.MaxReasoningBudget != 32768 || lang.DefaultThinkingType != "enabled" {
		t.Fatalf("unexpected unlisted language caps: %#v", lang)
	}
}
