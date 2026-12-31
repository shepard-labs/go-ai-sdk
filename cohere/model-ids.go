package cohere

const (
	// Chat / Language models.
	ModelCommandAPlus052026      = "command-a-plus-05-2026"
	ModelCommandA032025          = "command-a-03-2025"
	ModelCommandAReasoning082025 = "command-a-reasoning-08-2025"
	ModelCommandAVision072025    = "command-a-vision-07-2025"
	ModelCommandATranslate082025 = "command-a-translate-08-2025"
	ModelCommandR7B122024        = "command-r7b-12-2024"
	ModelCommandR7BArabic022025  = "command-r7b-arabic-02-2025"
	ModelCommandRPlus082024      = "command-r-plus-08-2024"
	ModelCommandR082024          = "command-r-08-2024"
	ModelCommandNightly          = "command-nightly"
	ModelNorthMiniCode10         = "north-mini-code-1.0"
	ModelNorthSmallTranslate10   = "north-small-translate-1.0"
	ModelC4AIAyaExpanse32B       = "c4ai-aya-expanse-32b"
	ModelC4AIAyaVision32B        = "c4ai-aya-vision-32b"
	ModelTinyAyaGlobal           = "tiny-aya-global"
	ModelTinyAyaEarth            = "tiny-aya-earth"
	ModelTinyAyaFire             = "tiny-aya-fire"
	ModelTinyAyaWater            = "tiny-aya-water"

	// Deprecated: command-r-plus-04-2024 has been retired by Cohere. Use ModelCommandAPlus052026 or ModelCommandRPlus082024 instead.
	ModelCommandRPlus042024 = "command-r-plus-04-2024"
	// Deprecated: command-r-plus has been retired by Cohere. Use ModelCommandAPlus052026 or ModelCommandRPlus082024 instead.
	ModelCommandRPlus = "command-r-plus"
	// Deprecated: command-r-03-2024 has been retired by Cohere. Use ModelCommandR082024 or ModelCommandA032025 instead.
	ModelCommandR032024 = "command-r-03-2024"
	// Deprecated: command-r has been retired by Cohere. Use ModelCommandR082024 or ModelCommandA032025 instead.
	ModelCommandR = "command-r"
	// Deprecated: command has been retired by Cohere. Use ModelCommandA032025 instead.
	ModelCommand = "command"
	// Deprecated: command-light has been retired by Cohere. Use ModelCommandR7B122024 instead.
	ModelCommandLight = "command-light"
	// Deprecated: command-light-nightly has been retired by Cohere. Use ModelCommandNightly instead.
	ModelCommandLightNightly = "command-light-nightly"

	// Embedding models.
	ModelEmbedV50Pro               = "embed-v5.0-pro"
	ModelEmbedV50Fast              = "embed-v5.0-fast"
	ModelEmbedV40                  = "embed-v4.0"
	ModelEmbedEnglishV30           = "embed-english-v3.0"
	ModelEmbedMultilingualV30      = "embed-multilingual-v3.0"
	ModelEmbedEnglishLightV30      = "embed-english-light-v3.0"
	ModelEmbedMultilingualLightV30 = "embed-multilingual-light-v3.0"

	// Deprecated: embed-english-v2.0 has been retired by Cohere. Use ModelEmbedV50Pro or ModelEmbedEnglishV30 instead.
	ModelEmbedEnglishV20 = "embed-english-v2.0"
	// Deprecated: embed-english-light-v2.0 has been retired by Cohere. Use ModelEmbedV50Fast or ModelEmbedEnglishLightV30 instead.
	ModelEmbedEnglishLightV20 = "embed-english-light-v2.0"
	// Deprecated: embed-multilingual-v2.0 has been retired by Cohere. Use ModelEmbedV50Pro or ModelEmbedMultilingualV30 instead.
	ModelEmbedMultilingualV20 = "embed-multilingual-v2.0"

	// Reranking models.
	ModelRerankV50Pro          = "rerank-v5.0-pro"
	ModelRerankV50Fast         = "rerank-v5.0-fast"
	ModelRerankV40Pro          = "rerank-v4.0-pro"
	ModelRerankV40Fast         = "rerank-v4.0-fast"
	ModelRerankV35             = "rerank-v3.5"
	ModelRerankEnglishV30      = "rerank-english-v3.0"
	ModelRerankMultilingualV30 = "rerank-multilingual-v3.0"

	// Transcription models.
	ModelCohereTranscribe20           = "cohere-transcribe-2.0"
	ModelCohereTranscribe20Nano       = "cohere-transcribe-2.0-nano"
	ModelCohereTranscribe032026       = "cohere-transcribe-03-2026"
	ModelCohereTranscribeArabic072026 = "cohere-transcribe-arabic-07-2026"
)
