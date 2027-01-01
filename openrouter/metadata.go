package openrouter

type DataCollection string
type Quantization string
type ProviderSort string

const (
	DataCollectionAllow DataCollection = "allow"
	DataCollectionDeny  DataCollection = "deny"

	QuantizationInt4    Quantization = "int4"
	QuantizationInt8    Quantization = "int8"
	QuantizationFP4     Quantization = "fp4"
	QuantizationFP6     Quantization = "fp6"
	QuantizationFP8     Quantization = "fp8"
	QuantizationFP16    Quantization = "fp16"
	QuantizationBF16    Quantization = "bf16"
	QuantizationFP32    Quantization = "fp32"
	QuantizationUnknown Quantization = "unknown"

	ProviderSortPrice      ProviderSort = "price"
	ProviderSortThroughput ProviderSort = "throughput"
	ProviderSortLatency    ProviderSort = "latency"
)

type ProviderRouting struct {
	Order             []string       `json:"order,omitempty"`
	AllowFallbacks    *bool          `json:"allow_fallbacks,omitempty"`
	RequireParameters *bool          `json:"require_parameters,omitempty"`
	DataCollection    DataCollection `json:"data_collection,omitempty"`
	Only              []string       `json:"only,omitempty"`
	Ignore            []string       `json:"ignore,omitempty"`
	Quantizations     []Quantization `json:"quantizations,omitempty"`
	Sort              ProviderSort   `json:"sort,omitempty"`
	MaxPrice          *MaxPrice      `json:"max_price,omitempty"`
	ZDR               *bool          `json:"zdr,omitempty"`
}

type EmbeddingProviderRouting struct {
	Order             []string       `json:"order,omitempty"`
	AllowFallbacks    *bool          `json:"allow_fallbacks,omitempty"`
	RequireParameters *bool          `json:"require_parameters,omitempty"`
	DataCollection    DataCollection `json:"data_collection,omitempty"`
	Only              []string       `json:"only,omitempty"`
	Ignore            []string       `json:"ignore,omitempty"`
	Sort              ProviderSort   `json:"sort,omitempty"`
	MaxPrice          *MaxPrice      `json:"max_price,omitempty"`
}

type ImageProviderRouting = EmbeddingProviderRouting

// PercentileCutoffs specifies per-percentile latency or throughput cutoffs
// for OpenRouter provider routing preferences.
type PercentileCutoffs struct {
	P50 *float64 `json:"p50,omitempty"`
	P75 *float64 `json:"p75,omitempty"`
	P90 *float64 `json:"p90,omitempty"`
	P99 *float64 `json:"p99,omitempty"`
}

// ProviderSortOptions specifies structured provider sorting with optional
// endpoint partitioning ("model" or "none").
type ProviderSortOptions struct {
	By        ProviderSort `json:"by,omitempty"`
	Partition string       `json:"partition,omitempty"`
}

// DecisionProviderRouting configures OpenRouter provider routing preferences
// for Decisions API and reranking requests.
type DecisionProviderRouting struct {
	Order                  []string       `json:"order,omitempty"`
	AllowFallbacks         *bool          `json:"allow_fallbacks,omitempty"`
	RequireParameters      *bool          `json:"require_parameters,omitempty"`
	DataCollection         DataCollection `json:"data_collection,omitempty"`
	ZDR                    *bool          `json:"zdr,omitempty"`
	EnforceDistillableText *bool          `json:"enforce_distillable_text,omitempty"`
	Only                   []string       `json:"only,omitempty"`
	Ignore                 []string       `json:"ignore,omitempty"`
	Quantizations          []Quantization `json:"quantizations,omitempty"`
	// Sort may be a ProviderSort string or *ProviderSortOptions / ProviderSortOptions.
	Sort     any       `json:"sort,omitempty"`
	MaxPrice *MaxPrice `json:"max_price,omitempty"`
	// PreferredMaxLatency may be a number (applying to p50) or *PercentileCutoffs / PercentileCutoffs.
	PreferredMaxLatency any `json:"preferred_max_latency,omitempty"`
	// PreferredMinThroughput may be a number (applying to p50) or *PercentileCutoffs / PercentileCutoffs.
	PreferredMinThroughput any `json:"preferred_min_throughput,omitempty"`
}

// RerankingPercentileCutoffs is an alias for PercentileCutoffs.
type RerankingPercentileCutoffs = PercentileCutoffs

// RerankingProviderSortOptions is an alias for ProviderSortOptions.
type RerankingProviderSortOptions = ProviderSortOptions

// RerankingProviderRouting is an alias for DecisionProviderRouting.
type RerankingProviderRouting = DecisionProviderRouting

type MaxPrice struct {
	Prompt     any `json:"prompt,omitempty"`
	Completion any `json:"completion,omitempty"`
	Image      any `json:"image,omitempty"`
	Audio      any `json:"audio,omitempty"`
	Request    any `json:"request,omitempty"`
}

type ReasoningDetail struct {
	Type      string `json:"type"`
	Summary   string `json:"summary,omitempty"`
	Data      string `json:"data,omitempty"`
	Text      string `json:"text,omitempty"`
	Signature string `json:"signature,omitempty"`
	ID        string `json:"id,omitempty"`
	Format    string `json:"format,omitempty"`
	Index     *int   `json:"index,omitempty"`
}

type FileAnnotation struct {
	Type     string `json:"type,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	Filename string `json:"filename,omitempty"`
}

type OpenRouterUsageAccounting struct {
	PromptTokens          int     `json:"promptTokens,omitempty"`
	CachedTokens          int     `json:"cachedTokens,omitempty"`
	CacheWriteTokens      int     `json:"cacheWriteTokens,omitempty"`
	CompletionTokens      int     `json:"completionTokens,omitempty"`
	ReasoningTokens       int     `json:"reasoningTokens,omitempty"`
	TotalTokens           int     `json:"totalTokens,omitempty"`
	Cost                  float64 `json:"cost,omitempty"`
	UpstreamInferenceCost float64 `json:"upstreamInferenceCost,omitempty"`
	IsByok                *bool   `json:"isByok,omitempty"`
	Raw                   any     `json:"raw,omitempty"`
}
