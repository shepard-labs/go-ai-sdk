package cohere

import (
	"context"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"
)

const (
	defaultBaseURL                    = "https://api.cohere.com/v2"
	userAgent                         = "ai-sdk-cohere/" + Version
	defaultMaxResponseBodyBytes int64 = 32 << 20
	defaultMaxErrorBodyBytes    int64 = 1 << 20
)

type Fetcher interface {
	Do(req *http.Request) (*http.Response, error)
}
type IDGenerator func() string
type RetryOptions struct {
	MaxRetries          int
	BaseDelay, MaxDelay time.Duration
	Jitter              bool
}
type Logger interface {
	Debug(string, ...any)
	Info(string, ...any)
	Warn(string, ...any)
	Error(string, ...any)
}

type ProviderSettings struct {
	BaseURL               string
	APIKey                string
	Headers               http.Header
	Fetch                 Fetcher
	GenerateID            IDGenerator
	Logger                Logger
	Retry                 *RetryOptions
	MaxResponseBodyBytes  int64
	MaxErrorResponseBytes int64
	// APIKeyResolver, when set, is called before each request to resolve
	// the API key (supporting async credential lookup and key rotation),
	// overriding the static APIKey header. An explicit Authorization
	// header in Headers or per-request still wins over the resolved key.
	APIKeyResolver func(ctx context.Context) (string, error)
}

var Cohere Provider = CreateCohere(ProviderSettings{})

type cohereProvider struct {
	baseURL, apiKey                             string
	headers                                     http.Header
	fetch                                       Fetcher
	generateID                                  IDGenerator
	logger                                      Logger
	retry                                       RetryOptions
	maxResponseBodyBytes, maxErrorResponseBytes int64
	apiKeyResolver                              func(ctx context.Context) (string, error)
	explicitAuthHeader                          bool
	err                                         error
}

var _ Provider = (*cohereProvider)(nil)

func CreateCohere(settings ProviderSettings) Provider {
	base := strings.TrimRight(settings.BaseURL, "/")
	if base == "" {
		base = defaultBaseURL
	}
	key := settings.APIKey
	if key == "" {
		key = os.Getenv("COHERE_API_KEY")
	}
	headers := http.Header{}
	if key != "" {
		headers.Set("Authorization", "Bearer "+key)
	}
	headers.Set("User-Agent", userAgent)
	explicitAuthHeader := false
	for k, values := range settings.Headers {
		if len(values) == 0 {
			continue
		}
		if strings.EqualFold(k, "Authorization") {
			hasNonBlank := false
			for _, v := range values {
				if strings.TrimSpace(v) != "" {
					hasNonBlank = true
					break
				}
			}
			if !hasNonBlank {
				continue
			}
			explicitAuthHeader = true
		}
		headers.Del(k)
		for _, v := range values {
			headers.Add(k, v)
		}
	}
	p := &cohereProvider{
		baseURL:               base,
		apiKey:                key,
		headers:               headers,
		fetch:                 settings.Fetch,
		generateID:            settings.GenerateID,
		logger:                settings.Logger,
		retry:                 defaultRetryOptions(settings.Retry),
		maxResponseBodyBytes:  maxPositiveOrDefault(settings.MaxResponseBodyBytes, defaultMaxResponseBodyBytes),
		maxErrorResponseBytes: maxPositiveOrDefault(settings.MaxErrorResponseBytes, defaultMaxErrorBodyBytes),
		apiKeyResolver:        settings.APIKeyResolver,
		explicitAuthHeader:    explicitAuthHeader,
	}
	if p.logger == nil {
		p.logger = noopLogger{}
	}
	if p.fetch == nil {
		p.fetch = defaultHTTPClient()
	}
	if key == "" && settings.APIKeyResolver == nil && !explicitAuthHeader {
		p.err = ErrMissingAPIKey
	}
	return p
}

func (p *cohereProvider) Model(modelID string) LanguageModel { return p.LanguageModel(modelID) }
func (p *cohereProvider) LanguageModel(modelID string) LanguageModel {
	return &cohereChatLanguageModel{provider: p, modelID: modelID}
}
func (p *cohereProvider) EmbeddingModel(modelID string) EmbeddingModel {
	return &cohereEmbeddingModel{provider: p, modelID: modelID}
}
func (p *cohereProvider) Embedding(modelID string) EmbeddingModel { return p.EmbeddingModel(modelID) }
func (p *cohereProvider) TextEmbeddingModel(modelID string) EmbeddingModel {
	return p.EmbeddingModel(modelID)
}
func (p *cohereProvider) TextEmbedding(modelID string) EmbeddingModel {
	return p.EmbeddingModel(modelID)
}
func (p *cohereProvider) RerankingModel(modelID string) RerankingModel {
	return &cohereRerankingModel{provider: p, modelID: modelID}
}
func (p *cohereProvider) Reranking(modelID string) RerankingModel { return p.RerankingModel(modelID) }
func (p *cohereProvider) TranscriptionModel(modelID string) TranscriptionModel {
	return &cohereTranscriptionModel{provider: p, modelID: modelID}
}
func (p *cohereProvider) Transcription(modelID string) TranscriptionModel {
	return p.TranscriptionModel(modelID)
}
func (p *cohereProvider) Name() string { return "cohere" }
func (p *cohereProvider) Err() error   { return p.err }

type cohereChatLanguageModel struct {
	provider *cohereProvider
	modelID  string
}

func (m *cohereChatLanguageModel) ModelID() string  { return m.modelID }
func (m *cohereChatLanguageModel) Provider() string { return "cohere.chat" }
func (m *cohereChatLanguageModel) SupportURLs() map[string][]*regexp.Regexp {
	return map[string][]*regexp.Regexp{"image/*": {regexp.MustCompile(`^https?://.*$`)}}
}

type cohereEmbeddingModel struct {
	provider *cohereProvider
	modelID  string
}

func (m *cohereEmbeddingModel) ModelID() string  { return m.modelID }
func (m *cohereEmbeddingModel) Provider() string { return "cohere.textEmbedding" }
func (m *cohereEmbeddingModel) MaxEmbeddingsPerCall() int {
	return embeddingModelDefaults(m.modelID).MaxEmbeddingsPerCall
}
func (m *cohereEmbeddingModel) SupportsParallelCalls() bool {
	return embeddingModelDefaults(m.modelID).SupportsParallelCalls
}

type cohereRerankingModel struct {
	provider *cohereProvider
	modelID  string
}

func (m *cohereRerankingModel) ModelID() string  { return m.modelID }
func (m *cohereRerankingModel) Provider() string { return "cohere.reranking" }

type cohereTranscriptionModel struct {
	provider *cohereProvider
	modelID  string
}

func (m *cohereTranscriptionModel) ModelID() string  { return m.modelID }
func (m *cohereTranscriptionModel) Provider() string { return "cohere.transcription" }

func defaultRetryOptions(opts *RetryOptions) RetryOptions {
	r := RetryOptions{MaxRetries: 2, BaseDelay: 200 * time.Millisecond, MaxDelay: 2 * time.Second, Jitter: true}
	if opts == nil {
		return r
	}
	r.MaxRetries = opts.MaxRetries
	if opts.BaseDelay > 0 {
		r.BaseDelay = opts.BaseDelay
	}
	if opts.MaxDelay > 0 {
		r.MaxDelay = opts.MaxDelay
	}
	r.Jitter = opts.Jitter
	if opts.MaxRetries < 0 {
		r.MaxRetries = 0
	}
	if r.MaxDelay < r.BaseDelay {
		r.MaxDelay = r.BaseDelay
	}
	return r
}
func defaultHTTPClient() *http.Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.MaxIdleConns = 100
	tr.MaxIdleConnsPerHost = 20
	tr.IdleConnTimeout = 90 * time.Second
	tr.TLSHandshakeTimeout = 10 * time.Second
	tr.ExpectContinueTimeout = time.Second
	tr.ResponseHeaderTimeout = 2 * time.Minute
	return &http.Client{Transport: tr}
}

type noopLogger struct{}

func (noopLogger) Debug(string, ...any) {}
func (noopLogger) Info(string, ...any)  {}
func (noopLogger) Warn(string, ...any)  {}
func (noopLogger) Error(string, ...any) {}
func maxPositiveOrDefault(v, fallback int64) int64 {
	if v > 0 {
		return v
	}
	return fallback
}
