package openrouter

import (
	"cmp"
	"context"
	"encoding/json"
	"time"
)

type embeddingModel struct {
	provider *openRouterProvider
	modelID  string
	options  EmbeddingOptions
}

func (m *embeddingModel) ModelID() string             { return m.modelID }
func (m *embeddingModel) Provider() string            { return "openrouter.embedding" }
func (m *embeddingModel) MaxEmbeddingsPerCall() int   { return defaultMaxEmbeddings }
func (m *embeddingModel) SupportsParallelCalls() bool { return true }

func (m *embeddingModel) DoEmbed(ctx context.Context, opts EmbedOptions) (*EmbedResult, error) {
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}
	body := map[string]any{"model": m.modelID, "input": opts.Values}
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	mergeBody(body, m.provider.extraBody)
	mergeBody(body, m.options.ExtraBody)
	// Call-level `dimensions` overrides configured extraBody values; a defined
	// `providerOptions.openrouter.dimensions` overrides both.
	if opts.Dimensions != nil {
		body["dimensions"] = *opts.Dimensions
	}
	mergeOpenRouterOptionsExcluding(body, opts.ProviderOptions, "model", "input", "provider")
	if opts.Dimensions != nil {
		if v, ok := body["dimensions"]; !ok || isNullRuntimeValue(v) {
			body["dimensions"] = *opts.Dimensions
		}
	}
	applyMergedProviderRouting(
		body,
		[]any{
			m.options.Provider,
			mapValue(m.provider.extraBody, "provider"),
			mapValue(m.options.ExtraBody, "provider"),
		},
		opts.ProviderOptions,
	)

	var resp embeddingResponse
	raw, h, err := m.provider.postJSON(ctx, "/embeddings", body, opts.Headers, &resp)
	if err != nil {
		return nil, err
	}
	embs := make([][]float64, len(resp.Data))
	for i, item := range resp.Data {
		idx := i
		if item.Index != nil {
			idx = *item.Index
		}
		if idx >= 0 && idx < len(embs) {
			embs[idx] = item.Embedding
		}
	}
	rb, _ := json.Marshal(body)
	usage := EmbeddingUsage{}
	if resp.Usage != nil {
		usage.Tokens = resp.Usage.PromptTokens
	}
	usageMeta := resp.Usage
	if usageMeta == nil {
		usageMeta = &apiUsage{}
	}
	return &EmbedResult{
		Embeddings:       embs,
		Usage:            usage,
		ProviderMetadata: providerMetadata(resp.Provider, usageMeta, nil, nil),
		Request:          RequestMetadata{Body: rb},
		Response: ResponseMetadata{
			ID:        resp.ID,
			ModelID:   cmp.Or(resp.Model, m.modelID),
			Headers:   h,
			RawBody:   raw,
			Timestamp: time.Now(),
		},
	}, nil
}

type embeddingResponse struct {
	ID   string `json:"id"`
	Data []struct {
		Embedding []float64 `json:"embedding"`
		Index     *int      `json:"index"`
	} `json:"data"`
	Model    string    `json:"model"`
	Provider string    `json:"provider"`
	Usage    *apiUsage `json:"usage"`
}
