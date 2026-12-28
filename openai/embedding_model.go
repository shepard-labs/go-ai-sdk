package openai

import (
	"context"
	"encoding/json"
)

// openaiEmbeddingModel implements EmbeddingModel.
type openaiEmbeddingModel struct {
	provider *openaiProvider
	modelID  string
}

func newEmbeddingModel(p *openaiProvider, modelID string) EmbeddingModel {
	return &openaiEmbeddingModel{provider: p, modelID: modelID}
}

func (m *openaiEmbeddingModel) ModelID() string  { return m.modelID }
func (m *openaiEmbeddingModel) Provider() string { return "openai.embedding" }
func (m *openaiEmbeddingModel) MaxEmbeddingsPerCall() int {
	// text-embedding-3-* supports up to 2048; older ada-002 is 2048 too.
	return maxEmbeddingsPerCall
}
func (m *openaiEmbeddingModel) SupportsParallelCalls() bool { return true }

// embeddingByteBudgetPerCall caps the total UTF-8 bytes sent in a single
// embeddings request. Inputs that exceed the budget are split into
// sequential calls; a single input larger than the budget still goes out
// alone in its own call (inputs are never split mid-string).
const embeddingByteBudgetPerCall = 300000

// maxEmbeddingsPerCall caps the number of input values sent in a single
// embeddings request (mirrors MaxEmbeddingsPerCall).
const maxEmbeddingsPerCall = 2048

func (m *openaiEmbeddingModel) DoEmbed(ctx context.Context, opts EmbedOptions) (*EmbedResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	chunks := chunkEmbedInputs(opts.Values, embeddingByteBudgetPerCall)
	var embeddings [][]float64
	var warnings []Warning
	totalTokens := 0
	hasUsage := false
	var lastBody, lastEncoded []byte
	for _, chunk := range chunks {
		sub := opts
		sub.Values = chunk
		body := m.buildEmbedRequest(sub)
		encoded, err := jsonMarshal(body)
		if err != nil {
			return nil, err
		}
		resp, err := m.provider.executeJSON(ctx, endpointEmbeddings, encoded, opts.Headers)
		if err != nil {
			return nil, err
		}
		parsed, err := m.parseEmbedResponse(resp.Body, encoded)
		if err != nil {
			return nil, err
		}
		embeddings = append(embeddings, parsed.Embeddings...)
		warnings = append(warnings, parsed.Warnings...)
		if parsed.Usage != nil {
			totalTokens += parsed.Usage.Tokens
			hasUsage = true
		}
		lastBody, lastEncoded = resp.Body, encoded
	}
	result := &EmbedResult{
		Embeddings: embeddings,
		Warnings:   warnings,
		// Request/Response hold the last chunk's bodies only: the shapes
		// carry a single body, so earlier chunks' metadata is not retained.
		Request:  RequestMetadata{Body: lastEncoded},
		Response: ResponseMetadata{Body: lastBody, ModelID: m.modelID},
	}
	if hasUsage {
		result.Usage = &EmbeddingUsage{Tokens: totalTokens}
	}
	return result, nil
}

// chunkEmbedInputs splits values into consecutive groups whose total byte
// length stays within budget and whose size stays within
// maxEmbeddingsPerCall. Order is preserved; a single oversized value
// occupies its own chunk. Empty input yields no chunks (the caller is a
// no-op and makes no request).
func chunkEmbedInputs(values []string, budget int) [][]string {
	var chunks [][]string
	var cur []string
	curBytes := 0
	for _, v := range values {
		if len(cur) > 0 && (curBytes+len(v) > budget || len(cur) >= maxEmbeddingsPerCall) {
			chunks = append(chunks, cur)
			cur = nil
			curBytes = 0
		}
		cur = append(cur, v)
		curBytes += len(v)
	}
	if len(cur) > 0 {
		chunks = append(chunks, cur)
	}
	return chunks
}

func (m *openaiEmbeddingModel) buildEmbedRequest(opts EmbedOptions) map[string]any {
	body := map[string]any{
		"model":           m.modelID,
		"input":           opts.Values,
		"encoding_format": "float",
	}
	if opts.Dimensions != nil {
		body["dimensions"] = *opts.Dimensions
	}
	if v, ok := opts.ProviderOptions["openai"]; ok {
		if dims, ok := v["dimensions"].(float64); ok {
			body["dimensions"] = int(dims)
		} else if dims, ok := v["dimensions"].(int); ok {
			body["dimensions"] = dims
		}
		if user, ok := v["user"].(string); ok {
			body["user"] = user
		}
	}
	return body
}

func (m *openaiEmbeddingModel) parseEmbedResponse(body, requestBody []byte) (*EmbedResult, error) {
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse: " + err.Error()}
	}
	result := &EmbedResult{
		Request:  RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{Body: body, ModelID: m.modelID},
	}
	if data, ok := raw["data"].([]any); ok {
		embeddings := make([][]float64, 0, len(data))
		for _, item := range data {
			obj, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if arr, ok := obj["embedding"].([]any); ok {
				emb := make([]float64, 0, len(arr))
				for _, v := range arr {
					if f, ok := v.(float64); ok {
						emb = append(emb, f)
					}
				}
				embeddings = append(embeddings, emb)
			} else if _, ok := obj["embedding"].(string); ok {
				result.Warnings = append(result.Warnings, Warning{Type: "other", Message: "base64 encoding not yet supported; skipping"})
			}
		}
		result.Embeddings = embeddings
	}
	if usage, ok := raw["usage"].(map[string]any); ok {
		if t, ok := usage["prompt_tokens"].(float64); ok {
			result.Usage = &EmbeddingUsage{Tokens: int(t)}
		}
	}
	return result, nil
}
