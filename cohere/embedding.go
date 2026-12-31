package cohere

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"slices"
)

type cohereEmbeddingInput struct {
	Content []any `json:"content"`
}

type cohereEmbeddingTextPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type cohereEmbeddingImageURL struct {
	URL string `json:"url"`
}

type cohereEmbeddingImageURLPart struct {
	Type     string                  `json:"type"`
	ImageURL cohereEmbeddingImageURL `json:"image_url"`
}

type cohereEmbeddingResponse struct {
	Embeddings map[string]json.RawMessage `json:"embeddings"`
	Meta       struct {
		BilledUnits struct {
			InputTokens *int `json:"input_tokens"`
			ImageTokens *int `json:"image_tokens"`
		} `json:"billed_units"`
	} `json:"meta"`
}

func (m *cohereEmbeddingModel) DoEmbed(ctx context.Context, opts EmbedOptions) (*EmbedResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	co, err := parseEmbeddingOptions(opts.ProviderOptions)
	if err != nil {
		return nil, err
	}
	defaults := embeddingModelDefaults(m.modelID)
	embeddingType := cmp.Or(co.EmbeddingType, defaults.DefaultEmbeddingType)
	inputType := cmp.Or(co.InputType, defaults.DefaultInputType)

	if co.HasContent && len(co.Content) != len(opts.Values) {
		return nil, InvalidArgumentError{
			Argument: "providerOptions",
			Message: fmt.Sprintf(
				"The number of providerOptions.cohere.content entries (%d) must match the number of values (%d).",
				len(co.Content),
				len(opts.Values),
			),
		}
	}

	maxPerCall := m.MaxEmbeddingsPerCall()
	if len(opts.Values) > maxPerCall {
		return nil, TooManyEmbeddingValuesForCallError{
			Provider:             m.Provider(),
			ModelID:              m.modelID,
			MaxEmbeddingsPerCall: maxPerCall,
			Values:               slices.Clone(opts.Values),
		}
	}

	bodyMap := map[string]any{
		"model":           m.modelID,
		"embedding_types": []string{embeddingType},
		"input_type":      inputType,
	}
	if !co.HasContent {
		texts := make([]string, len(opts.Values))
		copy(texts, opts.Values)
		bodyMap["texts"] = texts
	} else {
		bodyMap["inputs"] = buildEmbeddingInputs(opts.Values, co.Content)
	}
	if co.Truncate != "" {
		bodyMap["truncate"] = co.Truncate
	}
	if co.OutputDimension != nil {
		bodyMap["output_dimension"] = *co.OutputDimension
	} else if opts.Dimensions != nil {
		bodyMap["output_dimension"] = *opts.Dimensions
	}

	body, err := json.Marshal(bodyMap)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointEmbed, body, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}

	var decoded cohereEmbeddingResponse
	if err := json.Unmarshal(resp.Body, &decoded); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	embeddings, err := extractEmbeddingVectors(decoded.Embeddings, embeddingType, resp.Body)
	if err != nil {
		return nil, err
	}

	tokens := 0
	if decoded.Meta.BilledUnits.InputTokens != nil {
		tokens += *decoded.Meta.BilledUnits.InputTokens
	}
	if decoded.Meta.BilledUnits.ImageTokens != nil {
		tokens += *decoded.Meta.BilledUnits.ImageTokens
	}

	return &EmbedResult{
		Embeddings: embeddings,
		Usage:      &EmbeddingUsage{Tokens: tokens},
		Warnings:   []Warning{},
		Request:    RequestMetadata{Body: bytes.Clone(body)},
		Response:   ResponseMetadata{Headers: cloneHeader(resp.Headers), Body: bytes.Clone(resp.Body)},
	}, nil
}

func buildEmbeddingInputs(values []string, content [][]CohereEmbeddingContentPart) []cohereEmbeddingInput {
	inputs := make([]cohereEmbeddingInput, len(values))
	for i, value := range values {
		parts := content[i]
		textPart := cohereEmbeddingTextPart{Type: "text", Text: value}
		if parts == nil {
			inputs[i] = cohereEmbeddingInput{Content: []any{textPart}}
			continue
		}
		items := make([]any, 0, len(parts)+1)
		if value != "" {
			items = append(items, textPart)
		}
		for _, part := range parts {
			switch part.Type {
			case "text":
				items = append(items, cohereEmbeddingTextPart{Type: "text", Text: part.Text})
			case "image_url":
				items = append(items, cohereEmbeddingImageURLPart{
					Type:     "image_url",
					ImageURL: cohereEmbeddingImageURL{URL: part.ImageURL},
				})
			}
		}
		inputs[i] = cohereEmbeddingInput{Content: items}
	}
	return inputs
}

func extractEmbeddingVectors(rawMap map[string]json.RawMessage, embeddingType string, rawBody []byte) ([][]float64, error) {
	if rawMap == nil {
		return nil, InvalidResponseDataError{
			Message: fmt.Sprintf("missing embeddings.%s in response", embeddingType),
			Data:    string(rawBody),
		}
	}
	rawVectors, ok := rawMap[embeddingType]
	if !ok || len(rawVectors) == 0 {
		return nil, InvalidResponseDataError{
			Message: fmt.Sprintf("missing embeddings.%s in response", embeddingType),
			Data:    string(rawBody),
		}
	}
	var vectors [][]float64
	if err := json.Unmarshal(rawVectors, &vectors); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(rawBody)}
	}
	if vectors == nil {
		return nil, InvalidResponseDataError{
			Message: fmt.Sprintf("missing embeddings.%s in response", embeddingType),
			Data:    string(rawBody),
		}
	}
	for _, row := range vectors {
		if row == nil {
			return nil, InvalidResponseDataError{
				Message: fmt.Sprintf("invalid null vector in embeddings.%s", embeddingType),
				Data:    string(rawBody),
			}
		}
	}
	return vectors, nil
}
