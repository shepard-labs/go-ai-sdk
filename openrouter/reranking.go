package openrouter

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"time"
)

// RerankingModel reranks documents against a query using OpenRouter's /rerank API.
type RerankingModel interface {
	ModelID() string
	Provider() string
	DoRerank(ctx context.Context, opts RerankOptions) (*RerankResult, error)
}

// RerankingOptions configures model-level settings for an OpenRouter reranking model.
type RerankingOptions struct {
	User      string
	Provider  *RerankingProviderRouting
	ExtraBody map[string]any
}

// RerankOptions configures a single DoRerank call.
type RerankOptions struct {
	Query           string
	Documents       RerankDocuments
	TopN            *int
	Headers         http.Header
	ProviderOptions ProviderOptions
}

// RerankDocuments holds either text ("text") or object ("object") documents to rerank.
type RerankDocuments struct {
	Type   string
	Values []any
}

// RerankDocumentObject represents a native OpenRouter rerank object document
// containing optional text and/or image string fields.
type RerankDocumentObject struct {
	Text  string `json:"text,omitempty"`
	Image string `json:"image,omitempty"`
}

// TextDocuments constructs text RerankDocuments from string values.
func TextDocuments(values ...string) RerankDocuments {
	out := make([]any, len(values))
	for i, v := range values {
		out[i] = v
	}
	return RerankDocuments{Type: "text", Values: out}
}

// ObjectDocuments constructs object RerankDocuments from arbitrary values.
// Objects in OpenRouter's native { text?, image? } string shape are sent as
// objects; all other values are serialized to JSON strings with a compatibility
// warning.
func ObjectDocuments(values ...any) RerankDocuments {
	return RerankDocuments{Type: "object", Values: slices.Clone(values)}
}

// RankedDocument represents one ranked document entry returned by OpenRouter.
type RankedDocument struct {
	Index          int
	RelevanceScore float64
}

// RerankResult contains the ranked documents and metadata returned by DoRerank.
type RerankResult struct {
	Ranking          []RankedDocument
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Request          RequestMetadata
	Response         ResponseMetadata
}

type rerankingModel struct {
	provider *openRouterProvider
	modelID  string
	options  RerankingOptions
}

func newRerankingModel(p *openRouterProvider, modelID string, opt RerankingOptions) RerankingModel {
	opt.ExtraBody = cloneMap(opt.ExtraBody)
	return &rerankingModel{
		provider: p,
		modelID:  modelID,
		options:  opt,
	}
}

func (m *rerankingModel) ModelID() string  { return m.modelID }
func (m *rerankingModel) Provider() string { return "openrouter.reranking" }

func (m *rerankingModel) DoRerank(ctx context.Context, opts RerankOptions) (*RerankResult, error) {
	if m == nil || m.provider == nil {
		return nil, InvalidArgumentError{Message: "openrouter: nil reranking model provider"}
	}
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}

	requestDocuments, warnings, err := convertRerankDocuments(opts.Documents)
	if err != nil {
		return nil, err
	}

	body := map[string]any{}
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	mergeBody(body, m.provider.extraBody)
	mergeBody(body, m.options.ExtraBody)
	mergeOpenRouterOptionsExcluding(body, opts.ProviderOptions, "model", "query", "documents", "provider")

	body["model"] = m.modelID
	body["query"] = opts.Query
	body["documents"] = requestDocuments
	if opts.TopN != nil {
		body["top_n"] = *opts.TopN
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

	requestBody, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	var resp rerankResponse
	raw, headers, err := m.provider.doJSON(ctx, http.MethodPost, "/rerank", requestBody, opts.Headers, &resp)
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil, InvalidResponseDataError{Message: "empty rerank response"}
	}
	if resp.Model == nil {
		return nil, InvalidResponseDataError{Message: "missing model in rerank response"}
	}
	if resp.Results == nil {
		return nil, InvalidResponseDataError{Message: "missing results in rerank response"}
	}

	ranking := make([]RankedDocument, len(resp.Results))
	for i, item := range resp.Results {
		if item.Index == nil || item.RelevanceScore == nil {
			return nil, InvalidResponseDataError{Message: "missing index or relevance_score in rerank result"}
		}
		ranking[i] = RankedDocument{
			Index:          *item.Index,
			RelevanceScore: *item.RelevanceScore,
		}
	}

	orMeta := map[string]any{}
	if resp.Provider != nil {
		orMeta["provider"] = *resp.Provider
	}
	if resp.Usage != nil {
		usageMap := map[string]any{}
		if resp.Usage.SearchUnits != nil {
			usageMap["searchUnits"] = *resp.Usage.SearchUnits
		}
		if resp.Usage.TotalTokens != nil {
			usageMap["totalTokens"] = *resp.Usage.TotalTokens
		}
		if resp.Usage.Cost != nil {
			usageMap["cost"] = *resp.Usage.Cost
		}
		orMeta["usage"] = usageMap
	}

	var respID string
	if resp.ID != nil {
		respID = *resp.ID
	}

	return &RerankResult{
		Ranking:          ranking,
		Warnings:         warnings,
		ProviderMetadata: ProviderMetadata{"openrouter": orMeta},
		Request:          RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{
			ID:        respID,
			ModelID:   *resp.Model,
			Headers:   cloneHeader(headers),
			RawBody:   bytes.Clone(raw),
			Timestamp: time.Now(),
		},
	}, nil
}

const objectDocumentWarningDetails = "OpenRouter rerank documents must be strings or { text?, image? } objects. Other object documents were converted to JSON strings."

func convertRerankDocuments(docs RerankDocuments) ([]any, []Warning, error) {
	warnings := []Warning{}
	switch docs.Type {
	case "", "text":
		out := make([]any, len(docs.Values))
		for i, v := range docs.Values {
			s, ok := v.(string)
			if !ok {
				return nil, nil, InvalidArgumentError{
					Message: fmt.Sprintf("openrouter: text document %d is %T, expected string", i, v),
				}
			}
			out[i] = s
		}
		return out, warnings, nil
	case "object":
		out := make([]any, len(docs.Values))
		convertedToString := false
		for i, v := range docs.Values {
			raw, err := json.Marshal(v)
			if err != nil {
				return nil, nil, InvalidArgumentError{
					Message: fmt.Sprintf("openrouter: failed to marshal object document %d: %v", i, err),
				}
			}
			if obj, ok := parseOpenRouterRerankDocument(raw); ok {
				out[i] = obj
				continue
			}
			convertedToString = true
			out[i] = string(raw)
		}
		if convertedToString {
			warnings = append(warnings, Warning{
				Type:    "compatibility",
				Message: objectDocumentWarningDetails,
			})
		}
		return out, warnings, nil
	default:
		return nil, nil, InvalidArgumentError{
			Message: fmt.Sprintf("openrouter: unsupported rerank document type %q", docs.Type),
		}
	}
}

// parseOpenRouterRerankDocument checks whether raw JSON represents a non-empty
// object whose keys are exclusively "text" and/or "image" with string values.
func parseOpenRouterRerankDocument(raw []byte) (map[string]any, bool) {
	trimmed := bytes.TrimSpace(raw)
	if !bytes.HasPrefix(trimmed, []byte("{")) {
		return nil, false
	}
	var obj map[string]any
	if err := json.Unmarshal(trimmed, &obj); err != nil || len(obj) == 0 {
		return nil, false
	}
	for k, v := range obj {
		if k != "text" && k != "image" {
			return nil, false
		}
		if _, ok := v.(string); !ok {
			return nil, false
		}
	}
	return obj, true
}

type rerankResponseUsage struct {
	SearchUnits *float64 `json:"search_units,omitempty"`
	TotalTokens *int     `json:"total_tokens,omitempty"`
	Cost        *float64 `json:"cost,omitempty"`
}

type rerankResponseItem struct {
	Index          *int           `json:"index"`
	RelevanceScore *float64       `json:"relevance_score"`
	Document       map[string]any `json:"document,omitempty"`
}

type rerankResponse struct {
	ID       *string              `json:"id,omitempty"`
	Model    *string              `json:"model"`
	Provider *string              `json:"provider,omitempty"`
	Results  []rerankResponseItem `json:"results"`
	Usage    *rerankResponseUsage `json:"usage,omitempty"`
}
