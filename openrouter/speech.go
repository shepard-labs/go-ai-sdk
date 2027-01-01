package openrouter

import (
	"context"
	"encoding/json"
	"mime"
	"net/http"
	"strings"
	"time"
)

// SpeechModel synthesizes audio from text using an OpenRouter text-to-speech model.
type SpeechModel interface {
	ModelID() string
	Provider() string
	DoGenerate(ctx context.Context, opts SpeechGenerateOptions) (*SpeechGenerateResult, error)
}

// SpeechOptions configures model-level defaults for an OpenRouter speech model.
type SpeechOptions struct {
	// Provider sets routing preferences for speech requests.
	Provider *ImageProviderRouting
	// User is a unique identifier representing your end-user.
	User string
	// ExtraBody carries additional body parameters sent with speech requests.
	ExtraBody map[string]any
}

// SpeechGenerateOptions carries call-time parameters for a speech synthesis
// request.
type SpeechGenerateOptions struct {
	Text            string
	Voice           string
	OutputFormat    string
	Instructions    string
	Speed           *float64
	Language        string
	Headers         http.Header
	ProviderOptions ProviderOptions
}

// SpeechGenerateResult is the result of a speech synthesis call.
type SpeechGenerateResult struct {
	Audio            []byte
	MediaType        string
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Request          RequestMetadata
	Response         ResponseMetadata
}

type speechModel struct {
	provider *openRouterProvider
	modelID  string
	options  SpeechOptions
}

func newSpeechModel(p *openRouterProvider, modelID string, opt SpeechOptions) SpeechModel {
	opt.ExtraBody = cloneMap(opt.ExtraBody)
	return &speechModel{
		provider: p,
		modelID:  modelID,
		options:  opt,
	}
}

func (m *speechModel) ModelID() string  { return m.modelID }
func (m *speechModel) Provider() string { return "openrouter.speech" }

func (m *speechModel) DoGenerate(ctx context.Context, opts SpeechGenerateOptions) (*SpeechGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}

	warnings := []Warning{}
	if opts.Language != "" {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: "OpenRouter speech generation has no language parameter; the language is inferred from the input text.",
		})
	}

	body := map[string]any{
		"model": m.modelID,
		"input": opts.Text,
	}
	if opts.Voice != "" {
		body["voice"] = opts.Voice
	}
	if opts.OutputFormat != "" {
		body["response_format"] = opts.OutputFormat
	}
	if opts.Instructions != "" {
		body["instructions"] = opts.Instructions
	}
	if opts.Speed != nil {
		body["speed"] = *opts.Speed
	}
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	mergeBody(body, m.provider.extraBody)
	mergeBody(body, m.options.ExtraBody)
	mergeOpenRouterOptionsExcluding(body, opts.ProviderOptions, "provider")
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

	audio, respHeaders, err := m.provider.doRawAttempts(
		ctx,
		http.MethodPost,
		m.provider.baseURL+"/audio/speech",
		requestBody,
		"application/json",
		opts.Headers,
		m.provider.retry.MaxRetries,
	)
	if err != nil {
		return nil, err
	}

	mediaType := parseResponseMediaType(respHeaders.Get("Content-Type"))
	if mediaType == "application/json" {
		if apiErr := apiErrorPayload(http.StatusOK, audio); apiErr != nil {
			return nil, apiErr
		}
	}

	generationID := respHeaders.Get("X-Generation-Id")
	var genIDVal any
	if generationID != "" {
		genIDVal = generationID
	}

	return &SpeechGenerateResult{
		Audio:     audio,
		MediaType: mediaType,
		Warnings:  warnings,
		ProviderMetadata: ProviderMetadata{
			"openrouter": map[string]any{
				"generationId": genIDVal,
			},
		},
		Request: RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{
			ID:        generationID,
			ModelID:   m.modelID,
			Headers:   respHeaders,
			RawBody:   audio,
			Timestamp: time.Now(),
		},
	}, nil
}

func parseResponseMediaType(contentType string) string {
	trimmed := strings.TrimSpace(contentType)
	if trimmed == "" {
		return ""
	}
	mediaType, _, err := mime.ParseMediaType(trimmed)
	if err != nil {
		mediaType, _, _ = strings.Cut(trimmed, ";")
		return strings.ToLower(strings.TrimSpace(mediaType))
	}
	return mediaType
}
