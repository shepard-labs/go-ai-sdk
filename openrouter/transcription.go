package openrouter

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"
)

// TranscriptionModel transcribes audio using an OpenRouter speech-to-text model.
type TranscriptionModel interface {
	ModelID() string
	Provider() string
	DoGenerate(ctx context.Context, opts TranscriptionGenerateOptions) (*TranscriptionResult, error)
}

// TranscriptionOptions configures model-level defaults for an OpenRouter
// transcription model.
type TranscriptionOptions struct {
	// Provider sets routing preferences for transcription requests.
	Provider *ImageProviderRouting
	// User is a unique identifier representing your end-user.
	User string
	// ExtraBody carries additional body parameters sent with transcription requests.
	ExtraBody map[string]any
}

// TranscriptionGenerateOptions carries call-time parameters for a transcription
// request.
type TranscriptionGenerateOptions struct {
	// Audio holds raw audio bytes to be base64-encoded before sending.
	Audio []byte
	// AudioBase64 holds pre-encoded base64 audio data. When non-empty it is sent
	// unchanged instead of encoding Audio.
	AudioBase64 string
	// MediaType is the MIME type of the audio input (e.g. "audio/mpeg", "audio/wav").
	MediaType string
	// Filename is accepted for cross-provider interface parity; OpenRouter's JSON
	// transcription endpoint does not send a filename field.
	Filename string
	// TimestampGranularities requests "word" and/or "segment" timestamps.
	TimestampGranularities []string
	// Headers specifies additional per-request HTTP headers.
	Headers http.Header
	// ProviderOptions carries provider-specific call-time overrides under the
	// "openrouter" key (e.g. language, diarize, keyterms, temperature,
	// response_format, timestamp_granularities, provider, session_id, user).
	ProviderOptions ProviderOptions
}

// TranscriptionSegment is a per-segment or per-word transcript slice.
type TranscriptionSegment struct {
	Text        string
	StartSecond float64
	EndSecond   float64
}

// TranscriptionResult is the result of a transcription call.
type TranscriptionResult struct {
	Text     string
	Segments []TranscriptionSegment
	Words    []TranscriptionSegment
	Language string
	// Duration is the audio duration in seconds from the response duration field
	// or usage.seconds.
	Duration         *float64
	Usage            map[string]any
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Request          RequestMetadata
	Response         ResponseMetadata
}

type transcriptionModel struct {
	provider *openRouterProvider
	modelID  string
	options  TranscriptionOptions
}

func newTranscriptionModel(p *openRouterProvider, modelID string, opt TranscriptionOptions) TranscriptionModel {
	opt.ExtraBody = cloneMap(opt.ExtraBody)
	return &transcriptionModel{
		provider: p,
		modelID:  modelID,
		options:  opt,
	}
}

func (m *transcriptionModel) ModelID() string  { return m.modelID }
func (m *transcriptionModel) Provider() string { return "openrouter.transcription" }

func (m *transcriptionModel) DoGenerate(ctx context.Context, opts TranscriptionGenerateOptions) (*TranscriptionResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}

	warnings := []Warning{}

	bodyOptions := map[string]any{}
	mergeBody(bodyOptions, m.provider.extraBody)
	mergeBody(bodyOptions, m.options.ExtraBody)
	mergeOpenRouterOptionsExcluding(bodyOptions, opts.ProviderOptions, "provider")

	bodyGranularities, hasBodyGranularities := bodyOptions["timestamp_granularities"]
	hasBodyGranularities = hasBodyGranularities && bodyGranularities != nil

	var requestedGranularities []string
	if !hasBodyGranularities && len(opts.TimestampGranularities) > 0 {
		requestedGranularities = slices.Clone(opts.TimestampGranularities)
	}

	// Timestamps and speaker labels are only returned in `verbose_json`, and
	// some models reject `verbose_json`, so it is only requested when needed.
	diarize, _ := bodyOptions["diarize"].(bool)
	needsVerboseJSON := len(requestedGranularities) > 0 || hasBodyGranularities || diarize

	audioData := opts.AudioBase64
	if audioData == "" {
		audioData = base64.StdEncoding.EncodeToString(opts.Audio)
	}

	body := map[string]any{
		"model": m.modelID,
		"input_audio": map[string]any{
			"data":   audioData,
			"format": MediaTypeToAudioFormat(opts.MediaType),
		},
	}
	if needsVerboseJSON {
		body["response_format"] = "verbose_json"
	}
	if len(requestedGranularities) > 0 {
		body["timestamp_granularities"] = requestedGranularities
	}
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	mergeBody(body, bodyOptions)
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

	var resp transcriptionResponse
	raw, respHeaders, err := m.provider.doJSON(ctx, http.MethodPost, "/audio/transcriptions", requestBody, opts.Headers, &resp)
	if err != nil {
		return nil, err
	}
	if resp.Text == nil {
		return nil, InvalidResponseDataError{Message: "missing text in OpenRouter transcription response"}
	}

	segments := make([]TranscriptionSegment, 0)
	if resp.Segments != nil {
		segments = make([]TranscriptionSegment, 0, len(*resp.Segments))
		for i, seg := range *resp.Segments {
			if seg.Text == nil || seg.Start == nil || seg.End == nil {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("invalid transcription segment %d: missing text, start, or end", i)}
			}
			segments = append(segments, TranscriptionSegment{
				Text:        *seg.Text,
				StartSecond: *seg.Start,
				EndSecond:   *seg.End,
			})
		}
	}

	var words []TranscriptionSegment
	if resp.Words != nil {
		words = make([]TranscriptionSegment, 0, len(*resp.Words))
		for i, rawWord := range *resp.Words {
			if rawWord == nil {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("invalid transcription word %d: null entry", i)}
			}
			if wordType, ok := rawWord["type"]; ok && wordType != nil {
				s, ok := wordType.(string)
				if !ok {
					return nil, InvalidResponseDataError{Message: fmt.Sprintf("invalid transcription word %d: type must be a string", i)}
				}
				if s != "word" {
					continue
				}
			}
			wordText, okText := rawWord["word"].(string)
			start, okStart := rawWord["start"].(float64)
			end, okEnd := rawWord["end"].(float64)
			if !okText || !okStart || !okEnd {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("invalid transcription word %d: missing or invalid word, start, or end", i)}
			}
			words = append(words, TranscriptionSegment{
				Text:        wordText,
				StartSecond: start,
				EndSecond:   end,
			})
		}
	}

	granularities := extractStringSlice(body["timestamp_granularities"])
	if slices.Contains(granularities, "word") && resp.Words == nil {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: fmt.Sprintf("%s did not return word-level timestamps.", m.modelID),
		})
	}
	if slices.Contains(granularities, "segment") && resp.Segments == nil {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: fmt.Sprintf("%s did not return segment-level timestamps.", m.modelID),
		})
	}

	var duration *float64
	if resp.Duration != nil {
		duration = new(*resp.Duration)
	} else if resp.Usage != nil {
		if secs, ok := resp.Usage["seconds"].(float64); ok {
			duration = new(secs)
		}
	}

	var language string
	if resp.Language != nil {
		language = *resp.Language
	}

	generationID := respHeaders.Get("X-Generation-Id")
	var genIDVal any
	if generationID != "" {
		genIDVal = generationID
	}

	var costVal any
	if resp.Usage != nil {
		if cost, ok := resp.Usage["cost"]; ok && cost != nil {
			costVal = cost
		}
	}

	openrouterMeta := map[string]any{
		"generationId": genIDVal,
		"cost":         costVal,
	}
	// Raw words keep fields TranscriptionSegment drops, such as speaker labels
	// from `diarize` and per-word confidence.
	if resp.Words != nil {
		openrouterMeta["words"] = *resp.Words
	}

	return &TranscriptionResult{
		Text:             *resp.Text,
		Segments:         segments,
		Words:            words,
		Language:         language,
		Duration:         duration,
		Usage:            resp.Usage,
		Warnings:         warnings,
		ProviderMetadata: ProviderMetadata{"openrouter": openrouterMeta},
		Request:          RequestMetadata{Body: requestBody},
		Response: ResponseMetadata{
			ID:        generationID,
			ModelID:   m.modelID,
			Headers:   respHeaders,
			RawBody:   raw,
			Timestamp: time.Now(),
		},
	}, nil
}

var audioSubtypeToFormat = map[string]string{
	"mpeg":     "mp3",
	"mpga":     "mp3",
	"mp3":      "mp3",
	"wav":      "wav",
	"wave":     "wav",
	"vnd.wave": "wav",
	"mp4":      "m4a",
	"m4a":      "m4a",
	"vorbis":   "ogg",
}

// MediaTypeToAudioFormat maps an audio media type (e.g. "audio/mpeg") to the
// input_audio.format value the OpenRouter transcription endpoint expects (e.g.
// "mp3"). Unknown subtypes are passed through so the API can decide whether it
// supports them.
func MediaTypeToAudioFormat(mediaType string) string {
	subtype, _, _ := strings.Cut(mediaType, ";")
	subtype = strings.ToLower(strings.TrimSpace(subtype))
	subtype = strings.TrimPrefix(subtype, "audio/")
	subtype = strings.TrimPrefix(subtype, "x-")
	if mapped, ok := audioSubtypeToFormat[subtype]; ok {
		return mapped
	}
	return subtype
}

func extractStringSlice(v any) []string {
	switch arr := v.(type) {
	case []string:
		return arr
	case []any:
		out := make([]string, 0, len(arr))
		for _, item := range arr {
			if s, ok := item.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

type transcriptionResponse struct {
	Text     *string                    `json:"text"`
	Language *string                    `json:"language"`
	Duration *float64                   `json:"duration"`
	Segments *[]transcriptionSegmentAPI `json:"segments"`
	Words    *[]map[string]any          `json:"words"`
	Usage    map[string]any             `json:"usage"`
}

type transcriptionSegmentAPI struct {
	Text  *string  `json:"text"`
	Start *float64 `json:"start"`
	End   *float64 `json:"end"`
}
