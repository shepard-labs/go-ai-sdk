package cohere

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"mime"
	"mime/multipart"
	"net/textproto"
	"slices"
	"strconv"
	"strings"
	"time"
)

type cohereTranscriptionResponse struct {
	Text     *string                      `json:"text"`
	Duration *float64                     `json:"duration"`
	Language *string                      `json:"language"`
	Segments []cohereTranscriptionSegment `json:"segments"`
	Words    []cohereTranscriptionWord    `json:"words"`
}

type cohereTranscriptionWord struct {
	Word  string  `json:"word"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

type cohereTranscriptionSegment struct {
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

var multipartQuoteEscaper = strings.NewReplacer("\\", "\\\\", `"`, `\"`)

func containsMIMEHeaderControl(s string) bool {
	return strings.ContainsAny(s, "\r\n\x00")
}

func (m *cohereTranscriptionModel) DoGenerate(ctx context.Context, opts TranscriptionOptions) (*TranscriptionResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}

	timestamp := new(time.Now().UTC())

	co, err := parseTranscriptionOptions(opts.ProviderOptions)
	if err != nil {
		return nil, err
	}

	cfg := transcriptionModelConfig(m.modelID)

	language := cmp.Or(co.Language, cfg.DefaultLanguage)
	if language == "" {
		return nil, InvalidArgumentError{
			Argument: "providerOptions",
			Message:  fmt.Sprintf("providerOptions.cohere.language is required for %s, which does not detect the language of the audio.", m.modelID),
		}
	}

	warnings := []Warning{}
	if slices.Contains(opts.TimestampGranularities, "segment") {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "timestampGranularities",
			Details: "Cohere transcription does not provide segment timestamps.",
		})
	}

	wantWordTimestamps := slices.Contains(opts.TimestampGranularities, "word")
	wordTimestamps := wantWordTimestamps && !cfg.WordTimestamps.IsUnsupported()
	if wantWordTimestamps && !wordTimestamps {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "timestampGranularities",
			Details: fmt.Sprintf("%s does not support word timestamps.", m.modelID),
		})
	}

	// Word timestamps are only returned in the verbose response format.
	responseFormat := cfg.DefaultResponseFormat
	if wordTimestamps {
		responseFormat = "verbose_json"
	}

	audio, dataURLMediaType, err := resolveTranscriptionAudio(opts)
	if err != nil {
		return nil, err
	}
	mediaType := cmp.Or(strings.TrimSpace(opts.MediaType), dataURLMediaType)
	if mediaType != "" {
		if containsMIMEHeaderControl(mediaType) {
			return nil, InvalidArgumentError{
				Argument: "mediaType",
				Message:  "mediaType must not contain control characters",
			}
		}
		if _, _, err := mime.ParseMediaType(mediaType); err != nil {
			return nil, InvalidArgumentError{
				Argument: "mediaType",
				Message:  fmt.Sprintf("invalid mediaType %q: %v", mediaType, err),
			}
		}
	}

	filename := opts.Filename
	if filename != "" {
		if containsMIMEHeaderControl(filename) {
			return nil, InvalidArgumentError{
				Argument: "filename",
				Message:  "filename must not contain control characters",
			}
		}
	} else {
		filename = "audio." + transcriptionMediaTypeToExtension(mediaType)
	}

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	formFields := map[string][]string{}
	writeField := func(name, value string) error {
		if err := writer.WriteField(name, value); err != nil {
			return err
		}
		formFields[name] = append(formFields[name], value)
		return nil
	}

	if err := writeField("model", m.modelID); err != nil {
		return nil, err
	}
	if err := writeField("language", language); err != nil {
		return nil, err
	}
	if co.Temperature != nil {
		if err := writeField("temperature", strconv.FormatFloat(*co.Temperature, 'f', -1, 64)); err != nil {
			return nil, err
		}
	}
	if co.TranscriptMode != "" {
		if err := writeField("transcript_mode", co.TranscriptMode); err != nil {
			return nil, err
		}
	}
	if responseFormat != "" {
		if err := writeField("response_format", responseFormat); err != nil {
			return nil, err
		}
	}
	if wordTimestamps {
		if err := writeField("timestamp_granularities[]", "word"); err != nil {
			return nil, err
		}
	}

	// Cohere rejects requests that have form fields after the file part, so
	// `file` must be the final multipart field.
	partHeader := make(textproto.MIMEHeader)
	partHeader.Set(
		"Content-Disposition",
		fmt.Sprintf(`form-data; name="file"; filename="%s"`, multipartQuoteEscaper.Replace(filename)),
	)
	partHeader.Set("Content-Type", cmp.Or(mediaType, "application/octet-stream"))

	part, err := writer.CreatePart(partHeader)
	if err != nil {
		return nil, err
	}
	if _, err := part.Write(audio); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}

	resp, err := m.provider.executeMultipart(
		ctx,
		endpointAudioTranscriptions,
		writer.FormDataContentType(),
		buf.Bytes(),
		cloneHeader(opts.Headers),
	)
	if err != nil {
		return nil, err
	}

	var decoded cohereTranscriptionResponse
	if err := json.Unmarshal(resp.Body, &decoded); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	if decoded.Text == nil {
		return nil, InvalidResponseDataError{Message: `missing required field "text"`, Data: string(resp.Body)}
	}

	segments := make([]TranscriptionSegment, len(decoded.Segments))
	for i, seg := range decoded.Segments {
		segments[i] = TranscriptionSegment{
			Text:        seg.Text,
			StartSecond: seg.Start,
			EndSecond:   seg.End,
		}
	}

	var words []TranscriptionSegment
	if len(decoded.Words) > 0 {
		words = make([]TranscriptionSegment, len(decoded.Words))
		for i, w := range decoded.Words {
			words[i] = TranscriptionSegment{
				Text:        w.Word,
				StartSecond: w.Start,
				EndSecond:   w.End,
			}
		}
	}

	// The response repeats the requested language. `auto` is not a language
	// code, and the language that the model detected is not reported.
	resultLanguage := ""
	if decoded.Language != nil && *decoded.Language != "" && *decoded.Language != "auto" {
		resultLanguage = *decoded.Language
	}

	var duration *float64
	if decoded.Duration != nil {
		duration = new(*decoded.Duration)
	}

	return &TranscriptionResult{
		Text:     *decoded.Text,
		Segments: segments,
		Words:    words,
		Language: resultLanguage,
		Duration: duration,
		Warnings: warnings,
		Request: RequestMetadata{
			FormFields: formFields,
		},
		Response: ResponseMetadata{
			ModelID:   m.modelID,
			Timestamp: timestamp,
			Headers:   cloneHeader(resp.Headers),
			Body:      bytes.Clone(resp.Body),
		},
	}, nil
}

func resolveTranscriptionAudio(opts TranscriptionOptions) ([]byte, string, error) {
	if len(opts.Audio) > 0 {
		return opts.Audio, "", nil
	}
	if opts.AudioBase64 == "" {
		return nil, "", InvalidArgumentError{
			Argument: "audio",
			Message:  "audio data is required",
		}
	}

	raw := strings.TrimSpace(opts.AudioBase64)
	var dataMediaType string
	if rest, ok := strings.CutPrefix(raw, "data:"); ok {
		meta, payload, found := strings.Cut(rest, ",")
		if !found {
			return nil, "", InvalidArgumentError{
				Argument: "audio",
				Message:  "invalid base64 audio data URL",
			}
		}
		mt, isBase64 := strings.CutSuffix(meta, ";base64")
		if !isBase64 {
			return nil, "", InvalidArgumentError{
				Argument: "audio",
				Message:  "audio data URL must use base64 encoding",
			}
		}
		dataMediaType = strings.TrimSpace(mt)
		raw = strings.TrimSpace(payload)
	}

	decoded, err := base64.StdEncoding.DecodeString(raw)
	if err != nil && !strings.ContainsRune(raw, '=') {
		decoded, err = base64.RawStdEncoding.DecodeString(raw)
	}
	if err != nil {
		return nil, "", InvalidArgumentError{
			Argument: "audio",
			Message:  fmt.Sprintf("invalid base64 audio data: %v", err),
		}
	}
	if len(decoded) == 0 {
		return nil, "", InvalidArgumentError{
			Argument: "audio",
			Message:  "audio data is required",
		}
	}
	return decoded, dataMediaType, nil
}

// transcriptionMediaTypeToExtension maps a MIME media type to a filename
// extension for multipart uploads, defaulting to "mp3" when unknown.
func transcriptionMediaTypeToExtension(mediaType string) string {
	base, _, _ := strings.Cut(mediaType, ";")
	switch strings.ToLower(strings.TrimSpace(base)) {
	case "audio/wav", "audio/wave", "audio/x-wav":
		return "wav"
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/mp4", "audio/m4a", "audio/x-m4a":
		return "m4a"
	case "audio/webm", "video/webm":
		return "webm"
	case "audio/mpga":
		return "mpga"
	case "audio/ogg", "audio/oga":
		return "ogg"
	case "audio/flac", "audio/x-flac":
		return "flac"
	case "audio/aac":
		return "aac"
	case "audio/opus":
		return "opus"
	case "audio/pcm":
		return "pcm"
	case "audio/amr":
		return "amr"
	case "audio/3gpp":
		return "3gp"
	case "audio/x-ms-wma":
		return "wma"
	case "audio/aiff", "audio/x-aiff":
		return "aiff"
	case "video/mp4":
		return "mp4"
	case "video/mpeg":
		return "mpeg"
	default:
		return "mp3"
	}
}
