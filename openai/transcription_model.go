package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"slices"
	"strings"
)

// openaiTranscriptionModel implements TranscriptionModel.
type openaiTranscriptionModel struct {
	provider *openaiProvider
	modelID  string
}

func newTranscriptionModel(p *openaiProvider, modelID string) TranscriptionModel {
	return &openaiTranscriptionModel{provider: p, modelID: modelID}
}

func (m *openaiTranscriptionModel) ModelID() string  { return m.modelID }
func (m *openaiTranscriptionModel) Provider() string { return "openai.transcription" }

// responseFormatForModel returns the default response_format injected for a
// model. Only whisper-1 (verbose_json) and gpt-4o-transcribe-diarize
// (diarized_json) have a default; other models omit response_format unless
// providerOptions.openai.responseFormat is set.
func responseFormatForModel(modelID string) string {
	switch modelID {
	case "whisper-1":
		return "verbose_json"
	case "gpt-4o-transcribe-diarize":
		return "diarized_json"
	default:
		return ""
	}
}

// isModelOrSnapshot reports whether modelID is base or a dated snapshot of
// base (e.g. base "gpt-live-transcribe" matches "gpt-live-transcribe-2026-01-01").
func isModelOrSnapshot(modelID, base string) bool {
	return modelID == base || strings.HasPrefix(modelID, base+"-")
}

// usesLanguagesList reports whether the model's language option is sent as a
// languages list rather than a singular language string.
func usesLanguagesList(modelID string) bool {
	return isModelOrSnapshot(modelID, "gpt-live-transcribe") || isModelOrSnapshot(modelID, "gpt-transcribe")
}

// transcriptionStreamingKeywords mirrors catalog streamingKeywords: true for
// gpt-live-transcribe and gpt-transcribe (and their snapshots), false/unknown otherwise.
func transcriptionStreamingKeywords(modelID string) bool {
	return isModelOrSnapshot(modelID, "gpt-live-transcribe") || isModelOrSnapshot(modelID, "gpt-transcribe")
}

// transcriptionStreamingPrompt mirrors catalog streamingPrompt per-model
// entries: whisper-1, gpt-4o-transcribe, gpt-4o-mini-transcribe, gpt-transcribe*,
// and gpt-live-transcribe* support prompt; gpt-realtime-whisper and
// gpt-4o-transcribe-diarize do not.
func transcriptionStreamingPrompt(modelID string) bool {
	if isModelOrSnapshot(modelID, "gpt-live-transcribe") || isModelOrSnapshot(modelID, "gpt-transcribe") {
		return true
	}
	switch modelID {
	case "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe":
		return true
	default:
		return false
	}
}

func transcriptionEffectiveResponseFormat(modelID string, po map[string]any) string {
	format := responseFormatForModel(modelID)
	if v, ok := po["responseFormat"].(string); ok && v != "" {
		format = v
	}
	return format
}

func transcriptionStringSlice(v any) ([]string, bool) {
	switch arr := v.(type) {
	case []string:
		return arr, true
	case []any:
		out := make([]string, 0, len(arr))
		for _, item := range arr {
			s, ok := item.(string)
			if !ok {
				return nil, false
			}
			out = append(out, s)
		}
		return out, true
	default:
		return nil, false
	}
}

// transcriptionOptionString returns a string option from providerOptions,
// falling back to a top-level option pointer.
func transcriptionOptionString(po map[string]any, key string, fallback *string) (string, bool) {
	if v, ok := po[key].(string); ok {
		return v, true
	}
	if fallback != nil {
		return *fallback, true
	}
	return "", false
}

func transcriptionOptionFloat(po map[string]any, key string, fallback *float64) (float64, bool) {
	switch v := po[key].(type) {
	case float64:
		return v, true
	case int:
		return float64(v), true
	}
	if fallback != nil {
		return *fallback, true
	}
	return 0, false
}

func transcriptionOptionSlice(po map[string]any, key string, fallback []string) ([]string, bool) {
	if raw, ok := po[key]; ok && raw != nil {
		return transcriptionStringSlice(raw)
	}
	if fallback != nil {
		return fallback, true
	}
	return nil, false
}

// transcriptionTimestampArgs computes timestamp granularities and warnings
// for REST transcription. timestamp_granularities is only accepted with
// verbose_json; it defaults to ["segment"] only when verbose_json is used.
func transcriptionTimestampArgs(opts TranscriptionOptions, po map[string]any, responseFormat string) (effective []string, warnings []Warning) {
	rawPOTG := po["timestampGranularities"]
	poTG, poTGOK := transcriptionStringSlice(rawPOTG)
	poTGSet := rawPOTG != nil && poTGOK

	switch {
	case poTGSet:
		effective = poTG
	case opts.TimestampGranularities != nil:
		effective = opts.TimestampGranularities
	case responseFormat == "verbose_json":
		effective = []string{"segment"}
	}

	for _, g := range opts.TimestampGranularities {
		if poTGSet && !slices.Contains(poTG, g) {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: "timestampGranularities",
				Message: fmt.Sprintf("The %q timestamp granularity is excluded by providerOptions.openai.timestampGranularities.", g),
			})
		}
	}

	formatLabel := responseFormat
	if formatLabel == "" {
		formatLabel = "default JSON"
	}
	effectiveFeature := "timestampGranularities"
	if poTGSet {
		effectiveFeature = "providerOptions.openai.timestampGranularities"
	}
	for _, g := range effective {
		if g != "word" && g != "segment" {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: effectiveFeature,
				Message: "unsupported timestamp granularity: " + g,
			})
			continue
		}
		if responseFormat != "verbose_json" && !(responseFormat == "diarized_json" && g == "segment") {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: effectiveFeature,
				Message: fmt.Sprintf("OpenAI transcription with the %s response format does not support %s timestamps.", formatLabel, g),
			})
		}
	}
	return effective, warnings
}

func transcriptionChunkingStrategy(modelID string, opts TranscriptionOptions, po map[string]any) string {
	if raw, ok := po["chunkingStrategy"]; ok && raw != nil {
		if s, ok := raw.(string); ok {
			return s
		}
		if m, ok := raw.(map[string]any); ok {
			mapped := map[string]any{}
			if typ, has := m["type"]; has {
				mapped["type"] = typ
			}
			if threshold := m["threshold"]; threshold != nil {
				mapped["threshold"] = threshold
			}
			if v := m["prefixPaddingMs"]; v != nil {
				mapped["prefix_padding_ms"] = v
			} else if v := m["prefix_padding_ms"]; v != nil {
				mapped["prefix_padding_ms"] = v
			}
			if v := m["silenceDurationMs"]; v != nil {
				mapped["silence_duration_ms"] = v
			} else if v := m["silence_duration_ms"]; v != nil {
				mapped["silence_duration_ms"] = v
			}
			if b, err := json.Marshal(mapped); err == nil {
				return string(b)
			}
			return ""
		}
		if b, err := json.Marshal(raw); err == nil {
			return string(b)
		}
	}
	if opts.ChunkingStrategy != nil {
		return *opts.ChunkingStrategy
	}
	if modelID == "gpt-4o-transcribe-diarize" {
		return "auto"
	}
	return ""
}

func (m *openaiTranscriptionModel) DoGenerate(ctx context.Context, opts TranscriptionOptions) (*TranscriptionResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if isModelOrSnapshot(m.modelID, "gpt-live-transcribe") || isModelOrSnapshot(m.modelID, "gpt-realtime-whisper") {
		return nil, UnsupportedFunctionalityError{Functionality: "non-streaming transcription with " + m.modelID}
	}
	po := opts.ProviderOptions["openai"]
	responseFormat := transcriptionEffectiveResponseFormat(m.modelID, po)
	tg, tgWarnings := transcriptionTimestampArgs(opts, po, responseFormat)
	warnings := append([]Warning{}, tgWarnings...)
	language, hasLanguage := transcriptionOptionString(po, "language", opts.Language)
	languages, _ := transcriptionOptionSlice(po, "languages", opts.Languages)
	keywords, _ := transcriptionOptionSlice(po, "keywords", opts.Keywords)
	prompt, hasPrompt := transcriptionOptionString(po, "prompt", opts.Prompt)
	temperature, hasTemp := transcriptionOptionFloat(po, "temperature", opts.Temperature)
	include, _ := transcriptionOptionSlice(po, "include", opts.Include)
	chunkingStrategy := transcriptionChunkingStrategy(m.modelID, opts, po)

	build := func(w *multipart.Writer) error {
		if err := w.WriteField("model", m.modelID); err != nil {
			return err
		}
		if responseFormat != "" {
			if err := w.WriteField("response_format", responseFormat); err != nil {
				return err
			}
		}
		if hasLanguage {
			if err := w.WriteField("language", language); err != nil {
				return err
			}
		}
		for _, l := range languages {
			if err := w.WriteField("languages[]", l); err != nil {
				return err
			}
		}
		for _, kw := range keywords {
			if err := w.WriteField("keywords[]", kw); err != nil {
				return err
			}
		}
		if hasPrompt {
			if err := w.WriteField("prompt", prompt); err != nil {
				return err
			}
		}
		if hasTemp {
			if err := w.WriteField("temperature", jsonFloat(temperature)); err != nil {
				return err
			}
		}
		if responseFormat == "verbose_json" {
			for _, g := range tg {
				if g == "word" || g == "segment" {
					if err := w.WriteField("timestamp_granularities[]", g); err != nil {
						return err
					}
				}
			}
		}
		for _, inc := range include {
			if err := w.WriteField("include[]", inc); err != nil {
				return err
			}
		}
		if chunkingStrategy != "" {
			if err := w.WriteField("chunking_strategy", chunkingStrategy); err != nil {
				return err
			}
		}
		// Filename derives from MediaType if not explicitly set.
		filename := opts.Filename
		if filename == "" {
			ext := mediaTypeToExtension(opts.MediaType)
			filename = "audio." + ext
		}
		part, err := w.CreateFormFile("file", filename)
		if err != nil {
			return err
		}
		_, err = part.Write(opts.Audio)
		return err
	}
	resp, err := m.provider.executeMultipart(ctx, endpointAudioTranscriptions, opts.Headers, build)
	if err != nil {
		return nil, err
	}
	return parseTranscriptionPayload(resp.Body, warnings, m.modelID)
}

func parseTranscriptionItems(items []any, wordKey bool) []TranscriptionSegment {
	var out []TranscriptionSegment
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		seg := TranscriptionSegment{}
		if wordKey {
			if t, ok := m["word"].(string); ok {
				seg.Text = t
			} else if t, ok := m["text"].(string); ok {
				seg.Text = t
			}
		} else if t, ok := m["text"].(string); ok {
			seg.Text = t
		}
		if start, ok := m["start"].(float64); ok {
			seg.StartSecond = start
		}
		if end, ok := m["end"].(float64); ok {
			seg.EndSecond = end
		}
		if speaker, ok := m["speaker"].(string); ok {
			seg.Speaker = new(speaker)
		}
		out = append(out, seg)
	}
	return out
}

// parseTranscriptionPayload parses a transcription payload (also reused by
// the translation model) into a TranscriptionResult.
func parseTranscriptionPayload(body []byte, warnings []Warning, modelID string) (*TranscriptionResult, error) {
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse: " + err.Error()}
	}
	result := &TranscriptionResult{
		Warnings: warnings,
		Response: ResponseMetadata{Body: body, ModelID: modelID},
	}
	pm := map[string]any{}
	if text, ok := raw["text"].(string); ok {
		result.Text = text
	}
	if language, ok := raw["language"].(string); ok && language != "" {
		// Maps ISO/BCP-47 codes as-is and full names → ISO-639-1.
		result.Language = mapLanguageToISO(language)
		if result.Language == "" {
			// Unknown / unrecognized full name. Pass through the raw string
			// in provider metadata so the caller can still see what came
			// back; the public Language field stays empty.
			pm["rawLanguage"] = language
		}
	}
	if langs, ok := raw["languages"].([]any); ok {
		pm["languages"] = langs
		// Fall back to a single reported language code when language is absent;
		// upstream only accepts bare 2-letter lowercase ISO codes here.
		if result.Language == "" && len(langs) == 1 {
			if lm, ok := langs[0].(map[string]any); ok {
				if code, ok := lm["code"].(string); ok && isLowerISO6391Code(code) {
					result.Language = code
				}
			}
		}
	}
	if segments, ok := raw["segments"].([]any); ok && len(segments) > 0 {
		result.Segments = parseTranscriptionItems(segments, false)
	}
	if words, ok := raw["words"].([]any); ok && len(words) > 0 {
		result.Words = parseTranscriptionItems(words, true)
	}
	if len(result.Segments) == 0 && len(result.Words) > 0 {
		result.Segments = append([]TranscriptionSegment(nil), result.Words...)
	}
	if d, ok := raw["duration"].(float64); ok {
		result.Duration = new(d)
	}
	if usage, ok := raw["usage"].(map[string]any); ok {
		result.Usage = usage
		pm["usage"] = usage
		// Duration-billed responses report duration only inside usage.
		if result.Duration == nil {
			if typ, _ := usage["type"].(string); typ == "duration" {
				if secs, ok := usage["seconds"].(float64); ok {
					result.Duration = new(secs)
				}
			}
		}
	}
	if len(pm) > 0 {
		result.ProviderMetadata = ProviderMetadata{"openai": pm}
	}
	return result, nil
}

func isLowerISO6391Code(s string) bool {
	return len(s) == 2 && s[0] >= 'a' && s[0] <= 'z' && s[1] >= 'a' && s[1] <= 'z'
}

func jsonFloat(v float64) string {
	b, _ := json.Marshal(v)
	return string(b)
}
