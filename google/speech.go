package google

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"maps"
	"regexp"
	"slices"
	"strings"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

const (
	defaultSpeechVoice      = "Kore"
	defaultSpeechSampleRate = 24000
)

var (
	structuredSpeechFormats = map[string]string{
		"wav":         "AUDIO_WAV",
		"audio/wav":   "AUDIO_WAV",
		"pcm":         "AUDIO_L16",
		"audio/l16":   "AUDIO_L16",
		"mulaw":       "AUDIO_MULAW",
		"audio/mulaw": "AUDIO_MULAW",
		"alaw":        "AUDIO_ALAW",
		"audio/alaw":  "AUDIO_ALAW",
	}
	legacySpeechFormats = map[string]string{
		"wav": "AUDIO_WAV",
		"pcm": "AUDIO_L16",
	}
	mimeRateRegexp    = regexp.MustCompile(`;\s*rate=(\d+)`)
	pcmMimeTypeRegexp = regexp.MustCompile(`(?i)^audio/(?:l16|pcm)(?:;|$)`)
)

// GoogleSpeechInput summarizes the effective spoken transcript and whether a
// speech request attempts to use a custom voice. Mirrors getGoogleSpeechInput
// in @ai-sdk/google.
type GoogleSpeechInput struct {
	Text            string
	UsesCustomVoice bool
}

// GetGoogleSpeechInput inspects speech input without replacing provider option
// validation. When providerOptions["google"]["turns"] is a non-empty slice
// whose elements all carry string text, its concatenated text replaces text
// (even if empty). UsesCustomVoice reports whether voice starts with "voice_"
// or "voicekey_", or any multi-speaker voiceConfig contains a "voice" key.
func GetGoogleSpeechInput(text, voice string, providerOptions ProviderOptions) GoogleSpeechInput {
	googleOpts := providerOptions["google"]
	if googleOpts != nil {
		if turnTexts, ok := extractTurnTexts(googleOpts["turns"]); ok {
			text = strings.Join(turnTexts, "")
		}
	}

	usesCustomVoice := strings.HasPrefix(voice, "voice_") ||
		strings.HasPrefix(voice, "voicekey_") ||
		hasCustomSpeakerVoice(googleOpts)

	return GoogleSpeechInput{
		Text:            text,
		UsesCustomVoice: usesCustomVoice,
	}
}

func extractTurnTexts(raw any) ([]string, bool) {
	turns, ok := parseSpeechTurnsPresence(raw)
	if !ok {
		return nil, false
	}
	out := make([]string, len(turns))
	for i, t := range turns {
		out[i] = t.text
	}
	return out, true
}

func hasCustomSpeakerVoice(googleOpts map[string]any) bool {
	if googleOpts == nil {
		return false
	}
	cfg, ok := googleOpts["multiSpeakerVoiceConfig"].(map[string]any)
	if !ok || cfg == nil {
		return false
	}
	checkSpeaker := func(speaker map[string]any) bool {
		if speaker == nil {
			return false
		}
		vc, ok := speaker["voiceConfig"].(map[string]any)
		if !ok || vc == nil {
			return false
		}
		_, hasVoice := vc["voice"]
		return hasVoice
	}
	switch speakers := cfg["speakerVoiceConfigs"].(type) {
	case []any:
		for _, elem := range speakers {
			if speaker, ok := elem.(map[string]any); ok && checkSpeaker(speaker) {
				return true
			}
		}
	case []map[string]any:
		if slices.ContainsFunc(speakers, checkSpeaker) {
			return true
		}
	}
	return false
}

// usesStructuredSpeechModel reports whether modelID uses Gemini 3.8+ structured
// speech metadata/turns. Older Gemini 2.5 and 3.1 families require prompt-based
// directions.
func usesStructuredSpeechModel(modelID string) bool {
	id := normalizedGeminiModelName(modelID)
	return !strings.HasPrefix(id, "gemini-2.5-") &&
		!strings.HasPrefix(id, "gemini-3.1-")
}

// googleSpeechModel implements the Google Generative AI speech model interface.
type googleSpeechModel struct {
	provider *googleProvider
	modelID  string
}

// ModelID returns the model's ID string.
func (m *googleSpeechModel) ModelID() string { return m.modelID }

// Provider returns the provider name suffix.
func (m *googleSpeechModel) Provider() string { return m.provider.name + ".speech" }

// DoGenerate performs a speech synthesis call. It posts to :generateContent
// with responseModalities: ["AUDIO"] and speechConfig, preserves native WAV and
// raw non-WAV formats, and wraps legacy raw PCM in a WAV header when outputFormat
// is "wav".
func (m *googleSpeechModel) DoGenerate(ctx context.Context, opts SpeechGenerateOptions) (*SpeechGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}

	rawOpts := cloneProviderOptions(opts.ProviderOptions)
	vertexLike := isVertexLike(m.provider.baseURL, m.provider.useVertexAIHeaders, rawOpts)
	merged := mergeGoogleNamespaces(rawOpts, vertexLike)
	speechOpts, _ := speechModelOptionsFromProviderOptions(merged)
	usesStructuredSpeech := usesStructuredSpeechModel(m.modelID)

	var warnings []Warning
	if speechOpts.MultiSpeakerVoiceConfig != nil && opts.Voice != "" {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "voice with multiSpeakerVoiceConfig",
			Details: "voice is ignored when multiSpeakerVoiceConfig is set.",
		})
	}

	voiceName := defaultSpeechVoice
	if opts.Voice != "" && speechOpts.MultiSpeakerVoiceConfig == nil {
		voiceName = opts.Voice
	}

	input := GetGoogleSpeechInput(opts.Text, voiceName, ProviderOptions{"google": merged})
	if input.UsesCustomVoice {
		return nil, InvalidPromptError{
			Message: "Custom voices are not supported. Use a prebuilt voice instead.",
		}
	}

	parsedMeta, hasSpeechMetadata := parseSpeechMetadataPresence(merged["speechMetadata"])
	parsedTurns, hasTurns := parseSpeechTurnsPresence(merged["turns"])

	// Multi-speaker (provider option) takes precedence over single voice.
	languageCode := opts.Language
	if languageCode == "auto" {
		languageCode = ""
	}
	var speechConfig internal.APISpeechConfig
	if speechOpts.MultiSpeakerVoiceConfig != nil {
		svcs := make([]internal.APISpeakerVoiceConfig, len(speechOpts.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs))
		for i, svc := range speechOpts.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs {
			svcs[i] = internal.APISpeakerVoiceConfig{
				Speaker: svc.Speaker,
				VoiceConfig: internal.APIPrebuiltVoiceConfig{
					VoiceName: svc.VoiceConfig.VoiceName,
				},
			}
		}
		speechConfig = internal.APISpeechConfig{
			MultiSpeakerVoiceConfig: &internal.APIMultiSpeakerVoiceConfig{
				SpeakerVoiceConfigs: svcs,
			},
			LanguageCode: languageCode,
		}
	} else {
		speechConfig = internal.APISpeechConfig{
			VoiceConfig: &internal.APISingleVoiceConfig{
				PrebuiltVoiceConfig: internal.APIPrebuiltVoiceConfig{
					VoiceName: voiceName,
				},
			},
			LanguageCode: languageCode,
		}
	}

	var parts []internal.APIPart
	if usesStructuredSpeech {
		if hasTurns && hasSpeechMetadata {
			return nil, InvalidPromptError{
				Message: "Set speechMetadata on each turn when using turns.",
			}
		}
		if hasTurns && opts.Text != "" {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: "text",
				Details: "Google TTS turns replace the top-level text.",
			})
		}
		turnInputs := parsedTurns
		if !hasTurns {
			turnInputs = []parsedSpeechTurn{{text: opts.Text, meta: parsedMeta}}
		}
		parts = make([]internal.APIPart, 0, len(turnInputs))
		for _, turn := range turnInputs {
			hasStyle := turn.meta.hasStyle
			style := turn.meta.style
			if !hasStyle && opts.Instructions != "" {
				style = opts.Instructions
				hasStyle = true
			}
			hasSpeaker := turn.meta.hasSpeaker
			speaker := turn.meta.speaker

			if speechOpts.MultiSpeakerVoiceConfig != nil {
				matched := hasSpeaker && slices.ContainsFunc(
					speechOpts.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs,
					func(cfg SpeakerVoiceConfig) bool { return cfg.Speaker == speaker },
				)
				if !matched {
					return nil, InvalidPromptError{
						Message: "Every multi-speaker turn must specify a speechMetadata.speaker matching a configured speaker.",
					}
				}
			}

			part := internal.APIPart{Text: turn.text}
			if hasStyle || hasSpeaker {
				meta := map[string]any{}
				if hasStyle {
					meta["style"] = style
				}
				if hasSpeaker {
					meta["speaker"] = speaker
				}
				part.SpeechMetadata = meta
			}
			parts = append(parts, part)
		}
	} else {
		if hasTurns || hasSpeechMetadata {
			return nil, InvalidPromptError{
				Message: "Structured speech metadata and turns require Gemini 3.8 TTS.",
			}
		}
		promptText := opts.Text
		if opts.Instructions != "" {
			if speechOpts.MultiSpeakerVoiceConfig != nil {
				warnings = append(warnings, Warning{
					Type:    "unsupported",
					Feature: "instructions with multiSpeakerVoiceConfig",
					Details: "instructions is ignored when multiSpeakerVoiceConfig is set.",
				})
			} else {
				promptText = opts.Instructions + ": " + promptText
			}
		}
		parts = []internal.APIPart{{Text: promptText}}
	}

	if input.Text == "" {
		return nil, InvalidPromptError{
			Message: "Speech input must contain a non-empty transcript.",
		}
	}

	if opts.Speed != 0 && opts.Speed != 1.0 {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "speed",
			Details: "speed is not supported by the Google Generative AI API.",
		})
	}

	formats := legacySpeechFormats
	if usesStructuredSpeech {
		formats = structuredSpeechFormats
	}
	formatMimeType := "AUDIO_WAV"
	if opts.OutputFormat != "" {
		if mime, ok := formats[opts.OutputFormat]; ok {
			formatMimeType = mime
		} else {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: "outputFormat",
				Details: "Unsupported output format: " + opts.OutputFormat + ". Using wav instead.",
			})
		}
	} else if speechOpts.ResponseFormat != nil {
		// Respect an explicit providerOptions.google.responseFormat override so
		// raw PCM responses are not unexpectedly wrapped in a WAV header.
		formatMimeType = ""
		if audioFmt, ok := speechOpts.ResponseFormat["audio"].(map[string]any); ok {
			if mime, ok := audioFmt["mimeType"].(string); ok {
				formatMimeType = mime
			}
		}
	}

	genConfig := internal.APIGenerationConfig{
		ResponseModalities: []string{"AUDIO"},
		SpeechConfig:       &speechConfig,
	}
	if speechOpts.ResponseFormat != nil {
		genConfig.ResponseFormat = maps.Clone(speechOpts.ResponseFormat)
	} else if usesStructuredSpeech && opts.OutputFormat != "" {
		genConfig.ResponseFormat = map[string]any{
			"audio": map[string]any{
				"mimeType": formatMimeType,
			},
		}
	}

	body := internal.APIGenerateContentRequest{
		Contents: []internal.APIContent{
			{
				Role:  "user",
				Parts: parts,
			},
		},
		GenerationConfig: &genConfig,
	}
	bodyBytes, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	resp, err := m.provider.executeJSON(ctx, "/"+getModelPath(m.modelID)+":generateContent", bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}

	var genResp internal.APIGenerateContentResponse
	if err := json.Unmarshal(resp.Body, &genResp); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse generateContent response", Data: string(resp.Body)}
	}
	if len(genResp.Candidates) == 0 {
		return nil, &APICallError{
			Message:   "generateContent response missing candidates",
			Type:      "GOOGLE_SPEECH_GENERATION_ERROR",
			Retryable: false,
			Status:    resp.Status,
			Headers:   resp.Headers,
			RequestID: resp.RequestID,
			Body:      resp.Body,
		}
	}

	candidate := genResp.Candidates[0]
	if len(candidate.Content.Parts) == 0 {
		return nil, &APICallError{
			Message:   "generateContent candidate missing parts",
			Type:      "GOOGLE_SPEECH_GENERATION_ERROR",
			Retryable: false,
			Status:    resp.Status,
			Headers:   resp.Headers,
			RequestID: resp.RequestID,
			Body:      resp.Body,
		}
	}

	var audioData string
	var mimeType string
	for _, part := range candidate.Content.Parts {
		if part.InlineData != nil {
			audioData = part.InlineData.Data
			mimeType = part.InlineData.MimeType
			break
		}
	}
	if audioData == "" {
		return nil, &APICallError{
			Message:   "generateContent response missing audio data",
			Type:      "GOOGLE_SPEECH_GENERATION_ERROR",
			Retryable: false,
			Status:    resp.Status,
			Headers:   resp.Headers,
			RequestID: resp.RequestID,
			Body:      resp.Body,
		}
	}

	rawAudio, err := base64.StdEncoding.DecodeString(audioData)
	if err != nil {
		return nil, err
	}

	sampleRate := parseMimeRate(mimeType)
	if sampleRate == 0 {
		sampleRate = defaultSpeechSampleRate
	}

	// Older models return raw PCM, which needs a WAV container for default WAV
	// output. Gemini 3.8 returns WAV itself; adding another header corrupts it.
	isPcm := pcmMimeTypeRegexp.MatchString(mimeType) || (mimeType == "" && !usesStructuredSpeech)
	audio := rawAudio
	if formatMimeType == "AUDIO_WAV" && isPcm && len(rawAudio) > 0 && !isWAV(rawAudio) {
		audio = wrapWAVHeader(rawAudio, sampleRate)
	}

	if formatMimeType == "AUDIO_L16" && len(rawAudio) > 0 && !usesStructuredSpeech {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "outputFormat:pcm",
			Details: "pcm output is returned raw; most clients require wav encoding.",
		})
	}

	providerMetadata := ProviderMetadata{
		"google": map[string]any{
			"mimeType":   mimeType,
			"sampleRate": sampleRate,
		},
	}

	return &SpeechGenerateResult{
		Audio:            audio,
		Warnings:         warnings,
		Usage:            convertGoogleUsage(genResp.UsageMetadata),
		ProviderMetadata: providerMetadata,
		Request:          RequestMetadata{Body: append([]byte(nil), bodyBytes...)},
		Response:         responseMetadata(resp.Headers, append([]byte(nil), resp.Body...), "", m.modelID),
	}, nil
}

type parsedSpeechMetadata struct {
	speaker    string
	hasSpeaker bool
	style      string
	hasStyle   bool
}

type parsedSpeechTurn struct {
	text string
	meta parsedSpeechMetadata
}

// parseSpeechMetadataPresence distinguishes explicit empty strings from omitted
// keys for map[string]any inputs (so {"style":""} can override instructions),
// while non-pointer SpeechMetadata structs treat "" as unset.
func parseSpeechMetadataPresence(raw any) (parsedSpeechMetadata, bool) {
	switch sm := raw.(type) {
	case *SpeechMetadata:
		if sm == nil {
			return parsedSpeechMetadata{}, false
		}
		return parsedSpeechMetadata{
			speaker:    sm.Speaker,
			hasSpeaker: sm.Speaker != "",
			style:      sm.Style,
			hasStyle:   sm.Style != "",
		}, true
	case SpeechMetadata:
		return parsedSpeechMetadata{
			speaker:    sm.Speaker,
			hasSpeaker: sm.Speaker != "",
			style:      sm.Style,
			hasStyle:   sm.Style != "",
		}, true
	case map[string]any:
		if sm == nil {
			return parsedSpeechMetadata{}, false
		}
		var out parsedSpeechMetadata
		if s, ok := sm["speaker"].(string); ok {
			out.speaker = s
			out.hasSpeaker = true
		}
		if s, ok := sm["style"].(string); ok {
			out.style = s
			out.hasStyle = true
		}
		return out, true
	default:
		return parsedSpeechMetadata{}, false
	}
}

func parseSpeechTurnsPresence(raw any) ([]parsedSpeechTurn, bool) {
	switch turns := raw.(type) {
	case []SpeechTurn:
		if len(turns) == 0 {
			return nil, false
		}
		out := make([]parsedSpeechTurn, len(turns))
		for i, t := range turns {
			meta, _ := parseSpeechMetadataPresence(t.SpeechMetadata)
			out[i] = parsedSpeechTurn{text: t.Text, meta: meta}
		}
		return out, true
	case []map[string]any:
		if len(turns) == 0 {
			return nil, false
		}
		out := make([]parsedSpeechTurn, 0, len(turns))
		for _, m := range turns {
			if m == nil {
				return nil, false
			}
			text, ok := m["text"].(string)
			if !ok {
				return nil, false
			}
			meta, _ := parseSpeechMetadataPresence(m["speechMetadata"])
			out = append(out, parsedSpeechTurn{text: text, meta: meta})
		}
		return out, true
	case []any:
		if len(turns) == 0 {
			return nil, false
		}
		out := make([]parsedSpeechTurn, 0, len(turns))
		for _, elem := range turns {
			m, ok := elem.(map[string]any)
			if !ok || m == nil {
				return nil, false
			}
			text, ok := m["text"].(string)
			if !ok {
				return nil, false
			}
			meta, _ := parseSpeechMetadataPresence(m["speechMetadata"])
			out = append(out, parsedSpeechTurn{text: text, meta: meta})
		}
		return out, true
	default:
		return nil, false
	}
}

// speechModelOptionsFromProviderOptions parses the typed SpeechModelOptions view
// from the merged google provider-options namespace. The list of recognized keys
// is returned so callers can strip them before forwarding passthrough keys.
func speechModelOptionsFromProviderOptions(merged map[string]any) (SpeechModelOptions, []string) {
	out := SpeechModelOptions{}
	var recognized []string
	if merged == nil {
		return out, recognized
	}
	if v, ok := merged["multiSpeakerVoiceConfig"]; ok {
		if m, ok := v.(map[string]any); ok {
			if svcs := parseSpeakerVoiceConfigs(m["speakerVoiceConfigs"]); svcs != nil {
				out.MultiSpeakerVoiceConfig = &MultiSpeakerVoiceConfig{SpeakerVoiceConfigs: svcs}
			}
		}
		recognized = append(recognized, "multiSpeakerVoiceConfig")
	}
	if v, ok := merged["speechMetadata"]; ok {
		if meta, ok := parseSpeechMetadataPresence(v); ok {
			out.SpeechMetadata = &SpeechMetadata{
				Speaker: meta.speaker,
				Style:   meta.style,
			}
			recognized = append(recognized, "speechMetadata")
		}
	}
	if v, ok := merged["turns"]; ok {
		if turns, ok := parseSpeechTurnsPresence(v); ok {
			out.Turns = make([]SpeechTurn, len(turns))
			for i, t := range turns {
				st := SpeechTurn{Text: t.text}
				if t.meta.hasSpeaker || t.meta.hasStyle {
					st.SpeechMetadata = &SpeechMetadata{
						Speaker: t.meta.speaker,
						Style:   t.meta.style,
					}
				}
				out.Turns[i] = st
			}
			recognized = append(recognized, "turns")
		}
	}
	if v, ok := merged["responseFormat"]; ok {
		if m, ok := v.(map[string]any); ok {
			out.ResponseFormat = maps.Clone(m)
			recognized = append(recognized, "responseFormat")
		}
	}
	return out, recognized
}

func parseSpeakerVoiceConfigs(raw any) []SpeakerVoiceConfig {
	parseElem := func(elemMap map[string]any) SpeakerVoiceConfig {
		svc := SpeakerVoiceConfig{}
		if s, ok := elemMap["speaker"].(string); ok {
			svc.Speaker = s
		}
		if vcMap, ok := elemMap["voiceConfig"].(map[string]any); ok {
			if pvc, ok := vcMap["prebuiltVoiceConfig"].(map[string]any); ok {
				if vn, ok := pvc["voiceName"].(string); ok {
					svc.VoiceConfig.VoiceName = vn
				}
			} else if vn, ok := vcMap["voiceName"].(string); ok {
				svc.VoiceConfig.VoiceName = vn
			}
		}
		return svc
	}
	switch arr := raw.(type) {
	case []any:
		svcs := make([]SpeakerVoiceConfig, 0, len(arr))
		for _, elem := range arr {
			if elemMap, ok := elem.(map[string]any); ok {
				svcs = append(svcs, parseElem(elemMap))
			}
		}
		return svcs
	case []map[string]any:
		svcs := make([]SpeakerVoiceConfig, 0, len(arr))
		for _, elemMap := range arr {
			svcs = append(svcs, parseElem(elemMap))
		}
		return svcs
	default:
		return nil
	}
}

// isWAV reports whether data begins with a RIFF....WAVE container header.
func isWAV(data []byte) bool {
	return len(data) >= 12 && string(data[0:4]) == "RIFF" && string(data[8:12]) == "WAVE"
}

// wrapWAVHeader prepends a 44-byte WAV header to raw PCM audio data.
// The header encodes pcm/s16le/mono at the given sampleRate. If pcmData is
// already a RIFF/WAVE container, a copy is returned unchanged to avoid
// double-wrapping.
func wrapWAVHeader(pcmData []byte, sampleRate int) []byte {
	if isWAV(pcmData) {
		return slices.Clone(pcmData)
	}
	const (
		wavHeaderSize = 44
		numChannels   = 1
		bitsPerSample = 16
		blockAlign    = numChannels * bitsPerSample / 8
	)
	dataSize := len(pcmData)
	bytesPerSec := sampleRate * numChannels * bitsPerSample / 8

	header := make([]byte, wavHeaderSize)
	// RIFF chunk descriptor
	copy(header[0:4], "RIFF")
	binary.LittleEndian.PutUint32(header[4:8], uint32(wavHeaderSize+dataSize-8))
	copy(header[8:12], "WAVE")
	// fmt sub-chunk
	copy(header[12:16], "fmt ")
	binary.LittleEndian.PutUint32(header[16:20], 16) // subchunk1Size
	binary.LittleEndian.PutUint16(header[20:22], 1)  // audioFormat (PCM)
	binary.LittleEndian.PutUint16(header[22:24], uint16(numChannels))
	binary.LittleEndian.PutUint32(header[24:28], uint32(sampleRate))
	binary.LittleEndian.PutUint32(header[28:32], uint32(bytesPerSec))
	binary.LittleEndian.PutUint16(header[32:34], uint16(blockAlign))
	binary.LittleEndian.PutUint16(header[34:36], uint16(bitsPerSample))
	// data sub-chunk
	copy(header[36:40], "data")
	binary.LittleEndian.PutUint32(header[40:44], uint32(dataSize))

	out := make([]byte, wavHeaderSize+dataSize)
	copy(out, header)
	copy(out[wavHeaderSize:], pcmData)
	return out
}

// parseMimeRate extracts the sample rate from a MIME type string such as
// "audio/L16;rate=24000" or "audio/mulaw; rate=24000; channels=1". Returns 0 if
// no rate is found.
func parseMimeRate(mime string) int {
	if mime == "" {
		return 0
	}
	m := mimeRateRegexp.FindStringSubmatch(mime)
	if m == nil {
		return 0
	}
	var rate int
	for _, c := range m[1] {
		rate = rate*10 + int(c-'0')
	}
	return rate
}
