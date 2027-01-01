package openrouter

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func newTestProvider(t *testing.T, f Fetcher, extraBody map[string]any) *openRouterProvider {
	t.Helper()
	p := CreateOpenRouter(ProviderSettings{
		APIKey:    "test-key",
		Fetch:     f,
		ExtraBody: extraBody,
		Retry:     &RetryOptions{MaxRetries: 0},
	})
	return p.(*openRouterProvider)
}

func TestTranscriptionModelIdentity(t *testing.T) {
	p := newTestProvider(t, &fakeFetcher{}, nil)
	m := newTranscriptionModel(p, "openai/whisper-1", TranscriptionOptions{})
	if got := m.ModelID(); got != "openai/whisper-1" {
		t.Fatalf("ModelID() = %q, want %q", got, "openai/whisper-1")
	}
	if got := m.Provider(); got != "openrouter.transcription" {
		t.Fatalf("Provider() = %q, want %q", got, "openrouter.transcription")
	}
}

func TestTranscriptionDefaultJSONAudio(t *testing.T) {
	audioBytes := []byte{1, 2, 3, 4}
	const audioBase64 = "AQIDBA=="

	var capturedURL string
	var capturedBody map[string]any
	var capturedAuth string

	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedURL = req.URL.String()
		capturedBody = body
		capturedAuth = req.Header.Get("Authorization")
		return jsonResp(http.StatusOK, `{"text":"Hello world.","usage":{"seconds":1.5,"cost":0.0001}}`), nil
	}}

	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "openai/gpt-4o-transcribe", TranscriptionOptions{})
	res, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:     audioBytes,
		MediaType: "audio/mpeg",
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}

	if capturedURL != "https://openrouter.ai/api/v1/audio/transcriptions" {
		t.Fatalf("url = %q", capturedURL)
	}
	if capturedAuth != "Bearer test-key" {
		t.Fatalf("auth = %q", capturedAuth)
	}
	wantBody := map[string]any{
		"model": "openai/gpt-4o-transcribe",
		"input_audio": map[string]any{
			"data":   audioBase64,
			"format": "mp3",
		},
	}
	if !reflect.DeepEqual(capturedBody, wantBody) {
		t.Fatalf("body = %#v, want %#v", capturedBody, wantBody)
	}

	if res.Text != "Hello world." {
		t.Fatalf("Text = %q", res.Text)
	}
	if res.Segments == nil || len(res.Segments) != 0 {
		t.Fatalf("Segments = %#v, want non-nil empty slice", res.Segments)
	}
	if res.Words != nil {
		t.Fatalf("Words = %#v, want nil", res.Words)
	}
	if res.Duration == nil || *res.Duration != 1.5 {
		t.Fatalf("Duration = %v, want 1.5", res.Duration)
	}
	wantUsage := map[string]any{"seconds": 1.5, "cost": 0.0001}
	if !reflect.DeepEqual(res.Usage, wantUsage) {
		t.Fatalf("Usage = %#v, want %#v", res.Usage, wantUsage)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want empty", res.Warnings)
	}
	orMeta, _ := res.ProviderMetadata["openrouter"].(map[string]any)
	wantMeta := map[string]any{"generationId": nil, "cost": 0.0001}
	if !reflect.DeepEqual(orMeta, wantMeta) {
		t.Fatalf("providerMetadata.openrouter = %#v, want %#v", orMeta, wantMeta)
	}
	if res.Response.ModelID != "openai/gpt-4o-transcribe" {
		t.Fatalf("Response.ModelID = %q", res.Response.ModelID)
	}
	if len(res.Request.Body) == 0 || len(res.Response.RawBody) == 0 {
		t.Fatalf("expected non-empty request/response raw bodies")
	}
}

func TestTranscriptionBase64Passthrough(t *testing.T) {
	const audioBase64 = "AQIDBA=="
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		return jsonResp(http.StatusOK, `{"text":"hi"}`), nil
	}}

	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "openai/whisper-1", TranscriptionOptions{})
	_, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		AudioBase64: audioBase64,
		MediaType:   "audio/wav",
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}

	wantInput := map[string]any{"data": audioBase64, "format": "wav"}
	if !reflect.DeepEqual(capturedBody["input_audio"], wantInput) {
		t.Fatalf("input_audio = %#v, want %#v", capturedBody["input_audio"], wantInput)
	}
}

func TestTranscriptionVerboseJSONSegmentsWordsAndMetadata(t *testing.T) {
	const verboseResp = `{
		"text": "Hello world.",
		"language": "en",
		"duration": 1.5,
		"usage": {"seconds": 1.5, "cost": 0.0001},
		"segments": [{"id": 0, "start": 0, "end": 1.5, "text": "Hello world."}],
		"words": [
			{"word": "Hello", "start": 0, "end": 0.6, "speaker": 0, "speaker_label": "A"},
			{"word": "(laughs)", "start": 0.6, "end": 0.8, "type": "audio_event"},
			{"word": "world.", "start": 0.8, "end": 1.5, "type": "word", "speaker": 1, "speaker_label": "B"}
		]
	}`

	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		resp := jsonResp(http.StatusOK, verboseResp)
		resp.Header.Set("X-Generation-Id", "gen-stt-123")
		return resp, nil
	}}

	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "openai/whisper-1", TranscriptionOptions{})
	res, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:                  []byte{1, 2, 3, 4},
		MediaType:              "audio/wav",
		TimestampGranularities: []string{"word", "segment"},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}

	if capturedBody["response_format"] != "verbose_json" {
		t.Fatalf("response_format = %#v, want verbose_json", capturedBody["response_format"])
	}
	if !reflect.DeepEqual(capturedBody["timestamp_granularities"], []any{"word", "segment"}) {
		t.Fatalf("timestamp_granularities = %#v", capturedBody["timestamp_granularities"])
	}
	if res.Language != "en" {
		t.Fatalf("Language = %q, want en", res.Language)
	}
	wantSegments := []TranscriptionSegment{
		{Text: "Hello world.", StartSecond: 0, EndSecond: 1.5},
	}
	if !reflect.DeepEqual(res.Segments, wantSegments) {
		t.Fatalf("Segments = %#v, want %#v", res.Segments, wantSegments)
	}
	wantWords := []TranscriptionSegment{
		{Text: "Hello", StartSecond: 0, EndSecond: 0.6},
		{Text: "world.", StartSecond: 0.8, EndSecond: 1.5},
	}
	if !reflect.DeepEqual(res.Words, wantWords) {
		t.Fatalf("Words = %#v, want %#v", res.Words, wantWords)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want empty", res.Warnings)
	}

	orMeta := res.ProviderMetadata["openrouter"].(map[string]any)
	if orMeta["generationId"] != "gen-stt-123" {
		t.Fatalf("generationId = %#v", orMeta["generationId"])
	}
	if orMeta["cost"] != 0.0001 {
		t.Fatalf("cost = %#v", orMeta["cost"])
	}
	rawWords, ok := orMeta["words"].([]map[string]any)
	if !ok || len(rawWords) != 3 {
		t.Fatalf("raw words = %#v, want 3 raw word entries", orMeta["words"])
	}
	if rawWords[1]["type"] != "audio_event" || rawWords[0]["speaker_label"] != "A" {
		t.Fatalf("raw words did not preserve passthrough fields: %#v", rawWords)
	}
	if res.Response.ID != "gen-stt-123" {
		t.Fatalf("Response.ID = %q", res.Response.ID)
	}
}

func TestTranscriptionEmptyGranularitiesAndMissingWarnings(t *testing.T) {
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		return jsonResp(http.StatusOK, `{"text":"hi"}`), nil
	}}

	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "openai/whisper-1", TranscriptionOptions{})

	// Empty slice should omit response_format and timestamp_granularities.
	res, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:                  []byte{1, 2, 3, 4},
		MediaType:              "audio/wav",
		TimestampGranularities: []string{},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if _, ok := capturedBody["response_format"]; ok {
		t.Fatalf("unexpected response_format in body: %#v", capturedBody)
	}
	if _, ok := capturedBody["timestamp_granularities"]; ok {
		t.Fatalf("unexpected timestamp_granularities in body: %#v", capturedBody)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want empty", res.Warnings)
	}

	// Requesting word and segment when response omits both emits two warnings.
	res, err = m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:                  []byte{1, 2, 3, 4},
		MediaType:              "audio/wav",
		TimestampGranularities: []string{"word", "segment"},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	wantWarnings := []Warning{
		{Type: "unsupported", Message: "openai/whisper-1 did not return word-level timestamps."},
		{Type: "unsupported", Message: "openai/whisper-1 did not return segment-level timestamps."},
	}
	if !reflect.DeepEqual(res.Warnings, wantWarnings) {
		t.Fatalf("Warnings = %#v, want %#v", res.Warnings, wantWarnings)
	}
}

func TestTranscriptionProviderOptionsExtraBodyAndRoutingMerge(t *testing.T) {
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		return jsonResp(http.StatusOK, `{"text":"hi","segments":[],"words":[]}`), nil
	}}

	// Provider options override derived fields.
	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "deepgram/nova-3", TranscriptionOptions{})
	_, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:                  []byte{1, 2, 3, 4},
		MediaType:              "audio/wav",
		TimestampGranularities: []string{"word"},
		ProviderOptions: ProviderOptions{
			"openrouter": {
				"language":                "en",
				"diarize":                 true,
				"keyterms":                []string{"OpenRouter"},
				"temperature":             0,
				"timestamp_granularities": []string{"segment"},
				"provider":                map[string]any{"only": []string{"deepgram"}},
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	wantBody := map[string]any{
		"model":                   "deepgram/nova-3",
		"input_audio":             map[string]any{"data": "AQIDBA==", "format": "wav"},
		"response_format":         "verbose_json",
		"language":                "en",
		"diarize":                 true,
		"keyterms":                []any{"OpenRouter"},
		"temperature":             float64(0),
		"timestamp_granularities": []any{"segment"},
		"provider":                map[string]any{"only": []any{"deepgram"}},
	}
	if !reflect.DeepEqual(capturedBody, wantBody) {
		t.Fatalf("body = %#v, want %#v", capturedBody, wantBody)
	}

	// Diarize from provider extraBody triggers verbose_json; model extraBody can
	// override diarize: false and set timestamp_granularities.
	p2 := newTestProvider(t, f, map[string]any{"diarize": true, "session_id": "session-1"})
	m2 := newTranscriptionModel(p2, "elevenlabs/scribe-v2", TranscriptionOptions{})
	_, err = m2.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:     []byte{1, 2, 3, 4},
		MediaType: "audio/wav",
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if capturedBody["diarize"] != true || capturedBody["response_format"] != "verbose_json" {
		t.Fatalf("expected diarize=true + verbose_json, got %#v", capturedBody)
	}

	m3 := newTranscriptionModel(p2, "openai/whisper-1", TranscriptionOptions{
		User:     "user-1",
		Provider: &ImageProviderRouting{Order: []string{"openai"}, AllowFallbacks: new(false)},
		ExtraBody: map[string]any{
			"diarize":                 false,
			"timestamp_granularities": []string{"segment"},
		},
	})
	_, err = m3.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:                  []byte{1, 2, 3, 4},
		MediaType:              "audio/wav",
		TimestampGranularities: []string{"word"},
		ProviderOptions: ProviderOptions{
			"openrouter": {
				"provider": map[string]any{"order": []string{"groq"}},
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if capturedBody["user"] != "user-1" || capturedBody["session_id"] != "session-1" {
		t.Fatalf("settings/extraBody merge failed: %#v", capturedBody)
	}
	if capturedBody["diarize"] != false || capturedBody["response_format"] != "verbose_json" {
		t.Fatalf("expected diarize=false + verbose_json, got %#v", capturedBody)
	}
	if !reflect.DeepEqual(capturedBody["timestamp_granularities"], []any{"segment"}) {
		t.Fatalf("timestamp_granularities = %#v", capturedBody["timestamp_granularities"])
	}
	wantProvider := map[string]any{
		"order":           []any{"groq"},
		"allow_fallbacks": false,
	}
	if !reflect.DeepEqual(capturedBody["provider"], wantProvider) {
		t.Fatalf("provider = %#v, want %#v", capturedBody["provider"], wantProvider)
	}

	// Explicit nil runtime provider clears configured routing.
	_, err = m3.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:     []byte{1, 2, 3, 4},
		MediaType: "audio/wav",
		ProviderOptions: ProviderOptions{
			"openrouter": {"provider": nil},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if _, ok := capturedBody["provider"]; ok {
		t.Fatalf("expected nil runtime provider to clear routing, got %#v", capturedBody["provider"])
	}
}

func TestTranscriptionErrors(t *testing.T) {
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		return jsonResp(http.StatusBadRequest, `{"error":{"message":"bad audio","code":400}}`), nil
	}}
	p := newTestProvider(t, f, nil)
	m := newTranscriptionModel(p, "openai/whisper-1", TranscriptionOptions{})
	_, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:     []byte{1, 2, 3, 4},
		MediaType: "audio/wav",
	})
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("err = %T (%v), want *APICallError", err, err)
	}
	if apiErr.StatusCode != http.StatusBadRequest || !strings.Contains(apiErr.Message, "bad audio") {
		t.Fatalf("apiErr = %+v", apiErr)
	}

	// Missing required text field returns InvalidResponseDataError.
	fInvalid := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		return jsonResp(http.StatusOK, `{"language":"en"}`), nil
	}}
	mInvalid := newTranscriptionModel(newTestProvider(t, fInvalid, nil), "openai/whisper-1", TranscriptionOptions{})
	_, err = mInvalid.DoGenerate(t.Context(), TranscriptionGenerateOptions{
		Audio:     []byte{1, 2, 3, 4},
		MediaType: "audio/wav",
	})
	if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
		t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
	}

	// Missing model ID returns ErrMissingModelID.
	mEmpty := newTranscriptionModel(p, "", TranscriptionOptions{})
	_, err = mEmpty.DoGenerate(t.Context(), TranscriptionGenerateOptions{})
	if !errors.Is(err, ErrMissingModelID) {
		t.Fatalf("err = %v, want ErrMissingModelID", err)
	}
}

func TestTranscriptionMediaTypeToAudioFormat(t *testing.T) {
	cases := []struct {
		mediaType string
		want      string
	}{
		{"audio/mpeg", "mp3"},
		{"audio/mpga", "mp3"},
		{"audio/mp3", "mp3"},
		{"audio/wav", "wav"},
		{"audio/x-wav", "wav"},
		{"audio/wave", "wav"},
		{"audio/vnd.wave", "wav"},
		{"audio/mp4", "m4a"},
		{"audio/x-m4a", "m4a"},
		{"audio/flac", "flac"},
		{"audio/ogg", "ogg"},
		{"audio/vorbis", "ogg"},
		{"audio/webm", "webm"},
		{"audio/aac", "aac"},
		{"audio/pcm;rate=16000", "pcm"},
		{" AUDIO/X-WAV ; codecs=1 ", "wav"},
	}
	for _, tc := range cases {
		if got := MediaTypeToAudioFormat(tc.mediaType); got != tc.want {
			t.Errorf("MediaTypeToAudioFormat(%q) = %q, want %q", tc.mediaType, got, tc.want)
		}
	}
}

func TestSpeechModelIdentity(t *testing.T) {
	p := newTestProvider(t, &fakeFetcher{}, nil)
	m := newSpeechModel(p, "hexgrad/kokoro-82m", SpeechOptions{})
	if got := m.ModelID(); got != "hexgrad/kokoro-82m" {
		t.Fatalf("ModelID() = %q, want %q", got, "hexgrad/kokoro-82m")
	}
	if got := m.Provider(); got != "openrouter.speech" {
		t.Fatalf("Provider() = %q, want %q", got, "openrouter.speech")
	}
}

func TestSpeechGenerateReturnsRawAudioBytes(t *testing.T) {
	audioBytes := []byte{0xff, 0xf3, 0x01, 0x02}
	var capturedURL string
	var capturedBody map[string]any
	var capturedCustomHeader string

	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedURL = req.URL.String()
		capturedBody = body
		capturedCustomHeader = req.Header.Get("X-Custom")
		h := http.Header{}
		h.Set("Content-Type", "audio/mpeg")
		h.Set("X-Generation-Id", "gen-tts-123")
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     h,
			Body:       io.NopCloser(bytes.NewReader(audioBytes)),
		}, nil
	}}

	p := newTestProvider(t, f, nil)
	m := newSpeechModel(p, "hexgrad/kokoro-82m", SpeechOptions{})
	res, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:         "Hello world",
		Voice:        "af_heart",
		OutputFormat: "mp3",
		Instructions: "Speak slowly",
		Speed:        new(1.25),
		Headers:      http.Header{"X-Custom": {"val"}},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}

	if capturedURL != "https://openrouter.ai/api/v1/audio/speech" {
		t.Fatalf("url = %q", capturedURL)
	}
	if capturedCustomHeader != "val" {
		t.Fatalf("X-Custom = %q", capturedCustomHeader)
	}
	wantBody := map[string]any{
		"model":           "hexgrad/kokoro-82m",
		"input":           "Hello world",
		"voice":           "af_heart",
		"response_format": "mp3",
		"instructions":    "Speak slowly",
		"speed":           1.25,
	}
	if !reflect.DeepEqual(capturedBody, wantBody) {
		t.Fatalf("body = %#v, want %#v", capturedBody, wantBody)
	}
	if !bytes.Equal(res.Audio, audioBytes) {
		t.Fatalf("Audio = %x, want %x", res.Audio, audioBytes)
	}
	if res.MediaType != "audio/mpeg" {
		t.Fatalf("MediaType = %q, want audio/mpeg", res.MediaType)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want empty", res.Warnings)
	}
	if res.Response.Headers.Get("Content-Type") != "audio/mpeg" {
		t.Fatalf("Response Content-Type = %q", res.Response.Headers.Get("Content-Type"))
	}
	if res.Response.ModelID != "hexgrad/kokoro-82m" || res.Response.ID != "gen-tts-123" {
		t.Fatalf("Response = %+v", res.Response)
	}
	orMeta, _ := res.ProviderMetadata["openrouter"].(map[string]any)
	if !reflect.DeepEqual(orMeta, map[string]any{"generationId": "gen-tts-123"}) {
		t.Fatalf("providerMetadata.openrouter = %#v", orMeta)
	}
	var reqBody map[string]any
	if err := json.Unmarshal(res.Request.Body, &reqBody); err != nil {
		t.Fatalf("Request.Body invalid JSON: %v", err)
	}
	if !reflect.DeepEqual(reqBody, wantBody) {
		t.Fatalf("Request.Body = %#v, want %#v", reqBody, wantBody)
	}
}

func TestSpeechOmitsUnsetOptionsAndWarnsOnLanguage(t *testing.T) {
	audioBytes := []byte{0x01, 0x02}
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"audio/pcm; rate=24000"}},
			Body:       io.NopCloser(bytes.NewReader(audioBytes)),
		}, nil
	}}

	p := newTestProvider(t, f, nil)
	m := newSpeechModel(p, "hexgrad/kokoro-82m", SpeechOptions{})

	res, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "Hello"})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	wantMinimal := map[string]any{
		"model": "hexgrad/kokoro-82m",
		"input": "Hello",
	}
	if !reflect.DeepEqual(capturedBody, wantMinimal) {
		t.Fatalf("body = %#v, want %#v", capturedBody, wantMinimal)
	}
	if res.MediaType != "audio/pcm" {
		t.Fatalf("MediaType = %q, want audio/pcm", res.MediaType)
	}
	orMeta, _ := res.ProviderMetadata["openrouter"].(map[string]any)
	if !reflect.DeepEqual(orMeta, map[string]any{"generationId": nil}) {
		t.Fatalf("providerMetadata.openrouter = %#v, want generationId=nil", orMeta)
	}

	resLang, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:     "Hola",
		Language: "es",
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if _, ok := capturedBody["language"]; ok {
		t.Fatalf("language should not be sent in request body: %#v", capturedBody)
	}
	wantWarnings := []Warning{
		{
			Type:    "unsupported",
			Message: "OpenRouter speech generation has no language parameter; the language is inferred from the input text.",
		},
	}
	if !reflect.DeepEqual(resLang.Warnings, wantWarnings) {
		t.Fatalf("Warnings = %#v, want %#v", resLang.Warnings, wantWarnings)
	}
}

func TestSpeechMergesSettingsExtraBodyProviderOptionsAndRouting(t *testing.T) {
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedBody = body
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"audio/pcm"}},
			Body:       io.NopCloser(bytes.NewReader([]byte{0x00, 0x01})),
		}, nil
	}}

	p := newTestProvider(t, f, map[string]any{"session_id": "session-1"})
	m := newSpeechModel(p, "google/gemini-3.1-flash-tts-preview", SpeechOptions{
		User:     "user-1",
		Provider: &ImageProviderRouting{Order: []string{"google"}, AllowFallbacks: new(false)},
	})
	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:  "Hello",
		Voice: "Kore",
		ProviderOptions: ProviderOptions{
			"openrouter": {
				"response_format": "pcm",
				"provider":        map[string]any{"order": []string{"google-ai-studio"}},
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	wantBody := map[string]any{
		"model":           "google/gemini-3.1-flash-tts-preview",
		"input":           "Hello",
		"voice":           "Kore",
		"user":            "user-1",
		"session_id":      "session-1",
		"response_format": "pcm",
		"provider": map[string]any{
			"order":           []any{"google-ai-studio"},
			"allow_fallbacks": false,
		},
	}
	if !reflect.DeepEqual(capturedBody, wantBody) {
		t.Fatalf("body = %#v, want %#v", capturedBody, wantBody)
	}

	// Explicit nil runtime provider clears configured routing.
	_, err = m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text: "Hello",
		ProviderOptions: ProviderOptions{
			"openrouter": {"provider": nil},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate() error = %v", err)
	}
	if _, ok := capturedBody["provider"]; ok {
		t.Fatalf("expected nil runtime provider to clear routing, got %#v", capturedBody["provider"])
	}
}

func TestSpeechErrors(t *testing.T) {
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		return jsonResp(http.StatusBadRequest, `{"error":{"message":"An explicit voice is required","code":400}}`), nil
	}}
	p := newTestProvider(t, f, nil)
	m := newSpeechModel(p, "hexgrad/kokoro-82m", SpeechOptions{})
	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "Hello"})
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("err = %T (%v), want *APICallError", err, err)
	}
	if apiErr.StatusCode != http.StatusBadRequest || !strings.Contains(apiErr.Message, "An explicit voice is required") {
		t.Fatalf("apiErr = %+v", apiErr)
	}

	// HTTP 200 with JSON error envelope is also surfaced as *APICallError.
	f200Err := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		return jsonResp(http.StatusOK, `{"error":{"message":"upstream tts failure","code":502}}`), nil
	}}
	m200Err := newSpeechModel(newTestProvider(t, f200Err, nil), "hexgrad/kokoro-82m", SpeechOptions{})
	_, err = m200Err.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "Hello"})
	apiErr, ok = errors.AsType[*APICallError](err)
	if !ok || !strings.Contains(apiErr.Message, "upstream tts failure") {
		t.Fatalf("err = %T (%v), want *APICallError with upstream tts failure", err, err)
	}

	// Missing model ID returns ErrMissingModelID.
	mEmpty := newSpeechModel(p, "", SpeechOptions{})
	_, err = mEmpty.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "Hello"})
	if !errors.Is(err, ErrMissingModelID) {
		t.Fatalf("err = %v, want ErrMissingModelID", err)
	}
}
