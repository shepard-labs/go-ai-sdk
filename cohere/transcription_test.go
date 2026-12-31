package cohere

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"reflect"
	"sync/atomic"
	"testing"
)

type parsedMultipart struct {
	partOrder       []string
	fields          map[string][]string
	fileName        string
	fileContentType string
	fileData        []byte
}

func parseMultipartRequest(t *testing.T, req *http.Request, body []byte) parsedMultipart {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(req.Header.Get("Content-Type"))
	if err != nil {
		t.Fatalf("parse Content-Type %q: %v", req.Header.Get("Content-Type"), err)
	}
	if mediaType != "multipart/form-data" {
		t.Fatalf("Content-Type media type = %q, want multipart/form-data", mediaType)
	}
	boundary := params["boundary"]
	if boundary == "" {
		t.Fatal("missing multipart boundary")
	}

	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	out := parsedMultipart{
		fields: map[string][]string{},
	}
	for {
		p, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("read multipart part: %v", err)
		}
		data, err := io.ReadAll(p)
		if err != nil {
			t.Fatalf("read part %q: %v", p.FormName(), err)
		}
		name := p.FormName()
		out.partOrder = append(out.partOrder, name)
		if name == "file" {
			out.fileName = p.FileName()
			out.fileContentType = p.Header.Get("Content-Type")
			out.fileData = data
		} else {
			out.fields[name] = append(out.fields[name], string(data))
		}
	}
	return out
}

func TestTranscriptionTranscribe20DefaultsAndVerboseResponse(t *testing.T) {
	for _, modelID := range []string{ModelCohereTranscribe20, ModelCohereTranscribe20Nano} {
		t.Run(modelID, func(t *testing.T) {
			rawResp := `{"text":"Hello world","language":"auto","duration":2.5,"words":[{"word":"Hello","start":0.1,"end":0.4},{"word":"world","start":0.5,"end":0.9}]}`
			fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, rawResp)}}
			p := CreateCohere(ProviderSettings{
				BaseURL: "https://example.test/v2/",
				APIKey:  "test-key",
				Fetch:   fetch,
				Retry:   &RetryOptions{MaxRetries: 0},
			})

			model := p.TranscriptionModel(modelID)
			if model.ModelID() != modelID || model.Provider() != "cohere.transcription" {
				t.Fatalf("model metadata = (%q, %q)", model.ModelID(), model.Provider())
			}
			if alias := p.Transcription(modelID); alias.ModelID() != modelID || alias.Provider() != "cohere.transcription" {
				t.Fatalf("alias metadata = (%q, %q)", alias.ModelID(), alias.Provider())
			}

			audioBytes := []byte("fake-mp3-audio-payload")
			res, err := model.DoGenerate(t.Context(), TranscriptionOptions{
				Audio:     audioBytes,
				MediaType: "audio/mpeg",
			})
			if err != nil {
				t.Fatalf("DoGenerate error: %v", err)
			}

			if len(fetch.requests) != 1 {
				t.Fatalf("requests = %d, want 1", len(fetch.requests))
			}
			req := fetch.requests[0]
			if req.Method != http.MethodPost {
				t.Fatalf("method = %q, want POST", req.Method)
			}
			if req.URL.String() != "https://example.test/v2/audio/transcriptions" {
				t.Fatalf("url = %q", req.URL.String())
			}
			if req.Header.Get("Authorization") != "Bearer test-key" {
				t.Fatalf("Authorization = %q", req.Header.Get("Authorization"))
			}

			mp := parseMultipartRequest(t, req, fetch.bodies[0])
			if len(mp.partOrder) == 0 || mp.partOrder[len(mp.partOrder)-1] != "file" {
				t.Fatalf("file must be final multipart part, got order %v", mp.partOrder)
			}
			wantFields := map[string][]string{
				"model":           {modelID},
				"language":        {"auto"},
				"response_format": {"verbose_json"},
			}
			if !reflect.DeepEqual(mp.fields, wantFields) {
				t.Fatalf("multipart fields = %#v, want %#v", mp.fields, wantFields)
			}
			if !reflect.DeepEqual(res.Request.FormFields, wantFields) {
				t.Fatalf("Request.FormFields = %#v, want %#v", res.Request.FormFields, wantFields)
			}
			if mp.fileName != "audio.mp3" || mp.fileContentType != "audio/mpeg" || !bytes.Equal(mp.fileData, audioBytes) {
				t.Fatalf("file part = (name=%q, ct=%q, len=%d)", mp.fileName, mp.fileContentType, len(mp.fileData))
			}

			if res.Text != "Hello world" {
				t.Fatalf("Text = %q, want Hello world", res.Text)
			}
			// "auto" is echoed by Cohere and is not a detected language code.
			if res.Language != "" {
				t.Fatalf("Language = %q, want empty string for echoed auto", res.Language)
			}
			if res.Duration == nil || *res.Duration != 2.5 {
				t.Fatalf("Duration = %v, want 2.5", res.Duration)
			}
			if res.Segments == nil || len(res.Segments) != 0 {
				t.Fatalf("Segments = %#v, want non-nil empty slice", res.Segments)
			}
			wantWords := []TranscriptionSegment{
				{Text: "Hello", StartSecond: 0.1, EndSecond: 0.4},
				{Text: "world", StartSecond: 0.5, EndSecond: 0.9},
			}
			if !reflect.DeepEqual(res.Words, wantWords) {
				t.Fatalf("Words = %#v, want %#v", res.Words, wantWords)
			}
			if len(res.Warnings) != 0 {
				t.Fatalf("Warnings = %#v, want empty", res.Warnings)
			}
			if res.Response.ModelID != modelID {
				t.Fatalf("Response.ModelID = %q, want %q", res.Response.ModelID, modelID)
			}
			if res.Response.Timestamp == nil || res.Response.Timestamp.IsZero() {
				t.Fatalf("Response.Timestamp = %v, want non-zero", res.Response.Timestamp)
			}
			if res.Response.Headers.Get("x-request-id") != "rid" {
				t.Fatalf("Response.Headers = %#v", res.Response.Headers)
			}
			if string(res.Response.Body) != rawResp {
				t.Fatalf("Response.Body = %q, want %q", string(res.Response.Body), rawResp)
			}
		})
	}
}

func TestTranscriptionTranscribe20AllOptionsAndSegments(t *testing.T) {
	rawResp := `{"text":"Clean transcript","language":"en","duration":1.75,"segments":[{"text":"Clean transcript","start":0.0,"end":1.75}],"words":[{"word":"Clean","start":0.0,"end":0.6},{"word":"transcript","start":0.7,"end":1.75}]}`
	fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, rawResp)}}
	p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

	res, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
		Audio:                  []byte("wav-bytes"),
		MediaType:              "audio/wav",
		TimestampGranularities: []string{"word"},
		ProviderOptions: ProviderOptions{
			"cohere": {
				"language":       "en",
				"temperature":    0.25,
				"transcriptMode": "clean",
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate error: %v", err)
	}

	mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
	if mp.partOrder[len(mp.partOrder)-1] != "file" {
		t.Fatalf("file must be final multipart part, got order %v", mp.partOrder)
	}
	wantFields := map[string][]string{
		"model":                     {ModelCohereTranscribe20},
		"language":                  {"en"},
		"temperature":               {"0.25"},
		"transcript_mode":           {"clean"},
		"response_format":           {"verbose_json"},
		"timestamp_granularities[]": {"word"},
	}
	if !reflect.DeepEqual(mp.fields, wantFields) {
		t.Fatalf("multipart fields = %#v, want %#v", mp.fields, wantFields)
	}
	if !reflect.DeepEqual(res.Request.FormFields, wantFields) {
		t.Fatalf("Request.FormFields = %#v, want %#v", res.Request.FormFields, wantFields)
	}
	if res.Language != "en" {
		t.Fatalf("Language = %q, want en", res.Language)
	}
	wantSegments := []TranscriptionSegment{{Text: "Clean transcript", StartSecond: 0.0, EndSecond: 1.75}}
	if !reflect.DeepEqual(res.Segments, wantSegments) {
		t.Fatalf("Segments = %#v, want %#v", res.Segments, wantSegments)
	}
	if len(res.Words) != 2 || res.Words[0].Text != "Clean" || res.Words[1].Text != "transcript" {
		t.Fatalf("Words = %#v", res.Words)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want none", res.Warnings)
	}

	// Zero temperature must still be sent as "0".
	fetchZero := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"ok"}`)}}
	pZero := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetchZero, Retry: &RetryOptions{MaxRetries: 0}})
	resZero, err := pZero.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
		Audio:           []byte("x"),
		MediaType:       "audio/mpeg",
		ProviderOptions: ProviderOptions{"cohere": {"temperature": new(0.0)}},
	})
	if err != nil {
		t.Fatalf("zero temp error: %v", err)
	}
	mpZero := parseMultipartRequest(t, fetchZero.requests[0], fetchZero.bodies[0])
	if !reflect.DeepEqual(mpZero.fields["temperature"], []string{"0"}) {
		t.Fatalf("zero temperature field = %#v, want [\"0\"]", mpZero.fields["temperature"])
	}
	if !reflect.DeepEqual(resZero.Request.FormFields["temperature"], []string{"0"}) {
		t.Fatalf("Request.FormFields temperature = %#v, want [\"0\"]", resZero.Request.FormFields["temperature"])
	}
}

func TestTranscriptionLegacyModelsLanguageAndWarnings(t *testing.T) {
	for _, modelID := range []string{ModelCohereTranscribe032026, ModelCohereTranscribeArabic072026} {
		t.Run(modelID+"_missing_language", func(t *testing.T) {
			fetch := &mockFetcher{}
			p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
			_, err := p.TranscriptionModel(modelID).DoGenerate(t.Context(), TranscriptionOptions{
				Audio:     []byte("audio"),
				MediaType: "audio/mpeg",
			})
			invErr, ok := errors.AsType[InvalidArgumentError](err)
			if !ok {
				t.Fatalf("err = %T (%v), want InvalidArgumentError", err, err)
			}
			if invErr.Argument != "providerOptions" {
				t.Fatalf("Argument = %q, want providerOptions", invErr.Argument)
			}
			wantMsg := "providerOptions.cohere.language is required for " + modelID + ", which does not detect the language of the audio."
			if invErr.Message != wantMsg {
				t.Fatalf("Message = %q, want %q", invErr.Message, wantMsg)
			}
			if len(fetch.requests) != 0 {
				t.Fatal("missing language performed network I/O")
			}
		})

		t.Run(modelID+"_with_language_simple_json", func(t *testing.T) {
			fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"Marhaba"}`)}}
			p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
			res, err := p.TranscriptionModel(modelID).DoGenerate(t.Context(), TranscriptionOptions{
				Audio:           []byte("audio"),
				MediaType:       "audio/ogg",
				ProviderOptions: ProviderOptions{"cohere": {"language": "ar"}},
			})
			if err != nil {
				t.Fatalf("DoGenerate error: %v", err)
			}
			mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
			wantFields := map[string][]string{
				"model":    {modelID},
				"language": {"ar"},
			}
			if !reflect.DeepEqual(mp.fields, wantFields) {
				t.Fatalf("multipart fields = %#v, want %#v", mp.fields, wantFields)
			}
			if res.Text != "Marhaba" || res.Language != "" || res.Duration != nil || len(res.Words) != 0 || len(res.Segments) != 0 || len(res.Warnings) != 0 {
				t.Fatalf("unexpected result: %#v", res)
			}
		})

		t.Run(modelID+"_word_and_segment_warnings", func(t *testing.T) {
			fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"Hi"}`)}}
			p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
			res, err := p.TranscriptionModel(modelID).DoGenerate(t.Context(), TranscriptionOptions{
				Audio:                  []byte("audio"),
				MediaType:              "audio/mpeg",
				TimestampGranularities: []string{"segment", "word"},
				ProviderOptions:        ProviderOptions{"cohere": {"language": "en"}},
			})
			if err != nil {
				t.Fatalf("DoGenerate error: %v", err)
			}
			mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
			if _, hasRF := mp.fields["response_format"]; hasRF {
				t.Fatalf("legacy model should not send response_format, got %#v", mp.fields)
			}
			if _, hasTG := mp.fields["timestamp_granularities[]"]; hasTG {
				t.Fatalf("legacy model should not send timestamp_granularities[], got %#v", mp.fields)
			}
			wantWarnings := []Warning{
				{
					Type:    "unsupported",
					Feature: "timestampGranularities",
					Details: "Cohere transcription does not provide segment timestamps.",
				},
				{
					Type:    "unsupported",
					Feature: "timestampGranularities",
					Details: modelID + " does not support word timestamps.",
				},
			}
			if !reflect.DeepEqual(res.Warnings, wantWarnings) {
				t.Fatalf("Warnings = %#v, want %#v", res.Warnings, wantWarnings)
			}
		})
	}
}

func TestTranscriptionSegmentWarningOnTranscribe20(t *testing.T) {
	fetch := &mockFetcher{responses: []*http.Response{
		jsonResp(200, `{"text":"only segment"}`),
		jsonResp(200, `{"text":"both"}`),
	}}
	p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
	model := p.TranscriptionModel(ModelCohereTranscribe20)

	// Segment only: emits segment warning, does not send timestamp_granularities[].
	res1, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:                  []byte("a"),
		MediaType:              "audio/mpeg",
		TimestampGranularities: []string{"segment"},
	})
	if err != nil {
		t.Fatalf("segment-only error: %v", err)
	}
	mp1 := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
	if _, hasTG := mp1.fields["timestamp_granularities[]"]; hasTG {
		t.Fatalf("unexpected timestamp_granularities[] for segment-only request: %#v", mp1.fields)
	}
	wantWarn := []Warning{{
		Type:    "unsupported",
		Feature: "timestampGranularities",
		Details: "Cohere transcription does not provide segment timestamps.",
	}}
	if !reflect.DeepEqual(res1.Warnings, wantWarn) {
		t.Fatalf("Warnings = %#v, want %#v", res1.Warnings, wantWarn)
	}

	// Segment + word: emits segment warning only, still sends timestamp_granularities[]=word.
	res2, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:                  []byte("b"),
		MediaType:              "audio/mpeg",
		TimestampGranularities: []string{"segment", "word"},
	})
	if err != nil {
		t.Fatalf("segment+word error: %v", err)
	}
	mp2 := parseMultipartRequest(t, fetch.requests[1], fetch.bodies[1])
	if !reflect.DeepEqual(mp2.fields["timestamp_granularities[]"], []string{"word"}) {
		t.Fatalf("timestamp_granularities[] = %#v, want [\"word\"]", mp2.fields["timestamp_granularities[]"])
	}
	if !reflect.DeepEqual(res2.Warnings, wantWarn) {
		t.Fatalf("Warnings = %#v, want %#v", res2.Warnings, wantWarn)
	}
}

func TestTranscriptionUnlistedModel(t *testing.T) {
	fetch := &mockFetcher{responses: []*http.Response{
		jsonResp(200, `{"text":"plain"}`),
		jsonResp(200, `{"text":"timed","duration":1.0,"words":[{"word":"timed","start":0.0,"end":1.0}]}`),
	}}
	p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
	model := p.TranscriptionModel("cohere-transcribe-custom")

	// Without word timestamps: defaults language to "auto" and omits response_format.
	res1, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:     []byte("a"),
		MediaType: "audio/mpeg",
	})
	if err != nil {
		t.Fatalf("unlisted default error: %v", err)
	}
	mp1 := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
	want1 := map[string][]string{
		"model":    {"cohere-transcribe-custom"},
		"language": {"auto"},
	}
	if !reflect.DeepEqual(mp1.fields, want1) {
		t.Fatalf("unlisted default fields = %#v, want %#v", mp1.fields, want1)
	}
	if len(res1.Warnings) != 0 {
		t.Fatalf("unlisted default warnings = %#v", res1.Warnings)
	}

	// With word timestamps: elevates response_format to verbose_json and sends timestamp_granularities[]=word.
	res2, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:                  []byte("b"),
		MediaType:              "audio/mpeg",
		TimestampGranularities: []string{"word"},
	})
	if err != nil {
		t.Fatalf("unlisted word timestamps error: %v", err)
	}
	mp2 := parseMultipartRequest(t, fetch.requests[1], fetch.bodies[1])
	want2 := map[string][]string{
		"model":                     {"cohere-transcribe-custom"},
		"language":                  {"auto"},
		"response_format":           {"verbose_json"},
		"timestamp_granularities[]": {"word"},
	}
	if !reflect.DeepEqual(mp2.fields, want2) {
		t.Fatalf("unlisted word fields = %#v, want %#v", mp2.fields, want2)
	}
	if len(res2.Warnings) != 0 || len(res2.Words) != 1 || res2.Words[0].Text != "timed" {
		t.Fatalf("unlisted word result = %#v", res2)
	}
}

func TestTranscriptionAudioBase64FilenameAndMediaTypes(t *testing.T) {
	payload := []byte("hello audio bytes!")

	t.Run("standard_base64", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"ok"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			AudioBase64: base64.StdEncoding.EncodeToString(payload),
			MediaType:   "audio/flac",
		})
		if err != nil {
			t.Fatalf("error: %v", err)
		}
		mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
		if !bytes.Equal(mp.fileData, payload) || mp.fileName != "audio.flac" || mp.fileContentType != "audio/flac" {
			t.Fatalf("file part = (%q, %q, %q)", mp.fileName, mp.fileContentType, mp.fileData)
		}
	})

	t.Run("unpadded_base64_and_custom_filename", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"ok"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			AudioBase64: base64.RawStdEncoding.EncodeToString(payload),
			MediaType:   "audio/wav",
			Filename:    "interview.wav",
		})
		if err != nil {
			t.Fatalf("error: %v", err)
		}
		mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
		if !bytes.Equal(mp.fileData, payload) || mp.fileName != "interview.wav" || mp.fileContentType != "audio/wav" {
			t.Fatalf("file part = (%q, %q, %q)", mp.fileName, mp.fileContentType, mp.fileData)
		}
	})

	t.Run("data_url_base64_media_type_fallback", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"ok"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		dataURL := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(payload)
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			AudioBase64: dataURL,
		})
		if err != nil {
			t.Fatalf("error: %v", err)
		}
		mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
		if !bytes.Equal(mp.fileData, payload) || mp.fileName != "audio.wav" || mp.fileContentType != "audio/wav" {
			t.Fatalf("file part = (%q, %q, %q)", mp.fileName, mp.fileContentType, mp.fileData)
		}
	})

	t.Run("audio_bytes_take_precedence_over_base64", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":"ok"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:       []byte("raw-wins"),
			AudioBase64: "not-even-valid-base64!!!",
		})
		if err != nil {
			t.Fatalf("error: %v", err)
		}
		mp := parseMultipartRequest(t, fetch.requests[0], fetch.bodies[0])
		if string(mp.fileData) != "raw-wins" || mp.fileName != "audio.mp3" || mp.fileContentType != "application/octet-stream" {
			t.Fatalf("file part = (%q, %q, %q)", mp.fileName, mp.fileContentType, mp.fileData)
		}
	})

	t.Run("media_type_extension_mapping", func(t *testing.T) {
		cases := map[string]string{
			"audio/mpeg":               "mp3",
			"audio/mp3":                "mp3",
			"audio/wav":                "wav",
			"audio/wave":               "wav",
			"audio/x-wav":              "wav",
			"AUDIO/WAV; charset=utf-8": "wav",
			"audio/mp4":                "m4a",
			"audio/m4a":                "m4a",
			"audio/x-m4a":              "m4a",
			"audio/webm":               "webm",
			"video/webm":               "webm",
			"audio/mpga":               "mpga",
			"audio/ogg":                "ogg",
			"audio/oga":                "ogg",
			"audio/flac":               "flac",
			"audio/x-flac":             "flac",
			"audio/aac":                "aac",
			"audio/opus":               "opus",
			"audio/pcm":                "pcm",
			"audio/amr":                "amr",
			"audio/3gpp":               "3gp",
			"audio/x-ms-wma":           "wma",
			"audio/aiff":               "aiff",
			"audio/x-aiff":             "aiff",
			"video/mp4":                "mp4",
			"video/mpeg":               "mpeg",
			"application/octet-stream": "mp3",
			"":                         "mp3",
		}
		for mt, want := range cases {
			if got := transcriptionMediaTypeToExtension(mt); got != want {
				t.Errorf("transcriptionMediaTypeToExtension(%q) = %q, want %q", mt, got, want)
			}
		}
	})
}

func TestTranscriptionHeadersAndAPIKeyResolver(t *testing.T) {
	t.Setenv("COHERE_API_KEY", "")

	var calls atomic.Int32
	fetch := &mockFetcher{responses: []*http.Response{
		jsonResp(200, `{"text":"one"}`),
		jsonResp(200, `{"text":"two"}`),
		jsonResp(200, `{"text":"three"}`),
	}}
	p := CreateCohere(ProviderSettings{
		Headers: http.Header{"x-custom": {"provider"}, "x-keep": {"yes"}},
		APIKeyResolver: func(ctx context.Context) (string, error) {
			if calls.Add(1) == 1 {
				return "resolved-1", nil
			}
			return "resolved-2", nil
		},
		Fetch:      fetch,
		GenerateID: func() string { return "req-123" },
		Retry:      &RetryOptions{MaxRetries: 0},
	})
	if p.Err() != nil {
		t.Fatalf("unexpected provider Err(): %v", p.Err())
	}

	model := p.TranscriptionModel(ModelCohereTranscribe20)
	if _, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:     []byte("a"),
		MediaType: "audio/mpeg",
		Headers:   http.Header{"x-custom": {"per-call"}, "x-extra": {"added"}},
	}); err != nil {
		t.Fatalf("call 1 error: %v", err)
	}
	if _, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:     []byte("b"),
		MediaType: "audio/mpeg",
	}); err != nil {
		t.Fatalf("call 2 error: %v", err)
	}
	beforePerCallAuth := calls.Load()
	if _, err := model.DoGenerate(t.Context(), TranscriptionOptions{
		Audio:     []byte("c"),
		MediaType: "audio/mpeg",
		Headers:   http.Header{"Authorization": {"Bearer per-call-token"}},
	}); err != nil {
		t.Fatalf("call 3 error: %v", err)
	}

	req0 := fetch.requests[0]
	if req0.Header.Get("Authorization") != "Bearer resolved-1" {
		t.Fatalf("call 1 auth = %q", req0.Header.Get("Authorization"))
	}
	if req0.Header.Get("x-custom") != "per-call" || req0.Header.Get("x-keep") != "yes" || req0.Header.Get("x-extra") != "added" || req0.Header.Get("x-request-id") != "req-123" {
		t.Fatalf("call 1 headers = %#v", req0.Header)
	}
	if fetch.requests[1].Header.Get("Authorization") != "Bearer resolved-2" {
		t.Fatalf("call 2 auth = %q", fetch.requests[1].Header.Get("Authorization"))
	}
	if calls.Load() != beforePerCallAuth {
		t.Fatal("APIKeyResolver should not be invoked when per-call Authorization header is set")
	}
	if fetch.requests[2].Header.Get("Authorization") != "Bearer per-call-token" {
		t.Fatalf("call 3 auth = %q", fetch.requests[2].Header.Get("Authorization"))
	}
}

func TestTranscriptionErrors(t *testing.T) {
	t.Setenv("COHERE_API_KEY", "")

	t.Run("missing_api_key", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{Fetch: fetch})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("audio"),
			MediaType: "audio/mpeg",
		})
		if !errors.Is(err, ErrMissingAPIKey) {
			t.Fatalf("err = %v, want ErrMissingAPIKey", err)
		}
		if len(fetch.requests) != 0 {
			t.Fatal("missing API key performed network I/O")
		}
	})

	t.Run("empty_audio", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			MediaType: "audio/mpeg",
		})
		invErr, ok := errors.AsType[InvalidArgumentError](err)
		if !ok || invErr.Argument != "audio" {
			t.Fatalf("err = %T (%v), want InvalidArgumentError(audio)", err, err)
		}
		if len(fetch.requests) != 0 {
			t.Fatal("empty audio performed network I/O")
		}
	})

	t.Run("invalid_base64_audio", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		cases := []string{
			"!!!not-base64!!!",
			"data:audio/wav;base64",
			"data:audio/wav,notbase64",
			"data:audio/wav;base64,",
		}
		for _, bad := range cases {
			_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
				AudioBase64: bad,
			})
			invErr, ok := errors.AsType[InvalidArgumentError](err)
			if !ok || invErr.Argument != "audio" {
				t.Fatalf("AudioBase64=%q: err = %T (%v), want InvalidArgumentError(audio)", bad, err, err)
			}
		}
		if len(fetch.requests) != 0 {
			t.Fatal("invalid base64 performed network I/O")
		}
	})

	t.Run("invalid_provider_options", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		badOpts := []ProviderOptions{
			{"cohere": {"temperature": 1.5}},
			{"cohere": {"temperature": -0.1}},
			{"cohere": {"transcriptMode": "unknown"}},
			{"cohere": {"language": 123}},
		}
		for _, po := range badOpts {
			_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
				Audio:           []byte("audio"),
				MediaType:       "audio/mpeg",
				ProviderOptions: po,
			})
			if err == nil {
				t.Fatalf("expected error for invalid provider options %#v", po)
			}
		}
		if len(fetch.requests) != 0 {
			t.Fatal("invalid provider options performed network I/O")
		}
	})

	t.Run("http_api_error", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(400, `{"message":"bad audio format"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("audio"),
			MediaType: "audio/mpeg",
		})
		apiErr, ok := errors.AsType[*APICallError](err)
		if !ok || apiErr.Status != 400 || apiErr.Message != "bad audio format" || apiErr.Retryable {
			t.Fatalf("err = %#v", err)
		}
	})

	t.Run("invalid_json_response", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `not-json`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("audio"),
			MediaType: "audio/mpeg",
		})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
		}
	})

	t.Run("missing_required_text_field", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"language":"en"}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("audio"),
			MediaType: "audio/mpeg",
		})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
		}
	})

	t.Run("empty_string_text_is_valid", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"text":""}`)}}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.TranscriptionModel(ModelCohereTranscribe20).DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("silence"),
			MediaType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("empty text error: %v", err)
		}
		if res.Text != "" {
			t.Fatalf("Text = %q, want empty", res.Text)
		}
	})

	t.Run("mime_header_injection_rejected", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
		m := p.TranscriptionModel(ModelCohereTranscribe20)

		cases := []struct {
			name    string
			opts    TranscriptionOptions
			wantArg string
		}{
			{
				name: "crlf_filename",
				opts: TranscriptionOptions{
					Audio:     []byte("audio"),
					MediaType: "audio/wav",
					Filename:  "evil.wav\"\r\nX-Injected: yes",
				},
				wantArg: "filename",
			},
			{
				name: "nul_filename",
				opts: TranscriptionOptions{
					Audio:     []byte("audio"),
					MediaType: "audio/wav",
					Filename:  "evil\x00.wav",
				},
				wantArg: "filename",
			},
			{
				name: "crlf_media_type",
				opts: TranscriptionOptions{
					Audio:     []byte("audio"),
					MediaType: "audio/wav\r\nX-Injected: yes",
				},
				wantArg: "mediaType",
			},
			{
				name: "invalid_media_type",
				opts: TranscriptionOptions{
					Audio:     []byte("audio"),
					MediaType: "not a valid/media/type",
				},
				wantArg: "mediaType",
			},
			{
				name: "crlf_data_url_media_type",
				opts: TranscriptionOptions{
					AudioBase64: "data:audio/wav\r\nX-Injected: yes;base64,YXVkaW8=",
				},
				wantArg: "mediaType",
			},
		}
		for _, tc := range cases {
			_, err := m.DoGenerate(t.Context(), tc.opts)
			invErr, ok := errors.AsType[InvalidArgumentError](err)
			if !ok || invErr.Argument != tc.wantArg {
				t.Fatalf("%s: err = %T (%v), want InvalidArgumentError(%s)", tc.name, err, err, tc.wantArg)
			}
		}
		if len(fetch.requests) != 0 {
			t.Fatal("header injection inputs performed network I/O")
		}
	})
}
