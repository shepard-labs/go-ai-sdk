package openai

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestTranscriptionChunkingStrategyCamelCaseMapping(t *testing.T) {
	chunkPO := ProviderOptions{"openai": map[string]any{
		"chunkingStrategy": map[string]any{
			"type":              "server_vad",
			"threshold":         0.5,
			"prefixPaddingMs":   300,
			"silenceDurationMs": 700,
		},
	}}

	checkChunkField := func(t *testing.T, raw string) {
		t.Helper()
		m := decodeRequestBody(t, []byte(raw))
		if m["type"] != "server_vad" || m["threshold"] != 0.5 {
			t.Errorf("chunking type/threshold = %v", m)
		}
		if m["prefix_padding_ms"] != float64(300) {
			t.Errorf("prefix_padding_ms = %v, want 300 (raw: %s)", m["prefix_padding_ms"], raw)
		}
		if m["silence_duration_ms"] != float64(700) {
			t.Errorf("silence_duration_ms = %v, want 700 (raw: %s)", m["silence_duration_ms"], raw)
		}
		if _, has := m["prefixPaddingMs"]; has {
			t.Errorf("camelCase prefixPaddingMs must not be sent on wire: %s", raw)
		}
		if _, has := m["silenceDurationMs"]; has {
			t.Errorf("camelCase silenceDurationMs must not be sent on wire: %s", raw)
		}
	}

	t.Run("REST DoGenerate", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		_, err := p.Transcription("gpt-4o-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:           []byte("a"),
			ProviderOptions: chunkPO,
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if len(form.Value["chunking_strategy"]) != 1 {
			t.Fatalf("chunking_strategy missing: %v", form.Value)
		}
		checkChunkField(t, form.Value["chunking_strategy"][0])
	})

	t.Run("DoStream", func(t *testing.T) {
		sse := "data: {\"type\":\"transcript.text.done\",\"text\":\"hi\"}\n\ndata: [DONE]\n\n"
		f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(200, sse), nil
		}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := newTranscriptionStreamer(p, "gpt-4o-transcribe").DoStream(t.Context(), TranscriptionOptions{
			Audio:           []byte("a"),
			ProviderOptions: chunkPO,
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		for range res.Parts {
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if len(form.Value["chunking_strategy"]) != 1 {
			t.Fatalf("DoStream chunking_strategy missing: %v", form.Value)
		}
		checkChunkField(t, form.Value["chunking_strategy"][0])
	})
}

func TestTranscriptionDoStreamDiarizeRejected(t *testing.T) {
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := newTranscriptionStreamer(p, "gpt-4o-transcribe-diarize").DoStream(t.Context(), TranscriptionOptions{Audio: []byte("a")})
	var ufe UnsupportedFunctionalityError
	if !errors.As(err, &ufe) {
		t.Fatalf("DoStream diarize err = %v, want UnsupportedFunctionalityError", err)
	}
	if f.count() != 0 {
		t.Errorf("no HTTP call expected for rejected diarize DoStream, got %d", f.count())
	}
}

func TestTranscriptionStreamLifecycleIgnoredAndErrorEventFatal(t *testing.T) {
	t.Run("non-fatal lifecycle events ignored", func(t *testing.T) {
		sse := "data: {\"type\":\"session.created\",\"session\":{\"id\":\"s1\"}}\n\n" +
			"data: {\"type\":\"transcript.text.segment\",\"id\":\"seg1\",\"text\":\"hel\",\"start\":0,\"end\":0.5}\n\n" +
			"data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n" +
			"data: {\"type\":\"transcript.text.done\",\"text\":\"hello\"}\n\n" +
			"data: [DONE]\n\n"
		p := newOpenAIForTest(&streamingFetcher{body: sse}, "https://example.test/v1")
		parts := drainTranscriptionStream(t, newTranscriptionStreamer(p, "gpt-4o-transcribe"), TranscriptionOptions{
			Audio: []byte("a"), MediaType: "audio/wav",
		})
		var sawFinish, sawErr, sawDelta bool
		for _, part := range parts {
			switch v := part.(type) {
			case StreamFinish:
				sawFinish = true
			case StreamError:
				sawErr = true
			case StreamTextDelta:
				if v.Text == "hello" {
					sawDelta = true
				}
			}
		}
		if !sawFinish || sawErr || !sawDelta {
			t.Errorf("lifecycle stream parts wrong: finish=%v err=%v delta=%v parts=%#v", sawFinish, sawErr, sawDelta, parts)
		}
	})

	t.Run("error SSE event emits StreamError without StreamFinish", func(t *testing.T) {
		for _, errEvent := range []string{
			`{"type":"error","error":{"message":"audio too short","type":"invalid_request_error","code":"bad_audio"}}`,
			`{"type":"error","message":"top level failure"}`,
		} {
			sse := "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hi\"}\n\n" +
				"data: " + errEvent + "\n\n" +
				"data: {\"type\":\"transcript.text.delta\",\"delta\":\" AFTER_ERROR\"}\n\n" +
				"data: {\"type\":\"transcript.text.done\",\"text\":\"hi\"}\n\n" +
				"data: [DONE]\n\n"
			p := newOpenAIForTest(&streamingFetcher{body: sse}, "https://example.test/v1")
			parts := drainTranscriptionStream(t, newTranscriptionStreamer(p, "gpt-4o-transcribe"), TranscriptionOptions{
				Audio: []byte("a"), MediaType: "audio/wav",
			})
			var sawStreamErr, sawFinish bool
			var combinedText string
			for _, part := range parts {
				switch v := part.(type) {
				case StreamError:
					sawStreamErr = true
					if v.Err == nil {
						t.Error("StreamError.Err is nil")
					}
				case StreamFinish:
					sawFinish = true
				case StreamTextDelta:
					combinedText += v.Text
				}
			}
			if !sawStreamErr {
				t.Errorf("expected StreamError for %s", errEvent)
			}
			if sawFinish {
				t.Errorf("StreamFinish must not follow StreamError for %s", errEvent)
			}
			if strings.Contains(combinedText, "AFTER_ERROR") {
				t.Errorf("events after error must not be processed, got text %q", combinedText)
			}
		}
	})
}

type failingStreamReader struct {
	reader *strings.Reader
	err    error
}

func (r *failingStreamReader) Read(p []byte) (int, error) {
	if r.reader.Len() > 0 {
		n, _ := r.reader.Read(p)
		return n, nil
	}
	return 0, r.err
}

func (r *failingStreamReader) Close() error { return nil }

type errorBodyFetcher struct {
	body io.ReadCloser
}

func (f *errorBodyFetcher) Do(req *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       f.body,
	}, nil
}

func TestTranscriptionStreamProcessSSEScanError(t *testing.T) {
	boom := errors.New("socket read failure")
	f := &errorBodyFetcher{body: &failingStreamReader{
		reader: strings.NewReader("data: {\"type\":\"transcript.text.delta\",\"delta\":\"hi\"}\n\n"),
		err:    boom,
	}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	parts := drainTranscriptionStream(t, newTranscriptionStreamer(p, "gpt-4o-transcribe"), TranscriptionOptions{
		Audio: []byte("a"), MediaType: "audio/wav",
	})
	var sawScanErr, sawFinish bool
	for _, part := range parts {
		switch v := part.(type) {
		case StreamError:
			if errors.Is(v.Err, boom) {
				sawScanErr = true
			}
		case StreamFinish:
			sawFinish = true
		}
	}
	if !sawScanErr {
		t.Errorf("expected StreamError wrapping scanner error %v, parts=%#v", boom, parts)
	}
	if sawFinish {
		t.Errorf("StreamFinish must not be emitted after processSSEStream error")
	}
}

func TestTranscriptionTimestampLanguageAndSliceEdgeCases(t *testing.T) {
	t.Run("transcriptionStringSlice rejects non-string elements", func(t *testing.T) {
		if got, ok := transcriptionStringSlice([]any{"word", 123}); ok || got != nil {
			t.Errorf("expected non-string element to fail, got %v/%v", got, ok)
		}
		if got, ok := transcriptionStringSlice([]any{"word", "segment"}); !ok || len(got) != 2 {
			t.Errorf("valid []any strings should pass: %v/%v", got, ok)
		}
	})

	t.Run("timestamp warning feature uses providerOptions path when poTGSet", func(t *testing.T) {
		_, ws := transcriptionTimestampArgs(TranscriptionOptions{}, map[string]any{
			"timestampGranularities": []any{"word"},
		}, "json")
		found := false
		for _, w := range ws {
			if w.Feature == "providerOptions.openai.timestampGranularities" {
				found = true
			}
		}
		if !found {
			t.Errorf("expected providerOptions.openai.timestampGranularities warning feature, got %+v", ws)
		}
	})

	t.Run("languages[0].code accepts only 2-letter lowercase ISO codes", func(t *testing.T) {
		cases := []struct {
			body string
			want string
		}{
			{`{"text":"salut","languages":[{"code":"fr"}]}`, "fr"},
			{`{"text":"hi","languages":[{"code":"en-US"}]}`, ""},
			{`{"text":"hi","languages":[{"code":"EN"}]}`, ""},
			{`{"text":"hi","languages":[{"code":"english"}]}`, ""},
			{`{"text":"hi","languages":[{"code":"fr"},{"code":"en"}]}`, ""},
		}
		for _, tc := range cases {
			f := newTranscriptionRESTFetcher(tc.body)
			p := newOpenAIForTest(f, "https://example.test/v1")
			res, err := p.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
			if err != nil {
				t.Fatalf("DoGenerate %s: %v", tc.body, err)
			}
			if res.Language != tc.want {
				t.Errorf("%s: Language = %q, want %q", tc.body, res.Language, tc.want)
			}
		}
	})

	t.Run("maori and nepali language names map to ISO", func(t *testing.T) {
		if got := mapLanguageToISO("maori"); got != "mi" {
			t.Errorf("mapLanguageToISO(maori) = %q, want mi", got)
		}
		if got := mapLanguageToISO("nepali"); got != "ne" {
			t.Errorf("mapLanguageToISO(nepali) = %q, want ne", got)
		}
	})

	t.Run("REST language written to language and languages[] independently", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"bonjour"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		lang := "fr"
		_, err := p.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:    []byte("a"),
			Language: &lang,
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if got := form.Value["language"]; len(got) != 1 || got[0] != "fr" {
			t.Errorf("language = %v, want [fr]", got)
		}
		if _, has := form.Value["languages[]"]; has {
			t.Errorf("languages[] should be omitted when only language is set: %v", form.Value["languages[]"])
		}
	})
}
