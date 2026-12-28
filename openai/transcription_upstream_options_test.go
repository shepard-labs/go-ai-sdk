package openai

import (
	"errors"
	"net/http"
	"testing"
)

func newTranscriptionRESTFetcher(respJSON string) *upstreamMediaFetcher {
	return &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		return response(200, respJSON), nil
	}}
}

func TestTranscriptionResponseFormatDefaultsAndTimestamps(t *testing.T) {
	if responseFormatForModel("whisper-1") != "verbose_json" {
		t.Errorf("whisper-1 format = %q", responseFormatForModel("whisper-1"))
	}
	if responseFormatForModel("gpt-4o-transcribe-diarize") != "diarized_json" {
		t.Errorf("diarize format = %q", responseFormatForModel("gpt-4o-transcribe-diarize"))
	}
	for _, m := range []string{"gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-transcribe", "gpt-live-transcribe", "other"} {
		if got := responseFormatForModel(m); got != "" {
			t.Errorf("responseFormatForModel(%q) = %q, want empty", m, got)
		}
	}

	t.Run("gpt-4o-transcribe omits response_format and timestamps by default", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("gpt-4o-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio: []byte("aud"), MediaType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if _, has := form.Value["response_format"]; has {
			t.Errorf("response_format should be omitted: %v", form.Value)
		}
		if _, has := form.Value["timestamp_granularities[]"]; has {
			t.Errorf("timestamp_granularities[] should be omitted: %v", form.Value)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("unexpected warnings: %v", res.Warnings)
		}
	})

	t.Run("whisper-1 defaults to verbose_json and segment timestamps", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		_, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{
			Audio: []byte("aud"), MediaType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if form.Value["response_format"][0] != "verbose_json" {
			t.Errorf("response_format: %v", form.Value["response_format"])
		}
		if got := form.Value["timestamp_granularities[]"]; len(got) != 1 || got[0] != "segment" {
			t.Errorf("default granularities: %v", got)
		}
	})

	t.Run("provider responseFormat overrides and drives default timestamps", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		_, err := p.Transcription("gpt-4o-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:           []byte("aud"),
			ProviderOptions: ProviderOptions{"openai": map[string]any{"responseFormat": "verbose_json"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if form.Value["response_format"][0] != "verbose_json" {
			t.Errorf("response_format: %v", form.Value)
		}
		if got := form.Value["timestamp_granularities[]"]; len(got) != 1 || got[0] != "segment" {
			t.Errorf("verbose_json default granularities: %v", got)
		}

		// whisper-1 forced to json omits granularities.
		f2 := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p2 := newOpenAIForTest(f2, "https://example.test/v1")
		_, err = p2.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:           []byte("aud"),
			ProviderOptions: ProviderOptions{"openai": map[string]any{"responseFormat": "json"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate json: %v", err)
		}
		form2 := parseUpstreamMediaMultipart(t, f2.lastContentType(t), f2.lastBody(t))
		if form2.Value["response_format"][0] != "json" {
			t.Errorf("response_format override: %v", form2.Value)
		}
		if _, has := form2.Value["timestamp_granularities[]"]; has {
			t.Errorf("json format must omit timestamp_granularities[]: %v", form2.Value)
		}
	})

	t.Run("granularities on non-verbose formats warn and are omitted", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("gpt-4o-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:                  []byte("aud"),
			TimestampGranularities: []string{"word"},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if len(res.Warnings) == 0 {
			t.Fatal("expected unsupported warning for word timestamps on default JSON")
		}
		found := false
		for _, w := range res.Warnings {
			if w.Type == "unsupported" && w.Feature == "timestampGranularities" {
				found = true
			}
		}
		if !found {
			t.Errorf("expected timestampGranularities warning feature, got %v", res.Warnings)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if _, has := form.Value["timestamp_granularities[]"]; has {
			t.Errorf("granularities must be omitted on non-verbose format: %v", form.Value)
		}

		// diarized_json tolerates "segment" without warning, still omits on wire.
		fD := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		pD := newOpenAIForTest(fD, "https://example.test/v1")
		resD, err := pD.Transcription("gpt-4o-transcribe-diarize").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:                  []byte("aud"),
			TimestampGranularities: []string{"segment"},
		})
		if err != nil {
			t.Fatalf("DoGenerate diarize: %v", err)
		}
		if len(resD.Warnings) != 0 {
			t.Errorf("segment timing on diarized_json should not warn: %v", resD.Warnings)
		}
		formD := parseUpstreamMediaMultipart(t, fD.lastContentType(t), fD.lastBody(t))
		if _, has := formD.Value["timestamp_granularities[]"]; has {
			t.Errorf("diarized_json must omit timestamp_granularities[] on wire")
		}
	})

	t.Run("PO granularities override opts and warn for excluded", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:                  []byte("aud"),
			TimestampGranularities: []string{"word", "segment"},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"timestampGranularities": []any{"word"},
			}},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		got := form.Value["timestamp_granularities[]"]
		if len(got) != 1 || got[0] != "word" {
			t.Errorf("effective granularities = %v, want [word]", got)
		}
		if len(res.Warnings) == 0 {
			t.Error("expected warning for excluded segment granularity")
		}
	})

	t.Run("invalid granularity warns and is not sent", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:                  []byte("aud"),
			TimestampGranularities: []string{"paragraph", "word"},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if len(res.Warnings) == 0 {
			t.Error("expected warning for paragraph granularity")
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		got := form.Value["timestamp_granularities[]"]
		if len(got) != 1 || got[0] != "word" {
			t.Errorf("only valid word granularity should be sent, got %v", got)
		}
	})

	t.Run("DoStream omits verbose_json default response_format and writes explicit json", func(t *testing.T) {
		sse := "data: {\"type\":\"transcript.text.done\",\"text\":\"hi\"}\n\ndata: [DONE]\n\n"
		f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(200, sse), nil
		}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := newTranscriptionStreamer(p, "gpt-4o-transcribe").DoStream(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		for range res.Parts {
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if _, has := form.Value["response_format"]; has {
			t.Errorf("stream response_format should be omitted for gpt-4o-transcribe: %v", form.Value)
		}

		res2, err := newTranscriptionStreamer(p, "whisper-1").DoStream(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoStream whisper: %v", err)
		}
		for range res2.Parts {
		}
		form2 := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if _, has := form2.Value["response_format"]; has {
			t.Errorf("stream whisper default verbose_json response_format should be omitted: %v", form2.Value)
		}

		res3, err := newTranscriptionStreamer(p, "whisper-1").DoStream(t.Context(), TranscriptionOptions{
			Audio:           []byte("a"),
			ProviderOptions: ProviderOptions{"openai": map[string]any{"responseFormat": "json"}},
		})
		if err != nil {
			t.Fatalf("DoStream whisper json: %v", err)
		}
		for range res3.Parts {
		}
		form3 := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if len(form3.Value["response_format"]) != 1 || form3.Value["response_format"][0] != "json" {
			t.Errorf("stream whisper explicit json response_format: %v", form3.Value)
		}
	})
}

func TestTranscriptionLanguagesAndKeywordsHints(t *testing.T) {
	f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
		Audio:     []byte("aud"),
		Languages: []string{"en", "fr"},
		Keywords:  []string{"Kubernetes", "OpenAI"},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
	langs := form.Value["languages[]"]
	if len(langs) != 2 || langs[0] != "en" || langs[1] != "fr" {
		t.Errorf("languages[] = %v", langs)
	}
	kws := form.Value["keywords[]"]
	if len(kws) != 2 || kws[0] != "Kubernetes" || kws[1] != "OpenAI" {
		t.Errorf("keywords[] = %v", kws)
	}

	// PO languages/keywords supported ([]any and []string).
	f2 := newTranscriptionRESTFetcher(`{"text":"hi"}`)
	p2 := newOpenAIForTest(f2, "https://example.test/v1")
	_, err = p2.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
		Audio: []byte("aud"),
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"languages": []any{"de", "es"},
			"keywords":  []string{"Go"},
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate PO: %v", err)
	}
	form2 := parseUpstreamMediaMultipart(t, f2.lastContentType(t), f2.lastBody(t))
	if got := form2.Value["languages[]"]; len(got) != 2 || got[0] != "de" || got[1] != "es" {
		t.Errorf("PO languages[] = %v", got)
	}
	if got := form2.Value["keywords[]"]; len(got) != 1 || got[0] != "Go" {
		t.Errorf("PO keywords[] = %v", got)
	}
}

func TestTranscriptionModelGatingAndLanguageField(t *testing.T) {
	t.Run("REST-only unsupported live models return UnsupportedFunctionalityError", func(t *testing.T) {
		for _, model := range []string{
			"gpt-live-transcribe", "gpt-live-transcribe-2026-01-01",
			"gpt-realtime-whisper", "gpt-realtime-whisper-2026-01-01",
		} {
			f := newTranscriptionRESTFetcher(`{"text":"hi"}`)
			p := newOpenAIForTest(f, "https://example.test/v1")
			_, err := p.Transcription(model).DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
			var ufe UnsupportedFunctionalityError
			if !errors.As(err, &ufe) {
				t.Fatalf("%s DoGenerate err = %v, want UnsupportedFunctionalityError", model, err)
			}
			if f.count() != 0 {
				t.Errorf("no HTTP call should be made for %s DoGenerate", model)
			}
		}
	})

	t.Run("REST DoGenerate writes language and languages[] independently", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"bonjour"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		lang := "fr"
		_, err := p.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:     []byte("a"),
			Language:  &lang,
			Languages: []string{"de", "es"},
		})
		if err != nil {
			t.Fatalf("DoGenerate gpt-transcribe: %v", err)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if got := form.Value["languages[]"]; len(got) != 2 || got[0] != "de" || got[1] != "es" {
			t.Errorf("languages[] = %v, want [de es]", got)
		}
		if got := form.Value["language"]; len(got) != 1 || got[0] != "fr" {
			t.Errorf("language field should be forwarded independently, got %v", got)
		}

		// Non-languages-list model uses language.
		fW := newTranscriptionRESTFetcher(`{"text":"bonjour"}`)
		pW := newOpenAIForTest(fW, "https://example.test/v1")
		_, err = pW.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{
			Audio:    []byte("a"),
			Language: &lang,
		})
		if err != nil {
			t.Fatalf("DoGenerate whisper: %v", err)
		}
		formW := parseUpstreamMediaMultipart(t, fW.lastContentType(t), fW.lastBody(t))
		if len(formW.Value["language"]) != 1 || formW.Value["language"][0] != "fr" {
			t.Errorf("whisper language field: %v", formW.Value)
		}
	})
}

func TestTranscriptionStreamWarningsAndLiveHints(t *testing.T) {
	sse := "data: {\"type\":\"transcript.text.done\",\"text\":\"ok\"}\n\ndata: [DONE]\n\n"
	newSSEProvider := func() (*openaiProvider, *upstreamMediaFetcher) {
		f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(200, sse), nil
		}}
		return newOpenAIForTest(f, "https://example.test/v1"), f
	}
	drainWarnings := func(t *testing.T, res *StreamResult) []Warning {
		t.Helper()
		var ws []Warning
		for part := range res.Parts {
			if s, ok := part.(StreamStart); ok {
				ws = append(ws, s.Warnings...)
			}
		}
		return ws
	}

	t.Run("gpt-live-transcribe DoStream sends languages[]", func(t *testing.T) {
		p, f := newSSEProvider()
		lang := "en"
		res, err := newTranscriptionStreamer(p, "gpt-live-transcribe").DoStream(t.Context(), TranscriptionOptions{
			Audio:    []byte("a"),
			Language: &lang,
		})
		if err != nil {
			t.Fatalf("DoStream gpt-live-transcribe: %v", err)
		}
		ws := drainWarnings(t, res)
		if len(ws) != 0 {
			t.Errorf("unexpected warnings: %v", ws)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if got := form.Value["languages[]"]; len(got) != 1 || got[0] != "en" {
			t.Errorf("languages[] = %v, want [en]", got)
		}
		if _, has := form.Value["language"]; has {
			t.Errorf("language field should be omitted: %v", form.Value)
		}
		if form.Value["stream"][0] != "true" {
			t.Errorf("stream field: %v", form.Value)
		}
	})

	t.Run("gpt-realtime-whisper warns and omits unsupported stream options", func(t *testing.T) {
		p, f := newSSEProvider()
		temp := 0.5
		prompt := "context"
		res, err := newTranscriptionStreamer(p, "gpt-realtime-whisper").DoStream(t.Context(), TranscriptionOptions{
			Audio:                  []byte("a"),
			Prompt:                 &prompt,
			Temperature:            &temp,
			Keywords:               []string{"k1"},
			Languages:              []string{"en"},
			Include:                []string{"logprobs"},
			TimestampGranularities: []string{"word"},
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		ws := drainWarnings(t, res)
		// 6 unsupported options warned.
		if len(ws) != 6 {
			t.Errorf("warnings count = %d (%v), want 6", len(ws), ws)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		for _, key := range []string{"prompt", "temperature", "keywords[]", "languages[]", "include[]", "timestamp_granularities[]"} {
			if _, has := form.Value[key]; has {
				t.Errorf("unsupported field %q should be omitted: %v", key, form.Value)
			}
		}
	})

	t.Run("gpt-transcribe stream supports keywords and prompt", func(t *testing.T) {
		p, f := newSSEProvider()
		prompt := "meeting notes"
		res, err := newTranscriptionStreamer(p, "gpt-transcribe").DoStream(t.Context(), TranscriptionOptions{
			Audio:    []byte("a"),
			Prompt:   &prompt,
			Keywords: []string{"alpha", "beta"},
		})
		if err != nil {
			t.Fatalf("DoStream: %v", err)
		}
		ws := drainWarnings(t, res)
		if len(ws) != 0 {
			t.Errorf("expected no warnings for supported keywords/prompt, got %v", ws)
		}
		form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
		if len(form.Value["prompt"]) != 1 || form.Value["prompt"][0] != "meeting notes" {
			t.Errorf("stream prompt: %v", form.Value["prompt"])
		}
		if len(form.Value["keywords[]"]) != 2 {
			t.Errorf("stream keywords[]: %v", form.Value["keywords[]"])
		}
	})
}

func TestTranscriptionDurationUsageWordsAndLanguage(t *testing.T) {
	t.Run("duration from usage and metadata merge with rawLanguage", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi","language":"klingon","usage":{"type":"duration","seconds":12.5,"input_tokens":0}}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if res.Duration == nil || *res.Duration != 12.5 {
			t.Fatalf("Duration = %v, want 12.5", res.Duration)
		}
		if res.Usage == nil || res.Usage["type"] != "duration" {
			t.Errorf("Usage = %v", res.Usage)
		}
		pm, _ := res.ProviderMetadata["openai"].(map[string]any)
		if pm == nil || pm["rawLanguage"] != "klingon" || pm["usage"] == nil {
			t.Errorf("ProviderMetadata should merge rawLanguage and usage: %v", res.ProviderMetadata)
		}
	})

	t.Run("explicit duration wins over usage seconds", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"hi","duration":4.0,"usage":{"type":"duration","seconds":9.0}}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if res.Duration == nil || *res.Duration != 4.0 {
			t.Errorf("Duration = %v, want 4.0", res.Duration)
		}
	})

	t.Run("words separated from segments", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"a b","segments":[{"text":"a b","start":0,"end":1}],"words":[{"word":"a","start":0,"end":0.4},{"word":"b","start":0.5,"end":1,"speaker":"S1"}]}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if len(res.Segments) != 1 || res.Segments[0].Text != "a b" {
			t.Errorf("Segments = %+v", res.Segments)
		}
		if len(res.Words) != 2 || res.Words[0].Text != "a" || res.Words[1].Text != "b" {
			t.Errorf("Words = %+v", res.Words)
		}
		if res.Words[1].Speaker == nil || *res.Words[1].Speaker != "S1" {
			t.Errorf("word speaker should be preserved: %+v", res.Words[1])
		}
	})

	t.Run("language codes preserved and single languages fallback", func(t *testing.T) {
		f := newTranscriptionRESTFetcher(`{"text":"ola","language":"pt-BR"}`)
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Transcription("whisper-1").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if res.Language != "pt-BR" {
			t.Errorf("Language = %q, want pt-BR", res.Language)
		}
		pm, _ := res.ProviderMetadata["openai"].(map[string]any)
		if pm["rawLanguage"] != nil {
			t.Errorf("rawLanguage should not be set for recognized code: %v", pm)
		}

		f2 := newTranscriptionRESTFetcher(`{"text":"salut","languages":[{"code":"fr"}]}`)
		p2 := newOpenAIForTest(f2, "https://example.test/v1")
		res2, err := p2.Transcription("gpt-transcribe").DoGenerate(t.Context(), TranscriptionOptions{Audio: []byte("a")})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		if res2.Language != "fr" {
			t.Errorf("fallback language from languages = %q, want fr", res2.Language)
		}
	})
}

func TestMapLanguageToISOBCP47Codes(t *testing.T) {
	cases := map[string]string{
		"en":         "en",
		"pt-BR":      "pt-BR",
		"en-US":      "en-US",
		"EN":         "en",
		"EN-us":      "en-us",
		"zh-Hans-CN": "zh-Hans-CN",
		"yue-HK":     "yue-HK",
		"english":    "en",
		"portuguese": "pt",
		"klingon":    "",
		"":           "",
	}
	for in, want := range cases {
		if got := mapLanguageToISO(in); got != want {
			t.Errorf("mapLanguageToISO(%q) = %q, want %q", in, got, want)
		}
	}
}
