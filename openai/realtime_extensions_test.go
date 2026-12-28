package openai

import (
	"testing"
)

func TestRealtimeServerWebSocketConfigHeadersAndPath(t *testing.T) {
	f := &recordingFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	p.headers.Set("OpenAI-Organization", "org-42")
	p.headers.Set("X-Custom", "custom-value")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")

	cfg, err := rt.GetServerWebSocketConfig("conversation")
	if err != nil {
		t.Fatalf("GetServerWebSocketConfig: %v", err)
	}
	if cfg.URL != "wss://example.test/v1/realtime?model=gpt-realtime" {
		t.Errorf("conversation URL = %q", cfg.URL)
	}
	if cfg.Headers == nil || cfg.Headers.Get("Authorization") != "Bearer test-key" {
		t.Errorf("Headers missing Authorization: %v", cfg.Headers)
	}
	if cfg.Headers.Get("OpenAI-Organization") != "org-42" || cfg.Headers.Get("X-Custom") != "custom-value" {
		t.Errorf("Headers missing provider headers: %v", cfg.Headers)
	}

	// Default intent is conversation.
	cfgDefault, err := rt.GetServerWebSocketConfig("")
	if err != nil || cfgDefault.URL != cfg.URL {
		t.Errorf("default intent URL = %q, err = %v", cfgDefault.URL, err)
	}

	// Transcription intent keeps /v1 path and has intent query (no model param).
	cfgT, err := rt.GetServerWebSocketConfig("transcription")
	if err != nil {
		t.Fatalf("transcription intent: %v", err)
	}
	if cfgT.URL != "wss://example.test/v1/realtime?intent=transcription" {
		t.Errorf("transcription URL = %q", cfgT.URL)
	}
	if cfgT.Headers.Get("Authorization") != "Bearer test-key" {
		t.Errorf("transcription Headers: %v", cfgT.Headers)
	}

	// ws scheme derivation for http base URL with nested path.
	pHTTP := newOpenAIForTest(f, "http://127.0.0.1:9000/custom/v1/")
	cfgHTTP, err := pHTTP.ExperimentalRealtime().RealtimeModel("m").GetServerWebSocketConfig("conversation")
	if err != nil || cfgHTTP.URL != "ws://127.0.0.1:9000/custom/v1/realtime?model=m" {
		t.Errorf("http baseURL derived URL = %q, err = %v", cfgHTTP.URL, err)
	}

	// Unsupported intent errors.
	_, err = rt.GetServerWebSocketConfig("bogus")
	assertInvalidPromptErr(t, err)
}

func TestRealtimeServerUsageParsing(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")

	t.Run("response.done token usage gross + cached split", func(t *testing.T) {
		raw := []byte(`{
			"type": "response.done",
			"response": {
				"id": "resp-99",
				"status": "completed",
				"usage": {
					"input_tokens": 120,
					"output_tokens": 45,
					"total_tokens": 165,
					"input_token_details": {
						"cached_tokens": 30,
						"audio_tokens": 70,
						"text_tokens": 50,
						"cached_tokens_details": {"audio_tokens": 10, "text_tokens": 20}
					},
					"output_token_details": {"audio_tokens": 40, "text_tokens": 5}
				}
			}
		}`)
		ev := rt.ParseServerEvent(raw)
		if ev.Type != RealtimeEventResponseDone {
			t.Fatalf("Type = %q", ev.Type)
		}
		if ev.ResponseID != "resp-99" || ev.Status != "completed" {
			t.Errorf("ResponseID/Status = %q/%q", ev.ResponseID, ev.Status)
		}
		u := ev.Usage
		if u == nil {
			t.Fatal("Usage is nil")
		}
		if u.InputTokens == nil || *u.InputTokens != 120 {
			t.Errorf("InputTokens = %v, want 120", u.InputTokens)
		}
		if u.OutputTokens == nil || *u.OutputTokens != 45 {
			t.Errorf("OutputTokens = %v, want 45", u.OutputTokens)
		}
		if u.TotalTokens == nil || *u.TotalTokens != 165 {
			t.Errorf("TotalTokens = %v, want 165", u.TotalTokens)
		}
		if u.CachedTokens == nil || *u.CachedTokens != 30 || u.CachedInputTokens == nil || *u.CachedInputTokens != 30 {
			t.Errorf("Cached tokens = %v / %v, want 30", u.CachedTokens, u.CachedInputTokens)
		}
		if u.InputAudioTokens == nil || *u.InputAudioTokens != 70 || u.InputTextTokens == nil || *u.InputTextTokens != 50 {
			t.Errorf("Input details = %v / %v", u.InputAudioTokens, u.InputTextTokens)
		}
		if u.CachedInputAudioTokens == nil || *u.CachedInputAudioTokens != 10 || u.CachedInputTextTokens == nil || *u.CachedInputTextTokens != 20 {
			t.Errorf("Cached details = %v / %v", u.CachedInputAudioTokens, u.CachedInputTextTokens)
		}
		if u.OutputAudioTokens == nil || *u.OutputAudioTokens != 40 || u.OutputTextTokens == nil || *u.OutputTextTokens != 5 {
			t.Errorf("Output details = %v / %v", u.OutputAudioTokens, u.OutputTextTokens)
		}
		if u.Raw == nil || u.InputTokenDetails == nil || u.OutputTokenDetails == nil {
			t.Errorf("Raw / detail maps should be preserved: %+v", u)
		}
	})

	t.Run("response.done without usage leaves Usage nil", func(t *testing.T) {
		ev := rt.ParseServerEvent([]byte(`{"type":"response.done","response":{"id":"r1"}}`))
		if ev.Usage != nil {
			t.Errorf("expected nil Usage, got %+v", ev.Usage)
		}
		if ev.ResponseID != "r1" {
			t.Errorf("ResponseID from response.id = %q", ev.ResponseID)
		}
	})

	t.Run("transcription completed duration usage", func(t *testing.T) {
		raw := []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"i1","transcript":"hi","usage":{"type":"duration","seconds":2.75}}`)
		ev := rt.ParseServerEvent(raw)
		if ev.Type != RealtimeEventInputTranscriptionCompleted {
			t.Fatalf("Type = %q", ev.Type)
		}
		if ev.Usage == nil || ev.Usage.Seconds == nil || *ev.Usage.Seconds != 2.75 {
			t.Fatalf("Usage.Seconds = %+v, want 2.75", ev.Usage)
		}
		if ev.Usage.InputTokens != nil {
			t.Errorf("duration usage should not set InputTokens")
		}
	})

	t.Run("transcription completed token usage", func(t *testing.T) {
		raw := []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"i2","usage":{"type":"tokens","input_tokens":20,"output_tokens":6,"input_token_details":{"audio_tokens":18,"text_tokens":2}}}`)
		ev := rt.ParseServerEvent(raw)
		u := ev.Usage
		if u == nil || u.InputTokens == nil || *u.InputTokens != 20 || u.OutputTokens == nil || *u.OutputTokens != 6 {
			t.Fatalf("token usage = %+v", u)
		}
		if u.InputAudioTokens == nil || *u.InputAudioTokens != 18 || u.OutputTextTokens == nil || *u.OutputTextTokens != 6 {
			t.Errorf("token detail mapping = %+v", u)
		}
	})
}

func TestRealtimeClientInputVideoAppend(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")
	if RealtimeClientInputVideoAppend != RealtimeClientEventType("input-video-append") {
		t.Errorf("RealtimeClientInputVideoAppend = %q", RealtimeClientInputVideoAppend)
	}
	b, err := rt.SerializeClientEvent(RealtimeClientEvent{
		Type:  RealtimeClientInputVideoAppend,
		Video: "AAAA",
	})
	if err != nil {
		t.Fatalf("SerializeClientEvent video: %v", err)
	}
	// OpenAI Realtime drops video frames; SerializeClientEvent returns the nil
	// dropped-event sentinel so callers skip sending a frame.
	if b != nil {
		t.Errorf("video append serialization = %s, want nil (dropped)", string(b))
	}
}

func TestRealtimeSessionTranscriptionHintsMatrix(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")
	prompt := "technical discussion"
	lang := "en"

	extractTrans := func(t *testing.T, cfg SessionConfig) map[string]any {
		t.Helper()
		sess := rt.BuildSessionConfig(cfg)
		audio, _ := sess["audio"].(map[string]any)
		input, _ := audio["input"].(map[string]any)
		if input == nil {
			t.Fatalf("audio.input missing: %v", sess)
		}
		trans, _ := input["transcription"].(map[string]any)
		if trans == nil {
			t.Fatalf("transcription missing: %v", input)
		}
		return trans
	}

	// Also verify transcription is forwarded without InputAudioFormat set.
	{
		sess := rt.BuildSessionConfig(SessionConfig{
			InputAudioTranscription: &InputAudioTranscription{Model: strP("gpt-live-transcribe"), Prompt: &prompt},
		})
		audio, _ := sess["audio"].(map[string]any)
		input, _ := audio["input"].(map[string]any)
		if input == nil || input["transcription"] == nil {
			t.Errorf("transcription should be forwarded even when InputAudioFormat is nil: %v", sess)
		}
	}

	models := []string{
		"gpt-live-transcribe",
		"gpt-live-transcribe-2026-01-01",
		"gpt-transcribe",
		"gpt-transcribe-2026-02-01",
		"gpt-4o-transcribe",
		"gpt-4o-mini-transcribe",
		"whisper-1",
		"gpt-realtime-whisper",
		"gpt-realtime-whisper-2026-01-01",
		"gpt-4o-transcribe-diarize",
	}
	for _, model := range models {
		modelCopy := model
		// Conversation sessions: prompt forwarded unconditionally when non-nil,
		// keywords omitted regardless of model.
		trans := extractTrans(t, SessionConfig{
			InputAudioTranscription: &InputAudioTranscription{
				Model:    &modelCopy,
				Language: &lang,
				Prompt:   &prompt,
				Keywords: []string{"k1", "k2"},
			},
		})
		if trans["model"] != model {
			t.Errorf("%s model = %v", model, trans["model"])
		}
		if _, hasKw := trans["keywords"]; hasKw {
			t.Errorf("%s conversation session must omit keywords, got %v", model, trans)
		}
		if trans["prompt"] != prompt {
			t.Errorf("%s conversation prompt = %v, want %q", model, trans["prompt"], prompt)
		}

		// Transcription-intent sessions: keywords forwarded, prompt forwarded.
		transI := extractTrans(t, SessionConfig{
			Intent: "transcription",
			InputAudioTranscription: &InputAudioTranscription{
				Model:    &modelCopy,
				Language: &lang,
				Prompt:   &prompt,
				Keywords: []string{"k1", "k2"},
			},
		})
		if kws, ok := transI["keywords"].([]string); !ok || len(kws) != 2 {
			t.Errorf("%s transcription-intent keywords = %#v, want []string of 2", model, transI["keywords"])
		}
		if transI["prompt"] != prompt {
			t.Errorf("%s transcription-intent prompt = %v, want %q", model, transI["prompt"], prompt)
		}
	}

	// Default transcription model on conversation: prompt forwarded, keywords omitted.
	defTrans := extractTrans(t, SessionConfig{
		InputAudioTranscription: &InputAudioTranscription{Prompt: &prompt, Keywords: []string{"a"}},
	})
	if defTrans["model"] != "gpt-realtime-whisper" {
		t.Errorf("default model = %v", defTrans["model"])
	}
	if defTrans["prompt"] != prompt {
		t.Errorf("conversation default model prompt = %v, want forwarded", defTrans["prompt"])
	}
	if _, has := defTrans["keywords"]; has {
		t.Errorf("conversation session must omit keywords")
	}

	// Default transcription model on transcription-intent session: m.modelID.
	tSession := rt.BuildSessionConfig(SessionConfig{Intent: "transcription"})
	if tSession["type"] != "transcription" {
		t.Errorf("transcription session type = %v", tSession["type"])
	}
	if _, has := tSession["model"]; has {
		t.Errorf("transcription session must omit top-level model: %v", tSession)
	}
	tAudio := tSession["audio"].(map[string]any)
	tInput := tAudio["input"].(map[string]any)
	tTrans := tInput["transcription"].(map[string]any)
	if tTrans["model"] != "gpt-realtime" {
		t.Errorf("transcription-intent default transcription model = %v, want gpt-realtime (m.modelID)", tTrans["model"])
	}
}
