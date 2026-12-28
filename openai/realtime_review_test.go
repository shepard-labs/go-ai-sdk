package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func TestRealtimeGetServerWebSocketConfigAPIKeyResolver(t *testing.T) {
	seq := 0
	resolverErr := errors.New("token broker offline")
	fail := false
	p := CreateOpenAI(ProviderSettings{
		APIKey:  "static-key",
		BaseURL: "https://example.test/v1/",
		APIKeyResolver: func(ctx context.Context) (string, error) {
			if fail {
				return "", resolverErr
			}
			seq++
			return fmt.Sprintf("resolved-%d", seq), nil
		},
	}).(*openaiProvider)
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")

	cfg1, err := rt.GetServerWebSocketConfig("conversation")
	if err != nil {
		t.Fatalf("GetServerWebSocketConfig 1: %v", err)
	}
	if got := cfg1.Headers.Get("Authorization"); got != "Bearer resolved-1" {
		t.Errorf("first call Authorization = %q, want Bearer resolved-1", got)
	}
	if cfg1.URL != "wss://example.test/v1/realtime?model=gpt-realtime" {
		t.Errorf("URL = %q", cfg1.URL)
	}

	cfg2, err := rt.GetServerWebSocketConfig("transcription")
	if err != nil {
		t.Fatalf("GetServerWebSocketConfig 2: %v", err)
	}
	if got := cfg2.Headers.Get("Authorization"); got != "Bearer resolved-2" {
		t.Errorf("second call Authorization = %q, want Bearer resolved-2 (per-call resolution)", got)
	}
	if cfg2.URL != "wss://example.test/v1/realtime?intent=transcription" {
		t.Errorf("transcription URL = %q", cfg2.URL)
	}

	fail = true
	if _, err := rt.GetServerWebSocketConfig("conversation"); !errors.Is(err, resolverErr) {
		t.Errorf("resolver error should propagate, got %v", err)
	}
	if _, err := rt.GetServerWebSocketConfig("transcription"); !errors.Is(err, resolverErr) {
		t.Errorf("resolver error should propagate on transcription intent, got %v", err)
	}
}

func TestRealtimeGetServerWebSocketConfigURLValidation(t *testing.T) {
	cases := []struct {
		name    string
		baseURL string
		wantURL string
		wantErr bool
	}{
		{"https default", "https://api.openai.com/v1", "wss://api.openai.com/v1/realtime?model=m", false},
		{"wss passthrough", "wss://example.test/v1", "wss://example.test/v1/realtime?model=m", false},
		{"http to ws", "http://example.test:8080/v1", "ws://example.test:8080/v1/realtime?model=m", false},
		{"ws passthrough", "ws://example.test/v1", "ws://example.test/v1/realtime?model=m", false},
		{"strips trailing slashes query and fragment", "https://example.test/custom/v1///?old=1#frag", "wss://example.test/custom/v1/realtime?model=m", false},
		{"root path", "https://example.test", "wss://example.test/realtime?model=m", false},
		{"ftp scheme rejected", "ftp://example.test/v1", "", true},
		{"ssh scheme rejected", "ssh://example.test/v1", "", true},
		{"missing host rejected", "https:///v1", "", true},
		{"opaque url no host rejected", "ws:realtime", "", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newOpenAIForTest(&recordingFetcher{}, tc.baseURL)
			rt := p.ExperimentalRealtime().RealtimeModel("m")
			cfg, err := rt.GetServerWebSocketConfig("conversation")
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error for baseURL %q, got URL %q", tc.baseURL, cfg.URL)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if cfg.URL != tc.wantURL {
				t.Errorf("URL = %q, want %q", cfg.URL, tc.wantURL)
			}
		})
	}
}

func TestRealtimeIsKnownLiveModelIDExactOnly(t *testing.T) {
	for _, id := range []string{"gpt-live-1", "gpt-live-1.1", "gpt-live-1.2"} {
		if !isKnownLiveModelID(id) {
			t.Errorf("isKnownLiveModelID(%q) = false, want true", id)
		}
	}
	for _, id := range []string{"gpt-live-1.2-2026-01-01", "gpt-live-1-2026-01-01", "gpt-live-2", "gpt-live-1.3", "gpt-realtime"} {
		if isKnownLiveModelID(id) {
			t.Errorf("isKnownLiveModelID(%q) = true, want false", id)
		}
	}
}

func TestRealtimeTranscriptionIntentSessionConfig(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime-whisper")

	// BuildSessionConfig with transcription intent omits conversation sections.
	sess := rt.BuildSessionConfig(SessionConfig{
		Intent:           "transcription",
		Instructions:     "ignored",
		Voice:            "alloy",
		OutputModalities: []string{"audio"},
		Tools: []RealtimeToolDefinition{
			{Type: "function", Name: "fn"},
		},
		InputAudioFormat: &AudioFormat{Type: "audio/pcm"},
	})
	if sess["type"] != "transcription" {
		t.Errorf("session.type = %v, want transcription", sess["type"])
	}
	for _, key := range []string{"model", "instructions", "output_modalities", "tools", "tool_choice"} {
		if _, has := sess[key]; has {
			t.Errorf("transcription session must omit %q: %v", key, sess)
		}
	}
	audio := sess["audio"].(map[string]any)
	if _, has := audio["output"]; has {
		t.Errorf("transcription session must omit audio.output: %v", audio)
	}
	input := audio["input"].(map[string]any)
	trans := input["transcription"].(map[string]any)
	if trans["model"] != "gpt-realtime-whisper" {
		t.Errorf("input.transcription.model = %v, want m.modelID gpt-realtime-whisper", trans["model"])
	}

	// SerializeClientEvent session-update passes intent through.
	b, err := rt.SerializeClientEvent(RealtimeClientEvent{
		Type:    RealtimeClientSessionUpdate,
		Session: &SessionConfig{Intent: "transcription"},
	})
	if err != nil {
		t.Fatalf("SerializeClientEvent transcription session-update: %v", err)
	}
	var wire map[string]any
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	ws := wire["session"].(map[string]any)
	if ws["type"] != "transcription" {
		t.Errorf("wire session.type = %v", ws["type"])
	}

	// Each forbidden non-empty field is rejected with InvalidPromptError.
	for _, field := range []string{"instructions", "voice", "outputModalities", "outputAudioFormat", "outputAudioTranscription", "tools"} {
		cfg := SessionConfig{Intent: "transcription"}
		switch field {
		case "instructions":
			cfg.Instructions = "be brief"
		case "voice":
			cfg.Voice = "alloy"
		case "outputModalities":
			cfg.OutputModalities = []string{"text"}
		case "outputAudioFormat":
			cfg.OutputAudioFormat = &AudioFormat{Type: "audio/pcm"}
		case "outputAudioTranscription":
			cfg.OutputAudioTranscription = &OutputAudioTranscription{}
		case "tools":
			cfg.Tools = []RealtimeToolDefinition{{Type: "function", Name: "f"}}
		}
		_, err := rt.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientSessionUpdate, Session: &cfg})
		assertInvalidPromptErr(t, err)
		if !strings.Contains(err.Error(), field) {
			t.Errorf("error for %s should mention field name: %v", field, err)
		}
	}

	// Unsupported intent rejected.
	_, err = rt.SerializeClientEvent(RealtimeClientEvent{
		Type:    RealtimeClientSessionUpdate,
		Session: &SessionConfig{Intent: "translation"},
	})
	assertInvalidPromptErr(t, err)
}

func TestRealtimeProviderOptionsSpreadsOpenAINamespace(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")

	sess := rt.BuildSessionConfig(SessionConfig{
		Instructions: "built-in",
		ProviderOptions: ProviderOptions{
			"openai": map[string]any{
				"temperature":  0.4,
				"instructions": "from-provider-options",
			},
		},
	})
	if _, has := sess["openai"]; has {
		t.Errorf("session must not contain nested 'openai' key: %v", sess)
	}
	if sess["temperature"] != 0.4 || sess["instructions"] != "from-provider-options" {
		t.Errorf("openai provider options should spread into session: %v", sess)
	}

	b, err := rt.SerializeClientEvent(RealtimeClientEvent{
		Type: RealtimeClientSessionUpdate,
		Session: &SessionConfig{
			ProviderOptions: ProviderOptions{"openai": map[string]any{"turn_detection": map[string]any{"type": "none"}}},
		},
	})
	if err != nil {
		t.Fatalf("SerializeClientEvent: %v", err)
	}
	var wire struct {
		Session map[string]any `json:"session"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if _, has := wire.Session["openai"]; has {
		t.Errorf("wire session must not contain 'openai': %v", wire.Session)
	}
	if wire.Session["turn_detection"] == nil {
		t.Errorf("wire session should contain spread turn_detection: %v", wire.Session)
	}
}

func TestRealtimeParseServerEventNestedIDsAndDefaultStatus(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	rt := p.ExperimentalRealtime().RealtimeModel("gpt-realtime")

	cases := []struct {
		raw           string
		wantSessionID string
		wantItemID    string
	}{
		{`{"type":"session.created","session":{"id":"nested-sess"},"session_id":"top-sess"}`, "nested-sess", ""},
		{`{"type":"session.created","session":{"id":"nested-sess"}}`, "nested-sess", ""},
		{`{"type":"session.created","session_id":"top-sess"}`, "top-sess", ""},
		{`{"type":"response.output_item.added","item":{"id":"item-nested","type":"message"},"item_id":"item-top"}`, "", "item-nested"},
		{`{"type":"conversation.item.added","item":{"id":"item-only"}}`, "", "item-only"},
		{`{"type":"response.output_item.added","item_id":"item-top"}`, "", "item-top"},
	}
	for _, tc := range cases {
		ev := rt.ParseServerEvent([]byte(tc.raw))
		if ev.SessionID != tc.wantSessionID {
			t.Errorf("%s: SessionID = %q, want %q", tc.raw, ev.SessionID, tc.wantSessionID)
		}
		if ev.ItemID != tc.wantItemID {
			t.Errorf("%s: ItemID = %q, want %q", tc.raw, ev.ItemID, tc.wantItemID)
		}
	}

	for _, tc := range []struct {
		raw        string
		wantStatus string
	}{
		{`{"type":"response.done","response":{"id":"r1"}}`, "completed"},
		{`{"type":"response.done"}`, "completed"},
		{`{"type":"response.done","response":{"id":"r1","status":"incomplete"}}`, "incomplete"},
	} {
		ev := rt.ParseServerEvent([]byte(tc.raw))
		if ev.Type != RealtimeEventResponseDone || ev.Status != tc.wantStatus {
			t.Errorf("%s: Type/Status = %q/%q, want response-done/%q", tc.raw, ev.Type, ev.Status, tc.wantStatus)
		}
	}
}
