package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

type liveTestFetcher struct {
	calls     int
	lastReq   *http.Request
	lastBody  []byte
	status    int
	respBody  string
	respError error
}

func (f *liveTestFetcher) Do(req *http.Request) (*http.Response, error) {
	f.calls++
	f.lastReq = req
	if req.Body != nil {
		b, _ := io.ReadAll(req.Body)
		f.lastBody = b
	}
	if f.respError != nil {
		return nil, f.respError
	}
	status := f.status
	if status == 0 {
		status = 200
	}
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(f.respBody)),
	}, nil
}

func newLiveTestModel(t *testing.T) (*openaiLiveRealtimeModel, *openaiProvider) {
	t.Helper()
	p := newOpenAIForTest(&liveTestFetcher{}, "https://example.test/v1")
	lm, ok := newLiveRealtimeModel(p, "gpt-live-1").(*openaiLiveRealtimeModel)
	if !ok {
		t.Fatalf("expected *openaiLiveRealtimeModel")
	}
	return lm, p
}

func mustJSONMap(t *testing.T, b []byte, err error) map[string]any {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal %s: %v", string(b), err)
	}
	return m
}

func serializeLiveMap(t *testing.T, m *openaiLiveRealtimeModel, ev RealtimeClientEvent) map[string]any {
	t.Helper()
	b, err := m.SerializeClientEvent(ev)
	return mustJSONMap(t, b, err)
}

func assertErrorType[T error](t *testing.T, err error) T {
	t.Helper()
	var target T
	if !errors.As(err, &target) {
		t.Fatalf("expected error of type %T, got %v", target, err)
	}
	return target
}

func TestLiveBuildSessionConfigDefaults(t *testing.T) {
	m, _ := newLiveTestModel(t)

	for _, transport := range []string{"", "websocket"} {
		got, err := m.BuildLiveSessionConfig(SessionConfig{}, transport)
		if err != nil {
			t.Fatalf("BuildLiveSessionConfig(%q): %v", transport, err)
		}
		want := map[string]any{
			"model": "gpt-live-1",
			"audio": map[string]any{
				"format": map[string]any{"type": "audio/pcm", "rate": 24000},
				"output": map[string]any{"voice": "marin"},
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("transport %q session = %#v, want %#v", transport, got, want)
		}
	}

	got, err := m.BuildLiveSessionConfig(SessionConfig{Instructions: "Be concise.", Voice: "alloy"}, "websocket")
	if err != nil {
		t.Fatal(err)
	}
	if got["instructions"] != "Be concise." {
		t.Errorf("instructions = %v", got["instructions"])
	}
	audio := got["audio"].(map[string]any)
	if audio["output"].(map[string]any)["voice"] != "alloy" {
		t.Errorf("voice = %v", audio["output"])
	}

	// WebRTC omits audio.format and includes model.
	rtc, err := m.BuildLiveSessionConfig(SessionConfig{}, "webrtc")
	if err != nil {
		t.Fatal(err)
	}
	wantRTC := map[string]any{
		"model": "gpt-live-1",
		"audio": map[string]any{"output": map[string]any{"voice": "marin"}},
	}
	if !reflect.DeepEqual(rtc, wantRTC) {
		t.Errorf("webrtc session = %#v, want %#v", rtc, wantRTC)
	}

	// Interface BuildSessionConfig uses websocket and returns nil on error.
	if gotBS := m.BuildSessionConfig(SessionConfig{Instructions: "hi", Voice: "alloy"}); gotBS["instructions"] != "hi" || !reflect.DeepEqual(gotBS["audio"], got["audio"]) {
		t.Errorf("BuildSessionConfig audio mismatch: %#v", gotBS)
	}
	if nilBS := m.BuildSessionConfig(SessionConfig{Tools: []RealtimeToolDefinition{{Name: "f"}}}); nilBS != nil {
		t.Errorf("expected nil BuildSessionConfig on invalid config, got %#v", nilBS)
	}

	_, err = m.BuildLiveSessionConfig(SessionConfig{}, "tcp")
	assertErrorType[InvalidPromptError](t, err)
}

func TestLiveSessionConfigUnsupportedFields(t *testing.T) {
	m, _ := newLiveTestModel(t)
	model := "gpt-realtime-whisper"
	cases := []struct {
		name string
		cfg  SessionConfig
		want string
	}{
		{"outputModalities", SessionConfig{OutputModalities: []string{"audio"}}, "outputModalities"},
		{"inputAudioTranscription", SessionConfig{InputAudioTranscription: &InputAudioTranscription{Model: &model}}, "inputAudioTranscription"},
		{"outputAudioTranscription", SessionConfig{OutputAudioTranscription: &OutputAudioTranscription{}}, "outputAudioTranscription"},
		{"turnDetection", SessionConfig{TurnDetection: &TurnDetection{Type: "server-vad"}}, "turnDetection"},
		{"tools", SessionConfig{Tools: []RealtimeToolDefinition{{Type: "function", Name: "f"}}}, "tools"},
	}
	for _, tc := range cases {
		_, err := m.BuildLiveSessionConfig(tc.cfg, "websocket")
		ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
		wantMsg := "OpenAI Live session setting: " + tc.want
		if ufe.Functionality != wantMsg {
			t.Errorf("%s: Functionality = %q, want %q", tc.name, ufe.Functionality, wantMsg)
		}
	}
}

func TestLiveSessionConfigSpeechEagernessAndStore(t *testing.T) {
	m, _ := newLiveTestModel(t)
	for _, eager := range []string{"low", "medium", "high"} {
		cfg := SessionConfig{ProviderOptions: ProviderOptions{"openai": {"speechEagerness": eager}}}
		for _, transport := range []string{"websocket", "webrtc"} {
			got, err := m.BuildLiveSessionConfig(cfg, transport)
			if err != nil {
				t.Fatalf("speechEagerness %s on %s: %v", eager, transport, err)
			}
			if got["speech_eagerness"] != eager {
				t.Errorf("speech_eagerness = %v, want %s", got["speech_eagerness"], eager)
			}
			if _, ok := got["speechEagerness"]; ok {
				t.Errorf("unexpected camelCase speechEagerness key in %v", got)
			}
		}
		wsBytes, err := m.SerializeClientEvent(RealtimeClientEvent{
			Type:    RealtimeClientSessionStart,
			Session: &cfg,
		})
		payload := mustJSONMap(t, wsBytes, err)
		sess := payload["session"].(map[string]any)
		if sess["speech_eagerness"] != eager {
			t.Errorf("session-start speech_eagerness = %v", sess["speech_eagerness"])
		}
	}

	for _, opts := range []map[string]any{{}, {"speechEagerness": nil}} {
		got, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": opts}}, "websocket")
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := got["speech_eagerness"]; ok {
			t.Errorf("expected speech_eagerness omitted for %v", opts)
		}
	}

	for _, bad := range []any{"HIGH", "extreme", "", 1, true} {
		cfg := SessionConfig{ProviderOptions: ProviderOptions{"openai": {"speechEagerness": bad}}}
		_, err := m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientSessionStart, Session: &cfg})
		assertErrorType[InvalidPromptError](t, err)
	}
	// Explicit nil is treated as unset (like undefined in JS).
	if _, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"speechEagerness": nil}}}, "websocket"); err != nil {
		t.Errorf("nil speechEagerness should be omitted: %v", err)
	}

	for _, store := range []bool{true, false} {
		got, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"store": store}}}, "websocket")
		if err != nil {
			t.Fatal(err)
		}
		if got["store"] != store {
			t.Errorf("store = %v, want %v", got["store"], store)
		}
	}
	if _, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"store": "true"}}}, "websocket"); err == nil {
		t.Error("expected non-bool store rejected")
	}
}

func TestLiveSessionConfigDelegationAndClientPermissions(t *testing.T) {
	m, p := newLiveTestModel(t)

	// Omitted vs explicit null vs client delegation.
	empty, err := m.BuildLiveSessionConfig(SessionConfig{}, "websocket")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := empty["delegation"]; ok {
		t.Error("expected delegation omitted by default")
	}
	withNull, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"delegation": nil}}}, "websocket")
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := withNull["delegation"]; !ok || v != nil {
		t.Errorf("expected delegation: nil, got %#v (present=%v)", v, ok)
	}

	// WebRTC native client permissions with client delegation.
	cfg := SessionConfig{ProviderOptions: ProviderOptions{"openai": {
		"delegation": map[string]any{"type": "client"},
		"client": map[string]any{
			"dataChannel": map[string]any{
				"allowedClientEvents": []string{"session.close", "session.thinking.append"},
				"allowedServerEvents": []map[string]any{
					{"type": "session.started"},
					{"type": "session.closed"},
					{"type": "response.event", "responseEvent": "response.completed"},
				},
			},
		},
	}}}
	got, err := m.BuildLiveSessionConfig(cfg, "webrtc")
	if err != nil {
		t.Fatalf("BuildLiveSessionConfig webrtc client: %v", err)
	}
	wantClient := map[string]any{
		"data_channel": map[string]any{
			"allowed_client_events": []string{"session.close", "session.thinking.append"},
			"allowed_server_events": []map[string]any{
				{"type": "session.started"},
				{"type": "session.closed"},
				{"type": "response.event", "response_event": "response.completed"},
			},
		},
	}
	if !reflect.DeepEqual(got["client"], wantClient) {
		t.Errorf("client wire = %#v, want %#v", got["client"], wantClient)
	}
	if !reflect.DeepEqual(got["delegation"], map[string]any{"type": "client"}) {
		t.Errorf("delegation = %#v", got["delegation"])
	}

	// session-start over WebSocket rejects client permissions, but session-start
	// without client works and preserves delegation null / client object.
	_, err = m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientSessionStart, Session: &cfg})
	ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
	if ufe.Functionality != "OpenAI Live client permissions outside WebRTC startup" {
		t.Errorf("unexpected Functionality: %q", ufe.Functionality)
	}
	for _, opts := range []map[string]any{
		{},
		{"delegation": nil},
		{"delegation": map[string]any{"type": "client"}},
	} {
		payload := serializeLiveMap(t, m, RealtimeClientEvent{
			Type:    RealtimeClientSessionStart,
			Session: &SessionConfig{ProviderOptions: ProviderOptions{"openai": opts}},
		})
		sess := payload["session"].(map[string]any)
		if opts["delegation"] == nil {
			if _, present := sess["delegation"]; !present {
				if _, inOpts := opts["delegation"]; inOpts {
					t.Errorf("expected delegation key present for %v", opts)
				}
			}
		} else if !reflect.DeepEqual(sess["delegation"], opts["delegation"]) {
			t.Errorf("delegation = %#v, want %#v", sess["delegation"], opts["delegation"])
		}
	}

	// Omitted, "all", and empty RTC permissions are preserved distinctly.
	dcCases := []struct {
		in   map[string]any
		want map[string]any
	}{
		{map[string]any{}, map[string]any{}},
		{
			map[string]any{"allowedClientEvents": "all", "allowedServerEvents": "all"},
			map[string]any{"allowed_client_events": "all", "allowed_server_events": "all"},
		},
		{
			map[string]any{"allowedClientEvents": []string{}, "allowedServerEvents": []map[string]any{}},
			map[string]any{"allowed_client_events": []string{}, "allowed_server_events": []map[string]any{}},
		},
	}
	for _, tc := range dcCases {
		got, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {
			"client": map[string]any{"dataChannel": tc.in},
		}}}, "webrtc")
		if err != nil {
			t.Fatalf("dataChannel %v: %v", tc.in, err)
		}
		dc := got["client"].(map[string]any)["data_channel"]
		// Round-trip via JSON so nil vs empty slices compare cleanly.
		gotJSON, _ := jsonMarshal(dc)
		wantJSON, _ := jsonMarshal(tc.want)
		if string(gotJSON) != string(wantJSON) {
			t.Errorf("dataChannel %v -> %s, want %s", tc.in, gotJSON, wantJSON)
		}
	}

	// Malformed RTC selectors and client objects.
	badDC := []map[string]any{
		{"allowedServerEvents": []string{"session.started"}},
		{"allowedServerEvents": []map[string]any{{"type": "response.event"}}},
		{"allowedServerEvents": []map[string]any{{"type": "session.started", "responseEvent": "response.created"}}},
		{"allowedServerEvents": []map[string]any{{"type": "response.event", "response_event": "response.created"}}},
		{"allowedClientEvents": true},
		{"allowedClientEvents": "most"},
		{"extra": []string{}},
	}
	for _, dc := range badDC {
		_, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {
			"client": map[string]any{"dataChannel": dc},
		}}}, "webrtc")
		if err == nil {
			t.Errorf("expected malformed dataChannel %v to fail", dc)
		}
	}
	// client without dataChannel fails.
	_, err = m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {
		"client": map[string]any{},
	}}}, "webrtc")
	assertErrorType[InvalidPromptError](t, err)

	// Responses delegation rejected on all paths before any socket send or HTTP fetch.
	fetcher := &liveTestFetcher{}
	p.fetch = fetcher
	for _, delegation := range []map[string]any{
		{"type": "responses"},
		{"type": "responses", "responses": map[string]any{"model": "test-model"}},
	} {
		badCfg := &SessionConfig{ProviderOptions: ProviderOptions{"openai": {"delegation": delegation}}}
		_, err := m.BuildLiveSessionConfig(*badCfg, "websocket")
		ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
		if !strings.Contains(ufe.Functionality, "only client delegation is supported") {
			t.Errorf("unexpected delegation error: %q", ufe.Functionality)
		}
		_, err = m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientSessionStart, Session: badCfg})
		assertErrorType[UnsupportedFunctionalityError](t, err)
		_, err = m.DoCreateWebRTCSession(context.Background(), "offer-sdp", badCfg)
		assertErrorType[UnsupportedFunctionalityError](t, err)
	}
	if fetcher.calls != 0 {
		t.Errorf("expected no HTTP calls for rejected delegation, got %d", fetcher.calls)
	}

	// Strict top-level openai options keys and malformed delegation objects.
	for _, opts := range []map[string]any{
		{"tools": []any{}},
		{"extra": 1},
		{"delegation": map[string]any{"type": "client", "client": map[string]any{}}},
		{"delegation": map[string]any{"type": "client", "responses": map[string]any{}}},
		{"delegation": "client"},
		{"delegation": 42},
	} {
		_, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": opts}}, "websocket")
		assertErrorType[InvalidPromptError](t, err)
	}
}

func TestLiveSessionConfigInputAndOptions(t *testing.T) {
	m, _ := newLiveTestModel(t)

	validInput := []map[string]any{
		{"type": "message", "role": "developer", "content": []map[string]any{{"type": "input_text", "text": "dev"}}},
		{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_text", "text": "hi"}}},
		{"type": "message", "role": "assistant", "content": []map[string]any{{"type": "text", "text": "hello"}}},
		{"type": "message", "role": "assistant", "content": []map[string]any{{"type": "output_text", "text": "there"}}},
	}
	got, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"input": validInput}}}, "websocket")
	if err != nil {
		t.Fatalf("valid input rejected: %v", err)
	}
	inBytes, _ := jsonMarshal(got["input"])
	wantIn, _ := jsonMarshal(validInput)
	if string(inBytes) != string(wantIn) {
		t.Errorf("input = %s, want %s", inBytes, wantIn)
	}

	// Empty input array preserved.
	emptyInput, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"input": []any{}}}}, "webrtc")
	if err != nil {
		t.Fatal(err)
	}
	eb, _ := jsonMarshal(emptyInput["input"])
	if string(eb) != "[]" {
		t.Errorf("empty input serialized as %s, want []", eb)
	}

	tooMany := make([]map[string]any, 129)
	for i := range tooMany {
		tooMany[i] = map[string]any{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_text", "text": "x"}}}
	}
	badInputs := []any{
		[]map[string]any{{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_image", "image_url": "https://example.com/x.png"}}}},
		tooMany,
		[]map[string]any{{"type": "message", "role": "system", "content": []map[string]any{{"type": "input_text", "text": "x"}}}},
		[]map[string]any{{"type": "message", "role": "user", "content": []map[string]any{}}},
		[]map[string]any{{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}}}},
		[]map[string]any{{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_text", "text": "x"}}, "extra": true}},
		"not-an-array",
	}
	for i, in := range badInputs {
		_, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"input": in}}}, "websocket")
		if err == nil {
			t.Errorf("badInputs[%d] accepted, want error", i)
		}
	}
}

func TestLiveSessionConfigVoiceAndAudioFormats(t *testing.T) {
	m, _ := newLiveTestModel(t)

	// Custom voice object.
	got, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {
		"voice": map[string]any{"id": "my-voice"},
	}}}, "websocket")
	if err != nil {
		t.Fatal(err)
	}
	voiceVal := got["audio"].(map[string]any)["output"].(map[string]any)["voice"]
	if !reflect.DeepEqual(voiceVal, map[string]any{"id": "my-voice"}) {
		t.Errorf("voice option wire = %#v", voiceVal)
	}

	// Voice conflict.
	_, err = m.BuildLiveSessionConfig(SessionConfig{
		Voice:           "marin",
		ProviderOptions: ProviderOptions{"openai": {"voice": map[string]any{"id": "my-voice"}}},
	}, "websocket")
	ipe := assertErrorType[InvalidPromptError](t, err)
	if ipe.Message != "Choose either voice or providerOptions.openai.voice." {
		t.Errorf("voice conflict message = %q", ipe.Message)
	}

	// Invalid voice objects.
	for _, v := range []any{map[string]any{"id": ""}, map[string]any{"id": "x", "extra": 1}, map[string]any{}, "marin", 123} {
		if _, err := m.BuildLiveSessionConfig(SessionConfig{ProviderOptions: ProviderOptions{"openai": {"voice": v}}}, "websocket"); err == nil {
			t.Errorf("expected invalid voice %v rejected", v)
		}
	}

	rate := func(r int) *int { return &r }
	// Valid audio formats and input ?? output precedence.
	formatCases := []struct {
		in, out *AudioFormat
		want    map[string]any
	}{
		{&AudioFormat{Type: "audio/pcm", Rate: rate(16000)}, nil, map[string]any{"type": "audio/pcm", "rate": 16000}},
		{nil, &AudioFormat{Type: "audio/pcm", Rate: rate(16000)}, map[string]any{"type": "audio/pcm", "rate": 16000}},
		{&AudioFormat{Type: "audio/pcma", Rate: rate(8000)}, &AudioFormat{Type: "audio/pcma", Rate: rate(8000)}, map[string]any{"type": "audio/pcma", "rate": 8000}},
		{&AudioFormat{Type: "audio/pcmu", Rate: rate(8000)}, nil, map[string]any{"type": "audio/pcmu", "rate": 8000}},
	}
	for _, tc := range formatCases {
		got, err := m.BuildLiveSessionConfig(SessionConfig{InputAudioFormat: tc.in, OutputAudioFormat: tc.out}, "websocket")
		if err != nil {
			t.Fatalf("format case %+v: %v", tc, err)
		}
		f := got["audio"].(map[string]any)["format"]
		if !reflect.DeepEqual(f, tc.want) {
			t.Errorf("format = %#v, want %#v", f, tc.want)
		}
	}

	// Invalid formats.
	badFormats := []*AudioFormat{
		{Type: "audio/pcm", Rate: rate(8000)},
		{Type: "audio/pcm", Rate: nil},
		{Type: "audio/pcma", Rate: rate(16000)},
		{Type: "audio/opus", Rate: rate(24000)},
	}
	for _, bf := range badFormats {
		if _, err := m.BuildLiveSessionConfig(SessionConfig{InputAudioFormat: bf}, "websocket"); err == nil {
			t.Errorf("expected invalid input format %+v rejected", bf)
		}
		if _, err := m.BuildLiveSessionConfig(SessionConfig{OutputAudioFormat: bf}, "websocket"); err == nil {
			t.Errorf("expected invalid output format %+v rejected", bf)
		}
	}

	// Mismatched formats.
	_, err = m.BuildLiveSessionConfig(SessionConfig{
		InputAudioFormat:  &AudioFormat{Type: "audio/pcm", Rate: rate(24000)},
		OutputAudioFormat: &AudioFormat{Type: "audio/pcm", Rate: rate(16000)},
	}, "websocket")
	ipe = assertErrorType[InvalidPromptError](t, err)
	if ipe.Message != "OpenAI Live requires the same input and output audio format." {
		t.Errorf("mismatch message = %q", ipe.Message)
	}

	// WebRTC rejects fixed audio formats.
	_, err = m.BuildLiveSessionConfig(SessionConfig{InputAudioFormat: &AudioFormat{Type: "audio/pcm", Rate: rate(24000)}}, "webrtc")
	ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
	if ufe.Functionality != "Fixed audio formats for OpenAI Live WebRTC; audio is negotiated through SDP" {
		t.Errorf("webrtc format Functionality = %q", ufe.Functionality)
	}
}

func TestLiveSerializeClientEventShapesAndRejections(t *testing.T) {
	m, _ := newLiveTestModel(t)

	// session-start without Session or EventID.
	got := serializeLiveMap(t, m, RealtimeClientEvent{Type: RealtimeClientSessionStart})
	if got["type"] != "session.start" {
		t.Errorf("type = %v", got["type"])
	}
	if _, ok := got["event_id"]; ok {
		t.Error("event_id should be omitted when empty")
	}
	sess := got["session"].(map[string]any)
	if sess["model"] != "gpt-live-1" {
		t.Errorf("session model = %v", sess["model"])
	}

	// session-start with EventID and Session.
	got = serializeLiveMap(t, m, RealtimeClientEvent{
		Type:    RealtimeClientSessionStart,
		EventID: "evt_start",
		Session: &SessionConfig{Instructions: "hi"},
	})
	if got["event_id"] != "evt_start" || got["session"].(map[string]any)["instructions"] != "hi" {
		t.Errorf("session-start payload = %#v", got)
	}

	simpleCases := []struct {
		evType RealtimeClientEventType
		want   map[string]any
	}{
		{RealtimeClientSessionClose, map[string]any{"type": "session.close"}},
		{RealtimeClientInputAudioAppend, map[string]any{"type": "session.input_audio.append", "audio": "AAAA"}},
		{RealtimeClientInputAudioMute, map[string]any{"type": "session.input_audio.mute"}},
		{RealtimeClientInputAudioUnmute, map[string]any{"type": "session.input_audio.unmute"}},
	}
	for _, tc := range simpleCases {
		got := serializeLiveMap(t, m, RealtimeClientEvent{Type: tc.evType, Audio: "AAAA"})
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s -> %#v, want %#v", tc.evType, got, tc.want)
		}
		got = serializeLiveMap(t, m, RealtimeClientEvent{Type: tc.evType, Audio: "AAAA", EventID: "e-1"})
		tc.want["event_id"] = "e-1"
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s with EventID -> %#v, want %#v", tc.evType, got, tc.want)
		}
		delete(tc.want, "event_id")
	}

	// session-update rejected.
	_, err := m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientSessionUpdate, Session: &SessionConfig{Instructions: "x"}})
	ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
	if ufe.Functionality != "OpenAI Live session-update; startup settings are immutable; use context-append or input-audio-mute/input-audio-unmute" {
		t.Errorf("session-update Functionality = %q", ufe.Functionality)
	}

	// context-append default thinking + null delegation_id.
	b, err := m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientContextAppend, Content: "", DelegationID: nil})
	got = mustJSONMap(t, b, err)
	want := map[string]any{"type": "session.thinking.append", "content": "", "delegation_id": nil}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("context-append default = %#v, want %#v", got, want)
	}
	// Verify raw JSON literally contains "delegation_id":null (not omitted).
	if !strings.Contains(string(b), `"delegation_id":null`) {
		t.Errorf("expected literal null delegation_id in %s", b)
	}

	// context-append explicit instructions channel + string delegation_id + event_id.
	delID := "del-123"
	got = serializeLiveMap(t, m, RealtimeClientEvent{
		Type:            RealtimeClientContextAppend,
		EventID:         "ev-ctx",
		Content:         "context",
		DelegationID:    &delID,
		ProviderOptions: ProviderOptions{"openai": {"channel": "instructions"}},
	})
	want = map[string]any{"type": "session.instructions.append", "content": "context", "delegation_id": "del-123", "event_id": "ev-ctx"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("context-append instructions = %#v, want %#v", got, want)
	}

	got = serializeLiveMap(t, m, RealtimeClientEvent{
		Type:            RealtimeClientContextAppend,
		Content:         "c",
		DelegationID:    nil,
		ProviderOptions: ProviderOptions{"openai": {"channel": "commentary"}},
	})
	if got["type"] != "session.commentary.append" {
		t.Errorf("commentary type = %v", got["type"])
	}

	// Invalid context-append inputs.
	emptyDel := ""
	_, err = m.SerializeClientEvent(RealtimeClientEvent{Type: RealtimeClientContextAppend, DelegationID: &emptyDel})
	assertErrorType[InvalidPromptError](t, err)
	for _, opts := range []map[string]any{
		{"channel": "invalid"},
		{"channel": 123},
		{"channel": "thinking", "extra": true},
		{"delegationId": "x"},
	} {
		_, err := m.SerializeClientEvent(RealtimeClientEvent{
			Type:            RealtimeClientContextAppend,
			Content:         "c",
			DelegationID:    nil,
			ProviderOptions: ProviderOptions{"openai": opts},
		})
		assertErrorType[InvalidPromptError](t, err)
	}

	// Legacy voice-turn commands rejected.
	rejectedTypes := []RealtimeClientEventType{
		RealtimeClientInputAudioCommit,
		RealtimeClientInputAudioClear,
		RealtimeClientConversationItemCreate,
		RealtimeClientConversationItemTruncate,
		RealtimeClientResponseCreate,
		RealtimeClientResponseCancel,
		RealtimeClientInputVideoAppend,
		RealtimeClientEventType("bogus-command"),
	}
	for _, rt := range rejectedTypes {
		_, err := m.SerializeClientEvent(RealtimeClientEvent{Type: rt})
		ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
		wantMsg := "OpenAI Live command: " + string(rt) + "; use continuous audio and context-append instead of voice-turn commands"
		if ufe.Functionality != wantMsg {
			t.Errorf("type %s Functionality = %q, want %q", rt, ufe.Functionality, wantMsg)
		}
	}
}

func TestLiveParseServerEventKnownTypes(t *testing.T) {
	m, _ := newLiveTestModel(t)

	cases := []struct {
		raw  string
		want RealtimeServerEvent
	}{
		{
			`{"type":"session.started","session":{"id":"session-1","model":"gpt-live-1"}}`,
			RealtimeServerEvent{Type: RealtimeEventSessionStarted, SessionID: "session-1", DelegationMode: "client"},
		},
		{
			`{"type":"session.started","session":{"id":"live_1","delegation":{"type":"responses"}}}`,
			RealtimeServerEvent{Type: RealtimeEventSessionStarted, SessionID: "live_1", DelegationMode: "provider"},
		},
		{
			`{"type":"session.started","session":{"id":"live_1","delegation":null}}`,
			RealtimeServerEvent{Type: RealtimeEventSessionStarted, SessionID: "live_1", DelegationMode: "client"},
		},
		{
			`{"type":"session.closed","session":{"id":"session-1"},"usage":{"seconds":12},"reason":"close_requested"}`,
			RealtimeServerEvent{Type: RealtimeEventSessionClosed, SessionID: "session-1", Reason: "close_requested", Usage: &RealtimeUsage{Seconds: float64Ptr(12)}},
		},
		{
			`{"type":"session.closed","usage":{"seconds":0,"active_seconds":0},"reason":"connection_lost"}`,
			RealtimeServerEvent{Type: RealtimeEventSessionClosed, Reason: "connection_lost", Usage: &RealtimeUsage{Seconds: float64Ptr(0)}},
		},
		{
			`{"type":"session.usage.updated","usage":{"seconds":12},"context_window":{"usage_ratio":0.42}}`,
			RealtimeServerEvent{Type: RealtimeEventSessionUsage, Usage: &RealtimeUsage{Seconds: float64Ptr(12)}, ContextWindowUsageRatio: float64Ptr(0.42)},
		},
		{
			`{"type":"session.usage.updated","usage":{"seconds":20,"active_seconds":14,"paused_seconds":6}}`,
			RealtimeServerEvent{Type: RealtimeEventSessionUsage, Usage: &RealtimeUsage{Seconds: float64Ptr(20)}},
		},
		{
			`{"type":"session.output_audio.delta","delta":"AAAA"}`,
			RealtimeServerEvent{Type: RealtimeEventAudioChunk, Delta: "AAAA"},
		},
		{
			`{"type":"session.input_transcript.delta","delta":" hello","start_ms":100,"end_ms":200}`,
			RealtimeServerEvent{Type: RealtimeEventTranscriptFragment, Speaker: "user", Delta: " hello", StartMs: float64Ptr(100), EndMs: float64Ptr(200)},
		},
		{
			`{"type":"session.output_transcript.delta","delta":"Hi ","start_ms":120,"end_ms":210}`,
			RealtimeServerEvent{Type: RealtimeEventTranscriptFragment, Speaker: "assistant", Delta: "Hi ", StartMs: float64Ptr(120), EndMs: float64Ptr(210)},
		},
		{
			`{"type":"session.delegation.created","offset_ms":1000,"delegation":{"id":"opaque-delegation","target":"client","type":"delegation"}}`,
			RealtimeServerEvent{Type: RealtimeEventDelegationCreated, DelegationID: "opaque-delegation", Target: "client", OffsetMs: float64Ptr(1000)},
		},
		{
			`{"type":"session.delegation.created","delegation":{"id":"d1","target":"responses","response_id":"resp-9"}}`,
			RealtimeServerEvent{Type: RealtimeEventDelegationCreated, DelegationID: "d1", Target: "provider", ResponseID: "resp-9"},
		},
		{
			`{"type":"session.delegation.created","delegation":{"id":"d2"}}`,
			RealtimeServerEvent{Type: RealtimeEventDelegationCreated, DelegationID: "d2"},
		},
		{
			`{"type":"session.updated","session":{"id":"session-1"},"client_event_id":"update-1"}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.update", ClientEventID: "update-1"},
		},
		{
			`{"type":"session.input_audio.muted","client_event_id":"mute-1"}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.input_audio.mute", ClientEventID: "mute-1"},
		},
		{
			`{"type":"session.input_audio.unmuted"}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.input_audio.unmute"},
		},
		{
			`{"type":"session.instructions.appended","client_event_id":"append-1","start_ms":10,"end_ms":20}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.instructions.append", ClientEventID: "append-1"},
		},
		{
			`{"type":"session.thinking.appended","start_ms":10,"end_ms":20}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.thinking.append"},
		},
		{
			`{"type":"session.commentary.appended","start_ms":10,"end_ms":20}`,
			RealtimeServerEvent{Type: RealtimeEventCommandAcknowledged, Command: "session.commentary.append"},
		},
		{
			`{"type":"error","error":{"message":"Rejected","code":"immutable_field_update","client_event_id":"update-1"}}`,
			RealtimeServerEvent{Type: RealtimeEventError, Message: "Rejected", Code: "immutable_field_update", ClientEventID: "update-1"},
		},
		{
			`{"type":"error","error":{"message":"Rejected","code":null}}`,
			RealtimeServerEvent{Type: RealtimeEventError, Message: "Rejected"},
		},
		{
			`{"type":"error","error":{"message":"Rejected","code":"rejected"}}`,
			RealtimeServerEvent{Type: RealtimeEventError, Message: "Rejected", Code: "rejected"},
		},
		{
			`{"type":"error","event_id":"event_3","error":{"type":"invalid_request_error","code":"invalid_value","message":"Invalid value"}}`,
			RealtimeServerEvent{Type: RealtimeEventError, Message: "Invalid value", Code: "invalid_value"},
		},
	}

	for _, tc := range cases {
		raw := []byte(tc.raw)
		got := m.ParseServerEvent(raw)
		tc.want.Raw = raw
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("ParseServerEvent(%s)\n got: %#v\nwant: %#v", tc.raw, got, tc.want)
		}
	}

	// Cumulative usage snapshots retained (not summed).
	for _, secs := range []float64{1, 2, 2, 3} {
		raw := []byte(`{"type":"session.usage.updated","usage":{"seconds":` + strings.TrimRight(strings.TrimRight(jsonNumber(secs), "0"), ".") + `}}`)
		got := m.ParseServerEvent(raw)
		if got.Type != RealtimeEventSessionUsage || got.Usage == nil || *got.Usage.Seconds != secs {
			t.Errorf("usage snapshot %v -> %#v", secs, got)
		}
	}
}

func float64Ptr(f float64) *float64 { return &f }

func jsonNumber(f float64) string {
	b, _ := jsonMarshal(f)
	return string(b)
}

func TestLiveParseServerEventCustomAndParserClosure(t *testing.T) {
	m, _ := newLiveTestModel(t)

	// Fresh pure parser closures.
	p1 := m.CreateLiveServerEventParser()
	p2 := m.CreateLiveServerEventParser()
	if reflect.ValueOf(p1).Pointer() == 0 || reflect.ValueOf(p2).Pointer() == 0 {
		t.Fatal("nil parser closure")
	}

	for _, rawStr := range []string{
		`{"type":"response.event","delegation_id":"opaque","event":{"type":"response.completed"}}`,
		`{"type":"response.event","event":null}`,
		`{"type":"response.event"}`,
		`{"type":"future.event","additional":true}`,
		`{"type":"response.completed","response":{"id":"r1"}}`,
		`{"type":"response.output_text.delta","delta":"hi"}`,
	} {
		raw := []byte(rawStr)
		want := RealtimeServerEvent{Type: RealtimeEventCustom, RawType: mustRawType(t, raw), Raw: raw}
		for _, fn := range []func([]byte) []RealtimeServerEvent{p1, p2, m.CreateLiveServerEventParser()} {
			got := fn(raw)
			if len(got) != 1 || !reflect.DeepEqual(got[0], want) {
				t.Errorf("parser(%s) = %#v, want [%#v]", rawStr, got, want)
			}
		}
		direct := m.ParseServerEvent(raw)
		if !reflect.DeepEqual(direct, want) {
			t.Errorf("direct ParseServerEvent(%s) = %#v, want %#v", rawStr, direct, want)
		}
	}

	// createServerEventParser also normalizes session.started.
	res := p1([]byte(`{"type":"session.started","session":{"id":"s1","delegation":{"type":"responses"}}}`))
	if len(res) != 1 || res[0].DelegationMode != "provider" || res[0].SessionID != "s1" {
		t.Errorf("parser session.started = %#v", res)
	}
}

func mustRawType(t *testing.T, raw []byte) string {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	return m["type"].(string)
}

func TestLiveParseServerEventInvalidKnownEvents(t *testing.T) {
	m, _ := newLiveTestModel(t)

	invalidRaws := []string{
		`null`,
		`"not an event object"`,
		`123`,
		`[1,2]`,
		`{`,
		`{}`,
		`{"type":123}`,
		`{"type":"session.started"}`,
		`{"type":"session.started","session":{"id":""}}`,
		`{"type":"session.started","session":{"id":"s1","delegation":{"type":"other"}}}`,
		`{"type":"session.started","session":{"id":"s1","delegation":42}}`,
		`{"type":"session.closed","session":{"id":"session-1"},"reason":"close_requested"}`,
		`{"type":"session.closed","usage":{"seconds":1}}`,
		`{"type":"session.closed","session":{"id":123},"usage":{"seconds":1},"reason":"expired"}`,
		`{"type":"session.closed","session":null,"usage":{"seconds":-0.1},"reason":"x"}`,
		`{"type":"session.usage.updated","usage":{"seconds":-1}}`,
		`{"type":"session.usage.updated","usage":{"seconds":"1"}}`,
		`{"type":"session.usage.updated","usage":{"seconds":1},"context_window":{"usage_ratio":"0.2"}}`,
		`{"type":"session.usage.updated","usage":{"seconds":1},"context_window":{"usage_ratio":1.5}}`,
		`{"type":"session.usage.updated","usage":{"seconds":1},"context_window":{"usage_ratio":-0.1}}`,
		`{"type":"session.output_audio.delta","delta":123}`,
		`{"type":"session.input_transcript.delta","delta":"hi"}`,
		`{"type":"session.delegation.created","delegation":{}}`,
		`{"type":"session.delegation.created","delegation":{"id":"d1","response_id":""}}`,
		`{"type":"session.delegation.created","offset_ms":-5,"delegation":{"id":"d1"}}`,
		`{"type":"session.delegation.created","offset_ms":"100","delegation":{"id":"d1"}}`,
		`{"type":"session.delegation.created","delegation":{"id":"d1","target":"other"}}`,
		`{"type":"session.updated"}`,
		`{"type":"session.input_audio.muted","client_event_id":123}`,
		`{"type":"session.instructions.appended","client_event_id":"append-1"}`,
		`{"type":"session.thinking.appended","start_ms":20}`,
		`{"type":"error","error":{"message":"bad","code":42}}`,
		`{"type":"error","error":{"code":"x"}}`,
		`{"type":"error"}`,
	}
	for _, rs := range invalidRaws {
		raw := []byte(rs)
		got := m.ParseServerEvent(raw)
		if got.Type != RealtimeEventError || got.Code != "invalid_server_event" ||
			got.Message != "Invalid OpenAI Live server event." || string(got.Raw) != string(raw) {
			t.Errorf("invalid raw %s -> %#v", rs, got)
		}
	}

	// Interval-specific message.
	for _, rs := range []string{
		`{"type":"session.output_transcript.delta","delta":"hi","start_ms":20,"end_ms":10}`,
		`{"type":"session.input_transcript.delta","delta":"hi","start_ms":20.5,"end_ms":20.4}`,
		`{"type":"session.instructions.appended","start_ms":20,"end_ms":10}`,
	} {
		got := m.ParseServerEvent([]byte(rs))
		if got.Type != RealtimeEventError || got.Code != "invalid_server_event" || got.Message != "Invalid OpenAI Live event time interval." {
			t.Errorf("interval raw %s -> %#v", rs, got)
		}
	}
}

func TestLiveWebSocketConfigAndClientSecret(t *testing.T) {
	m, p := newLiveTestModel(t)
	p.headers.Set("X-Custom-Header", "custom-value")

	for _, intent := range []string{"", "conversation"} {
		cfg, err := m.GetServerWebSocketConfig(intent)
		if err != nil {
			t.Fatalf("GetServerWebSocketConfig(%q): %v", intent, err)
		}
		if cfg.URL != "wss://example.test/v1/live/sessions" {
			t.Errorf("URL = %q", cfg.URL)
		}
		if cfg.Headers.Get("Authorization") != "Bearer test-key" || cfg.Headers.Get("X-Custom-Header") != "custom-value" {
			t.Errorf("Headers = %v", cfg.Headers)
		}
		if cfg.Protocols != nil {
			t.Errorf("Protocols = %v, want nil", cfg.Protocols)
		}
		// Mutating returned headers must not mutate provider headers (Clone).
		cfg.Headers.Set("X-Mutated", "1")
		if p.headers.Get("X-Mutated") != "" {
			t.Error("expected Headers to be cloned")
		}
	}

	for _, intent := range []string{"transcription", "bogus"} {
		_, err := m.GetServerWebSocketConfig(intent)
		ipe := assertErrorType[InvalidPromptError](t, err)
		want := "OpenAI Live session intent '" + intent + "' is not supported."
		if ipe.Message != want {
			t.Errorf("intent error = %q, want %q", ipe.Message, want)
		}
	}

	// http scheme -> ws scheme.
	pHTTP := newOpenAIForTest(&liveTestFetcher{}, "http://localhost:8080/v1/")
	mHTTP := newLiveRealtimeModel(pHTTP, "gpt-live-1")
	cfgHTTP, err := mHTTP.GetServerWebSocketConfig("conversation")
	if err != nil || cfgHTTP.URL != "ws://localhost:8080/v1/live/sessions" {
		t.Errorf("http baseURL WS = %q err=%v", cfgHTTP.URL, err)
	}

	// GetWebSocketConfig also targets /live/sessions with non-auth headers (no query,
	// no subprotocols), stripping server Authorization and ignoring Token/URL.
	gw := m.GetWebSocketConfig(WebSocketConfigInput{Token: "ek_test", URL: "wss://other.example"})
	if gw.URL != "wss://example.test/v1/live/sessions" || gw.Headers.Get("Authorization") != "" || gw.Headers.Get("X-Custom-Header") != "custom-value" {
		t.Errorf("GetWebSocketConfig = %#v", gw)
	}

	_, err = m.DoCreateClientSecret(context.Background(), ClientSecretOptions{})
	ufe := assertErrorType[UnsupportedFunctionalityError](t, err)
	wantSecretMsg := "Short-lived OpenAI credentials for the Live API. Use server WebSocket setup via GetServerWebSocketConfig() with a server-side API key instead."
	if ufe.Functionality != wantSecretMsg {
		t.Errorf("DoCreateClientSecret Functionality = %q", ufe.Functionality)
	}

	if got := m.GetWebRTCConfig(); got.DataChannelLabel != "oai-events" {
		t.Errorf("GetWebRTCConfig = %#v", got)
	}
	if m.Provider() != "openai.live" || m.ModelID() != "gpt-live-1" {
		t.Errorf("Provider/ModelID = %s/%s", m.Provider(), m.ModelID())
	}
}

func TestLiveWebSocketConfigResolverSchemesAndClientSafety(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "")

	t.Run("APIKeyResolver per-call rotation on server config", func(t *testing.T) {
		currentKey := "resolved-1"
		calls := 0
		p := CreateOpenAI(ProviderSettings{
			BaseURL: "https://example.test/v1",
			APIKeyResolver: func(ctx context.Context) (string, error) {
				calls++
				return currentKey, nil
			},
		}).(*openaiProvider)
		m := newLiveRealtimeModel(p, "gpt-live-1")

		cfg1, err := m.GetServerWebSocketConfig("conversation")
		if err != nil {
			t.Fatalf("GetServerWebSocketConfig: %v", err)
		}
		if cfg1.Headers.Get("Authorization") != "Bearer resolved-1" {
			t.Fatalf("cfg1 Authorization = %q", cfg1.Headers.Get("Authorization"))
		}
		if cfg1.URL != "wss://example.test/v1/live/sessions" {
			t.Fatalf("cfg1 URL = %q", cfg1.URL)
		}

		currentKey = "resolved-2"
		cfg2, err := m.GetServerWebSocketConfig("")
		if err != nil {
			t.Fatalf("GetServerWebSocketConfig (2nd): %v", err)
		}
		if cfg2.Headers.Get("Authorization") != "Bearer resolved-2" {
			t.Fatalf("cfg2 Authorization = %q, want rotated key", cfg2.Headers.Get("Authorization"))
		}
		if cfg1.Headers.Get("Authorization") != "Bearer resolved-1" {
			t.Fatalf("cfg1 mutated after second call: %q", cfg1.Headers.Get("Authorization"))
		}
		if calls != 2 {
			t.Fatalf("resolver calls = %d, want 2", calls)
		}

		// Client helper must never leak the resolved server credential either.
		clientCfg := m.GetWebSocketConfig(WebSocketConfigInput{Token: "tok", URL: "wss://evil.example"})
		if clientCfg.Headers.Get("Authorization") != "" {
			t.Fatalf("GetWebSocketConfig leaked resolver Authorization: %v", clientCfg.Headers)
		}
	})

	t.Run("APIKeyResolver error propagated from GetServerWebSocketConfig", func(t *testing.T) {
		boom := errors.New("key service unavailable")
		p := CreateOpenAI(ProviderSettings{
			BaseURL: "https://example.test/v1",
			APIKeyResolver: func(ctx context.Context) (string, error) {
				return "", boom
			},
		}).(*openaiProvider)
		m := newLiveRealtimeModel(p, "gpt-live-1")
		_, err := m.GetServerWebSocketConfig("conversation")
		if !errors.Is(err, boom) {
			t.Fatalf("err = %v, want wrapped %v", err, boom)
		}
	})

	t.Run("ws:// scheme preserved and http:// mapped to ws://", func(t *testing.T) {
		for _, tc := range []struct {
			baseURL string
			want    string
		}{
			{"ws://localhost:8080/v1/", "ws://localhost:8080/v1/live/sessions"},
			{"ws://localhost:8080/v1", "ws://localhost:8080/v1/live/sessions"},
			{"http://localhost:8080/v1/", "ws://localhost:8080/v1/live/sessions"},
			{"wss://example.test/v1/", "wss://example.test/v1/live/sessions"},
			{"https://example.test/v1", "wss://example.test/v1/live/sessions"},
		} {
			p := CreateOpenAI(ProviderSettings{APIKey: "static-key", BaseURL: tc.baseURL}).(*openaiProvider)
			m := newLiveRealtimeModel(p, "gpt-live-1")
			cfg, err := m.GetServerWebSocketConfig("conversation")
			if err != nil {
				t.Fatalf("GetServerWebSocketConfig(%q): %v", tc.baseURL, err)
			}
			if cfg.URL != tc.want {
				t.Errorf("baseURL %q -> URL %q, want %q", tc.baseURL, cfg.URL, tc.want)
			}
			if cfg.Headers.Get("Authorization") != "Bearer static-key" {
				t.Errorf("baseURL %q -> server Authorization %q, want static-key", tc.baseURL, cfg.Headers.Get("Authorization"))
			}
			gw := m.GetWebSocketConfig(WebSocketConfigInput{Token: "ephemeral", URL: "wss://ignored.example"})
			if gw.Headers.Get("Authorization") != "" {
				t.Errorf("baseURL %q -> client Authorization %q, want empty", tc.baseURL, gw.Headers.Get("Authorization"))
			}
		}
	})

	t.Run("GetWebSocketConfig strips Authorization even on fallback", func(t *testing.T) {
		p := CreateOpenAI(ProviderSettings{
			APIKey:  "master-secret",
			BaseURL: "http://[::1", // invalid URL triggers fallback path
			Headers: http.Header{"X-Org-Custom": []string{"keep-me"}},
		}).(*openaiProvider)
		m := newLiveRealtimeModel(p, "gpt-live-1")
		gw := m.GetWebSocketConfig(WebSocketConfigInput{})
		if gw.URL != "wss://api.openai.com/v1/live/sessions" {
			t.Fatalf("fallback URL = %q", gw.URL)
		}
		if gw.Headers.Get("Authorization") != "" {
			t.Fatalf("fallback leaked Authorization: %v", gw.Headers)
		}
		if gw.Headers.Get("X-Org-Custom") != "keep-me" {
			t.Fatalf("fallback dropped non-auth header: %v", gw.Headers)
		}
	})
}

func TestLiveDoCreateWebRTCSession(t *testing.T) {
	f := &liveTestFetcher{respBody: `{"session":{"id":"live_sess_1"},"transport":{"type":"webrtc","sdp":"v=0 answer"}}`}
	p := newOpenAIForTest(f, "https://example.test/v1")
	lm := p.ExperimentalRealtime().LiveRealtimeModel("gpt-live-1.2")

	res, err := lm.DoCreateWebRTCSession(context.Background(), "v=0 offer", &SessionConfig{
		Instructions:    "Speak briefly.",
		ProviderOptions: ProviderOptions{"openai": {"speechEagerness": "low"}},
	})
	if err != nil {
		t.Fatalf("DoCreateWebRTCSession: %v", err)
	}
	if res.SessionID != "live_sess_1" || res.SDP != "v=0 answer" {
		t.Errorf("result = %#v", res)
	}
	if f.calls != 1 || f.lastReq.Method != http.MethodPost || f.lastReq.URL.String() != "https://example.test/v1/live/sessions" {
		t.Fatalf("request = %v %v (calls=%d)", f.lastReq.Method, f.lastReq.URL, f.calls)
	}
	if f.lastReq.Header.Get("Authorization") != "Bearer test-key" {
		t.Errorf("Authorization header = %q", f.lastReq.Header.Get("Authorization"))
	}
	body := decodeRequestBody(t, f.lastBody)
	transport := body["transport"].(map[string]any)
	if transport["type"] != "webrtc" || transport["sdp"] != "v=0 offer" {
		t.Errorf("request transport = %#v", transport)
	}
	sess := body["session"].(map[string]any)
	if sess["model"] != "gpt-live-1.2" || sess["instructions"] != "Speak briefly." || sess["speech_eagerness"] != "low" {
		t.Errorf("request session = %#v", sess)
	}
	audio := sess["audio"].(map[string]any)
	if _, hasFormat := audio["format"]; hasFormat {
		t.Errorf("webrtc session audio should not include format: %#v", audio)
	}

	// nil cfg works.
	f2 := &liveTestFetcher{respBody: `{"session":{"id":"s2"},"transport":{"type":"webrtc","sdp":"a"}}`}
	p2 := newOpenAIForTest(f2, "https://example.test/v1")
	res2, err := p2.ExperimentalRealtime().LiveRealtimeModel("gpt-live-1").DoCreateWebRTCSession(context.Background(), "offer", nil)
	if err != nil || res2.SessionID != "s2" {
		t.Fatalf("nil cfg WebRTC: res=%#v err=%v", res2, err)
	}

	// Empty SDP rejected without network call.
	fBefore := f.calls
	_, err = lm.DoCreateWebRTCSession(context.Background(), "", nil)
	assertErrorType[InvalidPromptError](t, err)
	if f.calls != fBefore {
		t.Error("empty SDP should not trigger HTTP call")
	}

	// Malformed responses return InvalidResponseDataError.
	badBodies := []string{
		`not json`,
		`{}`,
		`{"session":{"id":""},"transport":{"type":"webrtc","sdp":"ok"}}`,
		`{"session":{},"transport":{"type":"webrtc","sdp":"ok"}}`,
		`{"session":{"id":"s"},"transport":{"type":"websocket","sdp":"ok"}}`,
		`{"session":{"id":"s"},"transport":{"type":"webrtc","sdp":""}}`,
		`{"session":{"id":"s"}}`,
	}
	for _, bb := range badBodies {
		fb := &liveTestFetcher{respBody: bb}
		pb := newOpenAIForTest(fb, "https://example.test/v1")
		_, err := pb.ExperimentalRealtime().LiveRealtimeModel("gpt-live-1").DoCreateWebRTCSession(context.Background(), "offer", nil)
		assertErrorType[InvalidResponseDataError](t, err)
	}

	// Non-2xx HTTP error surfaces from executeJSON.
	fe := &liveTestFetcher{status: 400, respBody: `{"error":{"message":"bad sdp","type":"invalid_request_error"}}`}
	pe := newOpenAIForTest(fe, "https://example.test/v1")
	_, err = pe.ExperimentalRealtime().LiveRealtimeModel("gpt-live-1").DoCreateWebRTCSession(context.Background(), "offer", nil)
	if err == nil {
		t.Fatal("expected HTTP 400 error")
	}

	// Provider construction error is propagated.
	pErr := &openaiProvider{err: errors.New("missing api key")}
	_, err = newLiveRealtimeModel(pErr, "gpt-live-1").(*openaiLiveRealtimeModel).DoCreateWebRTCSession(context.Background(), "offer", nil)
	if err == nil || err.Error() != "missing api key" {
		t.Errorf("expected provider error, got %v", err)
	}
}

func TestLiveFactoryRoutingAndGetToken(t *testing.T) {
	p := newOpenAIForTest(&liveTestFetcher{}, "https://example.test/v1")
	for _, id := range []string{"gpt-live-1", "gpt-live-1.1", "gpt-live-1.2"} {
		rm := p.ExperimentalRealtime().RealtimeModel(id)
		if rm.Provider() != "openai.live" || rm.ModelID() != id {
			t.Errorf("RealtimeModel(%q) = provider %q model %q", id, rm.Provider(), rm.ModelID())
		}
		if _, ok := rm.(LiveRealtimeModel); !ok {
			t.Errorf("RealtimeModel(%q) does not implement LiveRealtimeModel", id)
		}
	}
	if rm := p.ExperimentalRealtime().RealtimeModel("gpt-live-1.2-2026-01-01"); rm.Provider() != "openai.realtime" {
		t.Errorf("unlisted snapshot should route to openai.realtime, got %q", rm.Provider())
	}

	if m := p.ExperimentalRealtime().RealtimeModelAPI("custom-model", "live"); m.Provider() != "openai.live" {
		t.Errorf("RealtimeModelAPI live routing failed: %s", m.Provider())
	}
	if m := p.ExperimentalRealtime().RealtimeModelAPI("gpt-live-1", "realtime"); m.Provider() != "openai.realtime" {
		t.Errorf("RealtimeModelAPI realtime routing failed: %s", m.Provider())
	}
	if m := p.ExperimentalRealtime().RealtimeModel("gpt-realtime"); m.Provider() != "openai.realtime" {
		t.Errorf("non-live RealtimeModel routed to %s", m.Provider())
	}
	if m := p.ExperimentalRealtime().LiveRealtimeModel("gpt-live-1.1"); m.Provider() != "openai.live" || m.ModelID() != "gpt-live-1.1" {
		t.Errorf("LiveRealtimeModel returned provider=%s model=%s", m.Provider(), m.ModelID())
	}

	// Factory GetToken remains unaffected.
	tok, err := p.ExperimentalRealtime().GetToken(ClientSecretOptions{})
	if err != nil || tok.Token != "" {
		t.Errorf("GetToken = %#v, err=%v", tok, err)
	}
}
