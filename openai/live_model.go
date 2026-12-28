package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// LiveWebRTCConfig describes the data channel used for OpenAI Live WebRTC sessions.
type LiveWebRTCConfig struct {
	DataChannelLabel string
}

// LiveWebRTCSession is the result of exchanging SDP for a Live WebRTC session.
type LiveWebRTCSession struct {
	SessionID string
	SDP       string
}

// LiveRealtimeModel is the caller-driven interface for OpenAI Live models
// (gpt-live-1, gpt-live-1.1, gpt-live-1.2). It mirrors RealtimeModel's
// caller-driven socket model: the caller owns the WebSocket or WebRTC data
// channel and feeds raw server frames to ParseServerEvent and sends bytes from
// SerializeClientEvent.
type LiveRealtimeModel interface {
	RealtimeModel
	// BuildLiveSessionConfig builds the session object for "websocket" or
	// "webrtc" startup, validating Live options.
	BuildLiveSessionConfig(cfg SessionConfig, transport string) (map[string]any, error)
	// GetWebRTCConfig returns Live WebRTC data-channel settings.
	GetWebRTCConfig() LiveWebRTCConfig
	// CreateLiveServerEventParser returns a parser closure that maps one raw
	// server frame to normalized Live events.
	CreateLiveServerEventParser() func([]byte) []RealtimeServerEvent
	// DoCreateWebRTCSession exchanges SDP with POST /live/sessions.
	DoCreateWebRTCSession(ctx context.Context, sdp string, cfg *SessionConfig) (*LiveWebRTCSession, error)
}

type openaiLiveRealtimeModel struct {
	p       *openaiProvider
	modelID string
}

var (
	_ LiveRealtimeModel = (*openaiLiveRealtimeModel)(nil)
	_ RealtimeModel     = (*openaiLiveRealtimeModel)(nil)
)

func newLiveRealtimeModel(p *openaiProvider, modelID string) LiveRealtimeModel {
	return &openaiLiveRealtimeModel{p: p, modelID: modelID}
}

func (m *openaiLiveRealtimeModel) ModelID() string  { return m.modelID }
func (m *openaiLiveRealtimeModel) Provider() string { return "openai.live" }

func (m *openaiLiveRealtimeModel) DoCreateClientSecret(ctx context.Context, opts ClientSecretOptions) (*ClientSecretResult, error) {
	return nil, UnsupportedFunctionalityError{Functionality: "Short-lived OpenAI credentials for the Live API. Use server WebSocket setup via GetServerWebSocketConfig() with a server-side API key instead."}
}

func (m *openaiLiveRealtimeModel) liveWebSocketConfig() (WebSocketConfig, error) {
	u, err := url.Parse(m.p.baseURL)
	if err != nil {
		return WebSocketConfig{}, err
	}
	scheme := "wss"
	if u.Scheme == "http" || u.Scheme == "ws" {
		scheme = "ws"
	}
	u.Scheme = scheme
	u.Path = strings.TrimRight(u.Path, "/") + "/live/sessions"
	u.RawPath = ""
	u.RawQuery = ""
	u.Fragment = ""
	headers, err := m.p.headersForCallCtx(context.Background(), nil)
	if err != nil {
		return WebSocketConfig{}, err
	}
	if headers == nil {
		headers = http.Header{}
	}
	return WebSocketConfig{
		URL:       u.String(),
		Headers:   headers,
		Protocols: nil,
	}, nil
}

// GetWebSocketConfig returns client-side WebSocket connection settings targeting
// /live/sessions. OpenAI Live does not support ephemeral client tokens: opts.Token
// and opts.URL are unsupported and ignored, and server Authorization credentials
// are stripped from Headers so master keys are not exposed to clients. Use
// GetServerWebSocketConfig as the authenticated server entry point.
func (m *openaiLiveRealtimeModel) GetWebSocketConfig(opts WebSocketConfigInput) WebSocketConfig {
	cfg, err := m.liveWebSocketConfig()
	if err != nil {
		cfg = WebSocketConfig{
			URL:     "wss://api.openai.com/v1/live/sessions",
			Headers: m.p.headers.Clone(),
		}
	}
	if cfg.Headers != nil {
		cfg.Headers.Del("Authorization")
	}
	return cfg
}

// GetServerWebSocketConfig is the authenticated server entry point for opening
// Live WebSocket sessions. It resolves headers per call (including APIKeyResolver)
// and includes the server's Authorization credentials.
func (m *openaiLiveRealtimeModel) GetServerWebSocketConfig(intent string) (WebSocketConfig, error) {
	if intent != "" && intent != "conversation" {
		return WebSocketConfig{}, InvalidPromptError{Message: fmt.Sprintf("OpenAI Live session intent '%s' is not supported.", intent)}
	}
	return m.liveWebSocketConfig()
}

func (m *openaiLiveRealtimeModel) GetWebRTCConfig() LiveWebRTCConfig {
	return LiveWebRTCConfig{DataChannelLabel: "oai-events"}
}

func (m *openaiLiveRealtimeModel) DoCreateWebRTCSession(ctx context.Context, sdp string, cfg *SessionConfig) (*LiveWebRTCSession, error) {
	if m.p.err != nil {
		return nil, m.p.err
	}
	if sdp == "" {
		return nil, InvalidPromptError{Message: "sdp must be a non-empty string"}
	}
	sessionCfg := SessionConfig{}
	if cfg != nil {
		sessionCfg = *cfg
	}
	session, err := m.BuildLiveSessionConfig(sessionCfg, "webrtc")
	if err != nil {
		return nil, err
	}
	encoded, err := jsonMarshal(map[string]any{
		"session": session,
		"transport": map[string]any{
			"type": "webrtc",
			"sdp":  sdp,
		},
	})
	if err != nil {
		return nil, err
	}
	resp, err := m.p.executeJSON(ctx, "/live/sessions", encoded, nil)
	if err != nil {
		return nil, err
	}
	var body map[string]any
	if err := json.Unmarshal(resp.Body, &body); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse Live WebRTC session response: " + err.Error(), Data: string(resp.Body)}
	}
	sessionObj, _ := body["session"].(map[string]any)
	transportObj, _ := body["transport"].(map[string]any)
	id, _ := sessionObj["id"].(string)
	transportType, _ := transportObj["type"].(string)
	respSDP, _ := transportObj["sdp"].(string)
	if id == "" || transportType != "webrtc" || respSDP == "" {
		return nil, InvalidResponseDataError{Message: "invalid Live WebRTC session response", Data: string(resp.Body)}
	}
	return &LiveWebRTCSession{SessionID: id, SDP: respSDP}, nil
}

func liveInvalidOption(format string, args ...any) error {
	return InvalidPromptError{Message: fmt.Sprintf(format, args...)}
}

func liveMapSlice(v any) ([]map[string]any, bool) {
	switch s := v.(type) {
	case []map[string]any:
		out := make([]map[string]any, 0, len(s))
		for _, item := range s {
			if item == nil {
				return nil, false
			}
			out = append(out, item)
		}
		return out, true
	case []any:
		out := make([]map[string]any, 0, len(s))
		for _, item := range s {
			m, ok := item.(map[string]any)
			if !ok || m == nil {
				return nil, false
			}
			out = append(out, m)
		}
		return out, true
	default:
		return nil, false
	}
}

func liveStringSlice(v any) ([]string, bool) {
	switch s := v.(type) {
	case []string:
		out := make([]string, 0, len(s))
		out = append(out, s...)
		return out, true
	case []any:
		out := make([]string, 0, len(s))
		for _, item := range s {
			str, ok := item.(string)
			if !ok {
				return nil, false
			}
			out = append(out, str)
		}
		return out, true
	default:
		return nil, false
	}
}

func hasOnlyKeys(m map[string]any, allowed ...string) bool {
	for k := range m {
		found := false
		for _, a := range allowed {
			if k == a {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func validateLiveClientOption(v any) (map[string]any, error) {
	clientMap, ok := v.(map[string]any)
	if !ok || clientMap == nil || !hasOnlyKeys(clientMap, "dataChannel") {
		return nil, liveInvalidOption("Invalid providerOptions.openai.client: expected strict object with dataChannel.")
	}
	dcRaw, hasDC := clientMap["dataChannel"]
	dc, ok := dcRaw.(map[string]any)
	if !hasDC || !ok || dc == nil || !hasOnlyKeys(dc, "allowedClientEvents", "allowedServerEvents") {
		return nil, liveInvalidOption("Invalid providerOptions.openai.client.dataChannel.")
	}
	dataChannel := map[string]any{}
	if ace, exists := dc["allowedClientEvents"]; exists && ace != nil {
		if s, isStr := ace.(string); isStr {
			if s != "all" {
				return nil, liveInvalidOption("Invalid allowedClientEvents: must be 'all' or an array of strings.")
			}
			dataChannel["allowed_client_events"] = "all"
		} else if list, isList := liveStringSlice(ace); isList {
			dataChannel["allowed_client_events"] = list
		} else {
			return nil, liveInvalidOption("Invalid allowedClientEvents: must be 'all' or an array of strings.")
		}
	}
	if ase, exists := dc["allowedServerEvents"]; exists && ase != nil {
		if s, isStr := ase.(string); isStr {
			if s != "all" {
				return nil, liveInvalidOption("Invalid allowedServerEvents: must be 'all' or an array of selectors.")
			}
			dataChannel["allowed_server_events"] = "all"
		} else if selectors, isList := liveMapSlice(ase); isList {
			mapped := make([]map[string]any, 0, len(selectors))
			for _, sel := range selectors {
				if !hasOnlyKeys(sel, "type", "responseEvent") {
					return nil, liveInvalidOption("Invalid server event selector: unknown keys.")
				}
				typ, isStr := sel["type"].(string)
				if !isStr {
					return nil, liveInvalidOption("Invalid server event selector: type must be a string.")
				}
				item := map[string]any{"type": typ}
				var respEv string
				hasRespEv := false
				if rev, exists := sel["responseEvent"]; exists && rev != nil {
					var okStr bool
					respEv, okStr = rev.(string)
					if !okStr {
						return nil, liveInvalidOption("Invalid server event selector: responseEvent must be a string.")
					}
					hasRespEv = true
					item["response_event"] = respEv
				}
				if (typ == "response.event") != hasRespEv {
					return nil, liveInvalidOption("responseEvent is required for response.event and forbidden for other event types.")
				}
				mapped = append(mapped, item)
			}
			dataChannel["allowed_server_events"] = mapped
		} else {
			return nil, liveInvalidOption("Invalid allowedServerEvents: must be 'all' or an array of selectors.")
		}
	}
	return map[string]any{"data_channel": dataChannel}, nil
}

func validateLiveDelegation(v any) (any, error) {
	if v == nil {
		return nil, nil
	}
	m, ok := v.(map[string]any)
	if !ok || m == nil || !hasOnlyKeys(m, "type") {
		return nil, liveInvalidOption("Invalid providerOptions.openai.delegation: expected null or {type: 'client'}.")
	}
	if typ, _ := m["type"].(string); typ != "client" {
		return nil, liveInvalidOption("Invalid providerOptions.openai.delegation: type must be 'client'.")
	}
	return map[string]any{"type": "client"}, nil
}

func validateLiveInput(v any) ([]map[string]any, error) {
	messages, ok := liveMapSlice(v)
	if !ok || len(messages) > 128 {
		return nil, liveInvalidOption("Invalid providerOptions.openai.input: expected an array of at most 128 message objects.")
	}
	for _, msg := range messages {
		if !hasOnlyKeys(msg, "type", "role", "content") || len(msg) != 3 {
			return nil, liveInvalidOption("Invalid providerOptions.openai.input message: expected strict {type, role, content}.")
		}
		if typ, _ := msg["type"].(string); typ != "message" {
			return nil, liveInvalidOption("Invalid providerOptions.openai.input message type: must be 'message'.")
		}
		role, _ := msg["role"].(string)
		content, ok := liveMapSlice(msg["content"])
		if !ok || len(content) != 1 {
			return nil, liveInvalidOption("Invalid providerOptions.openai.input content: expected a single-element content tuple.")
		}
		part := content[0]
		if len(part) != 2 || !hasOnlyKeys(part, "type", "text") {
			return nil, liveInvalidOption("Invalid providerOptions.openai.input content part.")
		}
		partType, _ := part["type"].(string)
		if _, ok := part["text"].(string); !ok {
			return nil, liveInvalidOption("Invalid providerOptions.openai.input content text: must be a string.")
		}
		switch role {
		case "developer", "user":
			if partType != "input_text" {
				return nil, liveInvalidOption("Invalid input_text content part for role %q.", role)
			}
		case "assistant":
			if partType != "text" && partType != "output_text" {
				return nil, liveInvalidOption("Invalid text content part for assistant role.")
			}
		default:
			return nil, liveInvalidOption("Invalid providerOptions.openai.input role: %q.", role)
		}
	}
	return messages, nil
}

func validateLiveVoiceOption(v any) (map[string]any, error) {
	m, ok := v.(map[string]any)
	if !ok || m == nil || len(m) != 1 || !hasOnlyKeys(m, "id") {
		return nil, liveInvalidOption("Invalid providerOptions.openai.voice: expected {id: string}.")
	}
	id, ok := m["id"].(string)
	if !ok || id == "" {
		return nil, liveInvalidOption("Invalid providerOptions.openai.voice.id: must be a non-empty string.")
	}
	return map[string]any{"id": id}, nil
}

func liveWireAudioFormat(f *AudioFormat) (map[string]any, error) {
	if f == nil {
		return nil, nil
	}
	if f.Rate == nil {
		return nil, liveInvalidOption("Invalid audio format: rate is required.")
	}
	rate := *f.Rate
	switch f.Type {
	case "audio/pcm":
		if rate == 16000 || rate == 24000 {
			return map[string]any{"type": f.Type, "rate": rate}, nil
		}
	case "audio/pcma", "audio/pcmu":
		if rate == 8000 {
			return map[string]any{"type": f.Type, "rate": rate}, nil
		}
	}
	return nil, liveInvalidOption("Invalid audio format: type %q rate %d is not supported by OpenAI Live.", f.Type, rate)
}

// BuildLiveSessionConfig builds the session object for "websocket" (default
// when transport is "") or "webrtc" startup, validating Live options.
// Note: Go's SessionConfig.Instructions is a plain string, so an empty string is
// treated as unset (omitted), matching the other optional string fields here.
func (m *openaiLiveRealtimeModel) BuildLiveSessionConfig(cfg SessionConfig, transport string) (map[string]any, error) {
	if transport == "" {
		transport = "websocket"
	}
	if transport != "websocket" && transport != "webrtc" {
		return nil, liveInvalidOption("OpenAI Live transport must be 'websocket' or 'webrtc', got %q.", transport)
	}

	if len(cfg.OutputModalities) > 0 {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session setting: outputModalities"}
	}
	if cfg.InputAudioTranscription != nil {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session setting: inputAudioTranscription"}
	}
	if cfg.OutputAudioTranscription != nil {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session setting: outputAudioTranscription"}
	}
	if cfg.TurnDetection != nil {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session setting: turnDetection"}
	}
	if len(cfg.Tools) > 0 {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session setting: tools"}
	}

	var openaiOpts map[string]any
	if cfg.ProviderOptions != nil {
		openaiOpts = cfg.ProviderOptions["openai"]
	}

	// Mirror upstream's pre-schema Responses delegation rejection (non-strict
	// shape check so extra fields still surface as UnsupportedFunctionalityError).
	if delegationRaw, exists := openaiOpts["delegation"]; exists && delegationRaw != nil {
		if dm, isMap := delegationRaw.(map[string]any); isMap {
			if typ, _ := dm["type"].(string); typ == "responses" {
				return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live Responses delegation; only client delegation is supported"}
			}
		}
	}

	if !hasOnlyKeys(openaiOpts, "client", "delegation", "input", "speechEagerness", "store", "voice") {
		for k := range openaiOpts {
			if k != "client" && k != "delegation" && k != "input" && k != "speechEagerness" && k != "store" && k != "voice" {
				return nil, liveInvalidOption("Unrecognized key %q in providerOptions.openai for OpenAI Live.", k)
			}
		}
	}

	var delegationWire any
	delegationPresent := false
	if raw, exists := openaiOpts["delegation"]; exists {
		var err error
		delegationWire, err = validateLiveDelegation(raw)
		if err != nil {
			return nil, err
		}
		delegationPresent = true
	}

	var clientWire map[string]any
	if raw, exists := openaiOpts["client"]; exists && raw != nil {
		var err error
		clientWire, err = validateLiveClientOption(raw)
		if err != nil {
			return nil, err
		}
	}

	var inputWire []map[string]any
	inputPresent := false
	if raw, exists := openaiOpts["input"]; exists && raw != nil {
		var err error
		inputWire, err = validateLiveInput(raw)
		if err != nil {
			return nil, err
		}
		inputPresent = true
	}

	var speechEagerness string
	hasSpeechEagerness := false
	if raw, exists := openaiOpts["speechEagerness"]; exists && raw != nil {
		s, ok := raw.(string)
		if !ok || (s != "low" && s != "medium" && s != "high") {
			return nil, liveInvalidOption("Invalid providerOptions.openai.speechEagerness: must be 'low', 'medium', or 'high'.")
		}
		speechEagerness = s
		hasSpeechEagerness = true
	}

	var store bool
	hasStore := false
	if raw, exists := openaiOpts["store"]; exists && raw != nil {
		b, ok := raw.(bool)
		if !ok {
			return nil, liveInvalidOption("Invalid providerOptions.openai.store: must be a boolean.")
		}
		store = b
		hasStore = true
	}

	var voiceOption map[string]any
	if raw, exists := openaiOpts["voice"]; exists && raw != nil {
		var err error
		voiceOption, err = validateLiveVoiceOption(raw)
		if err != nil {
			return nil, err
		}
	}

	if clientWire != nil && transport != "webrtc" {
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live client permissions outside WebRTC startup"}
	}
	if voiceOption != nil && cfg.Voice != "" {
		return nil, liveInvalidOption("Choose either voice or providerOptions.openai.voice.")
	}
	if transport == "webrtc" && (cfg.InputAudioFormat != nil || cfg.OutputAudioFormat != nil) {
		return nil, UnsupportedFunctionalityError{Functionality: "Fixed audio formats for OpenAI Live WebRTC; audio is negotiated through SDP"}
	}

	inputFormat, err := liveWireAudioFormat(cfg.InputAudioFormat)
	if err != nil {
		return nil, err
	}
	outputFormat, err := liveWireAudioFormat(cfg.OutputAudioFormat)
	if err != nil {
		return nil, err
	}
	if inputFormat != nil && outputFormat != nil &&
		(inputFormat["type"] != outputFormat["type"] || inputFormat["rate"] != outputFormat["rate"]) {
		return nil, liveInvalidOption("OpenAI Live requires the same input and output audio format.")
	}

	var voiceVal any = "marin"
	if cfg.Voice != "" {
		voiceVal = cfg.Voice
	}
	if voiceOption != nil {
		voiceVal = voiceOption
	}

	audio := map[string]any{
		"output": map[string]any{"voice": voiceVal},
	}
	if transport == "websocket" {
		format := inputFormat
		if format == nil {
			format = outputFormat
		}
		if format == nil {
			format = map[string]any{"type": "audio/pcm", "rate": 24000}
		}
		audio["format"] = format
	}

	session := map[string]any{
		"model": m.modelID,
		"audio": audio,
	}
	if cfg.Instructions != "" {
		session["instructions"] = cfg.Instructions
	}
	if delegationPresent {
		session["delegation"] = delegationWire
	}
	if clientWire != nil {
		session["client"] = clientWire
	}
	if inputPresent {
		session["input"] = inputWire
	}
	if hasSpeechEagerness {
		session["speech_eagerness"] = speechEagerness
	}
	if hasStore {
		session["store"] = store
	}
	return session, nil
}

// BuildSessionConfig builds the WebSocket Live session config. Because
// RealtimeModel.BuildSessionConfig has no error return, invalid configurations
// return nil; use BuildLiveSessionConfig to surface validation errors.
func (m *openaiLiveRealtimeModel) BuildSessionConfig(cfg SessionConfig) map[string]any {
	session, err := m.BuildLiveSessionConfig(cfg, "websocket")
	if err != nil {
		return nil
	}
	return session
}

func (m *openaiLiveRealtimeModel) SerializeClientEvent(event RealtimeClientEvent) ([]byte, error) {
	withEventID := func(payload map[string]any) ([]byte, error) {
		if event.EventID != "" {
			payload["event_id"] = event.EventID
		}
		return jsonMarshal(payload)
	}

	switch event.Type {
	case RealtimeClientSessionStart:
		cfg := SessionConfig{}
		if event.Session != nil {
			cfg = *event.Session
		}
		session, err := m.BuildLiveSessionConfig(cfg, "websocket")
		if err != nil {
			return nil, err
		}
		return withEventID(map[string]any{
			"type":    "session.start",
			"session": session,
		})
	case RealtimeClientSessionUpdate:
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI Live session-update; startup settings are immutable; use context-append or input-audio-mute/input-audio-unmute"}
	case RealtimeClientSessionClose:
		return withEventID(map[string]any{"type": "session.close"})
	case RealtimeClientInputAudioAppend:
		return withEventID(map[string]any{
			"type":  "session.input_audio.append",
			"audio": event.Audio,
		})
	case RealtimeClientInputAudioMute:
		return withEventID(map[string]any{"type": "session.input_audio.mute"})
	case RealtimeClientInputAudioUnmute:
		return withEventID(map[string]any{"type": "session.input_audio.unmute"})
	case RealtimeClientContextAppend:
		var delegationID any
		if event.DelegationID != nil {
			if *event.DelegationID == "" {
				return nil, liveInvalidOption("context-append delegationId must be a non-empty string or null.")
			}
			delegationID = *event.DelegationID
		}
		var openaiOpts map[string]any
		if event.ProviderOptions != nil {
			openaiOpts = event.ProviderOptions["openai"]
		}
		if !hasOnlyKeys(openaiOpts, "channel") {
			return nil, liveInvalidOption("Unrecognized key in providerOptions.openai for context-append; only 'channel' is allowed.")
		}
		channel := "thinking"
		if raw, exists := openaiOpts["channel"]; exists && raw != nil {
			s, ok := raw.(string)
			if !ok || (s != "instructions" && s != "thinking" && s != "commentary") {
				return nil, liveInvalidOption("Invalid context-append channel: must be 'instructions', 'thinking', or 'commentary'.")
			}
			channel = s
		}
		return withEventID(map[string]any{
			"type":          "session." + channel + ".append",
			"content":       event.Content,
			"delegation_id": delegationID,
		})
	default:
		return nil, UnsupportedFunctionalityError{Functionality: fmt.Sprintf("OpenAI Live command: %s; use continuous audio and context-append instead of voice-turn commands", event.Type)}
	}
}

var liveKnownServerTypes = map[string]bool{
	"session.started":                 true,
	"session.closed":                  true,
	"session.usage.updated":           true,
	"session.output_audio.delta":      true,
	"session.input_transcript.delta":  true,
	"session.output_transcript.delta": true,
	"session.delegation.created":      true,
	"session.updated":                 true,
	"session.input_audio.muted":       true,
	"session.input_audio.unmuted":     true,
	"session.instructions.appended":   true,
	"session.thinking.appended":       true,
	"session.commentary.appended":     true,
	"error":                           true,
}

func liveInvalidServerEvent(raw []byte, message string) RealtimeServerEvent {
	return RealtimeServerEvent{
		Type:    RealtimeEventError,
		Code:    "invalid_server_event",
		Message: message,
		Raw:     raw,
	}
}

func liveNonNegativeNumber(m map[string]any, key string) (float64, bool) {
	v, exists := m[key]
	if !exists {
		return 0, false
	}
	n, ok := v.(float64)
	if !ok || n < 0 {
		return 0, false
	}
	return n, true
}

func liveRequiredString(m map[string]any, key string) (string, bool) {
	v, exists := m[key]
	if !exists {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// liveNullishString validates a z.string().nullish() field, returning the
// string (or ""), whether a non-null value was present, and validity.
func liveNullishString(m map[string]any, key string) (string, bool, bool) {
	v, exists := m[key]
	if !exists || v == nil {
		return "", false, true
	}
	s, ok := v.(string)
	return s, ok, ok
}

func liveSessionID(obj map[string]any, key string) (string, bool) {
	raw, exists := obj[key]
	if !exists {
		return "", false
	}
	s, ok := raw.(map[string]any)
	if !ok || s == nil {
		return "", false
	}
	id, ok := s["id"].(string)
	if !ok || id == "" {
		return "", false
	}
	return id, true
}

func liveUsageSeconds(obj map[string]any) (float64, bool) {
	raw, exists := obj["usage"]
	if !exists {
		return 0, false
	}
	u, ok := raw.(map[string]any)
	if !ok || u == nil {
		return 0, false
	}
	return liveNonNegativeNumber(u, "seconds")
}

func (m *openaiLiveRealtimeModel) ParseServerEvent(raw []byte) RealtimeServerEvent {
	var envelope map[string]any
	if err := json.Unmarshal(raw, &envelope); err != nil || envelope == nil {
		return liveInvalidServerEvent(raw, "Invalid OpenAI Live server event.")
	}
	typ, ok := envelope["type"].(string)
	if !ok {
		return liveInvalidServerEvent(raw, "Invalid OpenAI Live server event.")
	}
	if !liveKnownServerTypes[typ] {
		return RealtimeServerEvent{
			Type:    RealtimeEventCustom,
			RawType: typ,
			Raw:     raw,
		}
	}

	invalid := func() RealtimeServerEvent {
		return liveInvalidServerEvent(raw, "Invalid OpenAI Live server event.")
	}

	switch typ {
	case "session.started":
		id, ok := liveSessionID(envelope, "session")
		if !ok {
			return invalid()
		}
		delegationMode := "client"
		sessionObj := envelope["session"].(map[string]any)
		if dRaw, exists := sessionObj["delegation"]; exists && dRaw != nil {
			dm, isMap := dRaw.(map[string]any)
			if !isMap || dm == nil {
				return invalid()
			}
			dType, isStr := dm["type"].(string)
			if !isStr || (dType != "client" && dType != "responses") {
				return invalid()
			}
			if dType == "responses" {
				delegationMode = "provider"
			}
		}
		return RealtimeServerEvent{
			Type:           RealtimeEventSessionStarted,
			SessionID:      id,
			DelegationMode: delegationMode,
			Raw:            raw,
		}

	case "session.closed":
		sessionID := ""
		if sRaw, exists := envelope["session"]; exists && sRaw != nil {
			s, isMap := sRaw.(map[string]any)
			if !isMap || s == nil {
				return invalid()
			}
			id, ok := s["id"].(string)
			if !ok || id == "" {
				return invalid()
			}
			sessionID = id
		}
		secs, ok := liveUsageSeconds(envelope)
		if !ok {
			return invalid()
		}
		reason, ok := liveRequiredString(envelope, "reason")
		if !ok {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:      RealtimeEventSessionClosed,
			SessionID: sessionID,
			Reason:    reason,
			Usage:     &RealtimeUsage{Seconds: &secs},
			Raw:       raw,
		}

	case "session.usage.updated":
		secs, ok := liveUsageSeconds(envelope)
		if !ok {
			return invalid()
		}
		var ratioPtr *float64
		if cwRaw, exists := envelope["context_window"]; exists && cwRaw != nil {
			cw, isMap := cwRaw.(map[string]any)
			if !isMap || cw == nil {
				return invalid()
			}
			ratioRaw, exists := cw["usage_ratio"]
			if !exists {
				return invalid()
			}
			ratio, isNum := ratioRaw.(float64)
			if !isNum || ratio < 0 || ratio > 1 {
				return invalid()
			}
			ratioPtr = &ratio
		}
		return RealtimeServerEvent{
			Type:                    RealtimeEventSessionUsage,
			Usage:                   &RealtimeUsage{Seconds: &secs},
			ContextWindowUsageRatio: ratioPtr,
			Raw:                     raw,
		}

	case "session.output_audio.delta":
		delta, ok := liveRequiredString(envelope, "delta")
		if !ok {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:  RealtimeEventAudioChunk,
			Delta: delta,
			Raw:   raw,
		}

	case "session.input_transcript.delta", "session.output_transcript.delta":
		delta, ok := liveRequiredString(envelope, "delta")
		if !ok {
			return invalid()
		}
		startMs, ok1 := liveNonNegativeNumber(envelope, "start_ms")
		endMs, ok2 := liveNonNegativeNumber(envelope, "end_ms")
		if !ok1 || !ok2 {
			return invalid()
		}
		if endMs < startMs {
			return liveInvalidServerEvent(raw, "Invalid OpenAI Live event time interval.")
		}
		speaker := "user"
		if typ == "session.output_transcript.delta" {
			speaker = "assistant"
		}
		return RealtimeServerEvent{
			Type:    RealtimeEventTranscriptFragment,
			Speaker: speaker,
			Delta:   delta,
			StartMs: &startMs,
			EndMs:   &endMs,
			Raw:     raw,
		}

	case "session.delegation.created":
		dRaw, exists := envelope["delegation"]
		if !exists {
			return invalid()
		}
		dm, isMap := dRaw.(map[string]any)
		if !isMap || dm == nil {
			return invalid()
		}
		id, ok := dm["id"].(string)
		if !ok || id == "" {
			return invalid()
		}
		target := ""
		if t, present, valid := liveNullishString(dm, "target"); !valid {
			return invalid()
		} else if present {
			switch t {
			case "client":
				target = "client"
			case "responses":
				target = "provider"
			default:
				return invalid()
			}
		}
		var offsetPtr *float64
		if oRaw, exists := envelope["offset_ms"]; exists && oRaw != nil {
			offset, isNum := oRaw.(float64)
			if !isNum || offset < 0 {
				return invalid()
			}
			offsetPtr = &offset
		}
		respID, respPresent, valid := liveNullishString(dm, "response_id")
		if !valid || (respPresent && respID == "") {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:         RealtimeEventDelegationCreated,
			DelegationID: id,
			Target:       target,
			OffsetMs:     offsetPtr,
			ResponseID:   respID,
			Raw:          raw,
		}

	case "session.updated":
		if _, ok := liveSessionID(envelope, "session"); !ok {
			return invalid()
		}
		clientEventID, _, valid := liveNullishString(envelope, "client_event_id")
		if !valid {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:          RealtimeEventCommandAcknowledged,
			Command:       "session.update",
			ClientEventID: clientEventID,
			Raw:           raw,
		}

	case "session.input_audio.muted", "session.input_audio.unmuted":
		clientEventID, _, valid := liveNullishString(envelope, "client_event_id")
		if !valid {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:          RealtimeEventCommandAcknowledged,
			Command:       strings.TrimSuffix(typ, "d"),
			ClientEventID: clientEventID,
			Raw:           raw,
		}

	case "session.instructions.appended", "session.thinking.appended", "session.commentary.appended":
		clientEventID, _, valid := liveNullishString(envelope, "client_event_id")
		if !valid {
			return invalid()
		}
		startMs, ok1 := liveNonNegativeNumber(envelope, "start_ms")
		endMs, ok2 := liveNonNegativeNumber(envelope, "end_ms")
		if !ok1 || !ok2 {
			return invalid()
		}
		if endMs < startMs {
			return liveInvalidServerEvent(raw, "Invalid OpenAI Live event time interval.")
		}
		return RealtimeServerEvent{
			Type:          RealtimeEventCommandAcknowledged,
			Command:       strings.TrimSuffix(typ, "ed"),
			ClientEventID: clientEventID,
			Raw:           raw,
		}

	case "error":
		errRaw, exists := envelope["error"]
		if !exists {
			return invalid()
		}
		errObj, isMap := errRaw.(map[string]any)
		if !isMap || errObj == nil {
			return invalid()
		}
		msg, ok := liveRequiredString(errObj, "message")
		if !ok {
			return invalid()
		}
		code, _, valid := liveNullishString(errObj, "code")
		if !valid {
			return invalid()
		}
		clientEventID, _, valid := liveNullishString(errObj, "client_event_id")
		if !valid {
			return invalid()
		}
		return RealtimeServerEvent{
			Type:          RealtimeEventError,
			Message:       msg,
			Code:          code,
			ClientEventID: clientEventID,
			Raw:           raw,
		}
	}

	return invalid()
}

// CreateLiveServerEventParser returns a fresh pure parser closure that parses a
// raw WebSocket frame into normalized Live server events (mirrors upstream
// createServerEventParser).
func (m *openaiLiveRealtimeModel) CreateLiveServerEventParser() func([]byte) []RealtimeServerEvent {
	return func(raw []byte) []RealtimeServerEvent {
		return []RealtimeServerEvent{m.ParseServerEvent(raw)}
	}
}
