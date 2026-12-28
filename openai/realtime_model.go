package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// openaiRealtimeFactory implements ExperimentalRealtimeFactory.
type openaiRealtimeFactory struct {
	provider *openaiProvider
}

// isKnownLiveModelID reports whether modelID is an exact OpenAI Live catalog
// model ID (gpt-live-1, gpt-live-1.1, gpt-live-1.2), matching upstream's
// realtimeModelEntries lookup. Other IDs route to the Realtime API unless
// RealtimeModelAPI(modelID, "live") is used explicitly.
func isKnownLiveModelID(modelID string) bool {
	switch modelID {
	case "gpt-live-1", "gpt-live-1.1", "gpt-live-1.2":
		return true
	default:
		return false
	}
}

func (f *openaiRealtimeFactory) RealtimeModel(modelID string) RealtimeModel {
	return f.RealtimeModelAPI(modelID, "")
}

func (f *openaiRealtimeFactory) RealtimeModelAPI(modelID, api string) RealtimeModel {
	switch api {
	case "live":
		return newLiveRealtimeModel(f.provider, modelID)
	case "realtime":
		return &openaiRealtimeModel{provider: f.provider, modelID: modelID}
	}
	if isKnownLiveModelID(modelID) {
		return newLiveRealtimeModel(f.provider, modelID)
	}
	return &openaiRealtimeModel{provider: f.provider, modelID: modelID}
}

func (f *openaiRealtimeFactory) LiveRealtimeModel(modelID string) LiveRealtimeModel {
	return newLiveRealtimeModel(f.provider, modelID)
}

// GetToken fetches an ephemeral client secret.
func (f *openaiRealtimeFactory) GetToken(opts ClientSecretOptions) (ClientSecretResult, error) {
	return ClientSecretResult{}, nil
}

// openaiRealtimeModel implements RealtimeModel.
type openaiRealtimeModel struct {
	provider *openaiProvider
	modelID  string
}

func (m *openaiRealtimeModel) ModelID() string  { return m.modelID }
func (m *openaiRealtimeModel) Provider() string { return "openai.realtime" }

func (m *openaiRealtimeModel) DoCreateClientSecret(ctx context.Context, opts ClientSecretOptions) (*ClientSecretResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	body := map[string]any{}
	if opts.SessionConfig != nil {
		body["session"] = m.BuildSessionConfig(*opts.SessionConfig)
	} else {
		body["session"] = map[string]any{
			"type":  "realtime",
			"model": m.modelID,
		}
	}
	if opts.ExpiresAfterSeconds != nil {
		body["expires_after"] = map[string]any{
			"anchor":  "created_at",
			"seconds": *opts.ExpiresAfterSeconds,
		}
	}
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointRealtimeClientSec, encoded, nil)
	if err != nil {
		return nil, err
	}
	var raw struct {
		Value     string `json:"value"`
		ExpiresAt *int64 `json:"expires_at"`
	}
	if err := json.Unmarshal(resp.Body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse: " + err.Error()}
	}
	u, _ := url.Parse(m.provider.baseURL)
	host := ""
	if u != nil {
		host = u.Host
	}
	wsURL := fmt.Sprintf("wss://%s/v1/realtime?model=%s", host, url.QueryEscape(m.modelID))
	return &ClientSecretResult{
		Token:     raw.Value,
		URL:       wsURL,
		ExpiresAt: raw.ExpiresAt,
	}, nil
}

func (m *openaiRealtimeModel) GetWebSocketConfig(opts WebSocketConfigInput) WebSocketConfig {
	host := ""
	if u, err := url.Parse(m.provider.baseURL); err == nil {
		host = u.Host
	}
	if host == "" {
		host = "api.openai.com"
	}
	urlStr := opts.URL
	if urlStr == "" {
		urlStr = fmt.Sprintf("wss://%s/v1/realtime?model=%s", host, url.QueryEscape(m.modelID))
	}
	return WebSocketConfig{
		URL: urlStr,
		Protocols: []string{
			"realtime",
			"openai-insecure-api-key." + opts.Token,
		},
	}
}

func (m *openaiRealtimeModel) ParseServerEvent(raw []byte) RealtimeServerEvent {
	var envelope struct {
		Type           string `json:"type"`
		SessionID      string `json:"session_id"`
		ItemID         string `json:"item_id"`
		PreviousItemID string `json:"previous_item_id"`
		Session        *struct {
			ID string `json:"id"`
		} `json:"session"`
		Item       json.RawMessage `json:"item"`
		Transcript string          `json:"transcript"`
		ResponseID string          `json:"response_id"`
		Status     string          `json:"status"`
		CallID     string          `json:"call_id"`
		Delta      string          `json:"delta"`
		Name       string          `json:"name"`
		Arguments  string          `json:"arguments"`
		Text       string          `json:"text"`
		Response   *struct {
			ID     string         `json:"id"`
			Status string         `json:"status"`
			Usage  map[string]any `json:"usage"`
		} `json:"response"`
		Usage map[string]any `json:"usage"`
		Error *struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return RealtimeServerEvent{
			Type:    RealtimeEventCustom,
			RawType: "",
			Raw:     raw,
		}
	}
	ev := RealtimeServerEvent{
		SessionID:      envelope.SessionID,
		ItemID:         envelope.ItemID,
		PreviousItemID: envelope.PreviousItemID,
		Item:           envelope.Item,
		Transcript:     envelope.Transcript,
		ResponseID:     envelope.ResponseID,
		Status:         envelope.Status,
		CallID:         envelope.CallID,
		Delta:          envelope.Delta,
		Name:           envelope.Name,
		Arguments:      envelope.Arguments,
		Text:           envelope.Text,
	}
	if envelope.Session != nil && envelope.Session.ID != "" {
		ev.SessionID = envelope.Session.ID
	}
	if len(envelope.Item) > 0 {
		var nestedItem struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal(envelope.Item, &nestedItem); err == nil && nestedItem.ID != "" {
			ev.ItemID = nestedItem.ID
		}
	}
	if envelope.Response != nil {
		if ev.ResponseID == "" {
			ev.ResponseID = envelope.Response.ID
		}
		if ev.Status == "" {
			ev.Status = envelope.Response.Status
		}
	}
	switch envelope.Type {
	case "session.created":
		ev.Type = RealtimeEventSessionCreated
	case "session.updated":
		ev.Type = RealtimeEventSessionUpdated
	case "input_audio_buffer.speech_started":
		ev.Type = RealtimeEventSpeechStarted
	case "input_audio_buffer.speech_stopped":
		ev.Type = RealtimeEventSpeechStopped
	case "input_audio_buffer.committed":
		ev.Type = RealtimeEventAudioCommitted
	case "conversation.item.added":
		ev.Type = RealtimeEventConversationItemAdded
	case "conversation.item.input_audio_transcription.completed":
		ev.Type = RealtimeEventInputTranscriptionCompleted
		ev.Usage = mapRealtimeTranscriptionUsage(envelope.Usage)
	case "response.created":
		ev.Type = RealtimeEventResponseCreated
	case "response.done":
		ev.Type = RealtimeEventResponseDone
		if ev.Status == "" {
			ev.Status = "completed"
		}
		var usage map[string]any
		if envelope.Response != nil {
			usage = envelope.Response.Usage
		}
		ev.Usage = mapRealtimeResponseUsage(usage)
	case "response.output_item.added":
		ev.Type = RealtimeEventOutputItemAdded
	case "response.output_item.done":
		ev.Type = RealtimeEventOutputItemDone
	case "response.content_part.added":
		ev.Type = RealtimeEventContentPartAdded
	case "response.content_part.done":
		ev.Type = RealtimeEventContentPartDone
	case "response.output_audio.delta":
		ev.Type = RealtimeEventAudioDelta
	case "response.output_audio.done":
		ev.Type = RealtimeEventAudioDone
	case "response.output_audio_transcript.delta":
		ev.Type = RealtimeEventAudioTranscriptDelta
	case "response.output_audio_transcript.done":
		ev.Type = RealtimeEventAudioTranscriptDone
	case "response.output_text.delta":
		ev.Type = RealtimeEventTextDelta
	case "response.output_text.done":
		ev.Type = RealtimeEventTextDone
	case "response.function_call_arguments.delta":
		ev.Type = RealtimeEventFunctionCallArgumentsDelta
	case "response.function_call_arguments.done":
		ev.Type = RealtimeEventFunctionCallArgumentsDone
	case "error":
		ev.Type = RealtimeEventError
		if envelope.Error != nil {
			ev.Message = envelope.Error.Message
			ev.Code = envelope.Error.Code
		}
	default:
		ev.Type = RealtimeEventCustom
		ev.RawType = envelope.Type
		ev.Raw = raw
	}
	return ev
}

func (m *openaiRealtimeModel) SerializeClientEvent(event RealtimeClientEvent) ([]byte, error) {
	switch event.Type {
	case RealtimeClientSessionUpdate:
		session := map[string]any{}
		if event.Session != nil {
			intent := event.Session.Intent
			if intent != "" && intent != "conversation" && intent != "transcription" {
				return nil, InvalidPromptError{Message: fmt.Sprintf("OpenAI realtime session intent %q is not supported.", intent)}
			}
			if intent == "transcription" {
				if event.Session.Instructions != "" {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'instructions'."}
				}
				if event.Session.Voice != "" {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'voice'."}
				}
				if len(event.Session.OutputModalities) > 0 {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'outputModalities'."}
				}
				if event.Session.OutputAudioFormat != nil {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'outputAudioFormat'."}
				}
				if event.Session.OutputAudioTranscription != nil {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'outputAudioTranscription'."}
				}
				if len(event.Session.Tools) > 0 {
					return nil, InvalidPromptError{Message: "OpenAI realtime transcription sessions do not support 'tools'."}
				}
			}
			session = m.BuildSessionConfig(*event.Session)
		} else {
			session["type"] = "realtime"
			session["model"] = m.modelID
		}
		return jsonMarshal(map[string]any{
			"type":    "session.update",
			"session": session,
		})
	case RealtimeClientInputAudioAppend:
		return jsonMarshal(map[string]any{
			"type":  "input_audio_buffer.append",
			"audio": event.Audio,
		})
	case RealtimeClientInputAudioCommit:
		return jsonMarshal(map[string]any{"type": "input_audio_buffer.commit"})
	case RealtimeClientInputAudioClear:
		return jsonMarshal(map[string]any{"type": "input_audio_buffer.clear"})
	case RealtimeClientInputVideoAppend:
		// OpenAI Realtime has no streaming video input; frames are dropped.
		// nil bytes is the dropped-event sentinel for callers (not JSON "null").
		return nil, nil
	case RealtimeClientConversationItemCreate:
		if event.Item == nil {
			return nil, InvalidPromptError{Message: "conversation-item-create requires Item"}
		}
		payload := map[string]any{
			"type": event.Item.Type,
		}
		if event.Item.Role != "" {
			payload["role"] = event.Item.Role
		}
		if len(event.Item.Content) > 0 {
			content := make([]map[string]any, 0, len(event.Item.Content))
			for _, c := range event.Item.Content {
				part := map[string]any{"type": c.Type}
				if c.Text != "" {
					part["text"] = c.Text
				}
				if c.Audio != "" {
					part["audio"] = c.Audio
				}
				content = append(content, part)
			}
			payload["content"] = content
		}
		if event.Item.CallID != "" {
			payload["call_id"] = event.Item.CallID
		}
		if event.Item.Output != "" {
			payload["output"] = event.Item.Output
		}
		return jsonMarshal(map[string]any{
			"type": "conversation.item.create",
			"item": payload,
		})
	case RealtimeClientConversationItemTruncate:
		body := map[string]any{
			"type":    "conversation.item.truncate",
			"item_id": event.ItemID,
		}
		if event.ContentIndex != nil {
			body["content_index"] = *event.ContentIndex
		}
		if event.AudioEndMs != nil {
			body["audio_end_ms"] = *event.AudioEndMs
		}
		return jsonMarshal(body)
	case RealtimeClientResponseCreate:
		body := map[string]any{"type": "response.create"}
		if len(event.OutputModalities) > 0 {
			body["output_modalities"] = event.OutputModalities
		}
		if event.Instructions != "" {
			body["instructions"] = event.Instructions
		}
		if len(event.Metadata) > 0 {
			body["metadata"] = event.Metadata
		}
		return jsonMarshal(body)
	case RealtimeClientResponseCancel:
		return jsonMarshal(map[string]any{"type": "response.cancel"})
	default:
		return nil, InvalidPromptError{Message: "unknown client event type: " + string(event.Type)}
	}
}

func (m *openaiRealtimeModel) BuildSessionConfig(cfg SessionConfig) map[string]any {
	isTranscription := cfg.Intent == "transcription"
	session := map[string]any{}
	if isTranscription {
		session["type"] = "transcription"
	} else {
		session["type"] = "realtime"
		session["model"] = m.modelID
	}
	if !isTranscription && cfg.Instructions != "" {
		session["instructions"] = cfg.Instructions
	}
	if !isTranscription && len(cfg.OutputModalities) > 0 {
		session["output_modalities"] = cfg.OutputModalities
	}
	audio := map[string]any{}
	if isTranscription || cfg.InputAudioFormat != nil || cfg.InputAudioTranscription != nil || cfg.TurnDetection != nil {
		input := map[string]any{}
		if cfg.InputAudioFormat != nil {
			inputFmt := map[string]any{"type": cfg.InputAudioFormat.Type}
			if cfg.InputAudioFormat.Rate != nil {
				inputFmt["rate"] = *cfg.InputAudioFormat.Rate
			}
			input["format"] = inputFmt
		}
		if isTranscription {
			model := m.modelID
			if cfg.InputAudioTranscription != nil && cfg.InputAudioTranscription.Model != nil && *cfg.InputAudioTranscription.Model != "" {
				model = *cfg.InputAudioTranscription.Model
			}
			transcription := map[string]any{"model": model}
			if cfg.InputAudioTranscription != nil {
				if cfg.InputAudioTranscription.Language != nil {
					transcription["language"] = *cfg.InputAudioTranscription.Language
				}
				if cfg.InputAudioTranscription.Prompt != nil {
					transcription["prompt"] = *cfg.InputAudioTranscription.Prompt
				}
				if len(cfg.InputAudioTranscription.Keywords) > 0 {
					transcription["keywords"] = cfg.InputAudioTranscription.Keywords
				}
			}
			input["transcription"] = transcription
		} else if cfg.InputAudioTranscription != nil {
			transcription := map[string]any{}
			model := "gpt-realtime-whisper"
			if cfg.InputAudioTranscription.Model != nil && *cfg.InputAudioTranscription.Model != "" {
				model = *cfg.InputAudioTranscription.Model
			}
			transcription["model"] = model
			if cfg.InputAudioTranscription.Language != nil {
				transcription["language"] = *cfg.InputAudioTranscription.Language
			}
			if cfg.InputAudioTranscription.Prompt != nil {
				transcription["prompt"] = *cfg.InputAudioTranscription.Prompt
			}
			input["transcription"] = transcription
		}
		if cfg.TurnDetection != nil {
			switch cfg.TurnDetection.Type {
			case "disabled":
				input["turn_detection"] = nil
			case "server-vad":
				input["turn_detection"] = buildVADConfig(cfg.TurnDetection)
			case "semantic-vad":
				input["turn_detection"] = buildVADConfig(cfg.TurnDetection)
			default:
				// unknown - omit
			}
		}
		audio["input"] = input
	}
	if !isTranscription && cfg.OutputAudioFormat != nil {
		outFmt := map[string]any{"type": cfg.OutputAudioFormat.Type}
		if cfg.OutputAudioFormat.Rate != nil {
			outFmt["rate"] = *cfg.OutputAudioFormat.Rate
		}
		output := map[string]any{"format": outFmt}
		if cfg.Voice != "" {
			output["voice"] = cfg.Voice
		}
		if cfg.OutputAudioTranscription != nil {
			transcription := map[string]any{}
			if cfg.OutputAudioTranscription.Model != nil {
				transcription["model"] = *cfg.OutputAudioTranscription.Model
			}
			output["transcription"] = transcription
		}
		audio["output"] = output
	}
	if len(audio) > 0 {
		session["audio"] = audio
	}
	if !isTranscription && len(cfg.Tools) > 0 {
		tools := make([]map[string]any, 0, len(cfg.Tools))
		for _, t := range cfg.Tools {
			tools = append(tools, map[string]any{
				"type":        t.Type,
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.Parameters,
			})
		}
		session["tools"] = tools
		session["tool_choice"] = "auto"
	}
	// OpenAI provider options spread last so they take precedence (without
	// emitting a nested "openai" key on the wire).
	if openaiOpts, ok := cfg.ProviderOptions["openai"]; ok {
		for k, v := range openaiOpts {
			session[k] = v
		}
	}
	return session
}

func buildVADConfig(td *TurnDetection) map[string]any {
	typ := td.Type
	switch typ {
	case "server-vad":
		typ = "server_vad"
	case "semantic-vad":
		typ = "semantic_vad"
	}
	out := map[string]any{"type": typ}
	if td.Threshold != nil {
		out["threshold"] = *td.Threshold
	}
	if td.SilenceDurationMs != nil {
		out["silence_duration_ms"] = *td.SilenceDurationMs
	}
	if td.PrefixPaddingMs != nil {
		out["prefix_padding_ms"] = *td.PrefixPaddingMs
	}
	return out
}

// GetServerWebSocketConfig returns server-initiated WebSocket connection settings.
func (m *openaiRealtimeModel) GetServerWebSocketConfig(intent string) (WebSocketConfig, error) {
	if m.provider.err != nil {
		return WebSocketConfig{}, m.provider.err
	}
	if intent == "" {
		intent = "conversation"
	}
	u, err := url.Parse(m.provider.baseURL)
	if err != nil {
		return WebSocketConfig{}, err
	}
	if u.Host == "" {
		return WebSocketConfig{}, fmt.Errorf("openai: realtime base URL %q has no host", m.provider.baseURL)
	}
	var scheme string
	switch strings.ToLower(u.Scheme) {
	case "http", "ws":
		scheme = "ws"
	case "https", "wss":
		scheme = "wss"
	default:
		return WebSocketConfig{}, fmt.Errorf("openai: unsupported scheme %q for realtime base URL", u.Scheme)
	}

	q := url.Values{}
	switch intent {
	case "conversation":
		q.Set("model", m.modelID)
	case "transcription":
		q.Set("intent", "transcription")
	default:
		return WebSocketConfig{}, InvalidPromptError{Message: fmt.Sprintf("unsupported realtime session intent %q", intent)}
	}

	headers, err := m.provider.headersForCallCtx(context.Background(), nil)
	if err != nil {
		return WebSocketConfig{}, err
	}
	if headers == nil {
		headers = http.Header{}
	}

	u.Scheme = scheme
	u.Path = strings.TrimRight(u.Path, "/") + "/realtime"
	u.RawPath = ""
	u.RawQuery = q.Encode()
	u.Fragment = ""
	return WebSocketConfig{URL: u.String(), Headers: headers}, nil
}

func realtimeFloatPtr(v any) *float64 {
	switch n := v.(type) {
	case float64:
		return new(n)
	case int:
		return new(float64(n))
	default:
		return nil
	}
}

func realtimeUsageObservable(u *RealtimeUsage) bool {
	return u.InputTokens != nil || u.OutputTokens != nil || u.TotalTokens != nil ||
		u.CachedTokens != nil || u.CachedInputTokens != nil || u.Seconds != nil ||
		u.InputAudioTokens != nil || u.InputTextTokens != nil ||
		u.OutputAudioTokens != nil || u.OutputTextTokens != nil ||
		u.CachedInputAudioTokens != nil || u.CachedInputTextTokens != nil
}

// mapRealtimeResponseUsage maps response.done usage. Input buckets are gross
// (cache-inclusive) with the cached portion surfaced separately.
func mapRealtimeResponseUsage(usage map[string]any) *RealtimeUsage {
	if usage == nil {
		return nil
	}
	u := &RealtimeUsage{
		InputTokens:  realtimeFloatPtr(usage["input_tokens"]),
		OutputTokens: realtimeFloatPtr(usage["output_tokens"]),
		TotalTokens:  realtimeFloatPtr(usage["total_tokens"]),
		Raw:          usage,
	}
	if inDetails, ok := usage["input_token_details"].(map[string]any); ok {
		u.InputTokenDetails = inDetails
		u.CachedInputTokens = realtimeFloatPtr(inDetails["cached_tokens"])
		u.CachedTokens = u.CachedInputTokens
		u.InputAudioTokens = realtimeFloatPtr(inDetails["audio_tokens"])
		u.InputTextTokens = realtimeFloatPtr(inDetails["text_tokens"])
		if cached, ok := inDetails["cached_tokens_details"].(map[string]any); ok {
			u.CachedInputAudioTokens = realtimeFloatPtr(cached["audio_tokens"])
			u.CachedInputTextTokens = realtimeFloatPtr(cached["text_tokens"])
		}
	}
	if outDetails, ok := usage["output_token_details"].(map[string]any); ok {
		u.OutputTokenDetails = outDetails
		u.OutputAudioTokens = realtimeFloatPtr(outDetails["audio_tokens"])
		u.OutputTextTokens = realtimeFloatPtr(outDetails["text_tokens"])
	}
	if !realtimeUsageObservable(u) {
		return nil
	}
	return u
}

// mapRealtimeTranscriptionUsage maps transcription-completed usage. Duration
// billing reports seconds; token billing reports token counts.
func mapRealtimeTranscriptionUsage(usage map[string]any) *RealtimeUsage {
	if usage == nil {
		return nil
	}
	if typ, _ := usage["type"].(string); typ == "duration" {
		secs := realtimeFloatPtr(usage["seconds"])
		if secs == nil {
			return nil
		}
		return &RealtimeUsage{Seconds: secs, Raw: usage}
	}
	u := &RealtimeUsage{
		InputTokens:  realtimeFloatPtr(usage["input_tokens"]),
		OutputTokens: realtimeFloatPtr(usage["output_tokens"]),
		Raw:          usage,
	}
	if u.OutputTokens != nil {
		u.OutputTextTokens = new(*u.OutputTokens)
	}
	if inDetails, ok := usage["input_token_details"].(map[string]any); ok {
		u.InputTokenDetails = inDetails
		u.InputAudioTokens = realtimeFloatPtr(inDetails["audio_tokens"])
		u.InputTextTokens = realtimeFloatPtr(inDetails["text_tokens"])
	}
	if !realtimeUsageObservable(u) {
		return nil
	}
	return u
}
