package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"
)

// DoStream performs a streaming transcription call. The request is a
// multipart POST (mirroring DoGenerate) with stream enabled; SSE events
// carrying partial transcript deltas become StreamTextDelta parts, and
// stream close becomes StreamTextEnd + StreamFinish. Malformed events
// become a StreamError part and terminate the stream.
//
// Deviation from upstream: upstream OpenAI streaming transcription for
// gpt-live-transcribe / gpt-transcribe / gpt-realtime-whisper uses a realtime
// WebSocket session. Go has no realtime transcription WS transport, so all
// models stream over multipart SSE with stream=true; session-only hints that
// the REST endpoint does not accept are warned and omitted.
func (m *openaiTranscriptionModel) DoStream(ctx context.Context, opts TranscriptionOptions) (*StreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if isModelOrSnapshot(m.modelID, "gpt-4o-transcribe-diarize") {
		return nil, UnsupportedFunctionalityError{Functionality: "streaming transcription with " + m.modelID}
	}
	po := opts.ProviderOptions["openai"]
	warnings := []Warning{}

	warnUnsupported := func(optName string, fromPO bool) {
		feature := optName
		if fromPO {
			feature = "providerOptions.openai." + optName
		}
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: feature,
			Message: fmt.Sprintf("OpenAI streaming transcription with %s does not support %s.", m.modelID, optName),
		})
	}

	responseFormat := transcriptionEffectiveResponseFormat(m.modelID, po)
	language, hasLanguage := transcriptionOptionString(po, "language", opts.Language)
	prompt, hasPrompt := transcriptionOptionString(po, "prompt", opts.Prompt)
	keywords, keywordsSet := transcriptionOptionSlice(po, "keywords", opts.Keywords)

	// REST-only options are warned and omitted on streaming, mirroring upstream
	// streaming capability restrictions.
	if _, ok := transcriptionOptionSlice(po, "include", opts.Include); ok {
		warnUnsupported("include", po["include"] != nil)
	}
	if _, ok := transcriptionOptionSlice(po, "languages", opts.Languages); ok {
		warnUnsupported("languages", po["languages"] != nil)
	}
	if _, ok := transcriptionOptionFloat(po, "temperature", opts.Temperature); ok {
		warnUnsupported("temperature", po["temperature"] != nil)
	}
	if po["timestampGranularities"] != nil || opts.TimestampGranularities != nil {
		warnUnsupported("timestampGranularities", po["timestampGranularities"] != nil)
	}

	sendPrompt := hasPrompt && transcriptionStreamingPrompt(m.modelID)
	if hasPrompt && !sendPrompt {
		warnUnsupported("prompt", po["prompt"] != nil)
	}
	sendKeywords := keywordsSet && transcriptionStreamingKeywords(m.modelID)
	if keywordsSet && !sendKeywords {
		warnUnsupported("keywords", po["keywords"] != nil)
	}
	if sm, ok := po["streaming"].(map[string]any); ok && sm["delay"] != nil && !isModelOrSnapshot(m.modelID, "gpt-live-transcribe") {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "providerOptions.openai.streaming.delay",
			Message: fmt.Sprintf("OpenAI streaming transcription with %s does not support delay.", m.modelID),
		})
	}

	usesLangList := usesLanguagesList(m.modelID)
	chunkingStrategy := transcriptionChunkingStrategy(m.modelID, opts, po)
	// SSE streaming does not support verbose_json / diarized_json payloads.
	sendResponseFormat := responseFormat != "" && responseFormat != "verbose_json" && responseFormat != "diarized_json"
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	build := func(w *multipart.Writer) error {
		if err := w.WriteField("model", m.modelID); err != nil {
			return err
		}
		if sendResponseFormat {
			if err := w.WriteField("response_format", responseFormat); err != nil {
				return err
			}
		}
		if hasLanguage {
			// languages-list models take languages[] in place of language.
			if usesLangList {
				if err := w.WriteField("languages[]", language); err != nil {
					return err
				}
			} else if err := w.WriteField("language", language); err != nil {
				return err
			}
		}
		if sendPrompt {
			if err := w.WriteField("prompt", prompt); err != nil {
				return err
			}
		}
		if sendKeywords {
			for _, kw := range keywords {
				if err := w.WriteField("keywords[]", kw); err != nil {
					return err
				}
			}
		}
		if chunkingStrategy != "" {
			if err := w.WriteField("chunking_strategy", chunkingStrategy); err != nil {
				return err
			}
		}
		if err := w.WriteField("stream", "true"); err != nil {
			return err
		}
		filename := opts.Filename
		if filename == "" {
			ext := mediaTypeToExtension(opts.MediaType)
			filename = "audio." + ext
		}
		part, err := w.CreateFormFile("file", filename)
		if err != nil {
			return err
		}
		_, err = part.Write(opts.Audio)
		return err
	}
	if err := build(writer); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	// Cancel-on-pre-open: if the context died while the multipart body was
	// being built, fail without opening the stream.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resp, err := m.provider.executeMultipartStream(ctx, endpointAudioTranscriptions, opts.Headers, body.Bytes(), writer.FormDataContentType())
	if err != nil {
		return nil, err
	}
	parts := make(chan StreamPart)
	sresp := &StreamResponse{Headers: resp.Headers.Clone()}
	result := &StreamResult{Stream: parts, Parts: parts, Request: RequestMetadata{}, Response: sresp}
	go m.runTranscriptionStream(ctx, resp, parts, sresp, warnings)
	return result, nil
}

// transcriptionStreamEvent is a single SSE event from the streaming
// transcription API (transcript.text.delta / transcript.text.done).
type transcriptionStreamEvent struct {
	Type  string `json:"type"`
	Delta string `json:"delta"`
	Text  string `json:"text"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
		Param   any    `json:"param"`
	} `json:"error"`
	Message string `json:"message"`
}

// runTranscriptionStream multiplexes partial transcript deltas into stream
// parts. It runs on its own goroutine; close and error terminate the parts
// channel with end / error parts.
func (m *openaiTranscriptionModel) runTranscriptionStream(ctx context.Context, resp *httpStreamResponse, parts chan<- StreamPart, sresp *StreamResponse, startWarnings []Warning) {
	defer close(parts)
	defer resp.Body.Close()
	parts <- StreamStart{Warnings: startWarnings}
	headers := resp.Headers.Clone()
	sresp.Headers = headers
	const partID = "transcript-0"
	started := false
	failed := false
	var text strings.Builder
	scanErr := processSSEStream(resp.Body, func(raw []byte) bool {
		if ctx.Err() != nil {
			return false
		}
		var evt transcriptionStreamEvent
		if err := json.Unmarshal(raw, &evt); err != nil {
			parts <- StreamError{Err: InvalidResponseDataError{Message: "failed to parse: " + err.Error()}}
			failed = true
			return false
		}
		switch evt.Type {
		case "error":
			msg := "OpenAI transcription stream error"
			var (
				errType string
				code    any
				param   any
			)
			if evt.Error != nil {
				if evt.Error.Message != "" {
					msg = evt.Error.Message
				}
				errType = evt.Error.Type
				code = evt.Error.Code
				param = evt.Error.Param
			} else if evt.Message != "" {
				msg = evt.Message
			}
			status, _ := openAIErrorTypeStatusCode(errType)
			parts <- StreamError{Err: &APICallError{
				Message: msg,
				Type:    errType,
				Code:    code,
				Param:   param,
				Status:  status,
			}}
			failed = true
			return false
		case "transcript.text.delta":
			if !started {
				parts <- StreamTextStart{ID: partID}
				started = true
			}
			parts <- StreamTextDelta{ID: partID, Text: evt.Delta}
			text.WriteString(evt.Delta)
		case "transcript.text.done":
			// A done-only stream (no prior deltas) still surfaces its
			// text as a complete start/delta sequence. When deltas were
			// seen, only the unseen suffix of done.Text is emitted so the
			// accumulator stays reconciled with the parts.
			if done := evt.Text; done != "" && text.String() != done {
				if !started {
					parts <- StreamTextStart{ID: partID}
					started = true
				}
				rest := done
				if current := text.String(); strings.HasPrefix(done, current) {
					rest = done[len(current):]
				}
				if rest != "" {
					parts <- StreamTextDelta{ID: partID, Text: rest}
					text.WriteString(rest)
				}
			}
		case "transcript.text.segment", "transcript.text.start",
			"session.created", "session.updated", "session.started",
			"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
			"conversation.item.input_audio_transcription.segment",
			"response.created", "response.done":
			// Non-fatal lifecycle events carry no transcript text; ignore them.
			return true
		default:
			parts <- StreamError{Err: InvalidResponseDataError{Message: "Unknown event type " + strconv.Quote(evt.Type), Data: string(raw)}}
			failed = true
			return false
		}
		return true
	})
	// An error part is terminal: no end or finish parts follow it.
	if failed {
		return
	}
	if err := ctx.Err(); err != nil {
		parts <- StreamError{Err: err}
		return
	}
	if scanErr != nil {
		parts <- StreamError{Err: scanErr}
		return
	}
	if started {
		parts <- StreamTextEnd{ID: partID}
	}
	parts <- StreamFinish{FinishReason: FinishReason{Unified: "stop", Raw: "stop"}}
}

// executeMultipartStream performs a multipart POST and returns the response
// as a stream. Unlike executeMultipart it does not buffer the body and does
// not retry. Request construction is shared with executeMultipart via
// newMultipartRequest; only the SSE subprotocol default (Accept) is layered
// here, still overridable per call. Auth flows through headersForCall, so a
// per-call Authorization header overrides the provider default.
func (p *openaiProvider) executeMultipartStream(ctx context.Context, path string, perCall http.Header, body []byte, contentType string) (*httpStreamResponse, error) {
	if p.err != nil {
		return nil, p.err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if perCall.Get("Accept") == "" {
		perCall = cloneHeaderWithDefault(perCall, "Accept", "text/event-stream")
	}
	req, err := p.newMultipartRequest(ctx, path, perCall, body, contentType)
	if err != nil {
		return nil, err
	}
	resp, err := p.fetch.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, p.readAPIError(resp)
	}
	return &httpStreamResponse{Body: resp.Body, Headers: resp.Header.Clone()}, nil
}

// cloneHeaderWithDefault copies h (which may be nil) and sets key to value.
func cloneHeaderWithDefault(h http.Header, key, value string) http.Header {
	out := http.Header{}
	for k, values := range h {
		out[k] = append([]string(nil), values...)
	}
	out.Set(key, value)
	return out
}
