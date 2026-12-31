package cohere

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

type pendingToolCall struct {
	id, name string
	args     strings.Builder
	finished bool
}

func (m *cohereChatLanguageModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts.GenerateOptions)
	if err != nil {
		return nil, err
	}
	config.Body["stream"] = true
	bodyBytes, err := json.Marshal(config.Body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeStream(ctx, endpointChat, bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}
	parts := make(chan StreamPart)
	sresp := &StreamResponse{Headers: cloneHeader(resp.Headers)}
	go m.runCohereStream(ctx, resp, parts, config.Warnings, opts)
	return &StreamResult{Stream: parts, Parts: parts, Request: RequestMetadata{Body: bytes.Clone(bodyBytes)}, Response: sresp}, nil
}

func (m *cohereChatLanguageModel) runCohereStream(ctx context.Context, resp *httpStreamResponse, parts chan<- StreamPart, warnings []Warning, opts StreamOptions) {
	defer close(parts)
	defer resp.Body.Close()

	// Unblock any blocking Read on resp.Body when ctx is canceled.
	stopCancel := context.AfterFunc(ctx, func() {
		_ = resp.Body.Close()
	})
	defer stopCancel()

	if !sendStreamPart(ctx, parts, StreamStart{Warnings: warnings}) {
		return
	}

	finish := FinishReason{Unified: "interrupted", Raw: ""}
	var usage *CohereUsage
	var usageRaw json.RawMessage
	activeBlocks := map[int]string{}
	var pending *pendingToolCall
	var logprobs []CohereLogprob

	streamErr := processSSEStream(resp.Body, m.provider.maxResponseBodyBytes, func(raw []byte) bool {
		select {
		case <-ctx.Done():
			return false
		default:
		}
		rawCopy := bytes.Clone(raw)
		if opts.IncludeRawChunks {
			var decoded map[string]any
			_ = json.Unmarshal(rawCopy, &decoded)
			if !sendStreamPart(ctx, parts, StreamRaw{Raw: rawCopy, Decoded: decoded}) {
				return false
			}
		}
		var typ cohereStreamType
		if err := json.Unmarshal(rawCopy, &typ); err != nil || typ.Type == "" {
			finish = FinishReason{Unified: "error", Raw: ""}
			return sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: errString(err), Data: string(rawCopy)}})
		}
		switch typ.Type {
		case "content-start":
			var ch cohereStreamContentChunk
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			id := strconv.Itoa(ch.Index)
			activeBlocks[ch.Index] = ch.Delta.Message.Content.Type
			if ch.Delta.Message.Content.Type == "thinking" {
				return sendStreamPart(ctx, parts, StreamReasoningStart{ID: id})
			}
			return sendStreamPart(ctx, parts, StreamTextStart{ID: id})

		case "content-delta":
			var ch cohereStreamContentChunk
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			if ch.Logprobs != nil {
				logprobs = append(logprobs, *ch.Logprobs)
			}
			id := strconv.Itoa(ch.Index)
			if ch.Delta.Message.Content.Thinking != nil {
				return sendStreamPart(ctx, parts, StreamReasoningDelta{ID: id, Text: *ch.Delta.Message.Content.Thinking})
			}
			if ch.Delta.Message.Content.Text != nil {
				return sendStreamPart(ctx, parts, StreamTextDelta{ID: id, Text: *ch.Delta.Message.Content.Text})
			}

		case "content-end":
			var ch cohereStreamContentEnd
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			id := strconv.Itoa(ch.Index)
			blockType := activeBlocks[ch.Index]
			delete(activeBlocks, ch.Index)
			if blockType == "thinking" {
				return sendStreamPart(ctx, parts, StreamReasoningEnd{ID: id})
			}
			return sendStreamPart(ctx, parts, StreamTextEnd{ID: id})

		case "citation-start":
			var ch cohereStreamCitationStart
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			if ch.Delta == nil || ch.Delta.Message == nil {
				return true
			}
			citations, err := parseStreamCitations(ch.Delta.Message.Citations)
			if err != nil {
				finish = FinishReason{Unified: "error", Raw: ""}
				return sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: string(rawCopy)}})
			}
			for _, citation := range citations {
				if src, ok := mapCohereCitationToSource(citation, m.provider.generateID); ok {
					if !sendStreamPart(ctx, parts, StreamSource{SourceContent: src}) {
						return false
					}
				}
			}

		case "citation-end":
			// Source parts are complete when emitted on citation-start.

		case "tool-plan-delta":
			var ch cohereStreamToolPlanDelta
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}

		case "tool-call-start":
			var ch cohereStreamToolCallChunk
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			tc := ch.Delta.Message.ToolCalls
			pending = &pendingToolCall{id: tc.ID, name: tc.Function.Name}
			pending.args.WriteString(tc.Function.Arguments)
			if !sendStreamPart(ctx, parts, StreamToolInputStart{ID: tc.ID, ToolName: tc.Function.Name}) {
				return false
			}
			if tc.Function.Arguments != "" {
				return sendStreamPart(ctx, parts, StreamToolInputDelta{ID: tc.ID, Delta: tc.Function.Arguments})
			}

		case "tool-call-delta":
			var ch cohereStreamToolCallChunk
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			if pending != nil && !pending.finished {
				delta := ch.Delta.Message.ToolCalls.Function.Arguments
				pending.args.WriteString(delta)
				return sendStreamPart(ctx, parts, StreamToolInputDelta{ID: pending.id, Delta: delta})
			}

		case "tool-call-end":
			if pending != nil && !pending.finished {
				if !sendStreamPart(ctx, parts, StreamToolInputEnd{ID: pending.id}) {
					return false
				}
				rawArgs := pending.args.String()
				input, err := normalizedJSONInput(rawArgs)
				pending.finished = true
				tcID, tcName := pending.id, pending.name
				pending = nil
				if err != nil {
					finish = FinishReason{Unified: "error", Raw: ""}
					return sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: rawArgs}})
				}
				if !sendStreamPart(ctx, parts, StreamToolCall{ToolCallContent: ToolCallContent{ToolCallID: tcID, ToolName: tcName, Input: json.RawMessage(input)}}) {
					return false
				}
			}

		case "message-start":
			var ch cohereStreamMessageStart
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			id := ""
			if ch.ID != nil {
				id = *ch.ID
			} else if ch.GenerationID != nil {
				id = *ch.GenerationID
			}
			return sendStreamPart(ctx, parts, StreamResponseMetadata{ID: id})

		case "message-end":
			var ch cohereStreamMessageEnd
			if !decodeChunk(ctx, rawCopy, &ch, parts, &finish) {
				return ctx.Err() == nil
			}
			u, uRaw, err := parseCohereUsage(ch.Delta.Usage)
			if err != nil {
				finish = FinishReason{Unified: "error", Raw: ""}
				return sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: string(rawCopy)}})
			}
			finish = FinishReason{Unified: mapCohereFinishReason(ch.Delta.FinishReason), Raw: ch.Delta.FinishReason}
			usage = u
			usageRaw = uRaw

		case "debug":
			// Cohere v2 debug events are non-content diagnostics; ignore.
		}
		return true
	})

	if ctx.Err() != nil {
		return
	}
	if streamErr != nil {
		finish = FinishReason{Unified: "error", Raw: ""}
		if !sendStreamPart(ctx, parts, StreamError{Err: streamErr}) {
			return
		}
	}

	meta := getCohereChatProviderMetadata(logprobs, len(logprobs) > 0, usage)
	sendStreamPart(ctx, parts, StreamFinish{
		FinishReason:     finish,
		Usage:            convertCohereUsage(usage, usageRaw),
		ProviderMetadata: meta,
	})
}

func sendStreamPart(ctx context.Context, parts chan<- StreamPart, part StreamPart) bool {
	select {
	case parts <- part:
		return true
	case <-ctx.Done():
		return false
	}
}

func parseStreamCitations(raw json.RawMessage) ([]cohereCitation, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	if trimmed[0] == '[' {
		var list []cohereCitation
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return nil, err
		}
		return list, nil
	}
	var single cohereCitation
	if err := json.Unmarshal(trimmed, &single); err != nil {
		return nil, err
	}
	return []cohereCitation{single}, nil
}

func decodeChunk(ctx context.Context, raw []byte, v any, parts chan<- StreamPart, finish *FinishReason) bool {
	if err := json.Unmarshal(raw, v); err != nil {
		*finish = FinishReason{Unified: "error", Raw: ""}
		sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: string(raw)}})
		return false
	}
	return true
}

func errString(err error) string {
	if err == nil {
		return "missing chunk type"
	}
	return err.Error()
}

func normalizedJSONInput(s string) (string, error) {
	s = strings.TrimSpace(s)
	if s == "" || s == "null" {
		return "{}", nil
	}
	var b bytes.Buffer
	if err := json.Compact(&b, []byte(s)); err != nil {
		return "", fmt.Errorf("invalid tool call arguments JSON: %w", err)
	}
	return b.String(), nil
}
