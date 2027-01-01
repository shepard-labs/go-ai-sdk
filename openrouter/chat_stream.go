package openrouter

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"unicode"
)

var errStreamAborted = errors.New("openrouter: stream aborted")

func sendStreamPart(ctx context.Context, ch chan<- StreamPart, part StreamPart) bool {
	select {
	case ch <- part:
		return true
	case <-ctx.Done():
		return false
	}
}

func (m *chatModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	body, err := m.buildBody(opts.GenerateOptions, true)
	if err != nil {
		return nil, err
	}
	requestBody, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, m.provider.baseURL+"/chat/completions", bytes.NewReader(requestBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	mergeHeader(req.Header, m.provider.requestHeaders(opts.Headers))
	resp, err := m.provider.fetch.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := readLimited(resp.Body, m.provider.maxErrorResponseBytes)
		_ = resp.Body.Close()
		return nil, parseAPIError(resp.StatusCode, raw)
	}
	ch := make(chan StreamPart, 32)
	go m.consumeChatStream(ctx, resp.Body, ch, opts.IncludeRawChunks)
	return &StreamResult{Stream: ch, Parts: ch, Request: RequestMetadata{Body: requestBody}, Response: &StreamResponse{Headers: resp.Header}}, nil
}

type streamedToolCall struct {
	id           string
	providerID   string
	name         string
	arguments    string
	inputStarted bool
	sent         bool
}

func (m *chatModel) consumeChatStream(ctx context.Context, r io.ReadCloser, ch chan<- StreamPart, raw bool) {
	defer close(ch)
	defer r.Close()

	if !sendStreamPart(ctx, ch, StreamStart{}) {
		return
	}

	var (
		usage                              *apiUsage
		provider                           string
		openrouterResponseID               string
		finish                             = FinishReasonOther
		receivedFinishReason               bool
		receivedUsage                      bool
		reasoningDetails                   = []ReasoningDetail{}
		reasoningDetailsAttachedToToolCall bool
		fileAnnotations                    []FileAnnotation
		textStarted                        bool
		reasoningStarted                   bool
		textID                             string
		reasoningID                        string
		toolCalls                          []*streamedToolCall
		seenToolCallIDs                    = map[string]struct{}{}
		toolCallSlotByIndex                = map[int]int{}
	)

	emitReasoningChunk := func(chunkText string) bool {
		if !reasoningStarted {
			reasoningID = m.provider.nextID()
			if !sendStreamPart(ctx, ch, StreamReasoningStart{ID: reasoningID}) {
				return false
			}
			reasoningStarted = true
		}
		return sendStreamPart(ctx, ch, StreamReasoningDelta{ID: reasoningID, Delta: chunkText})
	}

	err := parseSSE(r, func(ev sseEvent) error {
		if ev.Data == "[DONE]" {
			return nil
		}
		if raw {
			if !sendStreamPart(ctx, ch, StreamRaw{Chunk: ev.Data}) {
				return errStreamAborted
			}
		}
		var c chatChunk
		if err := json.Unmarshal([]byte(ev.Data), &c); err != nil {
			if !sendStreamPart(ctx, ch, StreamError{Err: InvalidResponseDataError{Message: err.Error()}}) {
				return errStreamAborted
			}
			finish = FinishReasonError
			return nil
		}
		if c.Error != nil {
			if !sendStreamPart(ctx, ch, StreamError{Err: buildAPICallError(200, c.Error, "", []byte(ev.Data), false)}) {
				return errStreamAborted
			}
			finish = FinishReasonError
			return nil
		}
		if c.Provider != "" {
			provider = c.Provider
		}
		if c.ID != "" {
			openrouterResponseID = c.ID
		}
		if c.ID != "" || c.Model != "" {
			if !sendStreamPart(ctx, ch, StreamResponseMetadata{ID: c.ID, ModelID: c.Model}) {
				return errStreamAborted
			}
		}
		if c.Usage != nil {
			receivedUsage = true
			usage = c.Usage
		}
		if len(c.Choices) == 0 {
			return nil
		}
		choice := c.Choices[0]
		if choice.FinishReason != "" {
			finish = mapRawFinishReason(choice.FinishReason)
			receivedFinishReason = true
		}

		d := choice.Delta

		if len(d.ReasoningDetails) > 0 {
			reasoningDetails = accumulateReasoningDetails(reasoningDetails, d.ReasoningDetails)
			if !textStarted {
				for _, detail := range d.ReasoningDetails {
					switch detail.Type {
					case "reasoning.text":
						// Emit even when detail.Text is empty (signature-only delta).
						if !emitReasoningChunk(detail.Text) {
							return errStreamAborted
						}
					case "reasoning.summary":
						if detail.Summary != "" {
							if !emitReasoningChunk(detail.Summary) {
								return errStreamAborted
							}
						}
					case "reasoning.encrypted":
						// Opaque blob for multi-turn roundtripping; no visible delta.
					}
				}
			}
		} else if d.Reasoning != "" && !textStarted {
			if !emitReasoningChunk(d.Reasoning) {
				return errStreamAborted
			}
		}

		if d.Content != "" {
			if reasoningStarted && !textStarted {
				if !sendStreamPart(ctx, ch, StreamReasoningEnd{
					ID:               cmp.Or(reasoningID, m.provider.nextID()),
					ProviderMetadata: ProviderMetadata{"openrouter": map[string]any{"reasoning_details": cloneReasoningDetails(reasoningDetails)}},
				}) {
					return errStreamAborted
				}
				reasoningStarted = false
			}
			if !textStarted {
				textID = cmp.Or(openrouterResponseID, m.provider.nextID())
				if !sendStreamPart(ctx, ch, StreamTextStart{ID: textID}) {
					return errStreamAborted
				}
				textStarted = true
			}
			if !sendStreamPart(ctx, ch, StreamTextDelta{ID: textID, Delta: d.Content}) {
				return errStreamAborted
			}
		}

		for _, a := range d.Annotations {
			if a.URLCitation != nil {
				if !sendStreamPart(ctx, ch, StreamSource{SourceContent: SourceContent{
					SourceType:       "url",
					ID:               a.URLCitation.URL,
					URL:              a.URLCitation.URL,
					Title:            a.URLCitation.Title,
					ProviderMetadata: ProviderMetadata{"openrouter": map[string]any{"content": a.URLCitation.Content, "startIndex": a.URLCitation.StartIndex, "endIndex": a.URLCitation.EndIndex}},
				}}) {
					return errStreamAborted
				}
			}
			if a.FileCitation != nil {
				fileAnnotations = append(fileAnnotations, *a.FileCitation)
			}
		}

		for _, tc := range d.ToolCalls {
			deltaID := tc.ID
			deltaName := tc.Function.Name
			deltaArgs := tc.Function.Arguments

			lastSlot := len(toolCalls) - 1
			var last *streamedToolCall
			if lastSlot >= 0 {
				last = toolCalls[lastSlot]
			}

			continuesLast := false
			if last != nil {
				if deltaID != "" {
					continuesLast = deltaID == last.providerID
				} else {
					continuesLast = deltaName == "" || (deltaName == last.name && !startsSeparateCall(last.arguments, deltaArgs))
				}
			}

			var slotIndex int
			if tc.Index != nil {
				slot, hasSlot := toolCallSlotByIndex[*tc.Index]
				if hasSlot && slot < len(toolCalls) && toolCalls[slot] != nil {
					existing := toolCalls[slot]
					isNewCall := deltaID != "" && existing.providerID != "" && deltaID != existing.providerID
					if isNewCall {
						slotIndex = len(toolCalls)
					} else {
						slotIndex = slot
					}
				} else {
					lastIsUnindexed := lastSlot >= 0 && !mapContainsIntValue(toolCallSlotByIndex, lastSlot)
					if continuesLast && lastIsUnindexed {
						slotIndex = lastSlot
					} else {
						slotIndex = len(toolCalls)
					}
				}
				toolCallSlotByIndex[*tc.Index] = slotIndex
			} else {
				if continuesLast {
					slotIndex = lastSlot
				} else {
					slotIndex = len(toolCalls)
				}
			}

			if slotIndex >= len(toolCalls) {
				if tc.Type != "function" {
					return InvalidResponseDataError{Message: "Expected 'function' type."}
				}
				if tc.Function.Name == "" {
					return InvalidResponseDataError{Message: "Expected 'function.name' to be a string."}
				}
				toolCallID := m.uniqueToolID(tc.ID, seenToolCallIDs)
				tcSlot := &streamedToolCall{
					id:         toolCallID,
					providerID: tc.ID,
					name:       tc.Function.Name,
					arguments:  deltaArgs,
				}
				toolCalls = append(toolCalls, tcSlot)
				if tcSlot.arguments != "" {
					tcSlot.inputStarted = true
					if !sendStreamPart(ctx, ch, StreamToolInputStart{ID: tcSlot.id, ToolName: tcSlot.name}) {
						return errStreamAborted
					}
					if !sendStreamPart(ctx, ch, StreamToolInputDelta{ID: tcSlot.id, Delta: tcSlot.arguments}) {
						return errStreamAborted
					}
				}
				continue
			}

			toolCall := toolCalls[slotIndex]
			if !toolCall.inputStarted {
				toolCall.inputStarted = true
				if !sendStreamPart(ctx, ch, StreamToolInputStart{ID: toolCall.id, ToolName: toolCall.name}) {
					return errStreamAborted
				}
				if toolCall.arguments != "" {
					if !sendStreamPart(ctx, ch, StreamToolInputDelta{ID: toolCall.id, Delta: toolCall.arguments}) {
						return errStreamAborted
					}
				}
			}

			trimmedDelta := strings.TrimSpace(deltaArgs)
			if (strings.HasPrefix(trimmedDelta, "{") || strings.HasPrefix(trimmedDelta, "[")) &&
				len(trimmedDelta) <= len(toolCall.arguments) &&
				trimmedDelta == strings.TrimSpace(toolCall.arguments) &&
				isCompleteJSONContainer(trimmedDelta) {
				continue
			}

			toolCall.arguments += deltaArgs
			if !sendStreamPart(ctx, ch, StreamToolInputDelta{ID: toolCall.id, Delta: deltaArgs}) {
				return errStreamAborted
			}
		}

		for _, img := range d.Images {
			media, data := dataURLParts(img.ImageURL.URL, "image/jpeg")
			if !sendStreamPart(ctx, ch, StreamFile{MediaType: media, Data: data}) {
				return errStreamAborted
			}
		}

		return nil
	})
	if errors.Is(err, errStreamAborted) {
		return
	}

	hasToolCalls := len(toolCalls) > 0

	if err != nil {
		finish = FinishReasonError
		if !sendStreamPart(ctx, ch, StreamError{Err: err}) {
			return
		}
	}

	// Gemini 3 thoughtSignature: tool calls with encrypted reasoning return 'stop'
	// when expecting continuation; override to 'tool-calls'.
	if hasToolCalls && hasEncrypted(reasoningDetails) && finish == FinishReasonStop {
		finish = FinishReasonToolCalls
	}

	// A stream that ends without any finish reason or usage while a tool call's
	// arguments are still incomplete JSON was cut off. Report an error rather
	// than inferring a finished call with synthesized '{}' input.
	completedOrFailed := receivedFinishReason || receivedUsage || finish == FinishReasonError
	if !completedOrFailed {
		hasIncomplete := false
		for _, tc := range toolCalls {
			if tc != nil && !tc.sent && !isParsableJSON(tc.arguments) {
				hasIncomplete = true
				break
			}
		}
		if hasIncomplete {
			finish = FinishReasonError
			if !sendStreamPart(ctx, ch, StreamError{Err: InvalidResponseDataError{Message: "Stream ended before the tool call arguments were complete."}}) {
				return
			}
		}
	}

	// When finishReason is 'other' (missing/unknown) but tool calls were made,
	// infer 'tool-calls' so agentic loops continue correctly.
	if hasToolCalls && finish == FinishReasonOther {
		finish = FinishReasonToolCalls
	}

	// Finalize accumulated tool calls at stream end. When the model signalled
	// completion ('tool-calls' or 'stop'), forward every tool call including
	// invalid JSON for downstream repair. Otherwise (e.g. 'length', 'error',
	// 'content-filter') only forward calls with complete, parsable JSON.
	modelCompleted := finish == FinishReasonToolCalls || finish == FinishReasonStop
	for _, tc := range toolCalls {
		if tc == nil || tc.sent {
			continue
		}
		if modelCompleted || isParsableJSON(tc.arguments) {
			inputStr := tc.arguments
			if strings.TrimSpace(inputStr) == "" {
				inputStr = "{}"
			}
			if !tc.inputStarted {
				if !sendStreamPart(ctx, ch, StreamToolInputStart{ID: tc.id, ToolName: tc.name}) {
					return
				}
				if !sendStreamPart(ctx, ch, StreamToolInputDelta{ID: tc.id, Delta: inputStr}) {
					return
				}
			}
			if !sendStreamPart(ctx, ch, StreamToolInputEnd{ID: tc.id}) {
				return
			}
			var md ProviderMetadata
			if !reasoningDetailsAttachedToToolCall {
				md = ProviderMetadata{"openrouter": map[string]any{"reasoning_details": cloneReasoningDetails(reasoningDetails)}}
				reasoningDetailsAttachedToToolCall = true
			}
			if !sendStreamPart(ctx, ch, StreamToolCall{ToolCallContent: ToolCallContent{
				ToolCallID:       tc.id,
				ToolName:         tc.name,
				Input:            jsonRawOrObject(tc.arguments),
				ProviderMetadata: md,
			}}) {
				return
			}
			tc.sent = true
		} else if tc.inputStarted {
			if !sendStreamPart(ctx, ch, StreamToolInputEnd{ID: tc.id}) {
				return
			}
		}
	}

	if reasoningStarted {
		if !sendStreamPart(ctx, ch, StreamReasoningEnd{
			ID:               cmp.Or(reasoningID, m.provider.nextID()),
			ProviderMetadata: ProviderMetadata{"openrouter": map[string]any{"reasoning_details": cloneReasoningDetails(reasoningDetails)}},
		}) {
			return
		}
	}
	if textStarted {
		if !sendStreamPart(ctx, ch, StreamTextEnd{ID: cmp.Or(textID, m.provider.nextID())}) {
			return
		}
	}
	sendStreamPart(ctx, ch, StreamFinish{
		FinishReason:     finish,
		Usage:            usagePtr(usage),
		ProviderMetadata: providerMetadata(provider, usage, cloneReasoningDetails(reasoningDetails), fileAnnotations),
	})
}

func accumulateReasoningDetails(acc, incoming []ReasoningDetail) []ReasoningDetail {
	for _, detail := range incoming {
		var last *ReasoningDetail
		if len(acc) > 0 {
			last = &acc[len(acc)-1]
		}
		switch detail.Type {
		case "reasoning.text":
			// A signature closes the text detail it signs: once the last text
			// detail has a signature, the next text delta starts a new block.
			if last != nil && last.Type == "reasoning.text" && last.Signature == "" {
				last.Text += detail.Text
				if last.Signature == "" && detail.Signature != "" {
					last.Signature = detail.Signature
				}
				if last.Format == "" && detail.Format != "" {
					last.Format = detail.Format
				}
				if last.ID == "" && detail.ID != "" {
					last.ID = detail.ID
				}
			} else {
				acc = append(acc, detail)
			}
		case "reasoning.summary":
			if last != nil && last.Type == "reasoning.summary" {
				last.Summary += detail.Summary
				if last.Format == "" && detail.Format != "" {
					last.Format = detail.Format
				}
				if last.ID == "" && detail.ID != "" {
					last.ID = detail.ID
				}
			} else {
				acc = append(acc, detail)
			}
		default:
			if detail.Type != "" {
				acc = append(acc, detail)
			}
		}
	}
	return acc
}

func isParsableJSON(s string) bool {
	return json.Valid([]byte(s))
}

func isCompleteJSONContainer(s string) bool {
	trimmed := strings.TrimSpace(s)
	return (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && isParsableJSON(trimmed)
}

func startsSeparateCall(previousArguments, deltaArguments string) bool {
	next := strings.TrimLeftFunc(deltaArguments, unicode.IsSpace)
	previous := strings.TrimRightFunc(previousArguments, unicode.IsSpace)
	return (strings.HasPrefix(next, "{") || strings.HasPrefix(next, "[")) &&
		(strings.HasSuffix(previous, "}") || strings.HasSuffix(previous, "]")) &&
		strings.TrimRightFunc(next, unicode.IsSpace) != strings.TrimLeftFunc(previous, unicode.IsSpace) &&
		isCompleteJSONContainer(previous)
}

func mapContainsIntValue(m map[int]int, target int) bool {
	for _, v := range m {
		if v == target {
			return true
		}
	}
	return false
}

type chatChunk struct {
	ID       string            `json:"id"`
	Model    string            `json:"model"`
	Provider string            `json:"provider"`
	Choices  []chatChunkChoice `json:"choices"`
	Usage    *apiUsage         `json:"usage"`
	Error    *apiErrorObject   `json:"error"`
}

type chatChunkChoice struct {
	Delta        chatDelta `json:"delta"`
	FinishReason string    `json:"finish_reason"`
}

type chatDelta struct {
	Content          string            `json:"content"`
	Reasoning        string            `json:"reasoning"`
	ReasoningDetails []ReasoningDetail `json:"reasoning_details"`
	ToolCalls        []apiToolCall     `json:"tool_calls"`
	Images           []chatImage       `json:"images"`
	Annotations      []annotation      `json:"annotations"`
}
