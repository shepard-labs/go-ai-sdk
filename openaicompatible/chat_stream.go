package openaicompatible

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"
)

type chatStreamChunk struct {
	ID      string                `json:"id"`
	Created *int64                `json:"created"`
	Model   string                `json:"model"`
	Choices []chatStreamChoice    `json:"choices"`
	Usage   json.RawMessage       `json:"usage"`
	Error   *chatStreamErrorShape `json:"error"`
}

type chatStreamChoice struct {
	Delta        chatStreamDelta `json:"delta"`
	FinishReason *string         `json:"finish_reason"`
}

type chatStreamDelta struct {
	Content          json.RawMessage      `json:"content"`
	Refusal          json.RawMessage      `json:"refusal"`
	ReasoningContent string               `json:"reasoning_content"`
	Reasoning        string               `json:"reasoning"`
	ToolCalls        []chatStreamToolCall `json:"tool_calls"`
}

type chatStreamToolCall struct {
	ID           *string            `json:"id"`
	Index        *int               `json:"index"`
	Function     chatStreamFunction `json:"function"`
	ExtraContent struct {
		Google struct {
			ThoughtSignature *string `json:"thought_signature"`
		} `json:"google"`
	} `json:"extra_content"`
}

type chatStreamFunction struct {
	Name      *string `json:"name"`
	Arguments *string `json:"arguments"`
}

type chatStreamErrorShape struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Param   any    `json:"param"`
	Code    any    `json:"code"`
}

// toolCallArgState tracks whether accumulated streaming tool-call arguments
// have formed a complete top-level structured JSON value ({...} or [...]),
// respecting JSON string literals and escape sequences.
type toolCallArgState struct {
	started  bool
	complete bool
	invalid  bool
	inString bool
	escaped  bool
	stack    []byte
}

func isJSONWhitespace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func startsWithStructuredValue(s string) bool {
	trimmed := strings.TrimSpace(s)
	return len(trimmed) > 0 && (trimmed[0] == '{' || trimmed[0] == '[')
}

func (s *toolCallArgState) append(chunk string) {
	for i := 0; i < len(chunk); i++ {
		if s.invalid {
			return
		}
		c := chunk[i]
		if s.complete {
			if isJSONWhitespace(c) {
				continue
			}
			s.complete = false
			s.invalid = true
			return
		}
		if !s.started {
			if isJSONWhitespace(c) {
				continue
			}
			switch c {
			case '{':
				s.started = true
				s.stack = append(s.stack, '}')
			case '[':
				s.started = true
				s.stack = append(s.stack, ']')
			default:
				s.invalid = true
				return
			}
			continue
		}
		if s.inString {
			if s.escaped {
				s.escaped = false
				continue
			}
			if c == '\\' {
				s.escaped = true
			} else if c == '"' {
				s.inString = false
			}
			continue
		}
		switch c {
		case '"':
			s.inString = true
		case '{':
			s.stack = append(s.stack, '}')
		case '[':
			s.stack = append(s.stack, ']')
		case '}', ']':
			if len(s.stack) == 0 || s.stack[len(s.stack)-1] != c {
				s.invalid = true
				return
			}
			s.stack = s.stack[:len(s.stack)-1]
			if len(s.stack) == 0 {
				s.complete = true
			}
		}
	}
}

type chatStreamToolState struct {
	ID         string
	WireID     string
	Name       string
	Args       strings.Builder
	argState   toolCallArgState
	Finished   bool
	ThoughtSig *string
	// Index is the wire tool-call index when HasIndex is true.
	Index    int
	HasIndex bool
	// Seq is the creation sequence in arrival order.
	Seq int
}

type chatStreamToolTracker struct {
	calls   []*chatStreamToolState
	byID    map[string][]*chatStreamToolState
	byIndex map[int][]*chatStreamToolState
	usedIDs map[string]struct{}
	latest  *chatStreamToolState
	nextID  func() string
}

func newChatStreamToolTracker(nextID func() string) *chatStreamToolTracker {
	return &chatStreamToolTracker{
		byID:    map[string][]*chatStreamToolState{},
		byIndex: map[int][]*chatStreamToolState{},
		usedIDs: map[string]struct{}{},
		nextID:  nextID,
	}
}

func (t *chatStreamToolTracker) allocateID(preferred string) string {
	if preferred != "" {
		if _, exists := t.usedIDs[preferred]; !exists {
			t.usedIDs[preferred] = struct{}{}
			return preferred
		}
	}
	return t.nextUniqueID()
}

func (t *chatStreamToolTracker) nextUniqueID() string {
	if t.nextID != nil {
		for i := 0; i < 4; i++ {
			if candidate := strings.TrimSpace(t.nextID()); candidate != "" {
				if _, exists := t.usedIDs[candidate]; !exists {
					t.usedIDs[candidate] = struct{}{}
					return candidate
				}
			}
		}
	}
	for {
		candidate := fmt.Sprintf("call_%d", toolCallIDCounter.Add(1))
		if _, exists := t.usedIDs[candidate]; !exists {
			t.usedIDs[candidate] = struct{}{}
			return candidate
		}
	}
}

func shouldSplitToolCall(existing *chatStreamToolState, wireID, wireName, deltaArgs string, hasArgs, hasThoughtSig bool) bool {
	if wireName != "" && existing.Name != "" && wireName != existing.Name {
		return true
	}
	if existing.argState.complete {
		if startsWithStructuredValue(deltaArgs) {
			return true
		}
		if wireName != "" && existing.Name != "" && hasArgs && deltaArgs == "" {
			if hasThoughtSig && wireID != "" && wireID == existing.WireID {
				return false
			}
			return true
		}
		return false
	}
	return false
}

func (t *chatStreamToolTracker) applyDelta(tc chatStreamToolCall) {
	var wireID string
	if tc.ID != nil {
		wireID = strings.TrimSpace(*tc.ID)
	}
	var wireName string
	if tc.Function.Name != nil {
		wireName = strings.TrimSpace(*tc.Function.Name)
	}
	hasArgs := tc.Function.Arguments != nil
	var deltaArgs string
	if hasArgs {
		deltaArgs = *tc.Function.Arguments
	}
	hasIndex := tc.Index != nil
	var wireIndex int
	if hasIndex {
		wireIndex = *tc.Index
	}
	var thoughtSig *string
	if tc.ExtraContent.Google.ThoughtSignature != nil {
		sig := *tc.ExtraContent.Google.ThoughtSignature
		thoughtSig = &sig
	}
	hasThoughtSig := thoughtSig != nil

	var target *chatStreamToolState

	if wireID != "" {
		matches := t.byID[wireID]
		for i := len(matches) - 1; i >= 0; i-- {
			cand := matches[i]
			if hasIndex && cand.HasIndex && cand.Index != wireIndex {
				continue
			}
			if !shouldSplitToolCall(cand, wireID, wireName, deltaArgs, hasArgs, hasThoughtSig) {
				target = cand
			}
			break
		}
		if target == nil && hasIndex {
			if idxMatches := t.byIndex[wireIndex]; len(idxMatches) > 0 {
				cand := idxMatches[len(idxMatches)-1]
				if cand.WireID == "" && cand.Name == "" && !shouldSplitToolCall(cand, wireID, wireName, deltaArgs, hasArgs, hasThoughtSig) {
					delete(t.usedIDs, cand.ID)
					cand.WireID = wireID
					cand.ID = t.allocateID(wireID)
					t.byID[wireID] = append(t.byID[wireID], cand)
					target = cand
				}
			}
		}
	} else if hasIndex {
		if matches := t.byIndex[wireIndex]; len(matches) > 0 {
			existing := matches[len(matches)-1]
			if !shouldSplitToolCall(existing, wireID, wireName, deltaArgs, hasArgs, hasThoughtSig) {
				target = existing
			}
		}
	} else if t.latest != nil {
		if !shouldSplitToolCall(t.latest, wireID, wireName, deltaArgs, hasArgs, hasThoughtSig) {
			target = t.latest
		}
	}

	if target == nil {
		// Ignore unmatched empty/blank placeholder deltas that carry no
		// identity, name, arguments, or signature.
		if wireID == "" && wireName == "" && deltaArgs == "" && thoughtSig == nil {
			return
		}
		emittedID := t.allocateID(wireID)
		target = &chatStreamToolState{
			ID:       emittedID,
			WireID:   wireID,
			Name:     wireName,
			Index:    wireIndex,
			HasIndex: hasIndex,
			Seq:      len(t.calls),
		}
		t.calls = append(t.calls, target)
		if wireID != "" {
			t.byID[wireID] = append(t.byID[wireID], target)
		}
		if hasIndex {
			t.byIndex[wireIndex] = append(t.byIndex[wireIndex], target)
		}
	} else {
		if target.Name == "" && wireName != "" {
			target.Name = wireName
		}
		if !target.HasIndex && hasIndex {
			target.Index = wireIndex
			target.HasIndex = true
			t.byIndex[wireIndex] = append(t.byIndex[wireIndex], target)
		}
	}

	if thoughtSig != nil {
		target.ThoughtSig = thoughtSig
	}
	if deltaArgs != "" {
		target.Args.WriteString(deltaArgs)
		target.argState.append(deltaArgs)
	}
	t.latest = target
}

// orderedCalls returns tracked tool calls in deterministic flush order:
// when every call carries an explicit wire index, sort by Index ascending
// with Seq breaking ties; when the stream is mixed or unindexed, preserve
// creation Seq insertion order.
func (t *chatStreamToolTracker) orderedCalls() []*chatStreamToolState {
	ordered := make([]*chatStreamToolState, len(t.calls))
	copy(ordered, t.calls)
	allIndexed := len(ordered) > 0
	for _, c := range ordered {
		if !c.HasIndex {
			allIndexed = false
			break
		}
	}
	if allIndexed {
		sort.Slice(ordered, func(i, j int) bool {
			if ordered[i].Index != ordered[j].Index {
				return ordered[i].Index < ordered[j].Index
			}
			return ordered[i].Seq < ordered[j].Seq
		})
	}
	return ordered
}

func sendStreamPart(ctx context.Context, parts chan<- StreamPart, part StreamPart) bool {
	select {
	case parts <- part:
		return true
	case <-ctx.Done():
		return false
	}
}

func (m *openAICompatibleChatLanguageModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	config, err := m.buildChatRequest(opts.GenerateOptions)
	if err != nil {
		return nil, err
	}
	body := config.Body
	body["stream"] = true
	if m.provider.includeUsage {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	body = m.applyRequestBodyTransform(body, &config.Warnings)
	bodyBytes, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	reqBody := append([]byte(nil), bodyBytes...)
	resp, err := m.provider.executeStream(ctx, endpointChatCompletions, bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}

	parts := make(chan StreamPart)
	sresp := &StreamResponse{Headers: cloneHeader(resp.Headers)}
	result := &StreamResult{Stream: parts, Parts: parts, Request: RequestMetadata{Body: reqBody}, Response: sresp}
	go m.runChatStream(ctx, resp, parts, sresp, config.Warnings, opts)
	return result, nil
}

func (m *openAICompatibleChatLanguageModel) runChatStream(ctx context.Context, resp *httpStreamResponse, parts chan<- StreamPart, sresp *StreamResponse, warnings []Warning, opts StreamOptions) {
	defer close(parts)
	defer resp.Body.Close()

	if !sendStreamPart(ctx, parts, StreamStart{Warnings: warnings}) {
		return
	}

	var streamExtractor StreamMetadataExtractor
	if m.provider.metadataExtractor != nil {
		streamExtractor = m.provider.metadataExtractor.CreateStreamExtractor()
	}

	metadataKey := metadataKeyForProviderOptions(m.provider.name, cloneProviderOptions(opts.ProviderOptions))

	state := &chatStreamState{
		finishReason:    FinishReason{Unified: "other", Raw: ""},
		toolTracker:     newChatStreamToolTracker(m.provider.nextToolCallID),
		providerOptions: cloneProviderOptions(opts.ProviderOptions),
		metadataKey:     metadataKey,
	}
	var latestRawUsage json.RawMessage

	processSSEStream(resp.Body, func(raw []byte) bool {
		select {
		case <-ctx.Done():
			return false
		default:
		}

		rawCopy := append([]byte(nil), raw...)

		if opts.IncludeRawChunks {
			var decodedForRaw map[string]any
			decodedMapErr := json.Unmarshal(rawCopy, &decodedForRaw)
			var decodedCopy map[string]any
			if decodedMapErr == nil {
				decodedCopy = cloneDecodedMap(decodedForRaw)
			}
			if !sendStreamPart(ctx, parts, StreamRaw{Raw: append([]byte(nil), raw...), Decoded: decodedCopy}) {
				return false
			}
		}

		var decodedMap map[string]any
		_ = json.Unmarshal(rawCopy, &decodedMap)

		var chunk chatStreamChunk
		if err := json.Unmarshal(rawCopy, &chunk); err != nil {
			if streamExtractor != nil {
				streamExtractor.ProcessChunk(rawCopy, decodedMap)
			}
			state.fatal = true
			if !sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: string(rawCopy)}}) {
				return false
			}
			finalMeta := state.buildMetadata(m.provider.name, m.provider.metadataExtractor, streamExtractor, m.provider.convertUsage)
			sresp.ProviderMetadata = finalMeta
			sendStreamPart(ctx, parts, StreamFinish{FinishReason: errorFinishReason(), Usage: state.buildUsage(latestRawUsage, m.provider), ProviderMetadata: finalMeta})
			return false
		}

		if streamExtractor != nil {
			streamExtractor.ProcessChunk(rawCopy, cloneDecodedMap(decodedMap))
		}

		if chunk.Error != nil {
			state.fatal = true
			if !sendStreamPart(ctx, parts, StreamError{Err: APIError{Message: chunk.Error.Message, Type: chunk.Error.Type, Param: chunk.Error.Param, Code: chunk.Error.Code}}) {
				return false
			}
			finalMeta := state.buildMetadata(m.provider.name, m.provider.metadataExtractor, streamExtractor, m.provider.convertUsage)
			sresp.ProviderMetadata = finalMeta
			sendStreamPart(ctx, parts, StreamFinish{FinishReason: errorFinishReason(), Usage: state.buildUsage(latestRawUsage, m.provider), ProviderMetadata: finalMeta})
			return false
		}

		hasCreated := chunk.Created != nil && *chunk.Created != 0
		if !state.metadataSent && (chunk.ID != "" || chunk.Model != "" || hasCreated) {
			state.metadataSent = true
			id := chunk.ID
			model := chunk.Model
			sresp.ID = id
			sresp.ModelID = model
			if hasCreated {
				ts := time.Unix(*chunk.Created, 0)
				sresp.Timestamp = &ts
				if !sendStreamPart(ctx, parts, StreamResponseMetadata{ID: id, ModelID: model, Timestamp: &ts}) {
					return false
				}
			} else {
				if !sendStreamPart(ctx, parts, StreamResponseMetadata{ID: id, ModelID: model}) {
					return false
				}
			}
		}

		if len(chunk.Usage) > 0 && strings.TrimSpace(string(chunk.Usage)) != "null" {
			var usageShape chatUsageShape
			if err := json.Unmarshal(chunk.Usage, &usageShape); err == nil {
				state.usageShape = &usageShape
				latestRawUsage = cloneRawMessage(chunk.Usage)
			}
		}

		if len(chunk.Choices) > 0 {
			choice := chunk.Choices[0]
			if choice.FinishReason != nil && *choice.FinishReason != "" {
				state.rawFinishReason = *choice.FinishReason
				state.finishSeen = true
			}
			if !m.processChatStreamDelta(ctx, parts, state, choice.Delta) {
				return false
			}
		}
		return true
	})

	if state.fatal || ctx.Err() != nil {
		return
	}

	if !state.flushStreamState(ctx, parts) {
		return
	}
	if state.finishReason.Unified != "error" {
		if !state.finishSeen {
			// The stream ended without a finish reason: it was truncated,
			// so it must not be reported as a successful finish. Erroring
			// here is intentional and matches upstream openai-compatible
			// behavior (vercel/ai d68139c3).
			if !sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: "Stream ended without a finish reason."}}) {
				return
			}
			state.finishReason = errorFinishReason()
		} else {
			state.finishReason = finishReasonFromOpenAIWithRefusal(state.rawFinishReason, state.hasRefusal)
		}
	}
	finalMeta := state.buildMetadata(m.provider.name, m.provider.metadataExtractor, streamExtractor, m.provider.convertUsage)
	sresp.ProviderMetadata = finalMeta
	sendStreamPart(ctx, parts, StreamFinish{
		FinishReason:     state.finishReason,
		Usage:            state.buildUsage(latestRawUsage, m.provider),
		ProviderMetadata: finalMeta,
	})
}

type chatStreamState struct {
	reasoningActive bool
	textStarted     bool
	hasRefusal      bool
	rawFinishReason string
	finishReason    FinishReason
	finishSeen      bool
	metadataSent    bool
	toolTracker     *chatStreamToolTracker
	providerOptions ProviderOptions
	usageShape      *chatUsageShape
	metadataKey     string
	fatal           bool
}

func (s *chatStreamState) buildUsage(latestRaw json.RawMessage, provider *openAICompatibleProvider) Usage {
	var u *OpenAICompatibleTokenUsage
	if s.usageShape != nil {
		u = s.usageShape.toPublic()
		if u != nil {
			u.Raw = cloneRawMessage(latestRaw)
		}
	}
	converted := defaultChatUsage(u)
	if u != nil && provider.convertUsage != nil {
		converted = provider.convertUsage(*u)
	}
	return converted
}

func (s *chatStreamState) buildMetadata(name string, extractor MetadataExtractor, streamExtractor StreamMetadataExtractor, convertUsage func(OpenAICompatibleTokenUsage) Usage) ProviderMetadata {
	var u *OpenAICompatibleTokenUsage
	if s.usageShape != nil {
		u = s.usageShape.toPublic()
	}
	metadata := predictionTokenMetadata(name, s.providerOptions, u)
	if streamExtractor != nil {
		build := streamExtractor.BuildMetadata()
		mergeProviderMetadata(metadata, build)
	}
	return metadata
}

func (s *chatStreamState) flushStreamState(ctx context.Context, parts chan<- StreamPart) bool {
	if s.reasoningActive {
		if !sendStreamPart(ctx, parts, StreamReasoningEnd{ID: "reasoning-0"}) {
			return false
		}
		s.reasoningActive = false
	}
	if s.textStarted {
		if !sendStreamPart(ctx, parts, StreamTextEnd{ID: "txt-0"}) {
			return false
		}
		s.textStarted = false
	}
	for _, tool := range s.toolTracker.orderedCalls() {
		if tool.Finished {
			continue
		}
		tool.Finished = true
		if tool.Name == "" {
			if !sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: "Expected 'function.name' to be a string."}}) {
				return false
			}
			s.finishReason = errorFinishReason()
			continue
		}
		if !sendStreamPart(ctx, parts, StreamToolInputStart{ID: tool.ID, ToolName: tool.Name}) {
			return false
		}
		input := tool.Args.String()
		if input == "" || json.Valid([]byte(input)) {
			if input == "" {
				input = "{}"
			}
			if tool.Args.Len() > 0 {
				if !sendStreamPart(ctx, parts, StreamToolInputDelta{ID: tool.ID, Delta: tool.Args.String()}) {
					return false
				}
			}
			if !sendStreamPart(ctx, parts, StreamToolInputEnd{ID: tool.ID}) {
				return false
			}
			toolMetadata := ProviderMetadata(nil)
			if tool.ThoughtSig != nil {
				toolMetadata = ProviderMetadata{s.metadataKey: map[string]any{"thoughtSignature": *tool.ThoughtSig}}
			}
			if !sendStreamPart(ctx, parts, StreamToolCall{ToolCallContent: ToolCallContent{
				ToolCallID:       tool.ID,
				ToolName:         tool.Name,
				Input:            json.RawMessage(input),
				ProviderMetadata: toolMetadata,
			}}) {
				return false
			}
			continue
		}
		// The accumulation never became valid JSON (truncated input or
		// trailing garbage): surface an error instead of executing it.
		if !sendStreamPart(ctx, parts, StreamToolInputEnd{ID: tool.ID}) {
			return false
		}
		if !sendStreamPart(ctx, parts, StreamError{Err: InvalidResponseDataError{Message: "Invalid tool call arguments JSON.", Data: input}}) {
			return false
		}
		s.finishReason = errorFinishReason()
	}
	return true
}

func (m *openAICompatibleChatLanguageModel) processChatStreamDelta(ctx context.Context, parts chan<- StreamPart, state *chatStreamState, delta chatStreamDelta) bool {
	reasoning := delta.ReasoningContent
	if reasoning == "" {
		reasoning = delta.Reasoning
	}
	deltaText, deltaThinking, _ := parseChatContentValue(delta.Content)
	// Unrecognized delta shapes are dropped: the stream protocol has no
	// mid-stream warning channel (only the non-streaming parse warns).
	reasoning += deltaThinking
	refusal := parseRefusalValue(delta.Refusal)

	if reasoning != "" {
		if state.textStarted {
			if !sendStreamPart(ctx, parts, StreamTextEnd{ID: "txt-0"}) {
				return false
			}
			state.textStarted = false
		}
		if !state.reasoningActive {
			state.reasoningActive = true
			if !sendStreamPart(ctx, parts, StreamReasoningStart{ID: "reasoning-0"}) {
				return false
			}
		}
		if !sendStreamPart(ctx, parts, StreamReasoningDelta{ID: "reasoning-0", Text: reasoning}) {
			return false
		}
	}

	if deltaText != "" {
		if state.reasoningActive {
			if !sendStreamPart(ctx, parts, StreamReasoningEnd{ID: "reasoning-0"}) {
				return false
			}
			state.reasoningActive = false
		}
		if !state.textStarted {
			state.textStarted = true
			if !sendStreamPart(ctx, parts, StreamTextStart{ID: "txt-0"}) {
				return false
			}
		}
		if !sendStreamPart(ctx, parts, StreamTextDelta{ID: "txt-0", Text: deltaText}) {
			return false
		}
	}

	if refusal != "" {
		state.hasRefusal = true
		if state.reasoningActive {
			if !sendStreamPart(ctx, parts, StreamReasoningEnd{ID: "reasoning-0"}) {
				return false
			}
			state.reasoningActive = false
		}
		if !state.textStarted {
			state.textStarted = true
			if !sendStreamPart(ctx, parts, StreamTextStart{ID: "txt-0"}) {
				return false
			}
		}
		if !sendStreamPart(ctx, parts, StreamTextDelta{ID: "txt-0", Text: refusal}) {
			return false
		}
	}

	if len(delta.ToolCalls) > 0 {
		if state.reasoningActive {
			if !sendStreamPart(ctx, parts, StreamReasoningEnd{ID: "reasoning-0"}) {
				return false
			}
			state.reasoningActive = false
		}
	}

	for _, tc := range delta.ToolCalls {
		// Buffer only: a prefix that parses as JSON today may still
		// be followed by more fragments (or garbage), so the
		// ToolCall is finalized only at flush. Emitting mid-stream
		// would execute a truncated input while later fragments
		// are dropped.
		state.toolTracker.applyDelta(tc)
	}
	return true
}

func cloneDecodedMap(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}
