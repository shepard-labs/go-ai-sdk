package openai

import (
	"context"
	"encoding/json"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

// responsesStreamState holds the rolling state of a Responses stream.
type responsesStreamState struct {
	metadataSent bool
	finishReason FinishReason
	text         map[string]*responsesTextAccum
	tools        map[string]*responsesToolAccum
	reasoning    map[string]*responsesReasonAccum
	approvals    map[string]*responsesApprovalAccum
	usage        *Usage
	annotations  map[string][]map[string]any
	finishMeta   ProviderMetadata
	hasToolCall  bool
	hasRefusal   bool
	// errLatched records that an error finish reason was latched and must not
	// be overwritten by a later completed/stop event.
	errLatched bool
	// store is the per-stream Store option (nil means server default true).
	store *bool
	// closedTools tracks item IDs whose tool input/call already closed (e.g.
	// via code_interpreter_call_code.done) so output_item.done does not emit
	// a duplicate tool call.
	closedTools map[string]bool
	// Retrieval source tracking for annotation fallback deduplication.
	seenSourceURLs       map[string]bool
	seenFileIDs          map[string]bool
	hasWebSearchSources  bool
	hasFileSearchSources bool
	// fallbackAnnotations holds url_citation / file_citation annotations
	// whose SourceContent fallback is decided once retrieval sources are known.
	fallbackAnnotations []map[string]any
}

func (state *responsesStreamState) latchErrorFinish(fr FinishReason) {
	state.finishReason = fr
	state.errLatched = true
}

type responsesApprovalAccum struct {
	approvalID string
	toolCallID string
}

type responsesTextAccum struct {
	id               string
	text             strings.Builder
	phase            string
	annotations      []map[string]any
	refusalDeltaSeen bool
}

type responsesToolAccum struct {
	id               string
	callID           string
	input            strings.Builder
	toolName         string
	itemType         string
	containerID      string
	providerExecuted bool
	started          bool
	hasDiff          bool
	async            *bool
}

func (acc *responsesToolAccum) inputID() string {
	if acc.callID != "" {
		return acc.callID
	}
	return acc.id
}

type responsesReasonAccum struct {
	id          string
	text        strings.Builder
	encrypted   string
	active      bool
	canConclude bool
}

func newResponsesStreamState() *responsesStreamState {
	return &responsesStreamState{
		finishReason:   FinishReason{Unified: "interrupted"},
		text:           map[string]*responsesTextAccum{},
		tools:          map[string]*responsesToolAccum{},
		reasoning:      map[string]*responsesReasonAccum{},
		approvals:      map[string]*responsesApprovalAccum{},
		annotations:    map[string][]map[string]any{},
		closedTools:    map[string]bool{},
		seenSourceURLs: map[string]bool{},
		seenFileIDs:    map[string]bool{},
	}
}

// responsesAccumKey returns the canonical map key for a Responses stream
// accumulator: the output_index when present, otherwise the item id (or
// the fallback when both are absent).
func responsesAccumKey(outputIndex *int, itemID, fallback string) string {
	if outputIndex != nil {
		return "index:" + strconv.Itoa(*outputIndex)
	}
	if itemID != "" {
		return "id:" + itemID
	}
	return "id:" + fallback
}

// responsesAccumRotated reports whether an accumulator stored under an
// output_index key now faces an event for a different item id: the index
// was reused and the old accumulator must be closed first.
func responsesAccumRotated(storedID, eventID string) bool {
	return storedID != "" && eventID != "" && storedID != eventID
}

// responsesDisplayID returns the id to surface in stream parts, falling
// back when the accumulator never learned its item id.
func responsesDisplayID(storedID, fallback string) string {
	if storedID != "" {
		return storedID
	}
	return fallback
}

// lookupResponsesTextAccum finds the text accumulator for an event by its
// canonical key, falling back to an item-id scan for events that omit
// output_index. It returns the key to store under on a miss.
func lookupResponsesTextAccum(state *responsesStreamState, outputIndex *int, itemID, fallback string) (string, *responsesTextAccum, bool) {
	key := responsesAccumKey(outputIndex, itemID, fallback)
	if acc, ok := state.text[key]; ok {
		return key, acc, true
	}
	if itemID != "" {
		for k, acc := range state.text {
			if acc.id == itemID {
				return k, acc, true
			}
		}
	}
	return key, nil, false
}

// lookupResponsesToolAccum finds the tool accumulator for an event by its
// canonical key, falling back to an item-id scan for events that omit
// output_index. It returns the key to store under on a miss.
func lookupResponsesToolAccum(state *responsesStreamState, outputIndex *int, itemID string) (string, *responsesToolAccum, bool) {
	key := responsesAccumKey(outputIndex, itemID, "")
	if acc, ok := state.tools[key]; ok {
		return key, acc, true
	}
	if itemID != "" {
		for k, acc := range state.tools {
			if acc.id == itemID {
				return k, acc, true
			}
		}
	}
	return key, nil, false
}

// lookupResponsesReasoningAccum finds the reasoning accumulator for an
// event by its canonical key, falling back to an item-id scan for events
// that omit output_index. It returns the key to store under on a miss.
func lookupResponsesReasoningAccum(state *responsesStreamState, outputIndex *int, itemID, fallback string) (string, *responsesReasonAccum, bool) {
	key := responsesAccumKey(outputIndex, itemID, fallback)
	if acc, ok := state.reasoning[key]; ok {
		return key, acc, true
	}
	if itemID != "" {
		for k, acc := range state.reasoning {
			if acc.id == itemID {
				return k, acc, true
			}
		}
	}
	return key, nil, false
}

// textAccumForDelta returns the text accumulator for a delta event,
// closing and replacing it first when the output_index was reused with a
// new item id.
func textAccumForDelta(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent) *responsesTextAccum {
	key, acc, ok := lookupResponsesTextAccum(state, event.OutputIndex, event.ItemID, "txt-0")
	if ok && responsesAccumRotated(acc.id, event.ItemID) {
		closeResponsesTextAccum(parts, state, key)
		ok = false
	}
	if ok {
		if acc.id == "" && event.ItemID != "" {
			acc.id = event.ItemID
		}
		return acc
	}
	acc = &responsesTextAccum{id: event.ItemID}
	state.text[key] = acc
	return acc
}

// toolAccumForDelta returns the tool accumulator for a delta event,
// closing and replacing it first when the output_index was reused with a
// new item id. defaultName applies when the event carries no name.
func toolAccumForDelta(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent, defaultName string) *responsesToolAccum {
	key, acc, ok := lookupResponsesToolAccum(state, event.OutputIndex, event.ItemID)
	if ok && responsesAccumRotated(acc.id, event.ItemID) {
		closeResponsesToolAccum(parts, state, key, nil)
		ok = false
	}
	if ok {
		if acc.id == "" && event.ItemID != "" {
			acc.id = event.ItemID
		}
		if acc.callID == "" {
			if event.CallID != "" {
				acc.callID = event.CallID
			} else {
				acc.callID = acc.id
			}
		}
		if event.Name != "" && acc.toolName == "" {
			acc.toolName = event.Name
		}
		// Lazily emit Start once the tool name is known, so deltas that
		// arrived before output_item.added are still surfaced.
		if !acc.started && acc.toolName != "" {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
		return acc
	}
	name := event.Name
	if name == "" {
		name = defaultName
	}
	callID := event.CallID
	if callID == "" {
		callID = event.ItemID
	}
	acc = &responsesToolAccum{id: event.ItemID, callID: callID, toolName: name}
	state.tools[key] = acc
	return acc
}

// reasoningAccumForDelta returns the reasoning accumulator for a delta
// event, closing and replacing it first when the output_index was reused
// with a new item id.
func reasoningAccumForDelta(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent) *responsesReasonAccum {
	key, acc, ok := lookupResponsesReasoningAccum(state, event.OutputIndex, event.ItemID, "reasoning-0")
	if ok && responsesAccumRotated(acc.id, event.ItemID) {
		closeResponsesReasoningAccum(parts, state, key)
		ok = false
	}
	if ok {
		if acc.id == "" && event.ItemID != "" {
			acc.id = event.ItemID
		}
		return acc
	}
	acc = &responsesReasonAccum{id: event.ItemID, active: true}
	state.reasoning[key] = acc
	return acc
}

func responsesTextEndMetadata(acc *responsesTextAccum, fallbackItemID, fallbackPhase string) ProviderMetadata {
	endPM := ProviderMetadata{}
	om := map[string]any{}
	itemID := acc.id
	if itemID == "" {
		itemID = fallbackItemID
	}
	if itemID != "" {
		om["itemId"] = itemID
	}
	phase := acc.phase
	if phase == "" {
		phase = fallbackPhase
	}
	if phase != "" {
		om["phase"] = phase
	}
	if len(acc.annotations) > 0 {
		om["annotations"] = acc.annotations
	}
	if len(om) > 0 {
		endPM["openai"] = om
	}
	return endPM
}

// closeResponsesTextAccum emits the end part for a text accumulator and
// removes it. It is a no-op when the key holds nothing.
func closeResponsesTextAccum(parts chan<- StreamPart, state *responsesStreamState, key string) {
	acc, ok := state.text[key]
	if !ok {
		return
	}
	delete(state.text, key)
	parts <- StreamTextEnd{ID: responsesDisplayID(acc.id, "txt-0"), ProviderMetadata: responsesTextEndMetadata(acc, "", "")}
}

func buildResponsesStreamToolMetadata(acc *responsesToolAccum, item map[string]any) ProviderMetadata {
	om := map[string]any{}
	itemID := ""
	if item != nil {
		itemID, _ = item["id"].(string)
	}
	if itemID == "" {
		itemID = acc.id
	}
	if itemID != "" {
		om["itemId"] = itemID
	}
	if item != nil {
		if av, ok := item["async"].(bool); ok {
			om["async"] = av
		} else if acc.async != nil {
			om["async"] = *acc.async
		}
		if ns, ok := item["namespace"].(string); ok && ns != "" {
			om["namespace"] = ns
		}
		if caller := mapResponseToolCaller(item["caller"]); caller != nil {
			om["caller"] = caller
		}
	} else if acc.async != nil {
		om["async"] = *acc.async
	}
	if len(om) == 0 {
		return nil
	}
	return ProviderMetadata{"openai": om}
}

// closeResponsesToolAccum finalizes a tool accumulator and removes it. It
// is a no-op when the key holds nothing. Function tool input must be valid
// JSON (empty coerced to "{}"); custom tool input is JSON-encoded as a string.
func closeResponsesToolAccum(parts chan<- StreamPart, state *responsesStreamState, key string, extraPM ProviderMetadata) {
	acc, ok := state.tools[key]
	if !ok {
		return
	}
	delete(state.tools, key)
	id := acc.inputID()
	if id == "" {
		return
	}
	input := acc.input.String()
	embed := ToolCallContentEmbed{
		ToolCallID:       id,
		ToolName:         acc.toolName,
		ProviderMetadata: buildResponsesStreamToolMetadata(acc, nil),
	}
	if extraPM != nil {
		embed.ProviderMetadata = extraPM
	}
	parts <- StreamToolInputEnd{ID: id}
	if acc.itemType == "custom_tool_call" {
		b, _ := json.Marshal(input)
		embed.Input = b
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{ToolCallContentEmbed: embed}}
		return
	}
	switch acc.itemType {
	case "code_interpreter_call":
		b, _ := json.Marshal(map[string]any{"code": input, "containerId": acc.containerID})
		embed.Input = b
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     acc.providerExecuted,
		}}
		return
	case "web_search_call", "file_search_call", "image_generation_call":
		embed.Input = json.RawMessage("{}")
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     acc.providerExecuted,
		}}
		return
	}
	if input != "" && !json.Valid([]byte(input)) {
		parts <- StreamError{Err: InvalidResponseDataError{Message: "Invalid tool call arguments JSON.", Data: input}}
		state.latchErrorFinish(errorFinishReason())
		return
	}
	if input == "" {
		input = "{}"
	}
	embed.Input = json.RawMessage(input)
	parts <- StreamToolCall{ToolCallContent: ToolCallContent{
		ToolCallContentEmbed: embed,
		ProviderExecuted:     acc.providerExecuted,
	}}
}

// closeResponsesReasoningAccum emits the end part for a reasoning
// accumulator and removes it. It is a no-op when the key holds nothing.
func closeResponsesReasoningAccum(parts chan<- StreamPart, state *responsesStreamState, key string) {
	acc, ok := state.reasoning[key]
	if !ok {
		return
	}
	delete(state.reasoning, key)
	endPM := ProviderMetadata{}
	om := map[string]any{}
	if acc.id != "" {
		om["itemId"] = acc.id
	}
	if acc.encrypted != "" {
		om["reasoningEncryptedContent"] = acc.encrypted
	}
	if len(om) > 0 {
		endPM["openai"] = om
	}
	parts <- StreamReasoningEnd{ID: responsesDisplayID(acc.id, "reasoning-0"), ProviderMetadata: endPM}
}

// runResponsesStream drives a Responses API SSE stream, translating events
// into StreamPart messages.
func (m *openaiResponsesModel) runResponsesStream(
	ctx context.Context,
	resp *httpStreamResponse,
	parts chan<- StreamPart,
	sresp *StreamResponse,
	warnings []Warning,
	opts ResponsesStreamOptions,
) {
	defer close(parts)
	defer resp.Body.Close()
	parts <- StreamStart{Warnings: warnings}
	headers := resp.Headers.Clone()
	sresp.Headers = headers

	state := newResponsesStreamState()
	state.store = opts.Store
	if state.store == nil {
		// Legacy read-only fallback for tests that set m.store directly;
		// DoStream never writes m.store so concurrent streams never race.
		state.store = m.store
	}
	processErr := processSSEStream(resp.Body, func(raw []byte) bool {
		select {
		case <-ctx.Done():
			return false
		default:
		}
		if opts.IncludeRawChunks {
			parts <- StreamRaw{Raw: append([]byte(nil), raw...)}
		}
		// A Chat Completions SSE chunk sent to the Responses parser
		// (choices-shaped, no Responses "type") would otherwise match no
		// case and surface as a generic unknown-event error. Fail fast
		// with an actionable wrong-surface error instead.
		if isChoicesShapedChunk(raw) {
			parts <- StreamError{Err: &APICallError{
				Message: "wrong API surface: received a Chat Completions chunk (\"choices\") on a Responses stream; use the chat model instead of the responses model for Chat Completions SSE",
			}}
			state.latchErrorFinish(errorFinishReason())
			return false
		}
		var event responsesStreamEvent
		if err := json.Unmarshal(raw, &event); err != nil {
			parts <- StreamError{Err: InvalidResponseDataError{Message: err.Error(), Data: string(raw)}}
			state.latchErrorFinish(errorFinishReason())
			return false
		}
		event.Raw = string(raw)
		m.processResponsesEvent(parts, sresp, state, event)
		return true
	})
	if processErr == nil {
		processErr = ctx.Err()
	}
	if processErr != nil {
		parts <- StreamError{Err: processErr}
		return
	}

	// Close any open accumulators in deterministic key order (map
	// iteration order is random). Invalid tool input is rejected with a
	// StreamError, never executed as a tool call.
	textKeys := make([]string, 0, len(state.text))
	for k := range state.text {
		textKeys = append(textKeys, k)
	}
	sort.Strings(textKeys)
	for _, k := range textKeys {
		closeResponsesTextAccum(parts, state, k)
	}
	toolKeys := make([]string, 0, len(state.tools))
	for k := range state.tools {
		toolKeys = append(toolKeys, k)
	}
	sort.Strings(toolKeys)
	for _, k := range toolKeys {
		closeResponsesToolAccum(parts, state, k, nil)
	}
	reasoningKeys := make([]string, 0, len(state.reasoning))
	for k := range state.reasoning {
		reasoningKeys = append(reasoningKeys, k)
	}
	sort.Strings(reasoningKeys)
	for _, k := range reasoningKeys {
		closeResponsesReasoningAccum(parts, state, k)
	}
	flushResponsesAnnotationSources(parts, state)
	finalUsage := Usage{}
	if state.usage != nil {
		finalUsage = *state.usage
	}
	parts <- StreamFinish{
		FinishReason:     state.finishReason,
		Usage:            finalUsage,
		ProviderMetadata: state.finishMeta,
	}
}

// isChoicesShapedChunk reports whether a raw SSE payload is a Chat
// Completions chunk (a top-level non-empty "choices" array of objects
// carrying delta/message, with no Responses event "type") rather than a
// Responses event. Requiring an object element with delta/message avoids
// flagging null/[]/scalar choices payloads as the wrong surface.
func isChoicesShapedChunk(raw []byte) bool {
	var probe struct {
		Type    string           `json:"type"`
		Choices []map[string]any `json:"choices"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return false
	}
	if probe.Type != "" || len(probe.Choices) == 0 {
		return false
	}
	first := probe.Choices[0]
	if _, ok := first["delta"]; ok {
		return true
	}
	if _, ok := first["message"]; ok {
		return true
	}
	return false
}

// responsesStreamEvent is the union of fields a Responses API event can
// carry.
type responsesStreamEvent struct {
	Type            string                `json:"type"`
	Response        *responsesStreamResp  `json:"response"`
	Item            map[string]any        `json:"item"`
	OutputIndex     *int                  `json:"output_index"`
	ContentIndex    *int                  `json:"content_index"`
	Delta           string                `json:"delta"`
	Text            string                `json:"text"`
	Refusal         string                `json:"refusal"`
	Arguments       string                `json:"arguments"`
	ItemID          string                `json:"item_id"`
	CallID          string                `json:"call_id"`
	Name            string                `json:"name"`
	Code            string                `json:"code"`
	Output          string                `json:"output"`
	Annotation      map[string]any        `json:"annotation"`
	SummaryIndex    *int                  `json:"summary_index"`
	Encrypted       string                `json:"encrypted_content"`
	Operation       map[string]any        `json:"operation"`
	Tools           []map[string]any      `json:"tools"`
	Execution       string                `json:"execution"`
	ServerLabel     string                `json:"server_label"`
	Result          string                `json:"result"`
	PartialImageB64 string                `json:"partial_image_b64"`
	Diff            string                `json:"diff"`
	Queries         []any                 `json:"queries"`
	Results         []any                 `json:"results"`
	Error           *chatStreamErrorShape `json:"error"`
	// Raw carries the original SSE payload for error reporting. It is
	// populated by runResponsesStream after unmarshalling and is never
	// part of the wire format.
	Raw string `json:"-"`
}

type responsesStreamResp struct {
	ID                string           `json:"id"`
	Model             string           `json:"model"`
	CreatedAt         *int64           `json:"created_at"`
	Status            string           `json:"status"`
	ServiceTier       string           `json:"service_tier"`
	Usage             map[string]any   `json:"usage"`
	Output            []map[string]any `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error                  *chatStreamErrorShape `json:"error"`
	InputTransformations   any                   `json:"input_transformations"`
	PromptCacheDiagnostics any                   `json:"prompt_cache_diagnostics"`
}

func responsesStreamProviderErrorFromShape(e *chatStreamErrorShape) error {
	if e == nil {
		return nil
	}
	status, _ := openAIErrorTypeStatusCode(e.Type)
	return &StreamProviderError{
		Provider: "openai",
		Code:     e.Code,
		Message:  e.Message,
		Cause: &APICallError{
			Message: e.Message,
			Type:    e.Type,
			Param:   e.Param,
			Code:    e.Code,
			Status:  status,
		},
	}
}

// processResponsesEvent applies a single Responses SSE event.
func (m *openaiResponsesModel) processResponsesEvent(parts chan<- StreamPart, sresp *StreamResponse, state *responsesStreamState, event responsesStreamEvent) {
	switch event.Type {
	case "response.created":
		if event.Response != nil && !state.metadataSent {
			state.metadataSent = true
			if event.Response.ID != "" {
				sresp.ID = event.Response.ID
			}
			if event.Response.Model != "" {
				sresp.ModelID = event.Response.Model
			}
			if event.Response.CreatedAt != nil {
				ts := time.Unix(*event.Response.CreatedAt, 0)
				sresp.Timestamp = &ts
			}
			parts <- StreamResponseMetadata{ID: sresp.ID, ModelID: sresp.ModelID, Timestamp: sresp.Timestamp}
		}
	case "response.output_item.added":
		handleResponsesItemAdded(parts, state, event)
	case "response.output_item.done":
		handleResponsesItemDone(parts, state, event)
	case "response.output_text.delta":
		acc := textAccumForDelta(parts, state, event)
		acc.text.WriteString(event.Delta)
		parts <- StreamTextDelta{ID: responsesDisplayID(acc.id, "txt-0"), Text: event.Delta}
	case "response.refusal.delta":
		state.hasRefusal = true
		acc := textAccumForDelta(parts, state, event)
		acc.refusalDeltaSeen = true
		acc.text.WriteString(event.Delta)
		parts <- StreamTextDelta{ID: responsesDisplayID(acc.id, "txt-0"), Text: event.Delta}
	case "response.refusal.done":
		// Only mark refusal state; refusal text was already streamed via
		// response.refusal.delta (and refusal.done must not emit an orphan
		// delta without a preceding start).
		state.hasRefusal = true
	case "response.reasoning_summary_text.delta":
		acc := reasoningAccumForDelta(parts, state, event)
		acc.text.WriteString(event.Delta)
		parts <- StreamReasoningDelta{ID: responsesDisplayID(acc.id, "reasoning-0"), Text: event.Delta}
	case "response.reasoning_summary_part.added":
		// A new summary part on this item allows earlier deferred
		// can-conclude parts of THIS item only to be concluded.
		if event.SummaryIndex != nil && *event.SummaryIndex > 0 {
			concludeCanConcludeReasoningForItem(parts, state, event.OutputIndex, event.ItemID)
		}
	case "response.reasoning_summary_part.done":
		// Conclusion behavior:
		//   store=true (or nil default): conclude immediately and remove the
		//     accumulator so output_item.done / EOF do not emit a second End.
		//   store=false: mark can-conclude until encrypted_content can attach.
		concludeImmediately := state.store == nil || *state.store
		key, acc, ok := lookupResponsesReasoningAccum(state, event.OutputIndex, event.ItemID, "reasoning-0")
		if !ok {
			acc = &responsesReasonAccum{id: event.ItemID, active: true}
			state.reasoning[key] = acc
		}
		if concludeImmediately {
			closeResponsesReasoningAccum(parts, state, key)
		} else {
			acc.canConclude = true
		}
	case "response.function_call_arguments.delta":
		acc := toolAccumForDelta(parts, state, event, "")
		acc.itemType = "function_call"
		acc.input.WriteString(event.Delta)
		if !acc.started && acc.toolName != "" {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
		if acc.started {
			parts <- StreamToolInputDelta{ID: acc.inputID(), Delta: event.Delta}
		}
	case "response.custom_tool_call_input.delta":
		acc := toolAccumForDelta(parts, state, event, "")
		acc.itemType = "custom_tool_call"
		acc.input.WriteString(event.Delta)
		if !acc.started && acc.toolName != "" {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
		if acc.started {
			parts <- StreamToolInputDelta{ID: acc.inputID(), Delta: event.Delta}
		}
	case "response.code_interpreter_call_code.delta":
		acc := toolAccumForDelta(parts, state, event, "code_interpreter")
		acc.itemType = "code_interpreter_call"
		acc.providerExecuted = true
		acc.input.WriteString(event.Delta)
		if !acc.started && acc.toolName != "" {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
		if acc.started {
			parts <- StreamToolInputDelta{ID: acc.inputID(), Delta: event.Delta}
		}
	case "response.code_interpreter_call_code.done":
		handleResponsesCodeDone(parts, state, event)
	case "response.image_generation_call.partial_image":
		imgResult := event.PartialImageB64
		if imgResult == "" {
			imgResult = event.Result
		}
		partial := ToolResultContent{
			ToolResultContent: openaicompatible.ToolResultContent{
				ToolCallID: event.ItemID,
				Output: openaicompatible.ToolResultOutput{
					Type:  "content",
					Value: imgResult,
				},
			},
			ToolName: "image_generation",
			ProviderMetadata: ProviderMetadata{
				"openai": map[string]any{"preliminary": true},
			},
		}
		parts <- StreamCustomPart{Kind: "image_generation.partial_image", Data: partial}
	case "response.apply_patch_call_operation_diff.delta":
		acc := toolAccumForDelta(parts, state, event, "apply_patch")
		acc.itemType = "apply_patch_call"
		acc.hasDiff = true
		escaped, _ := json.Marshal(event.Delta)
		acc.input.WriteString(event.Delta)
		if !acc.started && acc.toolName != "" {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
		if acc.started {
			parts <- StreamToolInputDelta{ID: acc.inputID(), Delta: string(escaped)}
		}
	case "response.apply_patch_call_operation_diff.done":
		// Close input on output_item.done (not here) so only one
		// StreamToolInputEnd is emitted; if no diff deltas arrived, emit the
		// diff payload carried by diff.done.
		if _, acc, ok := lookupResponsesToolAccum(state, event.OutputIndex, event.ItemID); ok {
			if !acc.hasDiff && event.Diff != "" {
				if !acc.started && acc.toolName != "" {
					parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
					acc.started = true
				}
				acc.input.WriteString(event.Diff)
				acc.hasDiff = true
				escaped, _ := json.Marshal(event.Diff)
				if acc.started {
					parts <- StreamToolInputDelta{ID: acc.inputID(), Delta: string(escaped)}
				}
			}
		}
	case "response.output_text.annotation.added":
		annType, _ := event.Annotation["type"].(string)
		if annType == "url_citation" || annType == "file_citation" {
			// Retrieval events may arrive after the annotation; defer the
			// compatibility source fallback until retrieval sources are known.
			state.fallbackAnnotations = append(state.fallbackAnnotations, event.Annotation)
		} else if src, ok := mapResponsesAnnotationSourceContent(event.Annotation); ok {
			parts <- src
		}
		// Stash on the corresponding text accumulator so the
		// StreamTextEnd can carry the full annotations list in
		// ProviderMetadata["openai"].
		key, acc, ok := lookupResponsesTextAccum(state, event.OutputIndex, event.ItemID, "")
		if ok {
			acc.annotations = append(acc.annotations, event.Annotation)
		} else if event.ItemID != "" || event.OutputIndex != nil {
			acc = &responsesTextAccum{id: event.ItemID}
			acc.annotations = append(acc.annotations, event.Annotation)
			state.text[key] = acc
		}
	case "response.completed", "response.incomplete":
		if event.Response != nil {
			// A latched error finish (unknown event type, stream
			// error, failure) is never overwritten by a later
			// completed/stop.
			if !state.errLatched {
				incompleteReason := ""
				if event.Response.IncompleteDetails != nil {
					incompleteReason = event.Response.IncompleteDetails.Reason
				}
				fr := mapResponsesIncompleteDetailsFinishReason(incompleteReason, state.hasToolCall, state.hasRefusal)
				if fr.Raw == "" {
					fr.Raw = event.Response.Status
				}
				state.finishReason = fr
			}
			if event.Response.Usage != nil {
				usage := parseResponsesUsage(event.Response.Usage)
				state.usage = &usage
			}
			// Per spec: responseId and serviceTier belong on the
			// stream-level ProviderMetadata.
			om := map[string]any{}
			if event.Response.ID != "" {
				om["responseId"] = event.Response.ID
			}
			if event.Response.ServiceTier != "" {
				om["serviceTier"] = event.Response.ServiceTier
			}
			if event.Response.InputTransformations != nil {
				om["inputTransformations"] = event.Response.InputTransformations
			}
			if event.Response.PromptCacheDiagnostics != nil {
				om["promptCacheDiagnostics"] = event.Response.PromptCacheDiagnostics
			}
			mergeResponsesFinishMetadata(state, sresp, om)
		}
		flushResponsesAnnotationSources(parts, state)
	case "response.failed":
		if event.Response != nil {
			if event.Response.Usage != nil {
				usage := parseResponsesUsage(event.Response.Usage)
				state.usage = &usage
			}
			om := map[string]any{}
			if event.Response.ID != "" {
				om["responseId"] = event.Response.ID
			}
			if event.Response.ServiceTier != "" {
				om["serviceTier"] = event.Response.ServiceTier
			}
			if event.Response.InputTransformations != nil {
				om["inputTransformations"] = event.Response.InputTransformations
			}
			if event.Response.PromptCacheDiagnostics != nil {
				om["promptCacheDiagnostics"] = event.Response.PromptCacheDiagnostics
			}
			mergeResponsesFinishMetadata(state, sresp, om)
		}
		if event.Response != nil && event.Response.Error != nil {
			parts <- StreamError{Err: responsesStreamProviderErrorFromShape(event.Response.Error)}
		} else {
			parts <- StreamError{Err: &APICallError{Message: "Responses API request failed", Status: 400}}
		}
		state.latchErrorFinish(FinishReason{Unified: "error", Raw: "error"})
	case "error":
		if event.Error != nil {
			// Per spec: a stream-level error event surfaces as a
			// StreamProviderError wrapping an APICallError with a
			// derived status code from the error type.
			parts <- StreamError{Err: responsesStreamProviderErrorFromShape(event.Error)}
		}
		state.latchErrorFinish(errorFinishReason())

	// Known OpenAI lifecycle / progress events: explicitly ignored so they
	// do not fall into default and emit spurious StreamError parts.
	case "response.in_progress",
		"response.queued",
		"response.content_part.added",
		"response.content_part.done",
		"response.output_text.done",
		"response.reasoning_summary_text.done",
		"response.function_call_arguments.done",
		"response.custom_tool_call_input.done",
		"response.web_search_call.in_progress",
		"response.web_search_call.searching",
		"response.web_search_call.completed",
		"response.file_search_call.in_progress",
		"response.file_search_call.searching",
		"response.file_search_call.completed",
		"response.code_interpreter_call.in_progress",
		"response.code_interpreter_call.interpreting",
		"response.code_interpreter_call.completed",
		"response.image_generation_call.in_progress",
		"response.image_generation_call.generating",
		"response.image_generation_call.completed",
		"response.mcp_call.in_progress",
		"response.mcp_call.completed",
		"response.mcp_call.failed",
		"response.mcp_call_arguments.delta",
		"response.mcp_call_arguments.done",
		"response.mcp_list_tools.in_progress",
		"response.mcp_list_tools.completed",
		"response.mcp_list_tools.failed",
		"response.shell_call.in_progress",
		"response.shell_call.completed",
		"response.apply_patch_call.in_progress",
		"response.apply_patch_call.completed",
		"response.tool_search_call.in_progress",
		"response.tool_search_call.completed":
		// No-op lifecycle event.
	default:
		// Unknown event types must surface instead of being silently
		// dropped. The stream continues, but the error finish latches:
		// a later completed/stop must not overwrite it.
		parts <- StreamError{Err: InvalidResponseDataError{
			Message: "Unknown event type " + strconv.Quote(event.Type),
			Data:    event.Raw,
		}}
		state.latchErrorFinish(errorFinishReason())
	}
}

// mapResponsesAnnotationSourceContent maps an annotation to a SourceContent.
func mapResponsesAnnotationSourceContent(ann map[string]any) (SourceContent, bool) {
	if ann == nil {
		return SourceContent{}, false
	}
	annType, _ := ann["type"].(string)
	switch annType {
	case "url_citation":
		urlStr, _ := ann["url"].(string)
		title, _ := ann["title"].(string)
		id, _ := ann["id"].(string)
		if id == "" {
			id = urlStr
		}
		return SourceContent{SourceType: "url", ID: id, URL: urlStr, Title: title}, urlStr != "" || id != ""
	case "file_citation", "container_file_citation", "file_path":
		fileID, _ := ann["file_id"].(string)
		filename, _ := ann["filename"].(string)
		if annType == "file_path" || filename == "" {
			filename = fileID
		}
		id, _ := ann["id"].(string)
		if id == "" {
			id = fileID
		}
		if id == "" {
			id = filename
		}
		return SourceContent{SourceType: "document", ID: id, Title: filename}, id != "" || filename != ""
	}
	return SourceContent{}, false
}

// flushResponsesAnnotationSources emits deferred citation fallback sources
// for categories where retrieval sources were absent.
func flushResponsesAnnotationSources(parts chan<- StreamPart, state *responsesStreamState) {
	if len(state.fallbackAnnotations) == 0 {
		return
	}
	pending := state.fallbackAnnotations
	state.fallbackAnnotations = nil
	for _, ann := range pending {
		annType, _ := ann["type"].(string)
		if annType == "url_citation" {
			if state.hasWebSearchSources {
				continue
			}
			src, ok := mapResponsesAnnotationSourceContent(ann)
			if !ok || (src.URL != "" && state.seenSourceURLs[src.URL]) {
				continue
			}
			if src.URL != "" {
				state.seenSourceURLs[src.URL] = true
			}
			parts <- src
		} else if annType == "file_citation" {
			if state.hasFileSearchSources {
				continue
			}
			src, ok := mapResponsesAnnotationSourceContent(ann)
			if !ok || (src.ID != "" && state.seenFileIDs[src.ID]) {
				continue
			}
			if src.ID != "" {
				state.seenFileIDs[src.ID] = true
			}
			parts <- src
		}
	}
}

func responsesStreamCanonicalToolName(itemType string, item map[string]any) string {
	switch itemType {
	case "function_call", "custom_tool_call":
		if n, ok := item["name"].(string); ok && n != "" {
			return n
		}
		return itemType
	case "web_search_call":
		return "web_search"
	case "file_search_call":
		return "file_search"
	case "image_generation_call":
		return "image_generation"
	case "code_interpreter_call":
		return "code_interpreter"
	case "mcp_call":
		return "mcp"
	case "local_shell_call":
		return "local_shell"
	case "shell_call":
		return "shell"
	case "apply_patch_call":
		return "apply_patch"
	case "tool_search_call":
		return "tool_search"
	default:
		return itemType
	}
}

// handleResponsesItemAdded handles the output_item.added event.
func handleResponsesItemAdded(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent) {
	if event.Item == nil {
		return
	}
	t, _ := event.Item["type"].(string)
	if responsesItemIsClientToolCall(event.Item) {
		state.hasToolCall = true
	}
	id, _ := event.Item["id"].(string)
	key := responsesAccumKey(event.OutputIndex, id, "")
	switch t {
	case "compaction":
		// Compaction items are emitted as a single StreamCustomPart on
		// output_item.added; the corresponding .done is a no-op (per
		// spec).
		encrypted, _ := event.Item["encrypted_content"].(string)
		parts <- StreamCustomPart{Kind: "openai.compaction", Data: map[string]any{
			"id":                id,
			"encrypted_content": encrypted,
		}}
		return
	case "message":
		phase, _ := event.Item["phase"].(string)
		// A reused output_index with a new item id closes the previous
		// accumulator before the new one starts.
		if acc, ok := state.text[key]; ok && responsesAccumRotated(acc.id, id) {
			closeResponsesTextAccum(parts, state, key)
		}
		state.text[key] = &responsesTextAccum{id: id, phase: phase}
		startPM := ProviderMetadata{}
		om := map[string]any{}
		if id != "" {
			om["itemId"] = id
		}
		if phase != "" {
			om["phase"] = phase
		}
		if len(om) > 0 {
			startPM["openai"] = om
		}
		parts <- StreamTextStart{ID: id, ProviderMetadata: startPM}
	case "reasoning":
		encrypted, _ := event.Item["encrypted_content"].(string)
		if acc, ok := state.reasoning[key]; ok && responsesAccumRotated(acc.id, id) {
			closeResponsesReasoningAccum(parts, state, key)
		}
		state.reasoning[key] = &responsesReasonAccum{id: id, active: true, encrypted: encrypted}
		startPM := ProviderMetadata{}
		om := map[string]any{}
		if id != "" {
			om["itemId"] = id
		}
		if encrypted != "" {
			om["reasoningEncryptedContent"] = encrypted
		}
		if len(om) > 0 {
			startPM["openai"] = om
		}
		parts <- StreamReasoningStart{ID: id, ProviderMetadata: startPM}
	case "mcp_approval_request":
		toolCallID := "mcp-approval-" + id
		state.approvals[id] = &responsesApprovalAccum{approvalID: id, toolCallID: toolCallID}
		name, _ := event.Item["name"].(string)
		serverLabel, _ := event.Item["server_label"].(string)
		args, _ := event.Item["arguments"].(string)
		inputBytes, _ := json.Marshal(map[string]any{
			"arguments":    args,
			"name":         name,
			"server_label": serverLabel,
		})
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: ToolCallContentEmbed{
				ToolCallID: toolCallID,
				ToolName:   "mcp",
				Input:      inputBytes,
				ProviderMetadata: ProviderMetadata{
					"openai": map[string]any{
						"approvalRequestId": id,
					},
				},
			},
			ProviderExecuted: true,
			Dynamic:          true,
		}}
		parts <- StreamToolApprovalRequest{ApprovalID: id, ToolCallID: toolCallID}
	case "function_call", "custom_tool_call", "local_shell_call", "shell_call", "apply_patch_call", "mcp_call", "tool_search_call", "web_search_call", "file_search_call", "image_generation_call", "code_interpreter_call":
		toolName := responsesStreamCanonicalToolName(t, event.Item)
		itemCallID, _ := event.Item["call_id"].(string)
		// If deltas arrived before the item.added (no name yet), keep
		// the buffered accumulator; just update the name and emit the
		// start (plus the buffered deltas).
		acc, exists := state.tools[key]
		if exists && responsesAccumRotated(acc.id, id) {
			closeResponsesToolAccum(parts, state, key, nil)
			acc, exists = state.tools[key]
		}
		if !exists {
			callID := itemCallID
			if callID == "" {
				callID = id
			}
			acc = &responsesToolAccum{id: id, callID: callID, toolName: toolName, itemType: t}
			state.tools[key] = acc
		} else {
			if acc.id == "" && id != "" {
				acc.id = id
			}
			if itemCallID != "" {
				acc.callID = itemCallID
			} else if acc.callID == "" {
				acc.callID = id
			}
			if toolName != "" && (acc.toolName == "" || acc.toolName == t) {
				acc.toolName = toolName
			}
			if acc.itemType == "" {
				acc.itemType = t
			}
		}
		switch t {
		case "web_search_call", "file_search_call", "image_generation_call", "code_interpreter_call", "mcp_call":
			acc.providerExecuted = true
		case "tool_search_call":
			execution, _ := event.Item["execution"].(string)
			acc.providerExecuted = execution == "server" || itemCallID == ""
		case "shell_call":
			if action, ok := event.Item["action"].(map[string]any); ok {
				_, acc.providerExecuted = action["container_id"]
			}
		}
		if cid, ok := event.Item["container_id"].(string); ok && cid != "" {
			acc.containerID = cid
		}
		if av, ok := event.Item["async"].(bool); ok {
			acc.async = &av
		}
		if !acc.started {
			parts <- StreamToolInputStart{ID: acc.inputID(), ToolName: acc.toolName}
			acc.started = true
		}
	}
}

func lookupOrCreateToolAccumForDone(state *responsesStreamState, event responsesStreamEvent, t, id string) (string, *responsesToolAccum, bool) {
	key, acc, ok := lookupResponsesToolAccum(state, event.OutputIndex, id)
	if ok {
		return key, acc, true
	}
	toolName := responsesStreamCanonicalToolName(t, event.Item)
	itemCallID, _ := event.Item["call_id"].(string)
	callID := itemCallID
	if callID == "" {
		callID = id
	}
	acc = &responsesToolAccum{
		id:       id,
		callID:   callID,
		toolName: toolName,
		itemType: t,
	}
	state.tools[key] = acc
	return key, acc, false
}

func markResponsesToolClosed(state *responsesStreamState, id string) {
	if id != "" {
		state.closedTools[id] = true
	}
}

func handleResponsesCodeDone(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent) {
	if event.ItemID != "" && state.closedTools[event.ItemID] {
		return
	}
	key, acc, ok := lookupResponsesToolAccum(state, event.OutputIndex, event.ItemID)
	if !ok {
		callID := event.CallID
		if callID == "" {
			callID = event.ItemID
		}
		acc = &responsesToolAccum{
			id:               event.ItemID,
			callID:           callID,
			toolName:         "code_interpreter",
			itemType:         "code_interpreter_call",
			providerExecuted: true,
		}
		state.tools[key] = acc
	}
	code := event.Code
	if code == "" {
		code = acc.input.String()
	}
	containerID := acc.containerID
	callID := acc.inputID()
	if callID == "" {
		return
	}
	if !acc.started {
		parts <- StreamToolInputStart{ID: callID, ToolName: "code_interpreter"}
		acc.started = true
	}
	parts <- StreamToolInputEnd{ID: callID}
	inputBytes, _ := json.Marshal(map[string]any{"code": code, "containerId": containerID})
	embed := ToolCallContentEmbed{
		ToolCallID: callID,
		ToolName:   "code_interpreter",
		Input:      inputBytes,
	}
	if itemID := responsesDisplayID(acc.id, event.ItemID); itemID != "" {
		embed.ProviderMetadata = ProviderMetadata{"openai": map[string]any{"itemId": itemID}}
		markResponsesToolClosed(state, itemID)
	}
	delete(state.tools, key)
	parts <- StreamToolCall{ToolCallContent: ToolCallContent{
		ToolCallContentEmbed: embed,
		ProviderExecuted:     true,
	}}
}

// handleResponsesItemDone handles the output_item.done event.
func handleResponsesItemDone(parts chan<- StreamPart, state *responsesStreamState, event responsesStreamEvent) {
	if event.Item == nil {
		return
	}
	t, _ := event.Item["type"].(string)
	if responsesItemIsClientToolCall(event.Item) {
		state.hasToolCall = true
	}
	id, _ := event.Item["id"].(string)
	if t != "message" && t != "reasoning" && t != "mcp_approval_request" && id != "" && state.closedTools[id] {
		return
	}
	switch t {
	case "message":
		// The lookup key is the actual key holding the accumulator
		// (canonical index key or a scanned item-id match), so a
		// done without output_index still closes index-keyed state.
		key, acc, ok := lookupResponsesTextAccum(state, event.OutputIndex, id, "")
		phase, _ := event.Item["phase"].(string)
		endPM := ProviderMetadata{}
		endID := responsesDisplayID(id, "txt-0")
		if ok && acc != nil {
			if acc.id == "" && id != "" {
				acc.id = id
			}
			endID = responsesDisplayID(acc.id, "txt-0")
			endPM = responsesTextEndMetadata(acc, id, phase)
			delete(state.text, key)
		} else {
			om := map[string]any{}
			if id != "" {
				om["itemId"] = id
			}
			if phase != "" {
				om["phase"] = phase
			}
			if len(om) > 0 {
				endPM["openai"] = om
			}
		}
		parts <- StreamTextEnd{ID: endID, ProviderMetadata: endPM}
	case "function_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		itemCallID, _ := event.Item["call_id"].(string)
		if itemCallID != "" {
			acc.callID = itemCallID
		} else if acc.callID == "" {
			acc.callID = id
		}
		if name, ok := event.Item["name"].(string); ok && name != "" {
			acc.toolName = name
		}
		callID := acc.inputID()
		input := acc.input.String()
		if input == "" {
			if args, ok := event.Item["arguments"].(string); ok && args != "" {
				input = args
			}
		}
		if input != "" && !json.Valid([]byte(input)) {
			// Function-type calls expect JSON arguments: invalid input
			// must never execute as a tool call. Close the input with
			// a StreamError and latch an error finish reason.
			parts <- StreamToolInputEnd{ID: callID}
			parts <- StreamError{Err: InvalidResponseDataError{Message: "Invalid tool call arguments JSON.", Data: input}}
			state.latchErrorFinish(errorFinishReason())
			delete(state.tools, key)
			return
		}
		if input == "" {
			input = "{}"
		}
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID:       callID,
			ToolName:         acc.toolName,
			Input:            json.RawMessage(input),
			ProviderMetadata: buildResponsesStreamToolMetadata(acc, event.Item),
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{ToolCallContentEmbed: embed}}
	case "custom_tool_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		itemCallID, _ := event.Item["call_id"].(string)
		if itemCallID != "" {
			acc.callID = itemCallID
		} else if acc.callID == "" {
			acc.callID = id
		}
		if name, ok := event.Item["name"].(string); ok && name != "" {
			acc.toolName = name
		}
		callID := acc.inputID()
		// Custom tool input is an arbitrary string: never run json.Valid or
		// coerce to "{}", JSON-encode it as a JSON string instead.
		input, hasItemInput := event.Item["input"].(string)
		if !hasItemInput {
			input = acc.input.String()
		}
		encodedInput, _ := json.Marshal(input)
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID:       callID,
			ToolName:         acc.toolName,
			Input:            json.RawMessage(encodedInput),
			ProviderMetadata: buildResponsesStreamToolMetadata(acc, event.Item),
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{ToolCallContentEmbed: embed}}
	case "code_interpreter_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		itemCallID, _ := event.Item["call_id"].(string)
		if itemCallID != "" {
			acc.callID = itemCallID
		} else if acc.callID == "" {
			acc.callID = id
		}
		callID := acc.inputID()
		code, _ := event.Item["code"].(string)
		if code == "" {
			code = acc.input.String()
		}
		containerID, _ := event.Item["container_id"].(string)
		if containerID == "" {
			containerID = acc.containerID
		}
		inputBytes, _ := json.Marshal(map[string]any{"code": code, "containerId": containerID})
		if !acc.started {
			parts <- StreamToolInputStart{ID: callID, ToolName: "code_interpreter"}
			acc.started = true
		}
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID:       callID,
			ToolName:         "code_interpreter",
			Input:            inputBytes,
			ProviderMetadata: buildResponsesStreamToolMetadata(acc, event.Item),
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     true,
		}}
	case "web_search_call", "file_search_call", "image_generation_call", "mcp_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		itemCallID, _ := event.Item["call_id"].(string)
		if itemCallID != "" {
			acc.callID = itemCallID
		} else if acc.callID == "" {
			acc.callID = id
		}
		callID := acc.inputID()
		toolName := responsesStreamCanonicalToolName(t, event.Item)
		acc.toolName = toolName
		acc.providerExecuted = true
		input := "{}"
		if t == "mcp_call" {
			argsStr, _ := event.Item["arguments"].(string)
			if argsStr == "" {
				argsStr = acc.input.String()
			}
			name, _ := event.Item["name"].(string)
			serverLabel, _ := event.Item["server_label"].(string)
			b, _ := json.Marshal(map[string]any{
				"arguments":    argsStr,
				"name":         name,
				"server_label": serverLabel,
			})
			input = string(b)
		}
		if !acc.started {
			parts <- StreamToolInputStart{ID: callID, ToolName: toolName}
			acc.started = true
		}
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID:       callID,
			ToolName:         toolName,
			Input:            json.RawMessage(input),
			ProviderMetadata: buildResponsesStreamToolMetadata(acc, event.Item),
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     true,
			Dynamic:              t == "mcp_call",
		}}
		// Retrieval-derived sources.
		switch t {
		case "web_search_call":
			if action, ok := event.Item["action"].(map[string]any); ok {
				if sources, ok := action["sources"].([]any); ok {
					for _, s := range sources {
						sm, ok := s.(map[string]any)
						if !ok {
							continue
						}
						st, _ := sm["type"].(string)
						urlStr, _ := sm["url"].(string)
						if st == "url" && urlStr != "" {
							state.hasWebSearchSources = true
						}
						if urlStr == "" || (st != "" && st != "url") || state.seenSourceURLs[urlStr] {
							continue
						}
						state.seenSourceURLs[urlStr] = true
						title, _ := sm["title"].(string)
						parts <- SourceContent{SourceType: "url", ID: urlStr, URL: urlStr, Title: title}
					}
				}
			}
		case "file_search_call":
			if results, ok := event.Item["results"].([]any); ok && len(results) > 0 {
				state.hasFileSearchSources = true
				for _, r := range results {
					rm, ok := r.(map[string]any)
					if !ok {
						continue
					}
					fileID, _ := rm["file_id"].(string)
					if fileID == "" || state.seenFileIDs[fileID] {
						continue
					}
					state.seenFileIDs[fileID] = true
					filename, _ := rm["filename"].(string)
					parts <- SourceContent{SourceType: "document", ID: fileID, Title: filename}
				}
			}
		}
	case "tool_search_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		rawCallID, _ := event.Item["call_id"].(string)
		execution, _ := event.Item["execution"].(string)
		providerExecuted := execution == "server" || rawCallID == ""
		callID := rawCallID
		if callID == "" {
			callID = responsesDisplayID(acc.id, id)
			if callID == "" {
				callID = acc.callID
			}
		}
		acc.callID = callID
		acc.toolName = "tool_search"
		acc.providerExecuted = providerExecuted
		argsVal := event.Item["arguments"]
		if argsVal == nil && acc.input.Len() > 0 {
			argsVal = acc.input.String()
		}
		input := toolSearchArgumentsJSON(argsVal)
		if !acc.started {
			parts <- StreamToolInputStart{ID: callID, ToolName: "tool_search"}
			acc.started = true
		}
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID:       callID,
			ToolName:         "tool_search",
			Input:            input,
			ProviderMetadata: buildResponsesStreamToolMetadata(acc, event.Item),
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     providerExecuted,
		}}
	case "apply_patch_call", "local_shell_call", "shell_call":
		key, acc, _ := lookupOrCreateToolAccumForDone(state, event, t, id)
		itemCallID, _ := event.Item["call_id"].(string)
		if itemCallID != "" {
			acc.callID = itemCallID
		} else if acc.callID == "" {
			acc.callID = id
		}
		callID := acc.inputID()
		toolName := responsesStreamCanonicalToolName(t, event.Item)
		acc.toolName = toolName
		input := acc.input.String()
		switch t {
		case "apply_patch_call":
			if op, ok := event.Item["operation"]; ok && op != nil {
				if b, err := json.Marshal(op); err == nil {
					input = string(b)
				}
			}
		case "local_shell_call":
			if action, ok := event.Item["action"]; ok && action != nil {
				if b, err := json.Marshal(action); err == nil {
					input = string(b)
				}
			}
		case "shell_call":
			if input == "" && event.Item["action"] != nil {
				if b, err := json.Marshal(mapShellCallInput(event.Item)); err == nil {
					input = string(b)
				}
			}
		}
		// Hosted/executed tools stream non-JSON payloads (diffs, code,
		// shell output), so invalid input is coerced to "{}".
		if !json.Valid([]byte(input)) || input == "" {
			input = "{}"
		}
		if !acc.started {
			parts <- StreamToolInputStart{ID: callID, ToolName: toolName}
			acc.started = true
		}
		parts <- StreamToolInputEnd{ID: callID}
		embed := ToolCallContentEmbed{
			ToolCallID: callID,
			ToolName:   toolName,
			Input:      json.RawMessage(input),
		}
		if itemID := responsesDisplayID(acc.id, id); itemID != "" {
			embed.ProviderMetadata = ProviderMetadata{
				"openai": map[string]any{"itemId": itemID},
			}
		}
		delete(state.tools, key)
		parts <- StreamToolCall{ToolCallContent: ToolCallContent{
			ToolCallContentEmbed: embed,
			ProviderExecuted:     acc.providerExecuted,
		}}
	case "reasoning":
		// Conclude this item's remaining reasoning accumulator once, removing
		// it so EOF cleanup cannot emit a second StreamReasoningEnd.
		if key, acc, ok := lookupResponsesReasoningAccum(state, event.OutputIndex, id, ""); ok {
			if enc, ok := event.Item["encrypted_content"].(string); ok && enc != "" {
				acc.encrypted = enc
			}
			acc.active = false
			closeResponsesReasoningAccum(parts, state, key)
		}
	case "mcp_approval_request":
		delete(state.approvals, id)
	}
}

// mergeResponsesFinishMetadata merges OpenAI metadata into both stream
// finishMeta and sresp.ProviderMetadata under the "openai" key.
func mergeResponsesFinishMetadata(state *responsesStreamState, sresp *StreamResponse, om map[string]any) {
	if len(om) == 0 {
		return
	}
	if state.finishMeta == nil {
		state.finishMeta = ProviderMetadata{}
	}
	fmOpenAI, _ := state.finishMeta["openai"].(map[string]any)
	if fmOpenAI == nil {
		fmOpenAI = map[string]any{}
		state.finishMeta["openai"] = fmOpenAI
	}
	for k, v := range om {
		fmOpenAI[k] = v
	}
	if sresp != nil {
		if sresp.ProviderMetadata == nil {
			sresp.ProviderMetadata = ProviderMetadata{}
		}
		spOpenAI, _ := sresp.ProviderMetadata["openai"].(map[string]any)
		if spOpenAI == nil {
			spOpenAI = map[string]any{}
			sresp.ProviderMetadata["openai"] = spOpenAI
		}
		for k, v := range om {
			spOpenAI[k] = v
		}
	}
}

// responsesStreamFinishReason maps Responses status to AI-SDK finish reason.
func responsesStreamFinishReason(status string, hasToolCall bool) FinishReason {
	switch status {
	case "completed":
		if hasToolCall {
			return FinishReason{Unified: "tool-calls", Raw: status}
		}
		return FinishReason{Unified: "stop", Raw: status}
	case "incomplete":
		return FinishReason{Unified: "length", Raw: status}
	case "failed":
		return FinishReason{Unified: "error", Raw: status}
	case "cancelled", "canceled":
		return FinishReason{Unified: "other", Raw: status}
	}
	return FinishReason{Unified: "other", Raw: status}
}

// concludeCanConcludeReasoning emits StreamReasoningEnd for any
// reasoning accumulators that have been flagged as `can-conclude` and
// removes them from state so they cannot be concluded twice.
func concludeCanConcludeReasoning(parts chan<- StreamPart, state *responsesStreamState) {
	keys := make([]string, 0, len(state.reasoning))
	for k := range state.reasoning {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if acc, ok := state.reasoning[k]; ok && acc.canConclude {
			closeResponsesReasoningAccum(parts, state, k)
		}
	}
}

// concludeCanConcludeReasoningForItem flushes deferred can-conclude parts
// belonging to the specified reasoning item only.
func concludeCanConcludeReasoningForItem(parts chan<- StreamPart, state *responsesStreamState, outputIndex *int, itemID string) {
	key, acc, ok := lookupResponsesReasoningAccum(state, outputIndex, itemID, "reasoning-0")
	if ok && acc.canConclude {
		closeResponsesReasoningAccum(parts, state, key)
	}
}
