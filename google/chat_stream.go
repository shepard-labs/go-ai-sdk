package google

// chat_stream.go implements the Google Generative AI chat streaming
// model. The streaming path reuses buildChatRequestWithJSONTool /
// ConvertPromptWithOptions, walks SSE chunks into StreamPart events, and
// supports Gemini 4 long-decode continuation loops.

import (
	"context"
	"encoding/json"
	"net/http"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

// DoStream performs a streaming generation call against
// POST {baseURL}/models/{modelPath}:streamGenerateContent?alt=sse.
func (m *googleLanguageModel) DoStream(ctx context.Context, opts StreamOptions) (*StreamResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}

	args, err := m.getArgs(opts.GenerateOptions)
	if err != nil {
		return nil, err
	}
	contents, system, convertWarnings, err := ConvertPromptWithOptions(m.modelID, opts.GenerateOptions, PromptConvertOptions{
		IncludeFunctionCallIDs: !args.IsVertex,
		IsVertexLike:           args.IsVertexLike,
	})
	if err != nil {
		return nil, err
	}
	args.Warnings = append(args.Warnings, convertWarnings...)

	body, extraHeaders, buildWarnings, jsonResponseToolName, err := m.buildChatRequestWithJSONTool(args, opts.GenerateOptions, contents, system)
	if err != nil {
		return nil, err
	}
	args.Warnings = append(args.Warnings, buildWarnings...)

	bodyBytes, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	perCall := cloneHeader(opts.Headers)
	for k, values := range extraHeaders {
		perCall.Del(k)
		for _, v := range values {
			perCall.Add(k, v)
		}
	}

	path := "/" + getModelPath(m.modelID) + ":streamGenerateContent?alt=sse"
	resp, err := m.provider.executeStream(ctx, path, bodyBytes, perCall)
	if err != nil {
		return nil, err
	}

	parts := make(chan StreamPart)
	sresp := streamResponseFromHeaders(resp.Headers)
	result := &StreamResult{
		Stream:   parts,
		Parts:    parts,
		Request:  RequestMetadata{Body: append([]byte(nil), bodyBytes...)},
		Response: sresp,
	}
	go m.runChatStream(ctx, path, body, perCall, resp, parts, sresp, args.Warnings, opts, jsonResponseToolName)
	return result, nil
}

// runChatStream walks the SSE stream chunk-by-chunk (continuing automatically
// on Gemini 4 CONTINUATION responses) and emits StreamParts.
func (m *googleLanguageModel) runChatStream(
	ctx context.Context,
	path string,
	body map[string]any,
	perCall http.Header,
	resp *httpStreamResponse,
	parts chan<- StreamPart,
	sresp *StreamResponse,
	warnings []Warning,
	opts StreamOptions,
	jsonResponseToolName string,
) {
	defer close(parts)

	parts <- StreamStart{Warnings: warnings}

	state := newChatStreamState(m, opts, sresp, jsonResponseToolName)
	streamURL := m.provider.baseURL + path
	currentResp := resp
	seenTokens := map[string]struct{}{}
	continuationHops := 0

	for {
		state.pendingContinuationToken = ""
		processSSEStream(currentResp.Body, func(raw []byte) bool {
			select {
			case <-ctx.Done():
				parts <- StreamError{Err: ctx.Err()}
				state.fatal = true
				return false
			default:
			}

			rawCopy := append([]byte(nil), raw...)

			if opts.IncludeRawChunks {
				decoded := decodeForRaw(rawCopy)
				parts <- StreamRaw{Raw: append([]byte(nil), rawCopy...), Decoded: decoded}
			}

			var chunk internal.APIGenerateContentResponse
			if err := json.Unmarshal(rawCopy, &chunk); err != nil {
				state.warnings = append(state.warnings, Warning{
					Type:    "other",
					Feature: "malformed-sse-chunk",
					Message: "skipped SSE chunk: " + err.Error(),
				})
				return true
			}
			m.processChatStreamChunk(parts, streamURL, rawCopy, &chunk, state)
			return true
		})
		_ = currentResp.Body.Close()

		if state.fatal {
			return
		}

		// Sum segment usage into total accumulated usage across continuations (bdbeba36).
		state.accumulatedUsage = addGoogleUsageMetadata(state.accumulatedUsage, state.segmentUsage)
		state.segmentUsage = nil

		nextToken := state.pendingContinuationToken
		if nextToken == "" || state.confirmedPromptBlockReason != "" || state.sawChunkError {
			break
		}
		if _, dup := seenTokens[nextToken]; dup {
			parts <- StreamError{Err: InvalidResponseDataError{Message: "Google returned repeated continuationToken " + nextToken}}
			state.lastFinishReasonRaw = "CONTINUATION"
			if state.finishReason.Unified == "interrupted" {
				state.finishReason = FinishReason{Unified: "error"}
			}
			break
		}
		if continuationHops >= maxContinuationHops {
			parts <- StreamError{Err: InvalidResponseDataError{Message: "Google continuation loop exceeded maximum hops"}}
			state.lastFinishReasonRaw = "CONTINUATION"
			if state.finishReason.Unified == "interrupted" {
				state.finishReason = FinishReason{Unified: "error"}
			}
			break
		}
		seenTokens[nextToken] = struct{}{}
		continuationHops++

		state.lastContinuationToken = nextToken
		body["continuationToken"] = nextToken
		nextBodyBytes, err := json.Marshal(body)
		if err != nil {
			parts <- StreamError{Err: err}
			state.lastFinishReasonRaw = "CONTINUATION"
			if state.finishReason.Unified == "interrupted" {
				state.finishReason = FinishReason{Unified: "error"}
			}
			break
		}
		nextResp, err := m.provider.executeStream(ctx, path, nextBodyBytes, perCall)
		if err != nil {
			parts <- StreamError{Err: err}
			state.lastFinishReasonRaw = "CONTINUATION"
			if state.finishReason.Unified == "interrupted" {
				state.finishReason = FinishReason{Unified: "error"}
			}
			break
		}

		// Reset completion state in stream order after the prior segment's
		// buffered CONTINUATION chunk (43ad966e).
		state.isContinued = true
		state.finishReason = FinishReason{Unified: "interrupted"}
		state.lastFinishReasonRaw = ""
		currentResp = nextResp
	}

	state.flushStreamState(parts)
	state.usage = convertGoogleUsage(state.accumulatedUsage)
	finalMeta := state.buildMetadata()
	sresp.ProviderMetadata = finalMeta
	parts <- StreamFinish{
		FinishReason:     state.finishReason,
		Usage:            state.usage,
		ProviderMetadata: finalMeta,
	}
}

func decodeForRaw(raw []byte) map[string]any {
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil
	}
	return out
}

// streamToolState holds per-tool-call state across chunks.
type streamToolState struct {
	ID               string
	ToolName         string
	ProviderExecuted bool
	Dynamic          bool
	IsServer         bool
	Accumulator      *GoogleJSONAccumulator
	AccruedArgs      []byte
	HasStarted       bool
	HasEnded         bool
	Emitted          bool
	ThoughtSignature string
	ServerToolType   string
	IsCodeExecution  bool
}

// chatStreamState holds the open-block and accumulated metadata state for a
// single streaming call.
type chatStreamState struct {
	model                *googleLanguageModel
	opts                 StreamOptions
	sresp                *StreamResponse
	jsonResponseToolName string
	jsonToolAccumulator  *GoogleJSONAccumulator

	textID                     string
	textOpen                   bool
	reasoningID                string
	reasoningOpen              bool
	hasEmittedResponseMetadata bool
	hasClientToolCalls         bool
	toolState                  map[string]*streamToolState
	toolOrder                  []string
	seenSourceKeys             map[string]struct{}
	sources                    []Source

	promptFeedback             *internal.APIPromptFeedback
	confirmedPromptBlockReason string
	lastGroundingMetadata      *internal.APIGroundingMetadata
	lastURLContextMetadata     *internal.APIURLContextMetadata
	lastSafetyRatings          []internal.APISafetyRating
	lastFinishMessage          string
	lastFinishReasonRaw        string
	lastContinuationToken      string
	pendingContinuationToken   string

	segmentUsage          *internal.APIUsageMetadata
	accumulatedUsage      *internal.APIUsageMetadata
	firstPromptTokenCount *int
	isContinued           bool

	usage         Usage
	finishReason  FinishReason
	warnings      []Warning
	fatal         bool
	sawChunkError bool

	lastCodeExecID string
}

func newChatStreamState(m *googleLanguageModel, opts StreamOptions, sresp *StreamResponse, jsonResponseToolName string) *chatStreamState {
	return &chatStreamState{
		model:                m,
		opts:                 opts,
		sresp:                sresp,
		jsonResponseToolName: jsonResponseToolName,
		toolState:            map[string]*streamToolState{},
		seenSourceKeys:       map[string]struct{}{},
		// A clean EOF without a provider completion signal is interrupted (43ad966e).
		finishReason: FinishReason{Unified: "interrupted"},
	}
}

// buildMetadata assembles the final ProviderMetadata emitted on StreamFinish.
func (s *chatStreamState) buildMetadata() ProviderMetadata {
	pm := ProviderMetadata{}
	gm := map[string]any{}
	pm["google"] = gm
	if s.sresp != nil {
		if s.sresp.ID != "" {
			gm["responseId"] = s.sresp.ID
		}
		if s.sresp.ModelID != "" {
			gm["modelVersion"] = s.sresp.ModelID
		}
	}
	if s.promptFeedback != nil {
		gm["promptFeedback"] = promptFeedbackToPublic(s.promptFeedback)
	}
	if s.lastGroundingMetadata != nil {
		gm["groundingMetadata"] = groundingMetadataToPublic(s.lastGroundingMetadata)
	}
	if s.lastURLContextMetadata != nil {
		gm["urlContextMetadata"] = urlContextMetadataToPublic(s.lastURLContextMetadata)
	}
	if len(s.lastSafetyRatings) > 0 {
		gm["safetyRatings"] = safetyRatingsToPublic(s.lastSafetyRatings)
	}
	if s.lastFinishMessage != "" {
		gm["finishMessage"] = s.lastFinishMessage
	}
	if s.accumulatedUsage != nil {
		if len(s.accumulatedUsage.PromptTokensDetails) > 0 {
			gm["promptTokensDetails"] = modalityDetailsToPublic(s.accumulatedUsage.PromptTokensDetails)
		}
		if len(s.accumulatedUsage.CandidatesTokensDetails) > 0 {
			gm["candidatesTokensDetails"] = modalityDetailsToPublic(s.accumulatedUsage.CandidatesTokensDetails)
		}
	}
	var hdrs http.Header
	if s.sresp != nil {
		hdrs = s.sresp.Headers
	}
	if st := resolveServiceTier(s.accumulatedUsage, hdrs); st != "" {
		gm["serviceTier"] = st
	}
	if s.isContinued && s.firstPromptTokenCount != nil {
		gm["initialPromptTokenCount"] = *s.firstPromptTokenCount
	}
	// Only surface continuationToken when stopped early (bdbeba36).
	if (s.lastFinishReasonRaw == "MAX_TOKENS" || s.lastFinishReasonRaw == "CONTINUATION") && s.lastContinuationToken != "" {
		gm["continuationToken"] = s.lastContinuationToken
	}
	if len(s.sources) > 0 {
		gm["sources"] = sourcesToPublic(s.sources)
	}
	if len(s.warnings) > 0 {
		gm["warnings"] = warningsToMap(s.warnings)
	}
	return pm
}

func warningsToMap(ws []Warning) []map[string]any {
	out := make([]map[string]any, 0, len(ws))
	for _, w := range ws {
		entry := map[string]any{"type": w.Type}
		if w.Feature != "" {
			entry["feature"] = w.Feature
		}
		if w.Message != "" {
			entry["message"] = w.Message
		}
		if w.Details != "" {
			entry["details"] = w.Details
		}
		out = append(out, entry)
	}
	return out
}

func (s *chatStreamState) closeOpenText(parts chan<- StreamPart) {
	if s.textOpen {
		parts <- StreamTextEnd{ID: s.textID}
		s.textOpen = false
	}
}

func (s *chatStreamState) closeOpenReasoning(parts chan<- StreamPart) {
	if s.reasoningOpen {
		parts <- StreamReasoningEnd{ID: s.reasoningID}
		s.reasoningOpen = false
	}
}

func (s *chatStreamState) closeOpenBlocks(parts chan<- StreamPart) {
	s.closeOpenReasoning(parts)
	s.closeOpenText(parts)
}

// processChatStreamChunk walks a single SSE chunk's parts and emits StreamParts.
func (m *googleLanguageModel) processChatStreamChunk(parts chan<- StreamPart, streamURL string, raw []byte, chunk *internal.APIGenerateContentResponse, state *chatStreamState) {
	// Mid-stream error payload (ae426997, 8ad78735).
	if chunk.Error != nil {
		state.sawChunkError = true
		state.finishReason = FinishReason{Unified: "error"}
		apiErr := newStreamAPICallError(
			streamURL,
			chunk.Error.Code,
			chunk.Error.Status,
			chunk.Error.Message,
			chunk.Error.Details,
			raw,
		)
		parts <- StreamError{Err: apiErr}
		return
	}

	// Emit StreamResponseMetadata once on the first chunk carrying ResponseID
	// or ModelVersion (a3ce3073).
	if chunk.ResponseID != "" {
		state.sresp.ID = chunk.ResponseID
	}
	if chunk.ModelVersion != "" {
		state.sresp.ModelID = chunk.ModelVersion
	}
	if !state.hasEmittedResponseMetadata && (chunk.ResponseID != "" || chunk.ModelVersion != "") {
		state.hasEmittedResponseMetadata = true
		parts <- StreamResponseMetadata{
			ID:      state.sresp.ID,
			ModelID: state.sresp.ModelID,
		}
	}

	if chunk.UsageMetadata != nil {
		if !state.isContinued && state.firstPromptTokenCount == nil {
			cp := chunk.UsageMetadata.PromptTokenCount
			state.firstPromptTokenCount = &cp
		}
		state.segmentUsage = chunk.UsageMetadata
	}

	// Accumulate promptFeedback and latch the first confirmed prompt block (a22b5b27, 2b391f8c, a4de3a21).
	if chunk.PromptFeedback != nil && state.confirmedPromptBlockReason == "" {
		state.promptFeedback = chunk.PromptFeedback
		if isConfirmedPromptBlockReason(chunk.PromptFeedback.BlockReason) {
			state.confirmedPromptBlockReason = chunk.PromptFeedback.BlockReason
			state.finishReason = FinishReason{
				Unified: "content-filter",
				Raw:     state.confirmedPromptBlockReason,
			}
		}
	}

	if len(chunk.Candidates) > 0 {
		cand := chunk.Candidates[0]
		if cand.GroundingMetadata != nil {
			state.lastGroundingMetadata = cand.GroundingMetadata
		}
		if cand.UrlContextMetadata != nil {
			state.lastURLContextMetadata = cand.UrlContextMetadata
		}
		if len(cand.SafetyRatings) > 0 {
			state.lastSafetyRatings = cand.SafetyRatings
		}
		if cand.FinishMessage != "" {
			state.lastFinishMessage = cand.FinishMessage
		}
	}

	// A confirmed prompt block is terminal for generated content, while later
	// chunks may still contribute usage and metadata (a22b5b27).
	if state.confirmedPromptBlockReason != "" || len(chunk.Candidates) == 0 {
		return
	}

	cand := chunk.Candidates[0]
	if cand.GroundingMetadata != nil {
		state.extractAndEmitSources(parts, cand.GroundingMetadata)
	}

	for i := range cand.Content.Parts {
		m.processChatStreamPart(parts, &cand.Content.Parts[i], state)
	}

	if cand.FinishReason != "" {
		state.lastFinishReasonRaw = cand.FinishReason
		if cand.FinishReason == "CONTINUATION" {
			tok := cand.ContinuationToken
			if tok == "" {
				tok = chunk.ContinuationToken
			}
			state.pendingContinuationToken = tok
			if tok != "" {
				state.lastContinuationToken = tok
			}
		} else if cand.FinishReason == "MAX_TOKENS" {
			tok := cand.ContinuationToken
			if tok == "" {
				tok = chunk.ContinuationToken
			}
			if tok != "" {
				state.lastContinuationToken = tok
			}
		}
		state.finishReason = mapGoogleFinishReason(cand.FinishReason, state.hasClientToolCalls)
	}
}

// processChatStreamPart handles providerPart and emits the corresponding StreamParts.
func (m *googleLanguageModel) processChatStreamPart(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	if p == nil {
		return
	}
	sigMeta := providerMetadataWithSig(m.provider.name, p.ThoughtSignature)

	// Reasoning text (including standalone signature-bearing empty thought parts, fd7e8a75).
	if p.Thought != nil && *p.Thought && (p.Text != "" || (p.ThoughtSignature != "" && !hasNonTextPayload(p))) {
		state.closeOpenText(parts)
		if !state.reasoningOpen {
			state.reasoningOpen = true
			state.reasoningID = "reasoning-0"
			parts <- StreamReasoningStart{ID: state.reasoningID, ProviderMetadata: sigMeta}
		}
		if p.Text != "" || sigMeta != nil {
			parts <- StreamReasoningDelta{ID: state.reasoningID, Text: p.Text, ProviderMetadata: sigMeta}
		}
		return
	}

	// Plain text (suppress non-thought text when unwrapping a JSON response tool, 59116e69).
	if p.Text != "" {
		if state.jsonResponseToolName != "" {
			return
		}
		state.closeOpenReasoning(parts)
		if !state.textOpen {
			state.textOpen = true
			state.textID = "txt-0"
			parts <- StreamTextStart{ID: state.textID, ProviderMetadata: sigMeta}
		}
		parts <- StreamTextDelta{ID: state.textID, Text: p.Text, ProviderMetadata: sigMeta}
		return
	}

	// Inline data (file/image).
	if p.InlineData != nil {
		state.closeOpenBlocks(parts)
		if p.Thought != nil && *p.Thought {
			parts <- StreamReasoningFile{Data: p.InlineData.Data, MediaType: p.InlineData.MimeType}
		} else {
			parts <- StreamFile{Data: p.InlineData.Data, MediaType: p.InlineData.MimeType}
		}
		return
	}

	// File data.
	if p.FileData != nil {
		state.closeOpenBlocks(parts)
		return
	}

	// Executable code / code execution result.
	if p.ExecutableCode != nil {
		state.closeOpenBlocks(parts)
		m.handleCodeExecutionStart(parts, p, state)
		return
	}
	if p.CodeExecutionResult != nil {
		state.closeOpenBlocks(parts)
		m.handleCodeExecutionResult(parts, p, state)
		return
	}

	// Function call (client-side or internal JSON response tool).
	if p.FunctionCall != nil {
		if state.jsonResponseToolName != "" && p.FunctionCall.Name == state.jsonResponseToolName {
			m.handleJSONResponseToolCall(parts, p, state)
			return
		}
		state.closeOpenBlocks(parts)
		m.handleFunctionCall(parts, p, state)
		return
	}

	// Server tool call.
	if p.ToolCall != nil {
		state.closeOpenBlocks(parts)
		m.handleServerToolCall(parts, p, state)
		return
	}

	// Server tool response.
	if p.ToolResponse != nil {
		state.closeOpenBlocks(parts)
		m.handleServerToolResponse(parts, p, state)
		return
	}

	// Standalone empty text part carrying a thoughtSignature (fd7e8a75).
	if p.ThoughtSignature != "" {
		state.closeOpenReasoning(parts)
		if !state.textOpen {
			state.textOpen = true
			state.textID = "txt-0"
			parts <- StreamTextStart{ID: state.textID, ProviderMetadata: sigMeta}
		} else {
			parts <- StreamTextDelta{ID: state.textID, Text: "", ProviderMetadata: sigMeta}
		}
		return
	}

	// Unknown part: record a warning, do not crash.
	state.warnings = append(state.warnings, Warning{
		Type:    "other",
		Feature: "unknown-part",
		Message: "unrecognized part keys; preserved in providerMetadata",
	})
}

func hasNonTextPayload(p *internal.APIPart) bool {
	return p.InlineData != nil ||
		p.FileData != nil ||
		p.FunctionCall != nil ||
		p.ToolCall != nil ||
		p.ToolResponse != nil ||
		p.ExecutableCode != nil ||
		p.CodeExecutionResult != nil
}

// extractAndEmitSources walks grounding metadata, deduplicates with per-type
// keys (preserving document and fileSearchStore sources without URIs, 540509c0),
// and emits a StreamSource for each new source.
func (s *chatStreamState) extractAndEmitSources(parts chan<- StreamPart, gm *internal.APIGroundingMetadata) {
	srcs, keys := extractGroundingSourcesWithKeys(gm)
	for i, src := range srcs {
		key := keys[i]
		if _, seen := s.seenSourceKeys[key]; seen {
			continue
		}
		s.seenSourceKeys[key] = struct{}{}
		s.sources = append(s.sources, src)
		parts <- StreamSource{Source: src, ProviderMetadata: nil}
	}
}

// flushStreamState closes any still-open text/reasoning/tool blocks at the end
// of the stream and emits any deferred streaming-chunk tool calls in order.
func (s *chatStreamState) flushStreamState(parts chan<- StreamPart) {
	if s.jsonToolAccumulator != nil {
		closing, err := s.jsonToolAccumulator.Finalize()
		if err == nil && closing != "" {
			if !s.textOpen {
				s.textOpen = true
				s.textID = "txt-0"
				parts <- StreamTextStart{ID: s.textID}
			}
			parts <- StreamTextDelta{ID: s.textID, Text: closing}
		}
		s.jsonToolAccumulator = nil
	}
	s.closeOpenBlocks(parts)

	for _, id := range s.toolOrder {
		st := s.toolState[id]
		if st == nil {
			continue
		}
		if st.HasStarted && !st.HasEnded {
			parts <- StreamToolInputEnd{ID: st.ID}
			st.HasEnded = true
		}
		if st.Emitted || !st.HasStarted {
			continue
		}
		var input json.RawMessage
		if st.Accumulator != nil {
			closing, err := st.Accumulator.Finalize()
			if err == nil && closing != "" {
				st.AccruedArgs = append(st.AccruedArgs, closing...)
			}
		}
		if len(st.AccruedArgs) > 0 {
			input = st.AccruedArgs
		} else {
			input = json.RawMessage("{}")
		}
		pm := providerMetadataWithSig(s.model.provider.name, st.ThoughtSignature)
		parts <- StreamToolCall{ToolCall: ToolCallContent{
			ToolCallID:       st.ID,
			ToolName:         st.ToolName,
			Input:            input,
			ProviderExecuted: st.ProviderExecuted,
			Dynamic:          st.Dynamic,
			ProviderMetadata: pm,
		}}
		st.Emitted = true
	}
}

// ---- Part handlers ----

func (m *googleLanguageModel) handleJSONResponseToolCall(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	fc := p.FunctionCall
	state.closeOpenReasoning(parts)
	sigMeta := providerMetadataWithSig(m.provider.name, p.ThoughtSignature)
	if !state.textOpen {
		state.textOpen = true
		state.textID = "txt-0"
		parts <- StreamTextStart{ID: state.textID, ProviderMetadata: sigMeta}
	}
	if state.jsonToolAccumulator != nil || len(fc.PartialArgs) > 0 || (fc.WillContinue != nil && *fc.WillContinue) {
		if state.jsonToolAccumulator == nil {
			state.jsonToolAccumulator = &GoogleJSONAccumulator{}
		}
		for i := range fc.PartialArgs {
			frag, err := state.jsonToolAccumulator.Push(fc.PartialArgs[i])
			if err != nil {
				state.warnings = append(state.warnings, Warning{Type: "other", Feature: "partial-args", Message: err.Error()})
				continue
			}
			if frag != "" {
				parts <- StreamTextDelta{ID: state.textID, Text: frag}
			}
		}
		if fc.WillContinue == nil || !*fc.WillContinue {
			closing, err := state.jsonToolAccumulator.Finalize()
			if err == nil && closing != "" {
				parts <- StreamTextDelta{ID: state.textID, Text: closing}
			}
			state.jsonToolAccumulator = nil
		}
		return
	}
	argsText := string(fc.Args)
	if argsText == "" {
		argsText = "{}"
	}
	parts <- StreamTextDelta{ID: state.textID, Text: argsText, ProviderMetadata: sigMeta}
}

func (m *googleLanguageModel) handleCodeExecutionStart(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	if p.ExecutableCode == nil {
		return
	}
	id := m.provider.generateID()
	input, _ := json.Marshal(map[string]any{
		"language": p.ExecutableCode.Language,
		"code":     p.ExecutableCode.Code,
	})
	pm := ProviderMetadata{"google": map[string]any{
		"providerExecuted": true,
		"thoughtSignature": p.ThoughtSignature,
	}}
	state.toolState[id] = &streamToolState{
		ID:               id,
		ToolName:         "code_execution",
		ProviderExecuted: true,
		IsServer:         true,
		IsCodeExecution:  true,
		ThoughtSignature: p.ThoughtSignature,
		HasStarted:       true,
		Emitted:          true,
	}
	state.toolOrder = append(state.toolOrder, id)
	state.lastCodeExecID = id
	parts <- StreamToolCall{ToolCall: ToolCallContent{
		ToolCallID:       id,
		ToolName:         "code_execution",
		Input:            input,
		ProviderExecuted: true,
		ProviderMetadata: pm,
	}}
}

func (m *googleLanguageModel) handleCodeExecutionResult(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	if p.CodeExecutionResult == nil {
		return
	}
	id := state.lastCodeExecID
	if id == "" {
		id = "code_execution-0"
	}
	output, _ := json.Marshal(map[string]any{
		"outcome": p.CodeExecutionResult.Outcome,
		"output":  p.CodeExecutionResult.Output,
	})
	parts <- StreamToolResult{ToolResult: ToolResultContent{
		ToolCallID: id,
		Output:     ToolResultOutput{Type: "json", Value: json.RawMessage(output)},
	}}
}

func (m *googleLanguageModel) handleFunctionCall(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	if p.FunctionCall == nil {
		return
	}
	fc := p.FunctionCall
	state.hasClientToolCalls = true
	id := fc.ID
	if id == "" {
		id = m.provider.generateID()
	}
	st, exists := state.toolState[id]
	if !exists {
		st = &streamToolState{
			ID:               id,
			ToolName:         fc.Name,
			ProviderExecuted: false,
			ThoughtSignature: p.ThoughtSignature,
		}
		state.toolState[id] = st
		state.toolOrder = append(state.toolOrder, id)
	}
	// Streaming chunk path: active accumulator, partialArgs present, or willContinue=true.
	if st.Accumulator != nil || len(fc.PartialArgs) > 0 || (fc.WillContinue != nil && *fc.WillContinue) {
		m.handleFunctionCallStreamingChunk(parts, fc, st, state)
		return
	}
	// Complete call path: emit in part order (fd7e8a75).
	if !st.HasStarted {
		st.HasStarted = true
		parts <- StreamToolInputStart{ID: id, ToolName: fc.Name}
	}
	if len(fc.Args) > 0 {
		st.AccruedArgs = append(st.AccruedArgs, fc.Args...)
		parts <- StreamToolInputDelta{ID: id, Delta: string(fc.Args)}
	}
	if !st.HasEnded {
		parts <- StreamToolInputEnd{ID: id}
		st.HasEnded = true
	}
	if !st.Emitted {
		input := st.AccruedArgs
		if len(input) == 0 {
			input = json.RawMessage("{}")
		}
		pm := providerMetadataWithSig(m.provider.name, st.ThoughtSignature)
		parts <- StreamToolCall{ToolCall: ToolCallContent{
			ToolCallID:       st.ID,
			ToolName:         st.ToolName,
			Input:            input,
			ProviderExecuted: st.ProviderExecuted,
			Dynamic:          st.Dynamic,
			ProviderMetadata: pm,
		}}
		st.Emitted = true
	}
}

// handleFunctionCallStreamingChunk processes the accumulator path for
// client-side function calls that arrive with partialArgs.
func (m *googleLanguageModel) handleFunctionCallStreamingChunk(parts chan<- StreamPart, fc *internal.APIFunctionCall, st *streamToolState, state *chatStreamState) {
	if st.Accumulator == nil {
		st.Accumulator = &GoogleJSONAccumulator{}
	}
	if !st.HasStarted {
		st.HasStarted = true
		parts <- StreamToolInputStart{ID: st.ID, ToolName: st.ToolName}
	}
	for i := range fc.PartialArgs {
		arg := fc.PartialArgs[i]
		frag, err := st.Accumulator.Push(arg)
		if err != nil {
			state.warnings = append(state.warnings, Warning{Type: "other", Feature: "partial-args", Message: err.Error()})
			continue
		}
		if frag != "" {
			st.AccruedArgs = append(st.AccruedArgs, frag...)
			parts <- StreamToolInputDelta{ID: st.ID, Delta: frag}
		}
	}
	willContinue := fc.WillContinue != nil && *fc.WillContinue
	if willContinue {
		return
	}
	if !st.HasEnded {
		parts <- StreamToolInputEnd{ID: st.ID}
		st.HasEnded = true
	}
}

func providerMetadataWithSig(name, sig string) ProviderMetadata {
	if sig == "" {
		return nil
	}
	return ProviderMetadata{name: map[string]any{"thoughtSignature": sig}}
}

func (m *googleLanguageModel) handleServerToolCall(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	if p.ToolCall == nil {
		return
	}
	tc := p.ToolCall
	id := tc.ID
	if id == "" {
		id = m.provider.generateID()
	}
	input := tc.Args
	if len(input) == 0 {
		input = json.RawMessage("{}")
	}
	pm := ProviderMetadata{"google": map[string]any{
		"serverToolType":   tc.ToolType,
		"thoughtSignature": p.ThoughtSignature,
	}}
	state.toolState[id] = &streamToolState{
		ID:               id,
		ToolName:         tc.ToolType,
		ProviderExecuted: true,
		IsServer:         true,
		Dynamic:          true,
		ServerToolType:   tc.ToolType,
		ThoughtSignature: p.ThoughtSignature,
		HasStarted:       true,
		Emitted:          true,
	}
	state.toolOrder = append(state.toolOrder, id)
	parts <- StreamToolCall{ToolCall: ToolCallContent{
		ToolCallID:       id,
		ToolName:         tc.ToolType,
		Input:            input,
		ProviderExecuted: true,
		Dynamic:          true,
		ProviderMetadata: pm,
	}}
}

func (m *googleLanguageModel) handleServerToolResponse(parts chan<- StreamPart, p *internal.APIPart, state *chatStreamState) {
	_ = state
	if p.ToolResponse == nil {
		return
	}
	tr := p.ToolResponse
	pm := ProviderMetadata{"google": map[string]any{"serverToolType": tr.ToolType}}
	if p.ThoughtSignature != "" {
		pm["google"].(map[string]any)["thoughtSignature"] = p.ThoughtSignature
	}
	// Use tr.ID directly for parallel server-side tool calls (07a3cc22).
	parts <- StreamToolResult{ToolResult: ToolResultContent{
		ToolCallID:       tr.ID,
		Output:           ToolResultOutput{Type: "json", Value: tr.Response},
		ProviderExecuted: true,
		ProviderMetadata: pm,
	}}
}
