package google

import (
	"encoding/json"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

// convertGoogleUsage converts raw Google UsageMetadata to the SDK Usage type.
// Mapping:
//
//	inputTokens.total     = promptTokenCount + toolUsePromptTokenCount
//	inputTokens.cacheRead = cachedContentTokenCount
//	inputTokens.noCache   = inputTokens.total - cachedContentTokenCount
//	outputTokens.total    = candidatesTokenCount + thoughtsTokenCount
//	outputTokens.text     = candidatesTokenCount
//	outputTokens.reasoning = thoughtsTokenCount
func convertGoogleUsage(meta *internal.APIUsageMetadata) Usage {
	return convertGoogleUsageWithRaw(meta, nil)
}

// convertGoogleUsageWithRaw converts usage metadata while preserving the raw
// JSON payload in Usage.Raw when available. Explicit raw bytes take precedence,
// then bytes captured during JSON decoding, and finally a re-marshalled fallback
// for struct literals constructed in Go.
func convertGoogleUsageWithRaw(meta *internal.APIUsageMetadata, raw json.RawMessage) Usage {
	if meta == nil {
		return Usage{}
	}
	var toolUse int
	if meta.ToolUsePromptTokenCount != nil {
		toolUse = *meta.ToolUsePromptTokenCount
	}
	prompt := meta.PromptTokenCount + toolUse
	cached := meta.CachedContentTokenCount
	candidates := meta.CandidatesTokenCount
	thoughts := meta.ThoughtsTokenCount
	totalOutput := candidates + thoughts
	noCache := prompt - cached

	usageRaw := raw
	if len(usageRaw) == 0 {
		usageRaw = meta.Raw
	}
	if len(usageRaw) > 0 {
		usageRaw = append(json.RawMessage(nil), usageRaw...)
	} else {
		usageRaw = marshalUsageRaw(meta)
	}

	return Usage{
		InputTokens: TokenCounts{
			Total:     new(prompt),
			NoCache:   new(noCache),
			CacheRead: new(cached),
		},
		OutputTokens: OutputTokenCounts{
			Total:     new(totalOutput),
			Text:      new(candidates),
			Reasoning: new(thoughts),
		},
		Raw: usageRaw,
	}
}

// addGoogleUsageMetadata sums the usage metadata of two requests, e.g. the hops
// of a long decode response that was continued automatically. Non-numeric fields
// are taken from the later request when present, otherwise from the first.
func addGoogleUsageMetadata(a, b *internal.APIUsageMetadata) *internal.APIUsageMetadata {
	if a == nil || b == nil {
		if b != nil {
			return b
		}
		return a
	}

	out := *b
	if out.TrafficType == "" {
		out.TrafficType = a.TrafficType
	}
	if out.ServiceTier == "" {
		out.ServiceTier = a.ServiceTier
	}
	if out.InitialPromptTokenCount == nil {
		out.InitialPromptTokenCount = a.InitialPromptTokenCount
	}

	out.PromptTokenCount = a.PromptTokenCount + b.PromptTokenCount
	out.CandidatesTokenCount = a.CandidatesTokenCount + b.CandidatesTokenCount
	out.ToolUsePromptTokenCount = addOptionalCounts(a.ToolUsePromptTokenCount, b.ToolUsePromptTokenCount)
	out.TotalTokenCount = a.TotalTokenCount + b.TotalTokenCount
	out.CachedContentTokenCount = a.CachedContentTokenCount + b.CachedContentTokenCount
	out.ThoughtsTokenCount = a.ThoughtsTokenCount + b.ThoughtsTokenCount

	out.PromptTokensDetails = addTokenDetails(a.PromptTokensDetails, b.PromptTokensDetails)
	out.CacheTokensDetails = addTokenDetails(a.CacheTokensDetails, b.CacheTokensDetails)
	out.CandidatesTokensDetails = addTokenDetails(a.CandidatesTokensDetails, b.CandidatesTokensDetails)
	out.ToolUsePromptTokensDetails = addTokenDetails(a.ToolUsePromptTokensDetails, b.ToolUsePromptTokensDetails)

	// Rebuild Raw from the merged values rather than leaving b's un-summed bytes.
	out.Raw = marshalUsageRaw(&out)
	return &out
}

func addOptionalCounts(a, b *int) *int {
	if a == nil && b == nil {
		return nil
	}
	sum := 0
	if a != nil {
		sum += *a
	}
	if b != nil {
		sum += *b
	}
	return new(sum)
}

func addTokenDetails(a, b []internal.APIModalityTokenCount) []internal.APIModalityTokenCount {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	out := make([]internal.APIModalityTokenCount, 0, len(a)+len(b))
	indices := make(map[string]int, len(a)+len(b))
	for _, detail := range a {
		if i, ok := indices[detail.Modality]; ok {
			out[i].TokenCount += detail.TokenCount
			continue
		}
		indices[detail.Modality] = len(out)
		out = append(out, detail)
	}
	for _, detail := range b {
		if i, ok := indices[detail.Modality]; ok {
			out[i].TokenCount += detail.TokenCount
			continue
		}
		indices[detail.Modality] = len(out)
		out = append(out, detail)
	}
	return out
}

func marshalUsageRaw(v any) json.RawMessage {
	if v == nil {
		return nil
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	return b
}
