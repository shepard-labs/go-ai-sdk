package cohere

import (
	"bytes"
	"encoding/json"
	"slices"
)

type CohereUsageTokens struct {
	InputTokens     *int `json:"input_tokens,omitempty"`
	OutputTokens    *int `json:"output_tokens,omitempty"`
	ReasoningTokens *int `json:"reasoning_tokens,omitempty"`
	CachedTokens    *int `json:"cached_tokens,omitempty"`
}

type CohereUsageBilledUnits struct {
	InputTokens     *int `json:"input_tokens,omitempty"`
	OutputTokens    *int `json:"output_tokens,omitempty"`
	SearchUnits     *int `json:"search_units,omitempty"`
	Classifications *int `json:"classifications,omitempty"`
}

type CohereUsage struct {
	BilledUnits  *CohereUsageBilledUnits `json:"billed_units,omitempty"`
	Tokens       *CohereUsageTokens      `json:"tokens,omitempty"`
	CachedTokens *int                    `json:"cached_tokens,omitempty"`
}

func parseCohereUsage(raw json.RawMessage) (*CohereUsage, json.RawMessage, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil, nil
	}
	var usage CohereUsage
	if err := json.Unmarshal(trimmed, &usage); err != nil {
		return nil, nil, err
	}
	return &usage, bytes.Clone(trimmed), nil
}

func convertCohereUsage(usage *CohereUsage, raw json.RawMessage) Usage {
	if usage == nil {
		return Usage{}
	}

	var inputTokens, outputTokens, reasoningTokens *int
	if usage.Tokens != nil {
		inputTokens = usage.Tokens.InputTokens
		outputTokens = usage.Tokens.OutputTokens
		reasoningTokens = usage.Tokens.ReasoningTokens
	}
	cacheReadTokens := usage.CachedTokens
	if cacheReadTokens == nil && usage.Tokens != nil {
		cacheReadTokens = usage.Tokens.CachedTokens
	}

	var noCache *int
	if inputTokens != nil && cacheReadTokens != nil {
		noCache = new(*inputTokens - *cacheReadTokens)
	} else {
		noCache = cloneIntPtr(inputTokens)
	}

	var textTokens *int
	if outputTokens != nil && reasoningTokens != nil {
		textTokens = new(max(0, *outputTokens-*reasoningTokens))
	} else {
		textTokens = cloneIntPtr(outputTokens)
	}

	rawOut := bytes.Clone(raw)
	if len(rawOut) == 0 {
		rawOut, _ = json.Marshal(usage)
	}

	return Usage{
		InputTokens: TokenCounts{
			Total:      cloneIntPtr(inputTokens),
			NoCache:    noCache,
			CacheRead:  cloneIntPtr(cacheReadTokens),
			CacheWrite: nil,
		},
		OutputTokens: OutputTokenCounts{
			Total:     cloneIntPtr(outputTokens),
			Text:      textTokens,
			Reasoning: cloneIntPtr(reasoningTokens),
		},
		Raw: rawOut,
	}
}

func getCohereChatProviderMetadata(logprobs []CohereLogprob, hasLogprobs bool, usage *CohereUsage) ProviderMetadata {
	billedUnits := getBilledUnits(usage)
	if billedUnits == nil && !hasLogprobs {
		return nil
	}
	cohereMeta := map[string]any{}
	if billedUnits != nil {
		cohereMeta["billedUnits"] = *billedUnits
	}
	if hasLogprobs {
		if logprobs == nil {
			cohereMeta["logprobs"] = []CohereLogprob{}
		} else {
			cohereMeta["logprobs"] = slices.Clone(logprobs)
		}
	}
	return ProviderMetadata{"cohere": cohereMeta}
}

func getBilledUnits(usage *CohereUsage) *CohereBilledUnits {
	if usage == nil || usage.BilledUnits == nil {
		return nil
	}
	u := usage.BilledUnits
	if u.InputTokens == nil && u.OutputTokens == nil && u.SearchUnits == nil && u.Classifications == nil {
		return nil
	}
	return &CohereBilledUnits{
		InputTokens:     cloneIntPtr(u.InputTokens),
		OutputTokens:    cloneIntPtr(u.OutputTokens),
		SearchUnits:     cloneIntPtr(u.SearchUnits),
		Classifications: cloneIntPtr(u.Classifications),
	}
}

func cloneIntPtr(p *int) *int {
	if p == nil {
		return nil
	}
	return new(*p)
}
