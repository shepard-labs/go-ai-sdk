package openaicompatible

import (
	"encoding/json"
	"testing"
)

func TestUsageConversion(t *testing.T) {
	usage := defaultChatUsage(nil)
	if usage.InputTokens.Total != nil || usage.OutputTokens.Total != nil || usage.Raw != nil {
		t.Fatalf("nil usage = %#v", usage)
	}
	raw := json.RawMessage(`{"prompt_tokens":10}`)
	usage = defaultChatUsage(&OpenAICompatibleTokenUsage{Raw: raw})
	if *usage.InputTokens.Total != 0 || *usage.InputTokens.NoCache != 0 || *usage.InputTokens.CacheRead != 0 || *usage.OutputTokens.Total != 0 || *usage.OutputTokens.Text != 0 || *usage.OutputTokens.Reasoning != 0 || string(usage.Raw) != string(raw) {
		t.Fatalf("missing numeric fields usage = %#v", usage)
	}
	prompt, completion, cached, reasoning, accepted, rejected := 10, 7, 3, 2, 5, 6
	usage = defaultChatUsage(&OpenAICompatibleTokenUsage{
		PromptTokens:     &prompt,
		CompletionTokens: &completion,
		PromptTokensDetails: &PromptTokensDetails{
			CachedTokens: &cached,
		},
		CompletionTokensDetails: &struct {
			ReasoningTokens          *int
			AcceptedPredictionTokens *int
			RejectedPredictionTokens *int
		}{ReasoningTokens: &reasoning, AcceptedPredictionTokens: &accepted, RejectedPredictionTokens: &rejected},
	})
	if *usage.InputTokens.Total != 10 || *usage.InputTokens.NoCache != 7 || *usage.InputTokens.CacheRead != 3 || usage.InputTokens.CacheWrite != nil || *usage.OutputTokens.Total != 7 || *usage.OutputTokens.Text != 5 || *usage.OutputTokens.Reasoning != 2 {
		t.Fatalf("usage = %#v", usage)
	}
	metadata := predictionTokenMetadata("my-provider", ProviderOptions{"myProvider": {}}, &OpenAICompatibleTokenUsage{CompletionTokensDetails: &struct {
		ReasoningTokens          *int
		AcceptedPredictionTokens *int
		RejectedPredictionTokens *int
	}{AcceptedPredictionTokens: &accepted, RejectedPredictionTokens: &rejected}})
	inner := metadata["myProvider"].(map[string]any)
	if inner["acceptedPredictionTokens"] != 5 || inner["rejectedPredictionTokens"] != 6 {
		t.Fatalf("metadata = %#v", metadata)
	}
}

func TestCompletionAndEmbeddingUsage(t *testing.T) {
	prompt, completion := 4, 2
	usage := completionUsage(&OpenAICompatibleCompletionUsage{PromptTokens: &prompt, CompletionTokens: &completion, Raw: json.RawMessage(`{}`)})
	if *usage.InputTokens.Total != 4 || *usage.InputTokens.NoCache != 4 || usage.InputTokens.CacheRead != nil || *usage.OutputTokens.Total != 2 || *usage.OutputTokens.Text != 2 || usage.OutputTokens.Reasoning != nil || string(usage.Raw) != `{}` {
		t.Fatalf("completion usage = %#v", usage)
	}
	if embeddingUsage(nil) != nil {
		t.Fatalf("nil embedding usage should be nil")
	}
	if got := embeddingUsage(&prompt); got == nil || got.Tokens != 4 {
		t.Fatalf("embedding usage = %#v", got)
	}
}

func TestUsageTextTokensClampedToZero(t *testing.T) {
	prompt, completion, reasoning := 10, 5, 8
	usage := defaultChatUsage(&OpenAICompatibleTokenUsage{
		PromptTokens:     &prompt,
		CompletionTokens: &completion,
		CompletionTokensDetails: &struct {
			ReasoningTokens          *int
			AcceptedPredictionTokens *int
			RejectedPredictionTokens *int
		}{ReasoningTokens: &reasoning},
	})
	if usage.OutputTokens.Text == nil || *usage.OutputTokens.Text != 0 {
		t.Fatalf("OutputTokens.Text = %v, want 0", usage.OutputTokens.Text)
	}
	if *usage.OutputTokens.Total != 5 || *usage.OutputTokens.Reasoning != 8 {
		t.Fatalf("OutputTokens = %#v", usage.OutputTokens)
	}
}

func TestUsageCacheWriteTokens(t *testing.T) {
	t.Run("positive cache_write_tokens", func(t *testing.T) {
		prompt, cached, cacheWrite := 10, 3, 4
		usage := defaultChatUsage(&OpenAICompatibleTokenUsage{
			PromptTokens: &prompt,
			PromptTokensDetails: &PromptTokensDetails{
				CachedTokens:     &cached,
				CacheWriteTokens: &cacheWrite,
			},
		})
		if usage.InputTokens.CacheWrite == nil || *usage.InputTokens.CacheWrite != 4 {
			t.Fatalf("CacheWrite = %v, want 4", usage.InputTokens.CacheWrite)
		}
		if usage.InputTokens.NoCache == nil || *usage.InputTokens.NoCache != 3 {
			t.Fatalf("NoCache = %v, want 3", usage.InputTokens.NoCache)
		}
		if usage.InputTokens.CacheRead == nil || *usage.InputTokens.CacheRead != 3 {
			t.Fatalf("CacheRead = %v, want 3", usage.InputTokens.CacheRead)
		}
	})

	t.Run("zero cache_write_tokens preserved vs nil", func(t *testing.T) {
		prompt, cached, zero := 10, 3, 0
		usage := defaultChatUsage(&OpenAICompatibleTokenUsage{
			PromptTokens: &prompt,
			PromptTokensDetails: &PromptTokensDetails{
				CachedTokens:     &cached,
				CacheWriteTokens: &zero,
			},
		})
		if usage.InputTokens.CacheWrite == nil || *usage.InputTokens.CacheWrite != 0 {
			t.Fatalf("CacheWrite = %v, want pointer to 0", usage.InputTokens.CacheWrite)
		}
		if *usage.InputTokens.NoCache != 7 {
			t.Fatalf("NoCache = %d, want 7", *usage.InputTokens.NoCache)
		}
	})

	t.Run("chatUsageShape json unmarshal and toPublic", func(t *testing.T) {
		var shape chatUsageShape
		if err := json.Unmarshal([]byte(`{"prompt_tokens":20,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":5,"cache_write_tokens":6}}`), &shape); err != nil {
			t.Fatalf("json.Unmarshal error = %v", err)
		}
		pub := shape.toPublic()
		if pub.PromptTokensDetails == nil || pub.PromptTokensDetails.CacheWriteTokens == nil || *pub.PromptTokensDetails.CacheWriteTokens != 6 {
			t.Fatalf("toPublic PromptTokensDetails = %#v", pub.PromptTokensDetails)
		}
		usage := defaultChatUsage(pub)
		if *usage.InputTokens.NoCache != 9 || *usage.InputTokens.CacheRead != 5 || *usage.InputTokens.CacheWrite != 6 {
			t.Fatalf("usage = %#v", usage)
		}
	})

	t.Run("cached_tokens plus cache_write_tokens exceeding prompt_tokens clamps NoCache to zero", func(t *testing.T) {
		prompt, cached, cacheWrite := 10, 7, 6
		usage := defaultChatUsage(&OpenAICompatibleTokenUsage{
			PromptTokens: &prompt,
			PromptTokensDetails: &PromptTokensDetails{
				CachedTokens:     &cached,
				CacheWriteTokens: &cacheWrite,
			},
		})
		if usage.InputTokens.NoCache == nil || *usage.InputTokens.NoCache != 0 {
			t.Fatalf("NoCache = %v, want 0", usage.InputTokens.NoCache)
		}
		if *usage.InputTokens.Total != 10 || *usage.InputTokens.CacheRead != 7 || *usage.InputTokens.CacheWrite != 6 {
			t.Fatalf("InputTokens = %#v", usage.InputTokens)
		}
	})

	t.Run("negative cache_write_tokens does not inflate NoCache", func(t *testing.T) {
		prompt, cached, negWrite := 10, 3, -5
		usage := defaultChatUsage(&OpenAICompatibleTokenUsage{
			PromptTokens: &prompt,
			PromptTokensDetails: &PromptTokensDetails{
				CachedTokens:     &cached,
				CacheWriteTokens: &negWrite,
			},
		})
		if usage.InputTokens.NoCache == nil || *usage.InputTokens.NoCache != 7 {
			t.Fatalf("NoCache = %v, want 7", usage.InputTokens.NoCache)
		}
		if usage.InputTokens.CacheWrite == nil || *usage.InputTokens.CacheWrite != -5 {
			t.Fatalf("CacheWrite = %v, want -5", usage.InputTokens.CacheWrite)
		}
	})
}
