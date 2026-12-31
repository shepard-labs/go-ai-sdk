package openaicompatible

import (
	"context"
	"errors"
	"net/http"
	"os"
	"testing"
)

func TestProviderCreateValid(t *testing.T) {
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme"})
	if p.Name() != "acme" {
		t.Fatalf("Name() = %q", p.Name())
	}
	if p.Err() != nil {
		t.Fatalf("Err() = %v", p.Err())
	}
}

func TestProviderMissingBaseURLAndName(t *testing.T) {
	t.Run("missing base URL", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{Name: "acme"})
		if !errors.Is(p.Err(), ErrMissingBaseURL) {
			t.Fatalf("Err() = %v, want ErrMissingBaseURL", p.Err())
		}
		_, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{})
		if !errors.Is(err, ErrMissingBaseURL) {
			t.Fatalf("model error = %v, want ErrMissingBaseURL", err)
		}
	})

	t.Run("missing name", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: " \t"})
		if !errors.Is(p.Err(), ErrMissingName) {
			t.Fatalf("Err() = %v, want ErrMissingName", p.Err())
		}
		_, err := p.Embedding("m").DoEmbed(context.Background(), EmbedOptions{})
		if !errors.Is(err, ErrMissingName) {
			t.Fatalf("model error = %v, want ErrMissingName", err)
		}
	})

	t.Run("joined", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{})
		if !errors.Is(p.Err(), ErrMissingBaseURL) || !errors.Is(p.Err(), ErrMissingName) {
			t.Fatalf("Err() = %v, want both missing errors", p.Err())
		}
	})
}

func TestProviderModelFactories(t *testing.T) {
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/", Name: "acme"})
	for name, model := range map[string]LanguageModel{
		"Model":         p.Model("free form/chat"),
		"LanguageModel": p.LanguageModel("free form/chat"),
		"ChatModel":     p.ChatModel("free form/chat"),
		"Chat":          p.Chat("free form/chat"),
	} {
		if model.Provider() != "acme.chat" {
			t.Fatalf("%s provider = %q", name, model.Provider())
		}
		if model.ModelID() != "free form/chat" {
			t.Fatalf("%s model ID = %q", name, model.ModelID())
		}
	}
	for name, model := range map[string]LanguageModel{
		"CompletionModel": p.CompletionModel("free form/completion"),
		"Completion":      p.Completion("free form/completion"),
	} {
		if model.Provider() != "acme.completion" {
			t.Fatalf("%s provider = %q", name, model.Provider())
		}
	}
	for name, model := range map[string]EmbeddingModel{
		"EmbeddingModel":     p.EmbeddingModel("free form/embedding"),
		"Embedding":          p.Embedding("free form/embedding"),
		"TextEmbeddingModel": p.TextEmbeddingModel("free form/embedding"),
	} {
		if model.Provider() != "acme.embedding" {
			t.Fatalf("%s provider = %q", name, model.Provider())
		}
	}
	for name, model := range map[string]ImageModel{
		"ImageModel": p.ImageModel("free form/image"),
		"Image":      p.Image("free form/image"),
	} {
		if model.Provider() != "acme.image" {
			t.Fatalf("%s provider = %q", name, model.Provider())
		}
	}
}

func TestProviderAliasesCompile(t *testing.T) {
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme"})
	var _ ChatLanguageModel = p.Chat("chat")
	var _ CompletionLanguageModel = p.Completion("completion")
	var _ EmbeddingModel = p.Embedding("embedding")
	var _ ImageModel = p.Image("image")
	var _ *OpenAICompatibleChatLanguageModel = p.Chat("chat").(*openAICompatibleChatLanguageModel)
	var _ *OpenAICompatibleCompletionLanguageModel = p.Completion("completion").(*openAICompatibleCompletionLanguageModel)
	var _ *OpenAICompatibleEmbeddingModel = p.Embedding("embedding").(*openAICompatibleEmbeddingModel)
	var _ *OpenAICompatibleImageModel = p.Image("image").(*openAICompatibleImageModel)
}

func TestProviderDoesNotReadEnvironmentForAPIKey(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "from-env")
	t.Setenv("ANTHROPIC_API_KEY", "from-env")
	f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}}).(*openAICompatibleProvider)
	_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("executeJSON error = %v", err)
	}
	if got := f.requests[0].Header.Get("Authorization"); got != "" {
		t.Fatalf("Authorization = %q, want empty", got)
	}
	if os.Getenv("OPENAI_API_KEY") == "" {
		t.Fatal("test environment was not set")
	}
}

func TestProviderWaveASettingsAndNextToolCallID(t *testing.T) {
	t.Run("settings wired", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL:                      "https://example.test",
			Name:                         "acme",
			SupportsMultiPartToolContent: true,
			MapReasoning: func(r ReasoningEffort, warnings *[]Warning) string {
				return string(r)
			},
			TransformRequestBodyWithWarnings: func(body map[string]any, warnings *[]Warning) map[string]any {
				return body
			},
		}).(*openAICompatibleProvider)
		if !p.supportsMultiPartToolContent || p.mapReasoning == nil || p.transformRequestBodyWithWarnings == nil {
			t.Fatalf("wave A settings not wired: %+v", p)
		}
	})

	t.Run("nextToolCallID uses GenerateID when provided", func(t *testing.T) {
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL:    "https://example.test",
			Name:       "acme",
			GenerateID: func() string { return "custom-id-1" },
		}).(*openAICompatibleProvider)
		if got := p.nextToolCallID(); got != "custom-id-1" {
			t.Fatalf("nextToolCallID() = %q, want custom-id-1", got)
		}
	})

	t.Run("nextToolCallID generates unique non-empty fallback when GenerateID is nil or empty", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test",
			Name:    "acme",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)
		id1 := p.nextToolCallID()
		id2 := p.nextToolCallID()
		if id1 == "" || id2 == "" || id1 == id2 {
			t.Fatalf("nextToolCallID() = %q, %q; want distinct non-empty IDs", id1, id2)
		}
		// Ensure x-request-id is still omitted when GenerateID is nil.
		if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil); err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		if got := f.requests[0].Header.Get("x-request-id"); got != "" {
			t.Fatalf("x-request-id = %q, want empty when GenerateID is nil", got)
		}

		pEmpty := CreateOpenAICompatible(ProviderSettings{
			BaseURL:    "https://example.test",
			Name:       "acme",
			GenerateID: func() string { return "" },
		}).(*openAICompatibleProvider)
		if got := pEmpty.nextToolCallID(); got == "" {
			t.Fatalf("nextToolCallID() returned empty string when GenerateID returned empty")
		}

		pWhitespace := CreateOpenAICompatible(ProviderSettings{
			BaseURL:    "https://example.test",
			Name:       "acme",
			GenerateID: func() string { return "  \t\n  " },
		}).(*openAICompatibleProvider)
		if got := pWhitespace.nextToolCallID(); got == "" || got == "  \t\n  " {
			t.Fatalf("nextToolCallID() = %q, want generated fallback ID for whitespace GenerateID", got)
		}

		pTrimmed := CreateOpenAICompatible(ProviderSettings{
			BaseURL:    "https://example.test",
			Name:       "acme",
			GenerateID: func() string { return "  trimmed-id  " },
		}).(*openAICompatibleProvider)
		if got := pTrimmed.nextToolCallID(); got != "trimmed-id" {
			t.Fatalf("nextToolCallID() = %q, want trimmed-id", got)
		}
	})
}
