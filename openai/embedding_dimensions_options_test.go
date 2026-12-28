package openai

import (
	"net/http"
	"testing"
)

func TestEmbeddingDimensionsFromOptionsAndProviderOptions(t *testing.T) {
	m := &openaiEmbeddingModel{provider: newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1"), modelID: "text-embedding-3-small"}

	dims := 256
	body := m.buildEmbedRequest(EmbedOptions{Values: []string{"hi"}, Dimensions: &dims})
	if body["dimensions"] != 256 {
		t.Errorf("Dimensions from opts = %v, want 256", body["dimensions"])
	}

	// ProviderOptions dimensions override top-level Dimensions.
	body = m.buildEmbedRequest(EmbedOptions{
		Values:     []string{"hi"},
		Dimensions: &dims,
		ProviderOptions: ProviderOptions{
			"openai": map[string]any{"dimensions": 512},
		},
	})
	if body["dimensions"] != 512 {
		t.Errorf("PO dimensions override = %v, want 512", body["dimensions"])
	}
}

func TestEmbeddingDimensionsSentOnWire(t *testing.T) {
	f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		return response(200, `{"data":[{"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":2}}`), nil
	}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	dims := 128
	_, err := p.Embedding("text-embedding-3-small").DoEmbed(t.Context(), EmbedOptions{
		Values:     []string{"hello"},
		Dimensions: &dims,
	})
	if err != nil {
		t.Fatalf("DoEmbed: %v", err)
	}
	body := decodeRequestBody(t, f.lastBody(t))
	if body["dimensions"] != float64(128) {
		t.Errorf("wire dimensions = %v, want 128", body["dimensions"])
	}
}
