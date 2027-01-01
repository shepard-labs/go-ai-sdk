package google

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestExtractionModel_DoExtract(t *testing.T) {
	var captured map[string]any
	p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &captured)
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{
			"candidates": [{
				"content": {"role": "model", "parts": [{"text": "{\"f0\":\"77\",\"f1\":3}"}]},
				"finishReason": "STOP"
			}],
			"usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 8, "totalTokenCount": 28}
		}`))
	}))

	em := p.ExtractionModel(ModelGemini35Flash)
	if em.Provider() != "google.extraction" {
		t.Errorf("Provider() = %q", em.Provider())
	}
	isInt := true
	res, err := em.DoExtract(context.Background(), ExtractionCallOptions{
		State: []DecisionStatePart{DecisionTextPart{Text: "order #77 ships in 3 days"}},
		Fields: map[string]ExtractionField{
			"orderId": {Type: "text", Instructions: "Order number"},
			"shipsIn": {Type: "number", Integer: &isInt},
		},
		ReferenceDate: "2026-11-11",
	})
	if err != nil {
		t.Fatalf("DoExtract: %v", err)
	}
	gc := captured["generationConfig"].(map[string]any)
	if gc["responseMimeType"] != "application/json" || gc["responseJsonSchema"] == nil {
		t.Errorf("expected structured json output config, got %+v", gc)
	}
	if res.Answers["orderId"].Value != "77" || res.Answers["shipsIn"].Value != float64(3) {
		t.Errorf("unexpected answers: %+v", res.Answers)
	}
	if *res.Usage.InputTokens != 20 || *res.Usage.OutputTokens != 8 {
		t.Errorf("unexpected usage: %+v", res.Usage)
	}
}

func TestExtractionModel_RefusalAndValidation(t *testing.T) {
	t.Run("content-filter returns refusal", func(t *testing.T) {
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"promptFeedback": {"blockReason": "SAFETY"}}`))
		}))
		res, err := p.ExtractionModel(ModelGemini35Flash).DoExtract(context.Background(), ExtractionCallOptions{
			Fields: map[string]ExtractionField{"a": {Type: "text"}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.Answers["a"].Type != "refusal" {
			t.Errorf("answer = %+v, want refusal", res.Answers["a"])
		}
	})

	t.Run("rejects empty fields and invalid list items", func(t *testing.T) {
		p := newTestProvider(t, nil)
		em := p.ExtractionModel(ModelGemini35Flash)
		if _, err := em.DoExtract(context.Background(), ExtractionCallOptions{}); err == nil {
			t.Error("expected error for empty fields")
		}
		if _, err := em.DoExtract(context.Background(), ExtractionCallOptions{
			Fields: map[string]ExtractionField{"tags": {Type: "list", Items: "bool"}},
		}); err == nil {
			t.Error("expected error for invalid list items type")
		}
	})

	t.Run("rejects non-stop finish reason and extra keys", func(t *testing.T) {
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"f0\":\"x\"}"}]},"finishReason":"MAX_TOKENS"}]}`))
		}))
		if _, err := p.ExtractionModel(ModelGemini35Flash).DoExtract(t.Context(), ExtractionCallOptions{
			Fields: map[string]ExtractionField{"a": {Type: "text"}},
		}); err == nil || !strings.Contains(err.Error(), "length") {
			t.Errorf("expected non-stop error, got %v", err)
		}

		p2 := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"f0\":\"x\",\"extra\":1}"}]},"finishReason":"STOP"}]}`))
		}))
		if _, err := p2.ExtractionModel(ModelGemini35Flash).DoExtract(t.Context(), ExtractionCallOptions{
			Fields: map[string]ExtractionField{"a": {Type: "text"}},
		}); err == nil || !strings.Contains(err.Error(), "exactly 1 fields") {
			t.Errorf("expected extra-key error, got %v", err)
		}
	})

	t.Run("handles data URL and rejects unknown URL scheme", func(t *testing.T) {
		parts, err := extractionStateContent([]DecisionStatePart{
			DecisionFilePart{URL: "data:text/plain;base64,aGVsbG8="},
		})
		if err != nil {
			t.Fatalf("extractionStateContent(data URL): %v", err)
		}
		fc, ok := parts[0].(FileContent)
		if !ok || fc.Data != "aGVsbG8=" || fc.MediaType != "text/plain" {
			t.Errorf("unexpected FileContent: %+v", parts[0])
		}
		if _, err := extractionStateContent([]DecisionStatePart{
			DecisionFilePart{URL: "file:///etc/passwd"},
		}); err == nil {
			t.Error("expected error for unsupported file:// scheme")
		}
	})
}
