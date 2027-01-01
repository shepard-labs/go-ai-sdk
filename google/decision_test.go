package google

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

func strPtr(s string) *DecisionInput {
	in := StringDecisionInput(s)
	return &in
}

func TestDecisionModel_DoDecide_AllQuestionTypesAndResolution(t *testing.T) {
	var captured map[string]any
	var capturedPath string
	p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedPath = r.URL.Path
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &captured)
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{
			"answers": {
				"approved": {"type": "noul", "noul": 0.85, "confidence": 0.9},
				"category": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.8, "tech": 0.2}},
				"severity": {"type": "score", "score": 1.0, "probabilities": {"0": 0.1, "1": 0.9}, "legend": {"0": "low", "1": "high"}}
			},
			"usage": {"total_input_tokens": 12, "total_output_tokens": 3, "total_tokens": 15}
		}`))
	}))

	dm := p.DecisionModel(ModelGeminiDecision1)
	if dm.Provider() != "google.generative-ai.decision" {
		t.Errorf("Provider() = %q", dm.Provider())
	}
	res, err := dm.DoDecide(context.Background(), DecisionCallOptions{
		State: []DecisionStatePart{
			DecisionTextPart{Text: "ticket body"},
			DecisionJSONPart{Value: map[string]any{"tier": "pro"}},
			DecisionFilePart{MediaType: "application/pdf", Data: []byte("%PDF")},
			DecisionFilePart{MediaType: "image/png", URL: "https://example.com/a.png", ProviderOptions: ProviderOptions{"google": map[string]any{"resolution": "ultra_high"}}},
			DecisionFilePart{MediaType: "audio/mp3", Data: []byte("ID3")},
		},
		Questions: map[string]DecisionQuestion{
			"approved": DecisionBooleanQuestion{Instructions: strPtr("approve?"), Criteria: &DecisionBooleanCriteria{True: strPtr("yes"), False: strPtr("no")}},
			"category": DecisionChoiceQuestion{Instructions: strPtr("route?"), Criteria: map[string]*DecisionInput{"billing": strPtr("money"), "tech": nil}},
			"severity": DecisionScoreQuestion{Instructions: strPtr("rate?"), Criteria: []*DecisionInput{strPtr("low"), strPtr("high")}},
		},
		ProviderOptions: ProviderOptions{"google": map[string]any{"mediaResolution": "medium", "extra": true}},
	})
	if err != nil {
		t.Fatalf("DoDecide: %v", err)
	}
	if capturedPath != "/decisions" {
		t.Errorf("path = %q, want /decisions", capturedPath)
	}
	inputs := captured["input"].([]any)
	if inputs[2].(map[string]any)["type"] != "document" || inputs[2].(map[string]any)["resolution"] != "medium" {
		t.Errorf("pdf input = %+v", inputs[2])
	}
	if inputs[3].(map[string]any)["resolution"] != "ultra_high" {
		t.Errorf("image per-file resolution override failed: %+v", inputs[3])
	}
	if _, hasRes := inputs[4].(map[string]any)["resolution"]; hasRes {
		t.Errorf("audio must not inherit mediaResolution: %+v", inputs[4])
	}
	if *res.Answers["approved"].Probability != 0.85 || res.Answers["category"].Choice != "billing" || *res.Answers["severity"].Score != 1.0 {
		t.Errorf("unexpected answers: %+v", res.Answers)
	}
	if *res.Usage.InputTokens != 12 || *res.Usage.TotalTokens != 15 {
		t.Errorf("unexpected usage: %+v", res.Usage)
	}
	if len(res.Warnings) != 1 || res.Warnings[0].Feature != "providerOptions.google.extra" {
		t.Errorf("warnings = %+v", res.Warnings)
	}
}

func TestDecisionModel_PromptBlockAndValidationAndStringErrorCode(t *testing.T) {
	t.Run("prompt block returns refusal answers", func(t *testing.T) {
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"prompt_feedback": {"block_reason": "SAFETY", "block_reason_message": "unsafe"}}`))
		}))
		res, err := p.EvaluationModel(ModelGeminiDecision2).DoDecide(context.Background(), DecisionCallOptions{
			Questions: map[string]DecisionQuestion{"ok": DecisionBooleanQuestion{Instructions: strPtr("ok?")}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.Answers["ok"].Type != "refusal" {
			t.Errorf("answer = %+v, want refusal", res.Answers["ok"])
		}
	})

	t.Run("string error code surfaced cleanly", func(t *testing.T) {
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"error": {"code": "invalid_request", "message": "bad input"}}`))
		}))
		_, err := p.DecisionModel(ModelGeminiDecision1).DoDecide(context.Background(), DecisionCallOptions{
			Questions: map[string]DecisionQuestion{"ok": DecisionBooleanQuestion{Instructions: strPtr("ok?")}},
		})
		var apiErr *APICallError
		if !errors.As(err, &apiErr) || apiErr.Code != "invalid_request" {
			t.Fatalf("expected APICallError with string code invalid_request, got %v", err)
		}
	})

	t.Run("rejects audio resolution", func(t *testing.T) {
		p := newTestProvider(t, nil)
		_, err := p.DecisionModel(ModelGeminiDecision1).DoDecide(context.Background(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionFilePart{
				MediaType:       "audio/mp3",
				Data:            []byte("x"),
				ProviderOptions: ProviderOptions{"google": map[string]any{"resolution": "low"}},
			}},
			Questions: map[string]DecisionQuestion{"ok": DecisionBooleanQuestion{Instructions: strPtr("ok?")}},
		})
		if err == nil || !strings.Contains(err.Error(), "audio") {
			t.Errorf("expected audio resolution error, got %v", err)
		}
	})
}
