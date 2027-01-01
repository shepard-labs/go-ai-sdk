package google_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	googlesdk "github.com/shepard-labs/go-ai-sdk/google"
	"github.com/shepard-labs/go-ai-sdk/llm/decision"
	decisiongoogle "github.com/shepard-labs/go-ai-sdk/llm/decision/google"
)

func TestGoogleDecisionAdapter(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(200)
		_, _ = w.Write([]byte(`{
			"answers": {"flag": {"type": "noul", "noul": 0.75}},
			"usage": {"total_input_tokens": 5, "total_output_tokens": 1}
		}`))
	}))
	defer srv.Close()

	client, err := decisiongoogle.NewClient(googlesdk.ProviderSettings{
		APIKey:  "k",
		BaseURL: srv.URL,
	}, googlesdk.ModelGeminiDecision1)
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	in := decision.StringInput("is it urgent?")
	res, err := client.Decide(context.Background(), decision.CallOptions{
		State:     []decision.StatePart{decision.TextStatePart{Text: "ASAP"}},
		Questions: map[string]decision.Question{"flag": decision.BooleanQuestion{Instructions: &in}},
	})
	if err != nil {
		t.Fatalf("Decide: %v", err)
	}
	ans, ok := res.Answers["flag"].(decision.BooleanAnswer)
	if !ok || ans.Probability != 0.75 {
		t.Fatalf("unexpected answer: %#v", res.Answers["flag"])
	}
	if res.Usage == nil || *res.Usage.InputTokens != 5 {
		t.Errorf("unexpected usage: %+v", res.Usage)
	}
}
