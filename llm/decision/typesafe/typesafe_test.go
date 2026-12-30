package typesafe

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/llm/decision"
	typesafesdk "github.com/shepard-labs/go-ai-sdk/typesafe"
)

const coreResponse = `{
	"model": "jev-1.13.0",
	"answers": {
		"department": {"type": "choice", "choice": "billing", "confidence": 1.0, "probabilities": {"technical": 0.0, "other": 0.0, "billing": 1.0}},
		"severity": {"type": "score", "score": 0.97, "confidence": 0.64, "probabilities": {"0": 0.13, "1": 0.76, "2": 0.11}},
		"requestsRefund": {"type": "noul", "noul": 0.99}
	},
	"usage": {"input_tokens": 471, "output_tokens": 71}
}`

// recordedRequest captures one HTTP request observed by the test server.
type recordedRequest struct {
	Header http.Header
	Body   []byte
}

// decisionServer serves body for every request and records what it received.
func decisionServer(t *testing.T, status int, body string) (*httptest.Server, *[]recordedRequest) {
	t.Helper()
	var requests []recordedRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		requests = append(requests, recordedRequest{Header: r.Header.Clone(), Body: b})
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv, &requests
}

func coreCallOptions() decision.CallOptions {
	return decision.CallOptions{
		State: []decision.StatePart{
			decision.JSONStatePart{Value: json.RawMessage(`{"message":"I was charged twice. Please refund the duplicate.","order":{"amount":49}}`)},
		},
		Questions: map[string]decision.Question{
			"department": decision.ChoiceQuestion{
				Instructions: ptr(decision.JSONInput(map[string]any{"question": "Which team should handle this?"})),
				Criteria: map[string]*decision.Input{
					"billing":   ptr(decision.JSONInput(map[string]any{"includes": []any{"Charges", "Invoices", "Refunds"}})),
					"technical": ptr(decision.JSONInput([]any{"Bugs", "Outages"})),
					"other":     ptr(decision.NullInput()),
				},
			},
			"severity": decision.ScoreQuestion{
				Instructions: ptr(decision.JSONInput([]any{"How severe is the issue?"})),
				Criteria: []*decision.Input{
					ptr(decision.JSONInput(map[string]any{"meaning": "Cosmetic; functionality works"})),
					ptr(decision.StringInput("Functionality impaired; workaround exists")),
					ptr(decision.StringInput("Blocking; no workaround")),
				},
			},
			"requestsRefund": decision.BooleanQuestion{
				Instructions: ptr(decision.StringInput("Is the customer requesting a refund?")),
				Criteria: &decision.BooleanCriteria{
					True:  ptr(decision.JSONInput(map[string]any{"meaning": "Explicit request for money back"})),
					False: ptr(decision.NullInput()),
				},
			},
		},
	}
}

func ptr[T any](v T) *T { return &v }

func TestDecideCoreScenario(t *testing.T) {
	srv, requests := decisionServer(t, 200, coreResponse)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	opts := coreCallOptions()
	opts.Headers = map[string]string{"X-Custom": "call"}
	opts.ProviderOptions = decision.ProviderOptions{"typesafe": {"temperature": 0}}
	result, err := client.Decide(t.Context(), opts)
	if err != nil {
		t.Fatal(err)
	}

	// Wire request: one call, JSON body, boolean renamed to noul on the wire
	// even though the neutral API says boolean.
	if len(*requests) != 1 {
		t.Fatalf("requests = %d", len(*requests))
	}
	req := (*requests)[0]
	if got := req.Header.Get("Authorization"); got != "Bearer test-api-key" {
		t.Fatalf("authorization = %q", got)
	}
	if got := req.Header.Get("Content-Type"); got != "application/json" {
		t.Fatalf("content-type = %q", got)
	}
	if got := req.Header.Get("X-Custom"); got != "call" {
		t.Fatalf("x-custom = %q", got)
	}
	if got := req.Header.Get("TypeSafe-Danger-Zone-Images"); got != "" {
		t.Fatalf("images header = %q, want absent", got)
	}
	var wire map[string]any
	if err := json.Unmarshal(req.Body, &wire); err != nil {
		t.Fatal(err)
	}
	if wire["model"] != "jev-latest" {
		t.Fatalf("model = %v", wire["model"])
	}
	wantState := map[string]any{"message": "I was charged twice. Please refund the duplicate.", "order": map[string]any{"amount": float64(49)}}
	if !reflect.DeepEqual(wire["state"], wantState) {
		t.Fatalf("state = %v", wire["state"])
	}
	questions, ok := wire["questions"].(map[string]any)
	if !ok {
		t.Fatalf("questions = %v", wire["questions"])
	}
	if got := questions["department"].(map[string]any)["type"]; got != "choice" {
		t.Fatalf("department type = %v", got)
	}
	if got := questions["severity"].(map[string]any)["type"]; got != "score" {
		t.Fatalf("severity type = %v", got)
	}
	if got := questions["requestsRefund"].(map[string]any)["type"]; got != "noul" {
		t.Fatalf("requestsRefund type = %v, want noul on the wire", got)
	}
	if strings.Contains(string(req.Body), `"boolean"`) {
		t.Fatal("wire body must not contain the neutral boolean type name")
	}

	// Neutral result mapping.
	wantAnswers := map[string]decision.Answer{
		"department":     decision.ChoiceAnswer{Choice: "billing", Probabilities: map[string]float64{"technical": 0, "other": 0, "billing": 1}},
		"severity":       decision.ScoreAnswer{Score: 0.97, Probabilities: map[string]float64{"0": 0.13, "1": 0.76, "2": 0.11}},
		"requestsRefund": decision.BooleanAnswer{Probability: 0.99},
	}
	if !reflect.DeepEqual(result.Answers, wantAnswers) {
		t.Fatalf("answers = %#v", result.Answers)
	}
	if result.Rounding != (decision.Rounding{ProbabilityDecimals: 2, ScoreDecimals: 2}) {
		t.Fatalf("rounding = %+v", result.Rounding)
	}
	confidence, ok := result.ProviderMetadata["typesafe"]["confidence"].(map[string]float64)
	if !ok {
		t.Fatalf("confidence metadata = %#v", result.ProviderMetadata)
	}
	if !reflect.DeepEqual(confidence, map[string]float64{"department": 1, "severity": 0.64}) {
		t.Fatalf("confidence = %v", confidence)
	}
	legend, ok := result.ProviderMetadata["typesafe"]["legend"].(map[string]map[string]any)
	if !ok {
		t.Fatalf("legend metadata = %#v", result.ProviderMetadata)
	}
	if !reflect.DeepEqual(legend, map[string]map[string]any{}) {
		t.Fatalf("legend = %v", legend)
	}
	if result.Usage == nil || *result.Usage.InputTokens != 471 || *result.Usage.OutputTokens != 71 {
		t.Fatalf("usage = %+v", result.Usage)
	}
	if result.Response.ModelID != "jev-1.13.0" {
		t.Fatalf("response model = %q", result.Response.ModelID)
	}
	if len(result.Response.Body) == 0 {
		t.Fatal("response body is empty")
	}
	wantWarnings := []decision.Warning{{Type: "unsupported", Feature: "providerOptions.typesafe.temperature"}}
	if !reflect.DeepEqual(result.Warnings, wantWarnings) {
		t.Fatalf("warnings = %+v", result.Warnings)
	}
}

func TestDecideImageScenario(t *testing.T) {
	const imageResponse = `{
		"model": "jev-1.14.0",
		"answers": {
			"logo": {"type": "box", "box": {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.5}, "confidence": 0.9},
			"hasCat": {"type": "noul", "noul": 0.75}
		},
		"usage": {"input_tokens": 100, "output_tokens": 10}
	}`
	srv, requests := decisionServer(t, 200, imageResponse)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	png := []byte{0x89, 0x50, 0x4E, 0x47}
	result, err := client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{
			decision.TextStatePart{Text: "Look at this photo."},
			decision.FileStatePart{MediaType: "image/png", Data: png, Reference: "cat-photo"},
		},
		Questions: map[string]decision.Question{
			"logo":   decision.BoxQuestion{Instructions: decision.StringInput("Locate the logo.")},
			"hasCat": decision.BooleanQuestion{Instructions: ptr(decision.StringInput("Is there a cat?"))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if len(*requests) != 1 {
		t.Fatalf("requests = %d", len(*requests))
	}
	req := (*requests)[0]
	if got := req.Header.Get("TypeSafe-Danger-Zone-Images"); got != "true" {
		t.Fatalf("images header = %q", got)
	}

	// Parse the multipart request: a request.json part plus one image part.
	mediaType, params, err := mime.ParseMediaType(req.Header.Get("Content-Type"))
	if err != nil || !strings.HasPrefix(mediaType, "multipart/") {
		t.Fatalf("content type %q: %v", req.Header.Get("Content-Type"), err)
	}
	mr := multipart.NewReader(bytes.NewReader(req.Body), params["boundary"])
	parts := map[string]struct {
		filename string
		data     []byte
	}{}
	for {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(part)
		if err != nil {
			t.Fatal(err)
		}
		parts[part.FormName()] = struct {
			filename string
			data     []byte
		}{part.FileName(), data}
	}
	requestPart, ok := parts["request"]
	if !ok || requestPart.filename != "request.json" {
		t.Fatalf("request part = %+v", parts)
	}
	imagePart, ok := parts["image-1"]
	if !ok {
		t.Fatalf("image part missing: %v", parts)
	}
	if imagePart.filename != "image-1.png" {
		t.Fatalf("image filename = %q", imagePart.filename)
	}
	if string(imagePart.data) != string(png) {
		t.Fatalf("image bytes = %v", imagePart.data)
	}

	var wire map[string]any
	if err := json.Unmarshal(requestPart.data, &wire); err != nil {
		t.Fatal(err)
	}
	wantAssets := map[string]any{"cat-photo": map[string]any{"type": "image", "part": "image-1"}}
	if !reflect.DeepEqual(wire["assets"], wantAssets) {
		t.Fatalf("assets = %v", wire["assets"])
	}
	if wire["state"] != "Look at this photo.\ncat-photo" {
		t.Fatalf("state = %v", wire["state"])
	}
	questions := wire["questions"].(map[string]any)
	wantBox := map[string]any{"type": "box", "instructions": "Locate the logo."}
	if !reflect.DeepEqual(questions["logo"], wantBox) {
		t.Fatalf("box question = %v", questions["logo"])
	}
	if got := questions["hasCat"].(map[string]any)["type"]; got != "noul" {
		t.Fatalf("hasCat type = %v, want noul on the wire", got)
	}

	// Neutral result mapping.
	if got, ok := result.Answers["logo"].(decision.BoxAnswer); !ok {
		t.Fatalf("logo answer = %#v", result.Answers["logo"])
	} else if got.Box != (decision.Box{Top: 0.1, Bottom: 0.4, Left: 0.2, Right: 0.5}) {
		t.Fatalf("box = %+v", got.Box)
	}
	if got, ok := result.Answers["hasCat"].(decision.BooleanAnswer); !ok {
		t.Fatalf("hasCat answer = %#v", result.Answers["hasCat"])
	} else if got.Probability != 0.75 {
		t.Fatalf("probability = %v", got.Probability)
	}
	confidence := result.ProviderMetadata["typesafe"]["confidence"].(map[string]float64)
	if !reflect.DeepEqual(confidence, map[string]float64{"logo": 0.9}) {
		t.Fatalf("confidence = %v, want box only (boolean has none)", confidence)
	}
	if result.Response.ModelID != "jev-1.14.0" {
		t.Fatalf("response model = %q", result.Response.ModelID)
	}
}

// stubModel is a typesafe.DecisionModel with a restricted supported set.
type stubModel struct {
	supported []typesafesdk.QuestionType
	calls     int
}

func (m *stubModel) ModelID() string  { return "stub" }
func (m *stubModel) Provider() string { return "typesafe.decision" }
func (m *stubModel) SupportedQuestionTypes() []typesafesdk.QuestionType {
	return m.supported
}
func (m *stubModel) DoDecide(ctx context.Context, opts typesafesdk.DecisionCallOptions) (*typesafesdk.DecisionResult, error) {
	m.calls++
	return &typesafesdk.DecisionResult{Answers: map[string]typesafesdk.Answer{}}, nil
}

func TestDecideUnsupportedQuestionTypeRejectedBeforeIO(t *testing.T) {
	model := &stubModel{supported: []typesafesdk.QuestionType{typesafesdk.QuestionTypeChoice}}
	client := NewAdapter(model)
	_, err := client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{decision.TextStatePart{Text: "test"}},
		Questions: map[string]decision.Question{
			"requestsRefund": decision.BooleanQuestion{Instructions: ptr(decision.StringInput("Refund?"))},
		},
	})
	var unsupported *decision.UnsupportedQuestionTypeError
	if !errors.As(err, &unsupported) {
		t.Fatalf("err = %v (%T)", err, err)
	}
	if unsupported.QuestionID != "requestsRefund" || unsupported.Type != decision.QuestionTypeBoolean {
		t.Fatalf("unsupported = %+v", unsupported)
	}
	if model.calls != 0 {
		t.Fatalf("model calls = %d, want 0 (rejected before I/O)", model.calls)
	}
}

func TestSupportedQuestionTypes(t *testing.T) {
	model := &stubModel{supported: []typesafesdk.QuestionType{typesafesdk.QuestionTypeChoice, typesafesdk.QuestionTypeBox}}
	got := NewAdapter(model).SupportedQuestionTypes()
	want := []decision.QuestionType{decision.QuestionTypeChoice, decision.QuestionTypeBox}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("supported = %v, want %v", got, want)
	}
}

func TestNewClientAPIKeyHandling(t *testing.T) {
	t.Run("missing key", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		_, err := NewClient(typesafesdk.ProviderSettings{}, "jev-latest")
		if !errors.Is(err, typesafesdk.ErrMissingAPIKey) {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("explicit key", func(t *testing.T) {
		client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key"}, "jev-latest")
		if err != nil {
			t.Fatal(err)
		}
		if got := client.SupportedQuestionTypes(); len(got) != 4 {
			t.Fatalf("supported = %v", got)
		}
	})
	t.Run("api key resolver without static key", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		srv, requests := decisionServer(t, 200, `{"model":"jev-1.14.0","answers":{"ok":{"type":"noul","noul":0.9}}}`)
		client, err := NewClient(typesafesdk.ProviderSettings{
			BaseURL: srv.URL,
			APIKeyResolver: func(context.Context) (string, error) {
				return "resolved-api-key", nil
			},
		}, "jev-latest")
		if err != nil {
			t.Fatalf("NewClient with APIKeyResolver failed: %v", err)
		}
		_, err = client.Decide(t.Context(), decision.CallOptions{
			State:     []decision.StatePart{decision.TextStatePart{Text: "hello"}},
			Questions: map[string]decision.Question{"ok": decision.BooleanQuestion{}},
		})
		if err != nil {
			t.Fatalf("Decide: %v", err)
		}
		if len(*requests) != 1 || (*requests)[0].Header.Get("Authorization") != "Bearer resolved-api-key" {
			t.Fatalf("requests = %+v", *requests)
		}
	})
}

func TestDecideForwardsUnsupportedCallOptions(t *testing.T) {
	srv, requests := decisionServer(t, 200, `{"model":"jev-1.14.0","answers":{"ok":{"type":"noul","noul":0.8}}}`)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	result, err := client.Decide(t.Context(), decision.CallOptions{
		State:           []decision.StatePart{decision.TextStatePart{Text: "hello"}},
		Questions:       map[string]decision.Question{"ok": decision.BooleanQuestion{}},
		MaxOutputTokens: ptr(256),
		Reasoning:       ptr("high"),
	})
	if err != nil {
		t.Fatal(err)
	}

	wantWarnings := []decision.Warning{
		{Type: "unsupported", Feature: "maxOutputTokens"},
		{Type: "unsupported", Feature: "reasoning"},
	}
	if !reflect.DeepEqual(result.Warnings, wantWarnings) {
		t.Fatalf("warnings = %+v, want %+v", result.Warnings, wantWarnings)
	}

	if len(*requests) != 1 {
		t.Fatalf("requests = %d", len(*requests))
	}
	var wire map[string]any
	if err := json.Unmarshal((*requests)[0].Body, &wire); err != nil {
		t.Fatal(err)
	}
	for _, forbidden := range []string{"maxOutputTokens", "max_output_tokens", "reasoning"} {
		if _, exists := wire[forbidden]; exists {
			t.Fatalf("wire body must not include %q: %s", forbidden, (*requests)[0].Body)
		}
	}
}

func TestDecideBoxQuestionInstructionsOmittedVsNull(t *testing.T) {
	const boxResponse = `{
		"model": "jev-1.14.0",
		"answers": {
			"omitted": {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4}, "confidence": 0.8},
			"rawNil": {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4}, "confidence": 0.8},
			"explicitNull": {"type": "box", "box": {"top": 0.2, "bottom": 0.3, "left": 0.4, "right": 0.5}, "confidence": 0.9},
			"rawNull": {"type": "box", "box": {"top": 0.2, "bottom": 0.3, "left": 0.4, "right": 0.5}, "confidence": 0.9}
		}
	}`
	srv, requests := decisionServer(t, 200, boxResponse)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	_, err = client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{decision.TextStatePart{Text: "check boxes"}},
		Questions: map[string]decision.Question{
			"omitted":      decision.BoxQuestion{},
			"rawNil":       decision.BoxQuestion{Instructions: decision.RawInput(nil)},
			"explicitNull": decision.BoxQuestion{Instructions: decision.NullInput()},
			"rawNull":      decision.BoxQuestion{Instructions: decision.RawInput(json.RawMessage("null"))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if len(*requests) != 1 {
		t.Fatalf("requests = %d", len(*requests))
	}
	var wire struct {
		Questions map[string]map[string]json.RawMessage `json:"questions"`
	}
	if err := json.Unmarshal((*requests)[0].Body, &wire); err != nil {
		t.Fatal(err)
	}

	for _, id := range []string{"omitted", "rawNil"} {
		if _, has := wire.Questions[id]["instructions"]; has {
			t.Fatalf("%s BoxQuestion sent instructions: %s", id, (*requests)[0].Body)
		}
	}
	for _, id := range []string{"explicitNull", "rawNull"} {
		rawNull, has := wire.Questions[id]["instructions"]
		if !has || string(rawNull) != "null" {
			t.Fatalf("%s BoxQuestion instructions = (%v, %q), want (true, \"null\")", id, has, string(rawNull))
		}
	}
}

func TestDecideBoxQuestionInvalidRawInputRejectedBeforeIO(t *testing.T) {
	srv, requests := decisionServer(t, 200, `{}`)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	_, err = client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{decision.TextStatePart{Text: "check boxes"}},
		Questions: map[string]decision.Question{
			"badBox": decision.BoxQuestion{Instructions: decision.RawInput(json.RawMessage("invalid"))},
		},
	})
	if err == nil {
		t.Fatal("expected error for invalid RawInput on BoxQuestion, got nil")
	}
	if len(*requests) != 0 {
		t.Fatalf("requests = %d, want 0 (rejected before I/O)", len(*requests))
	}
}

func TestDecideValidationOrderDeterministic(t *testing.T) {
	t.Run("multiple unsupported questions", func(t *testing.T) {
		model := &stubModel{supported: []typesafesdk.QuestionType{typesafesdk.QuestionTypeChoice}}
		client := NewAdapter(model)

		for range 50 {
			_, err := client.Decide(t.Context(), decision.CallOptions{
				State: []decision.StatePart{decision.TextStatePart{Text: "test"}},
				Questions: map[string]decision.Question{
					"z_last":   decision.BooleanQuestion{},
					"a_first":  decision.ScoreQuestion{},
					"m_middle": decision.BoxQuestion{},
				},
			})
			var unsupported *decision.UnsupportedQuestionTypeError
			if !errors.As(err, &unsupported) {
				t.Fatalf("err = %v (%T), want *decision.UnsupportedQuestionTypeError", err, err)
			}
			if unsupported.QuestionID != "a_first" || unsupported.Type != decision.QuestionTypeScore {
				t.Fatalf("unsupported = %+v, want {QuestionID: \"a_first\", Type: \"score\"}", unsupported)
			}
		}
		if model.calls != 0 {
			t.Fatalf("model calls = %d, want 0", model.calls)
		}
	})

	t.Run("multiple invalid questions", func(t *testing.T) {
		model := &stubModel{supported: []typesafesdk.QuestionType{typesafesdk.QuestionTypeBox}}
		client := NewAdapter(model)

		for range 50 {
			_, err := client.Decide(t.Context(), decision.CallOptions{
				State: []decision.StatePart{decision.TextStatePart{Text: "test"}},
				Questions: map[string]decision.Question{
					"z_bad": decision.BoxQuestion{Instructions: decision.JSONInput(make(chan int))},
					"a_bad": decision.BoxQuestion{Instructions: decision.JSONInput(make(chan int))},
					"m_bad": decision.BoxQuestion{Instructions: decision.JSONInput(make(chan int))},
				},
			})
			if err == nil {
				t.Fatal("expected error for invalid questions, got nil")
			}
			if !strings.Contains(err.Error(), `decision: question "a_bad":`) {
				t.Fatalf("err = %q, want deterministic error for question \"a_bad\"", err.Error())
			}
		}
		if model.calls != 0 {
			t.Fatalf("model calls = %d, want 0", model.calls)
		}
	})
}

func TestDecideScoreLegendMetadata(t *testing.T) {
	const scoreLegendResponse = `{
		"model": "jev-1.14.0",
		"answers": {
			"severity": {
				"type": "score",
				"score": 0.97,
				"confidence": 0.64,
				"probabilities": {"0": 0.13, "1": 0.76, "2": 0.11},
				"legend": {
					"0": {"meaning": "Cosmetic"},
					"1": "Functionality impaired",
					"2": "Blocking"
				}
			}
		}
	}`
	srv, _ := decisionServer(t, 200, scoreLegendResponse)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}

	result, err := client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{decision.TextStatePart{Text: "issue report"}},
		Questions: map[string]decision.Question{
			"severity": decision.ScoreQuestion{
				Criteria: []*decision.Input{
					ptr(decision.JSONInput(map[string]any{"meaning": "Cosmetic"})),
					ptr(decision.StringInput("Functionality impaired")),
					ptr(decision.StringInput("Blocking")),
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	legend, ok := result.ProviderMetadata["typesafe"]["legend"].(map[string]map[string]any)
	if !ok {
		t.Fatalf("legend metadata = %#v", result.ProviderMetadata)
	}
	wantLegend := map[string]map[string]any{
		"severity": {
			"0": map[string]any{"meaning": "Cosmetic"},
			"1": "Functionality impaired",
			"2": "Blocking",
		},
	}
	if !reflect.DeepEqual(legend, wantLegend) {
		t.Fatalf("legend = %#v, want %#v", legend, wantLegend)
	}
}

func TestDecidePropagatesAPIError(t *testing.T) {
	srv, requests := decisionServer(t, 429, `{"message":"slow down"}`)
	client, err := NewClient(typesafesdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL}, "jev-latest")
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.Decide(t.Context(), coreCallOptions())
	var apiErr *typesafesdk.APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("err = %v (%T)", err, err)
	}
	if apiErr.Status != 429 || !apiErr.Retryable {
		t.Fatalf("apiErr = %+v", apiErr)
	}
	if len(*requests) != 1 {
		t.Fatalf("requests = %d", len(*requests))
	}
}
