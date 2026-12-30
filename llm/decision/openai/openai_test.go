package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/llm/decision"
	openaisdk "github.com/shepard-labs/go-ai-sdk/openai"
)

const coreResponse = `{
	"model": "gpt-6-luna-resolved",
	"usage": {"input_tokens": 471, "output_tokens": 71, "total_tokens": 542},
	"answers": [
		{"type": "choice", "name": "department", "choice": "billing", "confidence": 1, "probabilities": [{"value": "technical", "probability": 0}, {"value": "other", "probability": 0}, {"value": "billing", "probability": 1}]},
		{"type": "score", "name": "severity", "score": 0.97, "confidence": 0.64, "probabilities": [{"value": 0, "probability": 0.13}, {"value": 1, "probability": 0.76}, {"value": 2, "probability": 0.11}]},
		{"type": "predicate", "name": "requestsRefund", "probability": 0.99}
	]
}`

type recordedRequest struct {
	Header http.Header
	Body   []byte
}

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

func ptr[T any](v T) *T { return &v }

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
				Instructions: ptr(decision.StringInput("How severe is the issue?")),
				Criteria: []*decision.Input{
					ptr(decision.JSONInput(map[string]any{"meaning": "Cosmetic; functionality works"})),
					ptr(decision.StringInput("Functionality impaired; workaround exists")),
					nil,
				},
			},
			"requestsRefund": &decision.BooleanQuestion{
				Instructions: ptr(decision.StringInput("Is the customer requesting a refund?")),
				Criteria: &decision.BooleanCriteria{
					True:  ptr(decision.JSONInput(map[string]any{"meaning": "Explicit request for money back"})),
					False: ptr(decision.NullInput()),
				},
			},
		},
	}
}

func TestDecideCoreScenario(t *testing.T) {
	srv, requests := decisionServer(t, 200, coreResponse)
	noRetry := &openaisdk.RetryOptions{MaxRetries: 0}
	client, err := NewClient(openaisdk.ProviderSettings{APIKey: "test-api-key", BaseURL: srv.URL, Retry: noRetry}, "gpt-6-luna")
	if err != nil {
		t.Fatal(err)
	}

	opts := coreCallOptions()
	opts.Headers = map[string]string{"X-Custom": "call"}
	opts.ProviderOptions = decision.ProviderOptions{"openai": {"promptCacheKey": "tenant-1"}}
	result, err := client.Decide(t.Context(), opts)
	if err != nil {
		t.Fatal(err)
	}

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
	var wire map[string]any
	if err := json.Unmarshal(req.Body, &wire); err != nil {
		t.Fatal(err)
	}
	if wire["model"] != "gpt-6-luna" {
		t.Fatalf("model = %v", wire["model"])
	}
	if wire["prompt_cache_key"] != "tenant-1" {
		t.Fatalf("prompt_cache_key = %v", wire["prompt_cache_key"])
	}
	input := wire["input"].([]any)
	if len(input) != 1 || input[0].(map[string]any)["role"] != "user" {
		t.Fatalf("input = %v", input)
	}
	content := input[0].(map[string]any)["content"].([]any)
	if len(content) != 1 || content[0].(map[string]any)["type"] != "input_json" {
		t.Fatalf("content = %v", content)
	}

	questions, ok := wire["questions"].([]any)
	if !ok || len(questions) != 3 {
		t.Fatalf("questions = %v", wire["questions"])
	}
	typesByName := map[string]string{}
	byName := map[string]map[string]any{}
	for _, q := range questions {
		qm := q.(map[string]any)
		name := qm["name"].(string)
		typesByName[name] = qm["type"].(string)
		byName[name] = qm
	}
	if typesByName["department"] != "choice" || typesByName["severity"] != "score" || typesByName["requestsRefund"] != "predicate" {
		t.Fatalf("question types = %v", typesByName)
	}
	if strings.Contains(string(req.Body), `"type":"boolean"`) {
		t.Fatal("wire body must use predicate, not neutral boolean, for boolean questions")
	}
	// NullInput descriptions are omitted rather than sent as "null" strings.
	choices := byName["department"]["choices"].([]any)
	for _, c := range choices {
		cm := c.(map[string]any)
		if cm["value"] == "other" {
			if _, hasDesc := cm["description"]; hasDesc {
				t.Fatalf("null criteria description must be omitted: %v", cm)
			}
		}
	}
	// Instructions were converted through StringDecisionInput / JSONDecisionInput.
	if got := byName["severity"]["instructions"]; got != "How severe is the issue?" {
		t.Fatalf("severity instructions = %v", got)
	}
	// Predicate instructions include true criteria but omit null false criteria.
	predInstr := byName["requestsRefund"]["instructions"].(string)
	if !strings.Contains(predInstr, "Criteria for true:\n") || strings.Contains(predInstr, "Criteria for false:") {
		t.Fatalf("predicate instructions = %q", predInstr)
	}

	wantAnswers := map[string]decision.Answer{
		"department":     decision.ChoiceAnswer{Choice: "billing", Probabilities: map[string]float64{"technical": 0, "other": 0, "billing": 1}},
		"severity":       decision.ScoreAnswer{Score: 0.97, Probabilities: map[string]float64{"0": 0.13, "1": 0.76, "2": 0.11}},
		"requestsRefund": decision.BooleanAnswer{Probability: 0.99},
	}
	if !reflect.DeepEqual(result.Answers, wantAnswers) {
		t.Fatalf("answers = %#v, want %#v", result.Answers, wantAnswers)
	}
	if result.Rounding != (decision.Rounding{ProbabilityDecimals: 2, ScoreDecimals: 2}) {
		t.Fatalf("rounding = %+v", result.Rounding)
	}
	confidence, ok := result.ProviderMetadata["openai"]["confidence"].(map[string]any)
	if !ok || !reflect.DeepEqual(confidence, map[string]any{"department": float64(1), "severity": float64(0.64)}) {
		t.Fatalf("confidence metadata = %#v", result.ProviderMetadata)
	}
	if result.Usage == nil || *result.Usage.InputTokens != 471 || *result.Usage.OutputTokens != 71 {
		t.Fatalf("usage = %+v", result.Usage)
	}
	if result.Response.ModelID != "gpt-6-luna-resolved" {
		t.Fatalf("response model = %q", result.Response.ModelID)
	}
	if len(result.Response.Body) == 0 {
		t.Fatal("response body is empty")
	}
	if len(result.Warnings) != 0 {
		t.Fatalf("warnings = %+v", result.Warnings)
	}
}

// mockModel is an openaisdk.DecisionModel for adapter unit tests.
type mockModel struct {
	supported []openaisdk.DecisionQuestionType
	result    *openaisdk.DecisionResult
	err       error
	calls     int
	lastOpts  openaisdk.DecisionCallOptions
}

func (m *mockModel) ModelID() string  { return "mock" }
func (m *mockModel) Provider() string { return "openai.decision" }
func (m *mockModel) SupportedQuestionTypes() []openaisdk.DecisionQuestionType {
	return m.supported
}
func (m *mockModel) DoDecide(ctx context.Context, opts openaisdk.DecisionCallOptions) (*openaisdk.DecisionResult, error) {
	m.calls++
	m.lastOpts = opts
	return m.result, m.err
}
func (m *mockModel) DoEvaluate(ctx context.Context, opts openaisdk.DecisionCallOptions) (*openaisdk.DecisionResult, error) {
	return m.DoDecide(ctx, opts)
}

func TestNewAdapterMapsInputsStateAndResults(t *testing.T) {
	inTok, outTok := int64(12), int64(3)
	model := &mockModel{
		supported: []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionChoice, openaisdk.DecisionQuestionScore, openaisdk.DecisionQuestionBoolean},
		result: &openaisdk.DecisionResult{
			Answers: map[string]openaisdk.DecisionAnswer{
				"c": {Type: openaisdk.DecisionAnswerChoice, Choice: "a", Probabilities: map[string]float64{"a": 1}},
				"s": {Type: openaisdk.DecisionAnswerScore, Score: 0.5, Probabilities: map[string]float64{"0": 0.5, "1": 0.5}},
				"b": {Type: openaisdk.DecisionAnswerBoolean, Probability: 0.7},
			},
			Usage:            &openaisdk.DecisionUsage{InputTokens: &inTok, OutputTokens: &outTok},
			Rounding:         openaisdk.DecisionRounding{ProbabilityDecimals: 2, ScoreDecimals: 2},
			Warnings:         []openaisdk.Warning{{Type: "unsupported", Feature: "providerOptions.openai.reasoningEffort"}},
			ProviderMetadata: openaisdk.ProviderMetadata{"openai": map[string]any{"confidence": map[string]any{"c": 0.9}}},
			Response:         openaisdk.ResponseMetadata{ModelID: "gpt-6-luna", Headers: http.Header{"X-Request-Id": []string{"r1"}}, Body: []byte(`{"ok":true}`)},
		},
	}
	client := NewAdapter(model)
	gotSupported := client.SupportedQuestionTypes()
	wantSupported := []decision.QuestionType{decision.QuestionTypeChoice, decision.QuestionTypeScore, decision.QuestionTypeBoolean}
	if !reflect.DeepEqual(gotSupported, wantSupported) {
		t.Fatalf("SupportedQuestionTypes = %v", gotSupported)
	}

	imgBytes := []byte{0x89, 0x50, 0x4e, 0x47}
	instructions := decision.StringInput("Choose")
	res, err := client.Decide(t.Context(), decision.CallOptions{
		State: []decision.StatePart{
			&decision.TextStatePart{Text: "hello"},
			decision.JSONStatePart{Value: json.RawMessage(`{"k":1}`)},
			&decision.FileStatePart{Filename: "a.png", MediaType: "image/png", Data: imgBytes, Reference: "ref-name"},
		},
		Headers: map[string]string{"X-Test": "1"},
		ProviderOptions: decision.ProviderOptions{
			"openai": {"promptCacheKey": "pk"},
		},
		Questions: map[string]decision.Question{
			"c": &decision.ChoiceQuestion{
				Instructions: &instructions,
				Criteria:     map[string]*decision.Input{"a": ptr(decision.StringInput("desc A")), "b": nil},
			},
			"s": decision.ScoreQuestion{Criteria: []*decision.Input{nil, ptr(decision.JSONInput(map[string]any{"level": 1}))}},
			"b": decision.BooleanQuestion{Criteria: &decision.BooleanCriteria{True: ptr(decision.StringInput("yes"))}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if model.calls != 1 {
		t.Fatalf("model calls = %d", model.calls)
	}
	lo := model.lastOpts
	if lo.Headers.Get("X-Test") != "1" {
		t.Fatalf("headers = %v", lo.Headers)
	}
	if lo.ProviderOptions["openai"]["promptCacheKey"] != "pk" {
		t.Fatalf("providerOptions = %v", lo.ProviderOptions)
	}
	if len(lo.State) != 3 {
		t.Fatalf("state = %+v", lo.State)
	}
	if lo.State[0] != (openaisdk.DecisionTextPart{Text: "hello"}) {
		t.Fatalf("state[0] = %+v", lo.State[0])
	}
	if jp, ok := lo.State[1].(openaisdk.DecisionJSONPart); !ok || !reflect.DeepEqual(jp.Value, map[string]any{"k": json.Number("1")}) {
		t.Fatalf("state[1] = %+v", lo.State[1])
	}
	fp, ok := lo.State[2].(openaisdk.DecisionFilePart)
	if !ok || fp.Filename != "a.png" || fp.MediaType != "image/png" || !reflect.DeepEqual(fp.Data, imgBytes) {
		t.Fatalf("state[2] = %+v", lo.State[2])
	}

	cq, ok := lo.Questions["c"].(openaisdk.DecisionChoiceQuestion)
	if !ok {
		t.Fatalf("question c type = %T", lo.Questions["c"])
	}
	if cq.Instructions == nil {
		t.Fatalf("choice instructions is nil")
	}
	if b, _ := cq.Instructions.MarshalJSON(); string(b) != `"Choose"` {
		t.Fatalf("choice instructions marshaled = %s", b)
	}
	if cq.Criteria["b"] != nil {
		t.Fatalf("nil criteria input must stay nil")
	}
	if b, _ := cq.Criteria["a"].MarshalJSON(); string(b) != `"desc A"` {
		t.Fatalf("criteria a marshaled = %s", b)
	}

	sq := lo.Questions["s"].(openaisdk.DecisionScoreQuestion)
	if sq.Instructions != nil || sq.Criteria[0] != nil {
		t.Fatalf("score nil fields = %+v", sq)
	}
	if b, _ := sq.Criteria[1].MarshalJSON(); string(b) != `{"level":1}` {
		t.Fatalf("score criteria[1] marshaled = %s", b)
	}

	bq := lo.Questions["b"].(openaisdk.DecisionBooleanQuestion)
	if bq.Criteria == nil || bq.Criteria.False != nil {
		t.Fatalf("boolean criteria = %+v", bq.Criteria)
	}

	wantAnswers := map[string]decision.Answer{
		"c": decision.ChoiceAnswer{Choice: "a", Probabilities: map[string]float64{"a": 1}},
		"s": decision.ScoreAnswer{Score: 0.5, Probabilities: map[string]float64{"0": 0.5, "1": 0.5}},
		"b": decision.BooleanAnswer{Probability: 0.7},
	}
	if !reflect.DeepEqual(res.Answers, wantAnswers) {
		t.Fatalf("answers = %#v", res.Answers)
	}
	if res.Usage == nil || *res.Usage.InputTokens != 12 || *res.Usage.OutputTokens != 3 {
		t.Fatalf("usage = %+v", res.Usage)
	}
	if len(res.Warnings) != 1 || res.Warnings[0].Feature != "providerOptions.openai.reasoningEffort" {
		t.Fatalf("warnings = %+v", res.Warnings)
	}
	if res.Response.ModelID != "gpt-6-luna" || res.Response.Headers.Get("X-Request-Id") != "r1" {
		t.Fatalf("response metadata = %+v", res.Response)
	}
}

func TestDecideUnsupportedQuestionsRejectedBeforeIO(t *testing.T) {
	model := &mockModel{
		supported: []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionChoice, openaisdk.DecisionQuestionScore, openaisdk.DecisionQuestionBoolean},
		result:    &openaisdk.DecisionResult{},
	}
	client := NewAdapter(model)

	// Box is unsupported by OpenAI Decisions even when the model claims choice/score/boolean.
	_, err := client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{
			"logo": decision.BoxQuestion{Instructions: decision.StringInput("Locate the logo.")},
		},
	})
	var unsupported *decision.UnsupportedQuestionTypeError
	if !errors.As(err, &unsupported) {
		t.Fatalf("box err = %v (%T)", err, err)
	}
	if unsupported.QuestionID != "logo" || unsupported.Type != decision.QuestionTypeBox {
		t.Fatalf("unsupported = %+v", unsupported)
	}
	if model.calls != 0 {
		t.Fatalf("model calls = %d, want 0", model.calls)
	}

	// Pointer box question rejected too.
	_, err = client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{"logo": &decision.BoxQuestion{Instructions: decision.StringInput("Locate")}},
	})
	if !errors.As(err, &unsupported) || unsupported.Type != decision.QuestionTypeBox {
		t.Fatalf("pointer box err = %v", err)
	}

	// Restricted mock supported list rejects score before I/O.
	model.supported = []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionChoice}
	_, err = client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{"s": decision.ScoreQuestion{}},
	})
	if !errors.As(err, &unsupported) || unsupported.QuestionID != "s" || unsupported.Type != decision.QuestionTypeScore {
		t.Fatalf("restricted err = %v", err)
	}
	if model.calls != 0 {
		t.Fatalf("model calls = %d, want 0", model.calls)
	}
}

func TestDecideRefusalAnswerReturnsError(t *testing.T) {
	model := &mockModel{
		supported: []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionBoolean},
		result: &openaisdk.DecisionResult{
			Answers: map[string]openaisdk.DecisionAnswer{
				"refund": {Type: openaisdk.DecisionAnswerRefusal},
			},
		},
	}
	client := NewAdapter(model)
	_, err := client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{"refund": decision.BooleanQuestion{}},
	})
	if err == nil || !strings.Contains(err.Error(), `"refund"`) || !strings.Contains(err.Error(), "refused") {
		t.Fatalf("refusal err = %v", err)
	}
}

func TestDecideErrorsAndInputMarshalFailures(t *testing.T) {
	sentinel := errors.New("boom")
	model := &mockModel{
		supported: []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionChoice},
		err:       sentinel,
	}
	client := NewAdapter(model)
	_, err := client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{"q": decision.ChoiceQuestion{}},
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v, want sentinel", err)
	}

	// Deferred marshal failure in JSONInput is surfaced before I/O.
	model.calls = 0
	badInput := decision.JSONInput(make(chan int))
	_, err = client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{
			"q": decision.ChoiceQuestion{Instructions: &badInput},
		},
	})
	if err == nil || model.calls != 0 {
		t.Fatalf("marshal failure err = %v, model calls = %d", err, model.calls)
	}

	// Invalid raw JSON in JSONStatePart fails before model call.
	_, err = client.Decide(t.Context(), decision.CallOptions{
		State:     []decision.StatePart{decision.JSONStatePart{Value: json.RawMessage(`{bad`)}},
		Questions: map[string]decision.Question{"q": decision.ChoiceQuestion{}},
	})
	if err == nil || model.calls != 0 {
		t.Fatalf("bad JSON state err = %v, model calls = %d", err, model.calls)
	}
}

func TestSupportedQuestionTypesUsesModel(t *testing.T) {
	model := &mockModel{supported: []openaisdk.DecisionQuestionType{openaisdk.DecisionQuestionChoice}}
	got := NewAdapter(model).SupportedQuestionTypes()
	want := []decision.QuestionType{decision.QuestionTypeChoice}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("supported = %v, want %v", got, want)
	}
}

func TestNewClientAPIKeyHandling(t *testing.T) {
	t.Run("missing key", func(t *testing.T) {
		t.Setenv("OPENAI_API_KEY", "")
		_, err := NewClient(openaisdk.ProviderSettings{}, "gpt-6-luna")
		if !errors.Is(err, openaisdk.ErrMissingAPIKey) {
			t.Fatalf("err = %v", err)
		}
	})
	t.Run("explicit key", func(t *testing.T) {
		client, err := NewClient(openaisdk.ProviderSettings{APIKey: "test-api-key"}, "gpt-6-luna")
		if err != nil {
			t.Fatal(err)
		}
		want := []decision.QuestionType{decision.QuestionTypeChoice, decision.QuestionTypeScore, decision.QuestionTypeBoolean}
		if got := client.SupportedQuestionTypes(); !reflect.DeepEqual(got, want) {
			t.Fatalf("supported = %v, want %v", got, want)
		}
	})
}

func TestDecidePropagatesAPIError(t *testing.T) {
	srv, requests := decisionServer(t, 429, `{"error":{"message":"slow down","type":"rate_limit_error"}}`)
	client, err := NewClient(openaisdk.ProviderSettings{
		APIKey:  "test-api-key",
		BaseURL: srv.URL,
		Retry:   &openaisdk.RetryOptions{MaxRetries: 0},
	}, "gpt-6-luna")
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.Decide(t.Context(), coreCallOptions())
	var apiErr *openaisdk.APICallError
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

type customFetcher struct {
	called bool
}

func (f *customFetcher) Do(req *http.Request) (*http.Response, error) {
	f.called = true
	body, _ := io.ReadAll(req.Body)
	_ = body
	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(`{"answers":[{"type":"predicate","name":"ok","probability":0.8}]}`)),
	}, nil
}

func TestAdapterPreservesLargeIntegersAndRejectsTrailingJSON(t *testing.T) {
	t.Run("convertStatePart uses json.Number", func(t *testing.T) {
		part, err := convertStatePart(decision.JSONStatePart{
			Value: json.RawMessage(`{"big":9007199254740993,"list":[9223372036854775807,1.5]}`),
		})
		if err != nil {
			t.Fatalf("convertStatePart: %v", err)
		}
		jp, ok := part.(openaisdk.DecisionJSONPart)
		if !ok {
			t.Fatalf("part type = %T", part)
		}
		want := map[string]any{
			"big":  json.Number("9007199254740993"),
			"list": []any{json.Number("9223372036854775807"), json.Number("1.5")},
		}
		if !reflect.DeepEqual(jp.Value, want) {
			t.Fatalf("jp.Value = %#v, want %#v", jp.Value, want)
		}

		// Top-level large integer is also preserved verbatim.
		topPart, err := convertStatePart(decision.JSONStatePart{Value: json.RawMessage(`9007199254740993`)})
		if err != nil {
			t.Fatalf("convertStatePart top-level: %v", err)
		}
		if got := topPart.(openaisdk.DecisionJSONPart).Value; got != json.Number("9007199254740993") {
			t.Fatalf("top-level value = %#v", got)
		}

		for _, bad := range []string{`{"a":1} {"b":2}`, `{"a":1} trailing`, `{"a":1} null`} {
			if _, err := convertStatePart(decision.JSONStatePart{Value: json.RawMessage(bad)}); err == nil {
				t.Fatalf("expected error for trailing data %q", bad)
			}
		}
	})

	t.Run("convertInputPtr uses json.Number", func(t *testing.T) {
		in := decision.RawInput(json.RawMessage(` {"count":9007199254740993,"arr":[9007199254740995]} `))
		out, err := convertInputPtr(&in)
		if err != nil {
			t.Fatalf("convertInputPtr: %v", err)
		}
		if out == nil {
			t.Fatal("convertInputPtr returned nil")
		}
		b, err := out.MarshalJSON()
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != `{"arr":[9007199254740995],"count":9007199254740993}` {
			t.Fatalf("marshaled input = %s", b)
		}

		for _, bad := range []string{`{"a":1} {}`, `{"a":1} 42`, `[1] [2]`} {
			raw := decision.RawInput(json.RawMessage(bad))
			if _, err := convertInputPtr(&raw); err == nil {
				t.Fatalf("convertInputPtr expected trailing-data error for %q", bad)
			}
		}
	})

	t.Run("end-to-end wire JSON keeps integer digits verbatim", func(t *testing.T) {
		srv, requests := decisionServer(t, 200, `{"answers":[{"type":"predicate","name":"ok","probability":0.9}]}`)
		client, err := NewClient(openaisdk.ProviderSettings{
			APIKey:  "k",
			BaseURL: srv.URL,
			Retry:   &openaisdk.RetryOptions{MaxRetries: 0},
		}, "gpt-6-luna")
		if err != nil {
			t.Fatal(err)
		}
		bigDesc := decision.RawInput(json.RawMessage(`{"threshold":9007199254740993}`))
		_, err = client.Decide(t.Context(), decision.CallOptions{
			State: []decision.StatePart{
				decision.JSONStatePart{Value: json.RawMessage(`{"id":9007199254740993}`)},
			},
			Questions: map[string]decision.Question{
				"ok": decision.BooleanQuestion{
					Instructions: ptr(decision.StringInput("Within threshold?")),
					Criteria:     &decision.BooleanCriteria{True: &bigDesc},
				},
			},
		})
		if err != nil {
			t.Fatalf("Decide: %v", err)
		}
		if len(*requests) != 1 {
			t.Fatalf("requests = %d", len(*requests))
		}
		body := string((*requests)[0].Body)
		if strings.Contains(body, "9007199254740992") || strings.Count(body, "9007199254740993") != 2 {
			t.Fatalf("wire body lost integer precision: %s", body)
		}
	})
}

func TestNewClientCustomFetcher(t *testing.T) {
	f := &customFetcher{}
	client, err := NewClient(openaisdk.ProviderSettings{
		APIKey: "test-api-key",
		Fetch:  f,
		Retry:  &openaisdk.RetryOptions{MaxRetries: 0},
	}, "gpt-6-luna")
	if err != nil {
		t.Fatal(err)
	}
	res, err := client.Decide(t.Context(), decision.CallOptions{
		Questions: map[string]decision.Question{"ok": decision.BooleanQuestion{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !f.called {
		t.Fatal("custom fetcher was not called")
	}
	if got := res.Answers["ok"]; got != (decision.BooleanAnswer{Probability: 0.8}) {
		t.Fatalf("answer = %+v", got)
	}
}

func TestDecideForwardsUnsupportedCallOptions(t *testing.T) {
	srv, requests := decisionServer(t, 200, `{"model":"gpt-6-luna","answers":[{"type":"predicate","name":"ok","probability":0.8}]}`)
	client, err := NewClient(openaisdk.ProviderSettings{
		APIKey:  "test-api-key",
		BaseURL: srv.URL,
		Retry:   &openaisdk.RetryOptions{MaxRetries: 0},
	}, "gpt-6-luna")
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
