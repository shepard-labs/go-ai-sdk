package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"
)

const decisionTestFixtureBody = `{
  "answers": [
    {
      "name": "department",
      "type": "choice",
      "choice": "billing",
      "confidence": 0.88,
      "probabilities": [
        { "value": "technical", "probability": 0.08 },
        { "value": "billing", "probability": 0.92 }
      ]
    },
    {
      "name": "severity",
      "type": "score",
      "score": 0.98,
      "confidence": 0.79,
      "probabilities": [
        { "value": 0, "label": "0", "probability": 0.08 },
        { "value": 1, "label": "1", "probability": 0.86 },
        { "value": 2, "label": "2", "probability": 0.06 }
      ]
    },
    { "name": "refund", "type": "predicate", "probability": 0.96 }
  ]
}`

func decisionTestPtr[T any](v T) *T { return &v }

func decisionTestInput(s string) *DecisionInput {
	in := StringDecisionInput(s)
	return &in
}

func decisionTestJSONInput(v any) *DecisionInput {
	in := JSONDecisionInput(v)
	return &in
}

type decisionRecordedRequest struct {
	URL     string
	Method  string
	Headers http.Header
	Body    []byte
}

type decisionTestFetcher struct {
	requests []decisionRecordedRequest
	status   int
	body     string
	headers  http.Header
	err      error
}

func (f *decisionTestFetcher) Do(req *http.Request) (*http.Response, error) {
	body, _ := io.ReadAll(req.Body)
	f.requests = append(f.requests, decisionRecordedRequest{
		URL:     req.URL.String(),
		Method:  req.Method,
		Headers: req.Header.Clone(),
		Body:    body,
	})
	if f.err != nil {
		return nil, f.err
	}
	status := f.status
	if status == 0 {
		status = 200
	}
	h := http.Header{"Content-Type": []string{"application/json"}, "X-Request-Id": []string{"req-test"}}
	for k, vs := range f.headers {
		for _, v := range vs {
			h.Add(k, v)
		}
	}
	return &http.Response{
		StatusCode: status,
		Status:     fmt.Sprintf("%d status", status),
		Header:     h,
		Body:       io.NopCloser(strings.NewReader(f.body)),
	}, nil
}

func decisionTestOptions() DecisionCallOptions {
	return DecisionCallOptions{
		State: []DecisionStatePart{DecisionTextPart{Text: "A billing issue with a workaround."}},
		Questions: map[string]DecisionQuestion{
			"department": DecisionChoiceQuestion{
				Instructions: decisionTestInput("Pick the team."),
				Criteria: map[string]*DecisionInput{
					"technical": decisionTestInput("Bugs"),
					"billing":   decisionTestInput("Charges"),
				},
			},
			"severity": DecisionScoreQuestion{
				Instructions: decisionTestInput("Rate severity."),
				Criteria: []*DecisionInput{
					decisionTestInput("Low"),
					decisionTestInput("Medium"),
					decisionTestInput("High"),
				},
			},
			"refund": DecisionBooleanQuestion{
				Instructions: decisionTestInput("Is a refund requested?"),
			},
		},
	}
}

func decisionTestSetup(body string, status int) (DecisionModel, *openaiProvider, *decisionTestFetcher) {
	f := &decisionTestFetcher{body: body, status: status}
	p := CreateOpenAI(ProviderSettings{
		APIKey:       "test-key",
		BaseURL:      "https://example.com/v1/",
		Organization: "org-test",
		Project:      "proj-test",
		Headers:      http.Header{"X-Provider": []string{"configured"}, "Shared": []string{"provider"}},
		Fetch:        f,
		Retry:        &RetryOptions{MaxRetries: 0},
	}).(*openaiProvider)
	return newDecisionModel(p, "gpt-6-luna"), p, f
}

func decisionDecodeBody(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("decode request body %s: %v", raw, err)
	}
	return m
}

func decisionQuestionsByName(t *testing.T, body map[string]any) (map[string]map[string]any, []string) {
	t.Helper()
	rawQs, ok := body["questions"].([]any)
	if !ok {
		t.Fatalf("questions is %T, want array", body["questions"])
	}
	byName := make(map[string]map[string]any, len(rawQs))
	order := make([]string, 0, len(rawQs))
	for _, rq := range rawQs {
		qm, ok := rq.(map[string]any)
		if !ok {
			t.Fatalf("question is %T", rq)
		}
		name := qm["name"].(string)
		byName[name] = qm
		order = append(order, name)
	}
	return byName, order
}

func TestDecisionModelBasics(t *testing.T) {
	m, p, _ := decisionTestSetup(decisionTestFixtureBody, 200)
	if m.ModelID() != "gpt-6-luna" {
		t.Fatalf("ModelID = %q", m.ModelID())
	}
	if m.Provider() != "openai.decision" {
		t.Fatalf("Provider = %q", m.Provider())
	}
	wantTypes := []DecisionQuestionType{DecisionQuestionChoice, DecisionQuestionScore, DecisionQuestionBoolean}
	if !slices.Equal(m.SupportedQuestionTypes(), wantTypes) {
		t.Fatalf("SupportedQuestionTypes = %v", m.SupportedQuestionTypes())
	}
	if got := p.DecisionModel("gpt-6-luna").ModelID(); got != "gpt-6-luna" {
		t.Fatalf("provider DecisionModel ModelID = %q", got)
	}
	if got := p.EvaluationModel("gpt-6-luna").Provider(); got != "openai.decision" {
		t.Fatalf("provider EvaluationModel Provider = %q", got)
	}
}

func TestDecisionWireFormatAndHeaders(t *testing.T) {
	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	opts := decisionTestOptions()
	opts.Headers = http.Header{"Shared": []string{"call"}}
	res, err := m.DoDecide(context.Background(), opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(f.requests) != 1 {
		t.Fatalf("requests = %d, want 1", len(f.requests))
	}
	req := f.requests[0]
	if req.Method != http.MethodPost || req.URL != "https://example.com/v1/decisions" {
		t.Fatalf("request = %s %s", req.Method, req.URL)
	}
	if got := req.Headers.Get("Authorization"); got != "Bearer test-key" {
		t.Fatalf("authorization = %q", got)
	}
	if got := req.Headers.Get("OpenAI-Organization"); got != "org-test" {
		t.Fatalf("org = %q", got)
	}
	if got := req.Headers.Get("OpenAI-Project"); got != "proj-test" {
		t.Fatalf("project = %q", got)
	}
	if got := req.Headers.Get("X-Provider"); got != "configured" {
		t.Fatalf("x-provider = %q", got)
	}
	if got := req.Headers.Get("Shared"); got != "call" {
		t.Fatalf("shared = %q, want call", got)
	}
	if got := req.Headers.Get("Content-Type"); got != "application/json" {
		t.Fatalf("content-type = %q", got)
	}

	body := decisionDecodeBody(t, req.Body)
	if body["model"] != "gpt-6-luna" {
		t.Fatalf("model = %v", body["model"])
	}
	if _, ok := body["safety_identifier"]; ok {
		t.Fatal("safety_identifier must be omitted when unset")
	}
	if _, ok := body["prompt_cache_key"]; ok {
		t.Fatal("prompt_cache_key must be omitted when unset")
	}
	wantInput := map[string]any{
		"role":    "user",
		"content": []any{map[string]any{"type": "input_text", "text": "A billing issue with a workaround."}},
	}
	inputArr := body["input"].([]any)
	if len(inputArr) != 1 || !reflect.DeepEqual(inputArr[0], wantInput) {
		t.Fatalf("input = %#v", body["input"])
	}

	byName, order := decisionQuestionsByName(t, body)
	// Questions are sorted by question ID for determinism.
	if !slices.Equal(order, []string{"department", "refund", "severity"}) {
		t.Fatalf("question order = %v", order)
	}
	wantDept := map[string]any{
		"type":         "choice",
		"name":         "department",
		"instructions": "Pick the team.",
		"choices": []any{
			map[string]any{"value": "billing", "description": "Charges"},
			map[string]any{"value": "technical", "description": "Bugs"},
		},
	}
	if !reflect.DeepEqual(byName["department"], wantDept) {
		t.Fatalf("department = %#v, want %#v", byName["department"], wantDept)
	}
	wantSeverity := map[string]any{
		"type":         "score",
		"name":         "severity",
		"instructions": "Rate severity.",
		"levels": []any{
			map[string]any{"label": "0", "description": "Low"},
			map[string]any{"label": "1", "description": "Medium"},
			map[string]any{"label": "2", "description": "High"},
		},
	}
	if !reflect.DeepEqual(byName["severity"], wantSeverity) {
		t.Fatalf("severity = %#v, want %#v", byName["severity"], wantSeverity)
	}
	wantRefund := map[string]any{
		"type":         "predicate",
		"name":         "refund",
		"instructions": "Is a refund requested?",
	}
	if !reflect.DeepEqual(byName["refund"], wantRefund) {
		t.Fatalf("refund = %#v, want %#v", byName["refund"], wantRefund)
	}

	if len(res.Answers) != 3 || res.Rounding != (DecisionRounding{ProbabilityDecimals: 2, ScoreDecimals: 2}) {
		t.Fatalf("result = %+v", res)
	}
}

func TestDecisionResultMappingReorderedAndMetadata(t *testing.T) {
	var fixtureMap map[string]any
	_ = json.Unmarshal([]byte(decisionTestFixtureBody), &fixtureMap)
	rawAnswers := fixtureMap["answers"].([]any)
	reversed := map[string]any{"answers": []any{rawAnswers[2], rawAnswers[1], rawAnswers[0]}}
	body, _ := json.Marshal(reversed)
	m, _, _ := decisionTestSetup(string(body), 200)

	res, err := m.DoDecide(context.Background(), decisionTestOptions())
	if err != nil {
		t.Fatal(err)
	}
	wantAnswers := map[string]DecisionAnswer{
		"department": {Type: DecisionAnswerChoice, Choice: "billing", Probabilities: map[string]float64{"technical": 0.08, "billing": 0.92}},
		"severity":   {Type: DecisionAnswerScore, Score: 0.98, Probabilities: map[string]float64{"0": 0.08, "1": 0.86, "2": 0.06}},
		"refund":     {Type: DecisionAnswerBoolean, Probability: 0.96},
	}
	if !reflect.DeepEqual(res.Answers, wantAnswers) {
		t.Fatalf("answers = %#v, want %#v", res.Answers, wantAnswers)
	}
	if res.Usage != nil {
		t.Fatalf("usage = %+v, want nil", res.Usage)
	}
	wantPM := ProviderMetadata{
		"openai": map[string]any{
			"confidence": map[string]any{"department": 0.88, "severity": 0.79},
		},
	}
	if !reflect.DeepEqual(res.ProviderMetadata, wantPM) {
		t.Fatalf("providerMetadata = %#v, want %#v", res.ProviderMetadata, wantPM)
	}
	if res.Response.ModelID != "gpt-6-luna" {
		t.Fatalf("response modelID = %q", res.Response.ModelID)
	}
	if res.Response.Headers.Get("x-request-id") != "req-test" {
		t.Fatalf("response headers = %v", res.Response.Headers)
	}
	if !bytes.Equal(res.Response.Body, body) {
		t.Fatalf("response body = %s", res.Response.Body)
	}
	if len(res.Warnings) != 0 {
		t.Fatalf("warnings = %+v, want none", res.Warnings)
	}
}

func TestDecisionStructuredInputsAndNullDescriptions(t *testing.T) {
	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	opts := DecisionCallOptions{
		State: []DecisionStatePart{DecisionJSONPart{Value: map[string]any{"ticket": []any{"charged twice"}}}},
		Questions: map[string]DecisionQuestion{
			"department": DecisionChoiceQuestion{
				Instructions: decisionTestJSONInput(map[string]any{"task": "route"}),
				Criteria: map[string]*DecisionInput{
					"technical": nil,
					"billing":   decisionTestJSONInput(map[string]any{"rubric": []any{"charges"}}),
				},
			},
			"severity": &DecisionScoreQuestion{
				Instructions: decisionTestJSONInput([]any{"severity"}),
				Criteria: []*DecisionInput{
					nil,
					decisionTestJSONInput(map[string]any{"meaning": "high"}),
				},
			},
			"refund": &DecisionBooleanQuestion{
				Instructions: decisionTestInput("Refund?"),
				Criteria: &DecisionBooleanCriteria{
					True:  decisionTestJSONInput(map[string]any{"meaning": "Explicit request for money back"}),
					False: decisionTestInput("The customer only asks about refund status."),
				},
			},
		},
	}
	// Use fixture with matching names (severity/refund/department) and score probabilities.
	_, err := m.DoDecide(context.Background(), opts)
	if err != nil {
		t.Fatal(err)
	}
	body := decisionDecodeBody(t, f.requests[0].Body)
	content := body["input"].([]any)[0].(map[string]any)["content"].([]any)
	wantContent := []any{map[string]any{"type": "input_json", "data": map[string]any{"ticket": []any{"charged twice"}}}}
	if !reflect.DeepEqual(content, wantContent) {
		t.Fatalf("content = %#v, want %#v", content, wantContent)
	}
	byName, _ := decisionQuestionsByName(t, body)
	if got := byName["department"]["instructions"]; got != `{"task":"route"}` {
		t.Fatalf("department instructions = %v", got)
	}
	wantChoices := []any{
		map[string]any{"value": "billing", "description": `{"rubric":["charges"]}`},
		map[string]any{"value": "technical"},
	}
	if !reflect.DeepEqual(byName["department"]["choices"], wantChoices) {
		t.Fatalf("choices = %#v", byName["department"]["choices"])
	}
	if got := byName["severity"]["instructions"]; got != `["severity"]` {
		t.Fatalf("severity instructions = %v", got)
	}
	wantLevels := []any{
		map[string]any{"label": "0"},
		map[string]any{"label": "1", "description": `{"meaning":"high"}`},
	}
	if !reflect.DeepEqual(byName["severity"]["levels"], wantLevels) {
		t.Fatalf("levels = %#v", byName["severity"]["levels"])
	}
	wantBoolInstr := `Refund?` + "\n\n" + `Criteria for true:` + "\n" + `{"meaning":"Explicit request for money back"}` + "\n\n" + `Criteria for false:` + "\n" + `The customer only asks about refund status.`
	if got := byName["refund"]["instructions"]; got != wantBoolInstr {
		t.Fatalf("refund instructions = %v, want %v", got, wantBoolInstr)
	}
}

func TestDecisionBooleanCriteriaFormatting(t *testing.T) {
	cases := []struct {
		name     string
		question DecisionBooleanQuestion
		expected string
	}{
		{
			name:     "nil criteria",
			question: DecisionBooleanQuestion{Instructions: decisionTestInput("Refund?")},
			expected: "Refund?",
		},
		{
			name:     "empty criteria",
			question: DecisionBooleanQuestion{Instructions: decisionTestInput("Refund?"), Criteria: &DecisionBooleanCriteria{}},
			expected: "Refund?",
		},
		{
			name:     "true only",
			question: DecisionBooleanQuestion{Instructions: decisionTestInput("Refund?"), Criteria: &DecisionBooleanCriteria{True: decisionTestInput("Money back")}},
			expected: "Refund?\n\nCriteria for true:\nMoney back",
		},
		{
			name:     "false array only",
			question: DecisionBooleanQuestion{Instructions: decisionTestInput("Refund?"), Criteria: &DecisionBooleanCriteria{False: decisionTestJSONInput([]any{"Status request"})}},
			expected: "Refund?\n\nCriteria for false:\n" + `["Status request"]`,
		},
		{
			name:     "no instructions with criteria",
			question: DecisionBooleanQuestion{Criteria: &DecisionBooleanCriteria{True: decisionTestInput("Money back"), False: decisionTestInput("Status")}},
			expected: "Criteria for true:\nMoney back\n\nCriteria for false:\nStatus",
		},
		{
			name:     "no instructions and no criteria still sends instructions key",
			question: DecisionBooleanQuestion{},
			expected: "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
			opts := decisionTestOptions()
			opts.Questions["refund"] = tc.question
			if _, err := m.DoDecide(context.Background(), opts); err != nil {
				t.Fatal(err)
			}
			body := decisionDecodeBody(t, f.requests[0].Body)
			byName, _ := decisionQuestionsByName(t, body)
			instr, exists := byName["refund"]["instructions"]
			if !exists || instr != tc.expected {
				t.Fatalf("instructions = %#v (exists=%v), want %q", instr, exists, tc.expected)
			}
		})
	}
}

func TestDecisionMissingInstructionsOmittedForChoiceAndScore(t *testing.T) {
	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	opts := DecisionCallOptions{
		Questions: map[string]DecisionQuestion{
			"department": DecisionChoiceQuestion{Criteria: map[string]*DecisionInput{"billing": decisionTestInput("Charges")}},
			"severity":   DecisionScoreQuestion{Criteria: []*DecisionInput{decisionTestInput("Low")}},
			"refund":     DecisionBooleanQuestion{Criteria: &DecisionBooleanCriteria{True: decisionTestInput("Requests money back")}},
		},
	}
	if _, err := m.DoDecide(context.Background(), opts); err != nil {
		t.Fatal(err)
	}
	body := decisionDecodeBody(t, f.requests[0].Body)
	byName, _ := decisionQuestionsByName(t, body)
	for _, name := range []string{"department", "severity"} {
		if _, exists := byName[name]["instructions"]; exists {
			t.Fatalf("%s instructions should be omitted: %v", name, byName[name])
		}
	}
	if got := byName["refund"]["instructions"]; got != "Criteria for true:\nRequests money back" {
		t.Fatalf("refund instructions = %q", got)
	}
}

func nestedDecisionObject(levels int) map[string]any {
	v := map[string]any{"leaf": true}
	for i := 1; i < levels; i++ {
		v = map[string]any{"next": v}
	}
	return v
}

func objectWithKeys(count int) map[string]any {
	m := make(map[string]any, count)
	for i := 0; i < count; i++ {
		m[fmt.Sprintf("k%d", i)] = 0
	}
	return m
}

func TestDecisionJSONStatePartShapesAndLimits(t *testing.T) {
	cases := []struct {
		name   string
		value  any
		native bool
	}{
		{"array of objects", []any{map[string]any{"charge": 49}, map[string]any{"charge": 49}}, true},
		{"empty array", []any{}, false},
		{"mixed array", []any{map[string]any{"charge": 49}, 49}, false},
		{"array with null", []any{"glass vase", nil}, false},
		{"string", "charged twice", false},
		{"null", nil, false},
		{"number", 42, false},
		{"object", map[string]any{"a": 1}, true},
		{"32 container levels", nestedDecisionObject(32), true},
		{"33 container levels", nestedDecisionObject(33), false},
		{"9000 keys", objectWithKeys(9000), true},
		{"10000 keys plus root", objectWithKeys(10000), false},
		{"200 KiB", map[string]any{"blob": strings.Repeat("x", 200*1024)}, true},
		{"over 256 KiB", map[string]any{"blob": strings.Repeat("x", 256*1024)}, false},
		{"over 256 KiB multibyte", map[string]any{"blob": strings.Repeat("é", 140*1024)}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
			opts := decisionTestOptions()
			opts.State = []DecisionStatePart{&DecisionJSONPart{Value: tc.value}}
			if _, err := m.DoDecide(context.Background(), opts); err != nil {
				t.Fatal(err)
			}
			body := decisionDecodeBody(t, f.requests[0].Body)
			part := body["input"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)
			if tc.native {
				if part["type"] != "input_json" {
					t.Fatalf("part type = %v, want input_json", part["type"])
				}
				wantRaw, err := json.Marshal(tc.value)
				if err != nil {
					t.Fatal(err)
				}
				var wantVal any
				if err := json.Unmarshal(wantRaw, &wantVal); err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(part["data"], wantVal) {
					t.Fatalf("input_json data mismatch (type %T)", part["data"])
				}
			} else {
				wantJSON, err := json.Marshal(tc.value)
				if err != nil {
					t.Fatal(err)
				}
				if part["type"] != "input_text" || part["text"] != string(wantJSON) {
					t.Fatalf("part = type %v text len %d, want input_text text len %d", part["type"], len(fmt.Sprint(part["text"])), len(wantJSON))
				}
			}
		})
	}
}

func TestDecisionStatePartsImagesAndDetail(t *testing.T) {
	png := []byte{0x89, 0x50, 0x4e, 0x47}
	jpg := []byte{0xff, 0xd8, 0xff, 0xe0}
	gif := []byte("GIF89a")
	webp := []byte{'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'}

	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	opts := decisionTestOptions()
	opts.State = []DecisionStatePart{
		DecisionTextPart{Text: "Inspect this package."},
		DecisionJSONPart{Value: []any{"glass vase", nil}},
		DecisionFilePart{MediaType: "image/png", Data: png, Detail: "high"},
		DecisionFilePart{MediaType: "image", Data: jpg},
		&DecisionFilePart{MediaType: "", Data: gif},
		DecisionFilePart{MediaType: "image/", Data: webp},
		DecisionTextPart{Text: "Look for cracks."},
	}
	if _, err := m.DoDecide(context.Background(), opts); err != nil {
		t.Fatal(err)
	}
	body := decisionDecodeBody(t, f.requests[0].Body)
	gotContent := body["input"].([]any)[0].(map[string]any)["content"]
	wantContent := []any{
		map[string]any{"type": "input_text", "text": "Inspect this package."},
		map[string]any{"type": "input_text", "text": `["glass vase",null]`},
		map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + base64.StdEncoding.EncodeToString(png), "detail": "high"},
		map[string]any{"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpg)},
		map[string]any{"type": "input_image", "image_url": "data:image/gif;base64," + base64.StdEncoding.EncodeToString(gif)},
		map[string]any{"type": "input_image", "image_url": "data:image/webp;base64," + base64.StdEncoding.EncodeToString(webp)},
		map[string]any{"type": "input_text", "text": "Look for cracks."},
	}
	if !reflect.DeepEqual(gotContent, wantContent) {
		t.Fatalf("content =\n%#v\nwant\n%#v", gotContent, wantContent)
	}

	// Rejected media types before any HTTP call.
	for _, bad := range []DecisionFilePart{
		{MediaType: "audio/wav", Data: []byte{0, 0, 0, 0}},
		{MediaType: "image/svg+xml", Data: []byte("AAAA")},
		{MediaType: "application/pdf", Data: []byte("%PDF")},
		{MediaType: "image", Data: []byte("not an image")},
		{MediaType: "image/bmp", Data: []byte("BM..........")},
	} {
		f.requests = nil
		opts.State = []DecisionStatePart{bad}
		_, err := m.DoDecide(context.Background(), opts)
		var ufe UnsupportedFunctionalityError
		if !errors.As(err, &ufe) {
			t.Fatalf("err = %v (%T), want UnsupportedFunctionalityError", err, err)
		}
		wantFunc := "OpenAI decision image media type: " + bad.MediaType
		if ufe.Functionality != wantFunc {
			t.Fatalf("functionality = %q, want %q", ufe.Functionality, wantFunc)
		}
		if len(f.requests) != 0 {
			t.Fatal("HTTP call should not be made for unsupported media type")
		}
	}
}

func TestDecisionProviderOptionsAndWarnings(t *testing.T) {
	t.Run("promptCacheKey without warning", func(t *testing.T) {
		m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
		opts := decisionTestOptions()
		opts.ProviderOptions = ProviderOptions{"openai": {"promptCacheKey": "tenant-42"}}
		res, err := m.DoDecide(context.Background(), opts)
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("warnings = %+v", res.Warnings)
		}
		body := decisionDecodeBody(t, f.requests[0].Body)
		if body["prompt_cache_key"] != "tenant-42" {
			t.Fatalf("prompt_cache_key = %v", body["prompt_cache_key"])
		}

		_, err = m.DoDecide(context.Background(), decisionTestOptions())
		if err != nil {
			t.Fatal(err)
		}
		body2 := decisionDecodeBody(t, f.requests[1].Body)
		if _, ok := body2["prompt_cache_key"]; ok {
			t.Fatal("prompt_cache_key should be omitted when unset")
		}
	})

	t.Run("safetyIdentifier valid and invalid", func(t *testing.T) {
		for _, id := range []string{"", "user-123", strings.Repeat("x", 128)} {
			m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
			opts := decisionTestOptions()
			opts.ProviderOptions = ProviderOptions{"openai": {"safetyIdentifier": id, "reasoningEffort": "high"}}
			res, err := m.DoDecide(context.Background(), opts)
			if err != nil {
				t.Fatal(err)
			}
			body := decisionDecodeBody(t, f.requests[0].Body)
			if got, ok := body["safety_identifier"]; !ok || got != id {
				t.Fatalf("safety_identifier = %#v (present=%v), want %q", got, ok, id)
			}
			if _, ok := body["reasoningEffort"]; ok {
				t.Fatal("reasoningEffort must not be sent")
			}
			wantWarnings := []Warning{{Type: "unsupported", Feature: "providerOptions.openai.reasoningEffort"}}
			if !reflect.DeepEqual(res.Warnings, wantWarnings) {
				t.Fatalf("warnings = %+v, want %+v", res.Warnings, wantWarnings)
			}
		}

		for _, bad := range []any{123, nil, strings.Repeat("x", 129)} {
			m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
			opts := decisionTestOptions()
			opts.ProviderOptions = ProviderOptions{"openai": {"safetyIdentifier": bad}}
			_, err := m.DoDecide(context.Background(), opts)
			var ipe InvalidPromptError
			if !errors.As(err, &ipe) {
				t.Fatalf("safetyIdentifier %v: err = %v (%T), want InvalidPromptError", bad, err, err)
			}
			if len(f.requests) != 0 {
				t.Fatal("HTTP call must not happen for invalid safetyIdentifier")
			}
		}
	})

	t.Run("unsupported options warned in deterministic order", func(t *testing.T) {
		m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
		maxTokens := 512
		reasoning := "high"
		opts := decisionTestOptions()
		opts.MaxOutputTokens = &maxTokens
		opts.Reasoning = &reasoning
		opts.ProviderOptions = ProviderOptions{
			"openai": {
				"zebraOption":      true,
				"alphaOption":      1,
				"safetyIdentifier": "safe",
				"promptCacheKey":   "cache",
				"reasoningEffort":  "high",
			},
			"openai-compatible": {"compatOnly": true},
		}
		res, err := m.DoDecide(context.Background(), opts)
		if err != nil {
			t.Fatal(err)
		}
		want := []Warning{
			{Type: "unsupported", Feature: "maxOutputTokens"},
			{Type: "unsupported", Feature: "reasoning"},
			{Type: "unsupported", Feature: "providerOptions.openai.alphaOption"},
			{Type: "unsupported", Feature: "providerOptions.openai.reasoningEffort"},
			{Type: "unsupported", Feature: "providerOptions.openai.zebraOption"},
		}
		if !reflect.DeepEqual(res.Warnings, want) {
			t.Fatalf("warnings = %+v, want %+v", res.Warnings, want)
		}
		body := decisionDecodeBody(t, f.requests[0].Body)
		for _, forbidden := range []string{"maxOutputTokens", "max_output_tokens", "reasoning", "reasoning_effort", "reasoningEffort", "alphaOption"} {
			if _, ok := body[forbidden]; ok {
				t.Fatalf("body must not contain %q", forbidden)
			}
		}
		if body["safety_identifier"] != "safe" || body["prompt_cache_key"] != "cache" {
			t.Fatalf("expected supported options to be sent: %v", body)
		}
	})

	t.Run("empty reasoning string still warns when pointer non-nil", func(t *testing.T) {
		m, _, _ := decisionTestSetup(decisionTestFixtureBody, 200)
		empty := ""
		opts := decisionTestOptions()
		opts.Reasoning = &empty
		res, err := m.DoDecide(context.Background(), opts)
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Feature != "reasoning" {
			t.Fatalf("warnings = %+v", res.Warnings)
		}
	})
}

func TestDecisionResponseValidationErrors(t *testing.T) {
	cases := []struct {
		name    string
		body    string
		wantMsg string
	}{
		{"empty answers", `{"answers":[]}`, "Decisions must return exactly one answer for every question."},
		{"extra answer", `{"answers":[{"type":"predicate","name":"refund","probability":0.5}]}`, "Decisions must return exactly one answer for every question."},
		{"null answers", `{"answers":null}`, ""},
		{"missing answers", `{}`, ""},
		{"top level array", `[]`, ""},
		{"top level null", `null`, ""},
		{"malformed json", `{invalid`, ""},
		{
			"duplicate question names",
			`{"answers":[{"type":"predicate","name":"refund","probability":0.5},{"type":"predicate","name":"refund","probability":0.4},{"type":"predicate","name":"refund","probability":0.3}]}`,
			"Decisions must return exactly one answer for every question.",
		},
		{
			"unknown question name",
			`{"answers":[{"type":"predicate","name":"refund","probability":0.5},{"type":"predicate","name":"unknown","probability":0.5}]}`,
			"Decisions must return exactly one answer for every question.",
		},
		{
			"predicate probability too high",
			`{"answers":[{"type":"predicate","name":"refund","probability":1.1},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"score","name":"severity","score":1,"probabilities":[]}]}`,
			"",
		},
		{
			"predicate probability negative",
			`{"answers":[{"type":"predicate","name":"refund","probability":-0.1},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"score","name":"severity","score":1,"probabilities":[]}]}`,
			"",
		},
		{
			"predicate missing probability",
			`{"answers":[{"type":"predicate","name":"refund"},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"score","name":"severity","score":1,"probabilities":[]}]}`,
			"",
		},
		{
			"choice missing probabilities",
			`{"answers":[{"type":"choice","name":"department","choice":"billing"},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"choice missing choice string",
			`{"answers":[{"type":"choice","name":"department","probabilities":[]},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"choice confidence out of range",
			`{"answers":[{"type":"choice","name":"department","choice":"billing","confidence":1.5,"probabilities":[]},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"score non-integer probability value",
			`{"answers":[{"type":"score","name":"severity","score":1,"probabilities":[{"value":0.5,"probability":1}]},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"score negative probability value",
			`{"answers":[{"type":"score","name":"severity","score":1,"probabilities":[{"value":-1,"probability":1}]},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"score string probability value",
			`{"answers":[{"type":"score","name":"severity","score":1,"probabilities":[{"value":"0","probability":1}]},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"duplicate choice probability values",
			`{"answers":[{"type":"choice","name":"department","choice":"billing","probabilities":[{"value":"a","probability":0.5},{"value":"a","probability":0.5}]},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"Decisions returned duplicate probability values.",
		},
		{
			"duplicate score probability values",
			`{"answers":[{"type":"score","name":"severity","score":1,"probabilities":[{"value":0,"probability":0.5},{"value":0,"probability":0.5}]},{"type":"choice","name":"department","choice":"billing","probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"Decisions returned duplicate probability values.",
		},
		{
			"unnamed refusal",
			`{"answers":[{"type":"refusal","name":null},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"OpenAI Decisions refused an unnamed question.",
		},
		{
			"refusal missing name",
			`{"answers":[{"type":"refusal"},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"unknown answer type",
			`{"answers":[{"type":"noul","name":"refund","probability":0.5},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
		{
			"usage wrong type",
			`{"usage":"bad","answers":[{"type":"refusal","name":"department"},{"type":"score","name":"severity","score":1,"probabilities":[]},{"type":"predicate","name":"refund","probability":0.5}]}`,
			"",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, _, _ := decisionTestSetup(tc.body, 200)
			_, err := m.DoDecide(context.Background(), decisionTestOptions())
			var ire InvalidResponseDataError
			if !errors.As(err, &ire) {
				t.Fatalf("err = %v (%T), want InvalidResponseDataError", err, err)
			}
			if tc.wantMsg != "" && ire.Message != tc.wantMsg {
				t.Fatalf("message = %q, want %q", ire.Message, tc.wantMsg)
			}
		})
	}
}

func TestDecisionPartialAndUnexpectedAnswerSets(t *testing.T) {
	cases := []string{
		`{"answers":[{"type":"predicate","name":"refund","probability":0.96}]}`,
		`{"answers":[{"type":"predicate","name":"refund","probability":0.96},{"type":"predicate","name":"refund","probability":0.5},{"type":"predicate","name":"refund","probability":0.2}]}`,
		`{"answers":[{"type":"predicate","name":"refund","probability":0.96},{"type":"score","name":"severity","score":0.9,"probabilities":[]},{"type":"predicate","name":"other","probability":0.5}]}`,
	}
	for i, body := range cases {
		m, _, _ := decisionTestSetup(body, 200)
		_, err := m.DoDecide(context.Background(), decisionTestOptions())
		var ire InvalidResponseDataError
		if !errors.As(err, &ire) {
			t.Fatalf("case %d: err = %v, want InvalidResponseDataError", i, err)
		}
		if ire.Message != "Decisions must return exactly one answer for every question." {
			t.Fatalf("case %d: message = %q", i, ire.Message)
		}
	}
}

func TestDecisionRefusalAndUsage(t *testing.T) {
	body := `{
		"model": "gpt-6-luna-resolved",
		"usage": {
			"input_tokens": 387,
			"input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 20},
			"output_tokens": 3,
			"output_tokens_details": {"reasoning_tokens": 2},
			"total_tokens": 390
		},
		"answers": [
			{"type": "refusal", "name": "department"},
			{"type": "predicate", "name": "refund", "probability": 0.99},
			{"type": "score", "name": "severity", "score": 1, "probabilities": [{"value": 0, "probability": 0}, {"value": 1, "probability": 1}, {"value": 2, "probability": 0}], "confidence": 1}
		]
	}`
	m, _, _ := decisionTestSetup(body, 200)
	res, err := m.DoDecide(context.Background(), decisionTestOptions())
	if err != nil {
		t.Fatal(err)
	}
	if got := res.Answers["department"]; !reflect.DeepEqual(got, DecisionAnswer{Type: DecisionAnswerRefusal}) {
		t.Fatalf("refusal answer = %+v", got)
	}
	if res.Answers["refund"].Probability != 0.99 {
		t.Fatalf("refund = %+v", res.Answers["refund"])
	}
	if res.Usage == nil || res.Usage.InputTokens == nil || *res.Usage.InputTokens != 387 || res.Usage.OutputTokens == nil || *res.Usage.OutputTokens != 3 {
		t.Fatalf("usage = %+v", res.Usage)
	}
	if res.Response.ModelID != "gpt-6-luna-resolved" {
		t.Fatalf("response model = %q", res.Response.ModelID)
	}
	pm := res.ProviderMetadata["openai"].(map[string]any)
	conf := pm["confidence"].(map[string]any)
	if !reflect.DeepEqual(conf, map[string]any{"severity": float64(1)}) {
		t.Fatalf("confidence = %#v (refused department must not have confidence)", conf)
	}
	um, ok := pm["usage"].(map[string]any)
	if !ok || um["input_tokens"] != float64(387) {
		t.Fatalf("usage metadata = %#v", pm["usage"])
	}

	// Absent/null usage and model: no invented counts, empty confidence map always present.
	mNull, _, _ := decisionTestSetup(`{"usage":null,"model":null,"answers":[{"type":"predicate","name":"refund","probability":0.5},{"type":"choice","name":"department","choice":"billing","probabilities":[{"value":"billing","probability":1}]},{"type":"score","name":"severity","score":0,"probabilities":[{"value":0,"probability":1}]}]}`, 200)
	resNull, err := mNull.DoDecide(context.Background(), decisionTestOptions())
	if err != nil {
		t.Fatal(err)
	}
	if resNull.Usage != nil || resNull.Response.ModelID != "gpt-6-luna" {
		t.Fatalf("usage = %+v model = %q", resNull.Usage, resNull.Response.ModelID)
	}
	pmNull := resNull.ProviderMetadata["openai"].(map[string]any)
	if _, ok := pmNull["usage"]; ok {
		t.Fatal("usage metadata must be omitted when usage is null")
	}
	if !reflect.DeepEqual(pmNull["confidence"], map[string]any{}) {
		t.Fatalf("confidence metadata = %#v, want empty non-nil map", pmNull["confidence"])
	}

	// Partial usage preserves zero token count and nil for null output_tokens.
	mPart, _, _ := decisionTestSetup(`{"usage":{"input_tokens":0,"output_tokens":null},"answers":[{"type":"predicate","name":"refund","probability":0.5},{"type":"choice","name":"department","choice":"billing","probabilities":[{"value":"billing","probability":1}]},{"type":"score","name":"severity","score":0,"probabilities":[{"value":0,"probability":1}]}]}`, 200)
	resPart, err := mPart.DoDecide(context.Background(), decisionTestOptions())
	if err != nil {
		t.Fatal(err)
	}
	if resPart.Usage == nil || resPart.Usage.InputTokens == nil || *resPart.Usage.InputTokens != 0 || resPart.Usage.OutputTokens != nil {
		t.Fatalf("partial usage = %+v", resPart.Usage)
	}
}

func TestDecisionAPIErrorAndProviderErrors(t *testing.T) {
	m, _, _ := decisionTestSetup(`{"error":{"message":"Decisions access not enabled","type":"invalid_request_error"}}`, 403)
	_, err := m.DoDecide(context.Background(), decisionTestOptions())
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("err = %v (%T), want *APICallError", err, err)
	}
	if apiErr.Status != 403 || apiErr.Message != "Decisions access not enabled" {
		t.Fatalf("apiErr = %+v", apiErr)
	}

	t.Setenv("OPENAI_API_KEY", "")
	p := CreateOpenAI(ProviderSettings{}).(*openaiProvider)
	mMissing := newDecisionModel(p, "gpt-6-luna")
	if _, err := mMissing.DoDecide(context.Background(), decisionTestOptions()); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("err = %v, want ErrMissingAPIKey", err)
	}
}

func TestDecisionDoEvaluateAndContextCancellation(t *testing.T) {
	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	res, err := m.DoEvaluate(context.Background(), decisionTestOptions())
	if err != nil {
		t.Fatal(err)
	}
	if res.Answers["refund"].Probability != 0.96 {
		t.Fatalf("DoEvaluate answers = %+v", res.Answers)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.DoDecide(ctx, decisionTestOptions()); err == nil {
		t.Fatal("expected context cancellation error")
	}
	if len(f.requests) != 1 {
		t.Fatalf("canceled call must not send HTTP; requests = %d", len(f.requests))
	}
}

func TestDecisionQuestionsDeterministicAcrossRuns(t *testing.T) {
	m, _, f := decisionTestSetup(decisionTestFixtureBody, 200)
	opts := decisionTestOptions()
	opts.Questions = maps.Clone(opts.Questions)
	var firstBody []byte
	for i := 0; i < 10; i++ {
		if _, err := m.DoDecide(context.Background(), opts); err != nil {
			t.Fatal(err)
		}
		got := f.requests[i].Body
		if i == 0 {
			firstBody = got
			continue
		}
		if !bytes.Equal(firstBody, got) {
			t.Fatalf("request body not deterministic on iteration %d", i)
		}
	}
}

func TestDecisionInputMarshalRoundTrip(t *testing.T) {
	var in DecisionInput
	if err := json.Unmarshal([]byte(`{"a":[1,"x"]}`), &in); err != nil {
		t.Fatal(err)
	}
	if !in.isSet() {
		t.Fatal("expected isSet true")
	}
	txt, err := in.toText()
	if err != nil || txt != `{"a":[1,"x"]}` {
		t.Fatalf("toText = %q, %v", txt, err)
	}
	b, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	var back any
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, map[string]any{"a": []any{float64(1), "x"}}) {
		t.Fatalf("round trip = %v", back)
	}
	var nullIn DecisionInput
	if err := json.Unmarshal([]byte(`null`), &nullIn); err != nil {
		t.Fatal(err)
	}
	if nullIn.isSet() {
		t.Fatal("null input should not be set")
	}
}
