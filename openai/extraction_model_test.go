package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

type extractionTestFetcher struct {
	statusCode int
	body       string
	calls      int
	lastURL    string
	lastHeader http.Header
	lastBody   []byte
}

func (f *extractionTestFetcher) Do(req *http.Request) (*http.Response, error) {
	f.calls++
	f.lastURL = req.URL.String()
	f.lastHeader = req.Header.Clone()
	if req.Body != nil {
		b, err := io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		f.lastBody = b
	}
	status := f.statusCode
	if status == 0 {
		status = 200
	}
	header := http.Header{"Content-Type": []string{"application/json"}}
	return &http.Response{
		StatusCode: status,
		Header:     header,
		Body:       io.NopCloser(strings.NewReader(f.body)),
	}, nil
}

func extractionIntPtr(v int) *int       { return &v }
func extractionBoolPtr(v bool) *bool    { return &v }
func extractionStrPtr(v string) *string { return &v }

func extractionHTTPBody(t *testing.T, status string, content []map[string]any) string {
	t.Helper()
	body := map[string]any{
		"id":         "resp_test",
		"object":     "response",
		"created_at": 1794441351,
		"status":     status,
		"model":      "gpt-6.1-sol",
		"output": []map[string]any{
			{
				"id":      "msg_1",
				"type":    "message",
				"role":    "assistant",
				"status":  "completed",
				"content": content,
			},
		},
		"usage": map[string]any{
			"input_tokens":  438,
			"output_tokens": 66,
			"total_tokens":  504,
		},
	}
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal response body: %v", err)
	}
	return string(b)
}

func extractionTextBody(t *testing.T, text string) string {
	t.Helper()
	return extractionHTTPBody(t, "completed", []map[string]any{
		{"type": "output_text", "text": text, "annotations": []any{}, "logprobs": []any{}},
	})
}

func TestExtractionEndToEnd(t *testing.T) {
	f := &extractionTestFetcher{
		body: extractionTextBody(t, `{"f0":["Ana","Bo"],"f1":"2027-03-03","f2":"INV-2041","f3":null,"f4":1250.126}`),
	}
	p := newOpenAIForTest(f, "https://example.com/v1")
	m := p.ExtractionModel("gpt-6.1-sol")

	if m.Provider() != "openai.extraction" {
		t.Fatalf("Provider() = %q, want openai.extraction", m.Provider())
	}
	if m.ModelID() != "gpt-6.1-sol" {
		t.Fatalf("ModelID() = %q, want gpt-6.1-sol", m.ModelID())
	}
	if want := []string{"text", "number", "date", "time", "datetime", "duration", "list"}; !reflect.DeepEqual(m.SupportedFieldTypes(), want) {
		t.Fatalf("SupportedFieldTypes() = %v, want %v", m.SupportedFieldTypes(), want)
	}

	maxTokens := 512
	headers := http.Header{"X-Custom": []string{"yes"}}
	res, err := m.DoExtract(context.Background(), ExtractionCallOptions{
		State: []DecisionStatePart{
			DecisionTextPart{Text: "Invoice INV-2041. Total due $1,250.13 by March 3. Contacts: Ana, Bo."},
			DecisionJSONPart{Value: map[string]any{"vendor": "Acme"}},
			&DecisionTextPart{Text: "Pointer text"},
			&DecisionJSONPart{Value: 42},
			DecisionFilePart{MediaType: "image/png", Data: []byte{1, 2, 3}, Filename: "pic.png", Detail: "high"},
			&DecisionFilePart{MediaType: "application/pdf", Data: []byte("%PDF-1.4"), Filename: "inv.pdf"},
		},
		Fields: map[string]ExtractionField{
			"total":         {Type: "number", Decimals: extractionIntPtr(2), Unit: "USD"},
			"invoiceNumber": {Type: "text", Instructions: "Invoice identifier"},
			"dueDate":       {Type: "date"},
			"contacts":      {Type: "list", Items: "text"},
			"purchaseOrder": {Type: "text"},
		},
		ReferenceDate:   "2026-11-11",
		MaxOutputTokens: &maxTokens,
		Headers:         headers,
		ProviderOptions: ProviderOptions{"openai": {"reasoningEffort": "low"}},
	})
	if err != nil {
		t.Fatalf("DoExtract: %v", err)
	}
	if f.calls != 1 {
		t.Fatalf("fetch calls = %d, want 1", f.calls)
	}
	if f.lastURL != "https://example.com/v1/responses" {
		t.Fatalf("request URL = %q, want https://example.com/v1/responses", f.lastURL)
	}
	if got := f.lastHeader.Get("X-Custom"); got != "yes" {
		t.Fatalf("X-Custom header = %q, want yes", got)
	}

	var reqBody map[string]any
	if err := json.Unmarshal(f.lastBody, &reqBody); err != nil {
		t.Fatalf("decode request body: %v", err)
	}
	if got, _ := reqBody["max_output_tokens"].(float64); got != 512 {
		t.Fatalf("max_output_tokens = %v, want 512", reqBody["max_output_tokens"])
	}
	if r, _ := reqBody["reasoning"].(map[string]any); r["effort"] != "low" {
		t.Fatalf("reasoning effort = %v, want low (from ProviderOptions override)", reqBody["reasoning"])
	}

	textCfg, ok := reqBody["text"].(map[string]any)
	if !ok {
		t.Fatalf("missing text config: %v", reqBody["text"])
	}
	format, ok := textCfg["format"].(map[string]any)
	if !ok {
		t.Fatalf("missing text.format: %v", textCfg)
	}
	if format["type"] != "json_schema" || format["name"] != "extraction" || format["strict"] != true {
		t.Fatalf("unexpected text.format: %#v", format)
	}
	schema, ok := format["schema"].(map[string]any)
	if !ok {
		t.Fatalf("missing schema: %v", format)
	}
	if want := []any{"f0", "f1", "f2", "f3", "f4"}; !reflect.DeepEqual(schema["required"], want) {
		t.Fatalf("schema.required = %#v, want %#v", schema["required"], want)
	}
	if schema["type"] != "object" || schema["additionalProperties"] != false {
		t.Fatalf("unexpected root schema flags: %#v", schema)
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok || len(props) != 5 {
		t.Fatalf("unexpected schema.properties: %#v", schema["properties"])
	}
	for _, key := range []string{"f0", "f1", "f2", "f3", "f4"} {
		pProp, ok := props[key].(map[string]any)
		if !ok {
			t.Fatalf("missing property %s", key)
		}
		anyOf, ok := pProp["anyOf"].([]any)
		if !ok || len(anyOf) != 2 {
			t.Fatalf("property %s anyOf = %#v", key, pProp["anyOf"])
		}
		if !reflect.DeepEqual(anyOf[1], map[string]any{"type": "null"}) {
			t.Fatalf("property %s anyOf[1] = %#v, want null schema", key, anyOf[1])
		}
	}
	f0Schema := props["f0"].(map[string]any)["anyOf"].([]any)[0].(map[string]any)
	if f0Schema["type"] != "array" || f0Schema["description"] != extractionFormats["list"] {
		t.Fatalf("f0 schema = %#v", f0Schema)
	}
	f0Items := f0Schema["items"].(map[string]any)
	if f0Items["type"] != "string" || f0Items["description"] != extractionFormats["text"] {
		t.Fatalf("f0 items schema = %#v", f0Items)
	}
	f4Schema := props["f4"].(map[string]any)["anyOf"].([]any)[0].(map[string]any)
	if f4Schema["type"] != "number" || f4Schema["description"] != extractionFormats["number"] {
		t.Fatalf("f4 schema = %#v", f4Schema)
	}

	input, ok := reqBody["input"].([]any)
	if !ok || len(input) != 2 {
		t.Fatalf("unexpected input array: %#v", reqBody["input"])
	}
	sysItem := input[0].(map[string]any)
	if sysItem["role"] != "system" || sysItem["content"] != extractionSystemPrompt {
		t.Fatalf("unexpected system message: %#v", sysItem)
	}
	userItem := input[1].(map[string]any)
	if userItem["role"] != "user" {
		t.Fatalf("unexpected user role: %#v", userItem)
	}
	userParts := userItem["content"].([]any)
	if len(userParts) != 8 {
		t.Fatalf("user content parts = %d, want 8", len(userParts))
	}
	fieldsText := userParts[0].(map[string]any)["text"].(string)
	var fieldsPayload map[string]any
	if err := json.Unmarshal([]byte(fieldsText), &fieldsPayload); err != nil {
		t.Fatalf("fields text not JSON: %v", err)
	}
	if fieldsPayload["referenceDate"] != "2026-11-11" {
		t.Fatalf("referenceDate = %v, want 2026-11-11", fieldsPayload["referenceDate"])
	}
	fieldDescs := fieldsPayload["fields"].(map[string]any)
	f0Desc := fieldDescs["f0"].(map[string]any)
	if f0Desc["id"] != "contacts" || f0Desc["type"] != "list" || f0Desc["items"] != "text" {
		t.Fatalf("f0 description = %#v", f0Desc)
	}
	f4Desc := fieldDescs["f4"].(map[string]any)
	if f4Desc["id"] != "total" || f4Desc["unit"] != "USD" || f4Desc["decimals"] != float64(2) {
		t.Fatalf("f4 description = %#v", f4Desc)
	}
	if _, has := fieldDescs["f3"].(map[string]any)["instructions"]; has {
		t.Fatalf("unexpected instructions in f3 description: %#v", fieldDescs["f3"])
	}
	if userParts[1].(map[string]any)["text"] != "Shared state:" {
		t.Fatalf("part 1 = %#v", userParts[1])
	}
	if userParts[2].(map[string]any)["text"] != "Invoice INV-2041. Total due $1,250.13 by March 3. Contacts: Ana, Bo." {
		t.Fatalf("part 2 = %#v", userParts[2])
	}
	if userParts[3].(map[string]any)["text"] != `{"vendor":"Acme"}` {
		t.Fatalf("part 3 (json) = %#v", userParts[3])
	}
	if userParts[4].(map[string]any)["text"] != "Pointer text" || userParts[5].(map[string]any)["text"] != "42" {
		t.Fatalf("pointer text/json parts = %#v, %#v", userParts[4], userParts[5])
	}
	imgPart := userParts[6].(map[string]any)
	if imgPart["type"] != "input_image" || imgPart["image_url"] != "data:image/png;base64,AQID" || imgPart["detail"] != "high" {
		t.Fatalf("image part = %#v", imgPart)
	}
	pdfPart := userParts[7].(map[string]any)
	if pdfPart["type"] != "input_file" || pdfPart["filename"] != "inv.pdf" || !strings.HasPrefix(pdfPart["file_data"].(string), "data:application/pdf;base64,") {
		t.Fatalf("pdf part = %#v", pdfPart)
	}

	wantAnswers := map[string]ExtractionAnswer{
		"contacts":      {Type: "list", Value: []any{"Ana", "Bo"}},
		"dueDate":       {Type: "date", Value: "2027-03-03"},
		"invoiceNumber": {Type: "text", Value: "INV-2041"},
		"purchaseOrder": {Type: "text", Value: nil},
		"total":         {Type: "number", Value: 1250.13},
	}
	if !reflect.DeepEqual(res.Answers, wantAnswers) {
		t.Fatalf("Answers = %#v, want %#v", res.Answers, wantAnswers)
	}
	if res.Usage == nil || res.Usage.InputTokens == nil || *res.Usage.InputTokens != 438 ||
		res.Usage.OutputTokens == nil || *res.Usage.OutputTokens != 66 {
		t.Fatalf("Usage = %#v, want input=438 output=66", res.Usage)
	}
	if res.Response.ID != "resp_test" {
		t.Fatalf("Response.ID = %q, want resp_test", res.Response.ID)
	}
	if res.ProviderMetadata["openai"] == nil {
		t.Fatalf("expected openai provider metadata, got %#v", res.ProviderMetadata)
	}
}

type extractionStubResponsesModel struct {
	result *ResponsesGenerateResult
	err    error
	calls  int
	last   ResponsesGenerateOptions
}

func (s *extractionStubResponsesModel) ModelID() string  { return "stub-model" }
func (s *extractionStubResponsesModel) Provider() string { return "openai.responses" }
func (s *extractionStubResponsesModel) DoGenerate(ctx context.Context, opts ResponsesGenerateOptions) (*ResponsesGenerateResult, error) {
	s.calls++
	s.last = opts
	if s.err != nil {
		return nil, s.err
	}
	return s.result, nil
}
func (s *extractionStubResponsesModel) DoStream(ctx context.Context, opts ResponsesStreamOptions) (*ResponsesStreamResult, error) {
	return nil, errors.New("not implemented")
}

func TestExtractionRequestOptionsAndRounding(t *testing.T) {
	stub := &extractionStubResponsesModel{
		result: &ResponsesGenerateResult{
			Content: []Content{
				ReasoningContent{Text: "ignored reasoning"},
				TextContent{Text: `{"f0":3.14159,"`},
				TextContent{Text: `f1":1.26,"f2":[1.24,2.36,"keep",null],"f3":"ok","f4":-0.001}`},
			},
			FinishReason: FinishReason{Unified: "stop"},
			Usage:        Usage{},
		},
	}
	m := &openaiExtractionModel{modelID: "custom-model", model: stub}
	maxTokens := 256
	headers := http.Header{"X-Test": []string{"1"}}
	po := ProviderOptions{"openai": {"serviceTier": "flex"}}

	res, err := m.DoExtract(context.Background(), ExtractionCallOptions{
		State: []DecisionStatePart{DecisionTextPart{Text: "state data"}},
		Fields: map[string]ExtractionField{
			"neg":      {Type: "number", Decimals: extractionIntPtr(2)},
			"amount":   {Type: "number", Decimals: extractionIntPtr(2), Integer: extractionBoolPtr(false), Unit: "USD"},
			"duration": {Type: "duration", Decimals: extractionIntPtr(1)},
			"items":    {Type: "list", Items: "number", Decimals: extractionIntPtr(1), Integer: extractionBoolPtr(true)},
			"label":    {Type: "text", Instructions: map[string]any{"hint": "short"}},
		},
		MaxOutputTokens: &maxTokens,
		Headers:         headers,
		ProviderOptions: po,
	})
	if err != nil {
		t.Fatalf("DoExtract: %v", err)
	}
	if stub.calls != 1 {
		t.Fatalf("DoGenerate calls = %d, want 1", stub.calls)
	}
	opts := stub.last
	if opts.MaxOutputTokens != &maxTokens || !reflect.DeepEqual(opts.Headers, headers) || !reflect.DeepEqual(opts.ProviderOptions, po) {
		t.Fatalf("options not passed through: max=%v headers=%v po=%v", opts.MaxOutputTokens, opts.Headers, opts.ProviderOptions)
	}
	if opts.Reasoning == nil || opts.Reasoning.Effort == nil || *opts.Reasoning.Effort != "none" {
		t.Fatalf("default reasoning effort = %#v, want none", opts.Reasoning)
	}
	if opts.StructuredOutput == nil || opts.StructuredOutput.Name != "extraction" {
		t.Fatalf("StructuredOutput = %#v", opts.StructuredOutput)
	}

	// Sorted field IDs: amount (f0), duration (f1), items (f2), label (f3), neg (f4).
	schema := opts.StructuredOutput.Schema.(map[string]any)
	if want := []string{"f0", "f1", "f2", "f3", "f4"}; !reflect.DeepEqual(schema["required"], want) {
		t.Fatalf("schema required = %v, want %v", schema["required"], want)
	}
	props := schema["properties"].(map[string]any)
	propAnyOf0 := func(key string) map[string]any {
		return props[key].(map[string]any)["anyOf"].([]any)[0].(map[string]any)
	}
	if got := propAnyOf0("f0")["type"]; got != "number" {
		t.Fatalf("f0 (amount integer=false) type = %v, want number", got)
	}
	if got := propAnyOf0("f1")["type"]; got != "number" {
		t.Fatalf("f1 (duration) type = %v, want number", got)
	}
	f2 := propAnyOf0("f2")
	if f2["type"] != "array" || f2["items"].(map[string]any)["type"] != "integer" || f2["items"].(map[string]any)["description"] != extractionFormats["number"] {
		t.Fatalf("f2 (list integer number) schema = %#v", f2)
	}
	if got := propAnyOf0("f3")["type"]; got != "string" {
		t.Fatalf("f3 (text) type = %v, want string", got)
	}

	msgs := opts.Messages
	if len(msgs) != 2 {
		t.Fatalf("messages len = %d", len(msgs))
	}
	if sm, ok := msgs[0].(SystemMessage); !ok || sm.Content != extractionSystemPrompt {
		t.Fatalf("system message = %#v", msgs[0])
	}
	um := msgs[1].(UserMessage)
	if len(um.Content) != 3 {
		t.Fatalf("user content len = %d, want 3", len(um.Content))
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(um.Content[0].(TextContent).Text), &payload); err != nil {
		t.Fatal(err)
	}
	if _, has := payload["referenceDate"]; has {
		t.Fatalf("referenceDate should be omitted when empty: %#v", payload)
	}
	descs := payload["fields"].(map[string]any)
	f0Desc := descs["f0"].(map[string]any)
	if v, exists := f0Desc["integer"]; !exists || v != false {
		t.Fatalf("explicit integer=false must be present in description: %#v", f0Desc)
	}
	if descs["f4"].(map[string]any)["decimals"] != float64(2) {
		t.Fatalf("f4 decimals missing: %#v", descs["f4"])
	}
	if _, exists := descs["f1"].(map[string]any)["decimals"]; !exists {
		t.Fatalf("duration decimals missing: %#v", descs["f1"])
	}

	// Verify answers mapped to original IDs (f4 -> neg, f0 -> amount, etc.).
	if got := res.Answers["amount"].Value; got != 3.14 {
		t.Fatalf("amount = %v, want 3.14", got)
	}
	if got := res.Answers["duration"].Value; got != 1.3 {
		t.Fatalf("duration = %v, want 1.3", got)
	}
	if want := []any{1.2, 2.4, "keep", nil}; !reflect.DeepEqual(res.Answers["items"].Value, want) {
		t.Fatalf("items = %#v, want %#v", res.Answers["items"].Value, want)
	}
	if got := res.Answers["label"].Value; got != "ok" || res.Answers["label"].Type != "text" {
		t.Fatalf("label = %#v", res.Answers["label"])
	}
	negVal, ok := res.Answers["neg"].Value.(float64)
	if !ok || negVal != 0 || math.Signbit(negVal) {
		t.Fatalf("neg = %#v (signbit=%v), want positive zero", res.Answers["neg"].Value, math.Signbit(negVal))
	}
	if res.Usage == nil || res.Usage.InputTokens != nil || res.Usage.OutputTokens != nil {
		t.Fatalf("expected non-nil Usage with nil token counts, got %#v", res.Usage)
	}

	// StructuredOutputText fallback and explicit Reasoning + ReferenceDate.
	stub.result = &ResponsesGenerateResult{
		Content:              nil,
		StructuredOutputText: `{"f0":"fallback"}`,
		FinishReason:         FinishReason{Unified: "stop"},
	}
	res2, err := m.DoExtract(context.Background(), ExtractionCallOptions{
		Fields:        map[string]ExtractionField{"only": {Type: "text"}},
		ReferenceDate: "2026-01-02",
		Reasoning:     extractionStrPtr("high"),
	})
	if err != nil {
		t.Fatalf("DoExtract fallback: %v", err)
	}
	if res2.Answers["only"].Value != "fallback" {
		t.Fatalf("fallback answer = %#v", res2.Answers["only"])
	}
	if stub.last.Reasoning == nil || *stub.last.Reasoning.Effort != "high" {
		t.Fatalf("explicit reasoning effort not forwarded: %#v", stub.last.Reasoning)
	}
	um2 := stub.last.Messages[1].(UserMessage)
	if !strings.Contains(um2.Content[0].(TextContent).Text, `"referenceDate":"2026-01-02"`) {
		t.Fatalf("referenceDate not included in payload: %s", um2.Content[0].(TextContent).Text)
	}
}

func TestExtractionContentFilterAndIncomplete(t *testing.T) {
	// Refusal content part in a completed response maps to content-filter.
	f := &extractionTestFetcher{
		body: extractionHTTPBody(t, "completed", []map[string]any{
			{"type": "refusal", "refusal": "I cannot help with that."},
		}),
	}
	p := newOpenAIForTest(f, "https://example.com/v1")
	m := newExtractionModel(p, "gpt-6.1-sol")
	res, err := m.DoExtract(context.Background(), ExtractionCallOptions{
		Fields: map[string]ExtractionField{
			"b": {Type: "number"},
			"a": {Type: "text"},
		},
	})
	if err != nil {
		t.Fatalf("DoExtract content-filter: %v", err)
	}
	wantRefusal := map[string]ExtractionAnswer{
		"a": {Type: "refusal", Value: nil},
		"b": {Type: "refusal", Value: nil},
	}
	if !reflect.DeepEqual(res.Answers, wantRefusal) {
		t.Fatalf("content-filter answers = %#v, want %#v", res.Answers, wantRefusal)
	}
	if res.Usage == nil || res.Usage.InputTokens == nil || *res.Usage.InputTokens != 438 {
		t.Fatalf("content-filter usage = %#v", res.Usage)
	}

	// Incomplete (length) finish reason -> InvalidResponseDataError.
	f2 := &extractionTestFetcher{body: `{"id":"r2","created_at":1,"model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","id":"m1","role":"assistant","status":"incomplete","content":[{"type":"output_text","text":"{\"f0\":\"a\"}"}]}]}`}
	p2 := newOpenAIForTest(f2, "https://example.com/v1")
	_, err = newExtractionModel(p2, "m").DoExtract(context.Background(), ExtractionCallOptions{
		Fields: map[string]ExtractionField{"x": {Type: "text"}},
	})
	var respErr InvalidResponseDataError
	if !errors.As(err, &respErr) {
		t.Fatalf("expected InvalidResponseDataError, got %T: %v", err, err)
	}
	if respErr.Message != "Extraction did not complete: length." {
		t.Fatalf("error message = %q, want %q", respErr.Message, "Extraction did not complete: length.")
	}

	// DoGenerate error passthrough.
	sentinel := errors.New("network down")
	stub := &extractionStubResponsesModel{err: sentinel}
	mStub := &openaiExtractionModel{modelID: "m", model: stub}
	_, err = mStub.DoExtract(context.Background(), ExtractionCallOptions{Fields: map[string]ExtractionField{"x": {Type: "text"}}})
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error, got %v", err)
	}
}

func TestExtractionInvalidJSONAndKeySets(t *testing.T) {
	cases := []struct {
		name    string
		text    string
		wantMsg string
	}{
		{"invalid syntax", `{"f0":`, "Extraction did not return valid JSON."},
		{"empty text", ``, "Extraction did not return valid JSON."},
		{"array json", `[1,2]`, "Extraction did not return valid JSON."},
		{"null json", `null`, "Extraction did not return valid JSON."},
		{"string json", `"hello"`, "Extraction did not return valid JSON."},
		{"missing key", `{"f0":"a"}`, "Extraction must return exactly one value per field."},
		{"extra key", `{"f0":"a","f1":"b","f2":"c"}`, "Extraction must return exactly one value per field."},
		{"wrong key same length", `{"f0":"a","f9":"b"}`, "Extraction must return exactly one value per field."},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := &extractionStubResponsesModel{
				result: &ResponsesGenerateResult{
					Content:      []Content{TextContent{Text: tc.text}},
					FinishReason: FinishReason{Unified: "stop"},
				},
			}
			m := &openaiExtractionModel{modelID: "m", model: stub}
			_, err := m.DoExtract(context.Background(), ExtractionCallOptions{
				Fields: map[string]ExtractionField{
					"one": {Type: "text"},
					"two": {Type: "text"},
				},
			})
			var respErr InvalidResponseDataError
			if !errors.As(err, &respErr) {
				t.Fatalf("expected InvalidResponseDataError, got %T: %v", err, err)
			}
			if respErr.Message != tc.wantMsg {
				t.Fatalf("message = %q, want %q", respErr.Message, tc.wantMsg)
			}
		})
	}
}

type extractionForeignStatePart struct{}

func (extractionForeignStatePart) decisionStatePart() {}

func TestExtractionValidationBeforeIO(t *testing.T) {
	type tc struct {
		name   string
		opts   ExtractionCallOptions
		ctx    context.Context
		isType func(error) bool
	}
	validFields := map[string]ExtractionField{"ok": {Type: "text"}}
	cases := []tc{
		{
			name:   "nil fields",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "empty fields",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "unsupported field type",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{"ok": {Type: "boolean"}}},
			isType: func(err error) bool { _, ok := err.(UnsupportedFunctionalityError); return ok },
		},
		{
			name:   "bad list items",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{"ok": {Type: "list", Items: "boolean"}}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "missing list items",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{"ok": {Type: "list"}}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "negative decimals",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{"ok": {Type: "number", Decimals: extractionIntPtr(-1)}}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "too many decimals",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: map[string]ExtractionField{"ok": {Type: "number", Decimals: extractionIntPtr(7)}}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name: "bad file media type text",
			ctx:  context.Background(),
			opts: ExtractionCallOptions{
				Fields: validFields,
				State:  []DecisionStatePart{DecisionFilePart{MediaType: "text/plain", Data: []byte("hi")}},
			},
			isType: func(err error) bool { _, ok := err.(UnsupportedFunctionalityError); return ok },
		},
		{
			name: "bad file media type audio pointer",
			ctx:  context.Background(),
			opts: ExtractionCallOptions{
				Fields: validFields,
				State:  []DecisionStatePart{&DecisionFilePart{MediaType: "audio/wav", Data: []byte{1}}},
			},
			isType: func(err error) bool { _, ok := err.(UnsupportedFunctionalityError); return ok },
		},
		{
			name: "nil state part",
			ctx:  context.Background(),
			opts: ExtractionCallOptions{Fields: validFields, State: []DecisionStatePart{nil}},
			isType: func(err error) bool {
				_, ok := err.(InvalidPromptError)
				return ok
			},
		},
		{
			name:   "nil text part pointer",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: validFields, State: []DecisionStatePart{(*DecisionTextPart)(nil)}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "nil json part pointer",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: validFields, State: []DecisionStatePart{(*DecisionJSONPart)(nil)}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "nil file part pointer",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: validFields, State: []DecisionStatePart{(*DecisionFilePart)(nil)}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "unknown state part type",
			ctx:    context.Background(),
			opts:   ExtractionCallOptions{Fields: validFields, State: []DecisionStatePart{extractionForeignStatePart{}}},
			isType: func(err error) bool { _, ok := err.(InvalidPromptError); return ok },
		},
		{
			name:   "canceled context",
			ctx:    func() context.Context { c, cancel := context.WithCancel(context.Background()); cancel(); return c }(),
			opts:   ExtractionCallOptions{Fields: validFields},
			isType: func(err error) bool { return errors.Is(err, context.Canceled) },
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f := &extractionTestFetcher{body: extractionTextBody(t, `{"f0":"x"}`)}
			p := newOpenAIForTest(f, "https://example.com/v1")
			m := newExtractionModel(p, "gpt-6.1-sol")
			_, err := m.DoExtract(c.ctx, c.opts)
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !c.isType(err) {
				t.Fatalf("unexpected error type %T: %v", err, err)
			}
			if f.calls != 0 {
				t.Fatalf("fetch called %d times before validation error, want 0", f.calls)
			}
		})
	}

	// Verify exact error strings for the contract-specified messages.
	f := &extractionTestFetcher{body: extractionTextBody(t, `{}`)}
	m := newExtractionModel(newOpenAIForTest(f, "https://example.com/v1"), "gpt-6.1-sol")

	_, err := m.DoExtract(context.Background(), ExtractionCallOptions{})
	if e, ok := err.(InvalidPromptError); !ok || e.Message != "Extraction requires at least one field." {
		t.Fatalf("empty fields error = %#v", err)
	}
	_, err = m.DoExtract(context.Background(), ExtractionCallOptions{
		Fields: map[string]ExtractionField{"rate": {Type: "boolean"}},
	})
	wantUnsupported := `extraction field type "boolean" for field "rate" (model gpt-6.1-sol)`
	if e, ok := err.(UnsupportedFunctionalityError); !ok || e.Functionality != wantUnsupported {
		t.Fatalf("unsupported field error = %#v, want Functionality %q", err, wantUnsupported)
	}
	_, err = m.DoExtract(context.Background(), ExtractionCallOptions{
		Fields: validFields,
		State:  []DecisionStatePart{DecisionFilePart{MediaType: "application/zip", Data: []byte{1}}},
	})
	if e, ok := err.(UnsupportedFunctionalityError); !ok || e.Functionality != "Extraction file media type: application/zip" {
		t.Fatalf("unsupported media type error = %#v", err)
	}
	if f.calls != 0 {
		t.Fatalf("fetch called during validation checks: %d", f.calls)
	}

	// Boundary decimals 0 and 6 are valid.
	stub := &extractionStubResponsesModel{
		result: &ResponsesGenerateResult{
			Content:      []Content{TextContent{Text: `{"f0":1,"f1":2}`}},
			FinishReason: FinishReason{Unified: "stop"},
		},
	}
	mBound := &openaiExtractionModel{modelID: "m", model: stub}
	_, err = mBound.DoExtract(context.Background(), ExtractionCallOptions{
		Fields: map[string]ExtractionField{
			"min": {Type: "number", Decimals: extractionIntPtr(0)},
			"max": {Type: "number", Decimals: extractionIntPtr(6)},
		},
	})
	if err != nil {
		t.Fatalf("boundary decimals 0 and 6 should be accepted, got %v", err)
	}
}
