package openrouter

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"time"
)

// DecisionQuestionType identifies a decision question type supported by the
// OpenRouter Decisions API.
type DecisionQuestionType string

const (
	DecisionQuestionChoice  DecisionQuestionType = "choice"
	DecisionQuestionScore   DecisionQuestionType = "score"
	DecisionQuestionBox     DecisionQuestionType = "box"
	DecisionQuestionBoolean DecisionQuestionType = "boolean"
)

// DecisionInput is content for decision instructions or criteria:
// either a string, a JSON object (map[string]any / struct), or a JSON array.
type DecisionInput struct {
	value any
}

// StringDecisionInput wraps a string instruction or criterion description.
func StringDecisionInput(s string) DecisionInput { return DecisionInput{value: s} }

// JSONDecisionInput wraps an arbitrary JSON-serializable object, array, or value.
func JSONDecisionInput(v any) DecisionInput { return DecisionInput{value: v} }

// Value returns the underlying value wrapped by this DecisionInput.
func (i DecisionInput) Value() any { return i.value }

func (i DecisionInput) isSet() bool { return i.value != nil }

func (i DecisionInput) MarshalJSON() ([]byte, error) {
	if i.value == nil {
		return []byte("null"), nil
	}
	return json.Marshal(i.value)
}

func (i *DecisionInput) UnmarshalJSON(b []byte) error {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	i.value = v
	return nil
}

// DecisionQuestion is one of DecisionChoiceQuestion, DecisionScoreQuestion,
// DecisionBoxQuestion, or DecisionBooleanQuestion (values or pointers).
type DecisionQuestion interface {
	decisionQuestion()
}

// DecisionChoiceQuestion picks one named option. Criteria maps option names to
// optional descriptions (nil means no description).
type DecisionChoiceQuestion struct {
	Instructions *DecisionInput
	Criteria     map[string]*DecisionInput
}

func (DecisionChoiceQuestion) decisionQuestion() {}

// DecisionScoreQuestion rates state on ordered levels described by Criteria.
// Every entry in Criteria must be non-nil.
type DecisionScoreQuestion struct {
	Instructions *DecisionInput
	Criteria     []*DecisionInput
}

func (DecisionScoreQuestion) decisionQuestion() {}

// DecisionBoxQuestion locates a bounding box in image state.
// Instructions is required by the OpenRouter Decisions API.
type DecisionBoxQuestion struct {
	Instructions *DecisionInput
}

func (DecisionBoxQuestion) decisionQuestion() {}

// DecisionBooleanCriteria describes the true and false outcomes of a boolean question.
type DecisionBooleanCriteria struct {
	True  *DecisionInput
	False *DecisionInput
}

// DecisionBooleanQuestion asks a yes/no question, answered with P(true).
// Sent to the OpenRouter Decisions API with wire type "noul".
type DecisionBooleanQuestion struct {
	Instructions *DecisionInput
	Criteria     *DecisionBooleanCriteria
}

func (DecisionBooleanQuestion) decisionQuestion() {}

// DecisionStatePart is one ordered part of the shared decision state:
// DecisionTextPart, DecisionJSONPart, or DecisionFilePart (values or pointers).
type DecisionStatePart interface {
	decisionStatePart()
}

// DecisionTextPart is a text state part.
type DecisionTextPart struct {
	Text string
}

func (DecisionTextPart) decisionStatePart() {}

// DecisionJSONPart is an arbitrary JSON-serializable state value.
type DecisionJSONPart struct {
	Value any
}

func (DecisionJSONPart) decisionStatePart() {}

// DecisionFilePart is an image file state part for the Decisions API.
// MediaType must start with "image/" (with a subtype, e.g. "image/png").
// Data may be raw bytes ([]byte), a base64 string, a data: URL, an http(s) URL,
// or a *url.URL. URL is an optional alternative to passing a URL in Data.
type DecisionFilePart struct {
	Filename  string
	MediaType string
	Data      any
	URL       string
}

func (DecisionFilePart) decisionStatePart() {}

// DecisionAnswerType identifies the type of a returned decision answer.
type DecisionAnswerType string

const (
	DecisionAnswerChoice  DecisionAnswerType = "choice"
	DecisionAnswerScore   DecisionAnswerType = "score"
	DecisionAnswerBox     DecisionAnswerType = "box"
	DecisionAnswerBoolean DecisionAnswerType = "boolean"
	DecisionAnswerRefusal DecisionAnswerType = "refusal"
)

// DecisionBox holds normalized bounding box edges in [0, 1] measured from
// the image's top-left corner.
type DecisionBox struct {
	Top    float64 `json:"top"`
	Bottom float64 `json:"bottom"`
	Left   float64 `json:"left"`
	Right  float64 `json:"right"`
}

// DecisionAnswer holds one answer. Exactly the fields for Type are populated:
// choice -> Choice + Probabilities; score -> Score + Probabilities;
// box -> Box; boolean -> Probability; refusal -> no other fields.
type DecisionAnswer struct {
	Type          DecisionAnswerType
	Choice        string
	Score         float64
	Box           *DecisionBox
	Probability   float64
	Probabilities map[string]float64
}

// DecisionTraceOptions configures tracing metadata forwarded to broadcast destinations.
type DecisionTraceOptions struct {
	TraceID        string
	TraceName      string
	SpanName       string
	GenerationName string
	ParentSpanID   string
	Extra          map[string]any
}

func (t DecisionTraceOptions) MarshalJSON() ([]byte, error) {
	out := make(map[string]any, len(t.Extra)+5)
	maps.Copy(out, t.Extra)
	if t.TraceID != "" {
		out["trace_id"] = t.TraceID
	}
	if t.TraceName != "" {
		out["trace_name"] = t.TraceName
	}
	if t.SpanName != "" {
		out["span_name"] = t.SpanName
	}
	if t.GenerationName != "" {
		out["generation_name"] = t.GenerationName
	}
	if t.ParentSpanID != "" {
		out["parent_span_id"] = t.ParentSpanID
	}
	return json.Marshal(out)
}

// DecisionOptions configures an OpenRouter Decisions API model instance.
type DecisionOptions struct {
	User      string
	Provider  *DecisionProviderRouting
	SessionID string
	Trace     *DecisionTraceOptions
	ExtraBody map[string]any
}

// EvaluationOptions is a deprecated alias for DecisionOptions.
type EvaluationOptions = DecisionOptions

// DecisionCallOptions configures one DoDecide / DoEvaluate call.
type DecisionCallOptions struct {
	State []DecisionStatePart
	// RawState optionally supplies a raw state value (string, object, or array)
	// when State is empty, mirroring upstream compatibility with raw state inputs.
	RawState        any
	Questions       map[string]DecisionQuestion
	MaxOutputTokens *int
	Reasoning       ReasoningEffort
	Headers         http.Header
	ProviderOptions ProviderOptions
}

// DecisionUsage carries token counts reported by the Decisions API.
type DecisionUsage struct {
	InputTokens  *int64
	OutputTokens *int64
}

// DecisionRounding declares the Decisions API output rounding (2 decimals).
type DecisionRounding struct {
	ProbabilityDecimals int
	ScoreDecimals       int
}

// DecisionResult is the outcome of a DoDecide or DoEvaluate call.
type DecisionResult struct {
	Answers          map[string]DecisionAnswer
	Rounding         DecisionRounding
	Usage            *DecisionUsage
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Request          RequestMetadata
	Response         ResponseMetadata
}

// DecisionModel answers structured questions against shared state via the
// OpenRouter Decisions API.
type DecisionModel interface {
	ModelID() string
	// Provider returns "openrouter", matching upstream OpenRouterEvaluationModel.
	Provider() string
	SupportedQuestionTypes() []DecisionQuestionType
	DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error)
	// DoEvaluate is a deprecated alias for DoDecide.
	DoEvaluate(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error)
}

// EvaluationModel is a deprecated alias for DecisionModel.
type EvaluationModel = DecisionModel

var decisionsRounding = DecisionRounding{
	ProbabilityDecimals: 2,
	ScoreDecimals:       2,
}

type decisionModel struct {
	provider *openRouterProvider
	modelID  string
	options  DecisionOptions
}

func newDecisionModel(p *openRouterProvider, modelID string, opt DecisionOptions) DecisionModel {
	opt.ExtraBody = cloneMap(opt.ExtraBody)
	return &decisionModel{
		provider: p,
		modelID:  modelID,
		options:  opt,
	}
}

func (m *decisionModel) ModelID() string  { return m.modelID }
func (m *decisionModel) Provider() string { return "openrouter" }

func (m *decisionModel) SupportedQuestionTypes() []DecisionQuestionType {
	return []DecisionQuestionType{
		DecisionQuestionChoice,
		DecisionQuestionScore,
		DecisionQuestionBox,
		DecisionQuestionBoolean,
	}
}

func (m *decisionModel) DoEvaluate(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error) {
	return m.DoDecide(ctx, opts)
}

func (m *decisionModel) DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error) {
	if m.provider == nil || m.provider.decisionsBaseURL == "" {
		baseURL := ""
		if m.provider != nil {
			baseURL = m.provider.baseURL
		}
		return nil, InvalidArgumentError{
			Message: fmt.Sprintf(`Cannot derive the Decisions API URL from baseURL %q because it does not end in "/v1". Set DecisionsBaseURL in CreateOpenRouter() to use DecisionModel().`, baseURL),
		}
	}
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}

	state, err := toDecisionsState(opts.State, opts.RawState)
	if err != nil {
		return nil, err
	}

	warnings := decisionWarnings(opts)

	questions, err := toDecisionsQuestions(opts.Questions)
	if err != nil {
		return nil, err
	}

	if err := validateDecisionProviderOptions(opts.ProviderOptions); err != nil {
		return nil, err
	}

	body := map[string]any{}
	mergeBody(body, m.provider.extraBody)
	mergeBody(body, m.options.ExtraBody)
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	if m.options.SessionID != "" {
		body["session_id"] = m.options.SessionID
	}
	if m.options.Trace != nil {
		body["trace"] = m.options.Trace
	}
	mergeOpenRouterOptionsExcluding(body, opts.ProviderOptions, "provider", "model", "state", "questions")
	applyMergedProviderRouting(
		body,
		[]any{
			mapValue(m.provider.extraBody, "provider"),
			mapValue(m.options.ExtraBody, "provider"),
			m.options.Provider,
		},
		opts.ProviderOptions,
	)

	// model, state, and questions are owned by the call and cannot be overridden.
	body["model"] = m.modelID
	body["state"] = state
	body["questions"] = questions

	reqBody, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	var resp apiDecisionsResponse
	raw, respHeaders, err := m.provider.doJSONURLAttempts(ctx, http.MethodPost, m.provider.decisionsBaseURL+"/decisions", reqBody, opts.Headers, &resp, m.provider.retry.MaxRetries)
	if err != nil {
		return nil, err
	}

	return parseDecisionsResponse(resp, raw, respHeaders, reqBody, warnings)
}

func decisionWarnings(opts DecisionCallOptions) []Warning {
	warnings := []Warning{}
	if opts.MaxOutputTokens != nil {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: "maxOutputTokens: The OpenRouter Decisions API has no output token limit.",
		})
	}
	if opts.Reasoning != "" && opts.Reasoning != ReasoningEffortProviderDefault {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Message: "reasoning: The OpenRouter Decisions API has no reasoning setting.",
		})
	}
	return warnings
}

func validateDecisionProviderOptions(opts ProviderOptions) error {
	or := opts.OpenRouter()
	if or == nil {
		return nil
	}
	if v, ok := or["user"]; ok {
		if _, ok := v.(string); !ok {
			return InvalidArgumentError{Message: "providerOptions.openrouter.user must be a string"}
		}
	}
	if v, ok := or["session_id"]; ok {
		if _, ok := v.(string); !ok {
			return InvalidArgumentError{Message: "providerOptions.openrouter.session_id must be a string"}
		}
	}
	if v, ok := or["provider"]; ok && !isNullRuntimeValue(v) {
		if _, ok := routingObject(v); !ok {
			return InvalidArgumentError{Message: "providerOptions.openrouter.provider must be a JSON object"}
		}
	}
	if v, ok := or["trace"]; ok {
		if _, ok := routingObject(v); !ok {
			return InvalidArgumentError{Message: "providerOptions.openrouter.trace must be a JSON object"}
		}
	}
	return nil
}

func toDecisionsState(parts []DecisionStatePart, rawState any) (any, error) {
	if len(parts) > 0 {
		return convertDecisionStateParts(parts)
	}
	if rawState != nil {
		return convertRawDecisionsState(rawState)
	}
	return []any{}, nil
}

func convertDecisionStateParts(parts []DecisionStatePart) (any, error) {
	values := make([]any, 0, len(parts))
	onlyIsFile := false
	for i, part := range parts {
		if part == nil {
			return nil, InvalidArgumentError{Message: fmt.Sprintf("state[%d] must not be nil", i)}
		}
		switch p := part.(type) {
		case DecisionTextPart:
			values = append(values, p.Text)
		case *DecisionTextPart:
			if p == nil {
				return nil, InvalidArgumentError{Message: fmt.Sprintf("state[%d] must not be nil", i)}
			}
			values = append(values, p.Text)
		case DecisionJSONPart:
			values = append(values, p.Value)
		case *DecisionJSONPart:
			if p == nil {
				return nil, InvalidArgumentError{Message: fmt.Sprintf("state[%d] must not be nil", i)}
			}
			values = append(values, p.Value)
		case DecisionFilePart:
			entry, err := decisionFileToImageURLEntry(p)
			if err != nil {
				return nil, err
			}
			values = append(values, entry)
			if i == 0 {
				onlyIsFile = true
			}
		case *DecisionFilePart:
			if p == nil {
				return nil, InvalidArgumentError{Message: fmt.Sprintf("state[%d] must not be nil", i)}
			}
			entry, err := decisionFileToImageURLEntry(*p)
			if err != nil {
				return nil, err
			}
			values = append(values, entry)
			if i == 0 {
				onlyIsFile = true
			}
		default:
			return nil, InvalidArgumentError{Message: fmt.Sprintf("state[%d] has unsupported part type %T", i, part)}
		}
	}

	if len(parts) == 1 && !onlyIsFile && isUnwrappableDecisionStateValue(values[0]) {
		return values[0], nil
	}
	return values, nil
}

func convertRawDecisionsState(raw any) (any, error) {
	if parts, ok := raw.([]DecisionStatePart); ok {
		if len(parts) == 0 {
			return []any{}, nil
		}
		return convertDecisionStateParts(parts)
	}

	rawItems, ok := rawStateSlice(raw)
	if !ok || len(rawItems) == 0 {
		return raw, nil
	}

	parts := make([]DecisionStatePart, 0, len(rawItems))
	for _, item := range rawItems {
		part, isPart := parseRawStatePart(item)
		if !isPart {
			return raw, nil
		}
		parts = append(parts, part)
	}
	return convertDecisionStateParts(parts)
}

func rawStateSlice(v any) ([]any, bool) {
	switch s := v.(type) {
	case []any:
		return s, true
	case []map[string]any:
		out := make([]any, len(s))
		for i := range s {
			out[i] = s[i]
		}
		return out, true
	}
	rv := reflect.ValueOf(v)
	if !rv.IsValid() || (rv.Kind() != reflect.Slice && rv.Kind() != reflect.Array) {
		return nil, false
	}
	if rv.Kind() == reflect.Slice && rv.Type().Elem().Kind() == reflect.Uint8 {
		return nil, false
	}
	out := make([]any, rv.Len())
	for i := range rv.Len() {
		out[i] = rv.Index(i).Interface()
	}
	return out, true
}

func parseRawStatePart(item any) (DecisionStatePart, bool) {
	if p, ok := item.(DecisionStatePart); ok && p != nil {
		return p, true
	}
	m, ok := item.(map[string]any)
	if !ok || m == nil {
		return nil, false
	}
	typ, ok := m["type"].(string)
	if !ok {
		return nil, false
	}
	switch typ {
	case "text":
		text, ok := m["text"].(string)
		if !ok {
			return nil, false
		}
		return DecisionTextPart{Text: text}, true
	case "json":
		val, exists := m["value"]
		if !exists {
			return nil, false
		}
		return DecisionJSONPart{Value: val}, true
	case "file":
		mediaType, ok := m["mediaType"].(string)
		if !ok {
			return nil, false
		}
		data, exists := m["data"]
		if !exists {
			return nil, false
		}
		filename, _ := m["filename"].(string)
		return DecisionFilePart{
			Filename:  filename,
			MediaType: mediaType,
			Data:      data,
		}, true
	default:
		return nil, false
	}
}

// isUnwrappableDecisionStateValue matches upstream's condition:
// typeof only === 'string' || (typeof only === 'object' && only !== null)
// where JS objects include JSON objects and JSON arrays, but exclude null,
// numbers, and booleans.
func isUnwrappableDecisionStateValue(v any) bool {
	if v == nil {
		return false
	}
	switch v.(type) {
	case string:
		return true
	case bool,
		int, int8, int16, int32, int64,
		uint, uint8, uint16, uint32, uint64, uintptr,
		float32, float64:
		return false
	}
	b, err := json.Marshal(v)
	if err != nil {
		return false
	}
	trimmed := bytes.TrimSpace(b)
	if len(trimmed) == 0 {
		return false
	}
	return trimmed[0] == '"' || trimmed[0] == '{' || trimmed[0] == '['
}

func decisionFileToImageURLEntry(part DecisionFilePart) (map[string]any, error) {
	if !strings.HasPrefix(part.MediaType, "image/") || part.MediaType == "image/" {
		return nil, UnsupportedFunctionalityError{
			Message: fmt.Sprintf("%s files in decision state", part.MediaType),
		}
	}
	fileURL, err := resolveDecisionFileURL(part)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]any{
			"url": fileURL,
		},
	}, nil
}

func resolveDecisionFileURL(part DecisionFilePart) (string, error) {
	if part.Data == nil && part.URL != "" {
		if strings.HasPrefix(part.URL, "data:") || isHTTPOrHTTPSURL(part.URL) {
			return part.URL, nil
		}
		return "", InvalidArgumentError{Message: "Only http(s) and data: file URLs are supported by OpenRouter"}
	}
	return buildDecisionFileDataURL(part.Data, part.MediaType)
}

func buildDecisionFileDataURL(data any, mediaType string) (string, error) {
	switch v := data.(type) {
	case nil:
		return "", InvalidArgumentError{Message: "decision file part requires Data or URL"}
	case []byte:
		return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(v), nil
	case string:
		if strings.HasPrefix(v, "data:") || isHTTPOrHTTPSURL(v) {
			return v, nil
		}
		return "data:" + mediaType + ";base64," + v, nil
	case *url.URL:
		if v == nil {
			return "", InvalidArgumentError{Message: "decision file URL must not be nil"}
		}
		s := v.String()
		if strings.HasPrefix(s, "data:") || isHTTPOrHTTPSURL(s) {
			return s, nil
		}
		return "", InvalidArgumentError{Message: "Only http(s) and data: file URLs are supported by OpenRouter"}
	case map[string]any:
		return buildDecisionSharedFileDataURL(v, mediaType)
	default:
		return "", InvalidArgumentError{Message: fmt.Sprintf("unsupported decision file data type %T", data)}
	}
}

// buildDecisionSharedFileDataURL supports AI SDK v4 SharedV4FileData objects:
// {type: "data", data: ...}, {type: "url", url: ...}, {type: "text", text: ...},
// {type: "reference", ...}.
func buildDecisionSharedFileDataURL(m map[string]any, mediaType string) (string, error) {
	typ, _ := m["type"].(string)
	switch typ {
	case "data":
		return buildDecisionFileDataURL(m["data"], mediaType)
	case "url":
		switch u := m["url"].(type) {
		case string:
			if strings.HasPrefix(u, "data:") || isHTTPOrHTTPSURL(u) {
				return u, nil
			}
			return "", InvalidArgumentError{Message: "Only http(s) and data: file URLs are supported by OpenRouter"}
		case *url.URL:
			return buildDecisionFileDataURL(u, mediaType)
		default:
			return "", InvalidArgumentError{Message: "decision file url data must be a string or *url.URL"}
		}
	case "text":
		text, ok := m["text"].(string)
		if !ok {
			return "", InvalidArgumentError{Message: "decision file text data must be a string"}
		}
		return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString([]byte(text)), nil
	case "reference":
		return "", UnsupportedFunctionalityError{Message: "Provider file references are not supported by OpenRouter"}
	default:
		return "", InvalidArgumentError{Message: fmt.Sprintf("unsupported decision file data object type %q", typ)}
	}
}

func isHTTPOrHTTPSURL(s string) bool {
	u, err := url.Parse(s)
	if err != nil {
		return false
	}
	return (u.Scheme == "http" || u.Scheme == "https") && u.Host != ""
}

func toDecisionsQuestions(questions map[string]DecisionQuestion) (map[string]any, error) {
	out := make(map[string]any, len(questions))
	for id, q := range questions {
		converted, err := toDecisionsQuestion(id, q)
		if err != nil {
			return nil, err
		}
		out[id] = converted
	}
	return out, nil
}

func toDecisionsQuestion(id string, question DecisionQuestion) (map[string]any, error) {
	if question == nil {
		return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q must not be nil.", id)}
	}

	switch q := question.(type) {
	case DecisionChoiceQuestion:
		return buildChoiceQuestion(q), nil
	case *DecisionChoiceQuestion:
		if q == nil {
			return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q must not be nil.", id)}
		}
		return buildChoiceQuestion(*q), nil

	case DecisionScoreQuestion:
		return buildScoreQuestion(id, q)
	case *DecisionScoreQuestion:
		if q == nil {
			return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q must not be nil.", id)}
		}
		return buildScoreQuestion(id, *q)

	case DecisionBoxQuestion:
		return buildBoxQuestion(id, q)
	case *DecisionBoxQuestion:
		if q == nil {
			return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q must not be nil.", id)}
		}
		return buildBoxQuestion(id, *q)

	case DecisionBooleanQuestion:
		return buildBooleanQuestion(q), nil
	case *DecisionBooleanQuestion:
		if q == nil {
			return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q must not be nil.", id)}
		}
		return buildBooleanQuestion(*q), nil

	default:
		return nil, InvalidArgumentError{Message: fmt.Sprintf("Question %q has unsupported type %T.", id, question)}
	}
}

func buildChoiceQuestion(q DecisionChoiceQuestion) map[string]any {
	criteria := make(map[string]any, len(q.Criteria))
	for k, v := range q.Criteria {
		if v == nil || !v.isSet() {
			criteria[k] = nil
		} else {
			criteria[k] = v
		}
	}
	out := map[string]any{
		"type":     "choice",
		"criteria": criteria,
	}
	if q.Instructions != nil && q.Instructions.isSet() {
		out["instructions"] = q.Instructions
	}
	return out
}

func buildScoreQuestion(id string, q DecisionScoreQuestion) (map[string]any, error) {
	criteria := make([]any, len(q.Criteria))
	for i, c := range q.Criteria {
		if c == nil || !c.isSet() {
			return nil, InvalidArgumentError{
				Message: fmt.Sprintf("Question %q: the OpenRouter Decisions API requires a description for every score criterion (questions.%s.criteria[%d]).", id, id, i),
			}
		}
		criteria[i] = c
	}
	out := map[string]any{
		"type":     "score",
		"criteria": criteria,
	}
	if q.Instructions != nil && q.Instructions.isSet() {
		out["instructions"] = q.Instructions
	}
	return out, nil
}

func buildBoxQuestion(id string, q DecisionBoxQuestion) (map[string]any, error) {
	if q.Instructions == nil || !q.Instructions.isSet() {
		return nil, InvalidArgumentError{
			Message: fmt.Sprintf("Question %q: the OpenRouter Decisions API requires instructions for box questions (questions.%s.instructions).", id, id),
		}
	}
	return map[string]any{
		"type":         "box",
		"instructions": q.Instructions,
	}, nil
}

func buildBooleanQuestion(q DecisionBooleanQuestion) map[string]any {
	out := map[string]any{
		"type": "noul",
	}
	if q.Instructions != nil && q.Instructions.isSet() {
		out["instructions"] = q.Instructions
	}
	if q.Criteria != nil {
		criteria := map[string]any{}
		if q.Criteria.True != nil && q.Criteria.True.isSet() {
			criteria["true"] = q.Criteria.True
		}
		if q.Criteria.False != nil && q.Criteria.False.isSet() {
			criteria["false"] = q.Criteria.False
		}
		if len(criteria) > 0 {
			out["criteria"] = criteria
		}
	}
	return out
}

type apiDecisionsResponse struct {
	ID          string                     `json:"id"`
	Model       string                     `json:"model"`
	Provider    *string                    `json:"provider"`
	Answers     map[string]json.RawMessage `json:"answers"`
	Annotations []any                      `json:"annotations"`
	Usage       *apiDecisionsUsage         `json:"usage"`
}

type apiDecisionsUsage struct {
	InputTokens        *int64                         `json:"input_tokens"`
	OutputTokens       *int64                         `json:"output_tokens"`
	Cost               *float64                       `json:"cost"`
	CostDetails        *apiDecisionsCostDetails       `json:"cost_details"`
	InputTokensDetails *apiDecisionsInputTokenDetails `json:"input_tokens_details"`
	IsByok             *bool                          `json:"is_byok"`
}

type apiDecisionsCostDetails struct {
	UpstreamInferenceCost            *float64 `json:"upstream_inference_cost"`
	UpstreamInferencePromptCost      *float64 `json:"upstream_inference_prompt_cost"`
	UpstreamInferenceCompletionsCost *float64 `json:"upstream_inference_completions_cost"`
	ServerToolCost                   *float64 `json:"server_tool_cost"`
}

type apiDecisionsInputTokenDetails struct {
	CachedTokens *int64 `json:"cached_tokens"`
}

type apiDecisionAnswer struct {
	Type          string              `json:"type"`
	Noul          *float64            `json:"noul"`
	Choice        *string             `json:"choice"`
	Score         *float64            `json:"score"`
	Box           *apiDecisionBox     `json:"box"`
	Probabilities map[string]*float64 `json:"probabilities"`
	Legend        map[string]any      `json:"legend"`
	Confidence    *float64            `json:"confidence"`
}

type apiDecisionBox struct {
	Top    *float64 `json:"top"`
	Bottom *float64 `json:"bottom"`
	Left   *float64 `json:"left"`
	Right  *float64 `json:"right"`
}

func parseDecisionsResponse(
	resp apiDecisionsResponse,
	raw []byte,
	headers http.Header,
	reqBody []byte,
	warnings []Warning,
) (*DecisionResult, error) {
	if resp.Answers == nil {
		return nil, InvalidResponseDataError{Message: "decisions response missing required answers object"}
	}

	answers := make(map[string]DecisionAnswer, len(resp.Answers))
	answerMetadata := make(map[string]any, len(resp.Answers))
	for id, rawAnswer := range resp.Answers {
		var wire apiDecisionAnswer
		if err := json.Unmarshal(rawAnswer, &wire); err != nil {
			return nil, InvalidResponseDataError{Message: fmt.Sprintf("invalid answer %q: %v", id, err)}
		}
		ans, md, err := toDecisionAnswer(id, wire)
		if err != nil {
			return nil, err
		}
		answers[id] = ans
		answerMetadata[id] = md
	}

	var usage *DecisionUsage
	if resp.Usage != nil {
		usage = &DecisionUsage{
			InputTokens:  resp.Usage.InputTokens,
			OutputTokens: resp.Usage.OutputTokens,
		}
	}

	orMeta := map[string]any{
		"answers": answerMetadata,
	}
	if resp.Provider != nil {
		orMeta["provider"] = *resp.Provider
	}
	if len(resp.Annotations) > 0 {
		orMeta["annotations"] = resp.Annotations
	}
	if usageMeta := toDecisionUsageMetadata(resp.Usage); usageMeta != nil {
		orMeta["usage"] = usageMeta
	}

	return &DecisionResult{
		Answers:          answers,
		Rounding:         decisionsRounding,
		Usage:            usage,
		Warnings:         warnings,
		ProviderMetadata: ProviderMetadata{"openrouter": orMeta},
		Request:          RequestMetadata{Body: reqBody},
		Response: ResponseMetadata{
			ID:        resp.ID,
			ModelID:   resp.Model,
			Headers:   headers,
			RawBody:   raw,
			Timestamp: time.Now(),
		},
	}, nil
}

func toDecisionAnswer(id string, wire apiDecisionAnswer) (DecisionAnswer, map[string]any, error) {
	switch wire.Type {
	case "noul":
		if wire.Noul == nil {
			return DecisionAnswer{}, nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q (noul) missing numeric noul field", id)}
		}
		md := map[string]any{}
		if wire.Confidence != nil {
			md["confidence"] = *wire.Confidence
		}
		return DecisionAnswer{
			Type:        DecisionAnswerBoolean,
			Probability: *wire.Noul,
		}, md, nil

	case "choice":
		if wire.Choice == nil {
			return DecisionAnswer{}, nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q (choice) missing choice field", id)}
		}
		probs, err := parseDecisionProbabilities(id, wire.Probabilities)
		if err != nil {
			return DecisionAnswer{}, nil, err
		}
		md := map[string]any{}
		if wire.Confidence != nil {
			md["confidence"] = *wire.Confidence
		}
		return DecisionAnswer{
			Type:          DecisionAnswerChoice,
			Choice:        *wire.Choice,
			Probabilities: probs,
		}, md, nil

	case "score":
		if wire.Score == nil {
			return DecisionAnswer{}, nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q (score) missing score field", id)}
		}
		probs, err := parseDecisionProbabilities(id, wire.Probabilities)
		if err != nil {
			return DecisionAnswer{}, nil, err
		}
		if err := validateDecisionLegend(id, wire.Legend); err != nil {
			return DecisionAnswer{}, nil, err
		}
		md := map[string]any{}
		if wire.Confidence != nil {
			md["confidence"] = *wire.Confidence
		}
		if wire.Legend != nil {
			md["legend"] = wire.Legend
		}
		return DecisionAnswer{
			Type:          DecisionAnswerScore,
			Score:         *wire.Score,
			Probabilities: probs,
		}, md, nil

	case "box":
		if wire.Box == nil || wire.Box.Top == nil || wire.Box.Bottom == nil || wire.Box.Left == nil || wire.Box.Right == nil {
			return DecisionAnswer{}, nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q (box) missing required box coordinates", id)}
		}
		md := map[string]any{}
		if wire.Confidence != nil {
			md["confidence"] = *wire.Confidence
		}
		return DecisionAnswer{
			Type: DecisionAnswerBox,
			Box: &DecisionBox{
				Top:    *wire.Box.Top,
				Bottom: *wire.Box.Bottom,
				Left:   *wire.Box.Left,
				Right:  *wire.Box.Right,
			},
		}, md, nil

	case "refusal":
		return DecisionAnswer{Type: DecisionAnswerRefusal}, map[string]any{}, nil

	default:
		return DecisionAnswer{}, nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q has unsupported type %q", id, wire.Type)}
	}
}

func parseDecisionProbabilities(id string, raw map[string]*float64) (map[string]float64, error) {
	if raw == nil {
		return nil, nil
	}
	out := make(map[string]float64, len(raw))
	for k, v := range raw {
		if v == nil {
			return nil, InvalidResponseDataError{Message: fmt.Sprintf("answer %q probability %q must be a number", id, k)}
		}
		out[k] = *v
	}
	return out, nil
}

func validateDecisionLegend(id string, legend map[string]any) error {
	for k, v := range legend {
		switch v.(type) {
		case string, map[string]any, []any:
			// valid OpenRouterDecisionsTextSchema values
		default:
			return InvalidResponseDataError{Message: fmt.Sprintf("answer %q legend[%q] must be a string, object, or array", id, k)}
		}
	}
	return nil
}

func toDecisionUsageMetadata(usage *apiDecisionsUsage) map[string]any {
	if usage == nil {
		return nil
	}
	costDetails := map[string]any{}
	if d := usage.CostDetails; d != nil {
		if d.UpstreamInferenceCost != nil {
			costDetails["upstreamInferenceCost"] = *d.UpstreamInferenceCost
		}
		if d.UpstreamInferencePromptCost != nil {
			costDetails["upstreamInferencePromptCost"] = *d.UpstreamInferencePromptCost
		}
		if d.UpstreamInferenceCompletionsCost != nil {
			costDetails["upstreamInferenceCompletionsCost"] = *d.UpstreamInferenceCompletionsCost
		}
		if d.ServerToolCost != nil {
			costDetails["serverToolCost"] = *d.ServerToolCost
		}
	}

	md := map[string]any{}
	if usage.Cost != nil {
		md["cost"] = *usage.Cost
	}
	if len(costDetails) > 0 {
		md["costDetails"] = costDetails
	}
	if usage.InputTokensDetails != nil && usage.InputTokensDetails.CachedTokens != nil {
		md["inputTokensDetails"] = map[string]any{
			"cachedTokens": *usage.InputTokensDetails.CachedTokens,
		}
	}
	if usage.IsByok != nil {
		md["isByok"] = *usage.IsByok
	}
	if len(md) == 0 {
		return nil
	}
	return md
}
