package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// DecisionQuestionType identifies a decision question type.
type DecisionQuestionType string

const (
	DecisionQuestionChoice  DecisionQuestionType = "choice"
	DecisionQuestionScore   DecisionQuestionType = "score"
	DecisionQuestionBoolean DecisionQuestionType = "boolean"
)

// DecisionInput is content for decision instructions or criteria:
// either a string, an object (map[string]any), or a JSON array ([]any).
type DecisionInput struct {
	value any
}

// StringDecisionInput wraps a string instruction/description.
func StringDecisionInput(s string) DecisionInput { return DecisionInput{value: s} }

// JSONDecisionInput wraps an arbitrary JSON-serializable object or array.
func JSONDecisionInput(v any) DecisionInput { return DecisionInput{value: v} }

func (i DecisionInput) isSet() bool { return i.value != nil }

// toDecisionText renders an input as string content for the Decisions API.
func (i DecisionInput) toText() (string, error) {
	if s, ok := i.value.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(i.value)
	return string(b), err
}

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
// or DecisionBooleanQuestion (values or pointers).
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
type DecisionScoreQuestion struct {
	Instructions *DecisionInput
	Criteria     []*DecisionInput
}

func (DecisionScoreQuestion) decisionQuestion() {}

// DecisionBooleanCriteria describes the true and false outcomes.
type DecisionBooleanCriteria struct {
	True  *DecisionInput
	False *DecisionInput
}

// DecisionBooleanQuestion asks a yes/no question, answered with P(true).
type DecisionBooleanQuestion struct {
	Instructions *DecisionInput
	Criteria     *DecisionBooleanCriteria
}

func (DecisionBooleanQuestion) decisionQuestion() {}

// DecisionStatePart is one ordered part of the shared decision/extraction state:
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

// DecisionFilePart is an inline file (image for decisions; image or PDF for
// extraction). MediaType is e.g. "image/png". Detail optionally sets image
// detail ("low"|"high"|"auto") for image parts (providerOptions.openai.imageDetail).
type DecisionFilePart struct {
	Filename  string
	MediaType string
	Data      []byte
	Detail    string
}

func (DecisionFilePart) decisionStatePart() {}

// DecisionAnswerType identifies the type of a returned answer.
type DecisionAnswerType string

const (
	DecisionAnswerChoice  DecisionAnswerType = "choice"
	DecisionAnswerScore   DecisionAnswerType = "score"
	DecisionAnswerBoolean DecisionAnswerType = "boolean"
	DecisionAnswerRefusal DecisionAnswerType = "refusal"
)

// DecisionAnswer holds one answer. Exactly the fields for Type are populated:
// choice -> Choice + Probabilities; score -> Score + Probabilities;
// boolean -> Probability; refusal -> no other fields.
type DecisionAnswer struct {
	Type          DecisionAnswerType
	Choice        string
	Score         float64
	Probability   float64
	Probabilities map[string]float64
}

// DecisionCallOptions configures one Decide call.
type DecisionCallOptions struct {
	State           []DecisionStatePart
	Questions       map[string]DecisionQuestion
	MaxOutputTokens *int
	Reasoning       *string
	Headers         http.Header
	ProviderOptions ProviderOptions
}

// DecisionUsage carries token counts reported by the Decisions API.
type DecisionUsage struct {
	InputTokens  *int64
	OutputTokens *int64
}

// DecisionRounding declares the Decisions API display rounding (2 decimals).
type DecisionRounding struct {
	ProbabilityDecimals int
	ScoreDecimals       int
}

// DecisionResult is the outcome of a Decide call.
type DecisionResult struct {
	Answers          map[string]DecisionAnswer
	Usage            *DecisionUsage
	Rounding         DecisionRounding
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Response         ResponseMetadata
}

// DecisionModel answers structured questions against shared state.
type DecisionModel interface {
	ModelID() string
	// Provider returns "openai.decision".
	Provider() string
	SupportedQuestionTypes() []DecisionQuestionType
	DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error)
	// DoEvaluate is a deprecated alias for DoDecide.
	DoEvaluate(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error)
}

const (
	decisionInputJSONMaxDepth  = 32
	decisionInputJSONMaxValues = 10_000
	decisionInputJSONMaxBytes  = 256 * 1024
	decisionSafetyIDMaxLength  = 128
)

var decisionSupportedProviderOptions = map[string]bool{
	"safetyIdentifier": true,
	"promptCacheKey":   true,
}

type decisionModel struct {
	p       *openaiProvider
	modelID string
}

var _ DecisionModel = (*decisionModel)(nil)

func newDecisionModel(p *openaiProvider, modelID string) DecisionModel {
	return &decisionModel{p: p, modelID: modelID}
}

func (m *decisionModel) ModelID() string  { return m.modelID }
func (m *decisionModel) Provider() string { return "openai.decision" }
func (m *decisionModel) SupportedQuestionTypes() []DecisionQuestionType {
	return []DecisionQuestionType{DecisionQuestionChoice, DecisionQuestionScore, DecisionQuestionBoolean}
}

// DoEvaluate is a deprecated alias for DoDecide.
func (m *decisionModel) DoEvaluate(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error) {
	return m.DoDecide(ctx, opts)
}

func (m *decisionModel) DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error) {
	if m.p.err != nil {
		return nil, m.p.err
	}

	po := opts.ProviderOptions["openai"]
	safetyID, err := decisionStringProviderOption(po, "safetyIdentifier")
	if err != nil {
		return nil, err
	}
	if safetyID != nil && utf8.RuneCountInString(*safetyID) > decisionSafetyIDMaxLength {
		return nil, InvalidPromptError{Message: "providerOptions.openai.safetyIdentifier must be at most 128 characters."}
	}
	cacheKey, err := decisionStringProviderOption(po, "promptCacheKey")
	if err != nil {
		return nil, err
	}

	content := make([]any, 0, len(opts.State))
	for _, part := range opts.State {
		wirePart, err := decisionStatePartToWire(part)
		if err != nil {
			return nil, err
		}
		content = append(content, wirePart)
	}

	// Go map iteration order is randomized; sort question names and choice
	// keys so the serialized request body is deterministic.
	questionNames := slices.Sorted(maps.Keys(opts.Questions))
	questions := make([]any, 0, len(questionNames))
	for _, name := range questionNames {
		wireQuestion, err := decisionQuestionToWire(name, opts.Questions[name])
		if err != nil {
			return nil, err
		}
		questions = append(questions, wireQuestion)
	}

	body := decisionWireRequest{
		Model:            m.modelID,
		SafetyIdentifier: safetyID,
		PromptCacheKey:   cacheKey,
		Input: []decisionWireInput{{
			Role:    "user",
			Content: content,
		}},
		Questions: questions,
	}
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := m.p.executeJSON(ctx, "/decisions", encoded, opts.Headers)
	if err != nil {
		return nil, err
	}
	return m.parseDecisionResponse(opts, resp)
}

type decisionWireRequest struct {
	Model            string              `json:"model"`
	SafetyIdentifier *string             `json:"safety_identifier,omitempty"`
	PromptCacheKey   *string             `json:"prompt_cache_key,omitempty"`
	Input            []decisionWireInput `json:"input"`
	Questions        []any               `json:"questions"`
}

type decisionWireInput struct {
	Role    string `json:"role"`
	Content []any  `json:"content"`
}

type decisionWireText struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type decisionWireInputJSON struct {
	Type string `json:"type"`
	Data any    `json:"data"`
}

type decisionWireInputImage struct {
	Type     string `json:"type"`
	ImageURL string `json:"image_url"`
	Detail   string `json:"detail,omitempty"`
}

type decisionWireChoiceQuestion struct {
	Type         string                     `json:"type"`
	Name         string                     `json:"name"`
	Instructions *string                    `json:"instructions,omitempty"`
	Choices      []decisionWireChoiceOption `json:"choices"`
}

type decisionWireChoiceOption struct {
	Value       string  `json:"value"`
	Description *string `json:"description,omitempty"`
}

type decisionWireScoreQuestion struct {
	Type         string                   `json:"type"`
	Name         string                   `json:"name"`
	Instructions *string                  `json:"instructions,omitempty"`
	Levels       []decisionWireScoreLevel `json:"levels"`
}

type decisionWireScoreLevel struct {
	Label       string  `json:"label"`
	Description *string `json:"description,omitempty"`
}

type decisionWirePredicateQuestion struct {
	Type         string `json:"type"`
	Name         string `json:"name"`
	Instructions string `json:"instructions"`
}

func decisionStringProviderOption(po map[string]any, key string) (*string, error) {
	raw, ok := po[key]
	if !ok {
		return nil, nil
	}
	s, ok := raw.(string)
	if !ok {
		return nil, InvalidPromptError{Message: "providerOptions.openai." + key + " must be a string."}
	}
	return &s, nil
}

func decisionStatePartToWire(part DecisionStatePart) (any, error) {
	switch p := part.(type) {
	case DecisionTextPart:
		return decisionWireText{Type: "input_text", Text: p.Text}, nil
	case *DecisionTextPart:
		if p == nil {
			return nil, InvalidPromptError{Message: "Decision state contains a nil text part."}
		}
		return decisionWireText{Type: "input_text", Text: p.Text}, nil
	case DecisionJSONPart:
		return decisionJSONStatePartToWire(p.Value)
	case *DecisionJSONPart:
		if p == nil {
			return nil, InvalidPromptError{Message: "Decision state contains a nil JSON part."}
		}
		return decisionJSONStatePartToWire(p.Value)
	case DecisionFilePart:
		return decisionFilePartToWire(p)
	case *DecisionFilePart:
		if p == nil {
			return nil, InvalidPromptError{Message: "Decision state contains a nil file part."}
		}
		return decisionFilePartToWire(*p)
	default:
		return nil, InvalidPromptError{Message: fmt.Sprintf("Unsupported decision state part type %T.", part)}
	}
}

func decisionJSONStatePartToWire(value any) (any, error) {
	b, err := json.Marshal(value)
	if err != nil {
		return nil, InvalidPromptError{Message: "Decision JSON state part could not be marshaled: " + err.Error()}
	}
	// Normalize typed maps/slices (and structs/RawMessage) into generic JSON
	// containers while keeping numbers as json.Number to preserve precision.
	var normalized any
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if err := dec.Decode(&normalized); err != nil {
		return nil, InvalidPromptError{Message: "Decision JSON state part could not be marshaled: " + err.Error()}
	}
	if decisionIsInputJSONData(normalized) {
		return decisionWireInputJSON{Type: "input_json", Data: normalized}, nil
	}
	return decisionWireText{Type: "input_text", Text: string(b)}, nil
}

func decisionIsInputJSONData(value any) bool {
	var shapeOK bool
	switch v := value.(type) {
	case map[string]any:
		shapeOK = v != nil
	case []any:
		shapeOK = len(v) > 0
		if shapeOK {
			for _, elem := range v {
				rec, ok := elem.(map[string]any)
				if !ok || rec == nil {
					shapeOK = false
					break
				}
			}
		}
	}
	return shapeOK && decisionFitsInputJSONLimits(value)
}

func decisionFitsInputJSONLimits(value any) bool {
	count := 0
	var visit func(node any, depth int) bool
	visit = func(node any, depth int) bool {
		count++
		if count > decisionInputJSONMaxValues {
			return false
		}
		switch n := node.(type) {
		case map[string]any:
			if n == nil {
				return true
			}
			if depth > decisionInputJSONMaxDepth {
				return false
			}
			for _, child := range n {
				if !visit(child, depth+1) {
					return false
				}
			}
			return true
		case []any:
			if n == nil {
				return true
			}
			if depth > decisionInputJSONMaxDepth {
				return false
			}
			for _, child := range n {
				if !visit(child, depth+1) {
					return false
				}
			}
			return true
		default:
			return true
		}
	}
	if !visit(value, 1) {
		return false
	}
	b, err := json.Marshal(value)
	if err != nil {
		return false
	}
	return len(b) <= decisionInputJSONMaxBytes
}

func decisionFilePartToWire(p DecisionFilePart) (any, error) {
	mediaType := p.MediaType
	if !decisionIsFullMediaType(mediaType) {
		mediaType = decisionDetectImageMediaType(p.Data)
	}
	switch mediaType {
	case "image/png", "image/jpeg", "image/webp", "image/gif":
	default:
		return nil, UnsupportedFunctionalityError{Functionality: "OpenAI decision image media type: " + p.MediaType}
	}
	return decisionWireInputImage{
		Type:     "input_image",
		ImageURL: "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(p.Data),
		Detail:   p.Detail,
	}, nil
}

func decisionIsFullMediaType(mediaType string) bool {
	slash := strings.IndexByte(mediaType, '/')
	if slash == -1 {
		return false
	}
	subtype := mediaType[slash+1:]
	return subtype != "" && subtype != "*"
}

func decisionDetectImageMediaType(data []byte) string {
	switch {
	case bytes.HasPrefix(data, []byte{0x89, 0x50, 0x4e, 0x47}):
		return "image/png"
	case bytes.HasPrefix(data, []byte{0xff, 0xd8}):
		return "image/jpeg"
	case bytes.HasPrefix(data, []byte("GIF87a")), bytes.HasPrefix(data, []byte("GIF89a")):
		return "image/gif"
	case len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")):
		return "image/webp"
	default:
		return ""
	}
}

func decisionQuestionToWire(name string, question DecisionQuestion) (any, error) {
	switch q := question.(type) {
	case DecisionChoiceQuestion:
		return decisionChoiceQuestionToWire(name, q)
	case *DecisionChoiceQuestion:
		if q == nil {
			return nil, decisionNilQuestionError(name)
		}
		return decisionChoiceQuestionToWire(name, *q)
	case DecisionScoreQuestion:
		return decisionScoreQuestionToWire(name, q)
	case *DecisionScoreQuestion:
		if q == nil {
			return nil, decisionNilQuestionError(name)
		}
		return decisionScoreQuestionToWire(name, *q)
	case DecisionBooleanQuestion:
		return decisionBooleanQuestionToWire(name, q)
	case *DecisionBooleanQuestion:
		if q == nil {
			return nil, decisionNilQuestionError(name)
		}
		return decisionBooleanQuestionToWire(name, *q)
	default:
		return nil, InvalidPromptError{Message: fmt.Sprintf("Unsupported decision question type %T.", question)}
	}
}

func decisionNilQuestionError(name string) error {
	return InvalidPromptError{Message: "Decision question " + strconv.Quote(name) + " is nil."}
}

func decisionInstructionsText(in *DecisionInput) (*string, error) {
	if in == nil || !in.isSet() {
		return nil, nil
	}
	text, err := in.toText()
	if err != nil {
		return nil, InvalidPromptError{Message: "Decision instructions could not be marshaled: " + err.Error()}
	}
	return &text, nil
}

func decisionOptionalInputText(in *DecisionInput) (*string, error) {
	if in == nil || !in.isSet() {
		return nil, nil
	}
	text, err := in.toText()
	if err != nil {
		return nil, InvalidPromptError{Message: "Decision criteria description could not be marshaled: " + err.Error()}
	}
	return &text, nil
}

func decisionChoiceQuestionToWire(name string, q DecisionChoiceQuestion) (any, error) {
	instructions, err := decisionInstructionsText(q.Instructions)
	if err != nil {
		return nil, err
	}
	keys := slices.Sorted(maps.Keys(q.Criteria))
	choices := make([]decisionWireChoiceOption, 0, len(keys))
	for _, k := range keys {
		desc, err := decisionOptionalInputText(q.Criteria[k])
		if err != nil {
			return nil, err
		}
		choices = append(choices, decisionWireChoiceOption{Value: k, Description: desc})
	}
	return decisionWireChoiceQuestion{
		Type:         "choice",
		Name:         name,
		Instructions: instructions,
		Choices:      choices,
	}, nil
}

func decisionScoreQuestionToWire(name string, q DecisionScoreQuestion) (any, error) {
	instructions, err := decisionInstructionsText(q.Instructions)
	if err != nil {
		return nil, err
	}
	levels := make([]decisionWireScoreLevel, len(q.Criteria))
	for i, c := range q.Criteria {
		desc, err := decisionOptionalInputText(c)
		if err != nil {
			return nil, err
		}
		levels[i] = decisionWireScoreLevel{Label: strconv.Itoa(i), Description: desc}
	}
	return decisionWireScoreQuestion{
		Type:         "score",
		Name:         name,
		Instructions: instructions,
		Levels:       levels,
	}, nil
}

func decisionBooleanQuestionToWire(name string, q DecisionBooleanQuestion) (any, error) {
	var parts []string
	if q.Instructions != nil && q.Instructions.isSet() {
		text, err := q.Instructions.toText()
		if err != nil {
			return nil, InvalidPromptError{Message: "Decision instructions could not be marshaled: " + err.Error()}
		}
		parts = append(parts, text)
	}
	if q.Criteria != nil {
		if q.Criteria.True != nil && q.Criteria.True.isSet() {
			text, err := q.Criteria.True.toText()
			if err != nil {
				return nil, InvalidPromptError{Message: "Decision criteria description could not be marshaled: " + err.Error()}
			}
			parts = append(parts, "Criteria for true:\n"+text)
		}
		if q.Criteria.False != nil && q.Criteria.False.isSet() {
			text, err := q.Criteria.False.toText()
			if err != nil {
				return nil, InvalidPromptError{Message: "Decision criteria description could not be marshaled: " + err.Error()}
			}
			parts = append(parts, "Criteria for false:\n"+text)
		}
	}
	return decisionWirePredicateQuestion{
		Type:         "predicate",
		Name:         name,
		Instructions: strings.Join(parts, "\n\n"),
	}, nil
}

func decisionWarnings(opts DecisionCallOptions) []Warning {
	var warnings []Warning
	if opts.MaxOutputTokens != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "maxOutputTokens"})
	}
	if opts.Reasoning != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "reasoning"})
	}
	po := opts.ProviderOptions["openai"]
	for _, key := range slices.Sorted(maps.Keys(po)) {
		if decisionSupportedProviderOptions[key] {
			continue
		}
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "providerOptions.openai." + key})
	}
	return warnings
}

func (m *decisionModel) parseDecisionResponse(opts DecisionCallOptions, resp *httpAPIResponse) (*DecisionResult, error) {
	var rawValue any
	if err := json.Unmarshal(resp.Body, &rawValue); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse Decisions response: " + err.Error(), Data: string(resp.Body)}
	}
	invalidErr := func(format string, args ...any) error {
		return InvalidResponseDataError{Message: fmt.Sprintf(format, args...), Data: rawValue}
	}

	top, ok := rawValue.(map[string]any)
	if !ok {
		return nil, invalidErr("Decisions response must be a JSON object.")
	}

	modelID := m.modelID
	if rawModel, exists := top["model"]; exists && rawModel != nil {
		s, ok := rawModel.(string)
		if !ok {
			return nil, invalidErr("Decisions response model must be a string or null.")
		}
		modelID = s
	}

	var usage *DecisionUsage
	var usageMetadata map[string]any
	if rawUsage, exists := top["usage"]; exists && rawUsage != nil {
		um, ok := rawUsage.(map[string]any)
		if !ok {
			return nil, invalidErr("Decisions response usage must be an object or null.")
		}
		parsedUsage, err := decisionParseUsage(um)
		if err != nil {
			return nil, invalidErr("Invalid Decisions usage: %s", err.Error())
		}
		usage = parsedUsage
		usageMetadata = um
	}

	rawAnswers, exists := top["answers"]
	if !exists {
		return nil, invalidErr("Decisions response is missing answers.")
	}
	answerItems, ok := rawAnswers.([]any)
	if !ok {
		return nil, invalidErr("Decisions response answers must be an array.")
	}

	answers := make(map[string]DecisionAnswer, len(answerItems))
	confidence := make(map[string]any)
	names := make([]string, 0, len(answerItems))

	for i, rawAnswer := range answerItems {
		obj, ok := rawAnswer.(map[string]any)
		if !ok {
			return nil, invalidErr("Decisions answer at index %d must be an object.", i)
		}
		typ, ok := obj["type"].(string)
		if !ok {
			return nil, invalidErr("Decisions answer at index %d must have a string type.", i)
		}

		switch typ {
		case "refusal":
			rawName, exists := obj["name"]
			if !exists {
				return nil, invalidErr("Decisions refusal answer is missing name.")
			}
			if rawName == nil {
				return nil, InvalidResponseDataError{
					Data:    rawValue,
					Message: "OpenAI Decisions refused an unnamed question.",
				}
			}
			name, ok := rawName.(string)
			if !ok {
				return nil, invalidErr("Decisions refusal name must be a string.")
			}
			names = append(names, name)
			answers[name] = DecisionAnswer{Type: DecisionAnswerRefusal}

		case "predicate":
			name, ok := obj["name"].(string)
			if !ok {
				return nil, invalidErr("Decisions predicate answer name must be a string.")
			}
			prob, ok := decisionProbability(obj, "probability")
			if !ok {
				return nil, invalidErr("Decisions predicate probability must be a number between 0 and 1.")
			}
			names = append(names, name)
			answers[name] = DecisionAnswer{Type: DecisionAnswerBoolean, Probability: prob}

		case "choice", "score":
			name, ok := obj["name"].(string)
			if !ok {
				return nil, invalidErr("Decisions %s answer name must be a string.", typ)
			}
			conf, hasConf, ok := decisionOptionalProbability(obj, "confidence")
			if !ok {
				return nil, invalidErr("Decisions %s confidence must be a number between 0 and 1 or null.", typ)
			}
			rawProbs, ok := obj["probabilities"].([]any)
			if !ok {
				return nil, invalidErr("Decisions %s probabilities must be an array.", typ)
			}
			probs := make(map[string]float64, len(rawProbs))
			for _, rawEntry := range rawProbs {
				entry, ok := rawEntry.(map[string]any)
				if !ok {
					return nil, invalidErr("Decisions probability entry must be an object.")
				}
				prob, ok := decisionProbability(entry, "probability")
				if !ok {
					return nil, invalidErr("Decisions probability must be a number between 0 and 1.")
				}
				var key string
				if typ == "choice" {
					val, ok := entry["value"].(string)
					if !ok {
						return nil, invalidErr("Decisions choice probability value must be a string.")
					}
					key = val
				} else {
					val, ok := entry["value"].(float64)
					if !ok || val < 0 || math.Trunc(val) != val {
						return nil, invalidErr("Decisions score probability value must be a non-negative integer.")
					}
					key = strconv.FormatFloat(val, 'f', -1, 64)
				}
				probs[key] = prob
			}
			if len(probs) != len(rawProbs) {
				return nil, InvalidResponseDataError{
					Data:    rawValue,
					Message: "Decisions returned duplicate probability values.",
				}
			}

			names = append(names, name)
			if typ == "choice" {
				choice, ok := obj["choice"].(string)
				if !ok {
					return nil, invalidErr("Decisions choice answer choice must be a string.")
				}
				answers[name] = DecisionAnswer{Type: DecisionAnswerChoice, Choice: choice, Probabilities: probs}
			} else {
				score, ok := obj["score"].(float64)
				if !ok {
					return nil, invalidErr("Decisions score answer score must be a number.")
				}
				answers[name] = DecisionAnswer{Type: DecisionAnswerScore, Score: score, Probabilities: probs}
			}
			if hasConf {
				confidence[name] = conf
			}

		default:
			return nil, invalidErr("Unsupported Decisions answer type %q.", typ)
		}
	}

	seen := make(map[string]bool, len(names))
	duplicateName := false
	unknownName := false
	for _, name := range names {
		if seen[name] {
			duplicateName = true
		}
		seen[name] = true
		if _, ok := opts.Questions[name]; !ok {
			unknownName = true
		}
	}
	if len(names) != len(opts.Questions) || duplicateName || unknownName {
		return nil, InvalidResponseDataError{
			Data:    rawValue,
			Message: "Decisions must return exactly one answer for every question.",
		}
	}

	openaiMetadata := map[string]any{
		"confidence": confidence,
	}
	if usageMetadata != nil {
		openaiMetadata["usage"] = usageMetadata
	}

	return &DecisionResult{
		Answers:          answers,
		Usage:            usage,
		Rounding:         DecisionRounding{ProbabilityDecimals: 2, ScoreDecimals: 2},
		Warnings:         decisionWarnings(opts),
		ProviderMetadata: ProviderMetadata{"openai": openaiMetadata},
		Response: ResponseMetadata{
			ModelID: modelID,
			Headers: resp.Headers,
			Body:    resp.Body,
		},
	}, nil
}

func decisionProbability(obj map[string]any, key string) (float64, bool) {
	v, ok := obj[key].(float64)
	if !ok || v < 0 || v > 1 {
		return 0, false
	}
	return v, true
}

func decisionOptionalProbability(obj map[string]any, key string) (float64, bool, bool) {
	raw, exists := obj[key]
	if !exists || raw == nil {
		return 0, false, true
	}
	v, ok := raw.(float64)
	if !ok || v < 0 || v > 1 {
		return 0, false, false
	}
	return v, true, true
}

func decisionParseUsage(um map[string]any) (*DecisionUsage, error) {
	usage := &DecisionUsage{}
	for _, key := range []string{"input_tokens", "output_tokens", "total_tokens"} {
		raw, exists := um[key]
		if !exists || raw == nil {
			continue
		}
		f, ok := raw.(float64)
		if !ok {
			return nil, fmt.Errorf("%s must be a number or null", key)
		}
		if key == "input_tokens" {
			n := int64(f)
			usage.InputTokens = &n
		} else if key == "output_tokens" {
			n := int64(f)
			usage.OutputTokens = &n
		}
	}
	if raw, exists := um["input_tokens_details"]; exists && raw != nil {
		details, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("input_tokens_details must be an object or null")
		}
		for _, key := range []string{"cached_tokens", "cache_write_tokens"} {
			if v, ok := details[key]; ok && v != nil {
				if _, ok := v.(float64); !ok {
					return nil, fmt.Errorf("input_tokens_details.%s must be a number or null", key)
				}
			}
		}
	}
	if raw, exists := um["output_tokens_details"]; exists && raw != nil {
		details, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("output_tokens_details must be an object or null")
		}
		if v, ok := details["reasoning_tokens"]; ok && v != nil {
			if _, ok := v.(float64); !ok {
				return nil, fmt.Errorf("output_tokens_details.reasoning_tokens must be a number or null")
			}
		}
	}
	return usage, nil
}
