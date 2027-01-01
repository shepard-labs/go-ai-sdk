package google

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
)

// DecisionQuestionType identifies a native Google Decisions question type.
type DecisionQuestionType string

const (
	DecisionQuestionChoice  DecisionQuestionType = "choice"
	DecisionQuestionScore   DecisionQuestionType = "score"
	DecisionQuestionBoolean DecisionQuestionType = "boolean"
)

// DecisionInput is content for decision instructions or criteria:
// a string, map[string]any, or JSON-serializable slice/value.
type DecisionInput struct {
	value any
}

// StringDecisionInput wraps a string instruction or description.
func StringDecisionInput(s string) DecisionInput { return DecisionInput{value: s} }

// JSONDecisionInput wraps an arbitrary JSON-serializable object or array.
func JSONDecisionInput(v any) DecisionInput { return DecisionInput{value: v} }

func (i *DecisionInput) isSet() bool { return i != nil && i.value != nil }

func (i *DecisionInput) toText() (string, error) {
	if i == nil || i.value == nil {
		return "", nil
	}
	if s, ok := i.value.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(i.value)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// MarshalJSON encodes the wrapped input value.
func (i DecisionInput) MarshalJSON() ([]byte, error) {
	if i.value == nil {
		return []byte("null"), nil
	}
	return json.Marshal(i.value)
}

// UnmarshalJSON decodes a JSON value into the input wrapper.
func (i *DecisionInput) UnmarshalJSON(b []byte) error {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	i.value = v
	return nil
}

// DecisionQuestion is one of DecisionChoiceQuestion, DecisionScoreQuestion, or
// DecisionBooleanQuestion (values or pointers).
type DecisionQuestion interface {
	decisionQuestion()
}

// DecisionChoiceQuestion selects one named option from Criteria.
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

// DecisionBooleanQuestion asks a yes/no question answered with P(true).
type DecisionBooleanQuestion struct {
	Instructions *DecisionInput
	Criteria     *DecisionBooleanCriteria
}

func (DecisionBooleanQuestion) decisionQuestion() {}

// DecisionStatePart is one ordered part of shared decision or extraction state:
// DecisionTextPart, DecisionJSONPart, or DecisionFilePart (values or pointers).
type DecisionStatePart interface {
	decisionStatePart()
}

// DecisionTextPart is a plain text state part.
type DecisionTextPart struct {
	Text string
}

func (DecisionTextPart) decisionStatePart() {}

// DecisionJSONPart is an arbitrary JSON-serializable state part.
type DecisionJSONPart struct {
	Value any
}

func (DecisionJSONPart) decisionStatePart() {}

// DecisionFilePart is a multimodal file state part (inline bytes/base64 or URL).
type DecisionFilePart struct {
	Filename        string
	MediaType       string
	Data            []byte
	Base64          string
	URL             string
	ProviderOptions ProviderOptions
}

func (DecisionFilePart) decisionStatePart() {}

// DecisionCallOptions configures one DoDecide call.
type DecisionCallOptions struct {
	State           []DecisionStatePart
	Questions       map[string]DecisionQuestion
	MaxOutputTokens *int
	Reasoning       *string
	Headers         http.Header
	ProviderOptions ProviderOptions
}

// DecisionAnswer is one answer returned by the Google Decisions API.
// Type is "boolean", "choice", "score", or "refusal".
type DecisionAnswer struct {
	Type          string
	Probability   *float64           // set when Type == "boolean"
	Choice        string             // set when Type == "choice"
	Score         *float64           // set when Type == "score"
	Probabilities map[string]float64 // set when Type == "choice" or "score"
}

// DecisionTokenUsage carries token counts reported by the Decisions API.
type DecisionTokenUsage struct {
	InputTokens  *int64
	OutputTokens *int64
	TotalTokens  *int64
}

// DecisionResult is the result of a DoDecide call.
type DecisionResult struct {
	Answers          map[string]DecisionAnswer
	Usage            *DecisionTokenUsage
	Warnings         []Warning
	ProviderMetadata ProviderMetadata
	Response         ResponseMetadata
}

// DecisionModel calls the native Google /decisions endpoint.
type DecisionModel interface {
	ModelID() string
	Provider() string
	SupportedQuestionTypes() []string
	DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error)
}

type googleDecisionModel struct {
	provider *googleProvider
	modelID  string
}

func (m *googleDecisionModel) ModelID() string  { return m.modelID }
func (m *googleDecisionModel) Provider() string { return m.provider.name + ".decision" }
func (m *googleDecisionModel) SupportedQuestionTypes() []string {
	return []string{string(DecisionQuestionChoice), string(DecisionQuestionScore), string(DecisionQuestionBoolean)}
}

type apiDecisionResponse struct {
	Answers        map[string]apiDecisionAnswer `json:"answers"`
	Usage          *apiDecisionUsage            `json:"usage"`
	PromptFeedback *apiDecisionPromptFeedback   `json:"prompt_feedback"`
}

type apiDecisionAnswer struct {
	Type          string             `json:"type"`
	Noul          *float64           `json:"noul"`
	Choice        string             `json:"choice"`
	Score         *float64           `json:"score"`
	Probabilities map[string]float64 `json:"probabilities"`
	Confidence    *float64           `json:"confidence"`
	Legend        map[string]string  `json:"legend"`
}

type apiDecisionUsage struct {
	TotalInputTokens      *int64 `json:"total_input_tokens,omitempty"`
	TotalOutputTokens     *int64 `json:"total_output_tokens,omitempty"`
	TotalTokens           *int64 `json:"total_tokens,omitempty"`
	InputTokensByModality []struct {
		Modality string `json:"modality"`
		Tokens   int64  `json:"tokens"`
	} `json:"input_tokens_by_modality,omitempty"`
}

type apiDecisionPromptFeedback struct {
	BlockReason        string `json:"block_reason,omitempty"`
	BlockReasonMessage string `json:"block_reason_message,omitempty"`
}

var validDecisionResolutions = map[string]bool{
	"low":        true,
	"medium":     true,
	"high":       true,
	"ultra_high": true,
}

func firstNamespaceOptions(po ProviderOptions, namespaces []string) (string, map[string]any) {
	if po == nil {
		return "", nil
	}
	for _, ns := range namespaces {
		if m, ok := po[ns]; ok && m != nil {
			return ns, m
		}
	}
	return "", nil
}

func (m *googleDecisionModel) DoDecide(ctx context.Context, opts DecisionCallOptions) (*DecisionResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(opts.Questions) == 0 {
		return nil, InvalidPromptError{Message: "Google Decisions requires at least one question."}
	}

	ids := make([]string, 0, len(opts.Questions))
	for id := range opts.Questions {
		ids = append(ids, id)
	}
	slices.Sort(ids)

	reqQuestions := make(map[string]any, len(ids))
	for _, id := range ids {
		q := opts.Questions[id]
		switch qq := derefDecisionQuestion(q).(type) {
		case DecisionBooleanQuestion:
			if !qq.Instructions.isSet() {
				return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires instructions for question %q.", id)}
			}
			instr, err := qq.Instructions.toText()
			if err != nil {
				return nil, err
			}
			entry := map[string]any{"type": "noul", "instructions": instr}
			if qq.Criteria != nil {
				crit := map[string]any{}
				if qq.Criteria.True.isSet() {
					t, err := qq.Criteria.True.toText()
					if err != nil {
						return nil, err
					}
					crit["true_description"] = t
				}
				if qq.Criteria.False.isSet() {
					f, err := qq.Criteria.False.toText()
					if err != nil {
						return nil, err
					}
					crit["false_description"] = f
				}
				if len(crit) > 0 {
					entry["criteria"] = crit
				}
			}
			reqQuestions[id] = entry
		case DecisionChoiceQuestion:
			if !qq.Instructions.isSet() {
				return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires instructions for question %q.", id)}
			}
			if len(qq.Criteria) < 2 || len(qq.Criteria) > 255 {
				return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires 2 to 255 options for question %q.", id)}
			}
			instr, err := qq.Instructions.toText()
			if err != nil {
				return nil, err
			}
			crit := make(map[string]any, len(qq.Criteria))
			for k, v := range qq.Criteria {
				if !v.isSet() {
					crit[k] = nil
					continue
				}
				txt, err := v.toText()
				if err != nil {
					return nil, err
				}
				crit[k] = txt
			}
			reqQuestions[id] = map[string]any{"type": "choice", "instructions": instr, "criteria": crit}
		case DecisionScoreQuestion:
			if !qq.Instructions.isSet() {
				return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires instructions for question %q.", id)}
			}
			if len(qq.Criteria) < 2 || len(qq.Criteria) > 255 {
				return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires 2 to 255 score levels for question %q.", id)}
			}
			instr, err := qq.Instructions.toText()
			if err != nil {
				return nil, err
			}
			levels := make([]string, len(qq.Criteria))
			for i, lvl := range qq.Criteria {
				if !lvl.isSet() {
					return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires non-empty score level descriptions for question %q.", id)}
				}
				txt, err := lvl.toText()
				if err != nil {
					return nil, err
				}
				if txt == "" {
					return nil, InvalidPromptError{Message: fmt.Sprintf("Google Decisions requires non-empty score level descriptions for question %q.", id)}
				}
				levels[i] = txt
			}
			reqQuestions[id] = map[string]any{"type": "score", "instructions": instr, "criteria": levels}
		default:
			return nil, UnsupportedFunctionalityError{Functionality: fmt.Sprintf("Google decision question type %T for %q", q, id)}
		}
	}

	namespaces := []string{"google"}
	if m.provider.isVertex {
		namespaces = []string{"googleVertex", "vertex", "google"}
	}
	matchedNS, callOpts := firstNamespaceOptions(opts.ProviderOptions, namespaces)
	defaultMediaRes := ""
	if v, ok := callOpts["mediaResolution"].(string); ok {
		if !validDecisionResolutions[v] {
			return nil, InvalidPromptError{Message: fmt.Sprintf("invalid mediaResolution %q", v)}
		}
		defaultMediaRes = v
	}

	input := make([]map[string]any, 0, len(opts.State))
	for i, part := range opts.State {
		switch p := derefDecisionStatePart(part).(type) {
		case DecisionTextPart:
			input = append(input, map[string]any{"type": "text", "text": p.Text})
		case DecisionJSONPart:
			b, err := json.Marshal(p.Value)
			if err != nil {
				return nil, InvalidPromptError{Message: fmt.Sprintf("state[%d]: %v", i, err)}
			}
			input = append(input, map[string]any{"type": "text", "text": string(b)})
		case DecisionFilePart:
			kind := decisionFileKind(p.MediaType)
			if kind == "" {
				return nil, UnsupportedFunctionalityError{Functionality: fmt.Sprintf("Google decision file media type: %s", p.MediaType)}
			}
			fileNS, fileOpts := firstNamespaceOptions(p.ProviderOptions, namespaces)
			fileRes := ""
			if v, ok := fileOpts["resolution"].(string); ok {
				if !validDecisionResolutions[v] {
					return nil, InvalidPromptError{Message: fmt.Sprintf("state[%d].providerOptions.%s.resolution: invalid value %q", i, fileNS, v)}
				}
				fileRes = v
			}
			if kind == "audio" && fileRes != "" {
				return nil, InvalidPromptError{Message: fmt.Sprintf("state[%d].providerOptions.%s.resolution: Google Decisions does not support resolution for audio.", i, fileNS)}
			}
			res := ""
			if kind != "audio" {
				res = fileRes
				if res == "" {
					res = defaultMediaRes
				}
			}
			entry := map[string]any{"type": kind, "mime_type": p.MediaType}
			if res != "" {
				entry["resolution"] = res
			}
			switch {
			case p.URL != "":
				entry["uri"] = p.URL
			case p.Base64 != "":
				entry["data"] = p.Base64
			default:
				entry["data"] = base64.StdEncoding.EncodeToString(p.Data)
			}
			input = append(input, entry)
		default:
			return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported decision state part %T", part)}
		}
	}

	reqBody := map[string]any{
		"model":     m.modelID,
		"input":     input,
		"questions": reqQuestions,
	}
	bodyBytes, err := json.Marshal(reqBody)
	if err != nil {
		return nil, err
	}

	resp, err := m.provider.executeJSON(ctx, "/decisions", bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}

	var decoded apiDecisionResponse
	if err := json.Unmarshal(resp.Body, &decoded); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}

	blocked := decoded.PromptFeedback != nil && decoded.PromptFeedback.BlockReason != ""
	if !blocked {
		if len(decoded.Answers) != len(ids) {
			return nil, InvalidResponseDataError{
				Message: "Google Decisions must return exactly one answer for every question.",
				Data:    string(resp.Body),
			}
		}
		for _, id := range ids {
			if _, ok := decoded.Answers[id]; !ok {
				return nil, InvalidResponseDataError{
					Message: fmt.Sprintf("Google Decisions response missing answer for question %q.", id),
					Data:    string(resp.Body),
				}
			}
		}
	}

	answers := make(map[string]DecisionAnswer, len(ids))
	confidence := map[string]float64{}
	legend := map[string]map[string]string{}
	for _, id := range ids {
		if blocked {
			answers[id] = DecisionAnswer{Type: "refusal"}
			continue
		}
		ans := decoded.Answers[id]
		if ans.Confidence != nil {
			confidence[id] = *ans.Confidence
		}
		switch qq := derefDecisionQuestion(opts.Questions[id]).(type) {
		case DecisionBooleanQuestion:
			if ans.Type != "noul" || ans.Noul == nil || *ans.Noul < 0 || *ans.Noul > 1 {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("Google Decisions returned an invalid answer for question %q.", id), Data: string(resp.Body)}
			}
			p := *ans.Noul
			answers[id] = DecisionAnswer{Type: "boolean", Probability: &p}
		case DecisionChoiceQuestion:
			if ans.Type != "choice" {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("Google Decisions returned an invalid answer for question %q.", id), Data: string(resp.Body)}
			}
			if _, ok := qq.Criteria[ans.Choice]; !ok {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("Google Decisions returned an unknown choice %q for question %q.", ans.Choice, id), Data: string(resp.Body)}
			}
			answers[id] = DecisionAnswer{Type: "choice", Choice: ans.Choice, Probabilities: ans.Probabilities}
		case DecisionScoreQuestion:
			if ans.Type != "score" || ans.Score == nil || *ans.Score < 0 || *ans.Score > float64(len(qq.Criteria)-1) {
				return nil, InvalidResponseDataError{Message: fmt.Sprintf("Google Decisions returned an invalid answer for question %q.", id), Data: string(resp.Body)}
			}
			s := *ans.Score
			if len(ans.Legend) > 0 {
				legend[id] = ans.Legend
			}
			answers[id] = DecisionAnswer{Type: "score", Score: &s, Probabilities: ans.Probabilities}
		}
	}

	var usage *DecisionTokenUsage
	if decoded.Usage != nil {
		usage = &DecisionTokenUsage{
			InputTokens:  decoded.Usage.TotalInputTokens,
			OutputTokens: decoded.Usage.TotalOutputTokens,
			TotalTokens:  decoded.Usage.TotalTokens,
		}
	}

	var warnings []Warning
	if opts.MaxOutputTokens != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "maxOutputTokens"})
	}
	if opts.Reasoning != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "reasoning"})
	}
	if matchedNS != "" {
		for k := range callOpts {
			if k != "mediaResolution" {
				warnings = append(warnings, Warning{Type: "unsupported", Feature: "providerOptions." + matchedNS + "." + k})
			}
		}
	}

	gm := map[string]any{
		"confidence": confidence,
		"legend":     legend,
	}
	if decoded.Usage != nil {
		gm["usage"] = decoded.Usage
	}
	if decoded.PromptFeedback != nil {
		gm["promptFeedback"] = map[string]any{
			"blockReason":        decoded.PromptFeedback.BlockReason,
			"blockReasonMessage": decoded.PromptFeedback.BlockReasonMessage,
		}
	}

	return &DecisionResult{
		Answers:          answers,
		Usage:            usage,
		Warnings:         warnings,
		ProviderMetadata: ProviderMetadata{"google": gm},
		Response: ResponseMetadata{
			ModelID: m.modelID,
			Headers: cloneHeader(resp.Headers),
			Body:    append([]byte(nil), resp.Body...),
		},
	}, nil
}

func decisionFileKind(mediaType string) string {
	mt := baseMediaType(mediaType)
	if mt == "application/pdf" {
		return "document"
	}
	top, _, ok := strings.Cut(mt, "/")
	if !ok {
		return ""
	}
	switch top {
	case "image", "audio", "video", "document":
		return top
	default:
		return ""
	}
}

func derefDecisionQuestion(q DecisionQuestion) DecisionQuestion {
	switch v := q.(type) {
	case *DecisionChoiceQuestion:
		if v != nil {
			return *v
		}
	case *DecisionScoreQuestion:
		if v != nil {
			return *v
		}
	case *DecisionBooleanQuestion:
		if v != nil {
			return *v
		}
	}
	return q
}

func derefDecisionStatePart(p DecisionStatePart) DecisionStatePart {
	switch v := p.(type) {
	case *DecisionTextPart:
		if v != nil {
			return *v
		}
	case *DecisionJSONPart:
		if v != nil {
			return *v
		}
	case *DecisionFilePart:
		if v != nil {
			return *v
		}
	}
	return p
}
