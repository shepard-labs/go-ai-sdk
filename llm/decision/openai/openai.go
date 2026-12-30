// Package openai adapts OpenAI native Decisions API models to the
// provider-neutral decision.Client interface.
//
// The package name collides with the OpenAI provider module; when both are
// imported, alias one of them:
//
//	import (
//		"github.com/shepard-labs/go-ai-sdk/llm/decision"
//		decisionopenai "github.com/shepard-labs/go-ai-sdk/llm/decision/openai"
//		openaisdk "github.com/shepard-labs/go-ai-sdk/openai"
//	)
//
// The decision capability is experimental.
package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"

	"github.com/shepard-labs/go-ai-sdk/llm/decision"
	openaisdk "github.com/shepard-labs/go-ai-sdk/openai"
)

// adapter wraps an openai.DecisionModel as a decision.Client.
type adapter struct {
	model openaisdk.DecisionModel
}

// NewAdapter wraps an existing OpenAI decision model as a decision.Client.
func NewAdapter(model openaisdk.DecisionModel) decision.Client {
	return &adapter{model: model}
}

// NewClient creates an OpenAI-backed decision.Client from provider settings
// and a model ID. A missing API key is reported here, not at call time.
func NewClient(settings openaisdk.ProviderSettings, modelID string) (decision.Client, error) {
	provider := openaisdk.CreateOpenAI(settings)
	if err := provider.Err(); err != nil {
		return nil, err
	}
	return NewAdapter(provider.DecisionModel(modelID)), nil
}

// SupportedQuestionTypes reports the question types the underlying model
// accepts. The neutral and provider vocabularies share string values.
func (a *adapter) SupportedQuestionTypes() []decision.QuestionType {
	supported := a.model.SupportedQuestionTypes()
	out := make([]decision.QuestionType, len(supported))
	for i, t := range supported {
		out[i] = decision.QuestionType(t)
	}
	return out
}

// Decide maps the neutral call onto the OpenAI decision model. Questions
// whose type the model does not support (including box, which native OpenAI
// Decisions does not provide) are rejected before any I/O. OpenAI refusals
// have no neutral decision.Answer representation and are returned as errors.
func (a *adapter) Decide(ctx context.Context, opts decision.CallOptions) (*decision.Result, error) {
	supported := make(map[decision.QuestionType]bool, 4)
	for _, t := range a.SupportedQuestionTypes() {
		supported[t] = true
	}

	questions := make(map[string]openaisdk.DecisionQuestion, len(opts.Questions))
	for _, id := range slices.Sorted(maps.Keys(opts.Questions)) {
		q := opts.Questions[id]
		qtype, converted, err := convertQuestion(q)
		if err != nil {
			return nil, fmt.Errorf("decision: question %q: %w", id, err)
		}
		if qtype == decision.QuestionTypeBox || !supported[qtype] {
			return nil, &decision.UnsupportedQuestionTypeError{QuestionID: id, Type: qtype}
		}
		questions[id] = converted
	}

	state := make([]openaisdk.DecisionStatePart, 0, len(opts.State))
	for _, part := range opts.State {
		converted, err := convertStatePart(part)
		if err != nil {
			return nil, err
		}
		state = append(state, converted)
	}

	var headers http.Header
	if len(opts.Headers) > 0 {
		headers = http.Header{}
		for k, v := range opts.Headers {
			headers.Set(k, v)
		}
	}

	result, err := a.model.DoDecide(ctx, openaisdk.DecisionCallOptions{
		State:           state,
		Questions:       questions,
		MaxOutputTokens: opts.MaxOutputTokens,
		Reasoning:       opts.Reasoning,
		Headers:         headers,
		ProviderOptions: openaisdk.ProviderOptions(opts.ProviderOptions),
	})
	if err != nil {
		return nil, err
	}
	return convertResult(result)
}

func convertQuestion(q decision.Question) (decision.QuestionType, openaisdk.DecisionQuestion, error) {
	switch q := derefQuestion(q).(type) {
	case decision.ChoiceQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		criteria := make(map[string]*openaisdk.DecisionInput, len(q.Criteria))
		for name, in := range q.Criteria {
			converted, err := convertInputPtr(in)
			if err != nil {
				return "", nil, err
			}
			criteria[name] = converted
		}
		return decision.QuestionTypeChoice, openaisdk.DecisionChoiceQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.ScoreQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		criteria := make([]*openaisdk.DecisionInput, len(q.Criteria))
		for i, in := range q.Criteria {
			converted, err := convertInputPtr(in)
			if err != nil {
				return "", nil, err
			}
			criteria[i] = converted
		}
		return decision.QuestionTypeScore, openaisdk.DecisionScoreQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.BooleanQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		var criteria *openaisdk.DecisionBooleanCriteria
		if q.Criteria != nil {
			trueInput, err := convertInputPtr(q.Criteria.True)
			if err != nil {
				return "", nil, err
			}
			falseInput, err := convertInputPtr(q.Criteria.False)
			if err != nil {
				return "", nil, err
			}
			criteria = &openaisdk.DecisionBooleanCriteria{True: trueInput, False: falseInput}
		}
		return decision.QuestionTypeBoolean, openaisdk.DecisionBooleanQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.BoxQuestion:
		// OpenAI native Decisions has no box question type; Decide reports it
		// as an UnsupportedQuestionTypeError before calling the model.
		return decision.QuestionTypeBox, nil, nil
	default:
		return "", nil, fmt.Errorf("unknown question type %T", q)
	}
}

func convertStatePart(part decision.StatePart) (openaisdk.DecisionStatePart, error) {
	switch p := derefStatePart(part).(type) {
	case decision.TextStatePart:
		return openaisdk.DecisionTextPart{Text: p.Text}, nil
	case decision.JSONStatePart:
		var value any
		trimmed := bytes.TrimSpace(p.Value)
		if len(trimmed) > 0 {
			if err := decodeJSONUseNumber(trimmed, &value); err != nil {
				return nil, fmt.Errorf("decision: invalid JSON state part: %w", err)
			}
		}
		return openaisdk.DecisionJSONPart{Value: value}, nil
	case decision.FileStatePart:
		// OpenAI native Decisions sends inline input_image parts directly and
		// has no asset reference names, so Reference and InsertReference are
		// ignored and the raw bytes are passed through.
		return openaisdk.DecisionFilePart{
			Filename:  p.Filename,
			MediaType: p.MediaType,
			Data:      p.Data,
		}, nil
	default:
		return nil, fmt.Errorf("decision: unknown state part type %T", part)
	}
}

// convertInputPtr converts a nullable neutral Input to a nullable provider
// DecisionInput, surfacing deferred marshal errors from decision.JSONInput.
// String inputs become StringDecisionInput; JSON objects/arrays become
// JSONDecisionInput. JSON null (including NullInput and the zero Input) maps
// to nil so absent descriptions and criteria are omitted on the wire.
func convertInputPtr(in *decision.Input) (*openaisdk.DecisionInput, error) {
	if in == nil {
		return nil, nil
	}
	raw, err := in.MarshalJSON()
	if err != nil {
		return nil, err
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return nil, err
		}
		out := openaisdk.StringDecisionInput(s)
		return &out, nil
	}
	var v any
	if err := decodeJSONUseNumber(trimmed, &v); err != nil {
		return nil, err
	}
	out := openaisdk.JSONDecisionInput(v)
	return &out, nil
}

// decodeJSONUseNumber decodes a single JSON value preserving numbers as
// json.Number so integers beyond 2^53 are not rounded through float64.
func decodeJSONUseNumber(data []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(out); err != nil {
		return err
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("unexpected trailing JSON value")
	}
	return nil
}

func convertResult(result *openaisdk.DecisionResult) (*decision.Result, error) {
	if result == nil {
		return nil, fmt.Errorf("openai decision: model returned nil result")
	}
	answers := make(map[string]decision.Answer, len(result.Answers))
	for id, a := range result.Answers {
		converted, err := convertAnswer(id, a)
		if err != nil {
			return nil, err
		}
		answers[id] = converted
	}
	var usage *decision.Usage
	if result.Usage != nil {
		usage = &decision.Usage{InputTokens: result.Usage.InputTokens, OutputTokens: result.Usage.OutputTokens}
	}
	warnings := make([]decision.Warning, len(result.Warnings))
	for i, w := range result.Warnings {
		warnings[i] = decision.Warning{Type: w.Type, Feature: w.Feature}
	}
	var providerMetadata decision.ProviderMetadata
	if result.ProviderMetadata != nil {
		providerMetadata = make(decision.ProviderMetadata, len(result.ProviderMetadata))
		for ns, raw := range result.ProviderMetadata {
			if m, ok := raw.(map[string]any); ok {
				providerMetadata[ns] = m
			}
		}
	}
	return &decision.Result{
		Answers:          answers,
		Rounding:         decision.Rounding{ProbabilityDecimals: result.Rounding.ProbabilityDecimals, ScoreDecimals: result.Rounding.ScoreDecimals},
		Usage:            usage,
		Warnings:         warnings,
		ProviderMetadata: providerMetadata,
		Response: decision.ResponseMetadata{
			ModelID: result.Response.ModelID,
			Headers: result.Response.Headers,
			Body:    result.Response.Body,
		},
	}, nil
}

func convertAnswer(id string, a openaisdk.DecisionAnswer) (decision.Answer, error) {
	switch a.Type {
	case openaisdk.DecisionAnswerChoice:
		return decision.ChoiceAnswer{Choice: a.Choice, Probabilities: a.Probabilities}, nil
	case openaisdk.DecisionAnswerScore:
		return decision.ScoreAnswer{Score: a.Score, Probabilities: a.Probabilities}, nil
	case openaisdk.DecisionAnswerBoolean:
		return decision.BooleanAnswer{Probability: a.Probability}, nil
	case openaisdk.DecisionAnswerRefusal:
		// The neutral decision.Answer union has no refusal type.
		return nil, fmt.Errorf("openai decision: question %q refused", id)
	default:
		return nil, fmt.Errorf("openai decision: answer %q has unknown type %q", id, a.Type)
	}
}

func derefQuestion(q decision.Question) decision.Question {
	switch v := q.(type) {
	case *decision.ChoiceQuestion:
		if v != nil {
			return *v
		}
	case *decision.ScoreQuestion:
		if v != nil {
			return *v
		}
	case *decision.BooleanQuestion:
		if v != nil {
			return *v
		}
	case *decision.BoxQuestion:
		if v != nil {
			return *v
		}
	}
	return q
}

func derefStatePart(p decision.StatePart) decision.StatePart {
	switch v := p.(type) {
	case *decision.TextStatePart:
		if v != nil {
			return *v
		}
	case *decision.JSONStatePart:
		if v != nil {
			return *v
		}
	case *decision.FileStatePart:
		if v != nil {
			return *v
		}
	}
	return p
}
