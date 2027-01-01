// Package google adapts Google native Decisions API models to the
// provider-neutral decision.Client interface.
//
// The package name collides with the Google provider module; when both are
// imported, alias one of them:
//
//	import (
//		googlesdk "github.com/shepard-labs/go-ai-sdk/google"
//		"github.com/shepard-labs/go-ai-sdk/llm/decision"
//		decisiongoogle "github.com/shepard-labs/go-ai-sdk/llm/decision/google"
//	)
package google

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"

	googlesdk "github.com/shepard-labs/go-ai-sdk/google"
	"github.com/shepard-labs/go-ai-sdk/llm/decision"
)

type adapter struct {
	model googlesdk.DecisionModel
}

// NewAdapter wraps an existing Google DecisionModel as a decision.Client.
func NewAdapter(model googlesdk.DecisionModel) decision.Client {
	return &adapter{model: model}
}

// NewClient creates a Google-backed decision.Client from provider settings and
// a model ID.
func NewClient(settings googlesdk.ProviderSettings, modelID string) (decision.Client, error) {
	provider := googlesdk.CreateGoogle(settings)
	if err := provider.Err(); err != nil {
		return nil, err
	}
	return NewAdapter(provider.DecisionModel(modelID)), nil
}

func (a *adapter) SupportedQuestionTypes() []decision.QuestionType {
	supported := a.model.SupportedQuestionTypes()
	out := make([]decision.QuestionType, len(supported))
	for i, t := range supported {
		out[i] = decision.QuestionType(t)
	}
	return out
}

func (a *adapter) Decide(ctx context.Context, opts decision.CallOptions) (*decision.Result, error) {
	supported := make(map[decision.QuestionType]bool, 4)
	for _, t := range a.SupportedQuestionTypes() {
		supported[t] = true
	}

	questions := make(map[string]googlesdk.DecisionQuestion, len(opts.Questions))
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

	state := make([]googlesdk.DecisionStatePart, 0, len(opts.State))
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

	result, err := a.model.DoDecide(ctx, googlesdk.DecisionCallOptions{
		State:           state,
		Questions:       questions,
		MaxOutputTokens: opts.MaxOutputTokens,
		Reasoning:       opts.Reasoning,
		Headers:         headers,
		ProviderOptions: googlesdk.ProviderOptions(opts.ProviderOptions),
	})
	if err != nil {
		return nil, err
	}
	return convertResult(result)
}

func convertQuestion(q decision.Question) (decision.QuestionType, googlesdk.DecisionQuestion, error) {
	switch q := derefQuestion(q).(type) {
	case decision.ChoiceQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		criteria := make(map[string]*googlesdk.DecisionInput, len(q.Criteria))
		for name, in := range q.Criteria {
			converted, err := convertInputPtr(in)
			if err != nil {
				return "", nil, err
			}
			criteria[name] = converted
		}
		return decision.QuestionTypeChoice, googlesdk.DecisionChoiceQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.ScoreQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		criteria := make([]*googlesdk.DecisionInput, len(q.Criteria))
		for i, in := range q.Criteria {
			converted, err := convertInputPtr(in)
			if err != nil {
				return "", nil, err
			}
			criteria[i] = converted
		}
		return decision.QuestionTypeScore, googlesdk.DecisionScoreQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.BooleanQuestion:
		instructions, err := convertInputPtr(q.Instructions)
		if err != nil {
			return "", nil, err
		}
		var criteria *googlesdk.DecisionBooleanCriteria
		if q.Criteria != nil {
			trueInput, err := convertInputPtr(q.Criteria.True)
			if err != nil {
				return "", nil, err
			}
			falseInput, err := convertInputPtr(q.Criteria.False)
			if err != nil {
				return "", nil, err
			}
			criteria = &googlesdk.DecisionBooleanCriteria{True: trueInput, False: falseInput}
		}
		return decision.QuestionTypeBoolean, googlesdk.DecisionBooleanQuestion{Instructions: instructions, Criteria: criteria}, nil
	case decision.BoxQuestion:
		return decision.QuestionTypeBox, nil, nil
	default:
		return "", nil, fmt.Errorf("unknown question type %T", q)
	}
}

func convertStatePart(part decision.StatePart) (googlesdk.DecisionStatePart, error) {
	switch p := derefStatePart(part).(type) {
	case decision.TextStatePart:
		return googlesdk.DecisionTextPart{Text: p.Text}, nil
	case decision.JSONStatePart:
		var value any
		trimmed := bytes.TrimSpace(p.Value)
		if len(trimmed) > 0 {
			if err := decodeJSONUseNumber(trimmed, &value); err != nil {
				return nil, fmt.Errorf("decision: invalid JSON state part: %w", err)
			}
		}
		return googlesdk.DecisionJSONPart{Value: value}, nil
	case decision.FileStatePart:
		return googlesdk.DecisionFilePart{
			Filename:  p.Filename,
			MediaType: p.MediaType,
			Data:      p.Data,
		}, nil
	default:
		return nil, fmt.Errorf("decision: unknown state part type %T", part)
	}
}

func convertInputPtr(in *decision.Input) (*googlesdk.DecisionInput, error) {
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
		out := googlesdk.StringDecisionInput(s)
		return &out, nil
	}
	var v any
	if err := decodeJSONUseNumber(trimmed, &v); err != nil {
		return nil, err
	}
	out := googlesdk.JSONDecisionInput(v)
	return &out, nil
}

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

func convertResult(result *googlesdk.DecisionResult) (*decision.Result, error) {
	if result == nil {
		return nil, fmt.Errorf("decision: google returned nil result")
	}
	answers := make(map[string]decision.Answer, len(result.Answers))
	for _, id := range slices.Sorted(maps.Keys(result.Answers)) {
		a := result.Answers[id]
		switch a.Type {
		case "boolean":
			if a.Probability == nil {
				return nil, fmt.Errorf("decision: question %q boolean answer missing probability", id)
			}
			answers[id] = decision.BooleanAnswer{Probability: *a.Probability}
		case "choice":
			answers[id] = decision.ChoiceAnswer{Choice: a.Choice, Probabilities: a.Probabilities}
		case "score":
			if a.Score == nil {
				return nil, fmt.Errorf("decision: question %q score answer missing score", id)
			}
			answers[id] = decision.ScoreAnswer{Score: *a.Score, Probabilities: a.Probabilities}
		case "refusal":
			return nil, fmt.Errorf("decision: question %q refused by google", id)
		default:
			return nil, fmt.Errorf("decision: question %q unknown answer type %q", id, a.Type)
		}
	}
	var usage *decision.Usage
	if result.Usage != nil {
		usage = &decision.Usage{
			InputTokens:  result.Usage.InputTokens,
			OutputTokens: result.Usage.OutputTokens,
		}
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
