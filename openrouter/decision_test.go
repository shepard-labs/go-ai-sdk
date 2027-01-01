package openrouter

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
)

const testDecisionsResponseJSON = `{
  "id": "gen-dec-123",
  "model": "typesafe/jev-1.13-20260917",
  "provider": "TypeSafe",
  "answers": {
    "is_bug": { "type": "noul", "noul": 0.96 },
    "team": {
      "type": "choice",
      "choice": "payments",
      "probabilities": { "payments": 0.84, "frontend": 0.16, "account": 0 },
      "confidence": 0.75
    },
    "urgency": {
      "type": "score",
      "score": 1.99,
      "legend": {
        "0": "Can wait for the next release",
        "1": "Should be fixed this week",
        "2": "Blocking revenue right now"
      },
      "probabilities": { "0": 0, "1": 0.01, "2": 0.99 },
      "confidence": 0.99
    }
  },
  "usage": { "input_tokens": 476, "output_tokens": 70, "cost": 0.000019992 }
}`

func testDecisionQuestions() map[string]DecisionQuestion {
	return map[string]DecisionQuestion{
		"is_bug": DecisionBooleanQuestion{
			Instructions: new(StringDecisionInput("Is the customer reporting a software defect?")),
			Criteria: &DecisionBooleanCriteria{
				True:  new(StringDecisionInput("The customer describes broken behavior.")),
				False: new(StringDecisionInput("The customer is asking a question.")),
			},
		},
		"team": DecisionChoiceQuestion{
			Instructions: new(StringDecisionInput("Which team should own this ticket?")),
			Criteria: map[string]*DecisionInput{
				"payments": new(StringDecisionInput("Checkout or billing issues.")),
				"frontend": new(StringDecisionInput("Rendering issues.")),
				"account":  nil,
			},
		},
		"urgency": DecisionScoreQuestion{
			Instructions: new(StringDecisionInput("How urgent is this ticket?")),
			Criteria: []*DecisionInput{
				new(StringDecisionInput("Can wait for the next release")),
				new(StringDecisionInput("Should be fixed this week")),
				new(StringDecisionInput("Blocking revenue right now")),
			},
		},
	}
}

func newTestDecisionProvider(t *testing.T, settings ProviderSettings, respBody string) (*openRouterProvider, *fakeFetcher) {
	t.Helper()
	if respBody == "" {
		respBody = testDecisionsResponseJSON
	}
	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(http.StatusOK, respBody), nil
		},
	}
	if settings.APIKey == "" {
		settings.APIKey = "test-key"
	}
	if settings.Fetch == nil {
		settings.Fetch = f
	}
	return CreateOpenRouter(settings).(*openRouterProvider), f
}

func TestDecisionModelMetadataAndAlias(t *testing.T) {
	p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
	model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{})

	var _ EvaluationModel = model
	var _ EvaluationOptions = DecisionOptions{}

	if model.ModelID() != "typesafe/jev-1.13" {
		t.Fatalf("ModelID() = %q, want %q", model.ModelID(), "typesafe/jev-1.13")
	}
	if model.Provider() != "openrouter" {
		t.Fatalf("Provider() = %q, want %q", model.Provider(), "openrouter")
	}
	wantTypes := []DecisionQuestionType{
		DecisionQuestionChoice,
		DecisionQuestionScore,
		DecisionQuestionBox,
		DecisionQuestionBoolean,
	}
	if !reflect.DeepEqual(model.SupportedQuestionTypes(), wantTypes) {
		t.Fatalf("SupportedQuestionTypes() = %v, want %v", model.SupportedQuestionTypes(), wantTypes)
	}

	opts := DecisionCallOptions{
		State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
		Questions: testDecisionQuestions(),
	}
	decided, err := model.DoDecide(t.Context(), opts)
	if err != nil {
		t.Fatalf("DoDecide error: %v", err)
	}
	evaluated, err := model.DoEvaluate(t.Context(), opts)
	if err != nil {
		t.Fatalf("DoEvaluate error: %v", err)
	}
	if len(f.reqs) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(f.reqs))
	}
	if !reflect.DeepEqual(f.bodies[0], f.bodies[1]) {
		t.Fatalf("DoDecide and DoEvaluate bodies differ:\n%#v\nvs\n%#v", f.bodies[0], f.bodies[1])
	}
	if !reflect.DeepEqual(decided.Answers, evaluated.Answers) {
		t.Fatalf("DoDecide and DoEvaluate answers differ:\n%#v\nvs\n%#v", decided.Answers, evaluated.Answers)
	}
}

func TestDecisionEndpointResolution(t *testing.T) {
	cases := []struct {
		name             string
		baseURL          string
		decisionsBaseURL string
		wantURL          string
	}{
		{
			name:    "default baseURL",
			wantURL: "https://openrouter.ai/api/alpha/decisions",
		},
		{
			name:    "explicit default v1 baseURL",
			baseURL: "https://openrouter.ai/api/v1",
			wantURL: "https://openrouter.ai/api/alpha/decisions",
		},
		{
			name:    "proxy baseURL with trailing slash",
			baseURL: "https://proxy.example.com/api/v1/",
			wantURL: "https://proxy.example.com/api/alpha/decisions",
		},
		{
			name:    "nested proxy v1 baseURL",
			baseURL: "https://proxy.example.com/openrouter/v1",
			wantURL: "https://proxy.example.com/openrouter/alpha/decisions",
		},
		{
			name:             "explicit decisionsBaseURL overrides non-v1 baseURL",
			baseURL:          "https://proxy.example.com/openrouter",
			decisionsBaseURL: "https://proxy.example.com/decisions-gateway/",
			wantURL:          "https://proxy.example.com/decisions-gateway/decisions",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, f := newTestDecisionProvider(t, ProviderSettings{
				BaseURL:          tc.baseURL,
				DecisionsBaseURL: tc.decisionsBaseURL,
			}, "")
			model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{})
			_, err := model.DoEvaluate(t.Context(), DecisionCallOptions{
				RawState:  "x",
				Questions: testDecisionQuestions(),
			})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(f.reqs) != 1 {
				t.Fatalf("expected 1 request, got %d", len(f.reqs))
			}
			if got := f.reqs[0].URL.String(); got != tc.wantURL {
				t.Fatalf("URL = %q, want %q", got, tc.wantURL)
			}
		})
	}
}

func TestDecisionInvalidBaseURLAndMissingModelID(t *testing.T) {
	p, f := newTestDecisionProvider(t, ProviderSettings{
		BaseURL: "https://proxy.example.com/openrouter",
	}, "")
	model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{})

	for _, call := range []struct {
		name string
		fn   func() (*DecisionResult, error)
	}{
		{
			name: "DoDecide",
			fn: func() (*DecisionResult, error) {
				return model.DoDecide(t.Context(), DecisionCallOptions{
					State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
					Questions: testDecisionQuestions(),
				})
			},
		},
		{
			name: "DoEvaluate",
			fn: func() (*DecisionResult, error) {
				return model.DoEvaluate(t.Context(), DecisionCallOptions{
					RawState:  "x",
					Questions: testDecisionQuestions(),
				})
			},
		},
	} {
		t.Run(call.name, func(t *testing.T) {
			_, err := call.fn()
			invErr, ok := errors.AsType[InvalidArgumentError](err)
			if !ok {
				t.Fatalf("expected InvalidArgumentError, got %T: %v", err, err)
			}
			if !strings.Contains(invErr.Message, "https://proxy.example.com/openrouter") ||
				!strings.Contains(invErr.Message, "DecisionsBaseURL") {
				t.Fatalf("unexpected error message: %q", invErr.Message)
			}
		})
	}
	if len(f.reqs) != 0 {
		t.Fatalf("expected 0 API calls, got %d", len(f.reqs))
	}

	// Verify missing model ID returns ErrMissingModelID without making an HTTP request.
	p2, f2 := newTestDecisionProvider(t, ProviderSettings{}, "")
	_, err := newDecisionModel(p2, "", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
		State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
		Questions: testDecisionQuestions(),
	})
	if !errors.Is(err, ErrMissingModelID) {
		t.Fatalf("expected ErrMissingModelID, got %v", err)
	}
	if len(f2.reqs) != 0 {
		t.Fatalf("expected 0 API calls, got %d", len(f2.reqs))
	}
}

func TestDecisionPostRequestBodyAndHeaders(t *testing.T) {
	p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
	model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{
		User: "user-1",
		Provider: &DecisionProviderRouting{
			Order:                  []string{"typesafe"},
			AllowFallbacks:         new(false),
			RequireParameters:      new(true),
			DataCollection:         DataCollectionDeny,
			ZDR:                    new(true),
			EnforceDistillableText: new(false),
			Sort:                   ProviderSortOptions{By: ProviderSortLatency, Partition: "model"},
			PreferredMaxLatency:    PercentileCutoffs{P50: new(1.5), P99: new(4.0)},
			PreferredMinThroughput: 50,
		},
		SessionID: "session-1",
		Trace: &DecisionTraceOptions{
			TraceID:        "trace-1",
			TraceName:      "triage",
			SpanName:       "decide",
			GenerationName: "gen-1",
			ParentSpanID:   "parent-1",
			Extra:          map[string]any{"env": "prod"},
		},
	})

	_, err := model.DoEvaluate(t.Context(), DecisionCallOptions{
		RawState:  map[string]any{"ticket": "Checkout is blank after Pay."},
		Questions: testDecisionQuestions(),
		Headers:   http.Header{"X-Custom": {"yes"}},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(f.reqs) != 1 {
		t.Fatalf("expected 1 request, got %d", len(f.reqs))
	}
	req := f.reqs[0]
	if req.Method != http.MethodPost {
		t.Fatalf("method = %q, want POST", req.Method)
	}
	if req.URL.String() != "https://openrouter.ai/api/alpha/decisions" {
		t.Fatalf("url = %q", req.URL.String())
	}
	if got := req.Header.Get("Authorization"); got != "Bearer test-key" {
		t.Fatalf("Authorization = %q", got)
	}
	if got := req.Header.Get("X-Custom"); got != "yes" {
		t.Fatalf("X-Custom = %q", got)
	}

	wantBody := map[string]any{
		"model":      "typesafe/jev-1.13",
		"state":      map[string]any{"ticket": "Checkout is blank after Pay."},
		"user":       "user-1",
		"session_id": "session-1",
		"provider": map[string]any{
			"order":                    []any{"typesafe"},
			"allow_fallbacks":          false,
			"require_parameters":       true,
			"data_collection":          "deny",
			"zdr":                      true,
			"enforce_distillable_text": false,
			"sort":                     map[string]any{"by": "latency", "partition": "model"},
			"preferred_max_latency":    map[string]any{"p50": 1.5, "p99": 4.0},
			"preferred_min_throughput": float64(50),
		},
		"trace": map[string]any{
			"trace_id":        "trace-1",
			"trace_name":      "triage",
			"span_name":       "decide",
			"generation_name": "gen-1",
			"parent_span_id":  "parent-1",
			"env":             "prod",
		},
		"questions": map[string]any{
			"is_bug": map[string]any{
				"type":         "noul",
				"instructions": "Is the customer reporting a software defect?",
				"criteria": map[string]any{
					"true":  "The customer describes broken behavior.",
					"false": "The customer is asking a question.",
				},
			},
			"team": map[string]any{
				"type":         "choice",
				"instructions": "Which team should own this ticket?",
				"criteria": map[string]any{
					"payments": "Checkout or billing issues.",
					"frontend": "Rendering issues.",
					"account":  nil,
				},
			},
			"urgency": map[string]any{
				"type":         "score",
				"instructions": "How urgent is this ticket?",
				"criteria": []any{
					"Can wait for the next release",
					"Should be fixed this week",
					"Blocking revenue right now",
				},
			},
		},
	}
	if !reflect.DeepEqual(f.bodies[0], wantBody) {
		t.Fatalf("body mismatch:\ngot:  %#v\nwant: %#v", f.bodies[0], wantBody)
	}
}

func TestDecisionExtraBodyPrecedenceRoutingMergeAndProtectedKeys(t *testing.T) {
	t.Run("precedence and provider routing merge", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{
			ExtraBody: map[string]any{
				"user":     "factory-user",
				"factory":  true,
				"shared":   "factory",
				"provider": map[string]any{"data_collection": "deny", "order": []string{"factory-p"}},
			},
		}, "")
		model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{
			Provider: &DecisionProviderRouting{
				Order:          []string{"openai"},
				AllowFallbacks: new(false),
			},
			ExtraBody: map[string]any{
				"shared":     "settings",
				"session_id": "from-extra-body",
			},
		})

		_, err := model.DoEvaluate(t.Context(), DecisionCallOptions{
			RawState:  "x",
			Questions: testDecisionQuestions(),
			ProviderOptions: ProviderOptions{
				"openrouter": {
					"provider": map[string]any{"order": []string{"typesafe"}},
					"custom":   1,
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		body := f.bodies[0]
		if body["user"] != "factory-user" {
			t.Fatalf("user = %#v", body["user"])
		}
		if body["factory"] != true {
			t.Fatalf("factory = %#v", body["factory"])
		}
		if body["shared"] != "settings" {
			t.Fatalf("shared = %#v", body["shared"])
		}
		if body["session_id"] != "from-extra-body" {
			t.Fatalf("session_id = %#v", body["session_id"])
		}
		if body["custom"] != float64(1) {
			t.Fatalf("custom = %#v", body["custom"])
		}
		wantProvider := map[string]any{
			"data_collection": "deny",
			"allow_fallbacks": false,
			"order":           []any{"typesafe"},
		}
		if !reflect.DeepEqual(body["provider"], wantProvider) {
			t.Fatalf("provider = %#v, want %#v", body["provider"], wantProvider)
		}
	})

	t.Run("runtime nil provider clears configured routing", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
		model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{
			Provider: &DecisionProviderRouting{Order: []string{"typesafe"}},
		})
		_, err := model.DoDecide(t.Context(), DecisionCallOptions{
			State:           []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions:       testDecisionQuestions(),
			ProviderOptions: ProviderOptions{"openrouter": {"provider": nil}},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if _, exists := f.bodies[0]["provider"]; exists {
			t.Fatalf("expected provider to be cleared, got %#v", f.bodies[0]["provider"])
		}
	})

	t.Run("cannot override model, state, or questions", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{
			ExtraBody: map[string]any{"questions": map[string]any{}, "model": "factory/model"},
		}, "")
		model := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{
			ExtraBody: map[string]any{"state": "settings-state"},
		})

		_, err := model.DoEvaluate(t.Context(), DecisionCallOptions{
			RawState:  "call-state",
			Questions: testDecisionQuestions(),
			ProviderOptions: ProviderOptions{
				"openrouter": {"model": "other/model", "state": "REPLACED", "questions": map[string]any{}},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		body := f.bodies[0]
		if body["model"] != "typesafe/jev-1.13" {
			t.Fatalf("model = %#v", body["model"])
		}
		if body["state"] != "call-state" {
			t.Fatalf("state = %#v", body["state"])
		}
		qs, _ := body["questions"].(map[string]any)
		if len(qs) != 3 || qs["is_bug"] == nil || qs["team"] == nil || qs["urgency"] == nil {
			t.Fatalf("questions overridden: %#v", qs)
		}
	})

	t.Run("rejects malformed providerOptions.openrouter before calling API", func(t *testing.T) {
		badOptions := []map[string]any{
			{"user": 42},
			{"session_id": true},
			{"provider": "typesafe"},
			{"trace": []string{"bad"}},
		}
		for _, orOpts := range badOptions {
			p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
			_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
				RawState:        "x",
				Questions:       testDecisionQuestions(),
				ProviderOptions: ProviderOptions{"openrouter": orOpts},
			})
			if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
				t.Fatalf("opts %#v: expected InvalidArgumentError, got %T: %v", orOpts, err, err)
			}
			if len(f.reqs) != 0 {
				t.Fatalf("opts %#v: expected 0 API calls, got %d", orOpts, len(f.reqs))
			}
		}
	})
}

func TestDecisionQuestionsEdgeCases(t *testing.T) {
	t.Run("rejects nil score criterion without calling API", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
		_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
			RawState: "x",
			Questions: map[string]DecisionQuestion{
				"q": DecisionScoreQuestion{
					Instructions: new(StringDecisionInput("Rate it")),
					Criteria:     []*DecisionInput{nil, new(StringDecisionInput("b"))},
				},
			},
		})
		if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
			t.Fatalf("expected InvalidArgumentError, got %T: %v", err, err)
		}
		if len(f.reqs) != 0 {
			t.Fatalf("expected 0 API calls, got %d", len(f.reqs))
		}
	})

	t.Run("sends only the described side of boolean criteria", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		_, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"q": &DecisionBooleanQuestion{
					Criteria: &DecisionBooleanCriteria{
						True:  new(StringDecisionInput("yes")),
						False: nil,
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := map[string]any{
			"q": map[string]any{
				"type":     "noul",
				"criteria": map[string]any{"true": "yes"},
			},
		}
		if !reflect.DeepEqual(f.bodies[0]["questions"], want) {
			t.Fatalf("questions = %#v, want %#v", f.bodies[0]["questions"], want)
		}
	})

	t.Run("omits boolean criteria when neither side is described", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
			RawState: "x",
			Questions: map[string]DecisionQuestion{
				"q": DecisionBooleanQuestion{
					Instructions: new(StringDecisionInput("Is it?")),
					Criteria:     &DecisionBooleanCriteria{True: nil, False: nil},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := map[string]any{
			"q": map[string]any{"type": "noul", "instructions": "Is it?"},
		}
		if !reflect.DeepEqual(f.bodies[0]["questions"], want) {
			t.Fatalf("questions = %#v, want %#v", f.bodies[0]["questions"], want)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("warnings = %#v, want empty", res.Warnings)
		}
	})

	t.Run("leaves out missing and nil instructions across question types", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"a":{"type":"noul","noul":0.5},"b":{"type":"choice","choice":"x"},"c":{"type":"score","score":1}}}`)
		_, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"a": DecisionBooleanQuestion{Instructions: nil, Criteria: nil},
				"b": &DecisionChoiceQuestion{Criteria: map[string]*DecisionInput{
					"x": new(StringDecisionInput("first")),
					"y": nil,
				}},
				"c": &DecisionScoreQuestion{
					Instructions: nil,
					Criteria:     []*DecisionInput{new(StringDecisionInput("low")), new(StringDecisionInput("high"))},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := map[string]any{
			"a": map[string]any{"type": "noul"},
			"b": map[string]any{"type": "choice", "criteria": map[string]any{"x": "first", "y": nil}},
			"c": map[string]any{"type": "score", "criteria": []any{"low", "high"}},
		}
		if !reflect.DeepEqual(f.bodies[0]["questions"], want) {
			t.Fatalf("questions = %#v, want %#v", f.bodies[0]["questions"], want)
		}
	})

	t.Run("sends box questions and maps box answers", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{
			"answers": {
				"where": {
					"type": "box",
					"box": { "top": 0.3, "bottom": 0.69, "left": 0.18, "right": 0.59 },
					"confidence": 0.82
				}
			}
		}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"where": &DecisionBoxQuestion{
					Instructions: new(StringDecisionInput("Locate the red square")),
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		wantQ := map[string]any{
			"where": map[string]any{"type": "box", "instructions": "Locate the red square"},
		}
		if !reflect.DeepEqual(f.bodies[0]["questions"], wantQ) {
			t.Fatalf("questions = %#v, want %#v", f.bodies[0]["questions"], wantQ)
		}
		wantAnswers := map[string]DecisionAnswer{
			"where": {
				Type: DecisionAnswerBox,
				Box:  &DecisionBox{Top: 0.3, Bottom: 0.69, Left: 0.18, Right: 0.59},
			},
		}
		if !reflect.DeepEqual(res.Answers, wantAnswers) {
			t.Fatalf("answers = %#v, want %#v", res.Answers, wantAnswers)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"answers": map[string]any{
					"where": map[string]any{"confidence": 0.82},
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("metadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
	})

	t.Run("rejects box questions without instructions without calling API", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
		_, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{"where": DecisionBoxQuestion{}},
		})
		if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
			t.Fatalf("expected InvalidArgumentError, got %T: %v", err, err)
		}
		if len(f.reqs) != 0 {
			t.Fatalf("expected 0 API calls, got %d", len(f.reqs))
		}
	})

	t.Run("supports structured JSON inputs for instructions and criteria", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		_, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"q": DecisionBooleanQuestion{
					Instructions: new(JSONDecisionInput(map[string]any{"rule": "check"})),
					Criteria: &DecisionBooleanCriteria{
						True: new(JSONDecisionInput([]any{"a", "b"})),
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		want := map[string]any{
			"q": map[string]any{
				"type":         "noul",
				"instructions": map[string]any{"rule": "check"},
				"criteria":     map[string]any{"true": []any{"a", "b"}},
			},
		}
		if !reflect.DeepEqual(f.bodies[0]["questions"], want) {
			t.Fatalf("questions = %#v, want %#v", f.bodies[0]["questions"], want)
		}
	})
}

func TestDecisionWarnings(t *testing.T) {
	t.Run("warns when maxOutputTokens and reasoning are passed and omits them from request", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))},
			},
			MaxOutputTokens: new(50),
			Reasoning:       ReasoningEffortLow,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		wantBody := map[string]any{
			"model": "typesafe/jev-1.14",
			"state": "x",
			"questions": map[string]any{
				"q": map[string]any{"type": "noul", "instructions": "Is it?"},
			},
		}
		if !reflect.DeepEqual(f.bodies[0], wantBody) {
			t.Fatalf("body = %#v, want %#v", f.bodies[0], wantBody)
		}
		if len(res.Warnings) != 2 ||
			res.Warnings[0].Type != "unsupported" || !strings.Contains(res.Warnings[0].Message, "maxOutputTokens") ||
			res.Warnings[1].Type != "unsupported" || !strings.Contains(res.Warnings[1].Message, "reasoning") {
			t.Fatalf("warnings = %#v", res.Warnings)
		}
	})

	t.Run("does not warn for provider-default reasoning", func(t *testing.T) {
		p, _ := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{
				"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))},
			},
			Reasoning: ReasoningEffortProviderDefault,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("warnings = %#v, want empty", res.Warnings)
		}
	})
}

func TestDecisionStatePartsAndUnwrapping(t *testing.T) {
	sentState := func(t *testing.T, opts DecisionCallOptions) any {
		t.Helper()
		p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
		opts.Questions = testDecisionQuestions()
		_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoDecide(t.Context(), opts)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		return f.bodies[0]["state"]
	}

	t.Run("single json object part unwraps to its value", func(t *testing.T) {
		got := sentState(t, DecisionCallOptions{
			State: []DecisionStatePart{DecisionJSONPart{Value: map[string]any{"ticket": "Checkout is blank after Pay."}}},
		})
		want := map[string]any{"ticket": "Checkout is blank after Pay."}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("state = %#v, want %#v", got, want)
		}
	})

	t.Run("single text part unwraps to string", func(t *testing.T) {
		got := sentState(t, DecisionCallOptions{
			State: []DecisionStatePart{DecisionTextPart{Text: "Checkout is blank after Pay."}},
		})
		if got != "Checkout is blank after Pay." {
			t.Fatalf("state = %#v", got)
		}
	})

	t.Run("multiple parts become ordered array", func(t *testing.T) {
		got := sentState(t, DecisionCallOptions{
			State: []DecisionStatePart{
				DecisionTextPart{Text: "Ticket from an enterprise customer."},
				DecisionJSONPart{Value: map[string]any{"ticket": "Checkout is blank after Pay."}},
			},
		})
		want := []any{
			"Ticket from an enterprise customer.",
			map[string]any{"ticket": "Checkout is blank after Pay."},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("state = %#v, want %#v", got, want)
		}
	})

	t.Run("primitive json value stays inside an array", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			val  any
			want any
		}{
			{"number", 42, []any{float64(42)}},
			{"bool", true, []any{true}},
			{"null", nil, []any{nil}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got := sentState(t, DecisionCallOptions{
					State: []DecisionStatePart{DecisionJSONPart{Value: tc.val}},
				})
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("state = %#v, want %#v", got, tc.want)
				}
			})
		}
	})

	t.Run("raw state values left untouched", func(t *testing.T) {
		if got := sentState(t, DecisionCallOptions{RawState: "Checkout is blank after Pay."}); got != "Checkout is blank after Pay." {
			t.Fatalf("string rawState = %#v", got)
		}
		obj := map[string]any{"type": "json", "value": float64(1)}
		if got := sentState(t, DecisionCallOptions{RawState: obj}); !reflect.DeepEqual(got, obj) {
			t.Fatalf("object rawState = %#v", got)
		}
		arr := []any{"first ticket", map[string]any{"ticket": "second"}}
		if got := sentState(t, DecisionCallOptions{RawState: arr}); !reflect.DeepEqual(got, arr) {
			t.Fatalf("mixed array rawState = %#v", got)
		}
		if got := sentState(t, DecisionCallOptions{RawState: []any{}}); !reflect.DeepEqual(got, []any{}) {
			t.Fatalf("empty array rawState = %#v", got)
		}
		lookAlike := []any{map[string]any{"type": "text", "content": "Checkout is blank."}}
		if got := sentState(t, DecisionCallOptions{RawState: lookAlike}); !reflect.DeepEqual(got, lookAlike) {
			t.Fatalf("look-alike array rawState = %#v", got)
		}
	})

	t.Run("raw state arrays of part-shaped maps are unwrapped", func(t *testing.T) {
		rawParts := []any{
			map[string]any{"type": "text", "text": "Hello"},
			map[string]any{
				"type":      "file",
				"mediaType": "image/png",
				"data":      map[string]any{"type": "data", "data": "aGVsbG8="},
			},
		}
		got := sentState(t, DecisionCallOptions{RawState: rawParts})
		want := []any{
			"Hello",
			map[string]any{
				"type":      "image_url",
				"image_url": map[string]any{"url": "data:image/png;base64,aGVsbG8="},
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("state = %#v, want %#v", got, want)
		}
	})

	t.Run("image parts convert to image_url entries next to text", func(t *testing.T) {
		u, _ := url.Parse("https://example.com/apple.png")
		got := sentState(t, DecisionCallOptions{
			State: []DecisionStatePart{
				DecisionTextPart{Text: `Listing title: "Organic apples, 6 count"`},
				DecisionFilePart{MediaType: "image/png", Data: "aGVsbG8="},
				&DecisionFilePart{MediaType: "image/jpeg", Data: []byte("hello")},
				DecisionFilePart{MediaType: "image/webp", Data: u},
				DecisionFilePart{MediaType: "image/gif", URL: "https://example.com/anim.gif"},
				DecisionFilePart{MediaType: "image/png", Data: map[string]any{"type": "url", "url": "https://example.com/v4.png"}},
			},
		})
		want := []any{
			`Listing title: "Organic apples, 6 count"`,
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,aGVsbG8="}},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/jpeg;base64,aGVsbG8="}},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/apple.png"}},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/anim.gif"}},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/v4.png"}},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("state = %#v, want %#v", got, want)
		}
	})

	t.Run("lone image part stays inside an array", func(t *testing.T) {
		got := sentState(t, DecisionCallOptions{
			State: []DecisionStatePart{
				DecisionFilePart{MediaType: "image/png", Data: "aGVsbG8="},
			},
		})
		want := []any{
			map[string]any{
				"type":      "image_url",
				"image_url": map[string]any{"url": "data:image/png;base64,aGVsbG8="},
			},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("state = %#v, want %#v", got, want)
		}
	})

	t.Run("rejects non-image files before sending a request", func(t *testing.T) {
		for _, mediaType := range []string{"application/pdf", "image", "image/"} {
			p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
			_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
				State: []DecisionStatePart{
					DecisionFilePart{MediaType: mediaType, Data: "aGVsbG8="},
				},
				Questions: testDecisionQuestions(),
			})
			if _, ok := errors.AsType[UnsupportedFunctionalityError](err); !ok {
				t.Fatalf("mediaType %q: expected UnsupportedFunctionalityError, got %T: %v", mediaType, err, err)
			}
			if len(f.reqs) != 0 {
				t.Fatalf("mediaType %q: expected 0 API calls, got %d", mediaType, len(f.reqs))
			}
		}
	})

	t.Run("rejects file references and non-http(s) URLs", func(t *testing.T) {
		p, f := newTestDecisionProvider(t, ProviderSettings{}, "")
		_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{
				DecisionFilePart{MediaType: "image/png", Data: map[string]any{"type": "reference", "id": "file_1"}},
			},
			Questions: testDecisionQuestions(),
		})
		if _, ok := errors.AsType[UnsupportedFunctionalityError](err); !ok {
			t.Fatalf("expected UnsupportedFunctionalityError, got %T: %v", err, err)
		}
		_, err = newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State: []DecisionStatePart{
				DecisionFilePart{MediaType: "image/png", URL: "ftp://example.com/a.png"},
			},
			Questions: testDecisionQuestions(),
		})
		if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
			t.Fatalf("expected InvalidArgumentError, got %T: %v", err, err)
		}
		if len(f.reqs) != 0 {
			t.Fatalf("expected 0 API calls, got %d", len(f.reqs))
		}
	})
}

func TestDecisionResponseParsingAndMetadata(t *testing.T) {
	t.Run("maps answers, probabilities, usage, rounding, metadata, and raw body", func(t *testing.T) {
		var respMap map[string]any
		if err := json.Unmarshal([]byte(testDecisionsResponseJSON), &respMap); err != nil {
			t.Fatal(err)
		}
		respMap["future_field"] = "kept"
		rawJSON, err := json.Marshal(respMap)
		if err != nil {
			t.Fatal(err)
		}

		p, _ := newTestDecisionProvider(t, ProviderSettings{}, string(rawJSON))
		res, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
			RawState:  "x",
			Questions: testDecisionQuestions(),
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		wantAnswers := map[string]DecisionAnswer{
			"is_bug": {Type: DecisionAnswerBoolean, Probability: 0.96},
			"team": {
				Type:          DecisionAnswerChoice,
				Choice:        "payments",
				Probabilities: map[string]float64{"payments": 0.84, "frontend": 0.16, "account": 0},
			},
			"urgency": {
				Type:          DecisionAnswerScore,
				Score:         1.99,
				Probabilities: map[string]float64{"0": 0, "1": 0.01, "2": 0.99},
			},
		}
		if !reflect.DeepEqual(res.Answers, wantAnswers) {
			t.Fatalf("answers = %#v, want %#v", res.Answers, wantAnswers)
		}
		if res.Rounding != (DecisionRounding{ProbabilityDecimals: 2, ScoreDecimals: 2}) {
			t.Fatalf("rounding = %#v", res.Rounding)
		}
		if res.Usage == nil || *res.Usage.InputTokens != 476 || *res.Usage.OutputTokens != 70 {
			t.Fatalf("usage = %#v", res.Usage)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("warnings = %#v", res.Warnings)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"provider": "TypeSafe",
				"usage":    map[string]any{"cost": 0.000019992},
				"answers": map[string]any{
					"is_bug": map[string]any{},
					"team":   map[string]any{"confidence": 0.75},
					"urgency": map[string]any{
						"confidence": 0.99,
						"legend": map[string]any{
							"0": "Can wait for the next release",
							"1": "Should be fixed this week",
							"2": "Blocking revenue right now",
						},
					},
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("providerMetadata =\n%#v\nwant:\n%#v", res.ProviderMetadata, wantMeta)
		}
		if res.Response.ID != "gen-dec-123" || res.Response.ModelID != "typesafe/jev-1.13-20260917" {
			t.Fatalf("response meta = %#v", res.Response)
		}
		if res.Response.Headers.Get("Content-Type") != "application/json" {
			t.Fatalf("response headers = %#v", res.Response.Headers)
		}
		var parsedRaw map[string]any
		if err := json.Unmarshal(res.Response.RawBody, &parsedRaw); err != nil || parsedRaw["future_field"] != "kept" {
			t.Fatalf("raw body did not preserve future_field: %s", string(res.Response.RawBody))
		}
	})

	t.Run("accepts minimal response with only answers", func(t *testing.T) {
		p, _ := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"noul","noul":0.5}}}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
			RawState:  "x",
			Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))}},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !reflect.DeepEqual(res.Answers, map[string]DecisionAnswer{"q": {Type: DecisionAnswerBoolean, Probability: 0.5}}) {
			t.Fatalf("answers = %#v", res.Answers)
		}
		if res.Usage != nil {
			t.Fatalf("usage = %#v, want nil", res.Usage)
		}
		wantMeta := ProviderMetadata{"openrouter": map[string]any{"answers": map[string]any{"q": map[string]any{}}}}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("metadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
		if res.Response.ModelID != "" {
			t.Fatalf("modelID = %q, want empty", res.Response.ModelID)
		}
	})

	t.Run("maps refusal answers", func(t *testing.T) {
		p, _ := newTestDecisionProvider(t, ProviderSettings{}, `{"answers":{"q":{"type":"refusal"}}}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.14", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))}},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !reflect.DeepEqual(res.Answers, map[string]DecisionAnswer{"q": {Type: DecisionAnswerRefusal}}) {
			t.Fatalf("answers = %#v", res.Answers)
		}
		wantMeta := ProviderMetadata{"openrouter": map[string]any{"answers": map[string]any{"q": map[string]any{}}}}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("metadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
	})

	t.Run("exposes annotations, confidence, and detailed usage accounting in metadata", func(t *testing.T) {
		p, _ := newTestDecisionProvider(t, ProviderSettings{}, `{
			"answers": { "q": { "type": "noul", "noul": 0.95, "confidence": 0.9 } },
			"annotations": [
				{
					"type": "url_citation",
					"url_citation": { "url": "https://example.com", "title": "Example" }
				}
			],
			"usage": {
				"input_tokens": 10,
				"output_tokens": 2,
				"cost": 0.00001,
				"cost_details": {
					"upstream_inference_cost": 0.000008,
					"upstream_inference_prompt_cost": 0.000006,
					"upstream_inference_completions_cost": 0.000002,
					"server_tool_cost": 0
				},
				"input_tokens_details": { "cached_tokens": 4 },
				"is_byok": true
			}
		}`)
		res, err := newDecisionModel(p, "parallel/decisions-fast", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))}},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if res.Usage == nil || *res.Usage.InputTokens != 10 || *res.Usage.OutputTokens != 2 {
			t.Fatalf("usage = %#v", res.Usage)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"answers": map[string]any{"q": map[string]any{"confidence": 0.9}},
				"annotations": []any{
					map[string]any{
						"type":         "url_citation",
						"url_citation": map[string]any{"url": "https://example.com", "title": "Example"},
					},
				},
				"usage": map[string]any{
					"cost": 0.00001,
					"costDetails": map[string]any{
						"upstreamInferenceCost":            0.000008,
						"upstreamInferencePromptCost":      0.000006,
						"upstreamInferenceCompletionsCost": 0.000002,
						"serverToolCost":                   0.0,
					},
					"inputTokensDetails": map[string]any{"cachedTokens": int64(4)},
					"isByok":             true,
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("metadata =\n%#v\nwant:\n%#v", res.ProviderMetadata, wantMeta)
		}
	})

	t.Run("omits empty annotations and null cost details from metadata", func(t *testing.T) {
		p, _ := newTestDecisionProvider(t, ProviderSettings{}, `{
			"answers": { "q": { "type": "noul", "noul": 0.5 } },
			"annotations": [],
			"usage": {
				"input_tokens": 10,
				"output_tokens": 2,
				"cost_details": { "upstream_inference_cost": null }
			}
		}`)
		res, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
			State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
			Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))}},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		wantMeta := ProviderMetadata{"openrouter": map[string]any{"answers": map[string]any{"q": map[string]any{}}}}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("metadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
	})

	t.Run("returns APICallError on failed responses", func(t *testing.T) {
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusBadRequest, `{"error":{"message":"Bad model","code":400}}`), nil
			},
		}
		p, _ := newTestDecisionProvider(t, ProviderSettings{Fetch: f}, "")
		_, err := newDecisionModel(p, "nope/nope", DecisionOptions{}).DoEvaluate(t.Context(), DecisionCallOptions{
			RawState:  "x",
			Questions: testDecisionQuestions(),
		})
		apiErr, ok := errors.AsType[*APICallError](err)
		if !ok || apiErr.StatusCode != http.StatusBadRequest || !strings.Contains(apiErr.Message, "Bad model") {
			t.Fatalf("expected 400 APICallError with 'Bad model', got %T: %v", err, err)
		}
	})

	t.Run("rejects invalid response payloads with InvalidResponseDataError", func(t *testing.T) {
		badPayloads := []string{
			`{}`,
			`{"answers":{"q":{"type":"unknown"}}}`,
			`{"answers":{"q":{"type":"noul"}}}`,
			`{"answers":{"q":{"type":"choice"}}}`,
			`{"answers":{"q":{"type":"score"}}}`,
			`{"answers":{"q":{"type":"box","box":{"top":0.1}}}}`,
			`{"answers":{"q":{"type":"choice","choice":"a","probabilities":{"a":null}}}}`,
			`{"answers":{"q":{"type":"score","score":1,"legend":{"0":123}}}}`,
		}
		for _, payload := range badPayloads {
			p, _ := newTestDecisionProvider(t, ProviderSettings{}, payload)
			_, err := newDecisionModel(p, "typesafe/jev-1.13", DecisionOptions{}).DoDecide(t.Context(), DecisionCallOptions{
				State:     []DecisionStatePart{DecisionTextPart{Text: "x"}},
				Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{Instructions: new(StringDecisionInput("Is it?"))}},
			})
			if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
				t.Fatalf("payload %s: expected InvalidResponseDataError, got %T: %v", payload, err, err)
			}
		}
	})
}
