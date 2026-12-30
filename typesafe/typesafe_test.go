package typesafe

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"
)

type fetchFunc func(*http.Request) (*http.Response, error)

func (f fetchFunc) Do(r *http.Request) (*http.Response, error) { return f(r) }

type recordedRequest struct {
	Method string
	URL    string
	Header http.Header
	Body   []byte
}

type recorder struct {
	requests []recordedRequest
	respond  func(*http.Request) *http.Response
}

func (rc *recorder) Do(r *http.Request) (*http.Response, error) {
	body, _ := io.ReadAll(r.Body)
	rc.requests = append(rc.requests, recordedRequest{
		Method: r.Method,
		URL:    r.URL.String(),
		Header: r.Header.Clone(),
		Body:   body,
	})
	return rc.respond(r), nil
}

func jsonResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

var minimalOptions = DecisionCallOptions{
	State: []StatePart{TextStatePart{Text: "The request used the configured endpoint."}},
	Questions: map[string]Question{
		"configured": BooleanQuestion{Instructions: ptr(StringInput("Did the request use the configured endpoint?"))},
	},
}

const minimalResponse = `{"model":"jev-latest","answers":{"configured":{"type":"noul","noul":1}}}`

func ptr[T any](v T) *T { return &v }

func TestProviderDecisionCapability(t *testing.T) {
	model := TypeSafeAI.DecisionModel("jev-latest")
	if model.Provider() != "typesafe.decision" {
		t.Fatalf("provider = %q", model.Provider())
	}
	if model.ModelID() != "jev-latest" {
		t.Fatalf("modelID = %q", model.ModelID())
	}
	want := []QuestionType{QuestionTypeChoice, QuestionTypeScore, QuestionTypeBoolean, QuestionTypeBox}
	got := model.SupportedQuestionTypes()
	if len(got) != len(want) {
		t.Fatalf("supported question types = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("supported question types = %v", got)
		}
	}
}

func TestProviderUnsupportedFactories(t *testing.T) {
	p := CreateTypeSafeAI(ProviderSettings{APIKey: "k"})
	for name, call := range map[string]func() (any, error){
		"languageModel":  func() (any, error) { return p.LanguageModel("unknown") },
		"embeddingModel": func() (any, error) { return p.EmbeddingModel("unknown") },
		"imageModel":     func() (any, error) { return p.ImageModel("unknown") },
	} {
		if _, err := call(); err == nil {
			t.Fatalf("%s: expected error", name)
		} else if nsErr, ok := errors.AsType[*NoSuchModelError](err); !ok {
			t.Fatalf("%s: expected *NoSuchModelError, got %T", name, err)
		} else if nsErr.ModelID != "unknown" {
			t.Fatalf("%s: model ID = %q", name, nsErr.ModelID)
		}
	}
}

func TestProviderBaseURL(t *testing.T) {
	cases := []struct {
		name     string
		explicit string
		env      string
		want     string
	}{
		{"default", "", "", "https://api.typesafe.ai/v1/systemone"},
		{"env trailing slash trimmed", "", "https://proxy.example/v1/", "https://proxy.example/v1/systemone"},
		{"explicit wins over env", "https://option.example/v1/", "https://environment.example/v1", "https://option.example/v1/systemone"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("TYPESAFE_AI_BASE_URL", tc.env)
			rc := &recorder{respond: func(*http.Request) *http.Response {
				return jsonResponse(200, minimalResponse)
			}}
			p := CreateTypeSafeAI(ProviderSettings{BaseURL: tc.explicit, APIKey: "test-api-key", Fetch: rc})
			if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); err != nil {
				t.Fatal(err)
			}
			if len(rc.requests) != 1 {
				t.Fatalf("requests = %d", len(rc.requests))
			}
			if rc.requests[0].URL != tc.want {
				t.Fatalf("url = %q, want %q", rc.requests[0].URL, tc.want)
			}
		})
	}
}

func TestProviderLazyAPIKey(t *testing.T) {
	rc := &recorder{respond: func(*http.Request) *http.Response {
		return jsonResponse(200, minimalResponse)
	}}
	p := CreateTypeSafeAI(ProviderSettings{Fetch: rc})
	t.Setenv("TYPESAFE_AI_API_KEY", "environment-key")
	if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); err != nil {
		t.Fatal(err)
	}
	if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer environment-key" {
		t.Fatalf("authorization = %q", got)
	}
}

func TestProviderExplicitAPIKeyWinsOverEnv(t *testing.T) {
	t.Setenv("TYPESAFE_AI_API_KEY", "environment-key")
	rc := &recorder{respond: func(*http.Request) *http.Response {
		return jsonResponse(200, minimalResponse)
	}}
	p := CreateTypeSafeAI(ProviderSettings{APIKey: "explicit-key", Fetch: rc})
	if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); err != nil {
		t.Fatal(err)
	}
	if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer explicit-key" {
		t.Fatalf("authorization = %q", got)
	}
}

// TestProviderDefaultVarConfiguredFromEnv exercises the package-level
// TypeSafeAI provider built with zero settings: its key comes from the
// environment at call time.
func TestProviderDefaultVarConfiguredFromEnv(t *testing.T) {
	t.Setenv("TYPESAFE_AI_API_KEY", "default-env-key")
	if err := TypeSafeAI.Err(); err != nil {
		t.Fatalf("TypeSafeAI.Err() = %v", err)
	}
}

func TestProviderMissingAPIKey(t *testing.T) {
	t.Setenv("TYPESAFE_AI_API_KEY", "")
	rc := &recorder{respond: func(*http.Request) *http.Response {
		return jsonResponse(200, minimalResponse)
	}}
	p := CreateTypeSafeAI(ProviderSettings{Fetch: rc})
	if err := p.Err(); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("Err() = %v", err)
	}
	if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("DoDecide err = %v", err)
	}
	if len(rc.requests) != 0 {
		t.Fatalf("requests = %d, want 0", len(rc.requests))
	}
}

func TestProviderAPIKeyResolver(t *testing.T) {
	t.Run("rotates per request and works without static key", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		rc := &recorder{respond: func(*http.Request) *http.Response {
			return jsonResponse(200, minimalResponse)
		}}
		calls := 0
		p := CreateTypeSafeAI(ProviderSettings{
			Fetch: rc,
			APIKeyResolver: func(ctx context.Context) (string, error) {
				calls++
				return fmt.Sprintf("rotated-key-%d", calls), nil
			},
		})
		if err := p.Err(); err != nil {
			t.Fatalf("Err() = %v, want nil", err)
		}
		model := p.DecisionModel("jev-latest")
		for i := 1; i <= 2; i++ {
			if _, err := model.DoDecide(t.Context(), minimalOptions); err != nil {
				t.Fatalf("call %d: %v", i, err)
			}
			want := fmt.Sprintf("Bearer rotated-key-%d", i)
			if got := rc.requests[i-1].Header.Get("Authorization"); got != want {
				t.Fatalf("call %d authorization = %q, want %q", i, got, want)
			}
		}
		if calls != 2 {
			t.Fatalf("resolver calls = %d, want 2", calls)
		}
	})

	t.Run("overrides static APIKey and env", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "env-key")
		rc := &recorder{respond: func(*http.Request) *http.Response {
			return jsonResponse(200, minimalResponse)
		}}
		p := CreateTypeSafeAI(ProviderSettings{
			APIKey: "static-key",
			Fetch:  rc,
			APIKeyResolver: func(context.Context) (string, error) {
				return "resolved-key", nil
			},
		})
		if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); err != nil {
			t.Fatal(err)
		}
		if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer resolved-key" {
			t.Fatalf("authorization = %q, want Bearer resolved-key", got)
		}
	})

	t.Run("propagates resolver error before HTTP", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		rc := &recorder{respond: func(*http.Request) *http.Response {
			return jsonResponse(200, minimalResponse)
		}}
		sentinel := errors.New("vault unavailable")
		p := CreateTypeSafeAI(ProviderSettings{
			Fetch: rc,
			APIKeyResolver: func(context.Context) (string, error) {
				return "", sentinel
			},
		})
		_, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions)
		if !errors.Is(err, sentinel) {
			t.Fatalf("err = %v, want wrapped %v", err, sentinel)
		}
		if len(rc.requests) != 0 {
			t.Fatalf("requests = %d, want 0", len(rc.requests))
		}
	})

	t.Run("short-circuits pre-canceled context before calling resolver", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		rc := &recorder{respond: func(*http.Request) *http.Response {
			return jsonResponse(200, minimalResponse)
		}}
		resolverCalls := 0
		p := CreateTypeSafeAI(ProviderSettings{
			Fetch: rc,
			APIKeyResolver: func(ctx context.Context) (string, error) {
				resolverCalls++
				return "should-not-be-called", nil
			},
		})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := p.DecisionModel("jev-latest").DoDecide(ctx, minimalOptions)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if resolverCalls != 0 {
			t.Fatalf("resolverCalls = %d, want 0", resolverCalls)
		}
		if len(rc.requests) != 0 {
			t.Fatalf("requests = %d, want 0", len(rc.requests))
		}
	})

	t.Run("propagates in-flight context cancellation from resolver before HTTP", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		rc := &recorder{respond: func(*http.Request) *http.Response {
			return jsonResponse(200, minimalResponse)
		}}
		ctx, cancel := context.WithCancel(t.Context())
		resolverCalls := 0
		p := CreateTypeSafeAI(ProviderSettings{
			Fetch: rc,
			APIKeyResolver: func(ctx context.Context) (string, error) {
				resolverCalls++
				cancel()
				return "", ctx.Err()
			},
		})
		_, err := p.DecisionModel("jev-latest").DoDecide(ctx, minimalOptions)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if resolverCalls != 1 {
			t.Fatalf("resolverCalls = %d, want 1", resolverCalls)
		}
		if len(rc.requests) != 0 {
			t.Fatalf("requests = %d, want 0", len(rc.requests))
		}
	})

	t.Run("empty or whitespace resolved key returns ErrMissingAPIKey", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		for _, empty := range []string{"", "   \t\n"} {
			rc := &recorder{respond: func(*http.Request) *http.Response {
				return jsonResponse(200, minimalResponse)
			}}
			p := CreateTypeSafeAI(ProviderSettings{
				Fetch: rc,
				APIKeyResolver: func(context.Context) (string, error) {
					return empty, nil
				},
			})
			_, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions)
			if !errors.Is(err, ErrMissingAPIKey) {
				t.Fatalf("key %q: err = %v, want ErrMissingAPIKey", empty, err)
			}
			if len(rc.requests) != 0 {
				t.Fatalf("key %q: requests = %d, want 0", empty, len(rc.requests))
			}
		}
	})

	t.Run("explicit provider Authorization header bypasses resolver", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		for _, headerKey := range []string{"Authorization", "authorization"} {
			rc := &recorder{respond: func(*http.Request) *http.Response {
				return jsonResponse(200, minimalResponse)
			}}
			calls := 0
			p := CreateTypeSafeAI(ProviderSettings{
				Fetch:   rc,
				Headers: http.Header{headerKey: {"Bearer provider-auth"}},
				APIKeyResolver: func(context.Context) (string, error) {
					calls++
					return "should-not-be-used", nil
				},
			})
			if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), minimalOptions); err != nil {
				t.Fatalf("headerKey %q: %v", headerKey, err)
			}
			if calls != 0 {
				t.Fatalf("headerKey %q: resolver calls = %d, want 0", headerKey, calls)
			}
			if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer provider-auth" {
				t.Fatalf("headerKey %q: authorization = %q", headerKey, got)
			}
		}
	})

	t.Run("explicit per-call Authorization header bypasses resolver", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		for _, headerKey := range []string{"Authorization", "authorization"} {
			rc := &recorder{respond: func(*http.Request) *http.Response {
				return jsonResponse(200, minimalResponse)
			}}
			calls := 0
			p := CreateTypeSafeAI(ProviderSettings{
				Fetch: rc,
				APIKeyResolver: func(context.Context) (string, error) {
					calls++
					return "should-not-be-used", nil
				},
			})
			opts := minimalOptions
			opts.Headers = http.Header{headerKey: {"Bearer call-auth"}}
			if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), opts); err != nil {
				t.Fatalf("headerKey %q: %v", headerKey, err)
			}
			if calls != 0 {
				t.Fatalf("headerKey %q: resolver calls = %d, want 0", headerKey, calls)
			}
			if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer call-auth" {
				t.Fatalf("headerKey %q: authorization = %q", headerKey, got)
			}
		}
	})

	t.Run("empty or whitespace Authorization header value bypasses resolver", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		for _, tc := range []struct {
			name   string
			values []string
		}{
			{"empty string", []string{""}},
			{"whitespace", []string{"   "}},
		} {
			for _, scope := range []string{"provider", "per-call"} {
				t.Run(scope+"/"+tc.name, func(t *testing.T) {
					rc := &recorder{respond: func(*http.Request) *http.Response {
						return jsonResponse(200, minimalResponse)
					}}
					calls := 0
					settings := ProviderSettings{
						Fetch: rc,
						APIKeyResolver: func(context.Context) (string, error) {
							calls++
							return "should-not-be-used", nil
						},
					}
					opts := minimalOptions
					if scope == "provider" {
						settings.Headers = http.Header{"Authorization": tc.values}
					} else {
						opts.Headers = http.Header{"Authorization": tc.values}
					}
					p := CreateTypeSafeAI(settings)
					if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), opts); err != nil {
						t.Fatal(err)
					}
					if calls != 0 {
						t.Fatalf("resolver calls = %d, want 0", calls)
					}
					if got := rc.requests[0].Header.Values("Authorization"); !slices.Equal(got, tc.values) {
						t.Fatalf("Authorization values = %q, want %q", got, tc.values)
					}
				})
			}
		}
	})

	t.Run("nil or empty-slice Authorization header preserves resolved auth", func(t *testing.T) {
		t.Setenv("TYPESAFE_AI_API_KEY", "")
		for _, tc := range []struct {
			name   string
			values []string
		}{
			{"nil slice", nil},
			{"empty slice", []string{}},
		} {
			for _, scope := range []string{"provider", "per-call"} {
				t.Run(scope+"/"+tc.name, func(t *testing.T) {
					rc := &recorder{respond: func(*http.Request) *http.Response {
						return jsonResponse(200, minimalResponse)
					}}
					calls := 0
					settings := ProviderSettings{
						Fetch: rc,
						APIKeyResolver: func(context.Context) (string, error) {
							calls++
							return "resolved-key", nil
						},
					}
					opts := minimalOptions
					if scope == "provider" {
						settings.Headers = http.Header{"Authorization": tc.values}
					} else {
						opts.Headers = http.Header{"Authorization": tc.values}
					}
					p := CreateTypeSafeAI(settings)
					if _, err := p.DecisionModel("jev-latest").DoDecide(t.Context(), opts); err != nil {
						t.Fatal(err)
					}
					if calls != 1 {
						t.Fatalf("resolver calls = %d, want 1", calls)
					}
					if got := rc.requests[0].Header.Get("Authorization"); got != "Bearer resolved-key" {
						t.Fatalf("Authorization = %q, want Bearer resolved-key", got)
					}
				})
			}
		}
	})
}
