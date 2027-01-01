package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

const testRerankFullResponse = `{
  "id": "gen-rerank-123",
  "model": "cohere/rerank-v3.5",
  "provider": "cohere",
  "results": [
    {
      "index": 1,
      "relevance_score": 0.98,
      "document": { "text": "Berlin is the capital of Germany." }
    },
    {
      "index": 0,
      "relevance_score": 0.12,
      "document": { "text": "Paris is the capital of France." }
    }
  ],
  "usage": {
    "search_units": 1,
    "total_tokens": 150,
    "cost": 0.00002
  }
}`

const testRerankMinimalResponse = `{
  "model": "cohere/rerank-v3.5",
  "results": [
    { "index": 0, "relevance_score": 0.9 }
  ]
}`

func newTestOpenRouterProvider(settings ProviderSettings) *openRouterProvider {
	return CreateOpenRouter(settings).(*openRouterProvider)
}

func TestRerankModelMetadata(t *testing.T) {
	t.Parallel()

	p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key"})
	model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{})

	if got := model.ModelID(); got != "cohere/rerank-v3.5" {
		t.Fatalf("ModelID() = %q, want %q", got, "cohere/rerank-v3.5")
	}
	if got := model.Provider(); got != "openrouter.reranking" {
		t.Fatalf("Provider() = %q, want %q", got, "openrouter.reranking")
	}
}

func TestRerankResponseMappingAndFullMetadata(t *testing.T) {
	t.Parallel()

	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			if req.Method != http.MethodPost {
				t.Fatalf("method = %s, want POST", req.Method)
			}
			if req.URL.Path != "/api/v1/rerank" {
				t.Fatalf("path = %q, want /api/v1/rerank", req.URL.Path)
			}
			if got := req.Header.Get("X-Custom-Header"); got != "custom-val" {
				t.Fatalf("X-Custom-Header = %q, want custom-val", got)
			}
			resp := jsonResp(http.StatusOK, testRerankFullResponse)
			resp.Header.Set("X-Request-ID", "req-999")
			return resp, nil
		},
	}

	p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
	model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{})

	res, err := model.DoRerank(t.Context(), RerankOptions{
		Query: "What is the capital of Germany?",
		Documents: TextDocuments(
			"Paris is the capital of France.",
			"Berlin is the capital of Germany.",
		),
		Headers: http.Header{"X-Custom-Header": {"custom-val"}},
	})
	if err != nil {
		t.Fatalf("DoRerank() error = %v", err)
	}

	wantRanking := []RankedDocument{
		{Index: 1, RelevanceScore: 0.98},
		{Index: 0, RelevanceScore: 0.12},
	}
	if !reflect.DeepEqual(res.Ranking, wantRanking) {
		t.Fatalf("Ranking = %#v, want %#v", res.Ranking, wantRanking)
	}

	wantMeta := ProviderMetadata{
		"openrouter": map[string]any{
			"provider": "cohere",
			"usage": map[string]any{
				"searchUnits": float64(1),
				"totalTokens": 150,
				"cost":        0.00002,
			},
		},
	}
	if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
		t.Fatalf("ProviderMetadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
	}

	if res.Response.ID != "gen-rerank-123" {
		t.Fatalf("Response.ID = %q, want gen-rerank-123", res.Response.ID)
	}
	if res.Response.ModelID != "cohere/rerank-v3.5" {
		t.Fatalf("Response.ModelID = %q, want cohere/rerank-v3.5", res.Response.ModelID)
	}
	if res.Response.Headers.Get("X-Request-ID") != "req-999" {
		t.Fatalf("Response.Headers X-Request-ID = %q, want req-999", res.Response.Headers.Get("X-Request-ID"))
	}
	if string(res.Response.RawBody) != testRerankFullResponse {
		t.Fatalf("Response.RawBody mismatch: %s", string(res.Response.RawBody))
	}
	if res.Response.Timestamp.IsZero() {
		t.Fatal("Response.Timestamp should be non-zero")
	}
	if res.Warnings == nil || len(res.Warnings) != 0 {
		t.Fatalf("Warnings = %#v, want empty non-nil slice", res.Warnings)
	}

	var sent map[string]any
	if err := json.Unmarshal(res.Request.Body, &sent); err != nil {
		t.Fatalf("Request.Body invalid JSON: %v", err)
	}
	if sent["model"] != "cohere/rerank-v3.5" || sent["query"] != "What is the capital of Germany?" {
		t.Fatalf("unexpected Request.Body: %#v", sent)
	}
}

func TestRerankMinimalAndPartialMetadata(t *testing.T) {
	t.Parallel()

	t.Run("minimal response reports empty openrouter metadata", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		res, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
			Query:     "test query",
			Documents: TextDocuments("doc 1"),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}

		wantMeta := ProviderMetadata{"openrouter": map[string]any{}}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("ProviderMetadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
		if res.Response.ID != "" {
			t.Fatalf("Response.ID = %q, want empty", res.Response.ID)
		}
		if res.Response.ModelID != "cohere/rerank-v3.5" {
			t.Fatalf("Response.ModelID = %q, want cohere/rerank-v3.5", res.Response.ModelID)
		}
	})

	t.Run("partial usage omits absent fields and preserves explicit zero", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, `{"model":"cohere/rerank-v3.5","results":[{"index":0,"relevance_score":0.5}],"usage":{"search_units":0,"cost":0.001}}`), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		res, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc 1"),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"usage": map[string]any{
					"searchUnits": float64(0),
					"cost":        0.001,
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("ProviderMetadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
	})
}

func TestRerankRequestBodyOptionsAndProviderRouting(t *testing.T) {
	t.Parallel()

	t.Run("sends query, documents, top_n, user and typed provider routing", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{
			User: "user-123",
			Provider: &RerankingProviderRouting{
				Order:                  []string{"cohere"},
				AllowFallbacks:         new(false),
				RequireParameters:      new(true),
				DataCollection:         DataCollectionDeny,
				ZDR:                    new(true),
				EnforceDistillableText: new(true),
				Only:                   []string{"cohere"},
				Ignore:                 []string{"other"},
				Quantizations:          []Quantization{QuantizationFP16},
				Sort: RerankingProviderSortOptions{
					By:        ProviderSortLatency,
					Partition: "model",
				},
				MaxPrice:               &MaxPrice{Request: "0.001"},
				PreferredMaxLatency:    RerankingPercentileCutoffs{P90: new(1.5)},
				PreferredMinThroughput: 50,
			},
		})

		_, err := model.DoRerank(t.Context(), RerankOptions{
			Query:     "test query",
			Documents: TextDocuments("doc 1", "doc 2", "doc 3"),
			TopN:      new(2),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}

		body := f.bodies[0]
		if body["model"] != "cohere/rerank-v3.5" {
			t.Fatalf("model = %#v", body["model"])
		}
		if body["query"] != "test query" {
			t.Fatalf("query = %#v", body["query"])
		}
		if !reflect.DeepEqual(body["documents"], []any{"doc 1", "doc 2", "doc 3"}) {
			t.Fatalf("documents = %#v", body["documents"])
		}
		if body["top_n"] != float64(2) {
			t.Fatalf("top_n = %#v", body["top_n"])
		}
		if body["user"] != "user-123" {
			t.Fatalf("user = %#v", body["user"])
		}
		wantProvider := map[string]any{
			"order":                    []any{"cohere"},
			"allow_fallbacks":          false,
			"require_parameters":       true,
			"data_collection":          "deny",
			"zdr":                      true,
			"enforce_distillable_text": true,
			"only":                     []any{"cohere"},
			"ignore":                   []any{"other"},
			"quantizations":            []any{"fp16"},
			"sort":                     map[string]any{"by": "latency", "partition": "model"},
			"max_price":                map[string]any{"request": "0.001"},
			"preferred_max_latency":    map[string]any{"p90": 1.5},
			"preferred_min_throughput": float64(50),
		}
		if !reflect.DeepEqual(body["provider"], wantProvider) {
			t.Fatalf("provider = %#v\nwant %#v", body["provider"], wantProvider)
		}
	})

	t.Run("omits top_n when not provided", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		_, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
			Query:     "test query",
			Documents: TextDocuments("doc 1"),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}
		if _, exists := f.bodies[0]["top_n"]; exists {
			t.Fatalf("expected top_n to be omitted, got %#v", f.bodies[0]["top_n"])
		}
	})
}

func TestRerankObjectDocuments(t *testing.T) {
	t.Parallel()

	t.Run("passes native text/image object documents without warnings", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		res, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
			Query: "test query",
			Documents: ObjectDocuments(
				map[string]any{"text": "doc 1"},
				map[string]string{"image": "https://example.com/a.png"},
				RerankDocumentObject{Text: "doc 3", Image: "https://example.com/b.png"},
			),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}
		wantDocs := []any{
			map[string]any{"text": "doc 1"},
			map[string]any{"image": "https://example.com/a.png"},
			map[string]any{"text": "doc 3", "image": "https://example.com/b.png"},
		}
		if !reflect.DeepEqual(f.bodies[0]["documents"], wantDocs) {
			t.Fatalf("documents = %#v, want %#v", f.bodies[0]["documents"], wantDocs)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("expected no warnings, got %#v", res.Warnings)
		}
	})

	t.Run("converts non-native object documents to JSON strings and emits one compatibility warning", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		res, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
			Query: "test query",
			Documents: ObjectDocuments(
				map[string]any{"text": "doc 1"},
				map[string]any{"title": "Doc 2", "body": "content"},
				map[string]any{"text": "doc 3", "image": "https://example.com/a.png"},
				map[string]any{},
				RerankDocumentObject{},
				map[string]any{"text": 123},
				map[string]any{"text": nil},
				map[string]any{"text": "ok", "extra": "nope"},
			),
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}
		wantDocs := []any{
			map[string]any{"text": "doc 1"},
			`{"body":"content","title":"Doc 2"}`,
			map[string]any{"text": "doc 3", "image": "https://example.com/a.png"},
			`{}`,
			`{}`,
			`{"text":123}`,
			`{"text":null}`,
			`{"extra":"nope","text":"ok"}`,
		}
		if !reflect.DeepEqual(f.bodies[0]["documents"], wantDocs) {
			t.Fatalf("documents = %#v\nwant %#v", f.bodies[0]["documents"], wantDocs)
		}
		if len(res.Warnings) != 1 {
			t.Fatalf("len(Warnings) = %d, want 1: %#v", len(res.Warnings), res.Warnings)
		}
		if res.Warnings[0].Type != "compatibility" {
			t.Fatalf("Warning.Type = %q, want compatibility", res.Warnings[0].Type)
		}
		if !strings.Contains(res.Warnings[0].Message, "object documents") {
			t.Fatalf("Warning.Message = %q, expected object documents mention", res.Warnings[0].Message)
		}
	})
}

func TestRerankProviderOptionsReservedKeysAndRoutingMerge(t *testing.T) {
	t.Parallel()

	t.Run("forwards providerOptions.openrouter, protects reserved keys, and shallow-merges provider routing", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{
			APIKey: "test-key",
			Fetch:  f,
			ExtraBody: map[string]any{
				"model":     "clobber-from-provider",
				"query":     "clobber-from-provider",
				"documents": []string{"clobber"},
				"x":         "provider",
				"from_prov": true,
				"provider":  map[string]any{"sort": "price", "zdr": true},
				"user":      "provider-user",
				"top_n":     99,
			},
		})
		model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{
			User: "model-user",
			Provider: &RerankingProviderRouting{
				Order:          []string{"cohere"},
				AllowFallbacks: new(false),
			},
			ExtraBody: map[string]any{
				"model":      "clobber-from-model",
				"x":          "model",
				"from_model": true,
				"provider":   map[string]any{"sort": "latency"},
			},
		})

		_, err := model.DoRerank(t.Context(), RerankOptions{
			Query:     "real query",
			Documents: TextDocuments("real doc"),
			TopN:      new(1),
			ProviderOptions: ProviderOptions{
				"openrouter": {
					"model":        "clobber-from-call",
					"query":        "clobber-from-call",
					"documents":    []string{"clobber"},
					"top_n":        50,
					"user":         "call-user",
					"session_id":   "session-abc",
					"x":            "call",
					"cacheControl": CacheControl{Type: "ephemeral"},
					"provider":     map[string]any{"only": []string{"cohere"}},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}

		body := f.bodies[0]
		if body["model"] != "cohere/rerank-v3.5" {
			t.Fatalf("model clobbered: %#v", body["model"])
		}
		if body["query"] != "real query" {
			t.Fatalf("query clobbered: %#v", body["query"])
		}
		if !reflect.DeepEqual(body["documents"], []any{"real doc"}) {
			t.Fatalf("documents clobbered: %#v", body["documents"])
		}
		if body["top_n"] != float64(1) {
			t.Fatalf("top_n clobbered: %#v", body["top_n"])
		}
		if body["user"] != "call-user" {
			t.Fatalf("user = %#v, want call-user", body["user"])
		}
		if body["session_id"] != "session-abc" {
			t.Fatalf("session_id = %#v, want session-abc", body["session_id"])
		}
		if body["x"] != "call" || body["from_prov"] != true || body["from_model"] != true {
			t.Fatalf("extraBody precedence failed: %#v", body)
		}
		if _, exists := body["cacheControl"]; exists {
			t.Fatalf("cacheControl should be normalized: %#v", body)
		}
		if _, exists := body["cache_control"]; !exists {
			t.Fatalf("cache_control missing after normalization: %#v", body)
		}

		wantProvider := map[string]any{
			"order":           []any{"cohere"},
			"allow_fallbacks": false,
			"zdr":             true,
			"sort":            "latency",
			"only":            []any{"cohere"},
		}
		if !reflect.DeepEqual(body["provider"], wantProvider) {
			t.Fatalf("merged provider = %#v\nwant %#v", body["provider"], wantProvider)
		}
	})

	t.Run("explicit nil runtime provider clears configured routing", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, testRerankMinimalResponse), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{
			Provider: &RerankingProviderRouting{Order: []string{"cohere"}},
		})
		_, err := model.DoRerank(t.Context(), RerankOptions{
			Query:           "q",
			Documents:       TextDocuments("doc 1"),
			ProviderOptions: ProviderOptions{"openrouter": {"provider": nil}},
		})
		if err != nil {
			t.Fatalf("DoRerank() error = %v", err)
		}
		if _, exists := f.bodies[0]["provider"]; exists {
			t.Fatalf("expected provider to be cleared by nil runtime override, got %#v", f.bodies[0]["provider"])
		}
	})
}

func TestRerankEdgeCasesAndErrors(t *testing.T) {
	t.Parallel()

	t.Run("empty text and object documents serialize as empty JSON arrays", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return jsonResp(http.StatusOK, `{"model":"cohere/rerank-v3.5","results":[]}`), nil
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
		model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{})

		for _, docs := range []RerankDocuments{TextDocuments(), ObjectDocuments(), {}} {
			res, err := model.DoRerank(t.Context(), RerankOptions{Query: "q", Documents: docs})
			if err != nil {
				t.Fatalf("DoRerank(%q) error = %v", docs.Type, err)
			}
			if res.Ranking == nil || len(res.Ranking) != 0 {
				t.Fatalf("Ranking = %#v, want empty non-nil slice", res.Ranking)
			}
			if !strings.Contains(string(res.Request.Body), `"documents":[]`) {
				t.Fatalf("Request.Body did not serialize empty documents as []: %s", string(res.Request.Body))
			}
		}
	})

	t.Run("invalid document inputs return InvalidArgumentError", func(t *testing.T) {
		t.Parallel()
		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key"})
		model := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{})

		cases := []RerankDocuments{
			{Type: "text", Values: []any{123}},
			{Type: "binary", Values: []any{"a"}},
			ObjectDocuments(make(chan int)),
		}
		for _, docs := range cases {
			_, err := model.DoRerank(t.Context(), RerankOptions{Query: "q", Documents: docs})
			if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
				t.Fatalf("DoRerank(%#v) err = %T (%v), want InvalidArgumentError", docs, err, err)
			}
		}
	})

	t.Run("nil provider, provider error, and missing model ID", func(t *testing.T) {
		t.Parallel()

		var nilModel *rerankingModel
		if _, err := nilModel.DoRerank(t.Context(), RerankOptions{}); err == nil {
			t.Fatal("expected error for nil model")
		}
		if _, err := newRerankingModel(nil, "m", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{}); err == nil {
			t.Fatal("expected error for nil provider")
		}

		sentinel := errors.New("provider init failed")
		pErr := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key"})
		pErr.err = sentinel
		if _, err := newRerankingModel(pErr, "m", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{}); !errors.Is(err, sentinel) {
			t.Fatalf("err = %v, want %v", err, sentinel)
		}

		p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key"})
		if _, err := newRerankingModel(p, "", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{}); !errors.Is(err, ErrMissingModelID) {
			t.Fatalf("err = %v, want ErrMissingModelID", err)
		}
	})

	t.Run("HTTP errors and 200 error payloads return APICallError", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name   string
			status int
			body   string
		}{
			{
				name:   "http 400 error payload",
				status: http.StatusBadRequest,
				body:   `{"error":{"message":"invalid documents","code":400}}`,
			},
			{
				name:   "http 200 embedded error payload",
				status: http.StatusOK,
				body:   `{"error":{"message":"upstream provider failure","metadata":{"provider_name":"cohere"}}}`,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				f := &fakeFetcher{
					t: t,
					handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
						return jsonResp(tc.status, tc.body), nil
					},
				}
				p := newTestOpenRouterProvider(ProviderSettings{
					APIKey: "test-key",
					Fetch:  f,
					Retry:  &RetryOptions{MaxRetries: 0},
				})
				_, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
					Query:     "q",
					Documents: TextDocuments("doc 1"),
				})
				apiErr, ok := errors.AsType[*APICallError](err)
				if !ok {
					t.Fatalf("err = %T (%v), want *APICallError", err, err)
				}
				if apiErr.StatusCode != tc.status {
					t.Fatalf("StatusCode = %d, want %d", apiErr.StatusCode, tc.status)
				}
			})
		}
	})

	t.Run("invalid response payloads return InvalidResponseDataError", func(t *testing.T) {
		t.Parallel()

		cases := []struct {
			name string
			body string
		}{
			{name: "empty body", body: "   "},
			{name: "malformed json", body: "{not-json"},
			{name: "missing model", body: `{"results":[{"index":0,"relevance_score":0.5}]}`},
			{name: "missing results", body: `{"model":"cohere/rerank-v3.5"}`},
			{name: "null results", body: `{"model":"cohere/rerank-v3.5","results":null}`},
			{name: "missing index", body: `{"model":"cohere/rerank-v3.5","results":[{"relevance_score":0.5}]}`},
			{name: "missing relevance_score", body: `{"model":"cohere/rerank-v3.5","results":[{"index":0}]}`},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				f := &fakeFetcher{
					t: t,
					handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
						return jsonResp(http.StatusOK, tc.body), nil
					},
				}
				p := newTestOpenRouterProvider(ProviderSettings{APIKey: "test-key", Fetch: f})
				_, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(t.Context(), RerankOptions{
					Query:     "q",
					Documents: TextDocuments("doc 1"),
				})
				if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
					t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
				}
			})
		}
	})

	t.Run("respects context cancellation", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				return nil, req.Context().Err()
			},
		}
		p := newTestOpenRouterProvider(ProviderSettings{
			APIKey: "test-key",
			Fetch:  f,
			Retry:  &RetryOptions{MaxRetries: 0},
		})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := newRerankingModel(p, "cohere/rerank-v3.5", RerankingOptions{}).DoRerank(ctx, RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc 1"),
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
	})
}
