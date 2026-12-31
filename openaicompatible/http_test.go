package openaicompatible

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"
)

type recordingFetcher struct {
	mu        sync.Mutex
	requests  []*http.Request
	responses []*http.Response
	errors    []error
	calls     int
}

func (f *recordingFetcher) Do(req *http.Request) (*http.Response, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, cloneRequest(req))
	idx := f.calls
	f.calls++
	var err error
	if idx < len(f.errors) {
		err = f.errors[idx]
	}
	var resp *http.Response
	if idx < len(f.responses) {
		resp = f.responses[idx]
	}
	return resp, err
}

func cloneRequest(req *http.Request) *http.Request {
	clone := req.Clone(req.Context())
	clone.Header = req.Header.Clone()
	if req.Body != nil {
		body, _ := io.ReadAll(req.Body)
		_ = req.Body.Close()
		req.Body = io.NopCloser(strings.NewReader(string(body)))
		clone.Body = io.NopCloser(strings.NewReader(string(body)))
	}
	return clone
}

func response(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{"X-Request-Id": []string{"resp-id"}}, Body: io.NopCloser(strings.NewReader(body))}
}

func TestHTTPHeadersURLAndRequestID(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL:     "https://example.test/v1/",
		Name:        "acme",
		APIKey:      "secret",
		Headers:     http.Header{"Authorization": []string{"Bearer override"}, "X-Provider": []string{"provider"}},
		QueryParams: map[string]string{"a": "1", "b": "2"},
		Fetch:       f,
		GenerateID:  func() string { return "req-id" },
		Retry:       &RetryOptions{MaxRetries: 0},
	}).(*openAICompatibleProvider)
	perCall := http.Header{"Authorization": []string{"Bearer per-call"}, "X-Provider": []string{"call"}}
	_, err := p.executeJSON(context.Background(), endpointEmbeddings, []byte(`{}`), perCall)
	if err != nil {
		t.Fatalf("executeJSON error = %v", err)
	}
	req := f.requests[0]
	if req.URL.String() != "https://example.test/v1/embeddings?a=1&b=2" {
		t.Fatalf("URL = %q", req.URL.String())
	}
	if got := req.Header.Get("Authorization"); got != "Bearer per-call" {
		t.Fatalf("Authorization = %q", got)
	}
	if got := req.Header.Get("X-Provider"); got != "call" {
		t.Fatalf("X-Provider = %q", got)
	}
	if got := req.Header.Get("User-Agent"); got != "ai-sdk-go-openai-compatible/"+Version {
		t.Fatalf("User-Agent = %q", got)
	}
	if got := req.Header.Get("x-request-id"); got != "req-id" {
		t.Fatalf("x-request-id = %q", got)
	}
}

func TestHTTPProviderHeaderCanOverrideAuthorization(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", APIKey: "secret", Headers: http.Header{"Authorization": []string{"custom"}}, Fetch: f, Retry: &RetryOptions{MaxRetries: 0}}).(*openAICompatibleProvider)
	_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("executeJSON error = %v", err)
	}
	if got := f.requests[0].Header.Get("Authorization"); got != "custom" {
		t.Fatalf("Authorization = %q", got)
	}
}

func TestHTTPDefaultClientTransportAndRetryDefaults(t *testing.T) {
	client := defaultHTTPClient()
	transport, ok := client.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("transport type = %T", client.Transport)
	}
	if transport.MaxIdleConns != 100 || transport.MaxIdleConnsPerHost != 20 || transport.IdleConnTimeout != 90*time.Second || transport.TLSHandshakeTimeout != 10*time.Second || transport.ExpectContinueTimeout != time.Second || transport.ResponseHeaderTimeout != 2*time.Minute {
		t.Fatalf("transport defaults do not match Anthropic defaults: %+v", transport)
	}
	retry := defaultRetryOptions(nil)
	if retry.MaxRetries != 2 || retry.BaseDelay != 200*time.Millisecond || retry.MaxDelay != 2*time.Second || !retry.Jitter {
		t.Fatalf("retry defaults = %+v", retry)
	}
}

func TestHTTPRetryNetwork429And5xx(t *testing.T) {
	for name, tc := range map[string]struct {
		responses []*http.Response
		errors    []error
	}{
		"network": {responses: []*http.Response{nil, response(200, `{}`)}, errors: []error{errors.New("net"), nil}},
		"429":     {responses: []*http.Response{response(429, `{"error":{"message":"slow"}}`), response(200, `{}`)}},
		"5xx":     {responses: []*http.Response{response(500, `{"error":{"message":"down"}}`), response(200, `{}`)}},
	} {
		t.Run(name, func(t *testing.T) {
			f := &recordingFetcher{responses: tc.responses, errors: tc.errors}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond}}).(*openAICompatibleProvider)
			_, err := p.executeJSON(context.Background(), endpointCompletions, []byte(`{}`), nil)
			if err != nil {
				t.Fatalf("executeJSON error = %v", err)
			}
			if f.calls != 2 {
				t.Fatalf("calls = %d, want 2", f.calls)
			}
		})
	}
}

func TestHTTPRetryAfterAndContextCancellation(t *testing.T) {
	headerDate := time.Now().Add(-time.Second).UTC().Format(http.TimeFormat)
	for _, value := range []string{"0", headerDate} {
		if _, ok := retryAfterDelay(value); !ok {
			t.Fatalf("Retry-After %q was not parsed", value)
		}
	}
	f := &recordingFetcher{responses: []*http.Response{response(500, `{"error":{"message":"down"}}`)}}
	f.responses[0].Header.Set("Retry-After", "10")
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Hour, MaxDelay: time.Hour}}).(*openAICompatibleProvider)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := p.executeJSON(ctx, endpointCompletions, []byte(`{}`), nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want context.Canceled", err)
	}
}

func TestHTTPNilFetcherResponse(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{nil}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}}).(*openAICompatibleProvider)
	_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
	apiErr := new(APICallError)
	if !errors.As(err, &apiErr) || !apiErr.Retryable || apiErr.Message != "fetcher returned nil response and nil error" {
		t.Fatalf("error = %#v", err)
	}
}

func TestHTTPBodyLimits(t *testing.T) {
	t.Run("success truncated", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, "abcd")}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}, MaxResponseBodyBytes: 3}).(*openAICompatibleProvider)
		_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
		apiErr := new(APICallError)
		if !errors.As(err, &apiErr) || !apiErr.Truncated || string(apiErr.Body) != "abc" || apiErr.Retryable {
			t.Fatalf("error = %#v", err)
		}
	})
	t.Run("error truncated", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(400, "abcdef")}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}, MaxErrorResponseBytes: 3}).(*openAICompatibleProvider)
		_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
		apiErr := new(APICallError)
		if !errors.As(err, &apiErr) || !apiErr.Truncated || string(apiErr.Body) != "abc" {
			t.Fatalf("error = %#v", err)
		}
	})
}

func TestHTTPResponseHeadersAreCloned(t *testing.T) {
	headers := http.Header{"X-Test": []string{"before"}}
	f := &recordingFetcher{responses: []*http.Response{{StatusCode: 200, Header: headers, Body: io.NopCloser(strings.NewReader(`{}`))}}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}}).(*openAICompatibleProvider)
	resp, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("executeJSON error = %v", err)
	}
	headers.Set("X-Test", "after")
	if got := resp.Headers.Get("X-Test"); got != "before" {
		t.Fatalf("cloned header = %q", got)
	}
}

func TestRequestURLReplacesBaseURLQuery(t *testing.T) {
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1?old=1", Name: "acme", QueryParams: map[string]string{"new": "2"}}).(*openAICompatibleProvider)
	got, err := p.requestURL(endpointImageGenerations)
	if err != nil {
		t.Fatal(err)
	}
	u, err := url.Parse(got)
	if err != nil {
		t.Fatal(err)
	}
	if u.Query().Get("old") != "" || u.Query().Get("new") != "2" {
		t.Fatalf("query = %q", u.RawQuery)
	}
}

func TestHTTPDynamicAPIKeyAndHeadersResolver(t *testing.T) {
	t.Run("APIKeyResolver precedence and layering order", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test/v1",
			Name:    "acme",
			APIKey:  "static-key",
			APIKeyResolver: func(context.Context) (string, error) {
				return "dynamic-key", nil
			},
			Headers: http.Header{
				"X-Layer":  []string{"static"},
				"X-Static": []string{"s"},
			},
			HeadersResolver: func(context.Context) (http.Header, error) {
				return http.Header{
					"X-Layer":   []string{"dynamic"},
					"X-Dynamic": []string{"d"},
				}, nil
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)

		_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), http.Header{
			"X-Layer": []string{"per-call"},
		})
		if err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		req := f.requests[0]
		if got := req.Header.Get("Authorization"); got != "Bearer dynamic-key" {
			t.Fatalf("Authorization = %q, want Bearer dynamic-key", got)
		}
		if got := req.Header.Get("X-Static"); got != "s" {
			t.Fatalf("X-Static = %q, want s", got)
		}
		if got := req.Header.Get("X-Dynamic"); got != "d" {
			t.Fatalf("X-Dynamic = %q, want d", got)
		}
		if got := req.Header.Get("X-Layer"); got != "per-call" {
			t.Fatalf("X-Layer = %q, want per-call", got)
		}
		if got := req.Header.Get("User-Agent"); got != "ai-sdk-go-openai-compatible/"+Version {
			t.Fatalf("User-Agent = %q", got)
		}
	})

	t.Run("empty APIKeyResolver omits Authorization even when static APIKey is set", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test/v1",
			Name:    "acme",
			APIKey:  "static-key",
			APIKeyResolver: func(context.Context) (string, error) {
				return "", nil
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)

		if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil); err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		if got := f.requests[0].Header.Get("Authorization"); got != "" {
			t.Fatalf("Authorization = %q, want empty", got)
		}
	})

	t.Run("rotating credentials across retries in buffered and stream", func(t *testing.T) {
		for _, stream := range []bool{false, true} {
			name := "buffered"
			if stream {
				name = "stream"
			}
			t.Run(name, func(t *testing.T) {
				f := &recordingFetcher{
					responses: []*http.Response{
						response(500, `{"error":{"message":"retry"}}`),
						response(200, `{}`),
					},
				}
				attempt := 0
				p := CreateOpenAICompatible(ProviderSettings{
					BaseURL: "https://example.test/v1",
					Name:    "acme",
					APIKeyResolver: func(context.Context) (string, error) {
						attempt++
						if attempt == 1 {
							return "tok-1", nil
						}
						return "tok-2", nil
					},
					HeadersResolver: func(context.Context) (http.Header, error) {
						if attempt == 1 {
							return http.Header{"X-Attempt": []string{"1"}}, nil
						}
						return http.Header{"X-Attempt": []string{"2"}}, nil
					},
					Fetch: f,
					Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
				}).(*openAICompatibleProvider)

				if stream {
					resp, err := p.executeStream(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
					if err != nil {
						t.Fatalf("executeStream error = %v", err)
					}
					_ = resp.Body.Close()
				} else {
					if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil); err != nil {
						t.Fatalf("executeJSON error = %v", err)
					}
				}
				if f.calls != 2 {
					t.Fatalf("calls = %d, want 2", f.calls)
				}
				if got := f.requests[0].Header.Get("Authorization"); got != "Bearer tok-1" {
					t.Fatalf("attempt 1 Authorization = %q, want Bearer tok-1", got)
				}
				if got := f.requests[1].Header.Get("Authorization"); got != "Bearer tok-2" {
					t.Fatalf("attempt 2 Authorization = %q, want Bearer tok-2", got)
				}
				if got := f.requests[0].Header.Get("X-Attempt"); got != "1" {
					t.Fatalf("attempt 1 X-Attempt = %q, want 1", got)
				}
				if got := f.requests[1].Header.Get("X-Attempt"); got != "2" {
					t.Fatalf("attempt 2 X-Attempt = %q, want 2", got)
				}
			})
		}
	})

	t.Run("resolver errors fail immediately without retry", func(t *testing.T) {
		keySentinel := errors.New("key vault unavailable")
		hdrSentinel := errors.New("header signer unavailable")

		for _, tc := range []struct {
			name    string
			keyFn   APIKeyResolver
			hdrFn   HeadersResolver
			wantErr error
		}{
			{
				name:    "api key resolver error",
				keyFn:   func(context.Context) (string, error) { return "", keySentinel },
				wantErr: keySentinel,
			},
			{
				name:    "headers resolver error",
				hdrFn:   func(context.Context) (http.Header, error) { return nil, hdrSentinel },
				wantErr: hdrSentinel,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				keyCalls := 0
				hdrCalls := 0
				f := &recordingFetcher{}
				var wrappedKey APIKeyResolver
				if tc.keyFn != nil {
					wrappedKey = func(ctx context.Context) (string, error) {
						keyCalls++
						return tc.keyFn(ctx)
					}
				}
				var wrappedHdr HeadersResolver
				if tc.hdrFn != nil {
					wrappedHdr = func(ctx context.Context) (http.Header, error) {
						hdrCalls++
						return tc.hdrFn(ctx)
					}
				}
				p := CreateOpenAICompatible(ProviderSettings{
					BaseURL:         "https://example.test/v1",
					Name:            "acme",
					APIKeyResolver:  wrappedKey,
					HeadersResolver: wrappedHdr,
					Fetch:           f,
					Retry:           &RetryOptions{MaxRetries: 3, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
				}).(*openAICompatibleProvider)

				_, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("executeJSON err = %v, want %v", err, tc.wantErr)
				}
				_, err = p.executeStream(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("executeStream err = %v, want %v", err, tc.wantErr)
				}
				if f.calls != 0 {
					t.Fatalf("fetch calls = %d, want 0", f.calls)
				}
				if tc.keyFn != nil && keyCalls != 2 {
					t.Fatalf("keyCalls = %d, want 2 (1 per call, no retries)", keyCalls)
				}
				if tc.hdrFn != nil && hdrCalls != 2 {
					t.Fatalf("hdrCalls = %d, want 2 (1 per call, no retries)", hdrCalls)
				}
			})
		}
	})

	t.Run("non-canonical user-agent preserved on provider headers and request with APIKeyResolver", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				return "dyn-key", nil
			},
			Headers: http.Header{
				"user-agent": []string{"custom-agent/2.0"},
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)

		if got := p.headers.Get("User-Agent"); got != "custom-agent/2.0" {
			t.Fatalf("p.headers.Get(User-Agent) = %q, want custom-agent/2.0", got)
		}
		if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil); err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		if got := f.requests[0].Header.Get("User-Agent"); got != "custom-agent/2.0" {
			t.Fatalf("request User-Agent = %q, want custom-agent/2.0", got)
		}
		if got := f.requests[0].Header.Get("Authorization"); got != "Bearer dyn-key" {
			t.Fatalf("request Authorization = %q, want Bearer dyn-key", got)
		}
	})

	t.Run("static Authorization header wins without invoking APIKeyResolver", func(t *testing.T) {
		resolverCalls := 0
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				resolverCalls++
				return "dyn-key", nil
			},
			Headers: http.Header{
				"authorization": []string{"Custom static-token"},
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)

		if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil); err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		if resolverCalls != 0 {
			t.Fatalf("APIKeyResolver called %d times, want 0 when static Authorization is set", resolverCalls)
		}
		if got := f.requests[0].Header.Get("Authorization"); got != "Custom static-token" {
			t.Fatalf("Authorization = %q, want Custom static-token", got)
		}
	})

	t.Run("per-call nil User-Agent restores defaultUserAgent", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{}`)}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://example.test/v1",
			Name:    "acme",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		}).(*openAICompatibleProvider)

		if _, err := p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), http.Header{"User-Agent": nil}); err != nil {
			t.Fatalf("executeJSON error = %v", err)
		}
		if got := f.requests[0].Header.Get("User-Agent"); got != defaultUserAgent {
			t.Fatalf("User-Agent = %q, want %q", got, defaultUserAgent)
		}
	})
}

func TestHTTPDoesNotRetryContextErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "context.Canceled", err: context.Canceled},
		{name: "context.DeadlineExceeded", err: context.DeadlineExceeded},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if shouldRetry(nil, tc.err) {
				t.Fatalf("shouldRetry(nil, %v) = true, want false", tc.err)
			}
			for _, stream := range []bool{false, true} {
				mode := "buffered"
				if stream {
					mode = "stream"
				}
				t.Run(mode, func(t *testing.T) {
					f := &recordingFetcher{errors: []error{tc.err, tc.err, tc.err}}
					p := CreateOpenAICompatible(ProviderSettings{
						BaseURL: "https://example.test/v1",
						Name:    "acme",
						Fetch:   f,
						Retry:   &RetryOptions{MaxRetries: 3, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
					}).(*openAICompatibleProvider)

					var err error
					if stream {
						_, err = p.executeStream(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
					} else {
						_, err = p.executeJSON(context.Background(), endpointChatCompletions, []byte(`{}`), nil)
					}
					if !errors.Is(err, tc.err) {
						t.Fatalf("err = %v, want %v", err, tc.err)
					}
					if f.calls != 1 {
						t.Fatalf("fetch calls = %d, want 1 (no retries on %v)", f.calls, tc.err)
					}
				})
			}
		})
	}
}
