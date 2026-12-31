package openaicompatible

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/cookiejar"
	"net/url"
	"strings"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (fn roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

func TestImageUsageReporting(t *testing.T) {
	t.Run("generation reports full usage and ignores unknown fields", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"b64_json":"aW1n"}],"usage":{"input_tokens":12,"output_tokens":34,"total_tokens":46,"input_tokens_details":{"text_tokens":10,"image_tokens":2}}}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "sunset", N: 1})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if res.Usage == nil || res.Usage.InputTokens == nil || *res.Usage.InputTokens != 12 ||
			res.Usage.OutputTokens == nil || *res.Usage.OutputTokens != 34 ||
			res.Usage.TotalTokens == nil || *res.Usage.TotalTokens != 46 {
			t.Fatalf("usage = %#v, want 12/34/46", res.Usage)
		}
	})

	t.Run("edit reports usage", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"b64_json":"ZWRpdA=="}],"usage":{"input_tokens":50,"output_tokens":20,"total_tokens":70}}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "add clouds",
			N:      1,
			Files:  []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if res.Usage == nil || *res.Usage.InputTokens != 50 || *res.Usage.OutputTokens != 20 || *res.Usage.TotalTokens != 70 {
			t.Fatalf("usage = %#v, want 50/20/70", res.Usage)
		}
	})

	t.Run("omitted usage leaves Usage nil", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[{"b64_json":"aW1n"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "sunset", N: 1})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if res.Usage != nil {
			t.Fatalf("usage = %#v, want nil", res.Usage)
		}
	})

	t.Run("partial usage preserves nil omitted fields", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[{"b64_json":"aW1n"}],"usage":{"total_tokens":99}}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "sunset", N: 1})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if res.Usage == nil || res.Usage.InputTokens != nil || res.Usage.OutputTokens != nil || res.Usage.TotalTokens == nil || *res.Usage.TotalTokens != 99 {
			t.Fatalf("usage = %#v, want nil/nil/99", res.Usage)
		}
	})
}

func TestImageOptionsNormalization(t *testing.T) {
	t.Run("generation normalizes camelCase keys and passes through snake_case and arbitrary options", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[{"b64_json":"aW1n"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "draw",
			N:      1,
			ProviderOptions: ProviderOptions{
				"acme": map[string]any{
					"outputFormat":      "webp",
					"outputCompression": 80,
					"quality":           "high",
					"background":        "transparent",
					"custom_vendor_key": "keep-me",
				},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		body := decodeRequestBody(t, res.Request.Body)
		if body["output_format"] != "webp" || body["output_compression"].(float64) != 80 ||
			body["quality"] != "high" || body["background"] != "transparent" || body["custom_vendor_key"] != "keep-me" {
			t.Fatalf("body = %#v", body)
		}
		for _, forbidden := range []string{"outputFormat", "outputCompression", "response_format"} {
			if _, ok := body[forbidden]; ok {
				t.Fatalf("unexpected key %q in body: %#v", forbidden, body)
			}
		}
	})

	t.Run("edit normalizes camelCase keys without forcing response_format", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[{"b64_json":"aW1n"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			N:      1,
			Files:  []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
			ProviderOptions: ProviderOptions{
				"acme": map[string]any{
					"outputFormat":      "jpeg",
					"outputCompression": 90,
					"responseFormat":    "b64_json",
				},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		fields := res.Request.FormFields
		if fields["output_format"][0] != "jpeg" || fields["output_compression"][0] != "90" || fields["response_format"][0] != "b64_json" {
			t.Fatalf("formFields = %#v", fields)
		}
		for _, forbidden := range []string{"outputFormat", "outputCompression", "responseFormat"} {
			if _, ok := fields[forbidden]; ok {
				t.Fatalf("unexpected camelCase field %q in formFields: %#v", forbidden, fields)
			}
		}
	})

	t.Run("nil snake_case does not block camelCase normalization in same namespace", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"b64_json":"aW1n"}]}`),
			response(200, `{"data":[{"b64_json":"aW1n"}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		opts := ProviderOptions{
			"acme": map[string]any{
				"output_format": nil,
				"outputFormat":  "webp",
			},
		}

		genRes, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "draw",
			N:               1,
			ProviderOptions: opts,
		})
		if err != nil {
			t.Fatalf("generation DoGenerate error = %v", err)
		}
		body := decodeRequestBody(t, genRes.Request.Body)
		if body["output_format"] != "webp" {
			t.Fatalf("generation body output_format = %#v, want webp", body["output_format"])
		}
		if _, ok := body["outputFormat"]; ok {
			t.Fatalf("unexpected outputFormat in generation body: %#v", body)
		}

		editRes, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "edit",
			N:               1,
			Files:           []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
			ProviderOptions: opts,
		})
		if err != nil {
			t.Fatalf("edit DoGenerate error = %v", err)
		}
		if got := editRes.Request.FormFields["output_format"]; len(got) != 1 || got[0] != "webp" {
			t.Fatalf("edit formFields output_format = %#v, want [webp]", got)
		}
		if _, ok := editRes.Request.FormFields["outputFormat"]; ok {
			t.Fatalf("unexpected outputFormat in edit formFields: %#v", editRes.Request.FormFields)
		}
	})

	t.Run("camelCase namespace overrides kebab-case namespace after per-namespace normalization", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"b64_json":"aW1n"}]}`),
			response(200, `{"data":[{"b64_json":"aW1n"}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme-provider", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		opts := ProviderOptions{
			"acme-provider": map[string]any{"output_format": "png"},
			"acmeProvider":  map[string]any{"outputFormat": "webp"},
		}

		genRes, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "draw",
			N:               1,
			ProviderOptions: opts,
		})
		if err != nil {
			t.Fatalf("generation DoGenerate error = %v", err)
		}
		body := decodeRequestBody(t, genRes.Request.Body)
		if body["output_format"] != "webp" {
			t.Fatalf("generation body output_format = %#v, want webp", body["output_format"])
		}
		if _, ok := body["outputFormat"]; ok {
			t.Fatalf("unexpected outputFormat in generation body: %#v", body)
		}

		editRes, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "edit",
			N:               1,
			Files:           []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
			ProviderOptions: opts,
		})
		if err != nil {
			t.Fatalf("edit DoGenerate error = %v", err)
		}
		if got := editRes.Request.FormFields["output_format"]; len(got) != 1 || got[0] != "webp" {
			t.Fatalf("edit formFields output_format = %#v, want [webp]", got)
		}
		if _, ok := editRes.Request.FormFields["outputFormat"]; ok {
			t.Fatalf("unexpected outputFormat in edit formFields: %#v", editRes.Request.FormFields)
		}
	})
}

func TestImageDownloadRejectsHTTPSDowngradeRedirects(t *testing.T) {
	t.Run("edit input URL download with custom Fetcher blocks HTTPS to HTTP downgrade without retrying", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"http://cdn.test/insecure.png"}}, Body: io.NopCloser(strings.NewReader(""))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Files: []ImageFile{{Type: "url", URL: "https://cdn.test/secure.png"}},
		})
		if err == nil || !strings.Contains(err.Error(), "openaicompatible: redirect from HTTPS to HTTP was blocked") {
			t.Fatalf("error = %v, want HTTPS->HTTP downgrade blocked", err)
		}
		if f.calls != 1 {
			t.Fatalf("fetch calls = %d, want 1 (must not retry downgrade block)", f.calls)
		}
	})

	t.Run("edit input URL download with http.Client blocks HTTPS to HTTP downgrade", func(t *testing.T) {
		calls := 0
		client := &http.Client{
			Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				calls++
				if req.URL.String() == "https://cdn.test/secure.png" {
					return &http.Response{
						StatusCode: http.StatusFound,
						Header:     http.Header{"Location": []string{"http://cdn.test/insecure.png"}},
						Body:       io.NopCloser(strings.NewReader("")),
						Request:    req,
					}, nil
				}
				t.Fatalf("unexpected follow-up request to %s", req.URL)
				return nil, nil
			}),
		}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: client, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Files: []ImageFile{{Type: "url", URL: "https://cdn.test/secure.png"}},
		})
		if err == nil || !strings.Contains(err.Error(), "openaicompatible: redirect from HTTPS to HTTP was blocked") {
			t.Fatalf("error = %v, want HTTPS->HTTP downgrade blocked", err)
		}
		if calls != 1 {
			t.Fatalf("transport calls = %d, want 1", calls)
		}
	})

	t.Run("response URL download with custom Fetcher blocks HTTPS to HTTP downgrade", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://api.test/files/1.png"}]}`),
			{StatusCode: http.StatusTemporaryRedirect, Header: http.Header{"Location": []string{"http://api.test/files/1.png"}}, Body: io.NopCloser(strings.NewReader(""))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if err == nil || !strings.Contains(err.Error(), "openaicompatible: redirect from HTTPS to HTTP was blocked") {
			t.Fatalf("error = %v, want HTTPS->HTTP downgrade blocked", err)
		}
		if f.calls != 2 {
			t.Fatalf("fetch calls = %d, want 2 (1 POST + 1 GET, no retry)", f.calls)
		}
	})

	t.Run("response URL download with http.Client blocks HTTPS to HTTP downgrade", func(t *testing.T) {
		calls := 0
		client := &http.Client{
			Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				calls++
				if req.Method == http.MethodPost {
					return response(200, `{"data":[{"url":"https://api.test/files/1.png"}]}`), nil
				}
				if req.URL.String() == "https://api.test/files/1.png" {
					return &http.Response{
						StatusCode: http.StatusMovedPermanently,
						Header:     http.Header{"Location": []string{"http://cdn.test/files/1.png"}},
						Body:       io.NopCloser(strings.NewReader("")),
						Request:    req,
					}, nil
				}
				t.Fatalf("unexpected request to %s", req.URL)
				return nil, nil
			}),
		}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: client, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if err == nil || !strings.Contains(err.Error(), "openaicompatible: redirect from HTTPS to HTTP was blocked") {
			t.Fatalf("error = %v, want HTTPS->HTTP downgrade blocked", err)
		}
		if calls != 2 {
			t.Fatalf("transport calls = %d, want 2", calls)
		}
	})
}

func TestImageDownloadRedirectHeaderStrippingAndSameOrigin(t *testing.T) {
	t.Run("custom Fetcher strips headers across cross-origin redirect even when bounced back", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://api.test/start.png"}]}`),
			{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"/same-origin.png"}}, Body: io.NopCloser(strings.NewReader(""))},
			{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"https://cdn.test/hop1.png"}}, Body: io.NopCloser(strings.NewReader(""))},
			{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"https://api.test/final.png"}}, Body: io.NopCloser(strings.NewReader(""))},
			{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("final-bytes"))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.test/v1",
			Name:    "acme",
			APIKey:  "secret",
			Headers: http.Header{"X-Provider": []string{"prov"}},
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		res, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:  "draw",
			Headers: http.Header{"X-Call": []string{"call"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(f.requests) != 5 {
			t.Fatalf("requests = %d, want 5", len(f.requests))
		}
		// Hop 0 (same-origin start) and Hop 1 (relative same-origin redirect) keep headers.
		for _, idx := range []int{1, 2} {
			h := f.requests[idx].Header
			if h.Get("Authorization") != "Bearer secret" || h.Get("X-Provider") != "prov" || h.Get("X-Call") != "call" {
				t.Fatalf("request %d (%s) lost same-origin headers: %#v", idx, f.requests[idx].URL, h)
			}
		}
		// Hop 2 (cross-origin CDN) and Hop 3 (bounced back to api.test) must NOT carry auth/custom headers.
		for _, idx := range []int{3, 4} {
			h := f.requests[idx].Header
			if h.Get("User-Agent") == "" {
				t.Fatalf("request %d (%s) missing User-Agent", idx, f.requests[idx].URL)
			}
			if h.Get("Authorization") != "" || h.Get("X-Provider") != "" || h.Get("X-Call") != "" {
				t.Fatalf("request %d (%s) leaked headers after cross-origin hop: %#v", idx, f.requests[idx].URL, h)
			}
		}
		if !bytes.Equal(res.ImageBytes[0], []byte("final-bytes")) {
			t.Fatalf("imageBytes = %q, want final-bytes", res.ImageBytes[0])
		}
		if res.Images[0] != base64.StdEncoding.EncodeToString([]byte("final-bytes")) {
			t.Fatalf("images[0] = %q", res.Images[0])
		}
	})

	t.Run("http.Client strips custom headers across A->B->C multi-hop cross-origin redirect", func(t *testing.T) {
		var seen []*http.Request
		client := &http.Client{
			Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				seen = append(seen, cloneRequest(req))
				if req.Method == http.MethodPost {
					return response(200, `{"data":[{"url":"https://api.test/a.png"}]}`), nil
				}
				switch req.URL.String() {
				case "https://api.test/a.png":
					return &http.Response{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"https://cdn.test/b.png"}}, Body: io.NopCloser(strings.NewReader("")), Request: req}, nil
				case "https://cdn.test/b.png":
					return &http.Response{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{"https://cdn.test/c.png"}}, Body: io.NopCloser(strings.NewReader("")), Request: req}, nil
				case "https://cdn.test/c.png":
					return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("ok-bytes")), Request: req}, nil
				default:
					return nil, fmt.Errorf("unexpected url %s", req.URL)
				}
			}),
		}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.test/v1",
			Name:    "acme",
			APIKey:  "secret",
			Headers: http.Header{"X-Provider": []string{"prov"}},
			Fetch:   client,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		res, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:  "draw",
			Headers: http.Header{"X-Call": []string{"call"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(seen) != 4 {
			t.Fatalf("seen requests = %d, want 4", len(seen))
		}
		// Initial same-origin GET has auth + custom headers.
		if seen[1].Header.Get("Authorization") != "Bearer secret" || seen[1].Header.Get("X-Provider") != "prov" {
			t.Fatalf("seen[1] headers = %#v", seen[1].Header)
		}
		// Both cross-origin hops (b.png and c.png on cdn.test) must have auth & custom headers stripped.
		for _, idx := range []int{2, 3} {
			h := seen[idx].Header
			if h.Get("User-Agent") == "" {
				t.Fatalf("seen[%d] missing User-Agent", idx)
			}
			if h.Get("Authorization") != "" || h.Get("X-Provider") != "" || h.Get("X-Call") != "" {
				t.Fatalf("seen[%d] (%s) leaked headers: %#v", idx, seen[idx].URL, h)
			}
		}
		if !bytes.Equal(res.ImageBytes[0], []byte("ok-bytes")) {
			t.Fatalf("imageBytes = %q, want ok-bytes", res.ImageBytes[0])
		}
	})
}

func TestImageDownloadSchemeLimitsAndMaxBodyBytes(t *testing.T) {
	t.Run("disallowed scheme rejected without calling fetch", func(t *testing.T) {
		f := &recordingFetcher{}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Files: []ImageFile{{Type: "url", URL: "file:///etc/passwd"}},
		})
		if err == nil || !errors.Is(err, errUnsupportedImageScheme) {
			t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
		}
		if f.calls != 0 {
			t.Fatalf("fetch calls = %d, want 0", f.calls)
		}
	})

	t.Run("redirect loop capped at 10 hops", func(t *testing.T) {
		responses := make([]*http.Response, 0, 12)
		for i := range 12 {
			responses = append(responses, &http.Response{
				StatusCode: http.StatusFound,
				Header:     http.Header{"Location": []string{fmt.Sprintf("https://cdn.test/hop-%d", i+1)}},
				Body:       io.NopCloser(strings.NewReader("")),
			})
		}
		f := &recordingFetcher{responses: responses}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 1}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Files: []ImageFile{{Type: "url", URL: "https://cdn.test/hop-0"}},
		})
		if err == nil || !errors.Is(err, errTooManyRedirects) {
			t.Fatalf("error = %v, want errTooManyRedirects", err)
		}
		if f.calls != 11 {
			t.Fatalf("fetch calls = %d, want 11 (initial + 10 hops, no retries)", f.calls)
		}
	})

	t.Run("download enforces MaxResponseBodyBytes", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.test/big.png"}]}`),
			{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader(strings.Repeat("x", 128)))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL:              "https://api.test",
			Name:                 "acme",
			Fetch:                f,
			Retry:                &RetryOptions{MaxRetries: 0},
			MaxResponseBodyBytes: 64,
		})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		apiErr, ok := errors.AsType[*APICallError](err)
		if !ok || !apiErr.Truncated || len(apiErr.Body) != 64 {
			t.Fatalf("error = %#v, want truncated APICallError at 64 bytes", err)
		}
	})
}

func TestImageEditMultipartDynamicCredentials(t *testing.T) {
	t.Run("resolves fresh credentials per retry attempt", func(t *testing.T) {
		keyAttempts := 0
		hdrAttempts := 0
		f := &recordingFetcher{responses: []*http.Response{
			response(500, `{"error":{"message":"transient"}}`),
			response(200, `{"data":[{"b64_json":"ZWRpdA=="}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				keyAttempts++
				return fmt.Sprintf("tok-%d", keyAttempts), nil
			},
			HeadersResolver: func(context.Context) (http.Header, error) {
				hdrAttempts++
				return http.Header{"X-Attempt": []string{fmt.Sprintf("hdr-%d", hdrAttempts)}}, nil
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 1},
		})
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if len(f.requests) != 2 {
			t.Fatalf("requests = %d, want 2", len(f.requests))
		}
		if f.requests[0].Header.Get("Authorization") != "Bearer tok-1" || f.requests[0].Header.Get("X-Attempt") != "hdr-1" {
			t.Fatalf("attempt 1 headers = %#v", f.requests[0].Header)
		}
		if f.requests[1].Header.Get("Authorization") != "Bearer tok-2" || f.requests[1].Header.Get("X-Attempt") != "hdr-2" {
			t.Fatalf("attempt 2 headers = %#v", f.requests[1].Header)
		}
	})

	t.Run("resolver error fails immediately without retry", func(t *testing.T) {
		resolverErr := errors.New("token vault down")
		resolverCalls := 0
		f := &recordingFetcher{}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				resolverCalls++
				return "", resolverErr
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 2},
		})
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
		})
		if !errors.Is(err, resolverErr) {
			t.Fatalf("error = %v, want %v", err, resolverErr)
		}
		if resolverCalls != 1 || f.calls != 0 {
			t.Fatalf("resolverCalls=%d fetchCalls=%d, want 1/0", resolverCalls, f.calls)
		}
	})
}

func TestImageDownloadCookieJarIsolation(t *testing.T) {
	jar, err := cookiejar.New(nil)
	if err != nil {
		t.Fatalf("cookiejar.New error = %v", err)
	}
	apiURL, err := url.Parse("https://api.example.com/v1/images/generations")
	if err != nil {
		t.Fatalf("url.Parse error = %v", err)
	}
	cdnURL, err := url.Parse("https://cdn.example.com/final.png")
	if err != nil {
		t.Fatalf("url.Parse error = %v", err)
	}
	otherURL, err := url.Parse("https://other.test/final.png")
	if err != nil {
		t.Fatalf("url.Parse error = %v", err)
	}
	jar.SetCookies(apiURL, []*http.Cookie{
		{Name: "domain_sess", Value: "secret-domain", Domain: "example.com", Path: "/"},
		{Name: "host_sess", Value: "secret-host", Path: "/"},
	})
	jar.SetCookies(otherURL, []*http.Cookie{
		{Name: "other_sess", Value: "secret-other", Path: "/"},
	})

	var seen []*http.Request
	client := &http.Client{
		Jar: jar,
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			seen = append(seen, cloneRequest(req))
			if req.Method == http.MethodPost {
				return response(200, `{"data":[{"url":"https://api.example.com/img/start.png"}]}`), nil
			}
			switch req.URL.String() {
			case "https://api.example.com/img/start.png":
				return &http.Response{
					StatusCode: http.StatusFound,
					Header: http.Header{
						"Location":   []string{"https://cdn.example.com/final.png"},
						"Set-Cookie": []string{"poison_start=bad; Path=/"},
					},
					Body:    io.NopCloser(strings.NewReader("")),
					Request: req,
				}, nil
			case "https://cdn.example.com/final.png":
				return &http.Response{
					StatusCode: http.StatusFound,
					Header: http.Header{
						"Location":   []string{"https://other.test/final.png"},
						"Set-Cookie": []string{"poison_cdn=worse; Path=/"},
					},
					Body:    io.NopCloser(strings.NewReader("")),
					Request: req,
				}, nil
			case "https://other.test/final.png":
				return &http.Response{
					StatusCode: http.StatusOK,
					Header: http.Header{
						"Content-Type": []string{"image/png"},
						"Set-Cookie":   []string{"poison_other=worst; Path=/"},
					},
					Body:    io.NopCloser(strings.NewReader("clean-bytes")),
					Request: req,
				}, nil
			default:
				return nil, fmt.Errorf("unexpected url %s", req.URL)
			}
		}),
	}

	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://api.example.com/v1",
		Name:    "acme",
		Fetch:   client,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	res, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if !bytes.Equal(res.ImageBytes[0], []byte("clean-bytes")) {
		t.Fatalf("imageBytes = %q, want clean-bytes", res.ImageBytes[0])
	}
	if len(seen) != 4 {
		t.Fatalf("requests = %d, want 4", len(seen))
	}
	// Sanity-check: API POST itself used the caller's cookie jar.
	if seen[0].Header.Get("Cookie") == "" {
		t.Fatalf("expected API POST to send jar cookies, got empty Cookie header")
	}
	// None of the image download GETs (initial or cross-origin redirects) may carry cookies.
	for _, idx := range []int{1, 2, 3} {
		if cookie := seen[idx].Header.Get("Cookie"); cookie != "" {
			t.Fatalf("download request %d (%s) leaked Cookie header %q", idx, seen[idx].URL, cookie)
		}
	}
	// None of the Set-Cookie responses from image hosts may poison the caller's jar.
	for _, checkURL := range []*url.URL{apiURL, cdnURL, otherURL} {
		for _, c := range jar.Cookies(checkURL) {
			if strings.HasPrefix(c.Name, "poison_") {
				t.Fatalf("image host poisoned caller jar for %s with cookie %s=%s", checkURL, c.Name, c.Value)
			}
		}
	}
}

func TestImageDownloadRejectsEmptyHostnamePortOnlyURLs(t *testing.T) {
	// Port-only URLs parse cleanly in net/url with u.Host != "" and u.Hostname() == "",
	// exercising isAllowedImageScheme directly; empty bracket hosts (https://[]:443/...)
	// may be rejected by net/url.Parse or isAllowedImageScheme depending on Go version.
	directCases := []struct {
		raw            string
		wantSchemeOnly bool
	}{
		{raw: "http://:8080/internal", wantSchemeOnly: true},
		{raw: "https://:443/internal", wantSchemeOnly: true},
		{raw: "https://[]:443/internal", wantSchemeOnly: false},
	}

	for _, tc := range directCases {
		t.Run("direct edit input URL rejected: "+tc.raw, func(t *testing.T) {
			f := &recordingFetcher{}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
			_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
				Files: []ImageFile{{Type: "url", URL: tc.raw}},
			})
			if err == nil {
				t.Fatalf("expected error for %q, got nil", tc.raw)
			}
			if tc.wantSchemeOnly && !errors.Is(err, errUnsupportedImageScheme) {
				t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
			}
			if f.calls != 0 {
				t.Fatalf("fetch calls = %d, want 0", f.calls)
			}
		})

		t.Run("direct response URL rejected: "+tc.raw, func(t *testing.T) {
			f := &recordingFetcher{responses: []*http.Response{
				response(200, fmt.Sprintf(`{"data":[{"url":%q}]}`, tc.raw)),
			}}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
			_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
			if err == nil {
				t.Fatalf("expected error for %q, got nil", tc.raw)
			}
			if tc.wantSchemeOnly && !errors.Is(err, errUnsupportedImageScheme) {
				t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
			}
			if f.calls != 1 {
				t.Fatalf("fetch calls = %d, want 1 (only POST, zero GETs)", f.calls)
			}
		})
	}

	redirectCases := []struct {
		name           string
		startURL       string
		location       string
		wantSchemeOnly bool
	}{
		{name: "http port-only", startURL: "http://cdn.test/start.png", location: "http://:8080/internal", wantSchemeOnly: true},
		{name: "https port-only", startURL: "https://cdn.test/start.png", location: "https://:443/internal", wantSchemeOnly: true},
		{name: "https empty bracket host", startURL: "https://cdn.test/start.png", location: "https://[]:443/internal", wantSchemeOnly: false},
	}
	for _, tc := range redirectCases {
		t.Run("custom Fetcher redirect rejected: "+tc.name, func(t *testing.T) {
			f := &recordingFetcher{responses: []*http.Response{
				{StatusCode: http.StatusFound, Header: http.Header{"Location": []string{tc.location}}, Body: io.NopCloser(strings.NewReader(""))},
			}}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 2}})
			_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
				Files: []ImageFile{{Type: "url", URL: tc.startURL}},
			})
			if err == nil {
				t.Fatalf("expected error for redirect to %q, got nil", tc.location)
			}
			if tc.wantSchemeOnly {
				if !errors.Is(err, errUnsupportedImageScheme) {
					t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
				}
			} else if !errors.Is(err, errUnsupportedImageScheme) && !errors.Is(err, errInvalidRedirectURL) {
				t.Fatalf("error = %v, want errUnsupportedImageScheme or errInvalidRedirectURL", err)
			}
			if f.calls != 1 {
				t.Fatalf("fetch calls = %d, want 1 (no follow-up and no retry)", f.calls)
			}
		})

		t.Run("http.Client redirect rejected: "+tc.name, func(t *testing.T) {
			calls := 0
			client := &http.Client{
				Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					calls++
					if req.URL.String() == tc.startURL {
						return &http.Response{
							StatusCode: http.StatusFound,
							Header:     http.Header{"Location": []string{tc.location}},
							Body:       io.NopCloser(strings.NewReader("")),
							Request:    req,
						}, nil
					}
					t.Fatalf("unexpected follow-up request to %s", req.URL)
					return nil, nil
				}),
			}
			maxRetries := 2
			if !tc.wantSchemeOnly {
				maxRetries = 0
			}
			p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: client, Retry: &RetryOptions{MaxRetries: maxRetries}})
			_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
				Files: []ImageFile{{Type: "url", URL: tc.startURL}},
			})
			if err == nil {
				t.Fatalf("expected error for redirect to %q, got nil", tc.location)
			}
			if tc.wantSchemeOnly && !errors.Is(err, errUnsupportedImageScheme) {
				t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
			}
			if calls != 1 {
				t.Fatalf("transport calls = %d, want 1 (no follow-up)", calls)
			}
		})
	}
}

func TestImageDownloadRedirectLimitParity(t *testing.T) {
	t.Run("http.Client allows 10 redirects and succeeds on 11th request", func(t *testing.T) {
		getCalls := 0
		client := &http.Client{
			Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodPost {
					return response(200, `{"data":[{"url":"https://cdn.test/hop-0"}]}`), nil
				}
				getCalls++
				if getCalls <= 10 {
					return &http.Response{
						StatusCode: http.StatusFound,
						Header:     http.Header{"Location": []string{fmt.Sprintf("https://cdn.test/hop-%d", getCalls)}},
						Body:       io.NopCloser(strings.NewReader("")),
						Request:    req,
					}, nil
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"image/png"}},
					Body:       io.NopCloser(strings.NewReader("hop-10-ok")),
					Request:    req,
				}, nil
			}),
		}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: client, Retry: &RetryOptions{MaxRetries: 1}})
		res, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if getCalls != 11 {
			t.Fatalf("GET calls = %d, want 11 (initial + 10 redirects)", getCalls)
		}
		if !bytes.Equal(res.ImageBytes[0], []byte("hop-10-ok")) {
			t.Fatalf("imageBytes = %q, want hop-10-ok", res.ImageBytes[0])
		}
	})

	t.Run("http.Client rejects 11 redirects with errTooManyRedirects without retry", func(t *testing.T) {
		getCalls := 0
		client := &http.Client{
			Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodPost {
					return response(200, `{"data":[{"url":"https://cdn.test/hop-0"}]}`), nil
				}
				getCalls++
				return &http.Response{
					StatusCode: http.StatusFound,
					Header:     http.Header{"Location": []string{fmt.Sprintf("https://cdn.test/hop-%d", getCalls)}},
					Body:       io.NopCloser(strings.NewReader("")),
					Request:    req,
				}, nil
			}),
		}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: client, Retry: &RetryOptions{MaxRetries: 2}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if !errors.Is(err, errTooManyRedirects) {
			t.Fatalf("error = %v, want errTooManyRedirects", err)
		}
		if getCalls != 11 {
			t.Fatalf("GET calls = %d, want 11 (initial + 10 hops, rejected before 11th hop with no retry)", getCalls)
		}
	})

	t.Run("custom Fetcher allows 10 redirects and succeeds on 11th request", func(t *testing.T) {
		responses := make([]*http.Response, 0, 12)
		responses = append(responses, response(200, `{"data":[{"url":"https://cdn.test/hop-0"}]}`))
		for i := range 10 {
			responses = append(responses, &http.Response{
				StatusCode: http.StatusFound,
				Header:     http.Header{"Location": []string{fmt.Sprintf("https://cdn.test/hop-%d", i+1)}},
				Body:       io.NopCloser(strings.NewReader("")),
			})
		}
		responses = append(responses, &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"image/png"}},
			Body:       io.NopCloser(strings.NewReader("fetcher-hop-10-ok")),
		})
		f := &recordingFetcher{responses: responses}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		res, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if f.calls != 12 {
			t.Fatalf("fetch calls = %d, want 12 (1 POST + 11 GETs)", f.calls)
		}
		if !bytes.Equal(res.ImageBytes[0], []byte("fetcher-hop-10-ok")) {
			t.Fatalf("imageBytes = %q, want fetcher-hop-10-ok", res.ImageBytes[0])
		}
	})
}

func TestImageDownloadCallerCheckRedirectNotRetried(t *testing.T) {
	sentinel := errors.New("policy blocked redirect host")
	getCalls := 0
	client := &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return sentinel
		},
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodPost {
				return response(200, `{"data":[{"url":"https://cdn.test/start.png"}]}`), nil
			}
			getCalls++
			return &http.Response{
				StatusCode: http.StatusFound,
				Header:     http.Header{"Location": []string{"https://cdn.test/next.png"}},
				Body:       io.NopCloser(strings.NewReader("")),
				Request:    req,
			}, nil
		}),
	}
	p := CreateOpenAICompatible(ProviderSettings{
		BaseURL: "https://api.test",
		Name:    "acme",
		Fetch:   client,
		Retry:   &RetryOptions{MaxRetries: 2},
	})
	_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
	if !errors.Is(err, sentinel) {
		t.Fatalf("error = %v, want errors.Is(_, %v)", err, sentinel)
	}
	if getCalls != 1 {
		t.Fatalf("GET calls = %d, want 1 (caller CheckRedirect error must not be retried)", getCalls)
	}
}

func TestParseImageResponseUpfrontValidationBeforeDownloading(t *testing.T) {
	t.Run("disallowed scheme at item 1 makes zero GET calls for item 0", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.test/a.png"},{"url":"file:///etc/passwd"}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if !errors.Is(err, errUnsupportedImageScheme) {
			t.Fatalf("error = %v, want errUnsupportedImageScheme", err)
		}
		if f.calls != 1 {
			t.Fatalf("fetch calls = %d, want 1 (only POST, zero GETs)", f.calls)
		}
	})

	t.Run("invalid base64 at item 1 makes zero GET calls for item 0", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.test/a.png"},{"b64_json":"not!valid!base64"}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://api.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("error = %T (%v), want InvalidResponseDataError", err, err)
		}
		if f.calls != 1 {
			t.Fatalf("fetch calls = %d, want 1 (only POST, zero GETs)", f.calls)
		}
	})
}
