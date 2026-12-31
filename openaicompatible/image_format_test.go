package openaicompatible

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

type ctxKey string

type ctxCapturingFetcher struct {
	responses []*http.Response
	requests  []*http.Request
	ctxValues []any
	calls     int
}

func (f *ctxCapturingFetcher) Do(req *http.Request) (*http.Response, error) {
	if err := req.Context().Err(); err != nil {
		return nil, err
	}
	f.requests = append(f.requests, cloneRequest(req))
	f.ctxValues = append(f.ctxValues, req.Context().Value(ctxKey("trace")))
	idx := f.calls
	f.calls++
	return f.responses[idx], nil
}

func TestImageGenerationOmitsResponseFormatByDefault(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[]}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	body := decodeRequestBody(t, result.Request.Body)
	if _, ok := body["response_format"]; ok {
		t.Fatalf("response_format = %#v, want omitted by default", body["response_format"])
	}
}

func TestImageGenerationPassesThroughRequestedResponseFormat(t *testing.T) {
	t.Run("snake_case response_format", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.test/a.png"}]}`),
			{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("png-bytes"))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "draw",
			ProviderOptions: ProviderOptions{"acme": map[string]any{"response_format": "url"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		body := decodeRequestBody(t, result.Request.Body)
		if body["response_format"] != "url" {
			t.Fatalf("response_format = %#v, want url", body["response_format"])
		}
		wantB64 := base64.StdEncoding.EncodeToString([]byte("png-bytes"))
		if len(result.Images) != 1 || result.Images[0] != wantB64 {
			t.Fatalf("images = %#v, want %q", result.Images, wantB64)
		}
		if len(result.ImageBytes) != 1 || !bytes.Equal(result.ImageBytes[0], []byte("png-bytes")) {
			t.Fatalf("imageBytes = %#v, want png-bytes", result.ImageBytes)
		}
	})

	t.Run("camelCase responseFormat normalized", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, `{"data":[{"b64_json":"aW1n"}]}`)}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		result, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "draw",
			ProviderOptions: ProviderOptions{"acme": map[string]any{"responseFormat": "b64_json"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		body := decodeRequestBody(t, result.Request.Body)
		if body["response_format"] != "b64_json" {
			t.Fatalf("response_format = %#v, want b64_json", body["response_format"])
		}
		if _, ok := body["responseFormat"]; ok {
			t.Fatalf("camelCase responseFormat leaked into request body: %#v", body)
		}
		if result.ImageBytes != nil {
			t.Fatalf("ImageBytes = %#v, want nil for all-b64_json response", result.ImageBytes)
		}
	})
}

func TestImageGenerationURLDownloadHonorsCustomFetchAndContext(t *testing.T) {
	f := &ctxCapturingFetcher{responses: []*http.Response{
		response(200, `{"data":[{"url":"https://cdn.test/img.png"}]}`),
		{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("downloaded-image"))},
	}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test/v1", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	ctx := context.WithValue(t.Context(), ctxKey("trace"), "trace-42")
	result, err := p.Image("image-model").DoGenerate(ctx, ImageGenerateOptions{Prompt: "draw", N: 1})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if len(f.requests) != 2 {
		t.Fatalf("requests = %d, want 2", len(f.requests))
	}
	if f.requests[1].Method != http.MethodGet || f.requests[1].URL.String() != "https://cdn.test/img.png" {
		t.Fatalf("download request = %s %s", f.requests[1].Method, f.requests[1].URL)
	}
	if f.ctxValues[1] != "trace-42" {
		t.Fatalf("download ctx value = %v, want trace-42", f.ctxValues[1])
	}
	wantBytes := []byte("downloaded-image")
	wantB64 := base64.StdEncoding.EncodeToString(wantBytes)
	if len(result.Images) != 1 || result.Images[0] != wantB64 {
		t.Fatalf("images = %#v, want [%q]", result.Images, wantB64)
	}
	if len(result.ImageBytes) != 1 || !bytes.Equal(result.ImageBytes[0], wantBytes) {
		t.Fatalf("imageBytes = %#v, want [%q]", result.ImageBytes, wantBytes)
	}
}

func TestImageGenerationMixedResponsesPreserveOrderAndPreferB64JSON(t *testing.T) {
	b64One := base64.StdEncoding.EncodeToString([]byte("raw-one"))
	b64Both := base64.StdEncoding.EncodeToString([]byte("raw-both"))
	f := &recordingFetcher{responses: []*http.Response{
		response(200, `{"data":[`+
			`{"b64_json":"`+b64One+`"},`+
			`{"url":"https://cdn.test/a.png"},`+
			`{"b64_json":"`+b64Both+`","url":"https://cdn.test/ignored.png"},`+
			`{"url":"https://cdn.test/b.png"}`+
			`]}`),
		{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("url-a"))},
		{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("url-b"))},
	}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	result, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw", N: 4})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	// Only 1 POST + 2 GETs (ignored.png must NOT be downloaded).
	if len(f.requests) != 3 {
		t.Fatalf("requests = %d, want 3", len(f.requests))
	}
	if f.requests[1].URL.String() != "https://cdn.test/a.png" || f.requests[2].URL.String() != "https://cdn.test/b.png" {
		t.Fatalf("download URLs = [%s, %s]", f.requests[1].URL, f.requests[2].URL)
	}
	wantBytes := [][]byte{[]byte("raw-one"), []byte("url-a"), []byte("raw-both"), []byte("url-b")}
	if len(result.ImageBytes) != len(wantBytes) || len(result.Images) != len(wantBytes) {
		t.Fatalf("lens = images:%d bytes:%d, want %d", len(result.Images), len(result.ImageBytes), len(wantBytes))
	}
	for i, wb := range wantBytes {
		if !bytes.Equal(result.ImageBytes[i], wb) {
			t.Fatalf("ImageBytes[%d] = %q, want %q", i, result.ImageBytes[i], wb)
		}
		if wantB64 := base64.StdEncoding.EncodeToString(wb); result.Images[i] != wantB64 {
			t.Fatalf("Images[%d] = %q, want %q", i, result.Images[i], wantB64)
		}
	}
}

func TestImageGenerationURLDownloadOriginSafeHeaders(t *testing.T) {
	t.Run("cross-origin strips auth and custom headers", func(t *testing.T) {
		resolverCalls := 0
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.other.test/image.png"}]}`),
			{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("cdn-img"))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.example.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				resolverCalls++
				return "secret-token", nil
			},
			Headers: http.Header{"X-Provider": []string{"prov-val"}},
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:  "draw",
			Headers: http.Header{"X-Call": []string{"call-val"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if resolverCalls != 1 {
			t.Fatalf("APIKeyResolver called %d times, want 1 (only for API POST, not cross-origin GET)", resolverCalls)
		}
		dlReq := f.requests[1]
		if dlReq.Header.Get("User-Agent") == "" {
			t.Fatalf("expected User-Agent on cross-origin download")
		}
		if dlReq.Header.Get("Authorization") != "" || dlReq.Header.Get("X-Provider") != "" || dlReq.Header.Get("X-Call") != "" {
			t.Fatalf("leaked headers to cross-origin CDN: %#v", dlReq.Header)
		}
	})

	t.Run("same-origin forwards auth and caller headers including default port equivalence", func(t *testing.T) {
		resolverCalls := 0
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://api.example.test:443/files/image.png"}]}`),
			{StatusCode: 200, Header: http.Header{"Content-Type": []string{"image/png"}}, Body: io.NopCloser(strings.NewReader("same-origin-img"))},
		}}
		p := CreateOpenAICompatible(ProviderSettings{
			BaseURL: "https://api.example.test/v1",
			Name:    "acme",
			APIKeyResolver: func(context.Context) (string, error) {
				resolverCalls++
				return "dynamic-secret", nil
			},
			Headers: http.Header{"X-Provider": []string{"prov-val"}},
			HeadersResolver: func(context.Context) (http.Header, error) {
				return http.Header{"X-Dynamic": []string{"dyn-val"}}, nil
			},
			Fetch: f,
			Retry: &RetryOptions{MaxRetries: 0},
		})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:  "draw",
			Headers: http.Header{"X-Call": []string{"call-val"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		if resolverCalls != 2 {
			t.Fatalf("APIKeyResolver called %d times, want 2 (API POST + same-origin GET)", resolverCalls)
		}
		dlReq := f.requests[1]
		if dlReq.Header.Get("Authorization") != "Bearer dynamic-secret" ||
			dlReq.Header.Get("X-Provider") != "prov-val" ||
			dlReq.Header.Get("X-Dynamic") != "dyn-val" ||
			dlReq.Header.Get("X-Call") != "call-val" ||
			dlReq.Header.Get("User-Agent") == "" {
			t.Fatalf("same-origin download headers = %#v", dlReq.Header)
		}
	})
}

func TestImageGenerationInvalidResponseItemValidation(t *testing.T) {
	t.Run("neither b64_json nor url returns InvalidResponseDataError without downloading", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"url":"https://cdn.test/a.png"},{}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		invalidErr, ok := errors.AsType[InvalidResponseDataError](err)
		if !ok {
			t.Fatalf("error = %T (%v), want InvalidResponseDataError", err, err)
		}
		if invalidErr.Message != "Expected b64_json or url in the image response." {
			t.Fatalf("message = %q", invalidErr.Message)
		}
		if len(f.requests) != 1 {
			t.Fatalf("requests = %d, want 1 (validation should fail before downloading URLs)", len(f.requests))
		}
	})

	t.Run("invalid base64 in mixed response returns InvalidResponseDataError", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, `{"data":[{"b64_json":"not!valid!base64"},{"url":"https://cdn.test/a.png"}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		_, err := p.Image("image-model").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("error = %T (%v), want InvalidResponseDataError", err, err)
		}
	})
}
