package openrouter

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testImageBase64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

func binaryResp(status int, contentType string, data []byte) *http.Response {
	h := http.Header{}
	if contentType != "" {
		h.Set("Content-Type", contentType)
	}
	return &http.Response{
		StatusCode: status,
		Header:     h,
		Body:       io.NopCloser(bytes.NewReader(data)),
	}
}

func TestImageModelMetadataAndMaskRejection(t *testing.T) {
	t.Parallel()

	called := false
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		called = true
		return jsonResp(200, `{"data":[{"b64_json":"`+testImageBase64+`"}]}`), nil
	}}
	model := CreateOpenRouter(ProviderSettings{Fetch: f}).ImageModel("google/gemini-2.5-flash-image")

	if got := model.ModelID(); got != "google/gemini-2.5-flash-image" {
		t.Fatalf("ModelID() = %q", got)
	}
	if got := model.Provider(); got != "openrouter.image" {
		t.Fatalf("Provider() = %q", got)
	}
	if got := model.MaxImagesPerCall(); got != 10 {
		t.Fatalf("MaxImagesPerCall() = %d, want 10", got)
	}
	if got := model.SupportsFileInputs(); got == nil || !*got {
		t.Fatalf("SupportsFileInputs() = %v, want true", got)
	}
	if got := model.SupportsMaskInputs(); got == nil || *got {
		t.Fatalf("SupportsMaskInputs() = %v, want false", got)
	}

	_, err := model.DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "Inpaint this area",
		Mask:   &FileContent{Data: []byte("mask"), MediaType: "image/png"},
	})
	if _, ok := errors.AsType[UnsupportedFunctionalityError](err); !ok {
		t.Fatalf("expected UnsupportedFunctionalityError for mask, got %T: %v", err, err)
	}
	if called {
		t.Fatal("mask rejection should not issue an HTTP request")
	}
}

func TestImageRequestPayloadAndInputReferences(t *testing.T) {
	t.Parallel()

	var capturedReq *http.Request
	var capturedBody map[string]any
	f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
		capturedReq = req
		capturedBody = body
		return jsonResp(200, `{"created":1711115037,"data":[{"b64_json":"`+testImageBase64+`"}],"usage":{"prompt_tokens":10,"completion_tokens":100,"total_tokens":110}}`), nil
	}}

	p := CreateOpenRouter(ProviderSettings{
		Fetch:     f,
		ExtraBody: map[string]any{"shared_opt": "provider", "override_me": "provider"},
	})
	model := p.ImageModel("google/gemini-2.5-flash-image", ImageOptions{
		User:      "user-123",
		ExtraBody: map[string]any{"model_opt": "model", "override_me": "model"},
	})

	rawBytes := []byte{1, 2, 3}
	res, err := model.DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:            "A landscape photo",
		N:                 3,
		Size:              "1024x1024",
		AspectRatio:       "16:9",
		Quality:           "high",
		Background:        "transparent",
		OutputCompression: new(85),
		Seed:              new(12345),
		InputFiles: []FileContent{
			{Data: "https://example.com/ref.png"},
			{Data: "data:image/jpeg;base64,abc123"},
			{Data: testImageBase64, MediaType: "image/webp"},
			{Data: testImageBase64},
			{Data: rawBytes, MediaType: "image/jpeg"},
			{Data: rawBytes},
		},
		ProviderOptions: ProviderOptions{
			"openrouter": {
				"override_me":  "runtime",
				"custom_field": "test_value",
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}

	if capturedReq.URL.Path != "/api/v1/images" {
		t.Fatalf("path = %q, want /api/v1/images", capturedReq.URL.Path)
	}
	for _, legacy := range []string{"messages", "modalities", "image_config"} {
		if _, exists := capturedBody[legacy]; exists {
			t.Fatalf("legacy chat field %q should not be present: %#v", legacy, capturedBody)
		}
	}

	wantScalars := map[string]any{
		"model":              "google/gemini-2.5-flash-image",
		"prompt":             "A landscape photo",
		"n":                  float64(3),
		"size":               "1024x1024",
		"aspect_ratio":       "16:9",
		"quality":            "high",
		"background":         "transparent",
		"output_compression": float64(85),
		"seed":               float64(12345),
		"user":               "user-123",
		"shared_opt":         "provider",
		"model_opt":          "model",
		"override_me":        "runtime",
		"custom_field":       "test_value",
	}
	for k, want := range wantScalars {
		if !reflect.DeepEqual(capturedBody[k], want) {
			t.Errorf("body[%q] = %#v, want %#v", k, capturedBody[k], want)
		}
	}

	refs, ok := capturedBody["input_references"].([]any)
	if !ok || len(refs) != 6 {
		t.Fatalf("input_references = %#v, want 6 items", capturedBody["input_references"])
	}
	wantURLs := []string{
		"https://example.com/ref.png",
		"data:image/jpeg;base64,abc123",
		"data:image/webp;base64," + testImageBase64,
		"data:image/png;base64," + testImageBase64,
		"data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(rawBytes),
		"data:image/png;base64," + base64.StdEncoding.EncodeToString(rawBytes),
	}
	for i, wantURL := range wantURLs {
		ref := refs[i].(map[string]any)
		if ref["type"] != "image_url" {
			t.Errorf("ref[%d].type = %#v, want image_url", i, ref["type"])
		}
		gotURL := ref["image_url"].(map[string]any)["url"]
		if gotURL != wantURL {
			t.Errorf("ref[%d].url = %q, want %q", i, gotURL, wantURL)
		}
	}

	if res.Response.ModelID != "google/gemini-2.5-flash-image" {
		t.Errorf("Response.ModelID = %q, want model fallback", res.Response.ModelID)
	}
	if res.Usage == nil || res.Usage.InputTokens != 10 || res.Usage.OutputTokens != 100 || res.Usage.TotalTokens != 110 {
		t.Errorf("Usage = %#v", res.Usage)
	}
	if len(res.Warnings) != 0 {
		t.Errorf("Warnings = %#v, want empty", res.Warnings)
	}
	// Plain b64_json without url or media_type omits ProviderMetadata.
	if res.ProviderMetadata != nil {
		t.Errorf("ProviderMetadata = %#v, want nil for plain b64_json", res.ProviderMetadata)
	}
}

func TestImageProviderRoutingMerge(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name              string
		providerExtraBody map[string]any
		modelOptions      ImageOptions
		runtimeOptions    ProviderOptions
		wantProvider      map[string]any // nil means key must be absent
	}{
		{
			name: "runtime-only provider routing",
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"order": []string{"google"}}},
			},
			wantProvider: map[string]any{"order": []any{"google"}},
		},
		{
			name: "shallow merge model provider and runtime provider",
			modelOptions: ImageOptions{
				Provider: &ImageProviderRouting{
					Order:          []string{"google"},
					AllowFallbacks: new(true),
					Sort:           ProviderSortPrice,
				},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"order": []string{"black-forest-labs"}}},
			},
			wantProvider: map[string]any{
				"order":           []any{"black-forest-labs"},
				"allow_fallbacks": true,
				"sort":            "price",
			},
		},
		{
			name:              "full precedence settings < provider.extraBody < model.extraBody < runtime",
			providerExtraBody: map[string]any{"provider": map[string]any{"order": []string{"config"}, "sort": "latency", "data_collection": "deny"}},
			modelOptions: ImageOptions{
				Provider:  &ImageProviderRouting{Order: []string{"settings"}, AllowFallbacks: new(true)},
				ExtraBody: map[string]any{"provider": map[string]any{"order": []string{"model-extra"}, "sort": "price"}},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"sort": "throughput"}},
			},
			wantProvider: map[string]any{
				"order":           []any{"model-extra"},
				"allow_fallbacks": true,
				"data_collection": "deny",
				"sort":            "throughput",
			},
		},
		{
			name: "preserve configured routing when runtime omits provider",
			modelOptions: ImageOptions{
				Provider: &ImageProviderRouting{Order: []string{"google"}, AllowFallbacks: new(true)},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"custom_field": "test"},
			},
			wantProvider: map[string]any{
				"order":           []any{"google"},
				"allow_fallbacks": true,
			},
		},
		{
			name: "ignore non-object runtime provider array",
			modelOptions: ImageOptions{
				Provider: &ImageProviderRouting{Order: []string{"google"}, AllowFallbacks: new(true)},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": []string{"black-forest-labs"}},
			},
			wantProvider: map[string]any{
				"order":           []any{"google"},
				"allow_fallbacks": true,
			},
		},
		{
			name:              "explicit nil runtime provider clears all routing",
			providerExtraBody: map[string]any{"provider": map[string]any{"data_collection": "deny"}},
			modelOptions: ImageOptions{
				Provider:  &ImageProviderRouting{Order: []string{"google"}},
				ExtraBody: map[string]any{"provider": map[string]any{"allow_fallbacks": false}},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": nil},
			},
			wantProvider: nil,
		},
		{
			name: "non-object extraBody provider never leaks into body",
			modelOptions: ImageOptions{
				ExtraBody: map[string]any{"provider": nil},
			},
			wantProvider: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var captured map[string]any
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				captured = body
				return jsonResp(200, `{"data":[{"b64_json":"`+testImageBase64+`"}]}`), nil
			}}
			p := CreateOpenRouter(ProviderSettings{Fetch: f, ExtraBody: tc.providerExtraBody})
			_, err := p.ImageModel("google/gemini-2.5-flash-image", tc.modelOptions).DoGenerate(t.Context(), ImageGenerateOptions{
				Prompt:          "A cat",
				ProviderOptions: tc.runtimeOptions,
			})
			if err != nil {
				t.Fatalf("DoGenerate failed: %v", err)
			}
			got, exists := captured["provider"]
			if tc.wantProvider == nil {
				if exists {
					t.Fatalf("expected provider key to be omitted, got %#v", got)
				}
				return
			}
			if !reflect.DeepEqual(got, tc.wantProvider) {
				t.Fatalf("provider = %#v, want %#v", got, tc.wantProvider)
			}
		})
	}
}

func TestImageSignedURLAndDataURLResponses(t *testing.T) {
	t.Parallel()

	decodedTestBytes, err := base64.StdEncoding.DecodeString(testImageBase64)
	if err != nil {
		t.Fatal(err)
	}
	secondBytes := []byte{1, 2, 3, 4}
	secondBase64 := base64.StdEncoding.EncodeToString(secondBytes)

	const (
		signedURL1 = "https://" + "cdn.example.com/generated-media/v1/image-1.png?sig=abc123"
		signedURL2 = "https://" + "cdn.example.com/generated-media/v1/image-2.webp?sig=def456"
	)

	t.Run("signed URL downloads without auth headers and exposes metadata", func(t *testing.T) {
		t.Parallel()
		var mu sync.Mutex
		var seenReqs []*http.Request
		var capturedBody map[string]any

		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			mu.Lock()
			seenReqs = append(seenReqs, req.Clone(req.Context()))
			mu.Unlock()
			if req.URL.String() == "https://openrouter.ai/api/v1/images" {
				capturedBody = body
				return jsonResp(200, `{"created":1748372400,"data":[{"url":"`+signedURL1+`","media_type":"image/png"}],"expires_at":1748458800,"usage":{"prompt_tokens":10,"completion_tokens":100,"total_tokens":110}}`), nil
			}
			if req.URL.String() == signedURL1 {
				return binaryResp(200, "image/png", decodedTestBytes), nil
			}
			return binaryResp(404, "text/plain", []byte("Not Found")), nil
		}}

		p := CreateOpenRouter(ProviderSettings{
			APIKey:  "secret-api-key",
			APIKeys: map[string]string{"google": "byok-secret"},
			Fetch:   f,
		})
		res, err := p.ImageModel("google/gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "A cat",
			ProviderOptions: ProviderOptions{"openrouter": {"response_format": "url"}},
		})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}

		if capturedBody["response_format"] != "url" {
			t.Fatalf("response_format = %#v", capturedBody["response_format"])
		}
		if len(res.Images) != 1 || res.Images[0] != testImageBase64 {
			t.Fatalf("Images = %#v", res.Images)
		}
		wantData := ImageData{
			Base64:    testImageBase64,
			URL:       signedURL1,
			MediaType: "image/png",
			ExpiresAt: 1748458800,
		}
		if len(res.ImageData) != 1 || res.ImageData[0] != wantData {
			t.Fatalf("ImageData = %#v, want [%#v]", res.ImageData, wantData)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"images": []map[string]any{
					{
						"url":       signedURL1,
						"mediaType": "image/png",
						"expiresAt": int64(1748458800),
					},
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("ProviderMetadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}

		if len(seenReqs) != 2 {
			t.Fatalf("expected 2 requests, got %d", len(seenReqs))
		}
		if seenReqs[0].Header.Get("Authorization") != "Bearer secret-api-key" {
			t.Fatalf("first request missing auth header: %q", seenReqs[0].Header.Get("Authorization"))
		}
		if seenReqs[1].URL.String() != signedURL1 {
			t.Fatalf("second request URL = %q", seenReqs[1].URL.String())
		}
		if got := seenReqs[1].Header.Get("Authorization"); got != "" {
			t.Fatalf("signed URL download leaked Authorization header: %q", got)
		}
		if got := seenReqs[1].Header.Get("X-Provider-API-Keys"); got != "" {
			t.Fatalf("signed URL download leaked X-Provider-API-Keys header: %q", got)
		}
	})

	t.Run("multiple signed URLs preserve response order", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			switch req.URL.String() {
			case "https://openrouter.ai/api/v1/images":
				return jsonResp(200, `{"created":1748372400,"data":[{"url":"`+signedURL1+`","media_type":"image/png"},{"url":"`+signedURL2+`","media_type":"image/webp"}],"expires_at":1748458800}`), nil
			case signedURL1:
				// Delay first download slightly to verify order preservation under concurrency.
				time.Sleep(10 * time.Millisecond)
				return binaryResp(200, "image/png", decodedTestBytes), nil
			case signedURL2:
				return binaryResp(200, "image/webp", secondBytes), nil
			default:
				return binaryResp(404, "text/plain", []byte("Not Found")), nil
			}
		}}

		res, err := CreateOpenRouter(ProviderSettings{APIKey: "test-key", Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{
				Prompt:          "A cat",
				N:               2,
				ProviderOptions: ProviderOptions{"openrouter": {"response_format": "url"}},
			})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		if !reflect.DeepEqual(res.Images, []string{testImageBase64, secondBase64}) {
			t.Fatalf("Images = %#v", res.Images)
		}
		if len(res.ImageData) != 2 || res.ImageData[0].URL != signedURL1 || res.ImageData[1].URL != signedURL2 || res.ImageData[1].MediaType != "image/webp" {
			t.Fatalf("ImageData = %#v", res.ImageData)
		}
	})

	t.Run("mixed signed URL and b64_json fallback items", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			if req.URL.String() == "https://openrouter.ai/api/v1/images" {
				return jsonResp(200, `{"created":1748372400,"data":[{"url":"`+signedURL1+`","media_type":"image/png"},{"b64_json":"`+secondBase64+`","media_type":"image/png"}],"expires_at":1748458800}`), nil
			}
			if req.URL.String() == signedURL1 {
				return binaryResp(200, "image/png", decodedTestBytes), nil
			}
			return binaryResp(404, "text/plain", []byte("Not Found")), nil
		}}

		res, err := CreateOpenRouter(ProviderSettings{APIKey: "test-key", Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		if !reflect.DeepEqual(res.Images, []string{testImageBase64, secondBase64}) {
			t.Fatalf("Images = %#v", res.Images)
		}
		if res.ImageData[0].ExpiresAt != 1748458800 || res.ImageData[1].ExpiresAt != 0 {
			t.Fatalf("ExpiresAt should only be set on URL items: %#v", res.ImageData)
		}
		wantMeta := ProviderMetadata{
			"openrouter": map[string]any{
				"images": []map[string]any{
					{"url": signedURL1, "mediaType": "image/png", "expiresAt": int64(1748458800)},
					{"mediaType": "image/png"},
				},
			},
		}
		if !reflect.DeepEqual(res.ProviderMetadata, wantMeta) {
			t.Fatalf("ProviderMetadata = %#v, want %#v", res.ProviderMetadata, wantMeta)
		}
	})

	t.Run("data URLs in b64_json and url are parsed without HTTP download", func(t *testing.T) {
		t.Parallel()
		var calls atomic.Int32
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			calls.Add(1)
			return jsonResp(200, `{"data":[{"b64_json":"data:image/webp;base64,`+testImageBase64+`"},{"url":"data:image/png;base64,`+secondBase64+`"}]}`), nil
		}}

		res, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		if calls.Load() != 1 {
			t.Fatalf("expected 1 HTTP call, got %d", calls.Load())
		}
		if !reflect.DeepEqual(res.Images, []string{testImageBase64, secondBase64}) {
			t.Fatalf("Images = %#v", res.Images)
		}
		if res.ImageData[0].MediaType != "image/webp" || res.ImageData[1].MediaType != "image/png" {
			t.Fatalf("ImageData media types = %#v", res.ImageData)
		}
	})

	t.Run("same-origin loopback signed URL is allowed", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			if req.URL.String() == "http://127.0.0.1:8080/api/v1/images" {
				return jsonResp(200, `{"data":[{"url":"http://127.0.0.1:8080/blobs/img.png","media_type":"image/png"}]}`), nil
			}
			if req.URL.String() == "http://127.0.0.1:8080/blobs/img.png" {
				return binaryResp(200, "image/png", decodedTestBytes), nil
			}
			return binaryResp(404, "text/plain", []byte("Not Found")), nil
		}}

		res, err := CreateOpenRouter(ProviderSettings{
			BaseURL: "http://127.0.0.1:8080/api/v1",
			Fetch:   f,
		}).ImageModel("google/gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if err != nil {
			t.Fatalf("same-origin signed URL should be allowed, got err: %v", err)
		}
		if len(res.Images) != 1 || res.Images[0] != testImageBase64 {
			t.Fatalf("Images = %#v", res.Images)
		}
	})

	t.Run("signed URL download 503 is non-retryable and does not retry generation", func(t *testing.T) {
		t.Parallel()
		var generateCalls atomic.Int32
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			if req.URL.String() == "https://openrouter.ai/api/v1/images" {
				generateCalls.Add(1)
				return jsonResp(200, `{"created":1748372400,"data":[{"url":"`+signedURL1+`"}],"expires_at":1748458800}`), nil
			}
			return binaryResp(503, "text/plain", []byte("Service Unavailable")), nil
		}}

		_, err := CreateOpenRouter(ProviderSettings{
			APIKey: "test-key",
			Fetch:  f,
			Retry:  &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
		}).ImageModel("google/gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "A cat",
			ProviderOptions: ProviderOptions{"openrouter": {"response_format": "url"}},
		})

		apiErr, ok := errors.AsType[*APICallError](err)
		if !ok {
			t.Fatalf("expected *APICallError, got %T: %v", err, err)
		}
		if apiErr.StatusCode != 503 {
			t.Errorf("StatusCode = %d, want 503", apiErr.StatusCode)
		}
		if apiErr.Retryable {
			t.Errorf("Retryable = true, want false")
		}
		if generateCalls.Load() != 1 {
			t.Errorf("generateCalls = %d, want 1", generateCalls.Load())
		}
	})

	t.Run("rejects private, loopback, link-local, localhost, and non-http URLs from different origin", func(t *testing.T) {
		t.Parallel()
		disallowed := []string{
			"http://127.0.0.1:8080/internal-image.png",
			"http://localhost:8080/internal-image.png",
			"http://169.254.169.254/latest/meta-data/",
			"http://10.0.0.5/secret.png",
			"http://[::1]:8080/secret.png",
			"http://[::ffff:127.0.0.1]/secret.png",
			"file:///etc/passwd",
		}
		for _, badURL := range disallowed {
			t.Run(badURL, func(t *testing.T) {
				t.Parallel()
				var downloadAttempted atomic.Bool
				f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
					if req.URL.String() == "https://openrouter.ai/api/v1/images" {
						return jsonResp(200, `{"data":[{"url":"`+badURL+`"}]}`), nil
					}
					downloadAttempted.Store(true)
					return binaryResp(200, "image/png", decodedTestBytes), nil
				}}
				_, err := CreateOpenRouter(ProviderSettings{APIKey: "test-key", Fetch: f}).
					ImageModel("google/gemini-2.5-flash-image").
					DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
				apiErr, ok := errors.AsType[*APICallError](err)
				if !ok {
					t.Fatalf("expected *APICallError for %q, got %T: %v", badURL, err, err)
				}
				if apiErr.Retryable {
					t.Fatalf("expected non-retryable error for %q", badURL)
				}
				if downloadAttempted.Load() {
					t.Fatalf("disallowed URL %q must never be requested", badURL)
				}
			})
		}
	})

	t.Run("empty data array returns NoContentGeneratedError", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"created":1711115037,"data":[]}`), nil
		}}
		_, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if _, ok := errors.AsType[NoContentGeneratedError](err); !ok {
			t.Fatalf("expected NoContentGeneratedError, got %T: %v", err, err)
		}
	})

	t.Run("item missing both b64_json and url returns InvalidResponseDataError", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"created":1748372400,"data":[{"media_type":"image/png"}]}`), nil
		}}
		_, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("expected InvalidResponseDataError, got %T: %v", err, err)
		}
	})

	t.Run("malformed data URL returns InvalidResponseDataError", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"data":[{"url":"data:image/png;base64,"}]}`), nil
		}}
		_, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			ImageModel("google/gemini-2.5-flash-image").
			DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "A cat"})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("expected InvalidResponseDataError, got %T: %v", err, err)
		}
	})
}

func TestEmbeddingDimensionsPrecedenceAndReservedKeys(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name              string
		providerExtraBody map[string]any
		modelOptions      EmbeddingOptions
		embedOptions      EmbedOptions
		wantDimensions    any // nil means omitted
		wantExtra         map[string]any
	}{
		{
			name:           "call-level dimensions forwarded",
			embedOptions:   EmbedOptions{Values: []string{"hello"}, Dimensions: new(256)},
			wantDimensions: float64(256),
		},
		{
			name:              "extraBody dimensions used when call-level is nil",
			providerExtraBody: map[string]any{"dimensions": 128},
			embedOptions:      EmbedOptions{Values: []string{"hello"}},
			wantDimensions:    float64(128),
		},
		{
			name:              "call-level dimensions overrides extraBody",
			providerExtraBody: map[string]any{"dimensions": 128},
			modelOptions:      EmbeddingOptions{ExtraBody: map[string]any{"dimensions": 192}},
			embedOptions:      EmbedOptions{Values: []string{"hello"}, Dimensions: new(256)},
			wantDimensions:    float64(256),
		},
		{
			name:              "runtime providerOptions dimensions overrides both extraBody and call-level",
			providerExtraBody: map[string]any{"dimensions": 128},
			embedOptions: EmbedOptions{
				Values:          []string{"hello"},
				Dimensions:      new(256),
				ProviderOptions: ProviderOptions{"openrouter": {"dimensions": 512}},
			},
			wantDimensions: float64(512),
		},
		{
			name:              "runtime nil dimensions keeps call-level dimensions",
			providerExtraBody: map[string]any{"dimensions": 128},
			embedOptions: EmbedOptions{
				Values:          []string{"hello"},
				Dimensions:      new(256),
				ProviderOptions: ProviderOptions{"openrouter": {"dimensions": nil}},
			},
			wantDimensions: float64(256),
		},
		{
			name: "runtime options forward extra fields and cannot override model or input",
			modelOptions: EmbeddingOptions{
				User:      "settings-user",
				ExtraBody: map[string]any{"input_type": "search_document"},
			},
			embedOptions: EmbedOptions{
				Values: []string{"invoice", "receipt"},
				ProviderOptions: ProviderOptions{
					"openrouter": {
						"model":      "other/model",
						"input":      []string{"hijacked"},
						"user":       "runtime-user",
						"input_type": "search_query",
						"session_id": "session-1",
					},
				},
			},
			wantDimensions: nil,
			wantExtra: map[string]any{
				"user":       "runtime-user",
				"input_type": "search_query",
				"session_id": "session-1",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var captured map[string]any
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				if req.URL.Path != "/api/v1/embeddings" {
					t.Errorf("path = %q, want /api/v1/embeddings", req.URL.Path)
				}
				captured = body
				return jsonResp(200, `{"id":"emb-1","object":"list","model":"openai/text-embedding-3-small","provider":"OpenAI","data":[{"object":"embedding","embedding":[0.1,0.2],"index":0}],"usage":{"prompt_tokens":5,"total_tokens":5,"cost":0.00001}}`), nil
			}}

			p := CreateOpenRouter(ProviderSettings{Fetch: f, ExtraBody: tc.providerExtraBody})
			_, err := p.TextEmbeddingModel("openai/text-embedding-3-small", tc.modelOptions).DoEmbed(t.Context(), tc.embedOptions)
			if err != nil {
				t.Fatalf("DoEmbed failed: %v", err)
			}

			if captured["model"] != "openai/text-embedding-3-small" {
				t.Fatalf("model = %#v, want openai/text-embedding-3-small", captured["model"])
			}
			wantInput := make([]any, len(tc.embedOptions.Values))
			for i, v := range tc.embedOptions.Values {
				wantInput[i] = v
			}
			if !reflect.DeepEqual(captured["input"], wantInput) {
				t.Fatalf("input = %#v, want %#v", captured["input"], wantInput)
			}

			gotDim, hasDim := captured["dimensions"]
			if tc.wantDimensions == nil {
				if hasDim {
					t.Fatalf("expected dimensions omitted, got %#v", gotDim)
				}
			} else if !reflect.DeepEqual(gotDim, tc.wantDimensions) {
				t.Fatalf("dimensions = %#v, want %#v", gotDim, tc.wantDimensions)
			}

			for k, want := range tc.wantExtra {
				if !reflect.DeepEqual(captured[k], want) {
					t.Errorf("body[%q] = %#v, want %#v", k, captured[k], want)
				}
			}
		})
	}
}

func TestEmbeddingProviderRoutingMerge(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name              string
		providerExtraBody map[string]any
		modelOptions      EmbeddingOptions
		runtimeOptions    ProviderOptions
		wantProvider      map[string]any // nil means omitted
	}{
		{
			name: "runtime-only provider routing",
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"only": []string{"openai"}}},
			},
			wantProvider: map[string]any{"only": []any{"openai"}},
		},
		{
			name: "shallow merge runtime provider with settings.provider",
			modelOptions: EmbeddingOptions{
				Provider: &EmbeddingProviderRouting{
					Order:          []string{"openai"},
					AllowFallbacks: new(false),
				},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"allow_fallbacks": true, "sort": "price"}},
			},
			wantProvider: map[string]any{
				"order":           []any{"openai"},
				"allow_fallbacks": true,
				"sort":            "price",
			},
		},
		{
			name:              "full precedence settings < config.extraBody < settings.extraBody < runtime",
			providerExtraBody: map[string]any{"provider": map[string]any{"order": []string{"config"}, "sort": "latency", "ignore": []string{"x"}}},
			modelOptions: EmbeddingOptions{
				Provider:  &EmbeddingProviderRouting{Order: []string{"settings"}, DataCollection: DataCollectionDeny},
				ExtraBody: map[string]any{"provider": map[string]any{"sort": "throughput", "only": []string{"extra"}}},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": map[string]any{"only": []string{"runtime"}}},
			},
			wantProvider: map[string]any{
				"order":           []any{"config"},
				"data_collection": "deny",
				"sort":            "throughput",
				"ignore":          []any{"x"},
				"only":            []any{"runtime"},
			},
		},
		{
			name: "ignores non-object runtime provider values",
			modelOptions: EmbeddingOptions{
				Provider: &EmbeddingProviderRouting{Order: []string{"openai"}},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": []string{"ignored"}},
			},
			wantProvider: map[string]any{"order": []any{"openai"}},
		},
		{
			name:              "explicit nil runtime provider clears configured routing",
			providerExtraBody: map[string]any{"provider": map[string]any{"sort": "price"}},
			modelOptions: EmbeddingOptions{
				Provider:  &EmbeddingProviderRouting{Order: []string{"openai"}},
				ExtraBody: map[string]any{"provider": map[string]any{"allow_fallbacks": false}},
			},
			runtimeOptions: ProviderOptions{
				"openrouter": {"provider": nil},
			},
			wantProvider: nil,
		},
		{
			name: "omits provider when no source sets it",
			runtimeOptions: ProviderOptions{
				"openrouter": {"user": "u"},
			},
			wantProvider: nil,
		},
		{
			name: "strips non-object extraBody provider",
			modelOptions: EmbeddingOptions{
				ExtraBody: map[string]any{"provider": "invalid"},
			},
			wantProvider: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var captured map[string]any
			f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
				captured = body
				return jsonResp(200, `{"object":"list","model":"openai/text-embedding-3-small","data":[{"object":"embedding","embedding":[0.1],"index":0}]}`), nil
			}}

			p := CreateOpenRouter(ProviderSettings{Fetch: f, ExtraBody: tc.providerExtraBody})
			_, err := p.Embedding("openai/text-embedding-3-small", tc.modelOptions).DoEmbed(t.Context(), EmbedOptions{
				Values:          []string{"hello"},
				ProviderOptions: tc.runtimeOptions,
			})
			if err != nil {
				t.Fatalf("DoEmbed failed: %v", err)
			}

			got, exists := captured["provider"]
			if tc.wantProvider == nil {
				if exists {
					t.Fatalf("expected provider omitted, got %#v", got)
				}
				return
			}
			if !reflect.DeepEqual(got, tc.wantProvider) {
				t.Fatalf("provider = %#v, want %#v", got, tc.wantProvider)
			}
		})
	}
}

func TestEmbeddingResponseUsageMetadataAndIndices(t *testing.T) {
	t.Parallel()

	t.Run("preserves cost, is_byok, provider, and response metadata", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			resp := jsonResp(200, `{"id":"emb-42","object":"list","model":"openai/text-embedding-3-small","provider":"OpenAI","data":[{"object":"embedding","embedding":[0.3,0.4],"index":1},{"object":"embedding","embedding":[0.1,0.2],"index":0}],"usage":{"prompt_tokens":12,"total_tokens":12,"cost":0.00024,"cost_details":{"upstream_inference_cost":0.0002},"is_byok":true}}`)
			resp.Header.Set("X-Request-Id", "req-123")
			return resp, nil
		}}

		res, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			EmbeddingModel("openai/text-embedding-3-small").
			DoEmbed(t.Context(), EmbedOptions{Values: []string{"a", "b"}})
		if err != nil {
			t.Fatalf("DoEmbed failed: %v", err)
		}

		wantEmbs := [][]float64{{0.1, 0.2}, {0.3, 0.4}}
		if !reflect.DeepEqual(res.Embeddings, wantEmbs) {
			t.Fatalf("Embeddings = %#v, want %#v", res.Embeddings, wantEmbs)
		}
		if res.Usage.Tokens != 12 {
			t.Fatalf("Usage.Tokens = %d, want 12", res.Usage.Tokens)
		}
		if res.Response.ID != "emb-42" || res.Response.ModelID != "openai/text-embedding-3-small" || res.Response.Headers.Get("X-Request-Id") != "req-123" {
			t.Fatalf("Response metadata = %#v", res.Response)
		}
		if !strings.Contains(string(res.Response.RawBody), `"emb-42"`) {
			t.Fatalf("RawBody = %s", res.Response.RawBody)
		}

		orMeta := res.ProviderMetadata["openrouter"].(map[string]any)
		if orMeta["provider"] != "OpenAI" {
			t.Fatalf("provider metadata = %#v", orMeta)
		}
		usageMeta := orMeta["usage"].(OpenRouterUsageAccounting)
		if usageMeta.PromptTokens != 12 || usageMeta.TotalTokens != 12 || usageMeta.CompletionTokens != 0 || usageMeta.Cost != 0.00024 || usageMeta.UpstreamInferenceCost != 0.0002 {
			t.Fatalf("usageMeta = %#v", usageMeta)
		}
		if usageMeta.IsByok == nil || !*usageMeta.IsByok {
			t.Fatalf("IsByok = %v, want true", usageMeta.IsByok)
		}
	})

	t.Run("omitted index fields and absent usage still succeed cleanly", func(t *testing.T) {
		t.Parallel()
		f := &fakeFetcher{t: t, handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return jsonResp(200, `{"object":"list","model":"","data":[{"object":"embedding","embedding":[1.0]},{"object":"embedding","embedding":[2.0]}]}`), nil
		}}

		res, err := CreateOpenRouter(ProviderSettings{Fetch: f}).
			TextEmbeddingModel("openai/text-embedding-3-small").
			DoEmbed(t.Context(), EmbedOptions{Values: []string{"first", "second"}})
		if err != nil {
			t.Fatalf("DoEmbed failed: %v", err)
		}

		wantEmbs := [][]float64{{1.0}, {2.0}}
		if !reflect.DeepEqual(res.Embeddings, wantEmbs) {
			t.Fatalf("Embeddings = %#v, want %#v", res.Embeddings, wantEmbs)
		}
		if res.Usage.Tokens != 0 {
			t.Fatalf("Usage.Tokens = %d, want 0", res.Usage.Tokens)
		}
		if res.Response.ModelID != "openai/text-embedding-3-small" {
			t.Fatalf("Response.ModelID = %q, want fallback model ID", res.Response.ModelID)
		}
		orMeta := res.ProviderMetadata["openrouter"].(map[string]any)
		if orMeta["provider"] != "" {
			t.Fatalf("provider = %#v, want empty string", orMeta["provider"])
		}
		usageMeta, ok := orMeta["usage"].(OpenRouterUsageAccounting)
		if !ok || usageMeta.PromptTokens != 0 || usageMeta.CompletionTokens != 0 || usageMeta.TotalTokens != 0 || usageMeta.Cost != 0 {
			t.Fatalf("usageMeta = %#v", orMeta["usage"])
		}

		// Request metadata contains serialized body.
		var reqBody map[string]any
		if err := json.Unmarshal(res.Request.Body, &reqBody); err != nil || reqBody["model"] != "openai/text-embedding-3-small" {
			t.Fatalf("Request.Body = %s, err = %v", res.Request.Body, err)
		}
	})
}
