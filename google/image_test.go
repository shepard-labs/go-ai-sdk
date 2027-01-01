package google

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

// ---- Test fixtures ----

// geminiImageResponseBody is a fake :generateContent response for the
// Gemini image path. The LanguageModel parses the response and converts
// inline-data parts into ImageContent (per chat.go's parseGenerateResponse).
const geminiImageResponseBody = `{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [
          { "inlineData": { "mimeType": "image/png", "data": "BASE64-OF-IMAGE" } }
        ]
      },
      "finishReason": "STOP"
    }
  ],
  "modelVersion": "models/gemini-2.5-flash-image",
  "responseId": "resp-123",
  "usageMetadata": {
    "promptTokenCount": 5,
    "candidatesTokenCount": 10,
    "totalTokenCount": 15
  }
}`

// ---- Gemini image path tests ----

// TestImage_GeminiPath_DelegatesToLanguageModel verifies the Gemini image
// path: DoGenerate posts to the :generateContent endpoint with
// responseModalities: ["IMAGE"], merged imageConfig, and finishReason metadata.
func TestImage_GeminiPath_DelegatesToLanguageModel(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	im := p.ImageModel("gemini-2.5-flash-image")
	if im.Provider() != defaultProviderName+".image" {
		t.Fatalf("Provider() = %q", im.Provider())
	}
	if im.ModelID() != "gemini-2.5-flash-image" {
		t.Fatalf("ModelID() = %q", im.ModelID())
	}

	result, err := im.DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:      "draw a cat",
		AspectRatio: "1:1",
		Headers:     http.Header{"X-Call": []string{"yes"}},
		ProviderOptions: ProviderOptions{
			"google": map[string]any{
				"responseModalities": []string{"TEXT"},
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if len(f.requests) != 1 {
		t.Fatalf("requests = %d", len(f.requests))
	}
	req := f.requests[0]
	if req.Method != http.MethodPost {
		t.Fatalf("method = %q", req.Method)
	}
	if req.URL.Path != "/v1beta/models/gemini-2.5-flash-image:generateContent" {
		t.Fatalf("path = %q", req.URL.Path)
	}
	if got := req.Header.Get("X-Call"); got != "yes" {
		t.Fatalf("X-Call = %q", got)
	}
	if got := req.Header.Get("x-goog-api-key"); got != "secret" {
		t.Fatalf("x-goog-api-key = %q", got)
	}

	var body map[string]any
	if err := json.Unmarshal(result.Request.Body, &body); err != nil {
		t.Fatal(err)
	}
	gen, ok := body["generationConfig"].(map[string]any)
	if !ok {
		t.Fatalf("body.generationConfig = %T (%v)", body["generationConfig"], body["generationConfig"])
	}
	rm, ok := gen["responseModalities"].([]any)
	if !ok || len(rm) != 1 || rm[0] != "IMAGE" {
		t.Fatalf("responseModalities = %v", gen["responseModalities"])
	}
	ic, ok := gen["imageConfig"].(map[string]any)
	if !ok {
		t.Fatalf("imageConfig = %T (%v)", gen["imageConfig"], gen["imageConfig"])
	}
	if ic["aspectRatio"] != "1:1" {
		t.Fatalf("imageConfig.aspectRatio = %v", ic["aspectRatio"])
	}

	if len(result.Images) != 1 || result.Images[0] != "BASE64-OF-IMAGE" {
		t.Fatalf("Images = %v", result.Images)
	}
	gm, ok := result.ProviderMetadata["google"].(map[string]any)
	if !ok {
		t.Fatalf("ProviderMetadata.google = %T", result.ProviderMetadata["google"])
	}
	if gm["finishReason"] != "STOP" {
		t.Fatalf("ProviderMetadata.google.finishReason = %v, want STOP", gm["finishReason"])
	}
	imagesMeta, ok := gm["images"].([]map[string]any)
	if !ok || len(imagesMeta) != 1 {
		t.Fatalf("ProviderMetadata.google.images = %v", gm["images"])
	}
	if imagesMeta[0]["mimeType"] != "image/png" {
		t.Fatalf("ProviderMetadata.google.images[0].mimeType = %v", imagesMeta[0]["mimeType"])
	}
	if result.Response.Headers.Get("x-request-id") != "resp-id" {
		t.Fatalf("Response.Headers x-request-id = %q", result.Response.Headers.Get("x-request-id"))
	}
}

// TestImage_GeminiPath_RejectsMask asserts Mask is rejected.
func TestImage_GeminiPath_RejectsMask(t *testing.T) {
	f := &recordingFetcher{}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	_, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Mask:   &ImageFile{Type: "data", Data: []byte{0xff}, MediaType: "image/png"},
	})
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	uf, ok := errors.AsType[UnsupportedFunctionalityError](err)
	if !ok {
		t.Fatalf("err = %T (%v), want UnsupportedFunctionalityError", err, err)
	}
	if !strings.Contains(uf.Error(), "mask") {
		t.Errorf("err message = %q, want it to mention mask", uf.Error())
	}
	if len(f.requests) != 0 {
		t.Fatalf("expected 0 requests, got %d", len(f.requests))
	}
}

// TestImage_GeminiPath_AcceptsNGreaterThanOne verifies e369c4de removed the
// manual N > 1 rejection while advertising MaxImagesPerCall() == 1.
func TestImage_GeminiPath_AcceptsNGreaterThanOne(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	result, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "many",
		N:      2,
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v, want nil", err)
	}
	if len(result.Images) != 1 {
		t.Fatalf("Images = %v, want 1 image", result.Images)
	}
	if len(f.requests) != 1 {
		t.Fatalf("requests = %d, want 1", len(f.requests))
	}
}

// TestImage_GeminiPath_RejectsNonGeminiModels verifies f607a129 rejects any
// model ID that does not start with "gemini-" before making a request.
func TestImage_GeminiPath_RejectsNonGeminiModels(t *testing.T) {
	cases := []string{
		"imagen-4.0-generate-001",
		"legacy-image-model",
		"gemini2-flash-image",
		"my-gemini-2.5-flash-image",
		"nano-banana",
		"nano-banana-pro-preview",
	}
	for _, modelID := range cases {
		t.Run(modelID, func(t *testing.T) {
			f := &recordingFetcher{}
			p := CreateGoogle(ProviderSettings{
				BaseURL: "https://example.test/v1beta",
				APIKey:  "secret",
				Fetch:   f,
				Retry:   &RetryOptions{MaxRetries: 0},
			})
			_, err := p.ImageModel(modelID).DoGenerate(t.Context(), ImageGenerateOptions{
				Prompt: "draw",
			})
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			uf, ok := errors.AsType[UnsupportedFunctionalityError](err)
			if !ok {
				t.Fatalf("err = %T (%v), want UnsupportedFunctionalityError", err, err)
			}
			if !strings.Contains(uf.Error(), "`gemini-`") {
				t.Errorf("err = %q, want mention of `gemini-`", uf.Error())
			}
			if len(f.requests) != 0 {
				t.Fatalf("requests = %d, want 0", len(f.requests))
			}
		})
	}
}

// TestImage_GeminiPath_MergesImageConfigAndAspectRatioPrecedence verifies
// f607a129 merges providerOptions.google.imageConfig with top-level aspectRatio
// where top-level aspectRatio takes precedence.
func TestImage_GeminiPath_MergesImageConfigAndAspectRatioPrecedence(t *testing.T) {
	t.Run("preserves user imageConfig over wire", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
		p := CreateGoogle(ProviderSettings{
			BaseURL: "https://example.test/v1beta",
			APIKey:  "secret",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		_, err := p.ImageModel("gemini-nano-banana-3").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "upscale this",
			ProviderOptions: ProviderOptions{
				"google": map[string]any{
					"imageConfig": map[string]any{
						"aspectRatio": "16:9",
						"imageSize":   "8K",
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		var body map[string]any
		if err := json.Unmarshal(readRequestBody(f.requests[0]), &body); err != nil {
			t.Fatal(err)
		}
		ic := body["generationConfig"].(map[string]any)["imageConfig"].(map[string]any)
		if ic["aspectRatio"] != "16:9" {
			t.Errorf("aspectRatio = %v, want 16:9", ic["aspectRatio"])
		}
		if ic["imageSize"] != "8K" {
			t.Errorf("imageSize = %v, want 8K", ic["imageSize"])
		}
	})

	t.Run("top-level aspectRatio overrides imageConfig.aspectRatio", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
		p := CreateGoogle(ProviderSettings{
			BaseURL: "https://example.test/v1beta",
			APIKey:  "secret",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		_, err := p.ImageModel("gemini-nano-banana-3").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:      "wide landscape",
			AspectRatio: "21:9",
			ProviderOptions: ProviderOptions{
				"google": map[string]any{
					"imageConfig": map[string]any{
						"aspectRatio": "16:9",
						"imageSize":   "8K",
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		var body map[string]any
		if err := json.Unmarshal(readRequestBody(f.requests[0]), &body); err != nil {
			t.Fatal(err)
		}
		ic := body["generationConfig"].(map[string]any)["imageConfig"].(map[string]any)
		if ic["aspectRatio"] != "21:9" {
			t.Errorf("aspectRatio = %v, want 21:9", ic["aspectRatio"])
		}
		if ic["imageSize"] != "8K" {
			t.Errorf("imageSize = %v, want 8K", ic["imageSize"])
		}
	})

	t.Run("forwards background task and 8K into delegated language model options", func(t *testing.T) {
		userIC := map[string]any{
			"aspectRatio": "16:9",
			"imageSize":   "8K",
			"background":  "TRANSPARENT",
			"task":        "UPSCALE",
		}
		rawOpts := ProviderOptions{
			"google": map[string]any{
				"responseModalities": []string{"TEXT"},
				"googleSearch":       map[string]any{},
				"imageConfig":        userIC,
			},
		}
		lmOpts, _, err := buildImageGenerateOptions(ImageGenerateOptions{
			Prompt:      "sprite sheet",
			AspectRatio: "1:1",
		}, rawOpts, false)
		if err != nil {
			t.Fatalf("buildImageGenerateOptions error = %v", err)
		}
		g := lmOpts.ProviderOptions["google"]
		if _, ok := g["googleSearch"]; ok {
			t.Errorf("googleSearch should be stripped from delegated google options: %v", g)
		}
		wantIC := map[string]any{
			"aspectRatio": "1:1",
			"imageSize":   "8K",
			"background":  "TRANSPARENT",
			"task":        "UPSCALE",
		}
		if !reflect.DeepEqual(g["imageConfig"], wantIC) {
			t.Errorf("imageConfig = %#v, want %#v", g["imageConfig"], wantIC)
		}
		if userIC["aspectRatio"] != "16:9" {
			t.Errorf("caller imageConfig was mutated: %#v", userIC)
		}
	})
}

// TestImage_GeminiPath_FinishReasonMetadata verifies 8dbe0be2 copies the raw
// candidate finishReason (or nil when empty) into providerMetadata.google.finishReason.
func TestImage_GeminiPath_FinishReasonMetadata(t *testing.T) {
	t.Run("exposes IMAGE_SAFETY finish reason", func(t *testing.T) {
		body := `{
		  "candidates": [
		    {
		      "content": { "role": "model", "parts": [] },
		      "finishReason": "IMAGE_SAFETY"
		    }
		  ]
		}`
		f := &recordingFetcher{responses: []*http.Response{testResponse(200, body)}}
		p := CreateGoogle(ProviderSettings{
			BaseURL: "https://example.test/v1beta",
			APIKey:  "secret",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		result, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "blocked prompt",
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		gm, ok := result.ProviderMetadata["google"].(map[string]any)
		if !ok {
			t.Fatalf("ProviderMetadata.google = %T", result.ProviderMetadata["google"])
		}
		if gm["finishReason"] != "IMAGE_SAFETY" {
			t.Errorf("finishReason = %v, want IMAGE_SAFETY", gm["finishReason"])
		}
		imagesMeta, ok := gm["images"].([]map[string]any)
		if !ok || len(imagesMeta) != 0 {
			t.Errorf("images = %#v, want empty slice", gm["images"])
		}
	})

	t.Run("sets finishReason to nil when raw finish reason is absent", func(t *testing.T) {
		body := `{
		  "candidates": [
		    {
		      "content": {
		        "role": "model",
		        "parts": [
		          { "inlineData": { "mimeType": "image/png", "data": "PNG" } }
		        ]
		      }
		    }
		  ]
		}`
		f := &recordingFetcher{responses: []*http.Response{testResponse(200, body)}}
		p := CreateGoogle(ProviderSettings{
			BaseURL: "https://example.test/v1beta",
			APIKey:  "secret",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 0},
		})
		result, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "draw",
		})
		if err != nil {
			t.Fatalf("DoGenerate error = %v", err)
		}
		gm := result.ProviderMetadata["google"].(map[string]any)
		val, exists := gm["finishReason"]
		if !exists {
			t.Fatal("finishReason key missing from ProviderMetadata.google")
		}
		if val != nil {
			t.Errorf("finishReason = %v, want nil", val)
		}
	})
}

// TestImage_GeminiPath_WarnsOnSize asserts Size produces an unsupported warning.
func TestImage_GeminiPath_WarnsOnSize(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	result, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "draw",
		Size:   "1024x1024",
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if !hasWarning(result.Warnings, "unsupported", "size") {
		t.Fatalf("warnings = %v, want one with Type=unsupported Feature=size", result.Warnings)
	}
}

// TestImage_GeminiPath_GoogleSearchToolAdded asserts that when the
// googleSearch provider option is set, the LM call receives a Tool entry
// with the right id.
func TestImage_GeminiPath_GoogleSearchToolAdded(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	_, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "draw a cat",
		ProviderOptions: ProviderOptions{
			"google": map[string]any{
				"googleSearch": map[string]any{
					"searchTypes": map[string]any{"webSearch": map[string]any{}},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	bodyBytes := readRequestBody(f.requests[0])
	var body map[string]any
	if err := json.Unmarshal(bodyBytes, &body); err != nil {
		t.Fatal(err)
	}
	tools, ok := body["tools"].([]any)
	if !ok || len(tools) == 0 {
		t.Fatalf("body.tools = %v (want non-empty)", body["tools"])
	}
	first, ok := tools[0].(map[string]any)
	if !ok {
		t.Fatalf("body.tools[0] = %T", tools[0])
	}
	if _, ok := first["googleSearch"]; !ok {
		t.Fatalf("body.tools[0] = %v (want googleSearch key)", first)
	}
}

// TestImage_GeminiPath_ImageFileInputs verifies the user prompt contains
// image file parts (URL with fileData, data/base64 with inlineData).
func TestImage_GeminiPath_ImageFileInputs(t *testing.T) {
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	payload := []byte("png-bytes")
	b64 := base64.StdEncoding.EncodeToString(payload)
	_, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files: []ImageFile{
			{Type: "url", URL: "https://cdn.test/source.png", MediaType: "image/png"},
			{Type: "data", Data: payload, MediaType: "image/jpeg"},
			{Type: "base64", Base64: b64, MediaType: "image/png"},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	bodyBytes := readRequestBody(f.requests[0])
	var body map[string]any
	if err := json.Unmarshal(bodyBytes, &body); err != nil {
		t.Fatal(err)
	}
	contents, ok := body["contents"].([]any)
	if !ok || len(contents) != 1 {
		t.Fatalf("body.contents = %v", body["contents"])
	}
	parts := contents[0].(map[string]any)["parts"].([]any)
	if len(parts) != 4 {
		t.Fatalf("parts = %d, want 4: %v", len(parts), parts)
	}
	if parts[0].(map[string]any)["text"] != "edit" {
		t.Errorf("parts[0].text = %v", parts[0])
	}
	urlPart := parts[1].(map[string]any)
	fd, ok := urlPart["fileData"].(map[string]any)
	if !ok {
		t.Fatalf("parts[1] = %v (want fileData)", urlPart)
	}
	if fd["fileUri"] != "https://cdn.test/source.png" {
		t.Errorf("fileUri = %v", fd["fileUri"])
	}
	if fd["mimeType"] != "image/png" {
		t.Errorf("mimeType = %v", fd["mimeType"])
	}
	dataPart := parts[2].(map[string]any)
	id, ok := dataPart["inlineData"].(map[string]any)
	if !ok {
		t.Fatalf("parts[2] = %v (want inlineData)", dataPart)
	}
	if id["data"] != b64 {
		t.Errorf("data = %v, want %v", id["data"], b64)
	}
	if id["mimeType"] != "image/jpeg" {
		t.Errorf("mimeType = %v", id["mimeType"])
	}
}

// TestImage_GeminiPath_SkipsNonImageParts asserts that non-image inlineData
// parts in the language model response are NOT returned in the image list.
func TestImage_GeminiPath_SkipsNonImageParts(t *testing.T) {
	body := `{
	  "candidates": [
	    {
	      "content": {
	        "role": "model",
	        "parts": [
		  { "text": "here is your image" },
		  { "inlineData": { "mimeType": "image/png", "data": "PNG" } },
		  { "inlineData": { "mimeType": "application/json", "data": "JSON" } }
		]
	      },
	      "finishReason": "STOP"
	    }
	  ]
	}`
	f := &recordingFetcher{responses: []*http.Response{testResponse(200, body)}}
	p := CreateGoogle(ProviderSettings{
		BaseURL: "https://example.test/v1beta",
		APIKey:  "secret",
		Fetch:   f,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	result, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "draw",
	})
	if err != nil {
		t.Fatalf("DoGenerate error = %v", err)
	}
	if len(result.Images) != 1 || result.Images[0] != "PNG" {
		t.Fatalf("Images = %v", result.Images)
	}
}

// ---- Dispatch / capabilities / MaxImagesPerCall tests ----

// TestImage_IsGeminiImageModel covers the boundary-aware prefix check.
func TestImage_IsGeminiImageModel(t *testing.T) {
	cases := []struct {
		id   string
		want bool
	}{
		{"gemini-2.5-flash-image", true},
		{"gemini-2.5-flash-image-preview", true},
		{"gemini-3-pro-image-preview", true},
		{"gemini-3.1-flash-image-preview", true},
		{"gemini-nano-banana-2.1", true},
		{"gemini-nano-banana-3", true},
		{"gemini-2.5-pro", true},
		{"imagen-4.0-generate-001", false},
		{"imagen-4.0-ultra-generate-001", false},
		{"imagen-4.0-fast-generate-001", false},
		{"legacy-image-model", false},
		{"gemini2-flash-image", false},
		{"my-gemini-2.5-flash-image", false},
		{"nano-banana", false},
		{"nano-banana-pro-preview", false},
	}
	for _, c := range cases {
		if got := isGeminiImageModel(c.id); got != c.want {
			t.Errorf("isGeminiImageModel(%q) = %v, want %v", c.id, got, c.want)
		}
	}
}

// TestImage_Capabilities_FileAndMaskInputs verifies file/mask capability
// advertisement matches upstream googleImageModelsWithFileInputSupport.
func TestImage_Capabilities_FileAndMaskInputs(t *testing.T) {
	p := CreateGoogle(ProviderSettings{BaseURL: "https://example.test/v1beta", APIKey: "secret"})
	cases := []struct {
		id       string
		wantFile *bool
		wantMask *bool
	}{
		{"gemini-2.5-flash-image", new(true), new(false)},
		{"gemini-3-pro-image-preview", new(true), new(false)},
		{"gemini-3.1-flash-image-preview", new(true), new(false)},
		{"gemini-nano-banana-2.1", new(true), new(false)},
		{"gemini-nano-banana-3", new(true), new(false)},
		{"gemini-2.5-pro", nil, nil},
		{"gemini-3-pro-preview", nil, nil},
		{"gemini-custom", nil, nil},
		{"legacy-image-model", nil, nil},
	}
	for _, c := range cases {
		im := p.ImageModel(c.id).(*googleImageModel)
		if got := im.SupportsFileInputs(); !equalBoolPtr(got, c.wantFile) {
			t.Errorf("%s SupportsFileInputs() = %v, want %v", c.id, got, c.wantFile)
		}
		if got := im.SupportsMaskInputs(); !equalBoolPtr(got, c.wantMask) {
			t.Errorf("%s SupportsMaskInputs() = %v, want %v", c.id, got, c.wantMask)
		}
	}
}

// TestImage_MaxImagesPerCall covers the default (1) and explicit override.
func TestImage_MaxImagesPerCall(t *testing.T) {
	p := CreateGoogle(ProviderSettings{BaseURL: "https://example.test/v1beta", APIKey: "secret"})
	for _, id := range []string{
		"gemini-2.5-flash-image",
		"gemini-nano-banana-2.1",
		"gemini-nano-banana-3",
	} {
		if got := p.ImageModel(id).MaxImagesPerCall(); got != 1 {
			t.Errorf("ImageModel(%q).MaxImagesPerCall() = %d, want 1", id, got)
		}
	}
	override := 5
	if got := p.ImageModel("gemini-2.5-flash-image", ImageModelSettings{MaxImagesPerCall: &override}).MaxImagesPerCall(); got != 5 {
		t.Errorf("override MaxImagesPerCall = %d, want 5", got)
	}
}

// TestImage_DispatchGeminiToGenerateContent verifies Gemini image models
// (including nano-banana-2.1 and nano-banana-3) route to :generateContent.
func TestImage_DispatchGeminiToGenerateContent(t *testing.T) {
	for _, modelID := range []string{
		"gemini-2.5-flash-image",
		"gemini-nano-banana-2.1",
		"gemini-nano-banana-3",
	} {
		t.Run(modelID, func(t *testing.T) {
			f := &recordingFetcher{responses: []*http.Response{testResponse(200, geminiImageResponseBody)}}
			p := CreateGoogle(ProviderSettings{
				BaseURL: "https://example.test/v1beta",
				APIKey:  "secret",
				Fetch:   f,
				Retry:   &RetryOptions{MaxRetries: 0},
			})
			_, err := p.ImageModel(modelID).DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			wantSuffix := "/models/" + modelID + ":generateContent"
			if !strings.HasSuffix(f.requests[0].URL.Path, wantSuffix) {
				t.Errorf("path = %q (want suffix %q)", f.requests[0].URL.Path, wantSuffix)
			}
		})
	}
}

// TestImage_ProviderErrorPropagated asserts that the HTTP error path uses
// the same APICallError machinery as the rest of the provider.
func TestImage_ProviderErrorPropagated(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"error":{"code":500,"message":"kaboom","status":"INTERNAL"}}`))
	}))
	t.Cleanup(srv.Close)
	p := CreateGoogle(ProviderSettings{
		BaseURL: srv.URL + "/v1beta",
		APIKey:  "secret",
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	_, err := p.ImageModel("gemini-2.5-flash-image").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "draw"})
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("err = %T, want *APICallError", err)
	}
	if apiErr.Status != http.StatusInternalServerError {
		t.Errorf("Status = %d", apiErr.Status)
	}
}

// ---- helpers ----

func hasWarning(warnings []Warning, wantType, wantFeature string) bool {
	for _, w := range warnings {
		if w.Type == wantType && w.Feature == wantFeature {
			return true
		}
	}
	return false
}

func equalBoolPtr(a, b *bool) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}
