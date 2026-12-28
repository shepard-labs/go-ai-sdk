package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
	"sync"
	"testing"
)

// upstreamMediaFetcher records all requests (and bodies) and delegates
// responses to fn. Safe for concurrent use by stream tests.
type upstreamMediaFetcher struct {
	mu       sync.Mutex
	requests []*http.Request
	bodies   [][]byte
	fn       func(req *http.Request, body []byte) (*http.Response, error)
}

func (f *upstreamMediaFetcher) Do(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		body, _ = io.ReadAll(req.Body)
	}
	f.mu.Lock()
	f.requests = append(f.requests, req)
	f.bodies = append(f.bodies, body)
	f.mu.Unlock()
	if f.fn != nil {
		return f.fn(req, body)
	}
	return response(200, `{"data":[{"b64_json":"aGk="}]}`), nil
}

func (f *upstreamMediaFetcher) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.requests)
}

func (f *upstreamMediaFetcher) lastBody(t *testing.T) []byte {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.bodies) == 0 {
		t.Fatal("no requests recorded")
	}
	return f.bodies[len(f.bodies)-1]
}

func (f *upstreamMediaFetcher) lastContentType(t *testing.T) string {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.requests) == 0 {
		t.Fatal("no requests recorded")
	}
	return f.requests[len(f.requests)-1].Header.Get("Content-Type")
}

func parseUpstreamMediaMultipart(t *testing.T, contentType string, body []byte) *multipart.Form {
	t.Helper()
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		t.Fatalf("ParseMediaType: %v", err)
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	form, err := mr.ReadForm(64 << 20)
	if err != nil {
		t.Fatalf("ReadForm: %v", err)
	}
	return form
}

func multipartPartBytes(t *testing.T, form *multipart.Form, field string, idx int) ([]byte, string) {
	t.Helper()
	files := form.File[field]
	if idx >= len(files) {
		t.Fatalf("missing file part %q[%d], have %v", field, idx, form.File)
	}
	fh := files[idx]
	f, err := fh.Open()
	if err != nil {
		t.Fatalf("open file part: %v", err)
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		t.Fatalf("read file part: %v", err)
	}
	return data, fh.Filename
}

func assertInvalidPromptErr(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("expected InvalidPromptError, got nil")
	}
	var ipe InvalidPromptError
	if !errors.As(err, &ipe) {
		t.Fatalf("expected InvalidPromptError, got %T: %v", err, err)
	}
}

func TestImageQualityXHighAndMaxForGptImage25Plus(t *testing.T) {
	validModels := []string{
		"gpt-image-2.5-flare",
		"gpt-image-2.5-sunburst",
		"gpt-image-2.5-flare-2026-09-08",
		"gpt-image-2.5-sunburst-2026-09-08",
		"gpt-image-2.5",
		"gpt-image-2.6-flare",
		"gpt-image-2.6-sunburst",
		"gpt-image-3",
	}
	for _, model := range validModels {
		for _, q := range []string{"xhigh", "max"} {
			if err := validateImageQuality(model, q); err != nil {
				t.Errorf("validateImageQuality(%q, %q) = %v, want nil", model, q, err)
			}
		}
	}
	// Low/medium/high/auto stay valid on both generations.
	for _, q := range []string{"low", "medium", "high", "auto"} {
		if err := validateImageQuality("gpt-image-2", q); err != nil {
			t.Errorf("gpt-image-2 %q: %v", q, err)
		}
		if err := validateImageQuality("gpt-image-2.5-flare", q); err != nil {
			t.Errorf("gpt-image-2.5-flare %q: %v", q, err)
		}
	}
	for _, model := range []string{"gpt-image-2", "gpt-image-1.5", "gpt-image-1"} {
		for _, q := range []string{"xhigh", "max"} {
			err := validateImageQuality(model, q)
			assertInvalidPromptErr(t, err)
		}
	}

	// End-to-end: generate with xhigh on gpt-image-2.5-flare sends quality.
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Image("gpt-image-2.5-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "vector",
		ProviderOptions: ProviderOptions{"openai": map[string]any{"quality": "xhigh"}},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	body := decodeRequestBody(t, f.lastBody(t))
	if body["quality"] != "xhigh" {
		t.Errorf("body quality = %v, want xhigh", body["quality"])
	}
	if _, has := body["response_format"]; has {
		t.Errorf("gpt-image-2.5 should omit response_format: %v", body)
	}
	// Edit quality xhigh on 2.5 also forwarded and validated.
	_, err = p.Image("gpt-image-2").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "bytes", Data: []byte("png"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{
			"openai": map[string]any{"quality": "xhigh"},
		},
	})
	assertInvalidPromptErr(t, err)
}

func TestImageGptImage25And26DefaultResponseFormat(t *testing.T) {
	for _, model := range []string{"gpt-image-2.5", "gpt-image-2.6", "gpt-image-2.5-flare", "gpt-image-2.6-sunburst", "gpt-image-2"} {
		if !hasDefaultResponseFormat(model) {
			t.Errorf("hasDefaultResponseFormat(%q) = false, want true", model)
		}
	}
}

func TestImage26GenerateOptionsWire(t *testing.T) {
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "animated",
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"complexity":       "medium",
			"safetyIdentifier": "hash-123",
			"outputFormat":     "gif",
			"frameCount":       12,
			"frameDurationMs":  100,
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	body := decodeRequestBody(t, f.lastBody(t))
	if body["complexity"] != "medium" {
		t.Errorf("complexity: %v", body["complexity"])
	}
	if body["safety_identifier"] != "hash-123" {
		t.Errorf("safety_identifier: %v", body["safety_identifier"])
	}
	if body["output_format"] != "gif" {
		t.Errorf("output_format: %v", body["output_format"])
	}
	if body["frame_count"] != float64(12) {
		t.Errorf("frame_count: %v", body["frame_count"])
	}
	if body["frame_duration_ms"] != float64(100) {
		t.Errorf("frame_duration_ms: %v", body["frame_duration_ms"])
	}
}

func TestImage26OptionValidationErrors(t *testing.T) {
	cases := []map[string]any{
		{"complexity": "ultra"},
		{"safetyIdentifier": strings.Repeat("a", 129)},
		{"frameCount": 1},
		{"frameCount": 65},
		{"frameCount": 2.5},
		{"frameDurationMs": 19},
		{"frameDurationMs": 2001},
	}
	for _, po := range cases {
		f := &upstreamMediaFetcher{}
		p := newOpenAIForTest(f, "https://example.test/v1")
		_, err := p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "x",
			ProviderOptions: ProviderOptions{"openai": po},
		})
		assertInvalidPromptErr(t, err)
		if f.count() != 0 {
			t.Errorf("no HTTP request expected on invalid options %v", po)
		}
	}

	// Boundary values pass.
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	for _, bounds := range []map[string]any{
		{"frameCount": 2, "frameDurationMs": 20},
		{"frameCount": 64, "frameDurationMs": 2000},
		{"safetyIdentifier": strings.Repeat("b", 128)},
	} {
		_, err := p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt:          "x",
			ProviderOptions: ProviderOptions{"openai": bounds},
		})
		if err != nil {
			t.Errorf("boundary options %v should pass: %v", bounds, err)
		}
	}
}

func TestImageEditOptionsAndModerationMultipart(t *testing.T) {
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "bytes", Data: []byte("fake-png"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"complexity":       "low",
			"safetyIdentifier": "safe-id",
			"moderation":       "low",
			"quality":          "high",
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate edit: %v", err)
	}
	form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
	for key, want := range map[string]string{
		"complexity":        "low",
		"safety_identifier": "safe-id",
		"moderation":        "low",
		"quality":           "high",
	} {
		got := form.Value[key]
		if len(got) != 1 || got[0] != want {
			t.Errorf("field %q = %v, want [%s]", key, got, want)
		}
	}

	// Invalid complexity / safetyIdentifier on edit rejected pre-flight.
	_, err = p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "edit",
		Files:           []ImageFile{{Type: "bytes", Data: []byte("x")}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"complexity": "bad"}},
	})
	assertInvalidPromptErr(t, err)
	_, err = p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "edit",
		Files:           []ImageFile{{Type: "bytes", Data: []byte("x")}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"safetyIdentifier": strings.Repeat("z", 200)}},
	})
	assertInvalidPromptErr(t, err)
}

func TestImageSVGGenerateAndEdit(t *testing.T) {
	// Generate: svg body with only non-empty keys + svgUsage metadata.
	f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		return response(200, `{"data":[{"b64_json":"PHN2Zy8+"}],"output_format":"svg","svg_usage":{"model":"gpt-5.2","input_tokens":120,"output_tokens":30,"reasoning_tokens":10,"total_tokens":160}}`), nil
	}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	res, err := p.Image("gpt-image-2.6-sunburst").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "draw logo",
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"outputFormat": "svg",
			"svg": map[string]any{
				"model":     "gpt-5.2",
				"reasoning": map[string]any{"effort": "high"},
			},
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate svg: %v", err)
	}
	body := decodeRequestBody(t, f.lastBody(t))
	if body["output_format"] != "svg" {
		t.Errorf("output_format: %v", body["output_format"])
	}
	svg, ok := body["svg"].(map[string]any)
	if !ok {
		t.Fatalf("svg missing: %v", body)
	}
	if svg["model"] != "gpt-5.2" {
		t.Errorf("svg.model: %v", svg["model"])
	}
	if r, ok := svg["reasoning"].(map[string]any); !ok || r["effort"] != "high" {
		t.Errorf("svg.reasoning: %v", svg["reasoning"])
	}
	pm, _ := res.ProviderMetadata["openai"].(map[string]any)
	imgsMeta, _ := pm["images"].([]map[string]any)
	if len(imgsMeta) != 1 {
		t.Fatalf("expected 1 image metadata entry, got %v", pm["images"])
	}
	su, _ := imgsMeta[0]["svgUsage"].(map[string]any)
	if su == nil {
		t.Fatalf("svgUsage missing per-image in ProviderMetadata: %v", res.ProviderMetadata)
	}
	if imgsMeta[0]["outputFormat"] != "svg" {
		t.Errorf("per-image outputFormat = %v, want svg", imgsMeta[0]["outputFormat"])
	}
	if su["model"] != "gpt-5.2" || su["inputTokens"] != float64(120) || su["outputTokens"] != float64(30) ||
		su["reasoningTokens"] != float64(10) || su["totalTokens"] != float64(160) {
		t.Errorf("svgUsage fields: %v", su)
	}

	// Partial svg option omits empty sub-keys.
	f2 := &upstreamMediaFetcher{}
	p2 := newOpenAIForTest(f2, "https://example.test/v1")
	_, err = p2.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "x",
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"outputFormat": "svg",
			"svg":          map[string]any{"model": "gpt-5", "reasoning": map[string]any{"effort": ""}},
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate svg partial: %v", err)
	}
	b2 := decodeRequestBody(t, f2.lastBody(t))
	svg2 := b2["svg"].(map[string]any)
	if svg2["model"] != "gpt-5" {
		t.Errorf("svg2.model: %v", svg2)
	}
	if _, has := svg2["reasoning"]; has {
		t.Errorf("empty svg.reasoning should be omitted: %v", svg2)
	}

	// svg n>1 rejected on generate (n from ProviderOptions) and edit.
	_, err = p.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "x",
		ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFormat": "svg", "n": 2}},
	})
	assertInvalidPromptErr(t, err)

	// Edit: multipart svg fields + svg n>1 check.
	fEdit := &upstreamMediaFetcher{}
	pEdit := newOpenAIForTest(fEdit, "https://example.test/v1")
	_, err = pEdit.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "svg edit",
		Files:  []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"outputFormat": "svg",
			"svg":          map[string]any{"model": "gpt-5", "reasoning": map[string]any{"effort": "low"}},
		}},
	})
	if err != nil {
		t.Fatalf("edit svg: %v", err)
	}
	form := parseUpstreamMediaMultipart(t, fEdit.lastContentType(t), fEdit.lastBody(t))
	if form.Value["output_format"][0] != "svg" || form.Value["svg[model]"][0] != "gpt-5" || form.Value["svg[reasoning][effort]"][0] != "low" {
		t.Errorf("edit svg form fields: %v", form.Value)
	}
	_, err = pEdit.Image("gpt-image-2.6-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "svg edit",
		Files:           []ImageFile{{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFormat": "svg", "n": 3}},
	})
	assertInvalidPromptErr(t, err)
}

func TestImageEditMarkupDataURLAndMaskConflict(t *testing.T) {
	rawPNG := []byte("fake-markup-png-bytes")
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(rawPNG)

	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Image("gpt-image-2.5-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "markup edit",
		Files:  []ImageFile{{Type: "bytes", Data: []byte("base-image"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"markup": dataURL,
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate markup: %v", err)
	}
	form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
	got, name := multipartPartBytes(t, form, "markup", 0)
	if !bytes.Equal(got, rawPNG) {
		t.Errorf("markup bytes mismatch: %q", got)
	}
	if name == "" {
		t.Error("markup filename should not be empty")
	}

	// Conflict with mask.
	_, err = p.Image("gpt-image-2.5-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "markup edit",
		Files:  []ImageFile{{Type: "bytes", Data: []byte("base"), MediaType: "image/png"}},
		Mask:   &ImageFile{Type: "bytes", Data: []byte("mask"), MediaType: "image/png"},
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"markup": dataURL,
		}},
	})
	assertInvalidPromptErr(t, err)
	if !strings.Contains(err.Error(), "`markup` cannot be combined with `mask`") {
		t.Errorf("conflict error message: %v", err)
	}

	// Non-base64 data URL rejected.
	_, err = p.Image("gpt-image-2.5-flare").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt:          "markup edit",
		Files:           []ImageFile{{Type: "bytes", Data: []byte("base"), MediaType: "image/png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{"markup": "data:image/png,plain"}},
	})
	assertInvalidPromptErr(t, err)
}

func TestImageEditURLDownloadUsesDownloadFetchWithoutAuth(t *testing.T) {
	downloadBytes := []byte{0x89, 'P', 'N', 'G', 0, 0, 0, 0}
	dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		resp := response(200, string(downloadBytes))
		resp.Header.Set("Content-Type", "image/png")
		return resp, nil
	}}
	mainF := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		return response(200, `{"data":[{"b64_json":"aGk="}]}`), nil
	}}
	p := newOpenAIForTest(mainF, "https://example.test/v1")
	p.downloadFetch = dl
	p.headers.Set("OpenAI-Organization", "org-secret")

	_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/source.png"}},
		Mask:   &ImageFile{Type: "url", URL: "https://cdn.test/mask.png"},
	})
	if err != nil {
		t.Fatalf("DoGenerate edit with URL mask: %v", err)
	}
	_, err = p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/source.png"}},
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"markup": "https://cdn.test/markup.png",
		}},
	})
	if err != nil {
		t.Fatalf("DoGenerate edit with URL markup: %v", err)
	}
	if dl.count() != 4 {
		t.Fatalf("downloadFetch calls = %d, want 4 (2 images + mask + markup)", dl.count())
	}
	for _, req := range dl.requests {
		if req.Method != http.MethodGet {
			t.Errorf("download method = %s", req.Method)
		}
		if req.Header.Get("Authorization") != "" || req.Header.Get("OpenAI-Organization") != "" {
			t.Errorf("auth headers leaked to download: %v", req.Header)
		}
	}
	// Main fetcher only got the upload POSTs, never the untrusted URLs.
	if mainF.count() != 2 {
		t.Fatalf("main fetcher calls = %d, want 2", mainF.count())
	}
	form := parseUpstreamMediaMultipart(t, mainF.lastContentType(t), mainF.lastBody(t))
	imgBytes, name := multipartPartBytes(t, form, "image", 0)
	if !bytes.Equal(imgBytes, downloadBytes) || name != "source.png" {
		t.Errorf("image part = %q name=%q, want downloaded bytes and source.png", imgBytes, name)
	}
	markupBytes, _ := multipartPartBytes(t, form, "markup", 0)
	if !bytes.Equal(markupBytes, downloadBytes) {
		t.Errorf("markup part = %q, want downloaded bytes", markupBytes)
	}
}

func TestImageEditURLDownloadFallsBackToFetch(t *testing.T) {
	downloadBytes := []byte("from-main-fetch")
	f := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
		if req.URL.Host == "cdn.test" {
			return response(200, string(downloadBytes)), nil
		}
		return response(200, `{"data":[{"b64_json":"aGk="}]}`), nil
	}}
	p := newOpenAIForTest(f, "https://example.test/v1")
	// downloadFetch is nil -> falls back to p.fetch.
	_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/pic.jpg"}},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
	imgBytes, _ := multipartPartBytes(t, form, "image", 0)
	if !bytes.Equal(imgBytes, downloadBytes) {
		t.Errorf("image part = %q, want %q", imgBytes, downloadBytes)
	}
}

func TestImageEditURLDownloadContextCancellationAndErrors(t *testing.T) {
	t.Run("cancel during download aborts before upload", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			// Verify ctx is attached, then cancel while request is in flight.
			cancel()
			<-req.Context().Done()
			return nil, req.Context().Err()
		}}
		mainF := &upstreamMediaFetcher{}
		p := newOpenAIForTest(mainF, "https://example.test/v1")
		p.downloadFetch = dl
		_, err := p.Image("gpt-image-1").DoGenerate(ctx, ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/slow.png"}},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if mainF.count() != 0 {
			t.Errorf("no upload POST expected after download cancellation, got %d calls", mainF.count())
		}
	})

	t.Run("pre-cancelled context skips download", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		dl := &upstreamMediaFetcher{}
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = dl
		_, err := p.Image("gpt-image-1").DoGenerate(ctx, ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/a.png"}},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if dl.count() != 0 {
			t.Errorf("downloadFetch should not run with cancelled ctx")
		}
	})

	t.Run("non-2xx download errors", func(t *testing.T) {
		dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(404, "not found"), nil
		}}
		mainF := &upstreamMediaFetcher{}
		p := newOpenAIForTest(mainF, "https://example.test/v1")
		p.downloadFetch = dl
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/missing.png"}},
		})
		if err == nil {
			t.Fatal("expected error for non-2xx download")
		}
		if mainF.count() != 0 {
			t.Errorf("no upload POST expected after failed download")
		}
	})

	t.Run("32 MiB cap enforced", func(t *testing.T) {
		dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return &http.Response{
				StatusCode: 200,
				Header:     http.Header{},
				Body:       io.NopCloser(io.LimitReader(&repeatingByteReader{}, maxImageDownloadBytes+1)),
			}, nil
		}}
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = dl
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/huge.png"}},
		})
		if err == nil || !strings.Contains(err.Error(), "32 MiB") {
			t.Fatalf("expected size cap error, got %v", err)
		}
	})
}

type repeatingByteReader struct{}

func (r *repeatingByteReader) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = 'a'
	}
	return len(p), nil
}

func TestImageSupportsFileAndMaskInputs(t *testing.T) {
	p := newOpenAIForTest(&recordingFetcher{}, "https://example.test/v1")
	boolVal := func(b *bool) string {
		if b == nil {
			return "nil"
		}
		return fmt.Sprint(*b)
	}
	cases := map[string]string{
		"dall-e-2":                          "true",
		"gpt-image-1":                       "true",
		"gpt-image-1.5":                     "true",
		"gpt-image-2":                       "true",
		"gpt-image-2.5-flare":               "true",
		"gpt-image-2.5-flare-2026-09-08":    "true",
		"gpt-image-2.5-sunburst":            "true",
		"gpt-image-2.5-sunburst-2026-09-08": "true",
		"chatgpt-image-latest":              "true",
		"dall-e-3":                          "false",
		"unknown-image-model":               "nil",
	}
	for model, want := range cases {
		m := p.Image(model)
		if got := boolVal(m.SupportsFileInputs()); got != want {
			t.Errorf("SupportsFileInputs(%q) = %s, want %s", model, got, want)
		}
		if got := boolVal(m.SupportsMaskInputs()); got != want {
			t.Errorf("SupportsMaskInputs(%q) = %s, want %s", model, got, want)
		}
	}
}
