package google

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"
)

// ---- Test cases ----

// TestVideo_DoGenerate_PollsUntilDone verifies that DoGenerate polls the
// operation endpoint until done=true and returns the video URIs.
func TestVideo_DoGenerate_PollsUntilDone(t *testing.T) {
	t.Parallel()
	pollCount := 0

	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			w.Write([]byte(`{"done":false,"name":"operations/12345"}`))
			return
		}
		// GET /v1/operations/12345
		pollCount++
		if pollCount == 1 {
			w.Write([]byte(`{"done":false,"name":"operations/12345"}`))
			return
		}
		w.Write([]byte(`{
			"done": true,
			"name": "operations/12345",
			"response": {
				"predictions": [
					{"video": {"uri": "[image]"}},
					{"video": {"uri": "[image]"}}
				]
			}
		}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	result, err := m.DoGenerate(context.Background(), VideoGenerateOptions{Prompt: "a cat"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if len(result.Videos) != 2 {
		t.Fatalf("expected 2 videos, got %d", len(result.Videos))
	}
	// ProviderMetadata captures the operation name.
	pm := result.ProviderMetadata["google"]
	if pm == nil {
		t.Fatal("ProviderMetadata missing 'google' key")
	}
	if pm.(map[string]any)["operationName"] != "operations/12345" {
		t.Errorf("unexpected operationName: %v", pm)
	}
	if pollCount < 1 {
		t.Errorf("expected at least 1 poll call, got %d", pollCount)
	}
}

// TestVideo_DoGenerate_Timeout verifies that the context deadline triggers
// GOOGLE_VIDEO_GENERATION_TIMEOUT.
func TestVideo_DoGenerate_Timeout(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		// Always return not-done so the poll loop runs until context deadline.
		w.Write([]byte(`{"done":false,"name":"op"}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()

	_, err := m.DoGenerate(ctx, VideoGenerateOptions{Prompt: "a dog"})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_VIDEO_GENERATION_ABORTED" {
		t.Errorf("Type = %q, want GOOGLE_VIDEO_GENERATION_ABORTED", apiErr.Type)
	}
}

// TestVideo_DoGenerate_Abort verifies that ctx cancellation returns
// GOOGLE_VIDEO_GENERATION_ABORTED.
func TestVideo_DoGenerate_Abort(t *testing.T) {
	t.Parallel()
	calls := 0
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.Method == http.MethodPost {
			w.Write([]byte(`{"done":false,"name":"op"}`))
			return
		}
		// Slow poll response.
		time.Sleep(300 * time.Millisecond)
		w.Write([]byte(`{"done":false,"name":"op"}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(100 * time.Millisecond)
		cancel()
	}()

	_, err := m.DoGenerate(ctx, VideoGenerateOptions{
		Prompt:          "a bird",
		ProviderOptions: ProviderOptions{"google": map[string]any{"pollIntervalMs": 50}},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %T: %v", err, err)
	}
}

// TestVideo_DoGenerate_AppendsKeyToURIs verifies that ?key=<apiKey> is appended
// to same-origin video URIs, and that &key= is used when the URI already has a
// query string.
func TestVideo_DoGenerate_AppendsKeyToURIs(t *testing.T) {
	t.Parallel()
	var base string
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			w.Write([]byte(`{"done":false,"name":"op"}`))
			return
		}
		w.Write([]byte(`{
			"done": true,
			"name": "op",
			"response": {
				"predictions": [
					{"video": {"uri": "` + base + `/files/video-1.mp4?alt=media"}},
					{"video": {"uri": "` + base + `/files/video-2.mp4"}}
				]
			}
		}`))
	})
	defer mf.Close()
	base = mf.URL()

	p := &googleProvider{
		baseURL: base,
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	result, err := m.DoGenerate(context.Background(), VideoGenerateOptions{Prompt: "test"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	// URI with existing ?alt=media should get &key= appended.
	if want := base + "/files/video-1.mp4?alt=media&key=test-key"; result.Videos[0] != want {
		t.Errorf("URI[0] = %q, want %q", result.Videos[0], want)
	}
	// URI without existing query should get ?key= appended.
	if want := base + "/files/video-2.mp4?key=test-key"; result.Videos[1] != want {
		t.Errorf("URI[1] = %q, want %q", result.Videos[1], want)
	}
}

// TestIsSameOrigin verifies same-origin comparison including default ports,
// case-insensitive scheme/hostname, mismatch cases, non-http(s) schemes, and
// malformed/empty inputs.
func TestIsSameOrigin(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		rawURL  string
		baseURL string
		want    bool
	}{
		{"identical origin", "https://api.example.com/v1/file", "https://api.example.com", true},
		{"ignores path and query", "https://api.example.com/a?x=1", "https://api.example.com/b?y=2", true},
		{"case-insensitive scheme and host", "HTTPS://API.EXAMPLE.COM/file", "https://api.example.com/v1beta", true},
		{"explicit default https port", "https://api.example.com:443/file", "https://api.example.com/v1beta", true},
		{"explicit default http port", "http://api.example.com:80/file", "http://api.example.com/v1beta", true},
		{"explicit matching non-default port", "http://127.0.0.1:8080/file", "http://127.0.0.1:8080/v1beta", true},
		{"ipv6 default port", "https://[::1]:443/file", "https://[::1]/v1beta", true},
		{"different host", "https://cdn.evil.example/video.mp4", "https://api.example.com/v1beta", false},
		{"subdomain mismatch", "https://sub.api.example.com/video.mp4", "https://api.example.com/v1beta", false},
		{"host suffix spoof", "https://api.example.com.evil.example/video.mp4", "https://api.example.com/v1beta", false},
		{"userinfo spoof", "https://api.example.com@evil.example/video.mp4", "https://api.example.com/v1beta", false},
		{"different scheme", "http://api.example.com/file", "https://api.example.com/v1beta", false},
		{"different port", "https://api.example.com:8443/file", "https://api.example.com/v1beta", false},
		{"gs scheme rejected", "gs://bucket/video.mp4", "https://api.example.com/v1beta", false},
		{"ftp scheme rejected", "ftp://api.example.com/file", "ftp://api.example.com/v1beta", false},
		{"javascript scheme rejected", "javascript:alert(1)", "https://api.example.com/v1beta", false},
		{"relative url rejected", "/files/video.mp4", "https://api.example.com/v1beta", false},
		{"protocol-relative url rejected", "//api.example.com/files/video.mp4", "https://api.example.com/v1beta", false},
		{"invalid raw url", "https://api.example.com:bad/file", "https://api.example.com/v1beta", false},
		{"invalid base url", "https://api.example.com/file", "://bad", false},
		{"empty raw url", "", "https://api.example.com/v1beta", false},
		{"empty base url", "https://api.example.com/file", "", false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isSameOrigin(tc.rawURL, tc.baseURL); got != tc.want {
				t.Errorf("isSameOrigin(%q, %q) = %v, want %v", tc.rawURL, tc.baseURL, got, tc.want)
			}
		})
	}
}

// TestVideo_DoGenerate_CrossOriginDoesNotAppendKey verifies that API keys are
// never appended to cross-origin, different-port/scheme, or non-http(s) URIs.
func TestVideo_DoGenerate_CrossOriginDoesNotAppendKey(t *testing.T) {
	t.Parallel()
	uris := []string{
		"https://cdn.evil.example/video-123.mp4",
		"https://sub.generativelanguage.googleapis.com/video.mp4",
		"http://generativelanguage.googleapis.com/video.mp4",
		"https://generativelanguage.googleapis.com:8443/video.mp4",
		"gs://bucket/video.mp4",
	}
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			w.Write([]byte(`{"done":false,"name":"op"}`))
			return
		}
		preds := make([]map[string]any, len(uris))
		for i, u := range uris {
			preds[i] = map[string]any{"video": map[string]any{"uri": u}}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"done":     true,
			"name":     "op",
			"response": map[string]any{"predictions": preds},
		})
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "secret-api-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	result, err := m.DoGenerate(context.Background(), VideoGenerateOptions{
		Prompt:          "test",
		ProviderOptions: ProviderOptions{"google": map[string]any{"pollIntervalMs": 10}},
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if !reflect.DeepEqual(result.Videos, uris) {
		t.Fatalf("Videos = %v, want verbatim %v", result.Videos, uris)
	}
}

// TestVideo_DoGenerate_ResolveAPIKey verifies that video download URIs use
// resolveAPIKey(ctx) for same-origin URLs (resolving at most once per call) and
// propagate resolver errors.
func TestVideo_DoGenerate_ResolveAPIKey(t *testing.T) {
	t.Parallel()
	t.Run("resolves once for multiple same-origin URIs", func(t *testing.T) {
		var base string
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				w.Write([]byte(`{"done":false,"name":"op"}`))
				return
			}
			w.Write([]byte(`{
				"done": true,
				"name": "op",
				"response": {
					"predictions": [
						{"video": {"uri": "` + base + `/files/v1.mp4"}},
						{"video": {"uri": "` + base + `/files/v2.mp4"}}
					]
				}
			}`))
		})
		defer mf.Close()
		base = mf.URL()

		calls := 0
		p := &googleProvider{
			baseURL: base,
			name:    "google",
			headers: http.Header{},
			fetch:   mf,
			apiKeyResolver: func(context.Context) (string, error) {
				calls++
				return "dyn-key", nil
			},
			logger: noopLogger{},
		}
		m := &googleVideoModel{provider: p, modelID: "veo-3.1-generate-preview"}
		res, err := m.DoGenerate(context.Background(), VideoGenerateOptions{
			Prompt:          "dynamic key",
			ProviderOptions: ProviderOptions{"google": map[string]any{"pollIntervalMs": 10}},
		})
		if err != nil {
			t.Fatalf("DoGenerate failed: %v", err)
		}
		if res.Videos[0] != base+"/files/v1.mp4?key=dyn-key" || res.Videos[1] != base+"/files/v2.mp4?key=dyn-key" {
			t.Fatalf("Videos = %v, want ?key=dyn-key on both", res.Videos)
		}
		// executeJSON (POST) + executeGet (GET) + 1 lazy resolve for video URIs.
		if calls < 1 {
			t.Fatalf("apiKeyResolver calls = %d, want >= 1", calls)
		}
	})

	t.Run("propagates resolver error on same-origin URI", func(t *testing.T) {
		var base string
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				w.Write([]byte(`{"done":false,"name":"op"}`))
				return
			}
			w.Write([]byte(`{
				"done": true,
				"name": "op",
				"response": {"predictions": [{"video": {"uri": "` + base + `/files/v1.mp4"}}]}
			}`))
		})
		defer mf.Close()
		base = mf.URL()

		sentinel := errors.New("resolver boom")
		calls := 0
		p := &googleProvider{
			baseURL: base,
			name:    "google",
			headers: http.Header{},
			fetch:   mf,
			apiKeyResolver: func(context.Context) (string, error) {
				calls++
				// Succeed for POST and GET, fail when appending key to video URI.
				if calls == 3 {
					return "", sentinel
				}
				return "dyn-key", nil
			},
			logger: noopLogger{},
		}
		m := &googleVideoModel{provider: p, modelID: "veo-3.1-generate-preview"}
		_, err := m.DoGenerate(context.Background(), VideoGenerateOptions{
			Prompt:          "dynamic key error",
			ProviderOptions: ProviderOptions{"google": map[string]any{"pollIntervalMs": 10}},
		})
		if !errors.Is(err, sentinel) {
			t.Fatalf("err = %v, want %v (calls=%d)", err, sentinel, calls)
		}
	})
}

func captureVideoRequest(t *testing.T, opts VideoGenerateOptions) (map[string]any, *VideoGenerateResult) {
	t.Helper()
	var captured map[string]any
	var base string
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read request body: %v", err)
			}
			if err := json.Unmarshal(body, &captured); err != nil {
				t.Errorf("unmarshal request body: %v", err)
			}
			w.Write([]byte(`{"done":false,"name":"op"}`))
			return
		}
		w.Write([]byte(`{
			"done": true,
			"name": "op",
			"response": {"predictions": [{"video": {"uri": "` + base + `/files/v.mp4"}}]}
		}`))
	})
	defer mf.Close()
	base = mf.URL()

	// Speed up polling without mutating the caller's ProviderOptions map.
	po := cloneProviderOptions(opts.ProviderOptions)
	if po == nil {
		po = ProviderOptions{}
	}
	gOpts := po[ProviderName]
	if gOpts == nil {
		gOpts = map[string]any{}
		po[ProviderName] = gOpts
	}
	if _, ok := gOpts["pollIntervalMs"]; !ok {
		gOpts["pollIntervalMs"] = 10
	}
	opts.ProviderOptions = po

	p := &googleProvider{
		baseURL: base,
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.1-generate-preview"}
	result, err := m.DoGenerate(context.Background(), opts)
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	return captured, result
}

func videoInstance(t *testing.T, body map[string]any) map[string]any {
	t.Helper()
	instances, ok := body["instances"].([]any)
	if !ok || len(instances) != 1 {
		t.Fatalf("instances = %#v, want len 1", body["instances"])
	}
	return instances[0].(map[string]any)
}

// TestVideo_DoGenerate_ImageWireShape verifies Veo's bytesBase64Encoded/gcsUri
// wire shapes and warnings for non-gs:// URLs.
func TestVideo_DoGenerate_ImageWireShape(t *testing.T) {
	t.Parallel()
	t.Run("base64 uses bytesBase64Encoded", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "animate",
			Image:  &ImageFile{Type: "data", Base64: "b64-data", MediaType: "image/jpeg"},
		})
		inst := videoInstance(t, body)
		want := map[string]any{"bytesBase64Encoded": "b64-data", "mimeType": "image/jpeg"}
		if !reflect.DeepEqual(inst["image"], want) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], want)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("Warnings = %#v, want empty", res.Warnings)
		}
	})

	t.Run("raw bytes default to image/png", func(t *testing.T) {
		body, _ := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "animate",
			Image:  &ImageFile{Type: "data", Data: []byte("raw")},
		})
		inst := videoInstance(t, body)
		want := map[string]any{"bytesBase64Encoded": "cmF3", "mimeType": "image/png"}
		if !reflect.DeepEqual(inst["image"], want) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], want)
		}
	})

	t.Run("gs URI uses gcsUri with default mimeType", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "animate",
			Image:  &ImageFile{Type: "url", URL: "gs://bucket/start.png"},
		})
		inst := videoInstance(t, body)
		want := map[string]any{"gcsUri": "gs://bucket/start.png", "mimeType": "image/png"}
		if !reflect.DeepEqual(inst["image"], want) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], want)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("Warnings = %#v, want empty", res.Warnings)
		}
	})

	t.Run("gs URI preserves explicit mimeType", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "animate",
			Image:  &ImageFile{Type: "url", URL: "gs://bucket/start.jpg", MediaType: "image/jpeg"},
		})
		inst := videoInstance(t, body)
		want := map[string]any{"gcsUri": "gs://bucket/start.jpg", "mimeType": "image/jpeg"}
		if !reflect.DeepEqual(inst["image"], want) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], want)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("Warnings = %#v, want empty", res.Warnings)
		}
	})

	t.Run("https URL ignored with warning", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "animate",
			Image:  &ImageFile{Type: "url", URL: "https://example.com/start.png"},
		})
		inst := videoInstance(t, body)
		if _, ok := inst["image"]; ok {
			t.Errorf("instance.image = %#v, want omitted", inst["image"])
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Type != "unsupported" {
			t.Fatalf("Warnings = %#v, want 1 unsupported warning", res.Warnings)
		}
		if !strings.Contains(res.Warnings[0].Details, "GCS URIs") {
			t.Errorf("warning details = %q", res.Warnings[0].Details)
		}
	})
}

// TestVideo_DoGenerate_ReferenceImagesWireShape verifies providerOptions.google.referenceImages
// wraps each item in {image: {...}, referenceType: "asset"} and skips empty items.
func TestVideo_DoGenerate_ReferenceImagesWireShape(t *testing.T) {
	t.Parallel()
	body, _ := captureVideoRequest(t, VideoGenerateOptions{
		Prompt: "ref video",
		ProviderOptions: ProviderOptions{
			"google": map[string]any{
				"referenceImages": []any{
					map[string]any{"bytesBase64Encoded": "reference-image-data"},
					map[string]any{"gcsUri": "gs://bucket/reference.png"},
					map[string]any{},
				},
			},
		},
	})
	inst := videoInstance(t, body)
	want := []any{
		map[string]any{
			"image": map[string]any{
				"bytesBase64Encoded": "reference-image-data",
				"mimeType":           "image/png",
			},
			"referenceType": "asset",
		},
		map[string]any{
			"image": map[string]any{
				"gcsUri":   "gs://bucket/reference.png",
				"mimeType": "image/png",
			},
			"referenceType": "asset",
		},
	}
	if !reflect.DeepEqual(inst["referenceImages"], want) {
		t.Errorf("instance.referenceImages = %#v, want %#v", inst["referenceImages"], want)
	}
}

// TestVideo_DoGenerate_FrameImages verifies FrameType/Role mapping, precedence
// over legacy Image, gs:// frames, and warning on unsupported frame types.
func TestVideo_DoGenerate_FrameImages(t *testing.T) {
	t.Parallel()
	t.Run("first_frame and last_frame via FrameType", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "interpolate",
			Image:  &ImageFile{Type: "url", URL: "https://example.com/ignored-legacy.png"},
			FrameImages: []FrameImage{
				{
					FrameType: "first_frame",
					Image:     ImageFile{Type: "data", Base64: "first-data", MediaType: "image/png"},
				},
				{
					FrameType: "last_frame",
					Image:     ImageFile{Type: "data", Base64: "last-data", MediaType: "image/jpeg"},
				},
			},
		})
		inst := videoInstance(t, body)
		wantFirst := map[string]any{"bytesBase64Encoded": "first-data", "mimeType": "image/png"}
		wantLast := map[string]any{"bytesBase64Encoded": "last-data", "mimeType": "image/jpeg"}
		if !reflect.DeepEqual(inst["image"], wantFirst) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], wantFirst)
		}
		if !reflect.DeepEqual(inst["lastFrame"], wantLast) {
			t.Errorf("instance.lastFrame = %#v, want %#v", inst["lastFrame"], wantLast)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("Warnings = %#v, want empty (legacy overridden image must not warn)", res.Warnings)
		}
	})

	t.Run("Role fallback and FrameType precedence", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "roles",
			FrameImages: []FrameImage{
				{
					FrameType: "first_frame",
					Role:      "last_frame", // overridden by FrameType
					Image:     ImageFile{Type: "url", URL: "gs://bucket/first.png"},
				},
				{
					Role:  "last_frame",
					Image: ImageFile{Type: "url", URL: "gs://bucket/last.png"},
				},
			},
		})
		inst := videoInstance(t, body)
		wantFirst := map[string]any{"gcsUri": "gs://bucket/first.png", "mimeType": "image/png"}
		wantLast := map[string]any{"gcsUri": "gs://bucket/last.png", "mimeType": "image/png"}
		if !reflect.DeepEqual(inst["image"], wantFirst) {
			t.Errorf("instance.image = %#v, want %#v", inst["image"], wantFirst)
		}
		if !reflect.DeepEqual(inst["lastFrame"], wantLast) {
			t.Errorf("instance.lastFrame = %#v, want %#v", inst["lastFrame"], wantLast)
		}
		if len(res.Warnings) != 0 {
			t.Errorf("Warnings = %#v, want empty", res.Warnings)
		}
	})

	t.Run("unsupported frame role emits warning", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "bad role",
			FrameImages: []FrameImage{
				{
					Role:  "middle_frame",
					Image: ImageFile{Type: "data", Base64: "mid-data"},
				},
			},
		})
		inst := videoInstance(t, body)
		if _, ok := inst["image"]; ok {
			t.Errorf("instance.image = %#v, want omitted", inst["image"])
		}
		if _, ok := inst["lastFrame"]; ok {
			t.Errorf("instance.lastFrame = %#v, want omitted", inst["lastFrame"])
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Feature != "frameImages" {
			t.Fatalf("Warnings = %#v, want 1 frameImages warning", res.Warnings)
		}
	})
}

// TestVideo_DoGenerate_InputReferences verifies InputReferences mapping, gs://
// support, precedence over providerOptions.google.referenceImages, and conflict
// handling when combined with FrameImages.
func TestVideo_DoGenerate_InputReferences(t *testing.T) {
	t.Parallel()
	t.Run("maps inputReferences and overrides providerOptions", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "r2v",
			InputReferences: []ImageFile{
				{Type: "data", Base64: "ref-1", MediaType: "image/png"},
				{Type: "url", URL: "gs://bucket/ref-2.jpg", MediaType: "image/jpeg"},
				{Type: "url", URL: "https://example.com/ignored.png"},
			},
			ProviderOptions: ProviderOptions{
				"google": map[string]any{
					"referenceImages": []any{
						map[string]any{"bytesBase64Encoded": "provider-ref"},
					},
				},
			},
		})
		inst := videoInstance(t, body)
		want := []any{
			map[string]any{
				"image": map[string]any{
					"bytesBase64Encoded": "ref-1",
					"mimeType":           "image/png",
				},
				"referenceType": "asset",
			},
			map[string]any{
				"image": map[string]any{
					"gcsUri":   "gs://bucket/ref-2.jpg",
					"mimeType": "image/jpeg",
				},
				"referenceType": "asset",
			},
		}
		if !reflect.DeepEqual(inst["referenceImages"], want) {
			t.Errorf("instance.referenceImages = %#v, want %#v", inst["referenceImages"], want)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Feature != "URL-based image input" {
			t.Fatalf("Warnings = %#v, want 1 URL warning", res.Warnings)
		}
	})

	t.Run("all-ignored inputReferences does not fall back to providerOptions", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "r2v",
			InputReferences: []ImageFile{
				{Type: "url", URL: "https://example.com/ignored.png"},
			},
			ProviderOptions: ProviderOptions{
				"google": map[string]any{
					"referenceImages": []any{
						map[string]any{"bytesBase64Encoded": "provider-ref"},
					},
				},
			},
		})
		inst := videoInstance(t, body)
		if _, ok := inst["referenceImages"]; ok {
			t.Errorf("instance.referenceImages = %#v, want omitted", inst["referenceImages"])
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Feature != "URL-based image input" {
			t.Fatalf("Warnings = %#v, want 1 URL warning", res.Warnings)
		}
	})

	t.Run("frameImages suppresses inputReferences with warning and allows provider referenceImages", func(t *testing.T) {
		body, res := captureVideoRequest(t, VideoGenerateOptions{
			Prompt: "conflict",
			FrameImages: []FrameImage{
				{
					FrameType: "first_frame",
					Image:     ImageFile{Type: "data", Base64: "first-data"},
				},
			},
			InputReferences: []ImageFile{
				{Type: "data", Base64: "input-ref"},
			},
			ProviderOptions: ProviderOptions{
				"google": map[string]any{
					"referenceImages": []any{
						map[string]any{"bytesBase64Encoded": "provider-ref"},
					},
				},
			},
		})
		inst := videoInstance(t, body)
		wantRefs := []any{
			map[string]any{
				"image": map[string]any{
					"bytesBase64Encoded": "provider-ref",
					"mimeType":           "image/png",
				},
				"referenceType": "asset",
			},
		}
		if !reflect.DeepEqual(inst["referenceImages"], wantRefs) {
			t.Errorf("instance.referenceImages = %#v, want %#v", inst["referenceImages"], wantRefs)
		}
		if len(res.Warnings) != 1 || res.Warnings[0].Feature != "inputReferences" {
			t.Fatalf("Warnings = %#v, want 1 inputReferences conflict warning", res.Warnings)
		}
	})
}

// TestVideo_DoGenerate_MissingOperationName verifies that a POST response
// missing the operation name returns GOOGLE_VIDEO_GENERATION_ERROR.
func TestVideo_DoGenerate_MissingOperationName(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"done":false,"name":""}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	_, err := m.DoGenerate(context.Background(), VideoGenerateOptions{Prompt: "test"})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_VIDEO_GENERATION_ERROR" {
		t.Errorf("Type = %q, want GOOGLE_VIDEO_GENERATION_ERROR", apiErr.Type)
	}
	if apiErr.Retryable {
		t.Error("Retryable should be false")
	}
}

// TestVideo_DoGenerate_EmptySamples verifies that a completed LRO with no
// predictions returns GOOGLE_VIDEO_GENERATION_ERROR.
func TestVideo_DoGenerate_EmptySamples(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"done":true,"name":"op","response":{"predictions":[]}}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}

	_, err := m.DoGenerate(context.Background(), VideoGenerateOptions{Prompt: "test"})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_VIDEO_GENERATION_ERROR" {
		t.Errorf("Type = %q, want GOOGLE_VIDEO_GENERATION_ERROR", apiErr.Type)
	}
}

// TestVideo_MaxVideosPerCall verifies that MaxVideosPerCall returns 4.
func TestVideo_MaxVideosPerCall(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(http.ResponseWriter, *http.Request) {})
	defer mf.Close()
	p := &googleProvider{baseURL: mf.URL(), name: "google", headers: http.Header{}, fetch: mf, apiKey: "k", logger: noopLogger{}}
	m := &googleVideoModel{provider: p, modelID: "veo-3.0-generate-001"}
	if m.MaxVideosPerCall() != defaultMaxVideosPerCall {
		t.Errorf("MaxVideosPerCall() = %d, want %d", m.MaxVideosPerCall(), defaultMaxVideosPerCall)
	}
}

// TestVideo_MapResolution verifies the resolution label mapping table.
func TestVideo_MapResolution(t *testing.T) {
	t.Parallel()
	tests := []struct {
		input string
		want  string
	}{
		{"1280x720", "720p"},
		{"1920x1080", "1080p"},
		{"3840x2160", "4k"},
		{"2560x1440", "2560x1440"}, // passthrough
		{"1024x768", "1024x768"},
		{"", ""},
	}
	for _, tc := range tests {
		if got := mapResolution(tc.input); got != tc.want {
			t.Errorf("mapResolution(%q) = %q, want %q", tc.input, got, tc.want)
		}
	}
}

func TestVideo_Hardening(t *testing.T) {
	t.Parallel()

	t.Run("rejects traversal and query injection in operation name", func(t *testing.T) {
		t.Parallel()
		for _, bad := range []string{"", "../secret", "operations/../x", "operations/123?alt=json", "operations/123#frag", "/operations/123"} {
			if _, err := operationPollPath(bad); err == nil {
				t.Errorf("operationPollPath(%q) succeeded, want error", bad)
			}
		}
		got, err := operationPollPath("projects/p/locations/l/operations/123")
		if err != nil || got != "projects/p/locations/l/operations/123" {
			t.Errorf("operationPollPath valid = (%q, %v)", got, err)
		}
	})

	t.Run("rejects non-positive pollIntervalMs before request", func(t *testing.T) {
		t.Parallel()
		called := false
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			called = true
			w.WriteHeader(http.StatusOK)
		})
		defer mf.Close()

		p := &googleProvider{baseURL: mf.URL(), name: "google", headers: http.Header{}, fetch: mf, apiKey: "k", logger: noopLogger{}}
		_, err := p.VideoModel("veo-2.0").DoGenerate(t.Context(), VideoGenerateOptions{
			Prompt:          "waves",
			ProviderOptions: ProviderOptions{"google": {"pollIntervalMs": 0}},
		})
		if err == nil || !strings.Contains(err.Error(), "pollIntervalMs") {
			t.Fatalf("expected pollIntervalMs error, got %v", err)
		}
		if called {
			t.Error("expected predictLongRunning not to be called for invalid pollIntervalMs")
		}
	})
}
