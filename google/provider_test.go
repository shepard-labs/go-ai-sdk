package google

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestCreateGoogle_Defaults verifies that CreateGoogle uses the default base
// URL, name, and User-Agent when no settings are provided (but an API key env
// var is present to avoid an error).
func TestCreateGoogle_Defaults(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{})
	if err := p.Err(); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p.Name() != defaultProviderName {
		t.Errorf("Name() = %q, want %q", p.Name(), defaultProviderName)
	}
	gp := p.(*googleProvider)
	if gp.baseURL != defaultBaseURL {
		t.Errorf("baseURL = %q, want %q", gp.baseURL, defaultBaseURL)
	}
}

// TestCreateGoogle_EnvVarFallback verifies that the API key is read from the
// environment variable when not supplied in settings.
func TestCreateGoogle_EnvVarFallback(t *testing.T) {
	os.Unsetenv("GOOGLE_GENERATIVE_AI_API_KEY")
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-api-key")

	p := CreateGoogle(ProviderSettings{})
	if err := p.Err(); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gp := p.(*googleProvider)
	got := gp.headers.Get("x-goog-api-key")
	if got != "env-api-key" {
		t.Errorf("x-goog-api-key header = %q, want %q", got, "env-api-key")
	}
}

// TestCreateGoogle_MissingAPIKey verifies that Err() returns ErrMissingAPIKey
// when neither ProviderSettings.APIKey nor the env var is set.
func TestCreateGoogle_MissingAPIKey(t *testing.T) {
	os.Unsetenv("GOOGLE_GENERATIVE_AI_API_KEY")

	p := CreateGoogle(ProviderSettings{})
	if !errors.Is(p.Err(), ErrMissingAPIKey) {
		t.Errorf("Err() = %v, want ErrMissingAPIKey", p.Err())
	}
}

// TestCreateGoogle_ExplicitAPIKey verifies that an explicitly supplied API key
// takes precedence over the env var.
func TestCreateGoogle_ExplicitAPIKey(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-key")

	p := CreateGoogle(ProviderSettings{APIKey: "explicit-key"})
	if err := p.Err(); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gp := p.(*googleProvider)
	got := gp.headers.Get("x-goog-api-key")
	if got != "explicit-key" {
		t.Errorf("x-goog-api-key = %q, want %q", got, "explicit-key")
	}
}

// TestCreateGoogle_BaseURLOverride verifies that a custom BaseURL is used.
func TestCreateGoogle_BaseURLOverride(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	customURL := "https://my-proxy.example.com/v1"
	p := CreateGoogle(ProviderSettings{BaseURL: customURL})
	gp := p.(*googleProvider)
	if gp.baseURL != customURL {
		t.Errorf("baseURL = %q, want %q", gp.baseURL, customURL)
	}
}

// TestCreateGoogle_BaseURLTrailingSlashStripped verifies that trailing slashes
// are stripped from BaseURL.
func TestCreateGoogle_BaseURLTrailingSlashStripped(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{BaseURL: "https://example.com/v1/"})
	gp := p.(*googleProvider)
	if strings.HasSuffix(gp.baseURL, "/") {
		t.Errorf("baseURL has trailing slash: %q", gp.baseURL)
	}
}

// TestCreateGoogle_UserAgent verifies that the User-Agent header uses the
// RFC 9110 single-slash format and includes the package version.
func TestCreateGoogle_UserAgent(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{})
	gp := p.(*googleProvider)
	ua := gp.headers.Get("User-Agent")
	want := "ai-sdk-go-google/" + Version
	if ua != want {
		t.Errorf("User-Agent = %q, want %q", ua, want)
	}
	if strings.Count(ua, "/") != 1 {
		t.Errorf("User-Agent %q must contain exactly one '/'", ua)
	}
}

// TestCreateGoogle_CustomHeaders verifies that custom headers from settings are
// preserved in provider headers.
func TestCreateGoogle_CustomHeaders(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	custom := http.Header{}
	custom.Set("X-Custom-Header", "custom-value")
	p := CreateGoogle(ProviderSettings{Headers: custom})
	gp := p.(*googleProvider)
	if gp.headers.Get("X-Custom-Header") != "custom-value" {
		t.Error("custom header not preserved")
	}
}

// TestCreateGoogle_CustomName verifies that ProviderSettings.Name overrides the
// default provider name.
func TestCreateGoogle_CustomName(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{Name: "my-google"})
	if p.Name() != "my-google" {
		t.Errorf("Name() = %q, want %q", p.Name(), "my-google")
	}
}

// TestCreateGoogle_SupportURLs verifies that SupportURLs returns a non-empty
// map with the expected regexp patterns.
func TestCreateGoogle_SupportURLs(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{})
	lm := p.LanguageModel("gemini-2.0-flash")
	urls := lm.SupportURLs()
	if len(urls) == 0 {
		t.Fatal("SupportURLs() returned empty map")
	}
	patterns, ok := urls["*"]
	if !ok {
		t.Fatal("SupportURLs() has no '*' key")
	}
	if len(patterns) == 0 {
		t.Fatal("SupportURLs()['*'] is empty")
	}
}

// TestCreateGoogle_SupportURLs_YouTube verifies that YouTube URLs match the
// returned patterns.
func TestCreateGoogle_SupportURLs_YouTube(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{})
	lm := p.LanguageModel("gemini-2.0-flash")
	urls := lm.SupportURLs()
	patterns := urls["*"]

	testURLs := []struct {
		url  string
		want bool
	}{
		{"https://www.youtube.com/watch?v=dQw4w9WgXcQ", true},
		{"https://youtube.com/watch?v=abc123", true},
		{"https://youtu.be/dQw4w9WgXcQ", true},
		{"https://example.com/video.mp4", false},
	}

	for _, tc := range testURLs {
		matched := matchesAny(patterns, tc.url)
		if matched != tc.want {
			t.Errorf("URL %q: matched=%v, want %v", tc.url, matched, tc.want)
		}
	}
}

func matchesAny(patterns []*regexp.Regexp, s string) bool {
	for _, p := range patterns {
		if p.MatchString(s) {
			return true
		}
	}
	return false
}

// TestCreateGoogle_ModelFactories verifies that each model factory returns a
// non-nil value implementing the correct interface.
func TestCreateGoogle_ModelFactories(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})

	if lm := p.LanguageModel("gemini-2.0-flash"); lm == nil {
		t.Error("LanguageModel returned nil")
	}
	if lm := p.Model("gemini-2.0-flash"); lm == nil {
		t.Error("Model returned nil")
	}
	if lm := p.Chat("gemini-2.0-flash"); lm == nil {
		t.Error("Chat returned nil")
	}
	if lm := p.ChatModel("gemini-2.0-flash"); lm == nil {
		t.Error("ChatModel returned nil")
	}
	if lm := p.GenerativeAI("gemini-2.0-flash"); lm == nil {
		t.Error("GenerativeAI returned nil")
	}
	if em := p.EmbeddingModel("gemini-embedding-001"); em == nil {
		t.Error("EmbeddingModel returned nil")
	}
	if em := p.Embedding("gemini-embedding-001"); em == nil {
		t.Error("Embedding returned nil")
	}
	if em := p.TextEmbeddingModel("gemini-embedding-001"); em == nil {
		t.Error("TextEmbeddingModel returned nil")
	}
	if em := p.TextEmbedding("gemini-embedding-001"); em == nil {
		t.Error("TextEmbedding returned nil")
	}
	if im := p.ImageModel("imagen-4.0-generate-001"); im == nil {
		t.Error("ImageModel returned nil")
	}
	if im := p.Image("imagen-4.0-generate-001"); im == nil {
		t.Error("Image returned nil")
	}
	if vm := p.VideoModel("veo-3.0-generate-001"); vm == nil {
		t.Error("VideoModel returned nil")
	}
	if vm := p.Video("veo-3.0-generate-001"); vm == nil {
		t.Error("Video returned nil")
	}
	if sm := p.SpeechModel("gemini-2.5-flash-preview-tts"); sm == nil {
		t.Error("SpeechModel returned nil")
	}
	if sm := p.Speech("gemini-2.5-flash-preview-tts"); sm == nil {
		t.Error("Speech returned nil")
	}
	if f := p.Files(); f == nil {
		t.Error("Files returned nil")
	}
	if tf := p.Tools(); tf.GoogleSearch == nil {
		t.Error("Tools().GoogleSearch is nil")
	}
}

// TestCreateGoogle_EmbeddingModel_MaxAndParallel verifies the default
// MaxEmbeddingsPerCall and SupportsParallelCalls, and that overrides via
// ProviderSettings take effect.
func TestCreateGoogle_EmbeddingModel_MaxAndParallel(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

	p := CreateGoogle(ProviderSettings{})
	em := p.EmbeddingModel("gemini-embedding-001")
	if em.MaxEmbeddingsPerCall() != defaultMaxEmbeddingsPerCall {
		t.Errorf("MaxEmbeddingsPerCall() = %d, want %d", em.MaxEmbeddingsPerCall(), defaultMaxEmbeddingsPerCall)
	}
	if !em.SupportsParallelCalls() {
		t.Error("SupportsParallelCalls() = false, want true")
	}

	// Override max
	falseVal := false
	p2 := CreateGoogle(ProviderSettings{
		APIKey:                         "k",
		MaxEmbeddingsPerCall:           50,
		SupportsParallelEmbeddingCalls: &falseVal,
	})
	em2 := p2.EmbeddingModel("gemini-embedding-001")
	if em2.MaxEmbeddingsPerCall() != 50 {
		t.Errorf("MaxEmbeddingsPerCall() = %d, want 50", em2.MaxEmbeddingsPerCall())
	}
	if em2.SupportsParallelCalls() {
		t.Error("SupportsParallelCalls() = true, want false")
	}
}

// TestCreateGoogle_ImageModel_MaxImagesPerCall verifies that MaxImagesPerCall
// defaults to 1 across image models (matching @ai-sdk/google e369c4de).
func TestCreateGoogle_ImageModel_MaxImagesPerCall(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})

	tests := []struct {
		modelID string
		want    int
	}{
		{"gemini-2.5-flash-image", 1},
		{"nano-banana-pro-preview", 1},
		{"imagen-4.0-generate-001", 1},
		{"imagen-4.0-ultra-generate-001", 1},
	}
	for _, tc := range tests {
		im := p.ImageModel(tc.modelID)
		if got := im.MaxImagesPerCall(); got != tc.want {
			t.Errorf("MaxImagesPerCall(%q) = %d, want %d", tc.modelID, got, tc.want)
		}
	}
}

// TestCreateGoogle_VideoModel_MaxVideosPerCall verifies the default.
func TestCreateGoogle_VideoModel_MaxVideosPerCall(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})
	vm := p.VideoModel("veo-3.0-generate-001")
	if vm.MaxVideosPerCall() != defaultMaxVideosPerCall {
		t.Errorf("MaxVideosPerCall() = %d, want %d", vm.MaxVideosPerCall(), defaultMaxVideosPerCall)
	}
}

// TestCreateGoogle_VertexDetection verifies isVertex is set correctly.
func TestCreateGoogle_VertexDetection(t *testing.T) {
	tests := []struct {
		baseURL            string
		useVertexAIHeaders bool
		wantIsVertex       bool
	}{
		{defaultBaseURL, false, false},
		{"https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l", false, true},
		{"https://my-proxy.example.com", true, true},
		{"https://my-proxy.example.com", false, false},
	}
	for _, tc := range tests {
		p := CreateGoogle(ProviderSettings{
			APIKey:             "k",
			BaseURL:            tc.baseURL,
			UseVertexAIHeaders: tc.useVertexAIHeaders,
		})
		gp := p.(*googleProvider)
		if gp.isVertex != tc.wantIsVertex {
			t.Errorf("baseURL=%q useVertex=%v: isVertex=%v, want %v",
				tc.baseURL, tc.useVertexAIHeaders, gp.isVertex, tc.wantIsVertex)
		}
	}
}

// TestModelID verifies that ModelID returns the model ID string.
func TestModelID(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})

	lm := p.LanguageModel("gemini-2.0-flash")
	if lm.ModelID() != "gemini-2.0-flash" {
		t.Errorf("ModelID() = %q, want %q", lm.ModelID(), "gemini-2.0-flash")
	}
}

// TestProviderName verifies the Provider() string on each model type.
func TestProviderName(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})

	tests := []struct {
		model interface{ Provider() string }
		want  string
	}{
		{p.LanguageModel("m"), defaultProviderName + ".chat"},
		{p.EmbeddingModel("m"), defaultProviderName + ".embedding"},
		{p.ImageModel("m"), defaultProviderName + ".image"},
		{p.VideoModel("m"), defaultProviderName + ".video"},
		{p.SpeechModel("m"), defaultProviderName + ".speech"},
	}
	for _, tc := range tests {
		if got := tc.model.Provider(); got != tc.want {
			t.Errorf("Provider() = %q, want %q", got, tc.want)
		}
	}
}

// TestRetryOptions_Defaults verifies the default retry configuration.
func TestRetryOptions_Defaults(t *testing.T) {
	opts := defaultRetryOptions(nil)
	if opts.MaxRetries != 2 {
		t.Errorf("MaxRetries = %d, want 2", opts.MaxRetries)
	}
	if opts.Jitter != true {
		t.Error("Jitter = false, want true")
	}
}

// TestSupportURLs_FilesPath verifies that a provider files URL matches.
func TestSupportURLs_FilesPath(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})
	lm := p.LanguageModel("gemini-2.0-flash")
	urls := lm.SupportURLs()

	filesURL := defaultBaseURL + "/files/some-file-id"
	patterns := urls["*"]
	if !matchesAny(patterns, filesURL) {
		t.Errorf("files URL %q did not match any pattern", filesURL)
	}
	if len(patterns) != 3 {
		t.Errorf("default SupportURLs()['*'] len = %d, want 3 (no duplicate canonical pattern)", len(patterns))
	}
}

func TestSupportURLs_CustomBaseURLIncludesCanonicalFiles(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	customBase := "https://custom-endpoint.example.com/v1beta"
	p := CreateGoogle(ProviderSettings{BaseURL: customBase})
	gp := p.(*googleProvider)

	for _, tc := range []struct {
		name string
		urls map[string][]*regexp.Regexp
	}{
		{"SupportURLs", gp.SupportURLs()},
		{"SupportURLsForModel", gp.SupportURLsForModel("gemini-2.0-flash")},
	} {
		patterns := tc.urls["*"]
		for _, wantMatch := range []string{
			"https://generativelanguage.googleapis.com/v1beta/files/google-file",
			customBase + "/files/custom-file",
		} {
			if !matchesAny(patterns, wantMatch) {
				t.Errorf("%s: URL %q did not match any wildcard pattern", tc.name, wantMatch)
			}
		}
		if matchesAny(patterns, "https://example.com/files/unsupported-file") {
			t.Errorf("%s: unsupported URL unexpectedly matched wildcard pattern", tc.name)
		}
	}
}

func TestSupportURLsForModel_ExternalHTTPS(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	gp := CreateGoogle(ProviderSettings{}).(*googleProvider)

	wantMediaTypes := []string{
		"text/html",
		"text/css",
		"text/plain",
		"text/xml",
		"text/csv",
		"text/rtf",
		"text/javascript",
		"application/json",
		"application/pdf",
		"image/bmp",
		"image/jpeg",
		"image/png",
		"image/webp",
		"video/mp4",
		"video/mpeg",
		"video/quicktime",
		"video/avi",
		"video/x-flv",
		"video/mpg",
		"video/webm",
		"video/wmv",
		"video/3gpp",
	}

	for _, modelID := range []string{
		"gemini-2.5-flash",
		"gemini-3-flash",
		"gemini-3.5-flash",
		"models/gemini-2.5-flash",
		"publishers/google/models/gemini-3-flash",
		"google.gemini-3-flash",
	} {
		urls := gp.SupportURLsForModel(modelID)
		if len(urls) != 1+len(wantMediaTypes) {
			t.Errorf("%s: SupportURLsForModel key count = %d, want %d", modelID, len(urls), 1+len(wantMediaTypes))
		}
		for _, mediaType := range wantMediaTypes {
			patterns, ok := urls[mediaType]
			if !ok {
				t.Errorf("%s: missing mediaType %q", modelID, mediaType)
				continue
			}
			if !matchesAny(patterns, "https://example.com/file") {
				t.Errorf("%s: %s did not match https://example.com/file", modelID, mediaType)
			}
			if matchesAny(patterns, "http://example.com/file.txt") {
				t.Errorf("%s: %s unexpectedly matched http://example.com/file.txt", modelID, mediaType)
			}
		}
		if _, ok := urls["text/markdown"]; ok {
			t.Errorf("%s: unexpectedly included undocumented mediaType text/markdown", modelID)
		}
	}

	for _, modelID := range []string{
		"gemini-2.0-flash",
		"gemini-2.0-flash-lite",
		"gemini-2.0",
		"models/gemini-2.0-flash",
		"GEMINI-2.0-FLASH",
		"gemma-3-27b-it",
		"imagen-4.0-generate-001",
		"veo-3.0-generate-001",
		"custom-gemini-2.5-flash",
	} {
		urls := gp.SupportURLsForModel(modelID)
		if len(urls) != 1 {
			t.Errorf("%s: SupportURLsForModel key count = %d, want 1 (only '*')", modelID, len(urls))
		}
		if _, ok := urls["text/plain"]; ok {
			t.Errorf("%s: unexpectedly included text/plain", modelID)
		}
	}
}

func TestCreateGoogle_DefaultGenerateID(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	gp := CreateGoogle(ProviderSettings{}).(*googleProvider)
	if gp.generateID == nil {
		t.Fatal("default generateID is nil")
	}
	id1 := gp.generateID()
	id2 := gp.generateID()
	if id1 == "" || id2 == "" {
		t.Fatalf("default generateID returned empty string: %q, %q", id1, id2)
	}
	if id1 == id2 {
		t.Errorf("default generateID returned duplicate ID: %q", id1)
	}

	custom := CreateGoogle(ProviderSettings{
		GenerateID: func() string { return "custom-id" },
	}).(*googleProvider)
	if got := custom.generateID(); got != "custom-id" {
		t.Errorf("custom generateID() = %q, want %q", got, "custom-id")
	}
}

func TestCreateGoogle_DefaultLimits(t *testing.T) {
	if defaultMaxEmbeddingsPerCall != 100 {
		t.Errorf("defaultMaxEmbeddingsPerCall = %d, want 100", defaultMaxEmbeddingsPerCall)
	}
	if defaultMaxImagesPerCall != 1 {
		t.Errorf("defaultMaxImagesPerCall = %d, want 1", defaultMaxImagesPerCall)
	}
}

func TestAPIKeyResolver_ExemptAndPrecedence(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "")

	var seenKey string
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		seenKey = r.Header.Get("x-goog-api-key")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{}`))
	})
	defer mf.Close()

	p := CreateGoogle(ProviderSettings{
		BaseURL: mf.URL(),
		Fetch:   mf,
		APIKeyResolver: func(context.Context) (string, error) {
			return "dynamic-key", nil
		},
	})
	if err := p.Err(); err != nil {
		t.Fatalf("Err() = %v, want nil when APIKeyResolver is set", err)
	}
	gp := p.(*googleProvider)
	if gp.headers.Get("x-goog-api-key") != "" {
		t.Errorf("static x-goog-api-key = %q, want empty when APIKeyResolver is set", gp.headers.Get("x-goog-api-key"))
	}
	if _, err := gp.executeGet(t.Context(), "/test", nil); err != nil {
		t.Fatalf("executeGet failed: %v", err)
	}
	if seenKey != "dynamic-key" {
		t.Errorf("sent x-goog-api-key = %q, want %q", seenKey, "dynamic-key")
	}

	// Precedence over explicit APIKey and env var, while keeping p.apiKey intact.
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-key")
	seenKey = ""
	gp2 := CreateGoogle(ProviderSettings{
		BaseURL: mf.URL(),
		Fetch:   mf,
		APIKey:  "static-key",
		Headers: http.Header{"x-goog-api-key": []string{"header-key"}},
		APIKeyResolver: func(context.Context) (string, error) {
			return "resolver-wins", nil
		},
	}).(*googleProvider)
	if gp2.apiKey != "static-key" {
		t.Errorf("gp2.apiKey = %q, want %q (preserved for video.go)", gp2.apiKey, "static-key")
	}
	if _, err := gp2.executeGet(t.Context(), "/test", nil); err != nil {
		t.Fatalf("executeGet failed: %v", err)
	}
	if seenKey != "resolver-wins" {
		t.Errorf("sent x-goog-api-key = %q, want %q", seenKey, "resolver-wins")
	}

	// DisableHeaderAuth suppresses x-goog-api-key and skips invoking resolver.
	seenKey = "unset"
	var resolverCalls atomic.Int64
	gp3 := CreateGoogle(ProviderSettings{
		BaseURL:           mf.URL(),
		Fetch:             mf,
		DisableHeaderAuth: true,
		APIKeyResolver: func(context.Context) (string, error) {
			resolverCalls.Add(1)
			return "should-not-be-used", nil
		},
	}).(*googleProvider)
	if _, err := gp3.executeGet(t.Context(), "/test", nil); err != nil {
		t.Fatalf("executeGet failed: %v", err)
	}
	if seenKey != "" {
		t.Errorf("sent x-goog-api-key = %q, want empty with DisableHeaderAuth", seenKey)
	}
	if resolverCalls.Load() != 0 {
		t.Errorf("resolver called %d times with DisableHeaderAuth, want 0", resolverCalls.Load())
	}
}

func TestAPIKeyResolver_ErrorAndEmpty(t *testing.T) {
	sentinel := errors.New("token fetch failed")
	var fetchCalls atomic.Int64
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		fetchCalls.Add(1)
		w.WriteHeader(http.StatusOK)
	})
	defer mf.Close()

	for _, tc := range []struct {
		name    string
		fn      func(context.Context) (string, error)
		wantErr error
	}{
		{"resolver error", func(context.Context) (string, error) { return "", sentinel }, sentinel},
		{"empty key", func(context.Context) (string, error) { return "", nil }, ErrMissingAPIKey},
		{"whitespace key", func(context.Context) (string, error) { return "   ", nil }, ErrMissingAPIKey},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gp := CreateGoogle(ProviderSettings{
				BaseURL:        mf.URL(),
				Fetch:          mf,
				Retry:          &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
				APIKeyResolver: tc.fn,
			}).(*googleProvider)

			if _, err := gp.executeGet(t.Context(), "/test", nil); !errors.Is(err, tc.wantErr) {
				t.Errorf("executeGet err = %v, want %v", err, tc.wantErr)
			}
			if _, err := gp.executeStream(t.Context(), "/test", []byte(`{}`), nil); !errors.Is(err, tc.wantErr) {
				t.Errorf("executeStream err = %v, want %v", err, tc.wantErr)
			}
		})
	}

	if fetchCalls.Load() != 0 {
		t.Errorf("fetch called %d times on resolver errors, want 0", fetchCalls.Load())
	}

	// nil resolver returns static p.apiKey.
	gpStatic := CreateGoogle(ProviderSettings{APIKey: "static-key"}).(*googleProvider)
	key, err := gpStatic.resolveAPIKey(t.Context())
	if err != nil || key != "static-key" {
		t.Errorf("resolveAPIKey() = (%q, %v), want (%q, nil)", key, err, "static-key")
	}

	// nil context falls back to non-nil context.
	var gotNilCtx bool
	gpNilCtx := CreateGoogle(ProviderSettings{
		APIKeyResolver: func(ctx context.Context) (string, error) {
			gotNilCtx = ctx == nil
			return "ok", nil
		},
	}).(*googleProvider)
	if key, err := gpNilCtx.resolveAPIKey(nil); err != nil || key != "ok" {
		t.Errorf("resolveAPIKey(nil) = (%q, %v), want (%q, nil)", key, err, "ok")
	}
	if gotNilCtx {
		t.Error("resolver received nil context")
	}
}

func TestAPIKeyResolver_CalledPerRequestOnRetries(t *testing.T) {
	t.Run("executeBuffered", func(t *testing.T) {
		var mu sync.Mutex
		var seenKeys []string
		var calls atomic.Int64

		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			seenKeys = append(seenKeys, r.Header.Get("x-goog-api-key"))
			attempt := len(seenKeys)
			mu.Unlock()
			if attempt < 3 {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		})
		defer mf.Close()

		gp := CreateGoogle(ProviderSettings{
			BaseURL: mf.URL(),
			Fetch:   mf,
			Retry:   &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
			APIKeyResolver: func(context.Context) (string, error) {
				return fmt.Sprintf("key-%d", calls.Add(1)), nil
			},
		}).(*googleProvider)

		if _, err := gp.executeGet(t.Context(), "/test", nil); err != nil {
			t.Fatalf("executeGet failed: %v", err)
		}
		want := []string{"key-1", "key-2", "key-3"}
		if strings.Join(seenKeys, ",") != strings.Join(want, ",") {
			t.Errorf("seenKeys = %v, want %v", seenKeys, want)
		}
	})

	t.Run("executeStream", func(t *testing.T) {
		var mu sync.Mutex
		var seenKeys []string
		var calls atomic.Int64

		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			seenKeys = append(seenKeys, r.Header.Get("x-goog-api-key"))
			attempt := len(seenKeys)
			mu.Unlock()
			if attempt < 2 {
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"message":"unavailable"}}`))
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("data: {}\n\n"))
		})
		defer mf.Close()

		gp := CreateGoogle(ProviderSettings{
			BaseURL: mf.URL(),
			Fetch:   mf,
			Retry:   &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
			APIKeyResolver: func(context.Context) (string, error) {
				return fmt.Sprintf("skey-%d", calls.Add(1)), nil
			},
		}).(*googleProvider)

		sr, err := gp.executeStream(t.Context(), "/stream", []byte(`{}`), nil)
		if err != nil {
			t.Fatalf("executeStream failed: %v", err)
		}
		_, _ = io.ReadAll(sr.Body)
		_ = sr.Body.Close()

		want := []string{"skey-1", "skey-2"}
		if strings.Join(seenKeys, ",") != strings.Join(want, ",") {
			t.Errorf("seenKeys = %v, want %v", seenKeys, want)
		}
	})
}

func TestAPIKeyResolver_CalledPerRequestOnFilesUploadAndPoll(t *testing.T) {
	var mu sync.Mutex
	var seenKeys []string
	var polls int
	var calls atomic.Int64

	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seenKeys = append(seenKeys, r.Header.Get("x-goog-api-key"))
		mu.Unlock()

		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files":
			w.Header().Set("X-Goog-Upload-Url", "http://"+r.Host+"/upload/resumable/abc")
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodPost && r.URL.Path == "/upload/resumable/abc":
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"file": map[string]any{"name": "files/abc", "state": "PROCESSING", "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc"},
			})
		case r.Method == http.MethodGet && r.URL.Path == "/files/abc":
			mu.Lock()
			polls++
			state := "PROCESSING"
			if polls >= 2 {
				state = "ACTIVE"
			}
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"file": map[string]any{"name": "files/abc", "state": state, "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc"},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	})
	defer mf.Close()

	p := CreateGoogle(ProviderSettings{
		BaseURL: mf.URL(),
		Fetch:   mf,
		Retry:   &RetryOptions{MaxRetries: 0},
		APIKeyResolver: func(context.Context) (string, error) {
			return fmt.Sprintf("fkey-%d", calls.Add(1)), nil
		},
	})

	if _, err := p.Files().Upload(t.Context(), []byte("hello"), FilesUploadOptions{
		ProviderOptions: ProviderOptions{
			"google": {"pollIntervalMs": float64(1)},
		},
	}); err != nil {
		t.Fatalf("Files().Upload failed: %v", err)
	}

	want := []string{"fkey-1", "fkey-2", "fkey-3", "fkey-4"}
	if strings.Join(seenKeys, ",") != strings.Join(want, ",") {
		t.Errorf("seenKeys = %v, want %v", seenKeys, want)
	}

	// Resolver error on upload-bytes step aborts before sending the upload request.
	uploadSentinel := errors.New("upload key failed")
	var uploadByteRequests atomic.Int64
	var step atomic.Int64
	mf2 := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "http://"+r.Host+"/upload/resumable/fail")
			w.WriteHeader(http.StatusOK)
			return
		}
		uploadByteRequests.Add(1)
		w.WriteHeader(http.StatusOK)
	})
	defer mf2.Close()

	p2 := CreateGoogle(ProviderSettings{
		BaseURL: mf2.URL(),
		Fetch:   mf2,
		Retry:   &RetryOptions{MaxRetries: 0},
		APIKeyResolver: func(context.Context) (string, error) {
			if step.Add(1) == 2 {
				return "", uploadSentinel
			}
			return "init-key", nil
		},
	})
	if _, err := p2.Files().Upload(t.Context(), []byte("hello"), FilesUploadOptions{}); !errors.Is(err, uploadSentinel) {
		t.Errorf("Files().Upload err = %v, want %v", err, uploadSentinel)
	}
	if uploadByteRequests.Load() != 0 {
		t.Errorf("upload-bytes request sent %d times after resolver error, want 0", uploadByteRequests.Load())
	}
}

// TestToolFactories verifies that the tool factories return Tools with the
// correct Type, ID, and Name.
func TestToolFactories(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
	p := CreateGoogle(ProviderSettings{})
	tf := p.Tools()

	tests := []struct {
		name string
		tool Tool
	}{
		{"GoogleSearch", tf.GoogleSearch()},
		{"EnterpriseWebSearch", tf.EnterpriseWebSearch()},
		{"GoogleMaps", tf.GoogleMaps()},
		{"UrlContext", tf.UrlContext()},
		{"FileSearch", tf.FileSearch(FileSearchArgs{})},
		{"CodeExecution", tf.CodeExecution()},
		{"VertexRagStore", tf.VertexRagStore(VertexRagStoreArgs{})},
	}

	for _, tc := range tests {
		if tc.tool.Type != "provider" {
			t.Errorf("%s: Type=%q, want 'provider'", tc.name, tc.tool.Type)
		}
		if tc.tool.ID == "" {
			t.Errorf("%s: ID is empty", tc.name)
		}
		if tc.tool.Name == "" {
			t.Errorf("%s: Name is empty", tc.name)
		}
	}
}

// TestGetModelPath verifies getModelPath wraps bare IDs and passes through
// slash-containing paths.
func TestGetModelPath(t *testing.T) {
	tests := []struct {
		input string
		want  string
	}{
		{"gemini-2.0-flash", "models/gemini-2.0-flash"},
		{"models/gemini-2.0-flash", "models/gemini-2.0-flash"},
		{"projects/p/locations/l/models/m", "projects/p/locations/l/models/m"},
	}
	for _, tc := range tests {
		if got := getModelPath(tc.input); got != tc.want {
			t.Errorf("getModelPath(%q) = %q, want %q", tc.input, got, tc.want)
		}
	}
}

// TestFinishReasonMapping covers the mapping table from the spec.
func TestFinishReasonMapping(t *testing.T) {
	tests := []struct {
		raw          string
		hasToolCalls bool
		wantUnified  string
	}{
		{"STOP", false, "stop"},
		{"STOP", true, "tool-calls"},
		{"MAX_TOKENS", false, "length"},
		{"IMAGE_SAFETY", false, "content-filter"},
		{"RECITATION", false, "content-filter"},
		{"SAFETY", false, "content-filter"},
		{"BLOCKLIST", false, "content-filter"},
		{"PROHIBITED_CONTENT", false, "content-filter"},
		{"SPII", false, "content-filter"},
		{"MALFORMED_FUNCTION_CALL", false, "error"},
		{"FINISH_REASON_UNSPECIFIED", false, "other"},
		{"OTHER", false, "other"},
		{"UNKNOWN_FUTURE_VALUE", false, "other"},
	}
	for _, tc := range tests {
		fr := mapGoogleFinishReason(tc.raw, tc.hasToolCalls)
		if fr.Unified != tc.wantUnified {
			t.Errorf("mapGoogleFinishReason(%q, %v).Unified = %q, want %q",
				tc.raw, tc.hasToolCalls, fr.Unified, tc.wantUnified)
		}
		if fr.Raw != tc.raw {
			t.Errorf("mapGoogleFinishReason(%q, %v).Raw = %q, want %q",
				tc.raw, tc.hasToolCalls, fr.Raw, tc.raw)
		}
	}
}

// TestIsVertexLike covers the cross-namespace detection logic.
func TestIsVertexLike(t *testing.T) {
	tests := []struct {
		baseURL  string
		useVAIH  bool
		opts     ProviderOptions
		wantLike bool
	}{
		{defaultBaseURL, false, nil, false},
		{defaultBaseURL, true, nil, true},
		{"https://us-central1-aiplatform.googleapis.com", false, nil, true},
		{defaultBaseURL, false, ProviderOptions{"googleVertex": {"key": "val"}}, true},
		{defaultBaseURL, false, ProviderOptions{"vertex": {"key": "val"}}, true},
		{defaultBaseURL, false, ProviderOptions{"google": {"key": "val"}}, false},
	}
	for _, tc := range tests {
		got := isVertexLike(tc.baseURL, tc.useVAIH, tc.opts)
		if got != tc.wantLike {
			t.Errorf("isVertexLike(%q, %v, %v) = %v, want %v",
				tc.baseURL, tc.useVAIH, tc.opts, got, tc.wantLike)
		}
	}
}
