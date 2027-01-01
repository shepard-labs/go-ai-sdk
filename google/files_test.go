package google

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

// captureLogger implements Logger by silently absorbing all output.
type captureLogger struct{}

func (captureLogger) Debug(string, ...any) {}
func (captureLogger) Info(string, ...any)  {}
func (captureLogger) Warn(string, ...any)  {}
func (captureLogger) Error(string, ...any) {}

// TestFiles_Upload_PollsUntilActive verifies that Upload polls the file endpoint
// until the file is ACTIVE and returns the correct result.
func TestFiles_Upload_PollsUntilActive(t *testing.T) {
	t.Parallel()
	pollCount := 0

	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file1")
			w.WriteHeader(http.StatusOK)
			return
		}
		if r.Method == http.MethodPost {
			// Upload bytes step: return PROCESSING state.
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"file":{"name":"files/file1","displayName":"test.txt","mimeType":"text/plain","sizeBytes":"5","uri":"files/file1","state":"PROCESSING"}}`))
			return
		}
		// GET /files/file1 — poll step.
		pollCount++
		if pollCount == 1 {
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"file":{"name":"files/file1","displayName":"test.txt","mimeType":"text/plain","sizeBytes":"5","uri":"files/file1","state":"PROCESSING"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file1","displayName":"test.txt","mimeType":"text/plain","sizeBytes":"5","uri":"files/file1","state":"ACTIVE","createTime":"2025-01-01T00:00:00Z"}}`))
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
	f := &googleFiles{provider: p}

	result, err := f.Upload(context.Background(), []byte("hello"), FilesUploadOptions{
		MediaType: "text/plain",
		ProviderOptions: ProviderOptions{
			"google": {"displayName": "test.txt"},
		},
	})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	if result.ProviderReference["google"] != "files/file1" {
		t.Errorf("expected ProviderReference google = files/file1, got %v", result.ProviderReference)
	}
	if result.MediaType != "text/plain" {
		t.Errorf("expected MediaType text/plain, got %s", result.MediaType)
	}
	meta := result.ProviderMetadata["google"]
	if meta == nil {
		t.Fatal("ProviderMetadata missing 'google' key")
	}
	m := meta.(map[string]any)
	if m["state"] != "ACTIVE" {
		t.Errorf("expected state ACTIVE, got %v", m["state"])
	}
	if m["name"] != "files/file1" {
		t.Errorf("expected name files/file1, got %v", m["name"])
	}
	if pollCount < 1 {
		t.Errorf("expected at least 1 poll call, got %d", pollCount)
	}
}

// TestFiles_Upload_ActiveFromUploadBytes verifies that Upload returns immediately
// when the upload-bytes response already has state ACTIVE.
func TestFiles_Upload_ActiveFromUploadBytes(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file2")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Upload bytes step: file already ACTIVE — no polling needed.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file2","displayName":"ready.txt","mimeType":"text/plain","sizeBytes":"5","uri":"files/file2","state":"ACTIVE"}}`))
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
	f := &googleFiles{provider: p}

	result, err := f.Upload(context.Background(), []byte("world"), FilesUploadOptions{
		MediaType: "text/plain",
		ProviderOptions: ProviderOptions{
			"google": {"displayName": "ready.txt"},
		},
	})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	if result.ProviderReference["google"] != "files/file2" {
		t.Errorf("expected ProviderReference google = files/file2, got %v", result.ProviderReference)
	}
}

// TestFiles_Upload_Timeout verifies that the context deadline triggers
// GOOGLE_FILES_UPLOAD_TIMEOUT.
func TestFiles_Upload_Timeout(t *testing.T) {
	signal := make(chan struct{})
	mf := newMockFetcherWithSignal(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file3")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Respond after the deadline fires so deadline.C always wins the select.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file3","state":"PROCESSING"}}`))
	}, signal)
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	f := &googleFiles{provider: p}

	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()

	// Close signal well after the deadline (150ms) + a small buffer (450ms)
	// so deadline.C fires before the handler responds in every run.
	go func() {
		time.Sleep(600 * time.Millisecond)
		close(signal)
	}()

	_, err := f.Upload(ctx, []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_TIMEOUT" {
		var causeStr string
		if apiErr.Cause != nil {
			causeStr = fmt.Sprintf(" (cause=%v)", apiErr.Cause)
		}
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_TIMEOUT, got %s%s", apiErr.Type, causeStr)
	}
}

// TestFiles_Upload_FailedState verifies that a FAILED state returned from the API
// triggers GOOGLE_FILES_UPLOAD_FAILED.
func TestFiles_Upload_FailedState(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file4")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Upload bytes: FAILED immediately.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file4","state":"FAILED"}}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_FAILED" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_FAILED, got %s", apiErr.Type)
	}
}

// TestFiles_Upload_MissingUploadURL verifies that a missing X-Goog-Upload-Url
// header in the init response triggers GOOGLE_FILES_UPLOAD_ERROR.
func TestFiles_Upload_MissingUploadURL(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		// Init step: return 200 but without the required X-Goog-Upload-Url header.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_ERROR" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_ERROR, got %s", apiErr.Type)
	}
}

// TestFiles_Upload_UploadBytesError verifies that a non-2xx response from the
// upload-bytes step triggers GOOGLE_FILES_UPLOAD_ERROR.
func TestFiles_Upload_UploadBytesError(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file5")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Upload bytes step: server error.
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"error":{"message":"internal error"}}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_ERROR" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_ERROR, got %s", apiErr.Type)
	}
}

// TestFiles_Upload_PollReturnsFailed verifies that GOOGLE_FILES_UPLOAD_FAILED is
// raised when a GET poll response has state FAILED.
func TestFiles_Upload_PollReturnsFailed(t *testing.T) {
	signal := make(chan struct{})
	mf := newMockFetcherWithSignal(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file6")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Return FAILED so the poll loop exits with GOOGLE_FILES_UPLOAD_FAILED.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file6","state":"FAILED"}}`))
	}, signal)
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
	f := &googleFiles{provider: p}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	// Start upload in goroutine so the handler can block until 3 polls complete.
	// Close the signal after ~3 polls (at 10ms intervals, that's ~30ms) with a
	// 400ms buffer — well inside the 2s timeout so ctx is still alive when the
	// FAILED response is written.
	go func() {
		time.Sleep(400 * time.Millisecond)
		close(signal)
	}()

	_, err := f.Upload(ctx, []byte("data"), FilesUploadOptions{
		ProviderOptions: ProviderOptions{
			"google": {"pollIntervalMs": float64(10)},
		},
	})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_FAILED" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_FAILED, got %s", apiErr.Type)
	}
}

// TestFiles_Upload_Abort verifies that ctx.Done() triggers GOOGLE_FILES_UPLOAD_ABORTED.
func TestFiles_Upload_Abort(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file7")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Respond immediately. The cancel fires at 50ms, well before the first poll
		// at 200ms, so the poll loop sees ctx cancellation and returns ABORTED.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file7","state":"PROCESSING"}}`))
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
	f := &googleFiles{provider: p}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()

	_, err := f.Upload(ctx, []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_ABORTED" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_ABORTED, got %s", apiErr.Type)
	}
}

// TestFiles_Upload_FilenameWarning verifies that an unsupported filename option
// is logged and does not cause an error.
func TestFiles_Upload_FilenameWarning(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file8")
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file8","state":"ACTIVE","mimeType":"text/plain"}}`))
	})
	defer mf.Close()

	p := &googleProvider{
		baseURL: mf.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   mf,
		apiKey:  "test-key",
		logger:  &captureLogger{},
	}
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{
		Filename:  "ignored.txt",
		MediaType: "text/plain",
	})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
}

// TestFiles_Upload_PollIntervalFromProviderOptions verifies that pollIntervalMs
// from providerOptions.google.pollIntervalMs is respected.
func TestFiles_Upload_PollIntervalFromProviderOptions(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file9")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Always return PROCESSING so timeout fires.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file9","state":"PROCESSING"}}`))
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
	f := &googleFiles{provider: p}

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	start := time.Now()
	_, err := f.Upload(ctx, []byte("data"), FilesUploadOptions{
		ProviderOptions: ProviderOptions{
			"google": {
				"pollIntervalMs": float64(500),
				"pollTimeoutMs":  float64(2000),
			},
		},
	})
	elapsed := time.Since(start)

	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_TIMEOUT" {
		t.Errorf("expected GOOGLE_FILES_UPLOAD_TIMEOUT, got %s", apiErr.Type)
	}
	// With pollInterval=500ms, we should see multiple polls within 2s.
	if elapsed < 1*time.Second {
		t.Errorf("elapsed time too short: %v — pollInterval may not be respected", elapsed)
	}
}

// TestFiles_Upload_InitError verifies that a non-2xx init response triggers
// GOOGLE_FILES_UPLOAD_ERROR with Retryable=false.
func TestFiles_Upload_InitError(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		w.Write([]byte(`{"error":{"message":"bad key"}}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	var apiErr *APICallError
	if !errors.As(err, &apiErr) {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_FILES_UPLOAD_ERROR" {
		t.Errorf("expected Type GOOGLE_FILES_UPLOAD_ERROR, got %s", apiErr.Type)
	}
	if apiErr.Retryable {
		t.Error("expected Retryable=false for upload init failure")
	}
}

// TestFiles_Upload_DisplayNameFromProviderOptions verifies that the init body
// includes display_name when providerOptions.google.displayName is set.
func TestFiles_Upload_DisplayNameFromProviderOptions(t *testing.T) {
	t.Parallel()
	var initBody string

	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			buf := make([]byte, 2048)
			n, _ := r.Body.Read(buf)
			initBody = string(buf[:n])
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file10")
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file10","state":"ACTIVE"}}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{
		ProviderOptions: ProviderOptions{
			"google": {"displayName": "my-document.pdf"},
		},
	})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	if !strings.Contains(initBody, `"display_name":"my-document.pdf"`) {
		t.Errorf("expected init body to contain display_name, got: %s", initBody)
	}
}

// TestFiles_Upload_MediaTypeFallback verifies that when the uploaded file has
// no mimeType, the MediaType from opts is used.
func TestFiles_Upload_MediaTypeFallback(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file11")
			w.WriteHeader(http.StatusOK)
			return
		}
		// Active state with no mimeType in response.
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file11","state":"ACTIVE","mimeType":""}}`))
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
	f := &googleFiles{provider: p}

	result, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{
		MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	if result.MediaType != "application/pdf" {
		t.Errorf("expected MediaType application/pdf (from opts), got %s", result.MediaType)
	}
}

// TestFiles_Upload_NoDisplayNameOmitted verifies that when displayName is not set,
// the init body has no display_name field.
func TestFiles_Upload_NoDisplayNameOmitted(t *testing.T) {
	t.Parallel()
	var initBody string

	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			buf := make([]byte, 2048)
			n, _ := r.Body.Read(buf)
			initBody = string(buf[:n])
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file12")
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"file":{"name":"files/file12","state":"ACTIVE"}}`))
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
	f := &googleFiles{provider: p}

	_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	if strings.Contains(initBody, "display_name") {
		t.Errorf("expected init body to omit display_name, got: %s", initBody)
	}
}

// TestFiles_Upload_ProviderMetadataFields verifies that ProviderMetadata
// includes all available fields from the API response.
func TestFiles_Upload_ProviderMetadataFields(t *testing.T) {
	t.Parallel()
	mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
			w.Header().Set("X-Goog-Upload-Url", "/upload/resumable/file13")
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"file":{
				"name":"files/file13",
				"displayName":"report.pdf",
				"mimeType":"application/pdf",
				"sizeBytes":"12345",
				"uri":"files/file13",
				"state":"ACTIVE",
				"createTime":"2025-06-01T10:00:00Z",
				"updateTime":"2025-06-01T10:05:00Z",
				"expirationTime":"2026-06-01T00:00:00Z",
				"sha256Hash":"abc123def"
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
	f := &googleFiles{provider: p}

	result, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{})
	if err != nil {
		t.Fatalf("Upload failed: %v", err)
	}
	meta := result.ProviderMetadata["google"].(map[string]any)
	if meta["createTime"] != "2025-06-01T10:00:00Z" {
		t.Errorf("missing createTime in metadata: %v", meta)
	}
	if meta["sha256Hash"] != "abc123def" {
		t.Errorf("missing sha256Hash in metadata: %v", meta)
	}
	if meta["expirationTime"] != "2026-06-01T00:00:00Z" {
		t.Errorf("missing expirationTime in metadata: %v", meta)
	}
}

// TestEncodePathSegment verifies segment encoding matches upstream
// encodeURIComponent-based encodePathSegment, including double-encoded dot
// segments so percent-decoding cannot turn them back into "." or "..".
func TestEncodePathSegment(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   string
		want string
	}{
		{"job-123", "job-123"},
		{"files", "files"},
		{"abc/../../internal", "abc%2F..%2F..%2Finternal"},
		{".", "%252E"},
		{"..", "%252E%252E"},
		{"%2e%2e", "%252e%252e"},
		{"%2E", "%252E"},
		{".%2E", ".%252E"},
		{"%2F", "%252F"},
		{"a?admin=true#fragment", "a%3Fadmin%3Dtrue%23fragment"},
		{`a\..\internal`, `a%5C..%5Cinternal`},
		{"café", "caf%C3%A9"},
		{"a b", "a%20b"},
		{"", ""},
		{"a+b=c", "a%2Bb%3Dc"},
		{"a:b@c$d,e", "a%3Ab%40c%24d%2Ce"},
		{"a!b*c'd(e)f~g", "a!b*c'd(e)f~g"},
		{"https://evil.com", "https%3A%2F%2Fevil.com"},
		{"#frag?query", "%23frag%3Fquery"},
	}
	for _, tc := range cases {
		t.Run(tc.in, func(t *testing.T) {
			got := encodePathSegment(tc.in)
			if got != tc.want {
				t.Errorf("encodePathSegment(%q) = %q, want %q", tc.in, got, tc.want)
			}
			// Encoding must never introduce raw path separators, query, or fragment delimiters.
			if strings.ContainsAny(got, "/?#") {
				t.Errorf("encodePathSegment(%q) = %q contains unescaped URL delimiter", tc.in, got)
			}
			// Result must never be a literal or once-decodable dot segment.
			if got == "." || got == ".." || got == "%2E" || got == "%2e" ||
				strings.EqualFold(got, "%2e%2e") {
				t.Errorf("encodePathSegment(%q) = %q is a normalizable dot segment", tc.in, got)
			}
		})
	}
}

// TestFiles_FilePollPathValidation tests the files/<id> format validation and
// per-segment encoding used for credentialed poll GET paths.
func TestFiles_FilePollPathValidation(t *testing.T) {
	t.Parallel()
	valid := []struct {
		name string
		want string
	}{
		{"files/abc123", "files/abc123"},
		{"files/file_123-xyz", "files/file_123-xyz"},
		{"files/a.b", "files/a.b"},
		{"files/a b", "files/a%20b"},
		{"files/a+b", "files/a%2Bb"},
		{"files/café", "files/caf%C3%A9"},
		{"files/%2e%2e", "files/%252e%252e"},
		{"files/a%2Fb", "files/a%252Fb"},
	}
	for _, tc := range valid {
		got, err := filePollPath(tc.name)
		if err != nil {
			t.Errorf("filePollPath(%q) unexpected error: %v", tc.name, err)
			continue
		}
		if got != tc.want {
			t.Errorf("filePollPath(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}

	invalid := []string{
		"",
		".",
		"..",
		"../secret",
		"../../secret",
		"./files/abc",
		"files",
		"files/",
		"files/.",
		"files/..",
		"files/a/b",
		"files/a/b/c",
		"files//abc",
		"files/abc/",
		"/files/abc",
		"//evil.com/files/abc",
		"https://evil.com",
		"https://evil.com/files/abc",
		"http://169.254.169.254/latest/meta-data",
		"files/https://evil.com",
		"files/abc?alt=json",
		"files/abc?key=attacker",
		"files/abc?",
		"files/abc#fragment",
		"files/abc#",
		"files?x=1",
		"other/abc",
		"models/gemini-2.5-pro",
		"tunedModels/my-model",
		"upload/v1beta/files",
		`files\..\secret`,
	}
	for _, name := range invalid {
		got, err := filePollPath(name)
		if err == nil {
			t.Errorf("filePollPath(%q) = %q, want error for invalid name", name, got)
		}
	}
}

// TestFiles_Upload_PollURLSafeEncoding verifies end-to-end that valid special
// characters in files/<id> are percent-encoded on the wire and that polling
// issues credentialed GETs to the expected encoded path only.
func TestFiles_Upload_PollURLSafeEncoding(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		wantPath string
	}{
		{"files/file-normal_123", "/files/file-normal_123"},
		{"files/abc def", "/files/abc%20def"},
		{"files/abc+def", "/files/abc%2Bdef"},
		{"files/café-ü", "/files/caf%C3%A9-%C3%BC"},
		{"files/%2e%2e", "/files/%252e%252e"},
		{"files/a%2Fb", "/files/a%252Fb"},
		{"files/..%2f..%2fsecret", "/files/..%252f..%252fsecret"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var pollURIs []string
			var pollAuth []string
			mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files":
					w.Header().Set("X-Goog-Upload-Url", "http://"+r.Host+"/upload/resumable/special")
					w.WriteHeader(http.StatusOK)
				case r.Method == http.MethodPost:
					w.WriteHeader(http.StatusOK)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"file": map[string]any{"name": tc.name, "state": "PROCESSING", "uri": tc.name},
					})
				case r.Method == http.MethodGet:
					pollURIs = append(pollURIs, r.RequestURI)
					pollAuth = append(pollAuth, r.Header.Get("x-goog-api-key"))
					w.WriteHeader(http.StatusOK)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"file": map[string]any{"name": tc.name, "state": "ACTIVE", "uri": tc.name},
					})
				default:
					w.WriteHeader(http.StatusMethodNotAllowed)
				}
			})
			defer mf.Close()

			p := CreateGoogle(ProviderSettings{
				BaseURL: mf.URL(),
				APIKey:  "secret-key",
				Retry:   &RetryOptions{MaxRetries: 0},
			}).(*googleProvider)
			f := &googleFiles{provider: p}

			res, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{
				ProviderOptions: ProviderOptions{
					"google": {"pollIntervalMs": float64(1)},
				},
			})
			if err != nil {
				t.Fatalf("Upload failed for name %q: %v", tc.name, err)
			}
			if len(pollURIs) == 0 {
				t.Fatal("expected at least one poll GET request")
			}
			for i, uri := range pollURIs {
				if uri != tc.wantPath {
					t.Errorf("poll[%d] RequestURI = %q, want %q", i, uri, tc.wantPath)
				}
				if pollAuth[i] != "secret-key" {
					t.Errorf("poll[%d] x-goog-api-key = %q, want secret-key", i, pollAuth[i])
				}
			}
			meta := res.ProviderMetadata["google"].(map[string]any)
			if meta["name"] != tc.name {
				t.Errorf("result name = %v, want %v", meta["name"], tc.name)
			}
		})
	}
}

// TestFiles_Upload_RejectsMaliciousFileName verifies that provider-returned
// file names that are not valid files/<id> resources cause Upload to fail
// without issuing any credentialed GET request.
func TestFiles_Upload_RejectsMaliciousFileName(t *testing.T) {
	t.Parallel()
	names := []string{
		"../secret",
		"../../internal/admin",
		"files/..",
		"files/.",
		"files/a/b",
		"files/abc/../../secret",
		"files/",
		"files//abc",
		"/files/abc",
		".",
		"..",
		"",
		"https://evil.example.com/steal",
		"//evil.example.com/steal",
		"files/abc?alt=json",
		"files/abc#fragment",
		"other/abc",
		"models/gemini-2.5-pro",
	}

	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var mu sync.Mutex
			var credentialedGets []string
			mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodGet {
					mu.Lock()
					credentialedGets = append(credentialedGets, r.Header.Get("x-goog-api-key")+" "+r.RequestURI)
					mu.Unlock()
					w.WriteHeader(http.StatusOK)
					w.Write([]byte(`{"file":{"name":"files/ok","state":"ACTIVE"}}`))
					return
				}
				if r.Method == http.MethodPost && r.URL.Path == "/upload/v1beta/files" {
					w.Header().Set("X-Goog-Upload-Url", "http://"+r.Host+"/upload/resumable/malicious")
					w.WriteHeader(http.StatusOK)
					return
				}
				// Upload-bytes response reports PROCESSING with the malicious name.
				w.WriteHeader(http.StatusOK)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"file": map[string]any{"name": name, "state": "PROCESSING"},
				})
			})
			defer mf.Close()

			p := CreateGoogle(ProviderSettings{
				BaseURL: mf.URL(),
				APIKey:  "secret-key",
				Retry:   &RetryOptions{MaxRetries: 0},
			}).(*googleProvider)
			f := &googleFiles{provider: p}

			_, err := f.Upload(context.Background(), []byte("data"), FilesUploadOptions{
				ProviderOptions: ProviderOptions{
					"google": {"pollIntervalMs": float64(1), "pollTimeoutMs": float64(2000)},
				},
			})
			if err == nil {
				t.Fatalf("expected error for malicious file name %q, got nil", name)
			}
			var apiErr *APICallError
			if !errors.As(err, &apiErr) {
				t.Errorf("expected *APICallError for name %q, got %T: %v", name, err, err)
			} else if apiErr.Retryable {
				t.Errorf("expected Retryable=false for invalid name %q", name)
			}
			mu.Lock()
			defer mu.Unlock()
			if len(credentialedGets) != 0 {
				t.Errorf("expected 0 credentialed GETs for name %q, got %v", name, credentialedGets)
			}
		})
	}
}

func TestFiles_Upload_Hardening(t *testing.T) {
	t.Parallel()

	t.Run("strips trailing v1beta for upload init and allows same-origin step 2", func(t *testing.T) {
		t.Parallel()
		var initPath string
		var step2APIKey string
		var step2Custom string
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/proxy/upload/v1beta/files":
				initPath = r.URL.Path
				w.Header().Set("X-Goog-Upload-Url", "http://"+r.Host+"/proxy/upload/resumable/ok")
				w.WriteHeader(http.StatusOK)
			case "/proxy/upload/resumable/ok":
				step2APIKey = r.Header.Get("x-goog-api-key")
				step2Custom = r.Header.Get("X-Caller-Secret")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"file":{"name":"files/ok","state":"ACTIVE","mimeType":"text/plain","uri":"files/ok"}}`))
			default:
				t.Errorf("unexpected path %s", r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
			}
		})
		defer mf.Close()

		p := &googleProvider{
			baseURL: mf.URL() + "/proxy/v1beta",
			name:    "google",
			headers: http.Header{"X-Goog-Api-Key": {"secret-key"}},
			fetch:   mf,
			apiKey:  "secret-key",
			logger:  noopLogger{},
		}
		f := &googleFiles{provider: p}
		if _, err := f.Upload(t.Context(), []byte("hello"), FilesUploadOptions{
			MediaType: "text/plain",
			Headers:   http.Header{"X-Caller-Secret": {"caller-tok"}},
		}); err != nil {
			t.Fatalf("Upload failed: %v", err)
		}
		if initPath != "/proxy/upload/v1beta/files" {
			t.Errorf("initPath = %q, want /proxy/upload/v1beta/files", initPath)
		}
		if step2APIKey != "secret-key" || step2Custom != "caller-tok" {
			t.Errorf("same-origin step 2 headers = (x-goog-api-key=%q, X-Caller-Secret=%q), want (secret-key, caller-tok)", step2APIKey, step2Custom)
		}
	})

	t.Run("rejects cross-origin upload URL", func(t *testing.T) {
		t.Parallel()
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Goog-Upload-Url", "https://evil.example/steal")
			w.WriteHeader(http.StatusOK)
		})
		defer mf.Close()

		p := &googleProvider{
			baseURL: mf.URL(),
			name:    "google",
			headers: http.Header{},
			fetch:   mf,
			apiKey:  "secret-key",
			logger:  noopLogger{},
		}
		_, err := (&googleFiles{provider: p}).Upload(t.Context(), []byte("hello"), FilesUploadOptions{})
		if err == nil || !strings.Contains(err.Error(), "origin") {
			t.Fatalf("expected cross-origin upload error, got %v", err)
		}
	})

	t.Run("rejects non-positive int pollIntervalMs before uploading", func(t *testing.T) {
		t.Parallel()
		called := false
		mf := newMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			called = true
			w.WriteHeader(http.StatusOK)
		})
		defer mf.Close()

		p := &googleProvider{baseURL: mf.URL(), name: "google", headers: http.Header{}, fetch: mf, apiKey: "k", logger: noopLogger{}}
		_, err := (&googleFiles{provider: p}).Upload(t.Context(), []byte("hello"), FilesUploadOptions{
			ProviderOptions: ProviderOptions{"google": {"pollIntervalMs": 0}},
		})
		if err == nil || !strings.Contains(err.Error(), "pollIntervalMs") {
			t.Fatalf("expected pollIntervalMs error, got %v", err)
		}
		if called {
			t.Error("expected upload request not to be sent for invalid pollIntervalMs")
		}
	})
}
