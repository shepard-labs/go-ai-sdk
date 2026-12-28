package openai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"testing"
)

type resolverCall struct {
	method        string
	path          string
	authorization string
}

type resolverMockFetcher struct {
	calls []resolverCall
}

func (f *resolverMockFetcher) Do(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
	}
	f.calls = append(f.calls, resolverCall{
		method:        req.Method,
		path:          req.URL.Path,
		authorization: req.Header.Get("Authorization"),
	})
	switch {
	case req.URL.Path == "/v1/audio/transcriptions":
		return response(200, `data: [DONE]`+"\n\n"), nil
	case req.URL.Path == "/files" || req.URL.Path == "/v1/files":
		return response(200, `{"id":"file-res","object":"file","deleted":true,"data":[],"has_more":false}`), nil
	case strings.HasSuffix(req.URL.Path, "/content"):
		return response(200, `{"custom_id":"req-res","response":{"status_code":200,"body":{"id":"resp_res"}}}`+"\n"), nil
	case req.URL.Path == "/batches":
		return response(200, `{"id":"batch_res","status":"validating","input_file_id":"file-res"}`), nil
	default:
		return response(200, `{"id":"resp_res"}`), nil
	}
}

func TestAPIKeyResolverCoversAllCredentialPaths(t *testing.T) {
	f := &resolverMockFetcher{}
	seq := 0
	resolver := func(ctx context.Context) (string, error) {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		seq++
		return fmt.Sprintf("resolved-key-%d", seq), nil
	}
	// Static APIKey is intentionally also set: a key resolver supports
	// credential rotation and must override the static key per request.
	p := CreateOpenAI(ProviderSettings{
		APIKey:         "static-key",
		BaseURL:        "https://example.test/v1",
		Fetch:          f,
		APIKeyResolver: resolver,
	}).(*openaiProvider)

	ctx := t.Context()
	wantNextAuth := func() string {
		return fmt.Sprintf("Bearer resolved-key-%d", seq+1)
	}

	check := func(name string, fn func() error) {
		t.Helper()
		want := wantNextAuth()
		before := len(f.calls)
		if err := fn(); err != nil {
			t.Fatalf("%s: unexpected error: %v", name, err)
		}
		if len(f.calls) != before+1 {
			t.Fatalf("%s: expected 1 HTTP call, got %d", name, len(f.calls)-before)
		}
		if got := f.calls[len(f.calls)-1].authorization; got != want {
			t.Errorf("%s: Authorization = %q, want %q", name, got, want)
		}
	}

	check("executeJSON (POST)", func() error {
		_, err := p.executeJSON(ctx, "/chat/completions", []byte(`{"model":"gpt-4o"}`), nil)
		return err
	})
	check("executeBuffered GET", func() error {
		_, err := p.executeBuffered(ctx, http.MethodGet, "/models", nil, nil)
		return err
	})
	check("executeBuffered DELETE", func() error {
		_, err := p.executeBuffered(ctx, http.MethodDelete, "/files/file-res", nil, nil)
		return err
	})
	check("executeStream (POST stream)", func() error {
		resp, err := p.executeStream(ctx, "/responses", []byte(`{"stream":true}`), nil)
		if err != nil {
			return err
		}
		return resp.Body.Close()
	})
	check("executeMultipart", func() error {
		_, err := p.executeMultipart(ctx, "/files", nil, func(w *multipart.Writer) error {
			return w.WriteField("purpose", "batch")
		})
		return err
	})
	check("executeMultipartReader", func() error {
		_, err := p.executeMultipartReader(ctx, "/files", nil, strings.NewReader("payload"), "multipart/form-data; boundary=abc")
		return err
	})
	check("executeMultipartStream", func() error {
		resp, err := p.executeMultipartStream(ctx, "/audio/transcriptions", nil, []byte("--abc--\r\n"), "multipart/form-data; boundary=abc")
		if err != nil {
			return err
		}
		return resp.Body.Close()
	})
	check("Files.GetFileMetadata", func() error {
		_, err := p.Files().GetFileMetadata(ctx, "file-res")
		return err
	})
	check("Files.ListFiles", func() error {
		_, err := p.Files().ListFiles(ctx, ListFilesOptions{})
		return err
	})
	check("Files.DeleteFile", func() error {
		_, err := p.Files().DeleteFile(ctx, "file-res")
		return err
	})
	check("Files.UploadFile", func() error {
		_, err := p.Files().UploadFile(ctx, FilesUploadOptions{Data: []byte("x"), Filename: "x.txt"})
		return err
	})
	check("Batch.CreateBatch", func() error {
		_, err := p.Batch().CreateBatch(ctx, CreateBatchOptions{InputFileID: "file-res"})
		return err
	})
	check("Batch.RetrieveBatch", func() error {
		_, err := p.Batch().RetrieveBatch(ctx, "batch_res")
		return err
	})
	check("Batch.DownloadBatchResults", func() error {
		_, err := p.Batch().DownloadBatchResults(ctx, "", "file-res")
		return err
	})
}

func TestAPIKeyResolverPrecedenceAndErrors(t *testing.T) {
	t.Run("resolver only without static key is valid", func(t *testing.T) {
		t.Setenv("OPENAI_API_KEY", "")
		f := &resolverMockFetcher{}
		p := CreateOpenAI(ProviderSettings{
			BaseURL:        "https://example.test/v1",
			Fetch:          f,
			APIKeyResolver: func(context.Context) (string, error) { return "only-resolved", nil },
		})
		if p.Err() != nil {
			t.Fatalf("Err() = %v, want nil when APIKeyResolver is set", p.Err())
		}
		if _, err := p.(*openaiProvider).executeBuffered(t.Context(), http.MethodGet, "/models", nil, nil); err != nil {
			t.Fatalf("request failed: %v", err)
		}
		if got := f.calls[0].authorization; got != "Bearer only-resolved" {
			t.Errorf("Authorization = %q, want Bearer only-resolved", got)
		}
	})

	t.Run("per-call Authorization wins and skips resolver", func(t *testing.T) {
		f := &resolverMockFetcher{}
		calls := 0
		p := CreateOpenAI(ProviderSettings{
			APIKey:  "static-key",
			BaseURL: "https://example.test/v1",
			Fetch:   f,
			APIKeyResolver: func(context.Context) (string, error) {
				calls++
				return "resolved", nil
			},
		}).(*openaiProvider)
		perCall := http.Header{"Authorization": []string{"Bearer per-call"}}
		if _, err := p.executeBuffered(t.Context(), http.MethodGet, "/models", nil, perCall); err != nil {
			t.Fatalf("GET failed: %v", err)
		}
		if _, err := p.executeMultipart(t.Context(), "/files", perCall, func(w *multipart.Writer) error { return nil }); err != nil {
			t.Fatalf("multipart failed: %v", err)
		}
		if calls != 0 {
			t.Errorf("resolver called %d times, want 0", calls)
		}
		for _, c := range f.calls {
			if c.authorization != "Bearer per-call" {
				t.Errorf("%s %s Authorization = %q, want Bearer per-call", c.method, c.path, c.authorization)
			}
		}
	})

	t.Run("explicit provider Headers Authorization wins and skips resolver", func(t *testing.T) {
		f := &resolverMockFetcher{}
		calls := 0
		p := CreateOpenAI(ProviderSettings{
			APIKey:  "static-key",
			BaseURL: "https://example.test/v1",
			Fetch:   f,
			Headers: http.Header{"authorization": []string{"Bearer header-key"}},
			APIKeyResolver: func(context.Context) (string, error) {
				calls++
				return "resolved", nil
			},
		}).(*openaiProvider)
		if _, err := p.executeBuffered(t.Context(), http.MethodGet, "/models", nil, nil); err != nil {
			t.Fatalf("GET failed: %v", err)
		}
		if calls != 0 {
			t.Errorf("resolver called %d times, want 0", calls)
		}
		if got := f.calls[0].authorization; got != "Bearer header-key" {
			t.Errorf("Authorization = %q, want Bearer header-key", got)
		}
	})

	t.Run("resolver error aborts before HTTP request", func(t *testing.T) {
		f := &resolverMockFetcher{}
		boom := errors.New("vault unavailable")
		p := CreateOpenAI(ProviderSettings{
			APIKey:         "static-key",
			BaseURL:        "https://example.test/v1",
			Fetch:          f,
			APIKeyResolver: func(context.Context) (string, error) { return "", boom },
		}).(*openaiProvider)
		_, err := p.executeJSON(t.Context(), "/chat/completions", []byte(`{}`), nil)
		if !errors.Is(err, boom) {
			t.Errorf("error = %v, want wrapped %v", err, boom)
		}
		_, merr := p.executeMultipart(t.Context(), "/files", nil, func(w *multipart.Writer) error { return nil })
		if !errors.Is(merr, boom) {
			t.Errorf("multipart error = %v, want wrapped %v", merr, boom)
		}
		if len(f.calls) != 0 {
			t.Errorf("HTTP calls = %d, want 0 when resolver fails", len(f.calls))
		}
	})
}

func TestHeadersForCallCtxAuthEdgeCases(t *testing.T) {
	t.Run("lowercase non-canonical per-call Authorization skips resolver", func(t *testing.T) {
		p := CreateOpenAI(ProviderSettings{
			APIKey:  "static-key",
			BaseURL: "https://example.test/v1",
			Fetch:   &resolverMockFetcher{},
			APIKeyResolver: func(context.Context) (string, error) {
				return "resolved", nil
			},
		}).(*openaiProvider)
		perCall := http.Header{"authorization": []string{"Bearer per-call-lower"}}
		headers, err := p.headersForCallCtx(t.Context(), perCall)
		if err != nil {
			t.Fatalf("headersForCallCtx: %v", err)
		}
		if got := headers.Get("Authorization"); got != "Bearer per-call-lower" {
			t.Errorf("Authorization = %q, want Bearer per-call-lower", got)
		}
	})

	t.Run("empty Authorization slice does not delete resolved or static header", func(t *testing.T) {
		resolverP := CreateOpenAI(ProviderSettings{
			APIKey:         "static-key",
			BaseURL:        "https://example.test/v1",
			Fetch:          &resolverMockFetcher{},
			APIKeyResolver: func(context.Context) (string, error) { return "resolved-key", nil },
		}).(*openaiProvider)
		headers, err := resolverP.headersForCallCtx(t.Context(), http.Header{"Authorization": []string{}})
		if err != nil {
			t.Fatalf("headersForCallCtx with resolver: %v", err)
		}
		if got := headers.Get("Authorization"); got != "Bearer resolved-key" {
			t.Errorf("resolved Authorization = %q, want Bearer resolved-key", got)
		}

		staticP := CreateOpenAI(ProviderSettings{
			APIKey:  "static-key",
			BaseURL: "https://example.test/v1",
			Fetch:   &resolverMockFetcher{},
		}).(*openaiProvider)
		headers, err = staticP.headersForCallCtx(t.Context(), http.Header{"authorization": []string{}})
		if err != nil {
			t.Fatalf("headersForCallCtx static: %v", err)
		}
		if got := headers.Get("Authorization"); got != "Bearer static-key" {
			t.Errorf("static Authorization = %q, want Bearer static-key", got)
		}
	})

	t.Run("empty or whitespace-only resolver key returns error without HTTP or fallback", func(t *testing.T) {
		for _, resolvedKey := range []string{"", "   ", "\t\n"} {
			f := &resolverMockFetcher{}
			p := CreateOpenAI(ProviderSettings{
				APIKey:         "static-key",
				BaseURL:        "https://example.test/v1",
				Fetch:          f,
				APIKeyResolver: func(context.Context) (string, error) { return resolvedKey, nil },
			}).(*openaiProvider)
			_, err := p.executeJSON(t.Context(), "/chat/completions", []byte(`{}`), nil)
			if err == nil || !strings.Contains(err.Error(), "openai: API key resolver returned empty key") {
				t.Errorf("key %q: err = %v, want 'openai: API key resolver returned empty key'", resolvedKey, err)
			}
			if len(f.calls) != 0 {
				t.Errorf("key %q: expected 0 HTTP calls, got %d", resolvedKey, len(f.calls))
			}
		}
	})
}
