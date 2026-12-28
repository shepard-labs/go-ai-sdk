package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

type batchCallRecord struct {
	method string
	url    *url.URL
	header http.Header
	body   []byte
}

type batchMockFetcher struct {
	calls   []batchCallRecord
	handler func(req *http.Request, body []byte) (*http.Response, error)
}

func (f *batchMockFetcher) Do(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		body, _ = io.ReadAll(req.Body)
	}
	f.calls = append(f.calls, batchCallRecord{
		method: req.Method,
		url:    req.URL,
		header: req.Header.Clone(),
		body:   body,
	})
	if f.handler != nil {
		return f.handler(req, body)
	}
	return response(200, `{"id":"batch_default","status":"validating","endpoint":"/v1/responses","input_file_id":"file-in"}`), nil
}

func newBatchTestProvider(f Fetcher) Provider {
	return CreateOpenAI(ProviderSettings{
		APIKey:  "test-key",
		BaseURL: "https://example.test/v1",
		Fetch:   f,
	})
}

func decodeBodyMap(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("request body is not a JSON object (%q): %v", raw, err)
	}
	return m
}

func TestBatchProviderSurface(t *testing.T) {
	p := newBatchTestProvider(&batchMockFetcher{})
	if p.Err() != nil {
		t.Fatalf("Err() = %v", p.Err())
	}
	if p.Batch() == nil {
		t.Fatal("Batch() returned nil")
	}
	if p.Batches() == nil || p.Batches() != p.Batch() {
		t.Error("Batches() should alias the same Batch client as Batch()")
	}

	// Lazy initialization when constructed without a pre-wired client.
	op := &openaiProvider{apiKey: "k", baseURL: "https://example.test/v1", fetch: &batchMockFetcher{}}
	if op.Batch() == nil || op.Batches() == nil {
		t.Fatal("lazy Batch() / Batches() returned nil")
	}
}

func TestBatchCreate(t *testing.T) {
	respBody := `{
		"id":"batch_1",
		"object":"batch",
		"status":"validating",
		"endpoint":"/v1/responses",
		"input_file_id":"file-in",
		"created_at":1700000000,
		"expires_at":1700086400,
		"request_counts":{"total":5,"completed":1,"failed":0},
		"metadata":{"team":"ml"}
	}`

	t.Run("default endpoint and window and wire keys", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, respBody), nil
		}}
		p := newBatchTestProvider(f)
		info, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
			Model:       "gpt-5-mini",
			InputFileID: "file-in",
			Metadata:    map[string]string{"team": "ml"},
			Headers:     http.Header{"X-Custom": []string{"yes"}},
		})
		if err != nil {
			t.Fatalf("CreateBatch: %v", err)
		}
		if len(f.calls) != 1 {
			t.Fatalf("calls = %d, want 1", len(f.calls))
		}
		call := f.calls[0]
		if call.method != http.MethodPost || call.url.Path != "/v1/batches" {
			t.Errorf("request = %s %s, want POST /v1/batches", call.method, call.url.Path)
		}
		if got := call.header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("Authorization = %q", got)
		}
		if got := call.header.Get("Content-Type"); got != "application/json" {
			t.Errorf("Content-Type = %q", got)
		}
		if got := call.header.Get("X-Custom"); got != "yes" {
			t.Errorf("X-Custom = %q", got)
		}
		body := decodeBodyMap(t, call.body)
		if _, hasModel := body["model"]; hasModel {
			t.Errorf("POST /batches must not send top-level model: %v", body)
		}
		if _, hasTTL := body["output_expires_after"]; hasTTL {
			t.Errorf("output_expires_after should be omitted when unset: %v", body)
		}
		if body["input_file_id"] != "file-in" || body["endpoint"] != "/v1/responses" || body["completion_window"] != "24h" {
			t.Errorf("unexpected body: %v", body)
		}
		if info.ID != "batch_1" || info.Status != "validating" || info.InputFileID != "file-in" {
			t.Errorf("BatchInfo = %+v", info)
		}
		if info.CreatedAt == nil || *info.CreatedAt != 1700000000 || info.ExpiresAt == nil || *info.ExpiresAt != 1700086400 {
			t.Errorf("timestamps not mapped: %+v", info)
		}
		if info.RequestCounts == nil || info.RequestCounts.Total != 5 || info.RequestCounts.Completed != 1 {
			t.Errorf("RequestCounts = %+v", info.RequestCounts)
		}
		if info.Metadata["team"] != "ml" {
			t.Errorf("Metadata = %v", info.Metadata)
		}
	})

	t.Run("supported endpoint allowlist", func(t *testing.T) {
		for _, endpoint := range []string{
			"/v1/responses",
			"/v1/chat/completions",
			"/v1/completions",
			"/v1/embeddings",
			"/v1/images/generations",
			"/v1/images/edits",
		} {
			f := &batchMockFetcher{}
			p := newBatchTestProvider(f)
			_, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
				Endpoint:         endpoint,
				InputFileID:      "file-in",
				CompletionWindow: "24h",
			})
			if err != nil {
				t.Errorf("%s: unexpected error: %v", endpoint, err)
				continue
			}
			body := decodeBodyMap(t, f.calls[0].body)
			if body["endpoint"] != endpoint {
				t.Errorf("wire endpoint = %v, want %s", body["endpoint"], endpoint)
			}
		}
	})

	t.Run("unsupported endpoints rejected before HTTP", func(t *testing.T) {
		for _, endpoint := range []string{
			"/v1/audio/speech",
			"/v1/audio/transcriptions",
			"/v1/images/variations",
			"/chat/completions",
			"/v2/responses",
			"https://evil.example/v1/responses",
			"/v1/responses/extra",
		} {
			f := &batchMockFetcher{}
			p := newBatchTestProvider(f)
			_, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
				Endpoint:    endpoint,
				InputFileID: "file-in",
			})
			if err == nil {
				t.Errorf("%s: expected rejection", endpoint)
				continue
			}
			var invalid InvalidPromptError
			if !errors.As(err, &invalid) {
				t.Errorf("%s: error type = %T, want InvalidPromptError", endpoint, err)
			}
			if len(f.calls) != 0 {
				t.Errorf("%s: expected 0 HTTP calls, got %d", endpoint, len(f.calls))
			}
		}
	})

	t.Run("missing input file ID rejected", func(t *testing.T) {
		f := &batchMockFetcher{}
		p := newBatchTestProvider(f)
		_, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{Model: "gpt-5-mini"})
		if err == nil || len(f.calls) != 0 {
			t.Fatalf("err = %v, calls = %d; want error and 0 calls", err, len(f.calls))
		}
	})

	t.Run("output_expires_after wire format from option and provider option", func(t *testing.T) {
		t.Run("struct field", func(t *testing.T) {
			f := &batchMockFetcher{}
			p := newBatchTestProvider(f)
			if _, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
				InputFileID:                   "file-in",
				OutputFileExpiresAfterSeconds: new(172_800),
				ProviderOptions:               ProviderOptions{"openai": map[string]any{"outputFileExpiresAfter": 3600}},
			}); err != nil {
				t.Fatalf("CreateBatch: %v", err)
			}
			body := decodeBodyMap(t, f.calls[0].body)
			if _, wrongKey := body["outputFileExpiresAfter"]; wrongKey {
				t.Fatalf("body used camelCase key instead of output_expires_after: %v", body)
			}
			raw, ok := body["output_expires_after"].(map[string]any)
			if !ok {
				t.Fatalf("output_expires_after missing or wrong type: %v", body)
			}
			if raw["anchor"] != "created_at" || raw["seconds"] != float64(172_800) {
				t.Errorf("output_expires_after = %v, want {anchor:created_at seconds:172800}", raw)
			}
		})

		t.Run("provider option", func(t *testing.T) {
			f := &batchMockFetcher{}
			p := newBatchTestProvider(f)
			if _, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
				InputFileID:     "file-in",
				ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFileExpiresAfter": 3600}},
			}); err != nil {
				t.Fatalf("CreateBatch: %v", err)
			}
			body := decodeBodyMap(t, f.calls[0].body)
			raw, ok := body["output_expires_after"].(map[string]any)
			if !ok || raw["anchor"] != "created_at" || raw["seconds"] != float64(3600) {
				t.Errorf("output_expires_after = %v", body["output_expires_after"])
			}
		})
	})

	t.Run("invalid output TTL rejected before HTTP", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			opts CreateBatchOptions
		}{
			{"too small field", CreateBatchOptions{InputFileID: "file-in", OutputFileExpiresAfterSeconds: new(3599)}},
			{"too large field", CreateBatchOptions{InputFileID: "file-in", OutputFileExpiresAfterSeconds: new(2_592_001)}},
			{"too small provider option", CreateBatchOptions{InputFileID: "file-in", ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFileExpiresAfter": 3599}}}},
			{"non-integer provider option", CreateBatchOptions{InputFileID: "file-in", ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFileExpiresAfter": 3600.5}}}},
		} {
			f := &batchMockFetcher{}
			p := newBatchTestProvider(f)
			if _, err := p.Batch().CreateBatch(t.Context(), tc.opts); err == nil {
				t.Errorf("%s: expected error", tc.name)
			}
			if len(f.calls) != 0 {
				t.Errorf("%s: expected 0 calls, got %d", tc.name, len(f.calls))
			}
		}
	})
}

func TestBatchRetrieveListCancel(t *testing.T) {
	t.Run("retrieve and path escaping", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{"id":"batch_123","status":"completed","endpoint":"/v1/responses","input_file_id":"file-in","output_file_id":"file-out","error_file_id":"file-err","request_counts":{"total":2,"completed":2,"failed":0}}`), nil
		}}
		p := newBatchTestProvider(f)
		info, err := p.Batch().RetrieveBatch(t.Context(), "batch_123")
		if err != nil {
			t.Fatalf("RetrieveBatch: %v", err)
		}
		if f.calls[0].method != http.MethodGet || f.calls[0].url.Path != "/v1/batches/batch_123" {
			t.Errorf("request = %s %s", f.calls[0].method, f.calls[0].url.Path)
		}
		if info.OutputFileID != "file-out" || info.ErrorFileID != "file-err" {
			t.Errorf("file IDs = %q / %q", info.OutputFileID, info.ErrorFileID)
		}
		pm, ok := info.ProviderMetadata["openai"].(map[string]any)
		if !ok || pm["outputFileId"] != "file-out" || pm["errorFileId"] != "file-err" {
			t.Errorf("ProviderMetadata = %v", info.ProviderMetadata)
		}
	})

	t.Run("provider metadata omitted when file ids absent or empty", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{"id":"batch_123","status":"in_progress","output_file_id":"","error_file_id":null}`), nil
		}}
		p := newBatchTestProvider(f)
		info, err := p.Batch().RetrieveBatch(t.Context(), "batch_123")
		if err != nil {
			t.Fatalf("RetrieveBatch: %v", err)
		}
		if info.ProviderMetadata != nil {
			t.Errorf("ProviderMetadata = %v, want nil (upstream 47c1403c)", info.ProviderMetadata)
		}
	})

	t.Run("list pagination and items", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{
				"object":"list",
				"data":[
					{"id":"batch_2","status":"completed","output_file_id":"file-a","request_counts":{"total":1,"completed":1,"failed":0}},
					{"id":"batch_1","status":"failed","error_file_id":"file-e"}
				],
				"has_more":true,
				"first_id":"batch_2",
				"last_id":"batch_1"
			}`), nil
		}}
		p := newBatchTestProvider(f)
		res, err := p.Batch().ListBatches(t.Context(), ListBatchesOptions{Limit: new(2), After: "batch_3"})
		if err != nil {
			t.Fatalf("ListBatches: %v", err)
		}
		call := f.calls[0]
		if call.method != http.MethodGet || call.url.Path != "/v1/batches" {
			t.Errorf("request = %s %s", call.method, call.url.Path)
		}
		if call.url.Query().Get("limit") != "2" || call.url.Query().Get("after") != "batch_3" {
			t.Errorf("query = %v", call.url.Query())
		}
		if len(res.Batches) != 2 || res.Batches[0].ID != "batch_2" || res.Batches[1].ID != "batch_1" {
			t.Fatalf("Batches = %+v", res.Batches)
		}
		if !res.HasMore || res.LastID != "batch_1" || res.NextCursor != "batch_1" {
			t.Errorf("pagination = %+v", res)
		}
		pm0, _ := res.Batches[0].ProviderMetadata["openai"].(map[string]any)
		if pm0["outputFileId"] != "file-a" {
			t.Errorf("item 0 metadata = %v", res.Batches[0].ProviderMetadata)
		}
		pm1, _ := res.Batches[1].ProviderMetadata["openai"].(map[string]any)
		if pm1["errorFileId"] != "file-e" {
			t.Errorf("item 1 metadata = %v", res.Batches[1].ProviderMetadata)
		}
	})

	t.Run("list no next cursor when has_more false", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{"object":"list","data":[],"has_more":false,"last_id":"batch_last"}`), nil
		}}
		p := newBatchTestProvider(f)
		res, err := p.Batch().ListBatches(t.Context(), ListBatchesOptions{})
		if err != nil {
			t.Fatalf("ListBatches: %v", err)
		}
		if f.calls[0].url.RawQuery != "" {
			t.Errorf("unexpected query string: %q", f.calls[0].url.RawQuery)
		}
		if res.HasMore || res.NextCursor != "" || len(res.Batches) != 0 {
			t.Errorf("result = %+v", res)
		}
	})

	t.Run("cancel posts empty JSON object", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{"id":"batch_123","status":"cancelling"}`), nil
		}}
		p := newBatchTestProvider(f)
		info, err := p.Batch().CancelBatch(t.Context(), "batch_123")
		if err != nil {
			t.Fatalf("CancelBatch: %v", err)
		}
		call := f.calls[0]
		if call.method != http.MethodPost || call.url.Path != "/v1/batches/batch_123/cancel" {
			t.Errorf("request = %s %s", call.method, call.url.Path)
		}
		if strings.TrimSpace(string(call.body)) != "{}" {
			t.Errorf("cancel body = %q, want {}", call.body)
		}
		if call.header.Get("Content-Type") != "application/json" {
			t.Errorf("Content-Type = %q", call.header.Get("Content-Type"))
		}
		if info.ID != "batch_123" || info.Status != "cancelling" {
			t.Errorf("BatchInfo = %+v", info)
		}
	})

	t.Run("empty IDs and API errors", func(t *testing.T) {
		f := &batchMockFetcher{}
		p := newBatchTestProvider(f)
		if _, err := p.Batch().RetrieveBatch(t.Context(), ""); err == nil {
			t.Error("RetrieveBatch empty ID should fail")
		}
		if _, err := p.Batch().CancelBatch(t.Context(), ""); err == nil {
			t.Error("CancelBatch empty ID should fail")
		}
		if len(f.calls) != 0 {
			t.Errorf("expected 0 calls, got %d", len(f.calls))
		}

		fErr := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(400, `{"error":{"message":"batch not found","type":"invalid_request_error"}}`), nil
		}}
		pErr := newBatchTestProvider(fErr)
		_, err := pErr.Batch().RetrieveBatch(t.Context(), "missing")
		var apiErr *APICallError
		if !errors.As(err, &apiErr) || apiErr.Status != 400 || apiErr.Message != "batch not found" {
			t.Errorf("expected 400 APICallError, got %T: %v", err, err)
		}
	})
}

// batchByteRepeatReader streams b n times without allocating n bytes up front.
type batchByteRepeatReader struct {
	b byte
	n int64
}

func (r *batchByteRepeatReader) Read(p []byte) (int, error) {
	if r.n <= 0 {
		return 0, io.EOF
	}
	k := min(int64(len(p)), r.n)
	for i := range int(k) {
		p[i] = r.b
	}
	r.n -= k
	return int(k), nil
}

const (
	batchTestLinePrefix = `{"custom_id":"row","response":{"status_code":200,"body":{"data":"`
	batchTestLineSuffix = `"}}}` + "\n"
)

func batchPaddingLine(fill int64) io.Reader {
	return io.MultiReader(
		strings.NewReader(batchTestLinePrefix),
		&batchByteRepeatReader{b: 'a', n: fill},
		strings.NewReader(batchTestLineSuffix),
	)
}

func TestBatchDownloadResults(t *testing.T) {
	t.Run("explicit file ID parses JSONL rows", func(t *testing.T) {
		jsonl := strings.Join([]string{
			`{"custom_id":"req-1","response":{"status_code":200,"request_id":"req_xyz","body":{"id":"resp_1","output":[{"type":"message"}]}}}`,
			``,
			`{"custom_id":"req-2","response":{"status_code":500,"body":{"error":{"message":"boom"}}}}`,
			`{"custom_id":"req-3","response":null,"error":{"code":"batch_expired","message":"Batch expired"}}`,
			``,
		}, "\n")
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, jsonl), nil
		}}
		p := newBatchTestProvider(f)
		lines, err := p.Batch().DownloadBatchResults(t.Context(), "", "file-out")
		if err != nil {
			t.Fatalf("DownloadBatchResults: %v", err)
		}
		if len(f.calls) != 1 {
			t.Fatalf("calls = %d, want 1 (no batch retrieve when file ID given)", len(f.calls))
		}
		if f.calls[0].method != http.MethodGet || f.calls[0].url.Path != "/v1/files/file-out/content" {
			t.Errorf("request = %s %s", f.calls[0].method, f.calls[0].url.Path)
		}
		if len(lines) != 3 {
			t.Fatalf("lines = %d, want 3", len(lines))
		}
		if lines[0].CustomID != "req-1" || lines[0].StatusCode != 200 || lines[0].RequestID != "req_xyz" {
			t.Errorf("line 0 = %+v", lines[0])
		}
		if !strings.Contains(string(lines[0].Body), `"resp_1"`) || len(lines[0].Raw) == 0 {
			t.Errorf("line 0 Body/Raw = %s / %s", lines[0].Body, lines[0].Raw)
		}
		if lines[1].StatusCode != 500 {
			t.Errorf("line 1 status = %d", lines[1].StatusCode)
		}
		if lines[2].CustomID != "req-3" || lines[2].ErrorCode != "batch_expired" || lines[2].ErrorMessage != "Batch expired" {
			t.Errorf("line 2 = %+v", lines[2])
		}
	})

	t.Run("looks up output file via batch retrieve", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(req *http.Request, _ []byte) (*http.Response, error) {
			if req.URL.Path == "/v1/batches/batch_9" {
				return response(200, `{"id":"batch_9","status":"completed","output_file_id":"file-produced"}`), nil
			}
			return response(200, `{"custom_id":"ok","response":{"status_code":200,"body":{}}}`+"\n"), nil
		}}
		p := newBatchTestProvider(f)
		lines, err := p.Batch().DownloadBatchResults(t.Context(), "batch_9", "")
		if err != nil {
			t.Fatalf("DownloadBatchResults: %v", err)
		}
		if len(f.calls) != 2 || f.calls[0].url.Path != "/v1/batches/batch_9" || f.calls[1].url.Path != "/v1/files/file-produced/content" {
			t.Fatalf("unexpected call sequence: %+v", f.calls)
		}
		if len(lines) != 1 || lines[0].CustomID != "ok" {
			t.Errorf("lines = %+v", lines)
		}
	})

	t.Run("falls back to error file and errors when no file exists", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(req *http.Request, _ []byte) (*http.Response, error) {
			if req.URL.Path == "/v1/batches/batch_err" {
				return response(200, `{"id":"batch_err","status":"completed","error_file_id":"file-errors"}`), nil
			}
			return response(200, `{"custom_id":"e1","error":{"code":"server_error","message":"fail"}}`+"\n"), nil
		}}
		p := newBatchTestProvider(f)
		lines, err := p.Batch().DownloadBatchResults(t.Context(), "batch_err", "")
		if err != nil {
			t.Fatalf("DownloadBatchResults fallback: %v", err)
		}
		if f.calls[1].url.Path != "/v1/files/file-errors/content" || len(lines) != 1 || lines[0].ErrorCode != "server_error" {
			t.Errorf("fallback result = %+v (path %s)", lines, f.calls[1].url.Path)
		}

		fEmpty := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `{"id":"batch_pending","status":"in_progress"}`), nil
		}}
		pEmpty := newBatchTestProvider(fEmpty)
		_, err = pEmpty.Batch().DownloadBatchResults(t.Context(), "batch_pending", "")
		var dataErr InvalidResponseDataError
		if !errors.As(err, &dataErr) {
			t.Errorf("expected InvalidResponseDataError, got %T: %v", err, err)
		}

		// Neither ID nor batch ID provided: fail before any request.
		fNone := &batchMockFetcher{}
		if _, err := newBatchTestProvider(fNone).Batch().DownloadBatchResults(t.Context(), "", ""); err == nil || len(fNone.calls) != 0 {
			t.Errorf("empty args: err = %v, calls = %d", err, len(fNone.calls))
		}
	})

	t.Run("malformed JSONL row returns InvalidResponseDataError", func(t *testing.T) {
		_, err := parseBatchResultLines([]byte("{\"custom_id\":\"a\"}\nnot-json\n"))
		var dataErr InvalidResponseDataError
		if !errors.As(err, &dataErr) {
			t.Errorf("expected InvalidResponseDataError, got %T: %v", err, err)
		}
	})

	// Non-newline bytes surrounding the fill (the trailing \n is stripped by Scan).
	const lineFramingBytes = len(batchTestLinePrefix) + len(batchTestLineSuffix) - 1

	t.Run("downloads past 32MiB default body cap and accepts exact 64MiB line", func(t *testing.T) {
		// One line whose byte length is exactly maxBatchResultLineBytes
		// (64 MiB), well above the default 32 MiB JSON response body cap.
		fill := int64(maxBatchResultLineBytes - lineFramingBytes)
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(batchPaddingLine(fill))}, nil
		}}
		p := newBatchTestProvider(f)
		lines, err := p.Batch().DownloadBatchResults(t.Context(), "", "file-big")
		if err != nil {
			t.Fatalf("expected exact 64 MiB line to succeed, got %v", err)
		}
		if len(lines) != 1 || lines[0].CustomID != "row" || int64(len(lines[0].Raw)) != maxBatchResultLineBytes {
			t.Fatalf("unexpected parsed line metadata: count=%d rawLen=%d", len(lines), len(lines[0].Raw))
		}
	})

	t.Run("rejects line one byte over 64MiB via explicit check", func(t *testing.T) {
		fill := int64(maxBatchResultLineBytes-lineFramingBytes) + 1
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(batchPaddingLine(fill))}, nil
		}}
		p := newBatchTestProvider(f)
		_, err := p.Batch().DownloadBatchResults(t.Context(), "", "file-plus-one")
		if err == nil || !strings.Contains(err.Error(), "exceeds maximum size") {
			t.Fatalf("expected max line size error, got %v", err)
		}
	})

	t.Run("rejects line far larger than 64MiB via scanner overflow", func(t *testing.T) {
		fill := int64(maxBatchResultLineBytes-lineFramingBytes) + 4096
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(batchPaddingLine(fill))}, nil
		}}
		p := newBatchTestProvider(f)
		_, err := p.Batch().DownloadBatchResults(t.Context(), "", "file-too-big")
		if err == nil || !strings.Contains(err.Error(), "exceeds maximum size") {
			t.Fatalf("expected max line size error, got %v", err)
		}

		oversized := bytes.Join([][]byte{
			[]byte(`{"custom_id":"x","pad":"`),
			bytes.Repeat([]byte("a"), maxBatchResultLineBytes+4096),
			[]byte(`"}` + "\n"),
		}, nil)
		if _, err := parseBatchResultLines(oversized); err == nil {
			t.Fatal("parseBatchResultLines should reject >64MiB line")
		}
	})
}

func TestBatchParseResultLineStrictValidation(t *testing.T) {
	t.Run("rejects non-object missing custom_id or missing response and error", func(t *testing.T) {
		invalid := []string{
			`null`,
			`[1,2]`,
			`{}`,
			`{"custom_id":""}`,
			`{"custom_id":"x"}`,
			`{"custom_id":"x","response":null,"error":null}`,
			`{"response":{"status_code":200,"body":{}}}`,
		}
		for _, line := range invalid {
			_, err := parseBatchResultLine([]byte(line))
			var dataErr InvalidResponseDataError
			if !errors.As(err, &dataErr) {
				t.Errorf("line %s: expected InvalidResponseDataError, got %T: %v", line, err, err)
			}
		}
	})

	t.Run("extracts response body error message and code on non-2xx", func(t *testing.T) {
		line := `{"custom_id":"req-9","response":{"status_code":422,"request_id":"req_abc","body":{"error":{"message":"Invalid input","type":"invalid_request_error","code":"bad_field"}}}}`
		got, err := parseBatchResultLine([]byte(line))
		if err != nil {
			t.Fatalf("parseBatchResultLine: %v", err)
		}
		if got.CustomID != "req-9" || got.StatusCode != 422 || got.RequestID != "req_abc" {
			t.Errorf("metadata = %+v", got)
		}
		if got.ErrorMessage != "Invalid input" || got.ErrorCode != "bad_field" {
			t.Errorf("ErrorMessage/ErrorCode = %q/%q", got.ErrorMessage, got.ErrorCode)
		}
		if !strings.Contains(string(got.Body), `"Invalid input"`) {
			t.Errorf("Body should still be preserved: %s", got.Body)
		}

		// Numeric error code in body is stringified.
		numCode, err := parseBatchResultLine([]byte(`{"custom_id":"n","response":{"status_code":500,"body":{"error":{"message":"m","code":12345}}}}`))
		if err != nil || numCode.ErrorCode != "12345" || numCode.ErrorMessage != "m" {
			t.Errorf("numeric code = %+v, err = %v", numCode, err)
		}

		// Unparseable / non-error body falls back to status message.
		fallback, err := parseBatchResultLine([]byte(`{"custom_id":"f","response":{"status_code":502,"body":"bad gateway"}}`))
		if err != nil || !strings.Contains(fallback.ErrorMessage, "502") {
			t.Errorf("fallback ErrorMessage = %q, err = %v", fallback.ErrorMessage, err)
		}

		// Top-level error takes precedence over response body error.
		topErr, err := parseBatchResultLine([]byte(`{"custom_id":"t","response":{"status_code":500,"body":{"error":{"message":"inner"}}},"error":{"code":"batch_failed","message":"top"}}`))
		if err != nil || topErr.ErrorMessage != "top" || topErr.ErrorCode != "batch_failed" {
			t.Errorf("top-level precedence = %+v, err = %v", topErr, err)
		}
	})
}

func TestBatchDownloadResultsTerminalStatusAndBothFiles(t *testing.T) {
	t.Run("non-terminal statuses rejected even when output_file_id set", func(t *testing.T) {
		for _, status := range []string{"validating", "in_progress", "finalizing", "cancelling"} {
			f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
				return response(200, `{"id":"b1","status":"`+status+`","output_file_id":"file-out"}`), nil
			}}
			p := newBatchTestProvider(f)
			_, err := p.Batch().DownloadBatchResults(t.Context(), "b1", "")
			if err == nil || !strings.Contains(err.Error(), "not complete") {
				t.Errorf("status %s: err = %v, want error mentioning not complete", status, err)
			}
			var dataErr InvalidResponseDataError
			if !errors.As(err, &dataErr) {
				t.Errorf("status %s: expected InvalidResponseDataError, got %T", status, err)
			}
			for _, c := range f.calls {
				if strings.Contains(c.url.Path, "/content") {
					t.Errorf("status %s: must not download files before batch completes", status)
				}
			}
		}
	})

	t.Run("downloads and concatenates both output and error files", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(req *http.Request, _ []byte) (*http.Response, error) {
			switch req.URL.Path {
			case "/v1/batches/b_both":
				return response(200, `{"id":"b_both","status":"completed","output_file_id":"file-out","error_file_id":"file-err"}`), nil
			case "/v1/files/file-out/content":
				return response(200, `{"custom_id":"ok-1","response":{"status_code":200,"body":{"id":"r1"}}}`+"\n"), nil
			case "/v1/files/file-err/content":
				return response(200, `{"custom_id":"err-1","response":null,"error":{"code":"server_error","message":"failed"}}`+"\n"), nil
			default:
				return response(404, `{}`), nil
			}
		}}
		p := newBatchTestProvider(f)
		lines, err := p.Batch().DownloadBatchResults(t.Context(), "b_both", "")
		if err != nil {
			t.Fatalf("DownloadBatchResults: %v", err)
		}
		if len(lines) != 2 || lines[0].CustomID != "ok-1" || lines[1].CustomID != "err-1" || lines[1].ErrorCode != "server_error" {
			t.Fatalf("lines = %+v, want ok-1 then err-1", lines)
		}
		if len(f.calls) != 3 {
			t.Errorf("HTTP calls = %d, want 3 (retrieve + 2 files)", len(f.calls))
		}
	})
}

func TestBatchDownloadResultsRetriesTransientErrors(t *testing.T) {
	newRetryProvider := func(f Fetcher) Provider {
		return CreateOpenAI(ProviderSettings{
			APIKey:  "test-key",
			BaseURL: "https://example.test/v1",
			Fetch:   f,
			Retry:   &RetryOptions{MaxRetries: 2, BaseDelay: time.Millisecond, MaxDelay: 2 * time.Millisecond},
		})
	}
	okJSONL := `{"custom_id":"ok","response":{"status_code":200,"body":{}}}` + "\n"

	t.Run("retries 503 and succeeds", func(t *testing.T) {
		attempts := 0
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			attempts++
			if attempts < 3 {
				return response(503, `{"error":{"message":"overloaded","type":"server_error"}}`), nil
			}
			return response(200, okJSONL), nil
		}}
		lines, err := newRetryProvider(f).Batch().DownloadBatchResults(t.Context(), "", "file-retry")
		if err != nil || len(lines) != 1 || attempts != 3 {
			t.Fatalf("lines = %d, attempts = %d, err = %v; want 1 line and 3 attempts", len(lines), attempts, err)
		}
	})

	t.Run("retries transport error and succeeds", func(t *testing.T) {
		attempts := 0
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			attempts++
			if attempts == 1 {
				return nil, errors.New("dial tcp: connection reset by peer")
			}
			return response(200, okJSONL), nil
		}}
		lines, err := newRetryProvider(f).Batch().DownloadBatchResults(t.Context(), "", "file-retry")
		if err != nil || len(lines) != 1 || attempts != 2 {
			t.Fatalf("lines = %d, attempts = %d, err = %v; want 1 line and 2 attempts", len(lines), attempts, err)
		}
	})

	t.Run("does not retry non-retryable 400", func(t *testing.T) {
		attempts := 0
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			attempts++
			return response(400, `{"error":{"message":"bad request","type":"invalid_request_error"}}`), nil
		}}
		_, err := newRetryProvider(f).Batch().DownloadBatchResults(t.Context(), "", "file-retry")
		var apiErr *APICallError
		if !errors.As(err, &apiErr) || apiErr.Status != 400 || attempts != 1 {
			t.Fatalf("err = %v, attempts = %d; want 400 APICallError and 1 attempt", err, attempts)
		}
	})
}

func TestBatchCreateWindowAndOutputExpiresAfterValidation(t *testing.T) {
	batchOK := `{"id":"b1","status":"validating","input_file_id":"file-in"}`

	t.Run("rejects non-24h completion window before HTTP", func(t *testing.T) {
		for _, window := range []string{"12h", "1h", "7d"} {
			f := &batchMockFetcher{}
			_, err := newBatchTestProvider(f).Batch().CreateBatch(t.Context(), CreateBatchOptions{
				InputFileID: "file-in", CompletionWindow: window,
			})
			var promptErr InvalidPromptError
			if !errors.As(err, &promptErr) || len(f.calls) != 0 {
				t.Errorf("window %q: err = %v, calls = %d; want InvalidPromptError and 0 calls", window, err, len(f.calls))
			}
		}
	})

	t.Run("removes raw output_expires_after passthrough and treats nil as unset", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, batchOK), nil
		}}
		p := newBatchTestProvider(f)
		for _, provOpts := range []ProviderOptions{
			{"openai": map[string]any{"output_expires_after": map[string]any{"anchor": "bad", "seconds": 1}}},
			{"openai": map[string]any{"outputFileExpiresAfter": nil}},
			{"openai": map[string]any{"outputFileExpiresAfter": (*int)(nil)}},
		} {
			if _, err := p.Batch().CreateBatch(t.Context(), CreateBatchOptions{
				InputFileID: "file-in", ProviderOptions: provOpts,
			}); err != nil {
				t.Fatalf("CreateBatch with %v: %v", provOpts, err)
			}
		}
		for _, call := range f.calls {
			body := decodeBodyMap(t, call.body)
			if _, has := body["output_expires_after"]; has {
				t.Errorf("output_expires_after should be omitted, got %v", body["output_expires_after"])
			}
		}
	})

	t.Run("supports all Go integer types in batchOptionsSeconds and CreateBatch", func(t *testing.T) {
		for _, v := range []any{
			int(100), int8(100), int16(100), int32(100), int64(100),
			uint(100), uint8(100), uint16(100), uint32(100), uint64(100),
			float64(100), json.Number("100"), new(100),
		} {
			seconds, ok := batchOptionsSeconds(v)
			if !ok || seconds == nil || *seconds != 100 {
				t.Errorf("batchOptionsSeconds(%T(%v)) = (%v, %v), want (100, true)", v, v, seconds, ok)
			}
		}
		for _, bad := range []any{3600.5, "3600", true, struct{}{}, math.Inf(1)} {
			if _, ok := batchOptionsSeconds(bad); ok {
				t.Errorf("batchOptionsSeconds(%v) should be invalid", bad)
			}
		}

		for _, tc := range []struct {
			raw  any
			want float64
		}{
			{uint64(3600), 3600}, {int16(7200), 7200}, {int32(3600), 3600}, {int64(3600), 3600}, {json.Number("3600"), 3600},
		} {
			f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
				return response(200, batchOK), nil
			}}
			_, err := newBatchTestProvider(f).Batch().CreateBatch(t.Context(), CreateBatchOptions{
				InputFileID:     "file-in",
				ProviderOptions: ProviderOptions{"openai": map[string]any{"outputFileExpiresAfter": tc.raw}},
			})
			if err != nil {
				t.Fatalf("CreateBatch(%v): %v", tc.raw, err)
			}
			body := decodeBodyMap(t, f.calls[0].body)
			oea, _ := body["output_expires_after"].(map[string]any)
			if oea == nil || oea["seconds"] != tc.want || oea["anchor"] != "created_at" {
				t.Errorf("CreateBatch(%v) output_expires_after = %v", tc.raw, oea)
			}
		}
	})
}
