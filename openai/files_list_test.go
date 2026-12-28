package openai

import (
	"errors"
	"net/http"
	"testing"
)

func TestListFilesQueryAndMapping(t *testing.T) {
	f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
		return response(200, `{
			"object":"list",
			"data":[
				{"id":"file-1","object":"file","bytes":120,"created_at":1700000000,"filename":"a.jsonl","purpose":"batch","status":"processed"},
				{"id":"file-2","object":"file","filename":"b.txt","purpose":"batch","expires_at":1700003600}
			],
			"has_more":true,
			"first_id":"file-1",
			"last_id":"file-2"
		}`), nil
	}}
	p := newBatchTestProvider(f)
	res, err := p.Files().ListFiles(t.Context(), ListFilesOptions{
		Limit:   new(10),
		After:   "file-0",
		Purpose: "batch",
	})
	if err != nil {
		t.Fatalf("ListFiles: %v", err)
	}
	if len(f.calls) != 1 {
		t.Fatalf("calls = %d, want 1", len(f.calls))
	}
	call := f.calls[0]
	if call.method != http.MethodGet || call.url.Path != "/v1/files" {
		t.Errorf("request = %s %s, want GET /v1/files", call.method, call.url.Path)
	}
	q := call.url.Query()
	if q.Get("limit") != "10" || q.Get("after") != "file-0" || q.Get("purpose") != "batch" {
		t.Errorf("query = %v", q)
	}
	if res.FirstID != "file-1" || res.LastID != "file-2" || !res.HasMore {
		t.Errorf("pagination = %+v", res)
	}
	if len(res.Files) != 2 {
		t.Fatalf("Files len = %d, want 2", len(res.Files))
	}
	if got := res.Files[0].ProviderReference["openai"]; got != "file-1" {
		t.Errorf("ProviderReference = %v", res.Files[0].ProviderReference)
	}
	if res.Files[0].Filename != "a.jsonl" {
		t.Errorf("Filename = %q", res.Files[0].Filename)
	}
	pm, ok := res.Files[0].ProviderMetadata["openai"].(map[string]any)
	if !ok || pm["purpose"] != "batch" || pm["status"] != "processed" || pm["bytes"] != 120 || pm["createdAt"] != int64(1700000000) {
		t.Errorf("ProviderMetadata = %v", res.Files[0].ProviderMetadata)
	}
	pm2, _ := res.Files[1].ProviderMetadata["openai"].(map[string]any)
	if pm2["expiresAt"] != int64(1700003600) {
		t.Errorf("second file expiresAt metadata = %v", pm2["expiresAt"])
	}
}

func TestListFilesEmptyAndNoParams(t *testing.T) {
	f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
		return response(200, `{"object":"list","data":[],"has_more":false}`), nil
	}}
	p := newBatchTestProvider(f)
	res, err := p.Files().ListFiles(t.Context(), ListFilesOptions{})
	if err != nil {
		t.Fatalf("ListFiles: %v", err)
	}
	if f.calls[0].url.RawQuery != "" {
		t.Errorf("RawQuery = %q, want empty", f.calls[0].url.RawQuery)
	}
	if res.Files == nil || len(res.Files) != 0 || res.HasMore {
		t.Errorf("result = %+v", res)
	}
}

func TestListFilesErrors(t *testing.T) {
	t.Run("http error", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(401, `{"error":{"message":"bad key","type":"invalid_request_error"}}`), nil
		}}
		_, err := newBatchTestProvider(f).Files().ListFiles(t.Context(), ListFilesOptions{})
		var apiErr *APICallError
		if !errors.As(err, &apiErr) || apiErr.Status != 401 {
			t.Errorf("expected 401 APICallError, got %T: %v", err, err)
		}
	})

	t.Run("invalid json", func(t *testing.T) {
		f := &batchMockFetcher{handler: func(*http.Request, []byte) (*http.Response, error) {
			return response(200, `not-json`), nil
		}}
		_, err := newBatchTestProvider(f).Files().ListFiles(t.Context(), ListFilesOptions{})
		var dataErr InvalidResponseDataError
		if !errors.As(err, &dataErr) {
			t.Errorf("expected InvalidResponseDataError, got %T: %v", err, err)
		}
	})
}
