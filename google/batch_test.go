package google

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestBatch_InlineLifecycleAndFileResults(t *testing.T) {
	var createdPath string
	var createdBody map[string]any
	var cancelledPath string
	var listQuery string

	p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, ":batchGenerateContent"):
			createdPath = r.URL.Path
			b, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(b, &createdBody)
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"name":"batches/b1","metadata":{"state":"BATCH_STATE_RUNNING","createTime":"2026-12-01T00:00:00Z"}}`))
		case r.Method == http.MethodGet && r.URL.Path == "/batches/b1":
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{
				"name":"batches/b1",
				"done":true,
				"metadata":{
					"state":"BATCH_STATE_SUCCEEDED",
					"output":{"responsesFile":"files/out-1"}
				}
			}`))
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/download/v1beta/files/out-1:download"):
			w.WriteHeader(200)
			_, _ = w.Write([]byte(
				`{"key":"r1","response":{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]}}` + "\n" +
					`{"key":"r2","error":{"code":1,"status":"CANCELLED","message":"cancelled"}}` + "\n",
			))
		case r.Method == http.MethodPost && r.URL.Path == "/batches/b1:cancel":
			cancelledPath = r.URL.Path
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{}`))
		case r.Method == http.MethodGet && r.URL.Path == "/batches":
			listQuery = r.URL.RawQuery
			w.WriteHeader(200)
			_, _ = w.Write([]byte(`{"operations":[{"name":"batches/b1","done":true,"metadata":{"state":"BATCH_STATE_SUCCEEDED"}}],"nextPageToken":"tok-2"}`))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			w.WriteHeader(404)
		}
	}))

	batch := p.Batch()
	info, _, err := batch.Start(context.Background(), BatchStartOptions{
		Requests: []BatchRequest{{
			ID:      "r1",
			ModelID: ModelGemini35Flash,
			Options: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hello"}}}}},
		}},
		WebhookURL: "https://example.com/hook",
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if createdPath != "/models/gemini-3.5-flash:batchGenerateContent" {
		t.Errorf("createdPath = %q", createdPath)
	}
	if info.ID != "batches/b1" || info.Status != "pending" {
		t.Errorf("info = %+v", info)
	}
	batchMap := createdBody["batch"].(map[string]any)
	if batchMap["webhookConfig"] == nil {
		t.Errorf("missing webhookConfig: %+v", batchMap)
	}

	got, err := batch.Get(context.Background(), "batches/b1")
	if err != nil || got.Status != "completed" {
		t.Fatalf("Get = %+v, %v", got, err)
	}

	results, err := batch.Results(context.Background(), "batches/b1")
	if err != nil {
		t.Fatalf("Results: %v", err)
	}
	if len(results) != 2 || results[0].Status != "succeeded" || results[0].Response.Content[0].(TextContent).Text != "hi" || results[1].Status != "cancelled" {
		t.Errorf("unexpected results: %+v", results)
	}

	if err := batch.Cancel(context.Background(), "batches/b1"); err != nil || cancelledPath != "/batches/b1:cancel" {
		t.Errorf("Cancel err=%v path=%q", err, cancelledPath)
	}

	limit := 10
	list, err := batch.List(context.Background(), BatchListOptions{Limit: &limit, Cursor: "tok-1"})
	if err != nil || list.NextCursor != "tok-2" || !strings.Contains(listQuery, "pageSize=10") {
		t.Errorf("List = %+v query=%q err=%v", list, listQuery, err)
	}
}

func TestBatch_RejectsStructuredOutputSchema(t *testing.T) {
	p := newTestProvider(t, nil)
	_, _, err := p.Batch().Start(context.Background(), BatchStartOptions{
		Requests: []BatchRequest{{
			ID:      "r1",
			ModelID: ModelGemini35Flash,
			Options: GenerateOptions{
				ResponseFormat: &ResponseFormat{Type: "json", Schema: map[string]any{"type": "object"}},
				Messages:       []Message{UserMessage{Content: []UserContent{TextContent{Text: "x"}}}},
			},
		}},
	})
	if err == nil || !strings.Contains(err.Error(), "structured output schemas") {
		t.Errorf("expected structured output schema rejection, got %v", err)
	}
}

func TestBatch_Hardening(t *testing.T) {
	t.Run("uploadJSONL rejects cross-origin upload URL and preserves proxy prefix and queryParams", func(t *testing.T) {
		var initURI string
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			initURI = r.URL.RequestURI()
			w.Header().Set("X-Goog-Upload-URL", "https://evil.example/upload")
			w.WriteHeader(http.StatusOK)
		}))
		p.baseURL += "/proxy/v1beta"
		p.queryParams = map[string]string{"key": "qkey"}

		_, _, err := (&googleBatchClient{provider: p}).uploadJSONL(t.Context(), "job", []byte("{}\n"), nil)
		if err == nil || !strings.Contains(err.Error(), "origin") {
			t.Fatalf("expected cross-origin error, got %v", err)
		}
		if initURI != "/proxy/upload/v1beta/files?key=qkey" {
			t.Errorf("initURI = %q, want /proxy/upload/v1beta/files?key=qkey", initURI)
		}
	})

	t.Run("Results preserves alt=media and queryParams and populates ModelID", func(t *testing.T) {
		var dlURI string
		p := newTestProvider(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/proxy/v1beta/batches/b1":
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"name":"batches/b1","done":true,"metadata":{"state":"BATCH_STATE_SUCCEEDED","output":{"responsesFile":"files/out-1"}}}`))
			case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/proxy/download/v1beta/files/out-1:download"):
				dlURI = r.URL.RequestURI()
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"key":"r1","response":{"modelVersion":"gemini-3.5-flash","responseId":"resp-1","candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}}` + "\n"))
			default:
				t.Errorf("unexpected %s %s", r.Method, r.URL.String())
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		p.baseURL += "/proxy/v1beta"
		p.queryParams = map[string]string{"key": "qkey"}

		lines, err := p.Batch().Results(t.Context(), "batches/b1")
		if err != nil {
			t.Fatalf("Results: %v", err)
		}
		if !strings.Contains(dlURI, "alt=media") || !strings.Contains(dlURI, "key=qkey") {
			t.Errorf("dlURI = %q, want alt=media and key=qkey", dlURI)
		}
		if len(lines) != 1 || lines[0].Response.Response.ModelID != "gemini-3.5-flash" || lines[0].Response.Response.ID != "resp-1" {
			t.Errorf("unexpected response metadata: %+v", lines[0].Response.Response)
		}
	})

	t.Run("marshalBatchJSONLLine returns marshal errors", func(t *testing.T) {
		if _, err := marshalBatchJSONLLine("k", map[string]any{"bad": make(chan int)}); err == nil {
			t.Fatal("expected marshal error for channel value")
		}
	})
}
