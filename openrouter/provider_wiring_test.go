package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestProviderFactoryWiring(t *testing.T) {
	t.Parallel()

	var paths []string
	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			paths = append(paths, req.URL.Path)
			switch req.URL.Path {
			case "/api/v1/embeddings":
				return jsonResp(200, `{"id":"e1","model":"emb-1","data":[{"index":0,"embedding":[0.1,0.2]}]}`), nil
			case "/api/v1/images":
				return jsonResp(200, `{"id":"i1","model":"img-1","data":[{"b64_json":"aGVsbG8="}]}`), nil
			case "/api/v1/rerank":
				return jsonResp(200, `{"id":"r1","model":"rerank-1","results":[{"index":0,"relevance_score":0.9}]}`), nil
			case "/api/v1/audio/transcriptions":
				return jsonResp(200, `{"text":"hello world"}`), nil
			case "/api/v1/audio/speech":
				resp := &http.Response{
					StatusCode: 200,
					Header:     http.Header{"Content-Type": {"audio/mpeg"}},
					Body:       io.NopCloser(strings.NewReader("MP3DATA")),
				}
				return resp, nil
			case "/api/alpha/decisions":
				return jsonResp(200, `{"id":"d1","model":"dec-1","answers":{"q":{"type":"noul","noul":0.8}}}`), nil
			default:
				t.Fatalf("unexpected path %q", req.URL.Path)
				return nil, nil
			}
		},
	}

	p := CreateOpenRouter(ProviderSettings{APIKey: "sk-test", Fetch: f})

	// Shared routing struct works for both RerankingOptions and DecisionOptions.
	sharedRouting := &DecisionProviderRouting{Order: []string{"cohere"}, AllowFallbacks: new(false)}

	if m := p.EmbeddingModel("emb-1"); m.ModelID() != "emb-1" || m.Provider() != "openrouter.embedding" {
		t.Fatalf("EmbeddingModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoEmbed(t.Context(), EmbedOptions{Values: []string{"hi"}}); err != nil {
		t.Fatalf("EmbeddingModel.DoEmbed error = %v", err)
	}
	if m := p.TextEmbeddingModel("emb-1"); m.ModelID() != "emb-1" || m.Provider() != "openrouter.embedding" {
		t.Fatalf("TextEmbeddingModel = (%q, %q)", m.ModelID(), m.Provider())
	}
	if m := p.ImageModel("img-1"); m.ModelID() != "img-1" || m.Provider() != "openrouter.image" {
		t.Fatalf("ImageModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "cat"}); err != nil {
		t.Fatalf("ImageModel.DoGenerate error = %v", err)
	}
	if m := p.RerankingModel("rerank-1", RerankingOptions{Provider: sharedRouting}); m.ModelID() != "rerank-1" || m.Provider() != "openrouter.reranking" {
		t.Fatalf("RerankingModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoRerank(t.Context(), RerankOptions{Query: "q", Documents: TextDocuments("d")}); err != nil {
		t.Fatalf("RerankingModel.DoRerank error = %v", err)
	}
	if m := p.Reranking("rerank-2"); m.ModelID() != "rerank-2" || m.Provider() != "openrouter.reranking" {
		t.Fatalf("Reranking = (%q, %q)", m.ModelID(), m.Provider())
	}
	if m := p.TranscriptionModel("whisper-1"); m.ModelID() != "whisper-1" || m.Provider() != "openrouter.transcription" {
		t.Fatalf("TranscriptionModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoGenerate(t.Context(), TranscriptionGenerateOptions{Audio: []byte("wav"), MediaType: "audio/wav"}); err != nil {
		t.Fatalf("TranscriptionModel.DoGenerate error = %v", err)
	}
	if m := p.Transcription("whisper-2"); m.ModelID() != "whisper-2" || m.Provider() != "openrouter.transcription" {
		t.Fatalf("Transcription = (%q, %q)", m.ModelID(), m.Provider())
	}
	if m := p.SpeechModel("tts-1"); m.ModelID() != "tts-1" || m.Provider() != "openrouter.speech" {
		t.Fatalf("SpeechModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hi"}); err != nil {
		t.Fatalf("SpeechModel.DoGenerate error = %v", err)
	}
	if m := p.Speech("tts-2"); m.ModelID() != "tts-2" || m.Provider() != "openrouter.speech" {
		t.Fatalf("Speech = (%q, %q)", m.ModelID(), m.Provider())
	}
	if m := p.DecisionModel("dec-1", DecisionOptions{Provider: sharedRouting}); m.ModelID() != "dec-1" || m.Provider() != "openrouter" {
		t.Fatalf("DecisionModel = (%q, %q)", m.ModelID(), m.Provider())
	} else if _, err := m.DoDecide(t.Context(), DecisionCallOptions{
		State:     []DecisionStatePart{DecisionTextPart{Text: "ok"}},
		Questions: map[string]DecisionQuestion{"q": DecisionBooleanQuestion{}},
	}); err != nil {
		t.Fatalf("DecisionModel.DoDecide error = %v", err)
	}
	if m := p.EvaluationModel("eval-1"); m.ModelID() != "eval-1" || m.Provider() != "openrouter" {
		t.Fatalf("EvaluationModel = (%q, %q)", m.ModelID(), m.Provider())
	}

	if len(paths) != 6 {
		t.Fatalf("expected 6 API calls, got %d (%v)", len(paths), paths)
	}
}

func TestImageDownloadSSRFHardening(t *testing.T) {
	t.Parallel()

	t.Run("rejects non-canonical IPv4 and 0.0.0.0/8 hosts", func(t *testing.T) {
		t.Parallel()
		for _, bad := range []string{
			"http://0.1.2.3/image.png",
			"http://2130706433/image.png",
			"http://0x7f000001/image.png",
			"http://0177.0.0.1/image.png",
			"http://127.1/image.png",
		} {
			if err := validateImageDownloadURL(bad, "https://openrouter.ai/api/v1"); err == nil {
				t.Errorf("validateImageDownloadURL(%q) = nil, want error", bad)
			}
		}
	})

	t.Run("blocks HTTP redirect to disallowed loopback target", func(t *testing.T) {
		t.Parallel()
		var secretHits atomic.Int32
		secretServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			secretHits.Add(1)
			_, _ = w.Write([]byte("SECRET"))
		}))
		defer secretServer.Close()

		apiServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/api/v1/images":
				w.Header().Set("Content-Type", "application/json")
				// Same origin as BaseURL, redirects to a different loopback origin (secretServer).
				_, _ = w.Write([]byte(`{"data":[{"url":"http://` + r.Host + `/redirect","media_type":"image/png"}]}`))
			case "/redirect":
				http.Redirect(w, r, secretServer.URL+"/meta", http.StatusFound)
			default:
				http.NotFound(w, r)
			}
		}))
		defer apiServer.Close()

		p := CreateOpenRouter(ProviderSettings{
			APIKey:  "sk-test",
			BaseURL: apiServer.URL + "/api/v1",
			// Use default HTTP client so CheckRedirect and DialContext protection are active.
		})
		_, err := p.ImageModel("img-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "test"})
		apiErr, ok := errors.AsType[*APICallError](err)
		if !ok {
			t.Fatalf("expected *APICallError, got %T: %v", err, err)
		}
		if apiErr.Retryable {
			t.Fatalf("expected Retryable=false on blocked redirect")
		}
		if secretHits.Load() != 0 {
			t.Fatalf("redirect reached disallowed target %d times", secretHits.Load())
		}
	})

	t.Run("dialer Control blocks resolved loopback IP for untrusted host", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("OK"))
		}))
		defer srv.Close()

		dial := newSafeImageDialContext("https://openrouter.ai/api/v1")
		_, err := dial(t.Context(), "tcp", strings.TrimPrefix(srv.URL, "http://"))
		if err == nil {
			t.Fatal("expected safe dialer to reject loopback connection for untrusted origin")
		}
	})
}

func TestConcurrentImageDownloadPreservesFirstError(t *testing.T) {
	t.Parallel()

	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			switch req.URL.String() {
			case "https://openrouter.ai/api/v1/images":
				return jsonResp(200, `{"data":[{"url":"https://storage.example.test/blob-slow"},{"url":"https://storage.example.test/blob-fail"}]}`), nil
			case "https://storage.example.test/blob-slow":
				<-req.Context().Done()
				return nil, req.Context().Err()
			case "https://storage.example.test/blob-fail":
				return jsonResp(503, `{"error":{"message":"signed url expired"}}`), nil
			default:
				t.Fatalf("unexpected URL %s", req.URL.String())
				return nil, nil
			}
		},
	}

	p := CreateOpenRouter(ProviderSettings{APIKey: "sk-test", Fetch: f})
	_, err := p.ImageModel("img-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "two"})
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.StatusCode != 503 {
		t.Fatalf("StatusCode = %d, want 503 (err=%v)", apiErr.StatusCode, err)
	}
}

func TestReadLimitedStrictRejectsOversized2xxResponse(t *testing.T) {
	t.Parallel()

	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			return &http.Response{
				StatusCode: 200,
				Header:     http.Header{"Content-Type": {"audio/mpeg"}},
				Body:       io.NopCloser(strings.NewReader(strings.Repeat("A", 64))),
			}, nil
		},
	}

	p := CreateOpenRouter(ProviderSettings{
		APIKey:               "sk-test",
		Fetch:                f,
		MaxResponseBodyBytes: 16,
	})
	_, err := p.SpeechModel("tts-1").DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if err == nil || !strings.Contains(err.Error(), "exceeds maximum allowed size") {
		t.Fatalf("expected size limit error, got %v", err)
	}
}

func TestDoRawAttemptsRespectsCanceledContext(t *testing.T) {
	t.Parallel()

	var attempts atomic.Int32
	f := &fakeFetcher{
		t: t,
		handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
			attempts.Add(1)
			return nil, req.Context().Err()
		},
	}

	p := CreateOpenRouter(ProviderSettings{
		APIKey: "sk-test",
		Fetch:  f,
		Retry:  &RetryOptions{MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, err := p.Chat("openai/gpt-4o").DoGenerate(ctx, GenerateOptions{
		Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %T: %v", err, err)
	}
	if _, isAPI := errors.AsType[*APICallError](err); isAPI {
		t.Fatalf("expected raw context.Canceled, not *APICallError: %v", err)
	}
	if attempts.Load() != 1 {
		t.Fatalf("attempts = %d, want 1 (no retries on canceled ctx)", attempts.Load())
	}
}

func TestStreamGoroutinesExitOnContextCancelWithoutDrain(t *testing.T) {
	t.Parallel()

	// Emit more than 32 chunks (the channel buffer size) so a goroutine ignoring
	// ctx.Done() would deadlock forever on ch <- ... and never close resp.Body.
	var sb strings.Builder
	for range 60 {
		sb.WriteString(`data: {"id":"c1","model":"m1","choices":[{"delta":{"content":"x"},"text":"x"}]}` + "\n\n")
	}
	sb.WriteString("data: [DONE]\n\n")
	ssePayload := sb.String()

	t.Run("chat stream closes body and exits on cancel", func(t *testing.T) {
		t.Parallel()
		closed := make(chan struct{})
		body := &closeNotifyReader{r: strings.NewReader(ssePayload), closed: closed}
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, _ map[string]any) (*http.Response, error) {
				return &http.Response{StatusCode: 200, Header: http.Header{}, Body: body}, nil
			},
		}
		p := CreateOpenRouter(ProviderSettings{APIKey: "sk-test", Fetch: f})
		ctx, cancel := context.WithCancel(t.Context())
		res, err := p.Chat("m1").DoStream(ctx, StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
		})
		if err != nil {
			t.Fatalf("DoStream error = %v", err)
		}
		// Read just one part, then cancel without draining.
		<-res.Parts
		cancel()

		select {
		case <-closed:
		case <-time.After(2 * time.Second):
			t.Fatal("chat stream producer leaked and did not close response body after cancel")
		}
	})

	t.Run("completion stream closes body and exits on cancel", func(t *testing.T) {
		t.Parallel()
		closed := make(chan struct{})
		body := &closeNotifyReader{r: strings.NewReader(ssePayload), closed: closed}
		f := &fakeFetcher{
			t: t,
			handler: func(req *http.Request, _ map[string]any) (*http.Response, error) {
				return &http.Response{StatusCode: 200, Header: http.Header{}, Body: body}, nil
			},
		}
		p := CreateOpenRouter(ProviderSettings{APIKey: "sk-test", Fetch: f})
		ctx, cancel := context.WithCancel(t.Context())
		res, err := p.Completion("m1").DoStream(ctx, StreamOptions{
			GenerateOptions: GenerateOptions{Messages: []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}}},
		})
		if err != nil {
			t.Fatalf("DoStream error = %v", err)
		}
		<-res.Parts
		cancel()

		select {
		case <-closed:
		case <-time.After(2 * time.Second):
			t.Fatal("completion stream producer leaked and did not close response body after cancel")
		}
	})
}

type closeNotifyReader struct {
	r      io.Reader
	closed chan struct{}
	once   atomic.Bool
}

func (c *closeNotifyReader) Read(p []byte) (int, error) { return c.r.Read(p) }
func (c *closeNotifyReader) Close() error {
	if c.once.CompareAndSwap(false, true) {
		close(c.closed)
	}
	return nil
}

func TestAssistantReasoningDetailsPriorityAndCacheControlAndEmptyText(t *testing.T) {
	t.Parallel()

	t.Run("message-level reasoning_details not wiped by part-level details", func(t *testing.T) {
		t.Parallel()
		detail := ReasoningDetail{Type: "reasoning.text", Text: "thought", Signature: "sig-1", ID: "rd-1", Format: "anthropic-claude-v1"}
		msgs, err := convertChatMessages([]Message{
			AssistantMessage{
				Content: []AssistantContent{
					ReasoningContent{
						Text:             "thought",
						ProviderMetadata: ProviderMetadata{"openrouter": map[string]any{"reasoning_details": []ReasoningDetail{detail}}},
					},
					TextContent{Text: "answer"},
				},
				ProviderOptions: ProviderOptions{
					"openrouter": {"reasoning_details": []ReasoningDetail{detail}},
				},
			},
		})
		if err != nil {
			t.Fatalf("convertChatMessages error = %v", err)
		}
		if len(msgs[0].ReasoningDetails) != 1 || msgs[0].ReasoningDetails[0].ID != "rd-1" {
			t.Fatalf("ReasoningDetails = %#v, want 1 detail rd-1", msgs[0].ReasoningDetails)
		}
		if msgs[0].Reasoning != "thought" {
			t.Fatalf("Reasoning = %q, want %q", msgs[0].Reasoning, "thought")
		}
	})

	t.Run("typed-nil and empty CacheControl fall back cleanly", func(t *testing.T) {
		t.Parallel()
		var typedNil *CacheControl
		got := cacheControlFromOptions(ProviderOptions{
			"openrouter": {
				"cacheControl":  typedNil,
				"cache_control": CacheControl{Type: "ephemeral"},
			},
		})
		if got == nil || got.Type != "ephemeral" {
			t.Fatalf("got = %#v, want ephemeral", got)
		}
		if empty := cacheControlFromOptions(ProviderOptions{"openrouter": {"cacheControl": CacheControl{}}}); empty != nil {
			t.Fatalf("empty CacheControl returned %#v, want nil", empty)
		}
	})

	t.Run("empty SystemMessage preserves text field in JSON", func(t *testing.T) {
		t.Parallel()
		msgs, err := convertChatMessages([]Message{SystemMessage{Content: ""}})
		if err != nil {
			t.Fatalf("convertChatMessages error = %v", err)
		}
		b, err := json.Marshal(msgs)
		if err != nil {
			t.Fatalf("Marshal error = %v", err)
		}
		if !strings.Contains(string(b), `"text":""`) {
			t.Fatalf("marshaled JSON = %s, want empty text field preserved", string(b))
		}
	})
}

func TestRoutingObjectAcceptsStringMapsAndParseAPIErrorSetsRetryable(t *testing.T) {
	t.Parallel()

	merged, ok := mergeProviderRouting(
		[]any{map[string]string{"order": "openai"}},
		map[string]string{"sort": "price"},
		true,
	)
	if !ok || merged["sort"] != "price" || merged["order"] != "openai" {
		t.Fatalf("mergeProviderRouting(map[string]string) = (%#v, %v)", merged, ok)
	}

	apiErr := parseAPIError(http.StatusBadGateway, []byte("Bad Gateway"))
	if !apiErr.Retryable {
		t.Fatalf("parseAPIError(502) Retryable = false, want true")
	}
	if parseAPIError(http.StatusBadRequest, []byte("Bad Request")).Retryable {
		t.Fatalf("parseAPIError(400) Retryable = true, want false")
	}
}

func TestTranscriptionRejectsMalformedSegmentsAndWords(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		body string
	}{
		{name: "segment missing start", body: `{"text":"hi","segments":[{"text":"hi","end":1.0}]}`},
		{name: "word missing word text", body: `{"text":"hi","words":[{"start":0.0,"end":0.5}]}`},
		{name: "word null entry", body: `{"text":"hi","words":[null]}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			f := &fakeFetcher{
				t: t,
				handler: func(req *http.Request, body map[string]any) (*http.Response, error) {
					return jsonResp(200, tc.body), nil
				},
			}
			p := CreateOpenRouter(ProviderSettings{APIKey: "sk-test", Fetch: f})
			_, err := p.TranscriptionModel("whisper-1").DoGenerate(t.Context(), TranscriptionGenerateOptions{
				Audio:     []byte("wav"),
				MediaType: "audio/wav",
			})
			if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
				t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
			}
		})
	}
}
