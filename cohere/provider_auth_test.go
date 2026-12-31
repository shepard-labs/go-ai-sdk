package cohere

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func okChatResp() *http.Response {
	return jsonResp(200, `{"generation_id":"g","message":{"role":"assistant","content":[]},"finish_reason":"COMPLETE","usage":{"tokens":{"input_tokens":1,"output_tokens":1}}}`)
}

func okStreamResp() *http.Response {
	sse := "event: message-start\ndata: {\"type\":\"message-start\",\"id\":\"id1\"}\n\nevent: message-end\ndata: {\"type\":\"message-end\",\"delta\":{\"finish_reason\":\"COMPLETE\",\"usage\":{\"tokens\":{\"input_tokens\":1,\"output_tokens\":1}}}}\n\n"
	return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(sse))}
}

func TestVersionAndUserAgentRFC9110(t *testing.T) {
	if Version != "4.0.104" {
		t.Fatalf("Version = %q, want 4.0.104", Version)
	}
	if strings.Count(userAgent, "/") != 1 {
		t.Fatalf("userAgent %q violates RFC 9110 single-slash format", userAgent)
	}
	if userAgent != "ai-sdk-cohere/4.0.104" {
		t.Fatalf("userAgent = %q", userAgent)
	}

	// Default User-Agent.
	fetch := &mockFetcher{responses: []*http.Response{okChatResp()}}
	p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})
	if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := fetch.requests[0].Header.Get("User-Agent"); got != "ai-sdk-cohere/"+Version {
		t.Fatalf("default User-Agent = %q", got)
	}

	// Provider-level caller-supplied User-Agent is preserved.
	fetch2 := &mockFetcher{responses: []*http.Response{okChatResp(), okChatResp()}}
	p2 := CreateCohere(ProviderSettings{
		APIKey:  "k",
		Headers: http.Header{"User-Agent": {"my-app/1.0"}},
		Fetch:   fetch2,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	if _, err := p2.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := fetch2.requests[0].Header.Get("User-Agent"); got != "my-app/1.0" {
		t.Fatalf("provider User-Agent = %q, want my-app/1.0", got)
	}

	// Per-call User-Agent overrides provider-level User-Agent.
	if _, err := p2.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{
		Headers: http.Header{"User-Agent": {"per-call-app/2.0"}},
	}); err != nil {
		t.Fatal(err)
	}
	if got := fetch2.requests[1].Header.Get("User-Agent"); got != "per-call-app/2.0" {
		t.Fatalf("per-call User-Agent = %q, want per-call-app/2.0", got)
	}
}

func TestAPIKeyResolverPrecedenceAndRotation(t *testing.T) {
	t.Setenv("COHERE_API_KEY", "")

	// 1. APIKeyResolver alone does not set p.Err(), rotates per call, and overrides static APIKey.
	var calls atomic.Int32
	fetch := &mockFetcher{responses: []*http.Response{okChatResp(), okChatResp()}}
	p := CreateCohere(ProviderSettings{
		APIKey: "static-key",
		APIKeyResolver: func(ctx context.Context) (string, error) {
			n := calls.Add(1)
			if n == 1 {
				return "rotated-1", nil
			}
			return "rotated-2", nil
		},
		Fetch: fetch,
		Retry: &RetryOptions{MaxRetries: 0},
	})
	if p.Err() != nil {
		t.Fatalf("unexpected Err() with APIKeyResolver: %v", p.Err())
	}
	if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); err != nil {
		t.Fatal(err)
	}
	if fetch.requests[0].Header.Get("Authorization") != "Bearer rotated-1" || fetch.requests[1].Header.Get("Authorization") != "Bearer rotated-2" {
		t.Fatalf("rotation failed: %q, %q", fetch.requests[0].Header.Get("Authorization"), fetch.requests[1].Header.Get("Authorization"))
	}

	// 2. Per-call Authorization header wins over APIKeyResolver without calling resolver.
	beforeCalls := calls.Load()
	fetch.responses = append(fetch.responses, okChatResp())
	if _, err := p.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{
		Headers: http.Header{"authorization": {"Bearer per-call-key"}},
	}); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != beforeCalls {
		t.Fatalf("resolver was called despite per-call Authorization header")
	}
	if got := fetch.requests[2].Header.Get("Authorization"); got != "Bearer per-call-key" {
		t.Fatalf("per-call auth = %q", got)
	}

	// 3. Provider-level settings.Headers Authorization wins over APIKeyResolver and static APIKey, and avoids ErrMissingAPIKey.
	var providerHdrResolverCalls atomic.Int32
	fetch3 := &mockFetcher{responses: []*http.Response{okChatResp(), okChatResp()}}
	p3 := CreateCohere(ProviderSettings{
		Headers: http.Header{"Authorization": {"Bearer provider-header-key"}},
		APIKeyResolver: func(ctx context.Context) (string, error) {
			providerHdrResolverCalls.Add(1)
			return "should-not-be-used", nil
		},
		Fetch: fetch3,
		Retry: &RetryOptions{MaxRetries: 0},
	})
	if p3.Err() != nil {
		t.Fatalf("unexpected Err() when settings.Headers has Authorization: %v", p3.Err())
	}
	if _, err := p3.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); err != nil {
		t.Fatal(err)
	}
	if providerHdrResolverCalls.Load() != 0 {
		t.Fatalf("resolver was called despite provider-level Authorization header")
	}
	if got := fetch3.requests[0].Header.Get("Authorization"); got != "Bearer provider-header-key" {
		t.Fatalf("provider header auth = %q", got)
	}
	// Per-call Authorization still overrides provider-level Authorization.
	if _, err := p3.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{
		Headers: http.Header{"Authorization": {"Bearer override-provider-header"}},
	}); err != nil {
		t.Fatal(err)
	}
	if got := fetch3.requests[1].Header.Get("Authorization"); got != "Bearer override-provider-header" {
		t.Fatalf("per-call override auth = %q", got)
	}

	// 4. Provider-level Authorization header alone (no APIKey, no APIKeyResolver) does NOT set ErrMissingAPIKey.
	pHeaderOnly := CreateCohere(ProviderSettings{
		Headers: http.Header{"authorization": {"Bearer hdr-only"}},
		Fetch:   &mockFetcher{responses: []*http.Response{okChatResp()}},
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	if pHeaderOnly.Err() != nil {
		t.Fatalf("header-only auth set Err(): %v", pHeaderOnly.Err())
	}

	// 5. Empty ProviderSettings{Fetch: f} with no COHERE_API_KEY still sets ErrMissingAPIKey.
	pEmpty := CreateCohere(ProviderSettings{Fetch: &mockFetcher{}})
	if !errors.Is(pEmpty.Err(), ErrMissingAPIKey) {
		t.Fatalf("empty settings Err() = %v, want ErrMissingAPIKey", pEmpty.Err())
	}
}

func TestAPIKeyResolverErrorsStreamingAndMultipart(t *testing.T) {
	t.Setenv("COHERE_API_KEY", "")

	// Resolver error fails without network I/O.
	sentinel := errors.New("vault unavailable")
	errFetch := &mockFetcher{}
	pErr := CreateCohere(ProviderSettings{
		APIKeyResolver: func(ctx context.Context) (string, error) {
			return "", sentinel
		},
		Fetch: errFetch,
		Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
	})
	if _, err := pErr.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); !errors.Is(err, sentinel) {
		t.Fatalf("got %v, want sentinel error", err)
	}
	if len(errFetch.requests) != 0 {
		t.Fatalf("resolver error performed network I/O")
	}

	// Resolver returning empty/whitespace key fails with ErrMissingAPIKey without network I/O.
	emptyKeyFetch := &mockFetcher{}
	pEmptyKey := CreateCohere(ProviderSettings{
		APIKeyResolver: func(ctx context.Context) (string, error) {
			return "   ", nil
		},
		Fetch: emptyKeyFetch,
		Retry: &RetryOptions{MaxRetries: 0},
	})
	if _, err := pEmptyKey.LanguageModel(ModelCommandA032025).DoGenerate(context.Background(), GenerateOptions{}); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("empty key got %v, want ErrMissingAPIKey", err)
	}
	if len(emptyKeyFetch.requests) != 0 {
		t.Fatalf("empty resolved key performed network I/O")
	}

	// Streaming path invokes APIKeyResolver and propagates errors.
	streamFetch := &mockFetcher{responses: []*http.Response{okStreamResp()}}
	pStream := CreateCohere(ProviderSettings{
		APIKeyResolver: func(ctx context.Context) (string, error) { return "stream-key", nil },
		Fetch:          streamFetch,
		Retry:          &RetryOptions{MaxRetries: 0},
	})
	sr, err := pStream.LanguageModel(ModelCommandA032025).DoStream(context.Background(), StreamOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for range sr.Stream {
	}
	if got := streamFetch.requests[0].Header.Get("Authorization"); got != "Bearer stream-key" {
		t.Fatalf("stream auth = %q", got)
	}

	// executeMultipart invokes APIKeyResolver, sets multipart Content-Type, and retries on 500.
	var mpAttempts atomic.Int32
	mpFetch := &mockFetcher{responses: []*http.Response{
		jsonResp(500, `{"message":"try again"}`),
		jsonResp(200, `{"text":"hello"}`),
	}}
	pMP := CreateCohere(ProviderSettings{
		APIKeyResolver: func(ctx context.Context) (string, error) {
			if mpAttempts.Add(1) == 1 {
				return "mp-key-1", nil
			}
			return "mp-key-2", nil
		},
		Fetch: mpFetch,
		Retry: &RetryOptions{MaxRetries: 1, BaseDelay: time.Nanosecond, MaxDelay: time.Nanosecond},
	}).(*cohereProvider)
	resp, err := pMP.executeMultipart(context.Background(), endpointAudioTranscriptions, "multipart/form-data; boundary=abc", []byte("--abc--"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if string(resp.Body) != `{"text":"hello"}` {
		t.Fatalf("unexpected multipart body %q", string(resp.Body))
	}
	if len(mpFetch.requests) != 2 {
		t.Fatalf("expected 2 multipart attempts, got %d", len(mpFetch.requests))
	}
	if mpFetch.requests[0].URL.Path != "/v2/audio/transcriptions" {
		t.Fatalf("unexpected multipart path %q", mpFetch.requests[0].URL.Path)
	}
	if mpFetch.requests[0].Header.Get("Content-Type") != "multipart/form-data; boundary=abc" {
		t.Fatalf("unexpected Content-Type %q", mpFetch.requests[0].Header.Get("Content-Type"))
	}
	if mpFetch.requests[0].Header.Get("Authorization") != "Bearer mp-key-1" || mpFetch.requests[1].Header.Get("Authorization") != "Bearer mp-key-2" {
		t.Fatalf("multipart key rotation failed: %q, %q", mpFetch.requests[0].Header.Get("Authorization"), mpFetch.requests[1].Header.Get("Authorization"))
	}
}

func TestTranscriptionModelWiringAndInvalidArgumentError(t *testing.T) {
	p := CreateCohere(ProviderSettings{APIKey: "k", Fetch: &mockFetcher{}})
	tm1 := p.Transcription(ModelCohereTranscribe20)
	tm2 := p.TranscriptionModel(ModelCohereTranscribe20Nano)
	if tm1.Provider() != "cohere.transcription" || tm1.ModelID() != ModelCohereTranscribe20 {
		t.Fatalf("unexpected Transcription model: %s / %s", tm1.Provider(), tm1.ModelID())
	}
	if tm2.Provider() != "cohere.transcription" || tm2.ModelID() != ModelCohereTranscribe20Nano {
		t.Fatalf("unexpected TranscriptionModel: %s / %s", tm2.Provider(), tm2.ModelID())
	}
	if _, err := tm1.DoGenerate(context.Background(), TranscriptionOptions{}); err == nil {
		t.Fatal("expected DoGenerate with empty audio to return InvalidArgumentError")
	} else if _, ok := errors.AsType[InvalidArgumentError](err); !ok {
		t.Fatalf("expected InvalidArgumentError for empty audio, got %T (%v)", err, err)
	}

	errWithArg := InvalidArgumentError{Argument: "providerOptions", Message: "language is required"}
	if errWithArg.Error() != "cohere: invalid argument providerOptions: language is required" {
		t.Fatalf("InvalidArgumentError with arg = %q", errWithArg.Error())
	}
	errNoArg := InvalidArgumentError{Message: "missing input"}
	if errNoArg.Error() != "cohere: invalid argument: missing input" {
		t.Fatalf("InvalidArgumentError without arg = %q", errNoArg.Error())
	}

	// Verify StreamSource satisfies StreamPart.
	var part StreamPart = StreamSource{SourceContent: SourceContent{SourceType: "document", ID: "s1"}}
	part.IsStreamPart()
}

func TestParseLanguageOptions(t *testing.T) {
	got, err := parseLanguageOptions(ProviderOptions{
		"cohere": {
			"thinking":        map[string]any{"type": "enabled", "tokenBudget": 2048},
			"safetyMode":      "STRICT",
			"citationOptions": map[string]any{"mode": "ACCURATE"},
			"strictTools":     true,
			"logprobs":        true,
			"priority":        10,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.Thinking == nil || got.Thinking.Type != "enabled" || *got.Thinking.TokenBudget != 2048 {
		t.Fatalf("unexpected thinking: %#v", got.Thinking)
	}
	if got.SafetyMode != "STRICT" {
		t.Fatalf("safetyMode = %q", got.SafetyMode)
	}
	if got.CitationOptions == nil || got.CitationOptions.Mode != "ACCURATE" {
		t.Fatalf("citationOptions = %#v", got.CitationOptions)
	}
	if got.StrictTools == nil || !*got.StrictTools || got.Logprobs == nil || !*got.Logprobs || got.Priority == nil || *got.Priority != 10 {
		t.Fatalf("unexpected flags/priority: %#v", got)
	}

	// Typed structs also work cleanly.
	budget := 512
	got2, err := parseLanguageOptions(ProviderOptions{
		"cohere": {
			"thinking":        &CohereThinkingOptions{Type: "disabled", TokenBudget: &budget},
			"citationOptions": CohereCitationOptions{Mode: "FAST"},
		},
	})
	if err != nil || got2.Thinking.Type != "disabled" || *got2.Thinking.TokenBudget != 512 || got2.CitationOptions.Mode != "FAST" {
		t.Fatalf("typed structs failed: got=%#v err=%v", got2, err)
	}

	invalidCases := []ProviderOptions{
		{"cohere": {"safetyMode": "INVALID"}},
		{"cohere": {"safetyMode": 123}},
		{"cohere": {"citationOptions": "ENABLED"}},
		{"cohere": {"citationOptions": map[string]any{"mode": "BOGUS"}}},
		{"cohere": {"strictTools": "true"}},
		{"cohere": {"logprobs": 1}},
		{"cohere": {"priority": "high"}},
		{"cohere": {"priority": 1.5}},
		{"cohere": {"thinking": map[string]any{"tokenBudget": 1.25}}},
	}
	for i, tc := range invalidCases {
		if _, err := parseLanguageOptions(tc); err == nil {
			t.Fatalf("case %d: expected error for %#v", i, tc)
		}
	}
}

func TestParseEmbeddingOptions(t *testing.T) {
	// Absent content sets HasContent = false.
	got, err := parseEmbeddingOptions(ProviderOptions{
		"cohere": {
			"embeddingType":   "ubinary",
			"inputType":       "image",
			"truncate":        "START",
			"outputDimension": 2048,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.EmbeddingType != "ubinary" || got.InputType != "image" || got.Truncate != "START" || *got.OutputDimension != 2048 || got.HasContent {
		t.Fatalf("unexpected embedding options: %#v", got)
	}

	// 768 is now supported (Embed v5.0).
	got768, err := parseEmbeddingOptions(ProviderOptions{"cohere": {"outputDimension": 768}})
	if err != nil || *got768.OutputDimension != 768 {
		t.Fatalf("outputDimension 768 failed: got=%#v err=%v", got768, err)
	}

	// Empty outer content slice sets HasContent = true.
	gotEmpty, err := parseEmbeddingOptions(ProviderOptions{"cohere": {"content": []any{}}})
	if err != nil || !gotEmpty.HasContent || len(gotEmpty.Content) != 0 {
		t.Fatalf("empty content slice failed: got=%#v err=%v", gotEmpty, err)
	}

	// Mixed nil and map-based content parts.
	gotContent, err := parseEmbeddingOptions(ProviderOptions{
		"cohere": {
			"content": []any{
				nil,
				[]any{
					map[string]any{"type": "text", "text": "caption"},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,AA=="}},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	wantContent := [][]CohereEmbeddingContentPart{
		nil,
		{
			{Type: "text", Text: "caption"},
			{Type: "image_url", ImageURL: "data:image/png;base64,AA=="},
		},
	}
	if !gotContent.HasContent || !reflect.DeepEqual(gotContent.Content, wantContent) {
		t.Fatalf("parsed content = %#v, want %#v", gotContent.Content, wantContent)
	}

	// Typed [][]CohereEmbeddingContentPart.
	gotTyped, err := parseEmbeddingOptions(ProviderOptions{
		"cohere": {"content": wantContent},
	})
	if err != nil || !gotTyped.HasContent || !reflect.DeepEqual(gotTyped.Content, wantContent) {
		t.Fatalf("typed content failed: got=%#v err=%v", gotTyped, err)
	}

	invalidCases := []ProviderOptions{
		{"cohere": {"embeddingType": "float16"}},
		{"cohere": {"inputType": "audio"}},
		{"cohere": {"outputDimension": 384}},
		{"cohere": {"content": "not-a-slice"}},
		{"cohere": {"content": []any{[]any{}}}}, // empty inner slice violates min(1)
		{"cohere": {"content": [][]CohereEmbeddingContentPart{{}}}},
		{"cohere": {"content": []any{[]any{map[string]any{"type": "text"}}}}}, // missing text
		{"cohere": {"content": []any{[]any{map[string]any{"type": "image_url", "image_url": map[string]any{}}}}}},
		{"cohere": {"content": []any{[]any{map[string]any{"type": "video"}}}}},
	}
	for i, tc := range invalidCases {
		if _, err := parseEmbeddingOptions(tc); err == nil {
			t.Fatalf("case %d: expected error for %#v", i, tc)
		}
	}
}

func TestParseRerankingAndTranscriptionOptions(t *testing.T) {
	// Reranking: empty relevantSpans map enables with defaults.
	rrEmpty, err := parseRerankingOptions(ProviderOptions{
		"cohere": {"relevantSpans": map[string]any{}},
	})
	if err != nil || rrEmpty.RelevantSpans == nil || rrEmpty.RelevantSpans.Threshold != nil || rrEmpty.RelevantSpans.MaxSpans != nil {
		t.Fatalf("empty relevantSpans failed: got=%#v err=%v", rrEmpty, err)
	}

	rrFull, err := parseRerankingOptions(ProviderOptions{
		"cohere": {
			"maxTokensPerDoc": 512,
			"priority":        2,
			"relevantSpans":   map[string]any{"threshold": 0.25, "maxSpans": 3},
		},
	})
	if err != nil || *rrFull.MaxTokensPerDoc != 512 || *rrFull.Priority != 2 || *rrFull.RelevantSpans.Threshold != 0.25 || *rrFull.RelevantSpans.MaxSpans != 3 {
		t.Fatalf("full reranking options failed: got=%#v err=%v", rrFull, err)
	}

	// Boundary values 0 and 1 for threshold.
	for _, th := range []float64{0, 1} {
		if _, err := parseRerankingOptions(ProviderOptions{"cohere": {"relevantSpans": map[string]any{"threshold": th}}}); err != nil {
			t.Fatalf("threshold %v should be valid, got %v", th, err)
		}
	}

	invalidRerank := []ProviderOptions{
		{"cohere": {"relevantSpans": "enabled"}},
		{"cohere": {"relevantSpans": map[string]any{"threshold": -0.01}}},
		{"cohere": {"relevantSpans": map[string]any{"threshold": 1.01}}},
		{"cohere": {"relevantSpans": map[string]any{"threshold": math.NaN()}}},
		{"cohere": {"relevantSpans": map[string]any{"maxSpans": 0}}},
		{"cohere": {"relevantSpans": map[string]any{"maxSpans": -2}}},
		{"cohere": {"relevantSpans": map[string]any{"maxSpans": 1.5}}},
	}
	for i, tc := range invalidRerank {
		if _, err := parseRerankingOptions(tc); err == nil {
			t.Fatalf("rerank case %d: expected error for %#v", i, tc)
		}
	}

	// Transcription options.
	tr, err := parseTranscriptionOptions(ProviderOptions{
		"cohere": {
			"language":       "en",
			"temperature":    0.2,
			"transcriptMode": "clean",
		},
	})
	if err != nil || tr.Language != "en" || *tr.Temperature != 0.2 || tr.TranscriptMode != "clean" {
		t.Fatalf("transcription options failed: got=%#v err=%v", tr, err)
	}
	for _, temp := range []float64{0, 1} {
		if _, err := parseTranscriptionOptions(ProviderOptions{"cohere": {"temperature": temp}}); err != nil {
			t.Fatalf("temperature %v should be valid, got %v", temp, err)
		}
	}

	invalidTranscription := []ProviderOptions{
		{"cohere": {"language": 42}},
		{"cohere": {"temperature": -0.1}},
		{"cohere": {"temperature": 1.1}},
		{"cohere": {"temperature": math.NaN()}},
		{"cohere": {"temperature": "0.5"}},
		{"cohere": {"transcriptMode": "raw"}},
	}
	for i, tc := range invalidTranscription {
		if _, err := parseTranscriptionOptions(tc); err == nil {
			t.Fatalf("transcription case %d: expected error for %#v", i, tc)
		}
	}
}

func TestWhitespaceAuthorizationHeadersDoNotClobberAuth(t *testing.T) {
	t.Setenv("COHERE_API_KEY", "")

	// Provider-level whitespace Authorization must not clobber static APIKey.
	f1 := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"id":"1","message":{"role":"assistant","content":[{"type":"text","text":"ok"}]},"finish_reason":"COMPLETE"}`)}}
	p1 := CreateCohere(ProviderSettings{
		APIKey:  "static-key",
		Headers: http.Header{"Authorization": {"   "}},
		Fetch:   f1,
		Retry:   &RetryOptions{MaxRetries: 0},
	})
	if _, err := p1.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{
		Headers: http.Header{"Authorization": {"\t  "}},
	}); err != nil {
		t.Fatalf("p1 DoGenerate failed: %v", err)
	}
	if got := f1.requests[0].Header.Get("Authorization"); got != "Bearer static-key" {
		t.Fatalf("p1 auth header = %q, want Bearer static-key", got)
	}

	// Per-call whitespace Authorization must not clobber APIKeyResolver.
	f2 := &mockFetcher{responses: []*http.Response{jsonResp(200, `{"id":"2","message":{"role":"assistant","content":[{"type":"text","text":"ok"}]},"finish_reason":"COMPLETE"}`)}}
	p2 := CreateCohere(ProviderSettings{
		APIKeyResolver: func(context.Context) (string, error) { return "resolved-key", nil },
		Fetch:          f2,
		Retry:          &RetryOptions{MaxRetries: 0},
	})
	if _, err := p2.LanguageModel(ModelCommandA032025).DoGenerate(t.Context(), GenerateOptions{
		Headers: http.Header{"Authorization": {"   "}},
	}); err != nil {
		t.Fatalf("p2 DoGenerate failed: %v", err)
	}
	if got := f2.requests[0].Header.Get("Authorization"); got != "Bearer resolved-key" {
		t.Fatalf("p2 auth header = %q, want Bearer resolved-key", got)
	}
}

func TestParseImageOptionsAndOverflowProtection(t *testing.T) {
	// parseImageOptions accepts map[string]any, ProviderMetadata, and typed structs.
	for name, md := range map[string]ProviderMetadata{
		"map":              {"cohere": map[string]any{"detail": "high"}},
		"ProviderMetadata": {"cohere": ProviderMetadata{"detail": "low"}},
		"struct":           {"cohere": CohereImagePartProviderOptions{Detail: "auto"}},
		"ptr":              {"cohere": &CohereImagePartProviderOptions{Detail: "high"}},
	} {
		got, err := parseImageOptions(md)
		if err != nil || got.Detail == "" {
			t.Fatalf("%s: got=%#v err=%v", name, got, err)
		}
	}
	if got, err := parseImageOptions(ProviderMetadata{"cohere": (*CohereImagePartProviderOptions)(nil)}); err != nil || got.Detail != "" {
		t.Fatalf("typed nil image options: got=%#v err=%v", got, err)
	}
	if _, err := parseImageOptions(ProviderMetadata{"cohere": "high"}); err == nil {
		t.Fatal("expected error for invalid non-map image provider option")
	}

	// parseEmbeddingContent accepts [][]map[string]any.
	emb, err := parseEmbeddingOptions(ProviderOptions{
		"cohere": {
			"content": [][]map[string]any{
				nil,
				{{"type": "text", "text": "hello"}},
			},
		},
	})
	if err != nil || !emb.HasContent || len(emb.Content) != 2 || emb.Content[0] != nil || emb.Content[1][0].Text != "hello" {
		t.Fatalf("[][]map[string]any content failed: got=%#v err=%v", emb, err)
	}

	// anyInt rejects overflowing uint64 / uint / float64 values.
	for _, bad := range []any{uint64(math.MaxUint64), uint(math.MaxUint), float64(1e30), float64(-1e30), math.NaN(), math.Inf(1)} {
		if _, ok := anyInt(bad); ok {
			t.Fatalf("anyInt(%v) unexpectedly succeeded", bad)
		}
	}
	if _, err := parseLanguageOptions(ProviderOptions{"cohere": {"priority": uint64(math.MaxUint64)}}); err == nil {
		t.Fatal("expected overflow error for uint64 MaxUint64 priority")
	}
}
