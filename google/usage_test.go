package google

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

func TestUsageConvertGoogleUsage(t *testing.T) {
	if got := convertGoogleUsage(nil); got.InputTokens.Total != nil || got.OutputTokens.Total != nil || got.Raw != nil {
		t.Fatalf("convertGoogleUsage(nil) = %+v, want zero Usage", got)
	}

	t.Run("basic counts without tool use", func(t *testing.T) {
		u := convertGoogleUsage(&internal.APIUsageMetadata{
			PromptTokenCount:        10,
			CachedContentTokenCount: 4,
			CandidatesTokenCount:    5,
			ThoughtsTokenCount:      7,
			TotalTokenCount:         22,
		})
		assertIntPtrEqual(t, "Input.Total", u.InputTokens.Total, 10)
		assertIntPtrEqual(t, "Input.NoCache", u.InputTokens.NoCache, 6)
		assertIntPtrEqual(t, "Input.CacheRead", u.InputTokens.CacheRead, 4)
		assertIntPtrEqual(t, "Output.Total", u.OutputTokens.Total, 12)
		assertIntPtrEqual(t, "Output.Text", u.OutputTokens.Text, 5)
		assertIntPtrEqual(t, "Output.Reasoning", u.OutputTokens.Reasoning, 7)
		if u.InputTokens.CacheWrite != nil {
			t.Errorf("CacheWrite = %v, want nil", *u.InputTokens.CacheWrite)
		}
		if len(u.Raw) == 0 || !json.Valid(u.Raw) {
			t.Errorf("Raw fallback should be valid JSON, got %q", u.Raw)
		}
	})

	t.Run("includes toolUsePromptTokenCount in total and noCache", func(t *testing.T) {
		toolUse := 12
		u := convertGoogleUsage(&internal.APIUsageMetadata{
			PromptTokenCount:        100,
			ToolUsePromptTokenCount: &toolUse,
			CachedContentTokenCount: 30,
			CandidatesTokenCount:    20,
			ThoughtsTokenCount:      5,
			TotalTokenCount:         137,
		})
		// input total = 100 + 12 = 112; noCache = 112 - 30 = 82.
		assertIntPtrEqual(t, "Input.Total", u.InputTokens.Total, 112)
		assertIntPtrEqual(t, "Input.NoCache", u.InputTokens.NoCache, 82)
		assertIntPtrEqual(t, "Input.CacheRead", u.InputTokens.CacheRead, 30)
		assertIntPtrEqual(t, "Output.Total", u.OutputTokens.Total, 25)
	})
}

func TestUsageRawPreservation(t *testing.T) {
	rawUsage := json.RawMessage(`{"promptTokenCount":40,"toolUsePromptTokenCount":7,"cachedContentTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3,"totalTokenCount":65,"serviceTier":"priority","initialPromptTokenCount":38,"cacheTokensDetails":[{"modality":"TEXT","tokenCount":8}],"toolUsePromptTokensDetails":[{"modality":"TEXT","tokenCount":7}],"unknownFutureField":{"nested":[1,2,3]}}`)

	t.Run("explicit raw bytes are preserved verbatim", func(t *testing.T) {
		toolUse := 7
		meta := &internal.APIUsageMetadata{
			PromptTokenCount:        40,
			ToolUsePromptTokenCount: &toolUse,
			CachedContentTokenCount: 10,
			CandidatesTokenCount:    5,
			ThoughtsTokenCount:      3,
		}
		u := convertGoogleUsageWithRaw(meta, rawUsage)
		if string(u.Raw) != string(rawUsage) {
			t.Errorf("Usage.Raw = %s, want verbatim %s", u.Raw, rawUsage)
		}
		assertIntPtrEqual(t, "Input.Total", u.InputTokens.Total, 47)
		assertIntPtrEqual(t, "Input.NoCache", u.InputTokens.NoCache, 37)

		// Ensure returned Raw is a copy, not an alias of the input slice.
		u.Raw[0] = 'X'
		if rawUsage[0] != '{' {
			t.Error("mutating Usage.Raw mutated caller's raw bytes")
		}
	})

	t.Run("nil metadata returns empty usage even with raw bytes", func(t *testing.T) {
		u := convertGoogleUsageWithRaw(nil, rawUsage)
		if u.InputTokens.Total != nil || u.Raw != nil {
			t.Errorf("convertGoogleUsageWithRaw(nil, raw) = %+v, want zero Usage", u)
		}
	})

	t.Run("json unmarshal of response captures raw usage automatically", func(t *testing.T) {
		body := []byte(`{
		  "responseId": "resp-1",
		  "candidates": [{"index": 0, "finishReason": "STOP", "content": {"role": "model", "parts": [{"text": "hi"}]}}],
		  "usageMetadata": {"promptTokenCount":40,"toolUsePromptTokenCount":7,"cachedContentTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":3,"serviceTier":"flex","cacheTokensDetails":[{"modality":"TEXT","tokenCount":9}],"toolUsePromptTokensDetails":[{"modality":"TEXT","tokenCount":7}],"initialPromptTokenCount":38,"brandNewField":"kept"}
		}`)
		var resp internal.APIGenerateContentResponse
		if err := json.Unmarshal(body, &resp); err != nil {
			t.Fatalf("Unmarshal: %v", err)
		}
		if resp.UsageMetadata == nil {
			t.Fatal("UsageMetadata is nil")
		}
		if resp.UsageMetadata.ToolUsePromptTokenCount == nil || *resp.UsageMetadata.ToolUsePromptTokenCount != 7 {
			t.Errorf("ToolUsePromptTokenCount = %v, want 7", resp.UsageMetadata.ToolUsePromptTokenCount)
		}
		if resp.UsageMetadata.ServiceTier != "flex" {
			t.Errorf("ServiceTier = %q, want flex", resp.UsageMetadata.ServiceTier)
		}

		u := convertGoogleUsage(resp.UsageMetadata)
		assertIntPtrEqual(t, "Input.Total", u.InputTokens.Total, 47)
		assertIntPtrEqual(t, "Input.NoCache", u.InputTokens.NoCache, 37)
		var rawMap map[string]any
		if err := json.Unmarshal(u.Raw, &rawMap); err != nil {
			t.Fatalf("Usage.Raw is not valid JSON: %v", err)
		}
		if rawMap["brandNewField"] != "kept" {
			t.Errorf("unknown field brandNewField missing from Usage.Raw: %s", u.Raw)
		}
		if rawMap["serviceTier"] != "flex" {
			t.Errorf("serviceTier missing from Usage.Raw: %s", u.Raw)
		}
		if rawMap["cacheTokensDetails"] == nil || rawMap["toolUsePromptTokensDetails"] == nil {
			t.Errorf("cacheTokensDetails or toolUsePromptTokensDetails missing from Usage.Raw: %s", u.Raw)
		}
		if rawMap["toolUsePromptTokenCount"] != float64(7) || rawMap["initialPromptTokenCount"] != float64(38) {
			t.Errorf("toolUsePromptTokenCount or initialPromptTokenCount missing from Usage.Raw: %s", u.Raw)
		}
	})

	t.Run("marshalling APIUsageMetadata never emits Raw field", func(t *testing.T) {
		meta := &internal.APIUsageMetadata{PromptTokenCount: 3, Raw: json.RawMessage(`{"x":1}`)}
		b, err := json.Marshal(meta)
		if err != nil {
			t.Fatalf("Marshal: %v", err)
		}
		if strings.Contains(string(b), `"Raw"`) || strings.Contains(string(b), `"raw"`) {
			t.Errorf("marshalled APIUsageMetadata leaked Raw field: %s", b)
		}
	})
}

func TestUsageAddGoogleUsageMetadata(t *testing.T) {
	t.Run("nil handling matches b ?? a", func(t *testing.T) {
		b := &internal.APIUsageMetadata{PromptTokenCount: 5}
		if got := addGoogleUsageMetadata(nil, nil); got != nil {
			t.Errorf("add(nil, nil) = %+v, want nil", got)
		}
		if got := addGoogleUsageMetadata(nil, b); got != b {
			t.Errorf("add(nil, b) did not return b")
		}
		if got := addGoogleUsageMetadata(b, nil); got != b {
			t.Errorf("add(b, nil) did not return b")
		}
	})

	t.Run("sums counts, merges modalities, and takes later non-numeric fields", func(t *testing.T) {
		toolA := 4
		toolB := 6
		a := &internal.APIUsageMetadata{
			PromptTokenCount:        50,
			CachedContentTokenCount: 10,
			CandidatesTokenCount:    20,
			ThoughtsTokenCount:      5,
			TotalTokenCount:         75,
			ToolUsePromptTokenCount: &toolA,
			TrafficType:             "ON_DEMAND",
			ServiceTier:             "standard",
			PromptTokensDetails: []internal.APIModalityTokenCount{
				{Modality: "TEXT", TokenCount: 40},
				{Modality: "AUDIO", TokenCount: 10},
			},
			CacheTokensDetails: []internal.APIModalityTokenCount{{Modality: "TEXT", TokenCount: 10}},
		}
		b := &internal.APIUsageMetadata{
			PromptTokenCount:        80,
			CachedContentTokenCount: 15,
			CandidatesTokenCount:    30,
			ThoughtsTokenCount:      7,
			TotalTokenCount:         117,
			ToolUsePromptTokenCount: &toolB,
			ServiceTier:             "priority",
			PromptTokensDetails: []internal.APIModalityTokenCount{
				{Modality: "TEXT", TokenCount: 60},
				{Modality: "IMAGE", TokenCount: 12},
			},
			CandidatesTokensDetails: []internal.APIModalityTokenCount{{Modality: "TEXT", TokenCount: 30}},
		}

		sum := addGoogleUsageMetadata(a, b)
		if sum == nil {
			t.Fatal("sum is nil")
		}
		if sum.PromptTokenCount != 130 || sum.CachedContentTokenCount != 25 || sum.CandidatesTokenCount != 50 ||
			sum.ThoughtsTokenCount != 12 || sum.TotalTokenCount != 192 {
			t.Errorf("unexpected summed counts: %+v", sum)
		}
		assertIntPtrEqual(t, "ToolUsePromptTokenCount", sum.ToolUsePromptTokenCount, 10)
		if sum.ServiceTier != "priority" || sum.TrafficType != "ON_DEMAND" {
			t.Errorf("non-numeric fields: ServiceTier=%q TrafficType=%q", sum.ServiceTier, sum.TrafficType)
		}

		wantDetails := []internal.APIModalityTokenCount{
			{Modality: "TEXT", TokenCount: 100},
			{Modality: "AUDIO", TokenCount: 10},
			{Modality: "IMAGE", TokenCount: 12},
		}
		assertModalityDetailsEqual(t, sum.PromptTokensDetails, wantDetails)
		assertModalityDetailsEqual(t, sum.CacheTokensDetails, []internal.APIModalityTokenCount{{Modality: "TEXT", TokenCount: 10}})
		assertModalityDetailsEqual(t, sum.CandidatesTokensDetails, []internal.APIModalityTokenCount{{Modality: "TEXT", TokenCount: 30}})

		// convertGoogleUsage on summed result reflects sums and does not return b's stale Raw.
		u := convertGoogleUsage(sum)
		assertIntPtrEqual(t, "Input.Total", u.InputTokens.Total, 140) // 130 prompt + 10 toolUse
		assertIntPtrEqual(t, "Input.NoCache", u.InputTokens.NoCache, 115)
		if strings.Contains(string(u.Raw), `"promptTokenCount":80`) {
			t.Errorf("summed Usage.Raw contains un-summed promptTokenCount from b: %s", u.Raw)
		}

		// Both ToolUsePromptTokenCount nil -> nil.
		noTool := addGoogleUsageMetadata(&internal.APIUsageMetadata{}, &internal.APIUsageMetadata{})
		if noTool.ToolUsePromptTokenCount != nil {
			t.Errorf("expected nil ToolUsePromptTokenCount when both nil, got %d", *noTool.ToolUsePromptTokenCount)
		}
	})
}

func TestFinishReasonContinuation(t *testing.T) {
	for _, hasToolCalls := range []bool{false, true} {
		fr := mapGoogleFinishReason("CONTINUATION", hasToolCalls)
		if fr.Unified != "length" || fr.Raw != "CONTINUATION" {
			t.Errorf("mapGoogleFinishReason(CONTINUATION, %v) = %+v, want Unified=length Raw=CONTINUATION", hasToolCalls, fr)
		}
	}
	fr := mapGoogleFinishReason("MAX_TOKENS", false)
	if fr.Unified != "length" {
		t.Errorf("MAX_TOKENS unified = %q, want length", fr.Unified)
	}
}

func TestGoogleOptionsCacheControlContinuationAndFileParts(t *testing.T) {
	opts := googleOptionsFromProviderOptions(ProviderOptions{
		"google": map[string]any{
			"cacheControl":      map[string]any{"mode": "OFF"},
			"continuationToken": "tok-123",
			"serviceTier":       "flex",
		},
	}, false)
	if opts.CacheControl == nil || opts.CacheControl.Mode != "OFF" {
		t.Errorf("CacheControl = %+v, want Mode=OFF", opts.CacheControl)
	}
	if opts.ContinuationToken != "tok-123" {
		t.Errorf("ContinuationToken = %q, want tok-123", opts.ContinuationToken)
	}
	if opts.ServiceTier != "flex" {
		t.Errorf("ServiceTier = %q, want flex", opts.ServiceTier)
	}

	t.Run("ParseFilePartOptions merges namespaces and clones maps", func(t *testing.T) {
		po := ProviderOptions{
			"googleVertex": map[string]any{
				"mediaProcessing": "STATIC",
				"audioMetadata":   map[string]any{"startOffset": "1s"},
			},
			"google": map[string]any{
				"mediaResolution": map[string]any{"level": "MEDIA_RESOLUTION_LOW"},
				"mediaProcessing": "AGENTIC",
				"videoMetadata":   VideoMetadata{"startOffset": "3.5s", "endOffset": "10s", "fps": 2.0, "contentLayers": []string{"FRAMES"}},
				"imageMetadata":   map[string]any{"referenceType": "BASE_IMAGE"},
			},
		}
		fpo := ParseFilePartOptions(po)
		if fpo == nil {
			t.Fatal("ParseFilePartOptions returned nil")
		}
		if fpo.MediaResolution["level"] != "MEDIA_RESOLUTION_LOW" {
			t.Errorf("MediaResolution = %v", fpo.MediaResolution)
		}
		if fpo.MediaProcessing != "AGENTIC" {
			t.Errorf("MediaProcessing = %q, want AGENTIC (google overrides googleVertex)", fpo.MediaProcessing)
		}
		if fpo.AudioMetadata["startOffset"] != "1s" {
			t.Errorf("expected audioMetadata fallback from googleVertex, got %v", fpo.AudioMetadata)
		}
		if fpo.VideoMetadata["fps"] != 2.0 {
			t.Errorf("VideoMetadata = %v", fpo.VideoMetadata)
		}
		fpo.VideoMetadata["fps"] = 24.0
		if po["google"]["videoMetadata"].(map[string]any)["fps"] != 2.0 {
			t.Error("ParseFilePartOptions aliased caller's videoMetadata map")
		}

		if got := ParseFilePartOptions(ProviderOptions{"google": map[string]any{"thoughtSignature": "abc"}}); got != nil {
			t.Errorf("ParseFilePartOptions with unrelated keys = %+v, want nil", got)
		}
		if got := ParseFilePartOptions(nil); got != nil {
			t.Errorf("ParseFilePartOptions(nil) = %+v, want nil", got)
		}
	})
}

func TestAPIWireTypesParity(t *testing.T) {
	t.Run("APIURLContextMetadata and public conversion", func(t *testing.T) {
		body := `{"urlMetadata":[{"retrievedUrl":"https://example.com/a","urlRetrievalStatus":"URL_RETRIEVAL_STATUS_SUCCESS"},{"retrievedUrl":"https://example.com/b"}]}`
		var um internal.APIURLContextMetadata
		if err := json.Unmarshal([]byte(body), &um); err != nil {
			t.Fatalf("Unmarshal: %v", err)
		}
		if len(um.URLMetadata) != 2 {
			t.Fatalf("URLMetadata len = %d, want 2", len(um.URLMetadata))
		}
		if um.URLMetadata[0].RetrievedURL != "https://example.com/a" || um.URLMetadata[0].URLRetrievalStatus != "URL_RETRIEVAL_STATUS_SUCCESS" {
			t.Errorf("entry 0 = %+v", um.URLMetadata[0])
		}

		pub := urlContextMetadataToPublic(&um)
		entries, ok := pub["urlMetadata"].([]map[string]any)
		if !ok || len(entries) != 2 {
			t.Fatalf("public urlMetadata = %#v, want []map[string]any of len 2", pub["urlMetadata"])
		}
		if entries[0]["retrievedUrl"] != "https://example.com/a" || entries[0]["urlRetrievalStatus"] != "URL_RETRIEVAL_STATUS_SUCCESS" {
			t.Errorf("public entry 0 = %+v", entries[0])
		}
		if entries[1]["retrievedUrl"] != "https://example.com/b" {
			t.Errorf("public entry 1 = %+v", entries[1])
		}
		if _, exists := entries[1]["urlRetrievalStatus"]; exists {
			t.Errorf("urlRetrievalStatus should be omitted when empty: %+v", entries[1])
		}
		if got := urlContextMetadataToPublic(nil); got != nil {
			t.Errorf("urlContextMetadataToPublic(nil) = %v, want nil", got)
		}
	})

	t.Run("request and response wire round trips", func(t *testing.T) {
		req := internal.APIGenerateContentRequest{
			Contents:          []internal.APIContent{{Role: "user", Parts: []internal.APIPart{{Text: "hi"}}}},
			CacheControl:      map[string]any{"mode": "OFF"},
			ContinuationToken: "cont-tok",
		}
		b, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		var reqMap map[string]any
		_ = json.Unmarshal(b, &reqMap)
		if reqMap["continuationToken"] != "cont-tok" || reqMap["cacheControl"].(map[string]any)["mode"] != "OFF" {
			t.Errorf("request JSON missing cacheControl/continuationToken: %s", b)
		}

		part := internal.APIPart{
			Text:            "part",
			VideoMetadata:   map[string]any{"startOffset": "1s"},
			MediaResolution: map[string]any{"level": "MEDIA_RESOLUTION_HIGH"},
			MediaProcessing: "AUTO",
			DocumentMetadata: map[string]any{
				"startPage": 1,
			},
			SpreadsheetMetadata: map[string]any{"sheetIndex": 1},
			AudioMetadata:       map[string]any{"endOffset": "5s"},
			ImageMetadata:       map[string]any{"referenceType": "MASK"},
			SpeechMetadata:      map[string]any{"speaker": "Kore", "style": "cheerful"},
		}
		pb, _ := json.Marshal(part)
		for _, key := range []string{"videoMetadata", "mediaResolution", "mediaProcessing", "documentMetadata", "spreadsheetMetadata", "audioMetadata", "imageMetadata", "speechMetadata"} {
			if !strings.Contains(string(pb), `"`+key+`"`) {
				t.Errorf("APIPart JSON missing %q: %s", key, pb)
			}
		}

		respJSON := `{
		  "candidates": [{"index":0,"finishReason":"CONTINUATION","continuationToken":"cand-tok","finishMessage":"checkpoint"}],
		  "promptFeedback": {"blockReason":"SAFETY","blockReasonMessage":"blocked by policy"},
		  "error": {"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo"}]}
		}`
		var resp internal.APIGenerateContentResponse
		if err := json.Unmarshal([]byte(respJSON), &resp); err != nil {
			t.Fatalf("Unmarshal response: %v", err)
		}
		if resp.Error == nil || resp.Error.Message != "rate limited" || resp.Error.Status != "RESOURCE_EXHAUSTED" || resp.Error.Code != float64(429) || len(resp.Error.Details) != 1 {
			t.Errorf("Error = %+v", resp.Error)
		}
		if resp.PromptFeedback == nil || resp.PromptFeedback.BlockReasonMessage != "blocked by policy" {
			t.Errorf("PromptFeedback = %+v", resp.PromptFeedback)
		}
		if len(resp.Candidates) != 1 || resp.Candidates[0].ContinuationToken != "cand-tok" || resp.Candidates[0].FinishMessage != "checkpoint" {
			t.Errorf("candidate continuation/finishMessage not decoded: %+v", resp.Candidates)
		}
	})
}

func assertIntPtrEqual(t *testing.T, label string, got *int, want int) {
	t.Helper()
	if got == nil {
		t.Errorf("%s = nil, want %d", label, want)
		return
	}
	if *got != want {
		t.Errorf("%s = %d, want %d", label, *got, want)
	}
}

func assertModalityDetailsEqual(t *testing.T, got, want []internal.APIModalityTokenCount) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("details len = %d (%v), want %d (%v)", len(got), got, len(want), want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("details[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}
