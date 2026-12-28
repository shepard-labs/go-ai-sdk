package anthropic

import (
	"encoding/json"
	"errors"
	"math"
	"testing"
)

// Pinned upstream authority (published package contents, inspected 2026-08-30):
// @ai-sdk/anthropic@3.0.115 package/src/convert-anthropic-messages-usage.ts:54-113 and
// package/src/anthropic-messages-language-model.ts:2399-2407,2486-2510,2542-2545;
// @ai-sdk/anthropic@4.0.46 package/src/convert-anthropic-usage.ts:54-113 (same formulas).
// Vercel ai repo commit 69428b1f8b037e4d118fb4853428d5c4e620493c contains the inspected 4.0.46 source.
// Equations: input.total = executor input + cache_creation + cache_read;
// output.total = executor output; output.text = output.total - thinking_tokens;
// aggregate total = input.total + output.total. With non-empty iterations and no
// fallback_message, executor input/output are sums of compaction/message only;
// fallback_message or no executor iterations uses top-level input/output. Cache is
// added once from the top level, never summed from iterations. Streaming assigns
// message_start input/cache, then message_delta replaces every present usage field
// (including repeated, zero, or decreased values); absent fields preserve prior raw values.
func TestUsageUsageEquationsAndRawFields(t *testing.T) {
	thinking := uint64(4)
	raw := json.RawMessage(`{"input_tokens":99,"unknown":{"kept":true}}`)
	usage, err := usageFromAPIUsage(apiResponseUsage{
		InputTokens: 99, OutputTokens: 99, CacheCreationInputTokens: 3, CacheReadInputTokens: 2,
		ServiceTier: "standard", InferenceGeo: "us", CacheCreation: &CacheCreationUsage{Ephemeral5mInputTokens: 3},
		ServerToolUse: &ServerToolUsage{WebSearchRequests: 1}, OutputTokensDetails: &OutputTokensDetails{ThinkingTokens: &thinking},
		Iterations: []apiUsageIteration{{Type: "compaction", InputTokens: 10, OutputTokens: 2}, {Type: "advisor_message", InputTokens: 100, OutputTokens: 100}, {Type: "message", InputTokens: 7, OutputTokens: 8}}, Raw: raw,
	})
	if err != nil {
		t.Fatal(err)
	}
	if usage.InputTokens.Total != 22 || usage.OutputTokens.Total != 10 || usage.OutputTokens.Reasoning != 4 || usage.OutputTokens.Text != 6 || usage.TotalTokens != 32 || string(usage.Raw) != string(raw) {
		t.Fatalf("usage = %#v raw=%s", usage, usage.Raw)
	}
}

func TestUsageUsageIterationsFallbackAndCacheAreAdditive(t *testing.T) {
	for _, tc := range []struct {
		name                       string
		iterations                 []apiUsageIteration
		wantInput, wantOutput, all int
	}{
		{
			name: "no executor iterations uses top level",
			iterations: []apiUsageIteration{
				{Type: "advisor_message", InputTokens: 100, OutputTokens: 100},
			},
			wantInput: 15, wantOutput: 9, all: 24,
		},
		{
			name: "fallback uses top level instead of executor iterations",
			iterations: []apiUsageIteration{
				{Type: "compaction", InputTokens: 100, OutputTokens: 100},
				{Type: "fallback_message", InputTokens: 1, OutputTokens: 1},
			},
			wantInput: 15, wantOutput: 9, all: 24,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			usage, err := usageFromAPIUsage(apiResponseUsage{
				InputTokens: 10, OutputTokens: 9, CacheCreationInputTokens: 2, CacheReadInputTokens: 3, Iterations: tc.iterations,
			})
			if err != nil {
				t.Fatal(err)
			}
			if usage.InputTokens.Total != tc.wantInput || usage.InputTokens.CacheWrite != 2 || usage.InputTokens.CacheRead != 3 || usage.OutputTokens.Total != tc.wantOutput || usage.TotalTokens != tc.all {
				t.Fatalf("usage = %#v", usage)
			}
		})
	}
}

func TestUsageStreamPresentFieldsReplaceAndAbsentPreserve(t *testing.T) {
	sse := event("message_start", `{"message":{"id":"m","model":"c","usage":{"input_tokens":9,"cache_read_input_tokens":5,"service_tier":"standard","inference_geo":"us","cache_creation":{"ephemeral_5m_input_tokens":2},"server_tool_use":{"web_search_requests":1},"raw_start":"kept"}}}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":3,"output_tokens":7,"cache_read_input_tokens":0,"output_tokens_details":{"thinking_tokens":2},"raw_delta":"kept"}}`) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	finish := parts[len(parts)-1].(StreamFinish)
	if finish.Usage.InputTokens.Total != 3 || finish.Usage.InputTokens.CacheRead != 0 || finish.Usage.OutputTokens.Text != 5 || finish.Usage.OutputTokens.Reasoning != 2 {
		t.Fatalf("usage = %#v", finish.Usage)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(finish.Usage.Raw, &raw); err != nil {
		t.Fatal(err)
	}
	if raw["service_tier"] == nil || raw["inference_geo"] == nil || raw["cache_creation"] == nil || raw["server_tool_use"] == nil || raw["raw_start"] == nil || raw["raw_delta"] == nil {
		t.Fatalf("raw = %s", finish.Usage.Raw)
	}
	const wantRaw = `{"cache_creation":{"ephemeral_5m_input_tokens":2},"cache_read_input_tokens":0,"inference_geo":"us","input_tokens":3,"output_tokens":7,"output_tokens_details":{"thinking_tokens":2},"raw_delta":"kept","raw_start":"kept","server_tool_use":{"web_search_requests":1},"service_tier":"standard"}`
	if string(finish.Usage.Raw) != wantRaw {
		t.Fatalf("raw = %s", finish.Usage.Raw)
	}
}

func TestUsageDuplicateStartsProduceOneFinishOrOneError(t *testing.T) {
	start := `{"message":{"id":"m","model":"c","usage":{"input_tokens":1}}}`
	parts := parseStream(t, event("message_start", start)+event("message_start", start)+event("message_stop", `{}`))
	if len(parts) != 3 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[2].(StreamFinish); !ok {
		t.Fatalf("parts = %#v", parts)
	}

	parts = parseStream(t, event("message_start", start)+event("message_start", `{"message":{"id":"other","model":"c","usage":{"input_tokens":1}}}`))
	if len(parts) != 3 {
		t.Fatalf("parts = %#v", parts)
	}
	if _, ok := parts[2].(StreamError); !ok {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestUsageUsageOverflowTypedAndTerminal(t *testing.T) {
	_, err := usageFromAPIUsage(apiResponseUsage{InputTokens: math.MaxUint64, CacheReadInputTokens: 1})
	var conversion *UsageConversionError
	if !errors.As(err, &conversion) {
		t.Fatalf("error = %v", err)
	}
	sse := event("message_start", `{"message":{"id":"m","model":"c","usage":{"input_tokens":18446744073709551615}}}`) +
		event("message_delta", `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	if len(parts) != 3 {
		t.Fatalf("parts = %#v", parts)
	}
	streamErr, ok := parts[2].(StreamError)
	if !ok || !errors.As(streamErr.Err, &conversion) {
		t.Fatalf("parts = %#v", parts)
	}
}

func TestUsageLegacyUsageAPICompatibility(t *testing.T) {
	var _ int = ResponseUsage{}.InputTokens
	usage := UsageFromResponseUsage(ResponseUsage{
		InputTokens: 3, OutputTokens: 2,
		ServerToolUse: &UsageIteration{}, Executor: &ExecutorIteration{}, Advisor: &AdvisorIteration{},
	})
	if usage.TotalTokens != 5 {
		t.Fatalf("usage = %#v", usage)
	}
}

func TestUsageNegativeTextEquation(t *testing.T) {
	thinking := uint64(7)
	usage, err := usageFromAPIUsage(apiResponseUsage{OutputTokens: 3, OutputTokensDetails: &OutputTokensDetails{ThinkingTokens: &thinking}})
	if err != nil {
		t.Fatal(err)
	}
	if usage.OutputTokens.Text != -4 {
		t.Fatalf("text = %d", usage.OutputTokens.Text)
	}
}

func TestUsageNonStreamRawExactAndDeepCopied(t *testing.T) {
	raw := []byte("{ \"output_tokens\" : 2, \"input_tokens\":1, \"unknown\": true }")
	var api apiUsage
	if err := json.Unmarshal(raw, &api); err != nil {
		t.Fatal(err)
	}
	usage, err := convertAPIUsage(api)
	if err != nil {
		t.Fatal(err)
	}
	if string(usage.Raw) != string(raw) {
		t.Fatalf("raw = %q", usage.Raw)
	}
	raw[0] = '['
	api.rawBytes[1] = 'X'
	if string(usage.Raw) != "{ \"output_tokens\" : 2, \"input_tokens\":1, \"unknown\": true }" {
		t.Fatalf("mutated raw = %q", usage.Raw)
	}
}

func TestUsageIterationCacheFieldsAndCreationSplit(t *testing.T) {
	raw := json.RawMessage(`{"input_tokens":10,"output_tokens":4}`)
	usage, err := usageFromAPIUsage(apiResponseUsage{
		InputTokens: 10, OutputTokens: 4, CacheCreationInputTokens: 2, CacheReadInputTokens: 1,
		Iterations: []apiUsageIteration{
			{Type: "compaction", Model: "claude-compact", InputTokens: 5, OutputTokens: 2, CacheCreationInputTokens: 12, CacheReadInputTokens: 34, CacheCreation: json.RawMessage(`{"ephemeral_5m_input_tokens":12}`)},
			{Type: "compaction", InputTokens: 5, OutputTokens: 2, CacheCreation: json.RawMessage(`{"ephemeral_1h_input_tokens":8}`)},
			{Type: "compaction", InputTokens: 5, OutputTokens: 2, CacheCreationInputTokens: 7, CacheCreation: json.RawMessage(`{"ephemeral_5m_input_tokens":6,"ephemeral_1h_input_tokens":8}`)},
			{Type: "message", InputTokens: 1, OutputTokens: 1, CacheCreationInputTokens: 0, CacheReadInputTokens: 0, CacheCreation: json.RawMessage(`{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0}`)},
			{Type: "message", InputTokens: 1, OutputTokens: 1, CacheCreation: json.RawMessage(`{}`)},
			{Type: "message", InputTokens: 1, OutputTokens: 1},
		},
		Raw: raw,
	})
	if err != nil {
		t.Fatal(err)
	}
	if usage.InputTokens.CacheWrite != 2 || usage.InputTokens.CacheRead != 1 || string(usage.Raw) != string(raw) {
		t.Fatalf("top-level usage changed = %#v raw=%s", usage, usage.Raw)
	}
	want := []UsageIteration{
		{Type: "compaction", Model: "claude-compact", InputTokens: 5, OutputTokens: 2, CacheCreationInputTokens: 12, CacheReadInputTokens: 34, CacheCreation: &CacheCreationUsage{Ephemeral5mInputTokens: 12}},
		{Type: "compaction", InputTokens: 5, OutputTokens: 2, CacheCreation: &CacheCreationUsage{Ephemeral1hInputTokens: 8}},
		{Type: "compaction", InputTokens: 5, OutputTokens: 2, CacheCreationInputTokens: 7, CacheCreation: &CacheCreationUsage{Ephemeral5mInputTokens: 6, Ephemeral1hInputTokens: 8}},
		{Type: "message", InputTokens: 1, OutputTokens: 1},
		{Type: "message", InputTokens: 1, OutputTokens: 1},
		{Type: "message", InputTokens: 1, OutputTokens: 1},
	}
	if len(usage.Iterations) != len(want) {
		t.Fatalf("iterations = %#v", usage.Iterations)
	}
	for i, got := range usage.Iterations {
		w := want[i]
		if got.Type != w.Type || got.Model != w.Model || got.InputTokens != w.InputTokens || got.OutputTokens != w.OutputTokens || got.CacheCreationInputTokens != w.CacheCreationInputTokens || got.CacheReadInputTokens != w.CacheReadInputTokens {
			t.Fatalf("iterations[%d] = %#v, want %#v", i, got, w)
		}
		if (got.CacheCreation == nil) != (w.CacheCreation == nil) {
			t.Fatalf("iterations[%d] cache creation = %#v, want %#v", i, got.CacheCreation, w.CacheCreation)
		}
		if got.CacheCreation != nil && *got.CacheCreation != *w.CacheCreation {
			t.Fatalf("iterations[%d] cache creation = %#v, want %#v", i, got.CacheCreation, w.CacheCreation)
		}
	}
}

func TestUsageIterationCacheJSONUnmarshalAndRawUnchanged(t *testing.T) {
	raw := json.RawMessage(`{ "input_tokens": 10, "output_tokens": 4, "cache_creation_input_tokens": 2, "iterations": [ { "type": "compaction", "input_tokens": 3, "output_tokens": 1, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 7, "cache_creation": { "ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 1 } }, { "type": "message", "input_tokens": 2, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_creation": { "ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0 } } ] }`)
	var api apiUsage
	if err := json.Unmarshal(raw, &api); err != nil {
		t.Fatal(err)
	}
	usage, err := convertAPIUsage(api)
	if err != nil {
		t.Fatal(err)
	}
	if string(usage.Raw) != string(raw) {
		t.Fatalf("raw = %q, want %q", usage.Raw, raw)
	}
	if len(usage.Iterations) != 2 {
		t.Fatalf("iterations = %#v", usage.Iterations)
	}
	first := usage.Iterations[0]
	if first.CacheCreationInputTokens != 5 || first.CacheReadInputTokens != 7 || first.CacheCreation == nil || first.CacheCreation.Ephemeral5mInputTokens != 4 || first.CacheCreation.Ephemeral1hInputTokens != 1 {
		t.Fatalf("first iteration = %#v", first)
	}
	second := usage.Iterations[1]
	if second.CacheCreationInputTokens != 0 || second.CacheReadInputTokens != 0 || second.CacheCreation != nil {
		t.Fatalf("second iteration = %#v", second)
	}
}

func TestUsageIterationCacheOverflowUsesConversionError(t *testing.T) {
	for _, tc := range []struct {
		field     string
		iteration apiUsageIteration
	}{
		{field: "iterations.cache_creation_input_tokens", iteration: apiUsageIteration{CacheCreationInputTokens: math.MaxUint64}},
		{field: "iterations.cache_read_input_tokens", iteration: apiUsageIteration{CacheReadInputTokens: math.MaxUint64}},
	} {
		_, err := usageFromAPIUsage(apiResponseUsage{Iterations: []apiUsageIteration{tc.iteration}})
		var conversion *UsageConversionError
		if !errors.As(err, &conversion) || conversion.Field != tc.field {
			t.Fatalf("error = %v, want field %s", err, tc.field)
		}
	}
}

func TestUsageIterationCacheCreationTolerantValues(t *testing.T) {
	for _, tc := range []struct {
		name    string
		raw     string
		wantNil bool
		want    CacheCreationUsage
	}{
		{name: "string", raw: `"bad"`, wantNil: true},
		{name: "array", raw: `[1]`, wantNil: true},
		{name: "number", raw: `123`, wantNil: true},
		{name: "bool", raw: `true`, wantNil: true},
		{name: "null", raw: `null`, wantNil: true},
		{name: "negative 5m", raw: `{"ephemeral_5m_input_tokens":-1}`, wantNil: true},
		{name: "negative 1h", raw: `{"ephemeral_5m_input_tokens":2,"ephemeral_1h_input_tokens":-3}`, wantNil: true},
		{name: "float 5m", raw: `{"ephemeral_5m_input_tokens":1.5}`, wantNil: true},
		{name: "float 1h", raw: `{"ephemeral_1h_input_tokens":1.5}`, wantNil: true},
		{name: "string token", raw: `{"ephemeral_5m_input_tokens":"4"}`, wantNil: true},
		{name: "bool token", raw: `{"ephemeral_5m_input_tokens":true}`, wantNil: true},
		{name: "object token", raw: `{"ephemeral_5m_input_tokens":{}}`, wantNil: true},
		{name: "array token", raw: `{"ephemeral_5m_input_tokens":[]}`, wantNil: true},
		{name: "unsafe integer", raw: `{"ephemeral_5m_input_tokens":9007199254740993}`, wantNil: true},
		{name: "both zero", raw: `{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0}`, wantNil: true},
		{name: "empty object", raw: `{}`, wantNil: true},
		{name: "5m only", raw: `{"ephemeral_5m_input_tokens":3}`, want: CacheCreationUsage{Ephemeral5mInputTokens: 3}},
		{name: "1h with zero 5m", raw: `{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":7}`, want: CacheCreationUsage{Ephemeral1hInputTokens: 7}},
		{name: "null 5m with 1h", raw: `{"ephemeral_5m_input_tokens":null,"ephemeral_1h_input_tokens":4}`, want: CacheCreationUsage{Ephemeral1hInputTokens: 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := `{"input_tokens":10,"output_tokens":4,"iterations":[{"type":"message","model":"claude-x","input_tokens":10,"output_tokens":4,"cache_creation":` + tc.raw + `}]}`
			var api apiUsage
			if err := json.Unmarshal([]byte(raw), &api); err != nil {
				t.Fatalf("json.Unmarshal failed for cache_creation %s: %v", tc.raw, err)
			}
			usage, err := convertAPIUsage(api)
			if err != nil {
				t.Fatalf("convertAPIUsage failed for cache_creation %s: %v", tc.raw, err)
			}
			if len(usage.Iterations) != 1 {
				t.Fatalf("iterations = %#v", usage.Iterations)
			}
			got := usage.Iterations[0]
			if got.Type != "message" || got.Model != "claude-x" {
				t.Fatalf("Type/Model = %q/%q", got.Type, got.Model)
			}
			if tc.wantNil {
				if got.CacheCreation != nil {
					t.Fatalf("CacheCreation = %#v, want nil", got.CacheCreation)
				}
				return
			}
			if got.CacheCreation == nil || *got.CacheCreation != tc.want {
				t.Fatalf("CacheCreation = %#v, want %#v", got.CacheCreation, tc.want)
			}
		})
	}
}

func TestUsageStreamMessageDeltaIterationsCacheFields(t *testing.T) {
	startJSON := `{"message":{"id":"m","model":"c","usage":{"input_tokens":9,"iterations":[{"type":"message","input_tokens":9,"output_tokens":1}]}}}`
	deltaJSON := `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":8,"cache_creation_input_tokens":5,"iterations":[{"type":"message","model":"claude-sonnet-4-5","input_tokens":4,"output_tokens":3,"cache_creation_input_tokens":5,"cache_read_input_tokens":2,"cache_creation":{"ephemeral_5m_input_tokens":3,"ephemeral_1h_input_tokens":2}},{"type":"compaction","input_tokens":5,"output_tokens":5,"cache_creation":{"ephemeral_1h_input_tokens":1}}]}}`

	// Direct mergeAPIUsage + convertAPIUsage path.
	var initial, delta apiUsage
	if err := json.Unmarshal([]byte(`{"input_tokens":9,"iterations":[{"type":"message","input_tokens":9,"output_tokens":1}]}`), &initial); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(`{"output_tokens":8,"cache_creation_input_tokens":5,"iterations":[{"type":"message","model":"claude-sonnet-4-5","input_tokens":4,"output_tokens":3,"cache_creation_input_tokens":5,"cache_read_input_tokens":2,"cache_creation":{"ephemeral_5m_input_tokens":3,"ephemeral_1h_input_tokens":2}},{"type":"compaction","input_tokens":5,"output_tokens":5,"cache_creation":{"ephemeral_1h_input_tokens":1}}]}`), &delta); err != nil {
		t.Fatal(err)
	}
	mergedUsage, err := convertAPIUsage(mergeAPIUsage(initial, delta))
	if err != nil {
		t.Fatal(err)
	}
	assertIterations := func(t *testing.T, usage Usage) {
		t.Helper()
		if len(usage.Iterations) != 2 {
			t.Fatalf("iterations = %#v", usage.Iterations)
		}
		first := usage.Iterations[0]
		if first.Type != "message" || first.Model != "claude-sonnet-4-5" || first.InputTokens != 4 || first.OutputTokens != 3 || first.CacheCreationInputTokens != 5 || first.CacheReadInputTokens != 2 || first.CacheCreation == nil || first.CacheCreation.Ephemeral5mInputTokens != 3 || first.CacheCreation.Ephemeral1hInputTokens != 2 {
			t.Fatalf("first iteration = %#v", first)
		}
		second := usage.Iterations[1]
		if second.Type != "compaction" || second.InputTokens != 5 || second.OutputTokens != 5 || second.CacheCreation == nil || second.CacheCreation.Ephemeral5mInputTokens != 0 || second.CacheCreation.Ephemeral1hInputTokens != 1 {
			t.Fatalf("second iteration = %#v", second)
		}
	}
	assertIterations(t, mergedUsage)

	// Full SSE stream path also merges message_start and message_delta usage.
	sse := event("message_start", startJSON) + event("message_delta", deltaJSON) + event("message_stop", `{}`)
	parts := parseStream(t, sse)
	finish, ok := parts[len(parts)-1].(StreamFinish)
	if !ok {
		t.Fatalf("last part = %#v, want StreamFinish", parts[len(parts)-1])
	}
	assertIterations(t, finish.Usage)
}

func TestUsageFromResponseUsageDeepCopiesIterations(t *testing.T) {
	input := ResponseUsage{
		InputTokens:  10,
		OutputTokens: 4,
		Iterations: []UsageIteration{
			{Type: "message", Model: "m1", InputTokens: 6, OutputTokens: 2, CacheCreation: &CacheCreationUsage{Ephemeral5mInputTokens: 5}},
			{Type: "compaction", InputTokens: 4, OutputTokens: 2},
		},
	}
	got := UsageFromResponseUsage(input)
	if len(got.Iterations) != 2 || got.Iterations[0].Type != "message" || got.Iterations[0].Model != "m1" || got.Iterations[0].CacheCreation == nil || got.Iterations[0].CacheCreation.Ephemeral5mInputTokens != 5 {
		t.Fatalf("copied usage = %#v", got)
	}

	input.Iterations[0].InputTokens = 99
	input.Iterations[0].Type = "mutated"
	input.Iterations[0].CacheCreation.Ephemeral5mInputTokens = 99
	if got.Iterations[0].InputTokens != 6 || got.Iterations[0].Type != "message" || got.Iterations[0].CacheCreation.Ephemeral5mInputTokens != 5 {
		t.Fatalf("mutating input mutated output: %#v", got.Iterations)
	}

	got.Iterations[0].CacheCreation.Ephemeral1hInputTokens = 77
	got.Iterations[1].InputTokens = 123
	if input.Iterations[0].CacheCreation.Ephemeral1hInputTokens != 0 || input.Iterations[1].InputTokens != 4 {
		t.Fatalf("mutating output mutated input: %#v", input.Iterations)
	}
}
