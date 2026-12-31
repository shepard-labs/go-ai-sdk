package openaicompatible

import "testing"

func TestFinishReasonMapping(t *testing.T) {
	for raw, want := range map[string]string{
		"stop":           "stop",
		"length":         "length",
		"content_filter": "content-filter",
		"function_call":  "tool-calls",
		"tool_calls":     "tool-calls",
		"":               "other",
		"unknown":        "other",
	} {
		if got := finishReasonFromOpenAI(raw); got.Unified != want || got.Raw != raw {
			t.Fatalf("finishReasonFromOpenAI(%q) = %#v, want unified %q", raw, got, want)
		}
	}
	if got := errorFinishReason(); got.Unified != "error" {
		t.Fatalf("error finish = %#v", got)
	}
}

func TestFinishReasonFromOpenAIWithRefusal(t *testing.T) {
	cases := []struct {
		raw        string
		hasRefusal bool
		want       FinishReason
	}{
		{"stop", true, FinishReason{Unified: "content-filter", Raw: "stop"}},
		{"stop", false, FinishReason{Unified: "stop", Raw: "stop"}},
		{"length", true, FinishReason{Unified: "length", Raw: "length"}},
		{"tool_calls", true, FinishReason{Unified: "tool-calls", Raw: "tool_calls"}},
		{"content_filter", true, FinishReason{Unified: "content-filter", Raw: "content_filter"}},
		{"", true, FinishReason{Unified: "other", Raw: ""}},
	}
	for _, tc := range cases {
		got := finishReasonFromOpenAIWithRefusal(tc.raw, tc.hasRefusal)
		if got != tc.want {
			t.Fatalf("finishReasonFromOpenAIWithRefusal(%q, %v) = %#v, want %#v", tc.raw, tc.hasRefusal, got, tc.want)
		}
	}
}
