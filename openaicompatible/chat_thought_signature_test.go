package openaicompatible

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
)

func assistantWithThoughtSignature(t *testing.T, requestOptions ProviderOptions, toolOptions ProviderMetadata) map[string]any {
	t.Helper()
	return assistantWithThoughtSignatureAs(t, "acme-provider", requestOptions, toolOptions)
}

func assistantWithThoughtSignatureAs(t *testing.T, name string, requestOptions ProviderOptions, toolOptions ProviderMetadata) map[string]any {
	t.Helper()
	f := &recordingFetcher{responses: []*http.Response{response(200, `{"choices":[{"message":{"content":"ok"}}]}`)}}
	p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: name, Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
	_, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
		Messages: []Message{AssistantMessage{Content: []AssistantContent{
			ToolCallContent{ToolCallID: "call-1", ToolName: "weather", Input: json.RawMessage(`{}`), ProviderOptions: toolOptions},
		}}},
		ProviderOptions: requestOptions,
	})
	if err != nil {
		t.Fatal(err)
	}
	body := decodeRequestBodyFromFetcher(t, f)
	toolCalls := body["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)
	return toolCalls[0].(map[string]any)
}

func thoughtSignatureFromWire(t *testing.T, toolCall map[string]any) string {
	t.Helper()
	extra, ok := toolCall["extra_content"].(map[string]any)
	if !ok {
		t.Fatalf("extra_content missing: %#v", toolCall)
	}
	google, ok := extra["google"].(map[string]any)
	if !ok {
		t.Fatalf("google envelope missing: %#v", extra)
	}
	sig, ok := google["thought_signature"].(string)
	if !ok {
		t.Fatalf("thought_signature missing: %#v", google)
	}
	return sig
}

func TestAssistantToolCallThoughtSignatureFallsBackToGoogleKey(t *testing.T) {
	toolCall := assistantWithThoughtSignature(t, nil, ProviderMetadata{"google": map[string]any{"thoughtSignature": "sig-google"}})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-google" {
		t.Fatalf("thought_signature = %q, want sig-google", got)
	}
}

func TestAssistantToolCallThoughtSignatureFromCustomProviderNamespace(t *testing.T) {
	toolCall := assistantWithThoughtSignature(t, nil, ProviderMetadata{"acme-provider": map[string]any{"thoughtSignature": "sig-provider"}})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-provider" {
		t.Fatalf("thought_signature = %q, want sig-provider", got)
	}
}

func TestAssistantToolCallThoughtSignatureFromArbitraryGatewayNamespace(t *testing.T) {
	toolCall := assistantWithThoughtSignatureAs(t, "myGateway", nil, ProviderMetadata{"myGateway": map[string]any{"thoughtSignature": "sig-gateway"}})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-gateway" {
		t.Fatalf("thought_signature = %q, want sig-gateway", got)
	}
}

func TestAssistantToolCallThoughtSignatureCustomProviderWinsOverGoogle(t *testing.T) {
	toolCall := assistantWithThoughtSignature(t, nil, ProviderMetadata{
		"google":        map[string]any{"thoughtSignature": "sig-google"},
		"acme-provider": map[string]any{"thoughtSignature": "sig-provider"},
	})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-provider" {
		t.Fatalf("thought_signature = %q, want sig-provider", got)
	}
}

func TestAssistantToolCallThoughtSignatureCamelCaseProviderKey(t *testing.T) {
	toolCall := assistantWithThoughtSignature(t,
		ProviderOptions{"acmeProvider": map[string]any{}},
		ProviderMetadata{"acmeProvider": map[string]any{"thoughtSignature": "sig-camel"}})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-camel" {
		t.Fatalf("thought_signature = %q, want sig-camel", got)
	}
}

func TestAssistantToolCallThoughtSignatureUnrelatedNamespaceIgnored(t *testing.T) {
	toolCall := assistantWithThoughtSignatureAs(t, "acme-provider", nil,
		ProviderMetadata{"other-provider": map[string]any{"thoughtSignature": "sig-other"}})
	if _, ok := toolCall["extra_content"]; ok {
		t.Fatalf("extra_content should not be emitted for unrelated namespace: %#v", toolCall)
	}
}

func TestThoughtSignatureDashProviderKeyAccepted(t *testing.T) {
	toolCall := assistantWithThoughtSignatureAs(t, "google-vertex", nil,
		ProviderMetadata{"google-vertex": map[string]any{"thoughtSignature": "sig-vertex"}})
	if got := thoughtSignatureFromWire(t, toolCall); got != "sig-vertex" {
		t.Fatalf("thought_signature = %q, want sig-vertex", got)
	}
}

func TestThoughtSignatureMultiTurnCamelCaseAndRawRoundTrip(t *testing.T) {
	respJSON := `{"choices":[{"message":{"tool_calls":[{"id":"call-1","function":{"name":"weather","arguments":"{}"},"extra_content":{"google":{"thought_signature":"sig-turn-1"}}}]},"finish_reason":"tool_calls"}]}`

	t.Run("camelCase turn 1 to nil turn 2 preserves thought_signature", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, respJSON),
			response(200, `{"choices":[{"message":{"content":"done"}}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme-provider", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		turn1, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"acmeProvider": map[string]any{}},
		})
		if err != nil {
			t.Fatal(err)
		}
		tc := turn1.Content[0].(ToolCallContent)
		if _, ok := tc.ProviderMetadata["acmeProvider"]; !ok {
			t.Fatalf("turn1 metadata = %#v, want acmeProvider key", tc.ProviderMetadata)
		}
		turn2, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{
					ToolCallContent{ToolCallID: tc.ToolCallID, ToolName: tc.ToolName, Input: tc.Input, ProviderOptions: tc.ProviderMetadata},
				}},
			},
			ProviderOptions: nil,
		})
		if err != nil {
			t.Fatal(err)
		}
		body := decodeRequestBody(t, turn2.Request.Body)
		toolCall := body["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
		if got := thoughtSignatureFromWire(t, toolCall); got != "sig-turn-1" {
			t.Fatalf("thought_signature = %q, want sig-turn-1", got)
		}
	})

	t.Run("raw turn 1 to camelCase turn 2 preserves thought_signature", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, respJSON),
			response(200, `{"choices":[{"message":{"content":"done"}}]}`),
		}}
		p := CreateOpenAICompatible(ProviderSettings{BaseURL: "https://example.test", Name: "acme-provider", Fetch: f, Retry: &RetryOptions{MaxRetries: 0}})
		turn1, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages:        []Message{UserMessage{Content: []UserContent{TextContent{Text: "hi"}}}},
			ProviderOptions: ProviderOptions{"acme-provider": map[string]any{}},
		})
		if err != nil {
			t.Fatal(err)
		}
		tc := turn1.Content[0].(ToolCallContent)
		if _, ok := tc.ProviderMetadata["acme-provider"]; !ok {
			t.Fatalf("turn1 metadata = %#v, want acme-provider key", tc.ProviderMetadata)
		}
		turn2, err := p.Chat("m").DoGenerate(context.Background(), GenerateOptions{
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{
					ToolCallContent{ToolCallID: tc.ToolCallID, ToolName: tc.ToolName, Input: tc.Input, ProviderOptions: tc.ProviderMetadata},
				}},
			},
			ProviderOptions: ProviderOptions{"acmeProvider": map[string]any{}},
		})
		if err != nil {
			t.Fatal(err)
		}
		body := decodeRequestBody(t, turn2.Request.Body)
		toolCall := body["messages"].([]any)[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
		if got := thoughtSignatureFromWire(t, toolCall); got != "sig-turn-1" {
			t.Fatalf("thought_signature = %q, want sig-turn-1", got)
		}
	})
}

func TestThoughtSignatureInnerTypesAndTypedPointers(t *testing.T) {
	t.Run("ProviderMetadata inner map accepted", func(t *testing.T) {
		toolCall := assistantWithThoughtSignature(t, nil,
			ProviderMetadata{"acme-provider": ProviderMetadata{"thoughtSignature": "sig-pm"}})
		if got := thoughtSignatureFromWire(t, toolCall); got != "sig-pm" {
			t.Fatalf("thought_signature = %q, want sig-pm", got)
		}
	})

	t.Run("non-nil *string accepted", func(t *testing.T) {
		sig := "sig-ptr"
		toolCall := assistantWithThoughtSignature(t, nil,
			ProviderMetadata{"acme-provider": map[string]any{"thoughtSignature": &sig}})
		if got := thoughtSignatureFromWire(t, toolCall); got != "sig-ptr" {
			t.Fatalf("thought_signature = %q, want sig-ptr", got)
		}
	})

	t.Run("typed nil pointers and empty *string rejected", func(t *testing.T) {
		empty := ""
		num := 42
		for name, val := range map[string]any{
			"typed nil *string": (*string)(nil),
			"empty *string":     &empty,
			"typed nil *int":    (*int)(nil),
			"non-stringer *int": &num,
		} {
			t.Run(name, func(t *testing.T) {
				toolCall := assistantWithThoughtSignature(t, nil,
					ProviderMetadata{"acme-provider": map[string]any{"thoughtSignature": val}})
				if _, ok := toolCall["extra_content"]; ok {
					t.Fatalf("extra_content should not be emitted for %s: %#v", name, toolCall)
				}
			})
		}
	})
}
