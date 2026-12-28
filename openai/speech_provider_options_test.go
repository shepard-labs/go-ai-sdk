package openai

import (
	"net/http"
	"testing"
)

func TestSpeechProviderOptionsSpeedAndInstructions(t *testing.T) {
	t.Run("PO speed overrides opts.Speed and is sent without default schema value", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, "audio")}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		baseSpeed := 1.2
		res, err := p.Speech("tts-1").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:  "hi",
			Voice: "alloy",
			Speed: &baseSpeed,
			ProviderOptions: ProviderOptions{
				"openai": map[string]any{"speed": 1.75},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		body := decodeRequestBody(t, res.Request.Body)
		if body["speed"] != 1.75 {
			t.Errorf("speed = %v, want 1.75", body["speed"])
		}
	})

	t.Run("PO speed alone forwarded", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{response(200, "audio")}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Speech("tts-1").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:  "hi",
			Voice: "alloy",
			ProviderOptions: ProviderOptions{
				"openai": map[string]any{"speed": 0.8},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		body := decodeRequestBody(t, res.Request.Body)
		if body["speed"] != 0.8 {
			t.Errorf("speed = %v, want 0.8", body["speed"])
		}
	})

	t.Run("PO instructions forwarded verbatim for any model; top-level gated to gpt-4o-mini-tts prefix", func(t *testing.T) {
		f := &recordingFetcher{responses: []*http.Response{
			response(200, "audio"), response(200, "audio"),
			response(200, "audio"), response(200, "audio"),
		}}
		p := newOpenAIForTest(f, "https://example.test/v1")
		res, err := p.Speech("gpt-4o-mini-tts").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:  "hi",
			Voice: "alloy",
			ProviderOptions: ProviderOptions{
				"openai": map[string]any{"instructions": "whisper softly"},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate: %v", err)
		}
		body := decodeRequestBody(t, res.Request.Body)
		if body["instructions"] != "whisper softly" {
			t.Errorf("instructions = %v", body["instructions"])
		}

		// PO instructions forwarded on tts-1 without an unsupported warning,
		// overriding top-level instructions verbatim.
		topLevel := "top-level speak"
		res2, err := p.Speech("tts-1").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:         "hi",
			Voice:        "alloy",
			Instructions: &topLevel,
			ProviderOptions: ProviderOptions{
				"openai": map[string]any{"instructions": "whisper softly"},
			},
		})
		if err != nil {
			t.Fatalf("DoGenerate tts-1: %v", err)
		}
		body2 := decodeRequestBody(t, res2.Request.Body)
		if body2["instructions"] != "whisper softly" {
			t.Errorf("PO instructions should be forwarded verbatim on tts-1, got %v", body2["instructions"])
		}

		// Top-level instructions forwarded on gpt-4o-mini-tts-* snapshots.
		topOnly := "top-level only"
		res3, err := p.Speech("gpt-4o-mini-tts-2025-12-15").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:         "hi",
			Voice:        "alloy",
			Instructions: &topOnly,
		})
		if err != nil {
			t.Fatalf("DoGenerate snapshot: %v", err)
		}
		body3 := decodeRequestBody(t, res3.Request.Body)
		if body3["instructions"] != "top-level only" {
			t.Errorf("top-level instructions on gpt-4o-mini-tts snapshot = %v, want forwarded", body3["instructions"])
		}

		// Top-level instructions on tts-1 omitted with warning when no PO override.
		res4, err := p.Speech("tts-1").DoGenerate(t.Context(), SpeechGenerateOptions{
			Text:         "hi",
			Voice:        "alloy",
			Instructions: &topOnly,
		})
		if err != nil {
			t.Fatalf("DoGenerate tts-1 top-level only: %v", err)
		}
		body4 := decodeRequestBody(t, res4.Request.Body)
		if _, has := body4["instructions"]; has {
			t.Errorf("top-level instructions should be omitted on tts-1")
		}
	})
}
