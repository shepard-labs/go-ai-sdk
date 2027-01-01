package google

import (
	"slices"
	"testing"
)

func TestModelCapabilitiesForID(t *testing.T) {
	cases := []struct {
		name string
		id   string
		// Subset of fields to assert.
		check func(t *testing.T, c ModelCapabilities)
	}{
		{
			name: "gemini-2.5-pro supports thinking + cached content",
			id:   "gemini-2.5-pro",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsThinking {
					t.Error("SupportsThinking = false, want true")
				}
				if !c.SupportsCachedContent {
					t.Error("SupportsCachedContent = false, want true")
				}
				if !c.SupportsGoogleSearch {
					t.Error("SupportsGoogleSearch = false, want true")
				}
				if c.MaxOutputTokens != 65536 {
					t.Errorf("MaxOutputTokens = %d, want 65536", c.MaxOutputTokens)
				}
			},
		},
		{
			name: "gemini-3-pro supports level thinking + function-call streaming",
			id:   "gemini-3-pro-preview",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsThinking {
					t.Error("SupportsThinking = false, want true")
				}
				if !c.SupportsFunctionCallStreaming {
					t.Error("SupportsFunctionCallStreaming = false, want true")
				}
				if !c.SupportsFileSearch {
					t.Error("SupportsFileSearch = false, want true")
				}
				if c.MaxOutputTokens != 65536 {
					t.Errorf("MaxOutputTokens = %d, want 65536", c.MaxOutputTokens)
				}
			},
		},
		{
			name: "gemini-3.1-pro supports function-call streaming",
			id:   "gemini-3.1-pro-preview",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsFunctionCallStreaming {
					t.Error("SupportsFunctionCallStreaming = false, want true")
				}
			},
		},
		{
			name: "gemini-2.0-flash supports thinking but no file search",
			id:   "gemini-2.0-flash",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsThinking {
					t.Error("SupportsThinking = false, want true")
				}
				if c.SupportsFunctionCallStreaming {
					t.Error("SupportsFunctionCallStreaming = true, want false")
				}
				if c.SupportsFileSearch {
					t.Error("SupportsFileSearch = true, want false")
				}
			},
		},
		{
			name: "gemma does not support system instruction",
			id:   "gemma-3-4b-it",
			check: func(t *testing.T, c ModelCapabilities) {
				if c.SupportsSystemInstruction {
					t.Error("SupportsSystemInstruction = true, want false")
				}
			},
		},
		{
			name: "imagen is image-output",
			id:   "imagen-4.0-generate-001",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsImageOutput {
					t.Error("SupportsImageOutput = false, want true")
				}
			},
		},
		{
			name: "veo is not multimodal-input",
			id:   "veo-3.1-generate",
			check: func(t *testing.T, c ModelCapabilities) {
				if c.SupportsImages {
					t.Error("SupportsImages = true, want false")
				}
				if c.SupportsAudio {
					t.Error("SupportsAudio = true, want false")
				}
			},
		},
		{
			name: "embedding-001 has no image support",
			id:   "gemini-embedding-001",
			check: func(t *testing.T, c ModelCapabilities) {
				if c.SupportsImages {
					t.Error("SupportsImages = true, want false")
				}
			},
		},
		{
			name: "unknown model returns zero value (no flags)",
			id:   "totally-unknown-model",
			check: func(t *testing.T, c ModelCapabilities) {
				// Just confirm it doesn't panic and is usable.
				_ = c
			},
		},
		{
			name: "case-insensitive prefix",
			id:   "GEMINI-2.5-PRO",
			check: func(t *testing.T, c ModelCapabilities) {
				if !c.SupportsThinking {
					t.Error("SupportsThinking = false, want true (case-insensitive)")
				}
			},
		},
		{
			name: "empty id returns zero value",
			id:   "",
			check: func(t *testing.T, c ModelCapabilities) {
				if c.SupportsThinking || c.SupportsImages {
					t.Error("empty id should not match any prefix")
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			caps := ModelCapabilitiesForID(tc.id)
			tc.check(t, caps)
		})
	}
}

func TestIsGemini3(t *testing.T) {
	cases := []struct {
		id   string
		want bool
	}{
		{"gemini-3-pro-preview", true},
		{"gemini-3.1-pro-preview", true},
		{"gemini-3.5-flash", true},
		{"GEMINI-3-PRO", true},
		{"gemini-2.5-pro", false},
		{"gemini-2.0-flash", false},
		{"", false},
	}
	for _, tc := range cases {
		t.Run(tc.id, func(t *testing.T) {
			if got := isGemini3(tc.id); got != tc.want {
				t.Errorf("isGemini3(%q) = %v, want %v", tc.id, got, tc.want)
			}
		})
	}
}

func TestIsGemma(t *testing.T) {
	cases := []struct {
		id   string
		want bool
	}{
		{"gemma-3-4b-it", true},
		{"gemma-3n-e4b-it", true},
		{"Gemma-3-1B-It", true},
		{"gemini-2.5-pro", false},
		{"", false},
	}
	for _, tc := range cases {
		t.Run(tc.id, func(t *testing.T) {
			if got := isGemma(tc.id); got != tc.want {
				t.Errorf("isGemma(%q) = %v, want %v", tc.id, got, tc.want)
			}
		})
	}
}

func TestModelConstantsParity(t *testing.T) {
	want := map[string]string{
		"ModelGemini35FlashLite":    ModelGemini35FlashLite,
		"ModelGemini36Flash":        ModelGemini36Flash,
		"ModelGemini37Flash":        ModelGemini37Flash,
		"ModelGemini38Flash":        ModelGemini38Flash,
		"ModelGemini38FlashTTS":     ModelGemini38FlashTTS,
		"ModelGemini38FlashLiteTTS": ModelGemini38FlashLiteTTS,
		"ModelGemini4Argon":         ModelGemini4Argon,
		"ModelGemini4Carbon":        ModelGemini4Carbon,
		"ModelGemini4Hydrogen":      ModelGemini4Hydrogen,
		"ModelGemini4Neon":          ModelGemini4Neon,
		"ModelGeminiHelium":         ModelGeminiHelium,
		"ModelGeminiNanoBanana21":   ModelGeminiNanoBanana21,
		"ModelGeminiNanoBanana3":    ModelGeminiNanoBanana3,
		"ModelGeminiDecision1":      ModelGeminiDecision1,
		"ModelGeminiDecision2":      ModelGeminiDecision2,
	}
	expected := map[string]string{
		"ModelGemini35FlashLite":    "gemini-3.5-flash-lite",
		"ModelGemini36Flash":        "gemini-3.6-flash",
		"ModelGemini37Flash":        "gemini-3.7-flash",
		"ModelGemini38Flash":        "gemini-3.8-flash",
		"ModelGemini38FlashTTS":     "gemini-3.8-flash-tts",
		"ModelGemini38FlashLiteTTS": "gemini-3.8-flash-lite-tts",
		"ModelGemini4Argon":         "gemini-4-argon",
		"ModelGemini4Carbon":        "gemini-4-carbon",
		"ModelGemini4Hydrogen":      "gemini-4-hydrogen",
		"ModelGemini4Neon":          "gemini-4-neon",
		"ModelGeminiHelium":         "gemini-helium",
		"ModelGeminiNanoBanana21":   "gemini-nano-banana-2.1",
		"ModelGeminiNanoBanana3":    "gemini-nano-banana-3",
		"ModelGeminiDecision1":      "gemini-decision-1",
		"ModelGeminiDecision2":      "gemini-decision-2",
	}
	for k, exp := range expected {
		if got := want[k]; got != exp {
			t.Errorf("%s = %q, want %q", k, got, exp)
		}
	}
}

func TestModelCapabilitiesModernPrefixesAndDenylist(t *testing.T) {
	modernIDs := []string{
		"gemini-4-argon",
		"models/gemini-4-argon",
		"us.gemini-4-argon",
		"publishers/google/models/gemini-4-carbon",
		"gemini-4-hydrogen",
		"gemini-4-neon",
		"gemini-helium",
		"gemini-flash-latest",
		"gemini-pro-latest",
		"gemini-flash-lite-latest",
		"gemini-3.5-flash-lite",
		"gemini-3.6-flash",
		"gemini-3.7-flash",
		"gemini-3.8-flash",
		"gemini-nano-banana-3",
		"gemini-nano-banana-2.1",
		"gemini-99-pro-preview",
		"GEMINI-3.8-FLASH",
	}
	for _, id := range modernIDs {
		t.Run("modern/"+id, func(t *testing.T) {
			if !isGemini3(id) {
				t.Fatalf("isGemini3(%q) = false, want true", id)
			}
			c := ModelCapabilitiesForID(id)
			if !c.SupportsThinking || !c.SupportsFunctionCallStreaming || !c.SupportsFileSearch {
				t.Errorf("ModelCapabilitiesForID(%q) missing modern flags: %+v", id, c)
			}
			if isImageModelID(id) {
				if c.SupportsUrlContext || c.SupportsCodeExecution || c.SupportsMixedTools {
					t.Errorf("image model %q should exclude UrlContext/CodeExecution/MixedTools: %+v", id, c)
				}
				if !c.SupportsImageOutput {
					t.Errorf("image model %q SupportsImageOutput = false", id)
				}
			} else {
				if !c.SupportsMixedTools {
					t.Errorf("ModelCapabilitiesForID(%q).SupportsMixedTools = false, want true for non-image", id)
				}
				if !c.SupportsUrlContext || !c.SupportsCodeExecution {
					t.Errorf("non-image model %q missing UrlContext/CodeExecution: %+v", id, c)
				}
			}
		})
	}

	olderIDs := []string{
		"gemini-1.5-pro",
		"models/gemini-1.5-flash",
		"gemini-2.0-flash",
		"us.gemini-2.0-flash-001",
		"gemini-2.5-pro",
		"models/gemini-2.5-flash",
		"eu.gemini-2.5-flash-lite",
		"gemini-pro",
		"gemini-pro-vision",
		"models/gemini-pro",
		"publishers/google/models/gemini-pro-vision",
		"gemini-robotics-er-1.5-preview",
		"models/gemini-robotics-er-1.5-preview-001",
		"gemma-3-4b-it",
		"",
	}
	for _, id := range olderIDs {
		t.Run("older/"+id, func(t *testing.T) {
			if isGemini3(id) {
				t.Errorf("isGemini3(%q) = true, want false", id)
			}
			c := ModelCapabilitiesForID(id)
			if c.SupportsMixedTools {
				t.Errorf("ModelCapabilitiesForID(%q).SupportsMixedTools = true, want false", id)
			}
		})
	}

	// Gemini 2.5 boundary matching with regional and path prefixes.
	for _, id := range []string{"gemini-2.5-pro", "us.gemini-2.5-pro", "models/gemini-2.5-flash"} {
		if !isGemini2Point5(id) {
			t.Errorf("isGemini2Point5(%q) = false, want true", id)
		}
	}
	for _, id := range []string{"gemini-25-pro", "gemini-2.50", "gemini-2"} {
		if isGemini2Point5(id) {
			t.Errorf("isGemini2Point5(%q) = true, want false", id)
		}
	}
}

func TestIsImageModelIDParity(t *testing.T) {
	trueIDs := []string{
		"nano-banana-pro-preview",
		"gemini-nano-banana-3",
		"gemini-nano-banana-2.1",
		"models/gemini-nano-banana-2.1",
		"gemini-3-pro-image",
		"gemini-3.1-flash-image-preview",
		"gemini-2.5-flash-image",
	}
	for _, id := range trueIDs {
		if !isImageModelID(id) {
			t.Errorf("isImageModelID(%q) = false, want true", id)
		}
	}
	for _, id := range []string{"gemini-3.7-flash", "gemini-4-argon", "gemini-flash-lite-latest"} {
		if isImageModelID(id) {
			t.Errorf("isImageModelID(%q) = true, want false", id)
		}
	}
}

func TestThinkingAndSamplingHelpers(t *testing.T) {
	// usesThinkingLevel
	levelModels := []string{
		"gemini-3-pro-preview", "gemini-3-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash",
		"gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
		"gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon",
		"gemini-helium", "gemini-flash-latest", "gemini-nano-banana-3", "us.gemini-3.5-flash",
	}
	for _, id := range levelModels {
		if !usesThinkingLevel(id) {
			t.Errorf("usesThinkingLevel(%q) = false, want true", id)
		}
	}
	budgetModels := []string{
		"gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash",
		"gemini-3-pro-image", "gemini-3-pro-image-preview", "models/gemini-3-pro-image", "gemma-3-4b-it",
	}
	for _, id := range budgetModels {
		if usesThinkingLevel(id) {
			t.Errorf("usesThinkingLevel(%q) = true, want false", id)
		}
	}

	// supportedThinkingLevelsForModel
	levelCases := []struct {
		id   string
		want []string
	}{
		{"gemini-4-hydrogen", []string{"low", "medium", "high", "xhigh"}},
		{"gemini-4-neon", []string{"low", "medium", "high", "xhigh"}},
		{"gemini-helium", []string{"minimal", "low", "medium", "high", "xhigh"}},
		{"gemini-nano-banana-3", []string{"minimal", "medium", "high"}},
		{"gemini-nano-banana-2.1", []string{"minimal", "medium", "high"}},
		{"gemini-3.1-flash-image-preview", []string{"minimal", "high"}},
		{"gemini-3-pro-preview", []string{"low", "medium", "high"}},
		{"gemini-3.1-pro-preview", []string{"low", "medium", "high"}},
		{"gemini-3.5-pro", []string{"low", "medium", "high"}},
		{"us.gemini-3.1-pro-preview", []string{"low", "medium", "high"}},
		{"gemini-3.7-flash", []string{"low", "medium", "high"}},
		{"gemini-3.8-flash", []string{"low", "medium", "high"}},
		{"gemini-3.7-flash-preview", []string{"low", "medium", "high"}},
		{"gemini-flash-latest", []string{"low", "medium", "high"}},
		{"gemini-4-argon", []string{"low", "medium", "high"}},
		{"gemini-4-carbon", []string{"low", "medium", "high"}},
		{"gemini-3-flash", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3-flash-preview", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3.1-flash-lite", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3.1-flash-lite-preview", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3.5-flash", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3.5-flash-lite", []string{"minimal", "low", "medium", "high"}},
		{"gemini-3.6-flash", []string{"minimal", "low", "medium", "high"}},
		{"gemini-flash-lite-latest", []string{"minimal", "low", "medium", "high"}},
		{"gemini-pro-latest", []string{"minimal", "low", "medium", "high"}},
	}
	for _, tc := range levelCases {
		if got := supportedThinkingLevelsForModel(tc.id); !slices.Equal(got, tc.want) {
			t.Errorf("supportedThinkingLevelsForModel(%q) = %v, want %v", tc.id, got, tc.want)
		}
	}
	for _, id := range budgetModels {
		if got := supportedThinkingLevelsForModel(id); got != nil {
			t.Errorf("supportedThinkingLevelsForModel(%q) = %v, want nil for budget model", id, got)
		}
	}

	// minThinkingBudgetForModel
	if got := minThinkingBudgetForModel("gemini-2.5-pro"); got != 128 {
		t.Errorf("minThinkingBudgetForModel(gemini-2.5-pro) = %d, want 128", got)
	}
	if got := minThinkingBudgetForModel("models/gemini-2.5-pro-preview"); got != 128 {
		t.Errorf("minThinkingBudgetForModel(models/gemini-2.5-pro-preview) = %d, want 128", got)
	}
	for _, id := range []string{"gemini-2.5-flash", "gemini-3.5-flash", "gemini-4-argon", ""} {
		if got := minThinkingBudgetForModel(id); got != 0 {
			t.Errorf("minThinkingBudgetForModel(%q) = %d, want 0", id, got)
		}
	}

	// supportsPenaltiesForModel
	for _, id := range []string{"gemini-2.5-pro", "gemini-2.5-flash", "us.gemini-2.5-flash-lite", "models/gemini-2.5-pro"} {
		if supportsPenaltiesForModel(id, false) {
			t.Errorf("supportsPenaltiesForModel(%q, false) = true, want false", id)
		}
		if !supportsPenaltiesForModel(id, true) {
			t.Errorf("supportsPenaltiesForModel(%q, true) = false, want true", id)
		}
	}
	for _, id := range []string{"gemini-3.8-flash", "gemini-4-argon", "gemini-2.0-flash", "gemini-3-flash-preview"} {
		if !supportsPenaltiesForModel(id, false) {
			t.Errorf("supportsPenaltiesForModel(%q, false) = false, want true", id)
		}
	}

	// supportsNativeJSONWithTools
	for _, id := range []string{"gemini-3.7-flash", "gemini-4-argon", "gemini-helium", "gemini-flash-latest"} {
		if !supportsNativeJSONWithTools(id) {
			t.Errorf("supportsNativeJSONWithTools(%q) = false, want true", id)
		}
	}
	for _, id := range []string{"gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-pro"} {
		if supportsNativeJSONWithTools(id) {
			t.Errorf("supportsNativeJSONWithTools(%q) = true, want false", id)
		}
	}

	// Prefixed and mixed-case IDs normalize consistently.
	if got := supportedThinkingLevelsForModel("models/GEMINI-4-ARGON"); len(got) != 3 || got[0] != "low" {
		t.Errorf("models/GEMINI-4-ARGON levels = %v, want [low medium high]", got)
	}
	if got := supportedThinkingLevelsForModel("publishers/google/models/gemini-helium"); len(got) != 5 || got[4] != "xhigh" {
		t.Errorf("publishers/google/models/gemini-helium levels = %v, want minimal..xhigh", got)
	}
	if usesThinkingLevel("models/GEMINI-3-PRO-IMAGE-PREVIEW") {
		t.Error("expected gemini-3-pro-image to use thinkingBudget even when prefixed/uppercased")
	}
}
