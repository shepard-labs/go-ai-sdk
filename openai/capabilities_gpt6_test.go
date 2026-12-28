package openai

import (
	"reflect"
	"testing"
)

var (
	gpt6EffortsNone    = []string{"none", "low", "medium", "high", "xhigh", "max"}
	gpt6EffortsNoNone  = []string{"low", "medium", "high", "xhigh", "max"}
	gpt5EffortsMinimal = []string{"minimal", "low", "medium", "high"}
	gpt5Efforts51      = []string{"none", "low", "medium", "high"}
	gpt5EffortsXhigh   = []string{"none", "low", "medium", "high", "xhigh"}
)

func TestCapabilitiesGPT6(t *testing.T) {
	cases := []struct {
		modelID   string
		efforts   []string
		nonReason bool
	}{
		{"gpt-6-sol", gpt6EffortsNone, true},
		{"gpt-6-luna", gpt6EffortsNone, true},
		{"gpt-6.1-terra", gpt6EffortsNone, true},
		{"gpt-6-astra", gpt6EffortsNoNone, false},
		{"gpt-6.1-sol", gpt6EffortsNoNone, false},
		{"gpt-6.2-astra", gpt6EffortsNoNone, false},
		{"gpt-6.2-sol", gpt6EffortsNoNone, false},
		{"gpt-6.3-astra", gpt6EffortsNoNone, false},
		{"gpt-99", gpt6EffortsNoNone, false},
		{"global.openai.gpt-6-sol", gpt6EffortsNone, true},
		{"us.openai.gpt-6-astra", gpt6EffortsNoNone, false},
		{"GPT-6-LUNA", gpt6EffortsNone, true},
	}
	for _, c := range cases {
		caps := ModelCapabilitiesForID(c.modelID)
		if !reflect.DeepEqual(caps.SupportedReasoningEfforts, c.efforts) {
			t.Errorf("%s: efforts = %v, want %v", c.modelID, caps.SupportedReasoningEfforts, c.efforts)
		}
		if !caps.SupportsConfigurationUpdate {
			t.Errorf("%s: SupportsConfigurationUpdate should be true", c.modelID)
		}
		if !caps.SupportsAsyncToolCalling {
			t.Errorf("%s: SupportsAsyncToolCalling should be true", c.modelID)
		}
		if caps.SupportsNonReasoningParameters != c.nonReason {
			t.Errorf("%s: SupportsNonReasoningParameters = %v, want %v", c.modelID, caps.SupportsNonReasoningParameters, c.nonReason)
		}
		if !caps.IsReasoningModel {
			t.Errorf("%s: IsReasoningModel should be true", c.modelID)
		}
		if got := MaxCompletionTokensForModel(c.modelID); got != 128000 {
			t.Errorf("%s: MaxCompletionTokensForModel = %d, want 128000", c.modelID, got)
		}
	}
}

func TestCapabilitiesGPT5Efforts(t *testing.T) {
	cases := []struct {
		modelID string
		efforts []string
	}{
		{"gpt-5", gpt5EffortsMinimal},
		{"gpt-5-mini", gpt5EffortsMinimal},
		{"gpt-5-nano-2025-08-07", gpt5EffortsMinimal},
		{"gpt-5.1", gpt5Efforts51},
		{"gpt-5.2", gpt5EffortsXhigh},
		{"gpt-5.4", gpt5EffortsXhigh},
		{"gpt-5.4-mini", gpt5EffortsXhigh},
		{"gpt-5.5", gpt5EffortsXhigh},
		{"gpt-5.6", gpt6EffortsNone},
		{"gpt-5.6-luna", gpt6EffortsNone},
		{"gpt-5.6-sol", gpt6EffortsNone},
		{"gpt-5.6-terra", gpt6EffortsNone},
		{"gpt-5-pro", []string{"high"}},
		{"gpt-5-codex", []string{"low", "medium", "high"}},
		{"gpt-5.1-codex", gpt5Efforts51},
		{"gpt-5.2-codex", []string{"low", "medium", "high", "xhigh"}},
		{"gpt-5.6-codex", gpt6EffortsNoNone},
		{"gpt-5.5-mini", gpt6EffortsNoNone},
		{"gpt-5-chat-latest", nil},
		{"gpt-5.1-chat-latest", nil},
		{"gpt-5.2-pro", []string{"medium", "high", "xhigh"}},
		{"gpt-5.4-pro", []string{"medium", "high", "xhigh"}},
		{"gpt-5.6-pro", gpt6EffortsNoNone},
		{"gpt-4o", nil},
		{"custom-model", nil},
	}
	for _, c := range cases {
		caps := ModelCapabilitiesForID(c.modelID)
		if !reflect.DeepEqual(caps.SupportedReasoningEfforts, c.efforts) {
			t.Errorf("%s: efforts = %v, want %v", c.modelID, caps.SupportedReasoningEfforts, c.efforts)
		}
		if c.efforts == nil && caps.SupportsConfigurationUpdate {
			t.Errorf("%s: SupportsConfigurationUpdate should be false", c.modelID)
		}
	}
}

func TestCapabilitiesChatFunctionToolsWithReasoning(t *testing.T) {
	cases := map[string]bool{
		"gpt-5.2":               true,
		"gpt-5.4":               false,
		"gpt-5.4-mini":          false,
		"gpt-5.4-nano":          false,
		"gpt-5.4-2026-03-05":    true,
		"gpt-5.4-2026-12-01":    false,
		"gpt-5.5":               false,
		"gpt-5.5-2026-04-23":    true,
		"gpt-5.5-2026-12-01":    false,
		"gpt-5.6":               false,
		"gpt-5.6-luna":          false,
		"gpt-5.6-codex":         true,
		"gpt-6-sol":             false,
		"gpt-6-astra":           false,
		"gpt-4o":                true,
		"o3":                    true,
		"custom-model":          true,
		"eu.openai.gpt-5.6-sol": false,
	}
	for modelID, want := range cases {
		caps := ModelCapabilitiesForID(modelID)
		if caps.SupportsChatFunctionToolsWithReasoning != want {
			t.Errorf("%s: SupportsChatFunctionToolsWithReasoning = %v, want %v", modelID, caps.SupportsChatFunctionToolsWithReasoning, want)
		}
	}
}

func TestIsGPT6OrLaterHelpers(t *testing.T) {
	gpt6Cases := map[string]bool{
		"gpt-6-sol": true, "gpt-6.1-terra": true, "GPT-6.3-ASTRA": true,
		"global.openai.gpt-6-sol": true, "openai.gpt-6-luna": true,
		"gpt-5.6": false, "us.openai.gpt-5.6": false, "gpt-4o": false, "": false,
	}
	for id, want := range gpt6Cases {
		if got := isGPT6OrLaterModel(id); got != want {
			t.Errorf("isGPT6OrLaterModel(%q) = %v, want %v", id, got, want)
		}
	}
	gpt56Cases := map[string]bool{
		"gpt-5.6": true, "gpt-5.6-sol": true, "gpt-6-astra": true, "gpt-99": true,
		"eu.openai.gpt-5.6-sol": true, "apac.openai.gpt-5.5": false,
		"gpt-5.5": false, "gpt-4o": false, "": false,
	}
	for id, want := range gpt56Cases {
		if got := isGPT56OrLaterModel(id); got != want {
			t.Errorf("isGPT56OrLaterModel(%q) = %v, want %v", id, got, want)
		}
	}
}

func TestCapabilitiesBedrockPrefixes(t *testing.T) {
	for _, prefix := range []string{"global.", "us.", "eu.", "apac.", "us-gov.", "jp.", "au.", "ca.", ""} {
		id := prefix + "openai.gpt-5.6-sol"
		if !IsReasoningModel(id) {
			t.Errorf("%s: should be a reasoning model", id)
		}
	}
	if !IsReasoningModel("openai.gpt-5.6-sol") {
		t.Error("bare openai. prefix should be stripped")
	}
}

func TestCapabilitiesCatalogAlignment(t *testing.T) {
	t.Run("o3 and o-series reasoning efforts and flags", func(t *testing.T) {
		for _, id := range []string{"o1", "o3", "o3-mini", "o4-mini", "o3-2025-04-16"} {
			caps := ModelCapabilitiesForID(id)
			if !reflect.DeepEqual(caps.SupportedReasoningEfforts, []string{"low", "medium", "high"}) {
				t.Errorf("%s: efforts = %v, want [low medium high]", id, caps.SupportedReasoningEfforts)
			}
			if caps.SupportsNonReasoningParameters || caps.SupportsConfigurationUpdate {
				t.Errorf("%s: non-reasoning params and config updates should be false: %+v", id, caps)
			}
			if !caps.SupportsChatFunctionToolsWithReasoning || !caps.SupportsPromptCacheRetention {
				t.Errorf("%s: expected chat tools with reasoning and prompt cache retention: %+v", id, caps)
			}
		}
	})

	t.Run("gpt-5.4, gpt-5.5, gpt-5.5-mini, gpt-5.6-codex capabilities", func(t *testing.T) {
		for _, id := range []string{"gpt-5.4", "gpt-5.5"} {
			caps := ModelCapabilitiesForID(id)
			if caps.SupportsChatFunctionToolsWithReasoning {
				t.Errorf("%s: SupportsChatFunctionToolsWithReasoning should be false", id)
			}
			if !caps.SupportsNonReasoningParameters {
				t.Errorf("%s: SupportsNonReasoningParameters should be true", id)
			}
			if caps.SupportsConfigurationUpdate {
				t.Errorf("%s: SupportsConfigurationUpdate should be false", id)
			}
			if !caps.SupportsPromptCacheRetention {
				t.Errorf("%s: SupportsPromptCacheRetention should be true", id)
			}
			if !reflect.DeepEqual(caps.SupportedReasoningEfforts, []string{"none", "low", "medium", "high", "xhigh"}) {
				t.Errorf("%s: efforts = %v", id, caps.SupportedReasoningEfforts)
			}
		}

		mini := ModelCapabilitiesForID("gpt-5.5-mini")
		if mini.SupportsNonReasoningParameters {
			t.Errorf("gpt-5.5-mini: SupportsNonReasoningParameters should be false")
		}
		if !reflect.DeepEqual(mini.SupportedReasoningEfforts, []string{"low", "medium", "high", "xhigh", "max"}) {
			t.Errorf("gpt-5.5-mini: efforts = %v (upstream unknownReasoningModel)", mini.SupportedReasoningEfforts)
		}

		codex := ModelCapabilitiesForID("gpt-5.6-codex")
		if codex.SupportsNonReasoningParameters {
			t.Errorf("gpt-5.6-codex: SupportsNonReasoningParameters should be false")
		}
		if !reflect.DeepEqual(codex.SupportedReasoningEfforts, []string{"low", "medium", "high", "xhigh", "max"}) {
			t.Errorf("gpt-5.6-codex: efforts = %v", codex.SupportedReasoningEfforts)
		}
	})

	t.Run("configuration updates for gpt-5.6 family and gpt-6+", func(t *testing.T) {
		for _, id := range []string{"gpt-5.6", "gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra", "global.openai.gpt-5.6", "GPT-5.6-SOL", "gpt-6-astra", "gpt-7"} {
			if !ModelCapabilitiesForID(id).SupportsConfigurationUpdate {
				t.Errorf("%s: SupportsConfigurationUpdate should be true", id)
			}
		}
		for _, id := range []string{"gpt-5.5", "gpt-5.4", "gpt-5.2", "gpt-5", "gpt-4o", "o3"} {
			if ModelCapabilitiesForID(id).SupportsConfigurationUpdate {
				t.Errorf("%s: SupportsConfigurationUpdate should be false", id)
			}
		}
	})

	t.Run("SupportsPromptCacheRetention catalog vs gpt-6+", func(t *testing.T) {
		for _, id := range []string{"gpt-4o", "gpt-4.1", "o1", "o3", "gpt-5", "gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-5.6-sol"} {
			if !ModelCapabilitiesForID(id).SupportsPromptCacheRetention {
				t.Errorf("%s: SupportsPromptCacheRetention should be true", id)
			}
		}
		for _, id := range []string{"gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra", "gpt-6-astra", "gpt-7", "GPT-6-SOL"} {
			if ModelCapabilitiesForID(id).SupportsPromptCacheRetention {
				t.Errorf("%s: SupportsPromptCacheRetention should be false", id)
			}
		}
	})

	t.Run("LogprobsRequireNonReasoning matches contract", func(t *testing.T) {
		falseModels := []string{
			"gpt-4o", "gpt-4.1", "gpt-3.5-turbo", "custom-model",
			"gpt-5-chat-latest", "gpt-5.1-chat-latest", "gpt-5.2-chat-latest", "gpt-5.3-chat-latest",
			"gpt-5.1-codex", "gpt-5.2-codex", "gpt-5.3-codex", "gpt-5.2-codex-2026-01-01",
		}
		for _, id := range falseModels {
			if ModelCapabilitiesForID(id).LogprobsRequireNonReasoning {
				t.Errorf("%s: LogprobsRequireNonReasoning should be false", id)
			}
		}
		trueModels := []string{
			"gpt-5", "gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-5-pro",
			"gpt-6-sol", "gpt-6-astra", "o3",
		}
		for _, id := range trueModels {
			if !ModelCapabilitiesForID(id).LogprobsRequireNonReasoning {
				t.Errorf("%s: LogprobsRequireNonReasoning should be true", id)
			}
		}
	})

	t.Run("SupportsNonReasoningParameters rejects pro, chat-latest, unsupported codex, GPT-6 astra", func(t *testing.T) {
		falseModels := []string{
			"gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro",
			"gpt-5-codex", "gpt-5.2-codex", "gpt-5.6-codex",
			"gpt-5-chat-latest", "gpt-5.1-chat-latest", "gpt-5.5-mini",
			"gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra",
		}
		for _, id := range falseModels {
			if ModelCapabilitiesForID(id).SupportsNonReasoningParameters {
				t.Errorf("%s: SupportsNonReasoningParameters should be false", id)
			}
		}
	})
}
