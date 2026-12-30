package typesafe

import (
	"slices"
	"testing"
)

const (
	wantLongContextDesc     = "Enable experimental long context mode with 262k tokens per request and per question; slower and less accurate than default mode."
	wantReferenceDesc       = "Image file parts only: asset reference used to place the image in state, instructions, or criteria. Defaults to a generated unique ID."
	wantReferenceCondition  = "Image file parts only; references must be nonempty and unique within a request."
	wantInsertReferenceDesc = "Image file parts only: whether to insert the asset reference into state. False requires an explicit reference."
	wantInsertReferenceCond = "Image file parts only; false requires an explicit reference."
)

func TestKnownDecisionModelIDs(t *testing.T) {
	want := []string{
		ModelJev113,
		ModelJev114,
		ModelJev116,
		ModelJevLatest,
		ModelJevPreview,
	}

	got := KnownDecisionModelIDs()
	if !slices.Equal(got, want) {
		t.Fatalf("KnownDecisionModelIDs() = %v, want %v", got, want)
	}

	// Mutating the returned slice must not affect subsequent calls.
	got[0] = "mutated"
	got = append(got, "extra")
	_ = got

	again := KnownDecisionModelIDs()
	if !slices.Equal(again, want) {
		t.Fatalf("KnownDecisionModelIDs() after mutation = %v, want %v", again, want)
	}
}

func TestModelCapabilitiesForIDKnownModels(t *testing.T) {
	tests := []struct {
		modelID     string
		description string
	}{
		{modelID: ModelJev113, description: "Jev 1.13 release."},
		{modelID: ModelJev114, description: "Jev 1.14 release."},
		{modelID: ModelJev116, description: "Jev 1.16 long-term support (LTSafe) release."},
		{modelID: ModelJevLatest, description: "Alias for the latest stable release."},
		{modelID: ModelJevPreview, description: "Alias for the latest release, including previews."},
	}

	for _, tc := range tests {
		t.Run(tc.modelID, func(t *testing.T) {
			caps := ModelCapabilitiesForID(tc.modelID)

			if caps.Provider != "typesafe-ai" {
				t.Errorf("Provider = %q, want %q", caps.Provider, "typesafe-ai")
			}
			if caps.ModelID != tc.modelID {
				t.Errorf("ModelID = %q, want %q", caps.ModelID, tc.modelID)
			}
			if !caps.Known {
				t.Errorf("Known = false, want true")
			}
			if caps.Decision.Description != tc.description {
				t.Errorf("Decision.Description = %q, want %q", caps.Decision.Description, tc.description)
			}

			assertCommonDecisionCapabilities(t, caps.Decision, SupportSupported)
		})
	}
}

func TestModelCapabilitiesForIDUnknownModels(t *testing.T) {
	for _, modelID := range []string{"jev-future", "", "custom-model"} {
		name := modelID
		if name == "" {
			name = "empty"
		}
		t.Run(name, func(t *testing.T) {
			caps := ModelCapabilitiesForID(modelID)

			if caps.Provider != "typesafe-ai" {
				t.Errorf("Provider = %q, want %q", caps.Provider, "typesafe-ai")
			}
			if caps.ModelID != modelID {
				t.Errorf("ModelID = %q, want %q", caps.ModelID, modelID)
			}
			if caps.Known {
				t.Errorf("Known = true, want false")
			}
			if caps.Decision.Description != "" {
				t.Errorf("Decision.Description = %q, want empty string", caps.Decision.Description)
			}

			assertCommonDecisionCapabilities(t, caps.Decision, SupportUnknown)
		})
	}
}

func TestQuestionTypeCapabilitiesSupportedTypes(t *testing.T) {
	model := TypeSafeAI.DecisionModel(ModelJev116)
	caps := ModelCapabilitiesForID(ModelJev116)

	if got, want := caps.Decision.QuestionTypes.SupportedTypes(), model.SupportedQuestionTypes(); !slices.Equal(got, want) {
		t.Fatalf("QuestionTypes.SupportedTypes() = %v, want %v (DecisionModel.SupportedQuestionTypes())", got, want)
	}

	subsets := []struct {
		name string
		caps QuestionTypeCapabilities
		want []QuestionType
	}{
		{
			name: "none",
			caps: QuestionTypeCapabilities{},
			want: []QuestionType{},
		},
		{
			name: "choice_and_box",
			caps: QuestionTypeCapabilities{Choice: true, Box: true},
			want: []QuestionType{QuestionTypeChoice, QuestionTypeBox},
		},
		{
			name: "score_and_boolean",
			caps: QuestionTypeCapabilities{Score: true, Boolean: true},
			want: []QuestionType{QuestionTypeScore, QuestionTypeBoolean},
		},
	}

	for _, tc := range subsets {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.caps.SupportedTypes(); !slices.Equal(got, tc.want) {
				t.Errorf("SupportedTypes() = %v, want %v", got, tc.want)
			}
		})
	}
}

func assertCommonDecisionCapabilities(t *testing.T, decision DecisionCapabilities, wantLongContextSupport SupportStatus) {
	t.Helper()

	wantQT := QuestionTypeCapabilities{
		Choice:  true,
		Score:   true,
		Boolean: true,
		Box:     true,
	}
	if decision.QuestionTypes != wantQT {
		t.Errorf("Decision.QuestionTypes = %+v, want %+v", decision.QuestionTypes, wantQT)
	}
	if !decision.Inputs.Image {
		t.Errorf("Decision.Inputs.Image = false, want true")
	}
	if decision.Reasoning {
		t.Errorf("Decision.Reasoning = true, want false")
	}
	if decision.MaxOutputTokens {
		t.Errorf("Decision.MaxOutputTokens = true, want false")
	}

	wantLongContext := ProviderOptionSupport{
		Description: wantLongContextDesc,
		Support:     wantLongContextSupport,
	}
	if decision.ProviderOptions.LongContext != wantLongContext {
		t.Errorf("Decision.ProviderOptions.LongContext = %+v, want %+v", decision.ProviderOptions.LongContext, wantLongContext)
	}

	wantReference := ProviderOptionSupport{
		Description: wantReferenceDesc,
		Support:     SupportConditional,
		Condition:   wantReferenceCondition,
	}
	if decision.ProviderOptions.Reference != wantReference {
		t.Errorf("Decision.ProviderOptions.Reference = %+v, want %+v", decision.ProviderOptions.Reference, wantReference)
	}

	wantInsertReference := ProviderOptionSupport{
		Description: wantInsertReferenceDesc,
		Support:     SupportConditional,
		Condition:   wantInsertReferenceCond,
	}
	if decision.ProviderOptions.InsertReference != wantInsertReference {
		t.Errorf("Decision.ProviderOptions.InsertReference = %+v, want %+v", decision.ProviderOptions.InsertReference, wantInsertReference)
	}
}
