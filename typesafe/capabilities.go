package typesafe

import "slices"

// Known TypeSafe AI decision model IDs.
const (
	ModelJev113     = "jev-1.13.0"
	ModelJev114     = "jev-1.14.0"
	ModelJev116     = "jev-1.16.0"
	ModelJevLatest  = "jev-latest"
	ModelJevPreview = "jev-preview"
)

const modelCapabilitiesProvider = "typesafe-ai"

var knownDecisionModelIDs = []string{
	ModelJev113,
	ModelJev114,
	ModelJev116,
	ModelJevLatest,
	ModelJevPreview,
}

var knownDecisionModelDescriptions = map[string]string{
	ModelJev113:     "Jev 1.13 release.",
	ModelJev114:     "Jev 1.14 release.",
	ModelJev116:     "Jev 1.16 long-term support (LTSafe) release.",
	ModelJevLatest:  "Alias for the latest stable release.",
	ModelJevPreview: "Alias for the latest release, including previews.",
}

// KnownDecisionModelIDs returns a fresh slice of all known TypeSafe AI
// decision model IDs in catalog order.
func KnownDecisionModelIDs() []string {
	return slices.Clone(knownDecisionModelIDs)
}

// SupportStatus describes whether a capability or provider option is supported.
type SupportStatus string

const (
	SupportSupported   SupportStatus = "supported"
	SupportUnsupported SupportStatus = "unsupported"
	SupportUnknown     SupportStatus = "unknown"
	SupportConditional SupportStatus = "conditional"
)

// QuestionTypeCapabilities reports which decision question types a model supports.
type QuestionTypeCapabilities struct {
	Choice  bool
	Score   bool
	Boolean bool
	Box     bool
}

// SupportedTypes returns the supported QuestionType values in deterministic
// order: choice, score, boolean, box.
func (q QuestionTypeCapabilities) SupportedTypes() []QuestionType {
	out := make([]QuestionType, 0, 4)
	if q.Choice {
		out = append(out, QuestionTypeChoice)
	}
	if q.Score {
		out = append(out, QuestionTypeScore)
	}
	if q.Boolean {
		out = append(out, QuestionTypeBoolean)
	}
	if q.Box {
		out = append(out, QuestionTypeBox)
	}
	return out
}

// InputCapabilities reports which non-text input modalities a model supports.
type InputCapabilities struct {
	Image bool
}

// ProviderOptionSupport describes support for a TypeSafe AI provider option.
type ProviderOptionSupport struct {
	Description string
	Support     SupportStatus
	Condition   string
}

// DecisionProviderOptionCapabilities describes support for TypeSafe AI
// decision provider options.
type DecisionProviderOptionCapabilities struct {
	LongContext     ProviderOptionSupport
	Reference       ProviderOptionSupport
	InsertReference ProviderOptionSupport
}

// DecisionCapabilities describes the capabilities of a TypeSafe AI decision model.
type DecisionCapabilities struct {
	QuestionTypes   QuestionTypeCapabilities
	Inputs          InputCapabilities
	Reasoning       bool
	MaxOutputTokens bool
	Description     string
	ProviderOptions DecisionProviderOptionCapabilities
}

// ModelCapabilities describes the catalog metadata and capabilities for a
// TypeSafe AI model ID.
type ModelCapabilities struct {
	Provider string
	ModelID  string
	Known    bool
	Decision DecisionCapabilities
}

// ModelCapabilitiesForID returns the capability record for a TypeSafe AI model
// ID. Lookup is synchronous, performs no I/O, and safely handles unknown or
// empty model IDs.
func ModelCapabilitiesForID(modelID string) ModelCapabilities {
	description, known := knownDecisionModelDescriptions[modelID]

	longContextSupport := SupportUnknown
	if known {
		longContextSupport = SupportSupported
	}

	return ModelCapabilities{
		Provider: modelCapabilitiesProvider,
		ModelID:  modelID,
		Known:    known,
		Decision: DecisionCapabilities{
			QuestionTypes: QuestionTypeCapabilities{
				Choice:  true,
				Score:   true,
				Boolean: true,
				Box:     true,
			},
			Inputs: InputCapabilities{
				Image: true,
			},
			Reasoning:       false,
			MaxOutputTokens: false,
			Description:     description,
			ProviderOptions: DecisionProviderOptionCapabilities{
				LongContext: ProviderOptionSupport{
					Description: "Enable experimental long context mode with 262k tokens per request and per question; slower and less accurate than default mode.",
					Support:     longContextSupport,
				},
				Reference: ProviderOptionSupport{
					Description: "Image file parts only: asset reference used to place the image in state, instructions, or criteria. Defaults to a generated unique ID.",
					Support:     SupportConditional,
					Condition:   "Image file parts only; references must be nonempty and unique within a request.",
				},
				InsertReference: ProviderOptionSupport{
					Description: "Image file parts only: whether to insert the asset reference into state. False requires an explicit reference.",
					Support:     SupportConditional,
					Condition:   "Image file parts only; false requires an explicit reference.",
				},
			},
		},
	}
}
