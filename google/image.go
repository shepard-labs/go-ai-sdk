package google

import (
	"context"
	"encoding/base64"
	"maps"
	"strings"
)

// googleImageModelsWithFileInputSupport matches upstream
// googleImageModelsWithFileInputSupport in google-image-model.ts.
var googleImageModelsWithFileInputSupport = map[string]bool{
	"gemini-2.5-flash-image":         true,
	"gemini-3-pro-image-preview":     true,
	"gemini-3.1-flash-image-preview": true,
	"gemini-nano-banana-2.1":         true,
	"gemini-nano-banana-3":           true,
}

// googleImageModel implements the Google Generative AI image model interface.
//
// DoGenerate delegates Gemini image models (`gemini-*`) to a LanguageModel with
// responseModalities: ["IMAGE"]. Non-Gemini image models (such as Imagen) are
// rejected because Google shut down the Imagen API.
type googleImageModel struct {
	provider *googleProvider
	modelID  string
	settings ImageModelSettings
}

// ModelID returns the model's ID string.
func (m *googleImageModel) ModelID() string { return m.modelID }

// Provider returns the provider name suffix.
func (m *googleImageModel) Provider() string { return m.provider.name + ".image" }

// MaxImagesPerCall returns the maximum number of images per call (default 1).
// An explicit [ImageModelSettings.MaxImagesPerCall] overrides the default.
func (m *googleImageModel) MaxImagesPerCall() int {
	if m.settings.MaxImagesPerCall != nil {
		return *m.settings.MaxImagesPerCall
	}
	return 1
}

// SupportsFileInputs reports whether the model explicitly advertises file input
// support for image editing. Returns nil when unknown.
func (m *googleImageModel) SupportsFileInputs() *bool {
	if googleImageModelsWithFileInputSupport[m.modelID] {
		return new(true)
	}
	return nil
}

// SupportsMaskInputs reports whether the model advertises mask input support.
// Gemini image models with file input support explicitly reject mask inputs.
func (m *googleImageModel) SupportsMaskInputs() *bool {
	if googleImageModelsWithFileInputSupport[m.modelID] {
		return new(false)
	}
	return nil
}

// DoGenerate delegates a Gemini image generation call to a [LanguageModel] with
// responseModalities set to ["IMAGE"] and extracts image data from the model's
// inlineData parts. Non-`gemini-*` model IDs are rejected.
func (m *googleImageModel) DoGenerate(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if !isGeminiImageModel(m.modelID) {
		return nil, UnsupportedFunctionalityError{
			Functionality: "Google image models other than Gemini are no longer supported. Use a model ID that starts with `gemini-`.",
		}
	}
	if opts.Mask != nil {
		return nil, UnsupportedFunctionalityError{
			Functionality: "image editing via mask is not supported for Gemini image models",
		}
	}

	rawOpts := cloneProviderOptions(opts.ProviderOptions)
	vertexLike := isVertexLike(m.provider.baseURL, m.provider.useVertexAIHeaders, rawOpts)
	lmOpts, warnings, err := buildImageGenerateOptions(opts, rawOpts, vertexLike)
	if err != nil {
		return nil, err
	}

	lm := m.provider.languageModel(m.modelID)
	result, err := lm.DoGenerate(ctx, lmOpts)
	if err != nil {
		return nil, err
	}
	warnings = append(warnings, result.Warnings...)

	images, imageMetadata := extractImageInlineData(result.Content)

	providerMetadata := result.ProviderMetadata
	if providerMetadata == nil {
		providerMetadata = ProviderMetadata{}
	}
	gm, ok := providerMetadata["google"].(map[string]any)
	if !ok {
		gm = map[string]any{}
		providerMetadata["google"] = gm
	}
	if result.FinishReason.Raw != "" {
		gm["finishReason"] = result.FinishReason.Raw
	} else {
		gm["finishReason"] = nil
	}
	imageMetas := make([]map[string]any, len(imageMetadata))
	for i, entry := range imageMetadata {
		if entry == nil {
			imageMetas[i] = map[string]any{}
			continue
		}
		imageMetas[i] = entry
	}
	gm["images"] = imageMetas

	return &ImageGenerateResult{
		Images:           images,
		Warnings:         warnings,
		ProviderMetadata: providerMetadata,
		Request:          result.Request,
		Response:         result.Response,
	}, nil
}

// buildImageGenerateOptions constructs the delegated [GenerateOptions] for a
// Gemini image call. It strips googleSearch, responseModalities, and
// imageConfig from the merged google namespace, forces
// responseModalities: ["IMAGE"], and merges user imageConfig with top-level
// opts.AspectRatio (top-level aspectRatio takes precedence).
func buildImageGenerateOptions(opts ImageGenerateOptions, rawOpts ProviderOptions, vertexLike bool) (GenerateOptions, []Warning, error) {
	var warnings []Warning
	if opts.Size != "" {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "size",
			Details: "Gemini image models do not accept a size parameter; use aspectRatio or providerOptions.google.imageConfig.imageSize instead.",
		})
	}

	merged := mergeGoogleNamespaces(rawOpts, vertexLike)
	imageOpts, recognizedKeys := imageModelOptionsFromProviderOptions(merged)

	passthroughGoogle := maps.Clone(merged)
	if passthroughGoogle == nil {
		passthroughGoogle = map[string]any{}
	}
	for _, k := range recognizedKeys {
		delete(passthroughGoogle, k)
	}
	delete(passthroughGoogle, "responseModalities")
	delete(passthroughGoogle, "imageConfig")
	passthroughGoogle["responseModalities"] = []string{"IMAGE"}
	if ic := buildImageConfig(merged["imageConfig"], opts.AspectRatio); ic != nil {
		passthroughGoogle["imageConfig"] = ic
	}

	lmProviderOptions := ProviderOptions{}
	if vertexLike {
		if v, ok := rawOpts["googleVertex"]; ok {
			lmProviderOptions["googleVertex"] = maps.Clone(v)
		}
		if v, ok := rawOpts["vertex"]; ok {
			lmProviderOptions["vertex"] = maps.Clone(v)
		}
	}
	lmProviderOptions["google"] = passthroughGoogle

	userContents, fileWarnings, err := buildImagePromptContents(opts)
	if err != nil {
		return GenerateOptions{}, warnings, err
	}
	warnings = append(warnings, fileWarnings...)

	lmOpts := GenerateOptions{
		Messages:        []Message{UserMessage{Content: userContents}},
		Seed:            opts.Seed,
		Headers:         cloneHeader(opts.Headers),
		ProviderOptions: lmProviderOptions,
	}

	if imageOpts.GoogleSearch != nil {
		lmOpts.Tools = []Tool{{
			Type:       "provider",
			ID:         "google.google_search",
			Name:       "google_search",
			ArgsSchema: *imageOpts.GoogleSearch,
		}}
	}

	return lmOpts, warnings, nil
}

// buildImageConfig clones userImageConfig (if it is a map[string]any) and
// applies top-level aspectRatio with precedence over userImageConfig.aspectRatio.
// Returns nil when neither userImageConfig nor aspectRatio is provided.
func buildImageConfig(userImageConfig any, aspectRatio string) map[string]any {
	var out map[string]any
	if m, ok := userImageConfig.(map[string]any); ok {
		out = maps.Clone(m)
	} else if aspectRatio == "" {
		return nil
	}
	if aspectRatio != "" {
		if out == nil {
			out = map[string]any{}
		}
		out["aspectRatio"] = aspectRatio
	}
	return out
}

// buildImagePromptContents assembles the user prompt's content parts from
// the text prompt and the input files. URL files become image fileData parts
// with mediaType "image/*"; data/base64 files become image inlineData parts.
func buildImagePromptContents(opts ImageGenerateOptions) ([]UserContent, []Warning, error) {
	var contents []UserContent
	if opts.Prompt != "" {
		contents = append(contents, TextContent{Text: opts.Prompt})
	}
	for _, f := range opts.Files {
		uc, err := imageFileToUserContent(f)
		if err != nil {
			return nil, nil, err
		}
		contents = append(contents, uc)
	}
	return contents, nil, nil
}

// imageFileToUserContent converts an [ImageFile] into a [UserContent] for
// embedding into the LanguageModel prompt. URL/reference files become
// [ImageContent] with fileData (mime "image/*"); data files become
// [ImageContent] with inlineData (base64 of the bytes).
func imageFileToUserContent(f ImageFile) (UserContent, error) {
	mediaType := f.MediaType
	if mediaType == "" {
		mediaType = "image/*"
	}
	switch f.Type {
	case "url", "reference":
		return ImageContent{
			Source: ImageSource{Type: f.Type, MediaType: mediaType, URL: f.URL},
		}, nil
	case "data":
		return ImageContent{
			Source: ImageSource{Type: "data", MediaType: mediaType, Data: base64.StdEncoding.EncodeToString(f.Data)},
		}, nil
	case "base64":
		if _, err := base64.StdEncoding.DecodeString(f.Base64); err != nil {
			return nil, InvalidPromptError{Message: "invalid base64 image file: " + err.Error()}
		}
		return ImageContent{
			Source: ImageSource{Type: "data", MediaType: mediaType, Data: f.Base64},
		}, nil
	default:
		return nil, UnsupportedFunctionalityError{
			Functionality: "unsupported image file type " + f.Type,
		}
	}
}

// extractImageInlineData walks a slice of [Content] and returns the base64
// payload of every inline-data part whose media type starts with "image/".
// The returned metadata slice mirrors the image list, one entry per image,
// carrying the image's mediaType. Parts without an image media type are
// skipped.
func extractImageInlineData(contents []Content) ([]string, []map[string]any) {
	var images []string
	var metas []map[string]any
	for _, c := range contents {
		img, ok := c.(ImageContent)
		if !ok {
			continue
		}
		if img.Source.Type != "data" {
			continue
		}
		if !strings.HasPrefix(img.Source.MediaType, "image/") {
			continue
		}
		images = append(images, img.Source.Data)
		metas = append(metas, map[string]any{"mimeType": img.Source.MediaType})
	}
	return images, metas
}

// imageModelOptionsFromProviderOptions parses the typed [ImageModelOptions]
// view out of the merged google provider-options namespace. Only googleSearch
// is recognized; Imagen-only options (personGeneration, top-level aspectRatio)
// were removed in @ai-sdk/google f607a129.
func imageModelOptionsFromProviderOptions(merged map[string]any) (ImageModelOptions, []string) {
	out := ImageModelOptions{}
	var recognized []string
	if v, ok := merged["googleSearch"]; ok {
		if args, ok := googleSearchArgsFromAny(v); ok {
			out.GoogleSearch = &args
			recognized = append(recognized, "googleSearch")
		}
	}
	return out, recognized
}

// googleSearchArgsFromAny coerces an arbitrary value to [GoogleSearchArgs].
// Returns (zero, false) when the value is not a map[string]any.
func googleSearchArgsFromAny(v any) (GoogleSearchArgs, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return GoogleSearchArgs{}, false
	}
	var out GoogleSearchArgs
	if raw, ok := m["searchTypes"]; ok {
		if sm, ok := raw.(map[string]any); ok {
			t := &GoogleSearchTypes{}
			if w, ok := sm["webSearch"].(map[string]any); ok {
				t.WebSearch = w
			}
			if i, ok := sm["imageSearch"].(map[string]any); ok {
				t.ImageSearch = i
			}
			if t.WebSearch != nil || t.ImageSearch != nil {
				out.SearchTypes = t
			}
		}
	}
	if raw, ok := m["timeRangeFilter"]; ok {
		if tm, ok := raw.(map[string]any); ok {
			f := &TimeRangeFilter{}
			if s, ok := tm["startTime"].(string); ok {
				f.StartTime = s
			}
			if s, ok := tm["endTime"].(string); ok {
				f.EndTime = s
			}
			if f.StartTime != "" || f.EndTime != "" {
				out.TimeRangeFilter = f
			}
		}
	}
	return out, true
}

// isGeminiImageModel reports whether modelID starts with the "gemini-" prefix,
// matching upstream google-image-model.ts.
func isGeminiImageModel(modelID string) bool {
	return strings.HasPrefix(modelID, "gemini-")
}
