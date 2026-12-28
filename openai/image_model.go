package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/netip"
	"net/textproto"
	"net/url"
	"path"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/shepard-labs/go-ai-sdk/openaicompatible"
)

const maxImageDownloadBytes = 32 << 20 // 32 MiB cap for untrusted URL downloads

var markupDataURLPattern = regexp.MustCompile(`(?s)^data:([^;,]*)(;base64)?,(.*)$`)

// openaiImageModel implements ImageModel.
type openaiImageModel struct {
	provider *openaiProvider
	modelID  string
}

func newImageModel(p *openaiProvider, modelID string) ImageModel {
	return &openaiImageModel{provider: p, modelID: modelID}
}

func (m *openaiImageModel) ModelID() string  { return m.modelID }
func (m *openaiImageModel) Provider() string { return "openai.image" }

// MaxImagesPerCall is per-model: dall-e-3 = 1, others = 10.
func (m *openaiImageModel) MaxImagesPerCall() int {
	if m.modelID == "dall-e-3" {
		return 1
	}
	return 10
}

func (m *openaiImageModel) DoGenerate(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if len(opts.Files) > 0 {
		return m.doEdit(ctx, opts)
	}
	return m.doGenerateImages(ctx, opts)
}

// hasDefaultResponseFormat returns true for model families that always
// return b64_json and ignore the response_format field.
func hasDefaultResponseFormat(modelID string) bool {
	return isGptImageFamily(modelID)
}

// gptImageVersionParts parses an anchored "gpt-image-<major>[.<minor>]" prefix
// out of a model ID, ignoring case and any trailing suffix ("-mini",
// date snapshots). It reports ok=false for non gpt-image IDs.
func gptImageVersionParts(modelID string) (major, minor int, ok bool) {
	rest, found := strings.CutPrefix(strings.ToLower(modelID), "gpt-image-")
	if !found {
		return 0, 0, false
	}
	i := 0
	for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
		i++
	}
	if i == 0 {
		return 0, 0, false
	}
	for _, c := range rest[:i] {
		major = major*10 + int(c-'0')
	}
	if i < len(rest) && rest[i] == '.' {
		j := i + 1
		for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
			j++
		}
		for _, c := range rest[i+1 : j] {
			minor = minor*10 + int(c-'0')
		}
	}
	return major, minor, true
}

// gptImageVersion parses an anchored "gpt-image-<major>[.<minor>]" prefix
// out of a model ID, returning the major version. It reports ok=false for
// non gpt-image IDs.
func gptImageVersion(modelID string) (major int, ok bool) {
	major, _, ok = gptImageVersionParts(modelID)
	return major, ok
}

// gptImageSupportsHighQuality reports whether the model accepts the extended
// "xhigh" and "max" quality levels (GPT Image 2.5 and newer, plus flare/sunburst
// variants).
func gptImageSupportsHighQuality(modelID string) bool {
	if major, minor, ok := gptImageVersionParts(modelID); ok {
		return major > 2 || (major == 2 && minor >= 5)
	}
	lower := strings.ToLower(modelID)
	return strings.Contains(lower, "-flare") || strings.Contains(lower, "-sunburst")
}

// isGptImageFamily reports anchored gpt-image-<version> membership, so
// future versions (gpt-image-3+) classify the same as current ones. The
// chatgpt-image-* models share the gpt-image API surface (and the default
// b64_json response format in hasDefaultResponseFormat), so they classify
// here too.
func isGptImageFamily(modelID string) bool {
	if _, ok := gptImageVersion(modelID); ok {
		return true
	}
	return strings.HasPrefix(strings.ToLower(modelID), "chatgpt-image-")
}

func (m *openaiImageModel) doGenerateImages(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	po := opts.ProviderOptions["openai"]
	n, err := resolveImageN(opts, po)
	if err != nil {
		return nil, err
	}
	if err := validateImageProviderOptions(m.modelID, po, false); err != nil {
		return nil, err
	}
	outputFormat, _ := po["outputFormat"].(string)
	if outputFormat == "svg" && n > 1 {
		return nil, invalidSVGImageCountError()
	}
	body := map[string]any{
		"model":  m.modelID,
		"prompt": opts.Prompt,
		"n":      n,
	}
	if opts.Size != "" {
		body["size"] = opts.Size
	}
	// Models without a default format return URLs unless response_format is
	// sent, which would silently flip Images[] from base64 to URLs; default
	// to b64_json (conscious deviation from omitting the field) and let an
	// explicit responseFormat:"url" provider option opt into URL responses.
	// Models with a default format ignore the field, so it is omitted.
	if !hasDefaultResponseFormat(m.modelID) {
		responseFormat := "b64_json"
		if v, ok := po["responseFormat"].(string); ok && v != "" {
			responseFormat = v
		}
		body["response_format"] = responseFormat
	}
	var warnings []Warning
	if _, has := po["aspectRatio"]; has {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "aspectRatio", Message: "aspectRatio is not supported by the OpenAI image API"})
	}
	if _, has := po["seed"]; has {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "seed", Message: "seed is not supported by the OpenAI image API"})
	}
	if quality, ok := po["quality"].(string); ok && quality != "" {
		body["quality"] = quality
	}
	if style, ok := po["style"].(string); ok && style != "" {
		body["style"] = style
	}
	if background, ok := po["background"].(string); ok && background != "" {
		body["background"] = background
	}
	if outputFormat != "" {
		body["output_format"] = outputFormat
	}
	if ocRaw, has := po["outputCompression"]; has {
		oc, _ := imageOptionInt(ocRaw)
		body["output_compression"] = oc
	}
	if mod, ok := po["moderation"].(string); ok && mod != "" {
		body["moderation"] = mod
	}
	if complexity, ok := po["complexity"].(string); ok && complexity != "" {
		body["complexity"] = complexity
	}
	if safetyID, ok := po["safetyIdentifier"].(string); ok {
		body["safety_identifier"] = safetyID
	}
	if fcRaw, has := po["frameCount"]; has {
		fc, _ := imageOptionInt(fcRaw)
		body["frame_count"] = fc
	}
	if fdmRaw, has := po["frameDurationMs"]; has {
		fdm, _ := imageOptionInt(fdmRaw)
		body["frame_duration_ms"] = fdm
	}
	if svgRaw, has := po["svg"]; has && svgRaw != nil {
		if svgBody := mapSVGOption(svgRaw); len(svgBody) > 0 {
			body["svg"] = svgBody
		}
	}
	if user, ok := po["user"].(string); ok {
		body["user"] = user
	}
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := m.provider.executeJSON(ctx, endpointImageGenerations, encoded, opts.Headers)
	if err != nil {
		return nil, err
	}
	result, err := m.parseImageResponse(resp.Body, encoded, outputFormat)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(result.Warnings, warnings...)
	return result, nil
}

type imagePartPayload struct {
	data        []byte
	filename    string
	contentType string
}

func (m *openaiImageModel) doEdit(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	if len(opts.Files) == 0 {
		return nil, InvalidPromptError{Message: "image edit requires at least one file in opts.Files"}
	}
	po := opts.ProviderOptions["openai"]
	n, err := resolveImageN(opts, po)
	if err != nil {
		return nil, err
	}
	// Pre-flight validate all options before any URL download or HTTP request.
	if err := validateImageProviderOptions(m.modelID, po, true); err != nil {
		return nil, err
	}
	markup, _ := po["markup"].(string)
	if markup != "" && opts.Mask != nil {
		return nil, InvalidPromptError{Message: "`markup` cannot be combined with `mask`."}
	}
	outputFormat, _ := po["outputFormat"].(string)
	if outputFormat == "svg" && n > 1 {
		return nil, invalidSVGImageCountError()
	}

	// Resolve/download files, mask, and markup once up front so retries of
	// executeMultipart never re-download untrusted URLs.
	imageParts := make([]imagePartPayload, len(opts.Files))
	for i, f := range opts.Files {
		data, name, ct, err := m.loadImageInput(ctx, f)
		if err != nil {
			return nil, err
		}
		imageParts[i] = imagePartPayload{data: data, filename: name, contentType: ct}
	}
	var maskPart *imagePartPayload
	if opts.Mask != nil {
		data, name, ct, err := m.loadImageInput(ctx, *opts.Mask)
		if err != nil {
			return nil, err
		}
		maskPart = &imagePartPayload{data: data, filename: name, contentType: ct}
	}
	var markupPart *imagePartPayload
	if markup != "" {
		data, name, ct, err := m.loadMarkup(ctx, markup)
		if err != nil {
			return nil, err
		}
		markupPart = &imagePartPayload{data: data, filename: name, contentType: ct}
	}

	ocVal, hasOC := 0, false
	if ocRaw, has := po["outputCompression"]; has {
		ocVal, hasOC = imageOptionInt(ocRaw)
	}

	var warnings []Warning
	if _, has := po["aspectRatio"]; has {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "aspectRatio", Message: "aspectRatio is not supported by the OpenAI image API"})
	}
	if _, has := po["seed"]; has {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "seed", Message: "seed is not supported by the OpenAI image API"})
	}

	build := func(w *multipart.Writer) error {
		if err := w.WriteField("model", m.modelID); err != nil {
			return err
		}
		if err := w.WriteField("prompt", opts.Prompt); err != nil {
			return err
		}
		if err := w.WriteField("n", strconv.Itoa(n)); err != nil {
			return err
		}
		if opts.Size != "" {
			if err := w.WriteField("size", opts.Size); err != nil {
				return err
			}
		}
		// Models without a default format default to b64_json (see
		// doGenerateImages); models with a default format ignore the field.
		if !hasDefaultResponseFormat(m.modelID) {
			responseFormat := "b64_json"
			if v, ok := po["responseFormat"].(string); ok && v != "" {
				responseFormat = v
			}
			if err := w.WriteField("response_format", responseFormat); err != nil {
				return err
			}
		}
		formField := "image"
		if len(imageParts) > 1 {
			formField = "image[]"
		}
		for _, p := range imageParts {
			if err := writeMultipartFile(w, formField, p.filename, p.contentType, p.data); err != nil {
				return err
			}
		}
		if maskPart != nil {
			if err := writeMultipartFile(w, "mask", maskPart.filename, maskPart.contentType, maskPart.data); err != nil {
				return err
			}
		}
		if markupPart != nil {
			if err := writeMultipartFile(w, "markup", markupPart.filename, markupPart.contentType, markupPart.data); err != nil {
				return err
			}
		}
		if fidelity, ok := po["inputFidelity"].(string); ok && fidelity != "" {
			if err := w.WriteField("input_fidelity", fidelity); err != nil {
				return err
			}
		}
		if quality, ok := po["quality"].(string); ok && quality != "" {
			if err := w.WriteField("quality", quality); err != nil {
				return err
			}
		}
		if background, ok := po["background"].(string); ok && background != "" {
			if err := w.WriteField("background", background); err != nil {
				return err
			}
		}
		if outputFormat != "" {
			if err := w.WriteField("output_format", outputFormat); err != nil {
				return err
			}
		}
		if hasOC {
			if err := w.WriteField("output_compression", strconv.Itoa(ocVal)); err != nil {
				return err
			}
		}
		if complexity, ok := po["complexity"].(string); ok && complexity != "" {
			if err := w.WriteField("complexity", complexity); err != nil {
				return err
			}
		}
		if svgRaw, has := po["svg"]; has && svgRaw != nil {
			if svgMap, ok := svgRaw.(map[string]any); ok {
				if model, ok := svgMap["model"].(string); ok && model != "" {
					if err := w.WriteField("svg[model]", model); err != nil {
						return err
					}
				}
				if effort := svgReasoningEffort(svgMap); effort != "" {
					if err := w.WriteField("svg[reasoning][effort]", effort); err != nil {
						return err
					}
				}
			}
		}
		if mod, ok := po["moderation"].(string); ok && mod != "" {
			if err := w.WriteField("moderation", mod); err != nil {
				return err
			}
		}
		if user, ok := po["user"].(string); ok {
			if err := w.WriteField("user", user); err != nil {
				return err
			}
		}
		if safetyID, ok := po["safetyIdentifier"].(string); ok {
			if err := w.WriteField("safety_identifier", safetyID); err != nil {
				return err
			}
		}
		return nil
	}
	resp, err := m.provider.executeMultipart(ctx, endpointImageEdits, opts.Headers, build)
	if err != nil {
		return nil, err
	}
	result, err := m.parseImageResponse(resp.Body, nil, outputFormat)
	if err != nil {
		return nil, err
	}
	result.Warnings = append(result.Warnings, warnings...)
	return result, nil
}

// validateImageQuality enforces per-model quality enum.
func validateImageQuality(modelID, q string) error {
	switch {
	case modelID == "dall-e-3":
		if q != "standard" && q != "hd" {
			return InvalidPromptError{Message: fmt.Sprintf("dall-e-3 quality must be standard|hd, got %q", q)}
		}
	case modelID == "dall-e-2":
		if q != "standard" && q != "hd" {
			return InvalidPromptError{Message: fmt.Sprintf("dall-e-2 quality must be standard|hd, got %q", q)}
		}
	case isGptImageFamily(modelID):
		switch q {
		case "low", "medium", "high", "auto":
			return nil
		case "xhigh", "max":
			if gptImageSupportsHighQuality(modelID) {
				return nil
			}
			return InvalidPromptError{Message: fmt.Sprintf("quality %q (xhigh|max) is only supported for gpt-image-2.5 and newer, got %q", q, modelID)}
		default:
			return InvalidPromptError{Message: fmt.Sprintf("gpt-image-* quality must be low|medium|high|auto, got %q", q)}
		}
	}
	return nil
}

func validateImageComplexity(c string) error {
	switch c {
	case "low", "medium", "high":
		return nil
	default:
		return InvalidPromptError{Message: fmt.Sprintf("complexity must be low|medium|high, got %q", c)}
	}
}

func validateImageSafetyIdentifier(s string) error {
	if n := utf8.RuneCountInString(s); n > 128 {
		return InvalidPromptError{Message: fmt.Sprintf("safetyIdentifier must be at most 128 characters, got %d", n)}
	}
	return nil
}

func invalidSVGImageCountError() InvalidPromptError {
	return InvalidPromptError{Message: "OpenAI SVG output only supports `n: 1` per request. Set `maxImagesPerCall: 1` in `generateImage` to generate multiple SVGs."}
}

func oneOf(s string, allowed ...string) bool {
	for _, a := range allowed {
		if s == a {
			return true
		}
	}
	return false
}

// imageStringOption reads a string option from po. The bool result reports
// whether a non-empty string is present; non-nil non-string values error.
func imageStringOption(po map[string]any, key string) (string, bool, error) {
	raw, has := po[key]
	if !has || raw == nil {
		return "", false, nil
	}
	s, ok := raw.(string)
	if !ok {
		return "", false, InvalidPromptError{Message: fmt.Sprintf("%s must be a string, got %T", key, raw)}
	}
	return s, s != "", nil
}

// validateImageProviderOptions validates provider options pre-flight (before
// any URL download or multipart execution) for the given endpoint kind.
func validateImageProviderOptions(modelID string, po map[string]any, isEdit bool) error {
	if q, ok, err := imageStringOption(po, "quality"); err != nil {
		return err
	} else if ok {
		if err := validateImageQuality(modelID, q); err != nil {
			return err
		}
	}
	if !isEdit {
		if _, ok, err := imageStringOption(po, "style"); err != nil {
			return err
		} else if ok && modelID != "dall-e-3" {
			return InvalidPromptError{Message: "style is only supported for dall-e-3"}
		}
	}
	if bg, ok, err := imageStringOption(po, "background"); err != nil {
		return err
	} else if ok {
		if !isGptImageFamily(modelID) {
			return InvalidPromptError{Message: "background is only supported for gpt-image-*"}
		}
		if !oneOf(bg, "transparent", "opaque", "auto") {
			return InvalidPromptError{Message: fmt.Sprintf("background must be transparent|opaque|auto, got %q", bg)}
		}
	}
	if format, ok, err := imageStringOption(po, "outputFormat"); err != nil {
		return err
	} else if ok {
		if !isGptImageFamily(modelID) {
			return InvalidPromptError{Message: "outputFormat is only supported for gpt-image-*"}
		}
		valid := oneOf(format, "png", "jpeg", "webp", "svg") || (!isEdit && format == "gif")
		if !valid {
			if isEdit {
				return InvalidPromptError{Message: fmt.Sprintf("outputFormat must be png|jpeg|webp|svg for edits, got %q", format)}
			}
			return InvalidPromptError{Message: fmt.Sprintf("outputFormat must be png|jpeg|webp|gif|svg for generation, got %q", format)}
		}
	}
	if ocRaw, has := po["outputCompression"]; has {
		oc, ok := imageOptionInt(ocRaw)
		if !ok || oc < 0 || oc > 100 {
			return InvalidPromptError{Message: fmt.Sprintf("outputCompression must be an integer between 0 and 100, got %v", ocRaw)}
		}
		if !isGptImageFamily(modelID) {
			return InvalidPromptError{Message: "outputCompression is only supported for gpt-image-*"}
		}
	}
	if mod, ok, err := imageStringOption(po, "moderation"); err != nil {
		return err
	} else if ok {
		if !isGptImageFamily(modelID) {
			return InvalidPromptError{Message: "moderation is only supported for gpt-image-*"}
		}
		if !oneOf(mod, "auto", "low") {
			return InvalidPromptError{Message: fmt.Sprintf("moderation must be auto|low, got %q", mod)}
		}
	}
	if complexity, ok, err := imageStringOption(po, "complexity"); err != nil {
		return err
	} else if ok {
		if err := validateImageComplexity(complexity); err != nil {
			return err
		}
	}
	if raw, has := po["safetyIdentifier"]; has && raw != nil {
		safetyID, ok := raw.(string)
		if !ok {
			return InvalidPromptError{Message: fmt.Sprintf("safetyIdentifier must be a string, got %T", raw)}
		}
		if err := validateImageSafetyIdentifier(safetyID); err != nil {
			return err
		}
	}
	if !isEdit {
		if fcRaw, has := po["frameCount"]; has {
			fc, ok := imageOptionInt(fcRaw)
			if !ok || fc < 2 || fc > 64 {
				return InvalidPromptError{Message: fmt.Sprintf("frameCount must be an integer between 2 and 64, got %v", fcRaw)}
			}
		}
		if fdmRaw, has := po["frameDurationMs"]; has {
			fdm, ok := imageOptionInt(fdmRaw)
			if !ok || fdm < 20 || fdm > 2000 {
				return InvalidPromptError{Message: fmt.Sprintf("frameDurationMs must be an integer between 20 and 2000, got %v", fdmRaw)}
			}
		}
	} else if fid, ok, err := imageStringOption(po, "inputFidelity"); err != nil {
		return err
	} else if ok {
		if !isGptImageFamily(modelID) {
			return InvalidPromptError{Message: "inputFidelity is only supported for gpt-image-*"}
		}
		if !oneOf(fid, "high", "low") {
			return InvalidPromptError{Message: fmt.Sprintf("inputFidelity must be high|low, got %q", fid)}
		}
	}
	if svgRaw, has := po["svg"]; has && svgRaw != nil {
		if svgMap, ok := svgRaw.(map[string]any); ok {
			if reasoning, ok := svgMap["reasoning"].(map[string]any); ok {
				if effRaw, has := reasoning["effort"]; has && effRaw != nil {
					eff, ok := effRaw.(string)
					if !ok {
						return InvalidPromptError{Message: fmt.Sprintf("svg.reasoning.effort must be a string, got %T", effRaw)}
					}
					if eff != "" && !oneOf(eff, "none", "minimal", "low", "medium", "high", "xhigh", "max") {
						return InvalidPromptError{Message: fmt.Sprintf("svg.reasoning.effort must be none|minimal|low|medium|high|xhigh|max, got %q", eff)}
					}
				}
			}
		}
	}
	return nil
}

func imageOptionInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		if n == float64(int(n)) {
			return int(n), true
		}
	}
	return 0, false
}

func resolveImageN(opts ImageGenerateOptions, po map[string]any) (int, error) {
	n := 1
	if opts.N > 0 {
		n = opts.N
	}
	if rawN, ok := po["n"]; ok {
		poN, valid := imageOptionInt(rawN)
		if !valid || poN < 1 {
			return 0, InvalidPromptError{Message: fmt.Sprintf("n must be an integer >= 1, got %v", rawN)}
		}
		n = poN
	}
	return n, nil
}

func mapSVGOption(raw any) map[string]any {
	svgMap, ok := raw.(map[string]any)
	if !ok {
		return nil
	}
	out := map[string]any{}
	if model, ok := svgMap["model"].(string); ok && model != "" {
		out["model"] = model
	}
	if effort := svgReasoningEffort(svgMap); effort != "" {
		out["reasoning"] = map[string]any{"effort": effort}
	}
	return out
}

func svgReasoningEffort(svgMap map[string]any) string {
	if reasoning, ok := svgMap["reasoning"].(map[string]any); ok {
		if effort, ok := reasoning["effort"].(string); ok {
			return effort
		}
	}
	return ""
}

var (
	imageExtByMIME = map[string]string{
		"image/png":     ".png",
		"image/jpeg":    ".jpg",
		"image/webp":    ".webp",
		"image/gif":     ".gif",
		"image/svg+xml": ".svg",
	}
	knownImageExts = map[string]bool{
		".png":  true,
		".jpg":  true,
		".jpeg": true,
		".webp": true,
		".gif":  true,
		".svg":  true,
	}
)

func hasControlChars(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return true
		}
	}
	return false
}

func stripControlChars(s string) string {
	return strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f {
			return -1
		}
		return r
	}, s)
}

// sanitizeMIMEType validates a MIME type header value: rejects control
// characters and parse failures, returning the bare media type on success.
func sanitizeMIMEType(raw string) string {
	if raw == "" || hasControlChars(raw) {
		return ""
	}
	mt, _, err := mime.ParseMediaType(raw)
	if err != nil || mt == "" || hasControlChars(mt) {
		return ""
	}
	return strings.ToLower(mt)
}

func imageExtForMIME(ct string) string {
	return imageExtByMIME[strings.ToLower(ct)]
}

// sniffImageContentType detects common image MIME types from magic bytes.
func sniffImageContentType(data []byte) string {
	switch {
	case bytes.HasPrefix(data, []byte{0x89, 'P', 'N', 'G'}):
		return "image/png"
	case bytes.HasPrefix(data, []byte{0xff, 0xd8}):
		return "image/jpeg"
	case bytes.HasPrefix(data, []byte("GIF87a")), bytes.HasPrefix(data, []byte("GIF89a")):
		return "image/gif"
	case len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")):
		return "image/webp"
	}
	trimmed := bytes.TrimLeft(data, " \t\r\n")
	if bytes.HasPrefix(trimmed, []byte("<svg")) {
		return "image/svg+xml"
	}
	if len(data) > 0 {
		if mt := sanitizeMIMEType(http.DetectContentType(data)); strings.HasPrefix(mt, "image/") {
			return mt
		}
	}
	return ""
}

// imageNameAndMIME derives a clean filename (baseName + image extension) and
// validated image content type from mediaType / magic bytes.
func imageNameAndMIME(data []byte, mediaType, baseName string) (filename, contentType string) {
	ct := sanitizeMIMEType(mediaType)
	ext := imageExtForMIME(ct)
	if ct == "" || ext == "" || !strings.HasPrefix(ct, "image/") {
		if sniffed := sniffImageContentType(data); sniffed != "" {
			ct = sniffed
			ext = imageExtForMIME(ct)
		}
	}
	if ct == "" {
		ct = "application/octet-stream"
	}
	return baseName + ext, ct
}

// imageFileData handles non-URL image inputs (base64, raw bytes, and other
// in-memory payloads). URL inputs are downloaded via loadImageInput.
func imageFileData(f openaicompatible.ImageFile) (data []byte, filename, contentType string) {
	switch f.Type {
	case "url":
		return []byte(f.URL), "image", "text/uri-list"
	case "base64":
		if decoded, err := base64.StdEncoding.DecodeString(f.Base64); err == nil {
			filename, ct := imageNameAndMIME(decoded, f.MediaType, "image")
			return decoded, filename, ct
		}
		return []byte(f.Base64), "image.txt", "text/plain"
	default:
		filename, ct := imageNameAndMIME(f.Data, f.MediaType, "image")
		return f.Data, filename, ct
	}
}

// loadImageInput resolves an image edit input to raw bytes. URL inputs are
// downloaded with ctx (so cancellation aborts the download) through
// downloadFetch (falling back to fetch), without provider auth headers.
func (m *openaiImageModel) loadImageInput(ctx context.Context, f openaicompatible.ImageFile) (data []byte, filename, contentType string, err error) {
	rawURL := ""
	if f.Type == "url" {
		rawURL = f.URL
		if rawURL == "" {
			rawURL = string(f.Data)
		}
	} else if f.Type == "" && f.URL != "" {
		rawURL = f.URL
	}
	if rawURL != "" {
		data, ct, err := m.downloadURL(ctx, rawURL)
		if err != nil {
			return nil, "", "", err
		}
		ct = sanitizeMIMEType(ct)
		if ct == "" {
			ct = sanitizeMIMEType(f.MediaType)
		}
		if ct == "" || !strings.HasPrefix(ct, "image/") {
			if sniffed := sniffImageContentType(data); sniffed != "" {
				ct = sniffed
			} else if ct == "" {
				ct = "application/octet-stream"
			}
		}
		return data, imageDownloadFilename(rawURL, data, ct), ct, nil
	}
	data, filename, contentType = imageFileData(f)
	return data, filename, contentType, nil
}

// loadMarkup converts the `markup` option (base64 data URL or HTTP(S) URL) into
// multipart file bytes.
func (m *openaiImageModel) loadMarkup(ctx context.Context, markup string) (data []byte, filename, contentType string, err error) {
	matches := markupDataURLPattern.FindStringSubmatch(markup)
	if matches == nil {
		if !strings.HasPrefix(markup, "https://") && !strings.HasPrefix(markup, "http://") {
			return nil, "", "", InvalidPromptError{Message: "`markup` must be an HTTPS URL or a base64 data URL"}
		}
		data, ct, err := m.downloadURL(ctx, markup)
		if err != nil {
			return nil, "", "", err
		}
		if ct == "" {
			ct = "image/png"
		}
		return data, imageDownloadFilename(markup, data, ct), ct, nil
	}
	if matches[2] != ";base64" {
		return nil, "", "", InvalidPromptError{Message: "`markup` data URLs must be base64 encoded."}
	}
	decoded, err := base64.StdEncoding.DecodeString(matches[3])
	if err != nil {
		return nil, "", "", InvalidPromptError{Message: "`markup` data URL base64 decode failed: " + err.Error()}
	}
	if len(decoded) > maxImageDownloadBytes {
		return nil, "", "", fmt.Errorf("openai: markup exceeds 32 MiB limit")
	}
	ct := sanitizeMIMEType(matches[1])
	if ct == "" {
		ct = sniffImageContentType(decoded)
		if ct == "" {
			ct = "image/png"
		}
	}
	ext := imageExtForMIME(ct)
	if ext == "" {
		ext = ".png"
	}
	return decoded, "markup" + ext, ct, nil
}

// maxImageDownloadRedirects caps manual redirect hops for untrusted URL downloads.
const maxImageDownloadRedirects = 10

var cgnatPrefix = netip.MustParsePrefix("100.64.0.0/10")

// validateDownloadURL validates an untrusted media download URL against SSRF:
// only http/https URLs with public (non-loopback, non-private, non-link-local,
// non-multicast, non-unspecified, non-CGNAT, non-metadata) destinations and no
// localhost/.local/.internal hostnames are permitted.
func validateDownloadURL(rawURL string) (*url.URL, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("openai: invalid download URL %q: %w", rawURL, err)
	}
	u.Scheme = strings.ToLower(u.Scheme)
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, fmt.Errorf("openai: download URL scheme %q is not allowed (only http/https)", u.Scheme)
	}
	if u.Host == "" || u.Hostname() == "" {
		return nil, fmt.Errorf("openai: download URL %q has no host", rawURL)
	}
	host := strings.TrimRight(strings.ToLower(u.Hostname()), ".")
	if host == "" || host == "localhost" ||
		strings.HasSuffix(host, ".localhost") ||
		strings.HasSuffix(host, ".local") ||
		strings.HasSuffix(host, ".internal") {
		return nil, fmt.Errorf("openai: download URL host %q is not allowed", host)
	}
	if addr, err := netip.ParseAddr(host); err == nil {
		addr = addr.Unmap()
		if addr.IsLoopback() || addr.IsPrivate() || addr.IsLinkLocalUnicast() ||
			addr.IsLinkLocalMulticast() || addr.IsUnspecified() || addr.IsMulticast() ||
			cgnatPrefix.Contains(addr) || addr.String() == "169.254.169.254" {
			return nil, fmt.Errorf("openai: download URL IP %s is not allowed (non-public address)", addr.String())
		}
	}
	return u, nil
}

// noRedirectHTTPClient wraps an *http.Client (if f is one) with automatic
// redirects disabled so downloadURL can enforce per-hop SSRF and downgrade
// checks itself. Custom Fetcher implementations are returned unchanged.
func noRedirectHTTPClient(f Fetcher) Fetcher {
	if hc, ok := f.(*http.Client); ok && hc != nil {
		clone := *hc
		clone.CheckRedirect = func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}
		return &clone
	}
	return f
}

func isRedirectStatus(code int) bool {
	switch code {
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther,
		http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
		return true
	default:
		return false
	}
}

// downloadURL performs a GET with ctx through downloadFetch (when configured)
// or fetch, never attaching provider authentication headers, validating every
// redirect hop against SSRF, refusing HTTPS->HTTP downgrades, disabling
// automatic client redirects, and capping the downloaded payload at 32 MiB.
func (m *openaiImageModel) downloadURL(ctx context.Context, rawURL string) ([]byte, string, error) {
	u, err := validateDownloadURL(rawURL)
	if err != nil {
		return nil, "", err
	}
	fetcher := m.provider.downloadFetch
	if fetcher == nil {
		fetcher = m.provider.fetch
	}
	fetcher = noRedirectHTTPClient(fetcher)

	currentURL := u.String()
	for hop := 0; ; hop++ {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, currentURL, nil)
		if err != nil {
			return nil, "", err
		}
		resp, err := fetcher.Do(req)
		if err != nil {
			return nil, "", err
		}
		if isRedirectStatus(resp.StatusCode) {
			loc := resp.Header.Get("Location")
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			if hop >= maxImageDownloadRedirects {
				return nil, "", fmt.Errorf("openai: too many redirects (exceeded %d) downloading %s", maxImageDownloadRedirects, rawURL)
			}
			if loc == "" {
				return nil, "", fmt.Errorf("openai: redirect from %s has no Location header", currentURL)
			}
			base, err := url.Parse(currentURL)
			if err != nil {
				return nil, "", err
			}
			ref, err := url.Parse(loc)
			if err != nil {
				return nil, "", fmt.Errorf("openai: invalid redirect Location %q: %w", loc, err)
			}
			next, err := validateDownloadURL(base.ResolveReference(ref).String())
			if err != nil {
				return nil, "", err
			}
			if base.Scheme == "https" && next.Scheme == "http" {
				return nil, "", fmt.Errorf("openai: refusing HTTPS to HTTP redirect downgrade to %s", next.String())
			}
			currentURL = next.String()
			continue
		}
		defer resp.Body.Close()
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			snippet, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			if msg := strings.TrimSpace(string(snippet)); msg != "" {
				return nil, "", fmt.Errorf("openai: failed to download URL %s: HTTP %d: %s", currentURL, resp.StatusCode, msg)
			}
			return nil, "", fmt.Errorf("openai: failed to download URL %s: HTTP %d", currentURL, resp.StatusCode)
		}
		data, err := io.ReadAll(io.LimitReader(resp.Body, maxImageDownloadBytes+1))
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return nil, "", ctxErr
			}
			return nil, "", err
		}
		if len(data) > maxImageDownloadBytes {
			return nil, "", fmt.Errorf("openai: download from %s exceeds 32 MiB limit", currentURL)
		}
		ct := sanitizeMIMEType(resp.Header.Get("Content-Type"))
		return data, ct, nil
	}
}

func imageDownloadFilename(rawURL string, data []byte, contentType string) string {
	if u, err := url.Parse(rawURL); err == nil {
		if base := path.Base(u.Path); base != "" && base != "." && base != ".." && base != "/" &&
			!hasControlChars(base) && knownImageExts[strings.ToLower(path.Ext(base))] {
			return base
		}
	}
	name, _ := imageNameAndMIME(data, contentType, "image")
	return name
}

var multipartFieldEscaper = strings.NewReplacer(
	`\`, `\\`,
	`"`, `\"`,
	"\r", "%0D",
	"\n", "%0A",
)

func sanitizeMultipartFilename(filename string) string {
	base := path.Base(strings.ReplaceAll(filename, `\`, "/"))
	// Escape quotes/backslashes/CR/LF with stdlib's exact replacer, then drop
	// any remaining raw control characters (NUL, tabs, etc.).
	escaped := stripControlChars(multipartFieldEscaper.Replace(base))
	if escaped == "" || escaped == "." || escaped == ".." || escaped == "/" {
		return "image"
	}
	return escaped
}

func sanitizePartContentType(contentType string, data []byte) string {
	if ct := sanitizeMIMEType(contentType); ct != "" {
		return ct
	}
	if len(data) > 0 {
		if sniffed := sanitizeMIMEType(http.DetectContentType(data)); sniffed != "" {
			return sniffed
		}
	}
	return "application/octet-stream"
}

func writeMultipartFile(w *multipart.Writer, field, filename, contentType string, data []byte) error {
	header := make(textproto.MIMEHeader)
	safeField := stripControlChars(multipartFieldEscaper.Replace(field))
	if safeField == "" {
		safeField = "file"
	}
	header.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, safeField, sanitizeMultipartFilename(filename)))
	header.Set("Content-Type", sanitizePartContentType(contentType, data))
	part, err := w.CreatePart(header)
	if err != nil {
		return err
	}
	_, err = part.Write(data)
	return err
}

func (m *openaiImageModel) parseImageResponse(body, requestBody []byte, outputFormat string) (*ImageGenerateResult, error) {
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse: " + err.Error()}
	}
	result := &ImageGenerateResult{
		Response: ImageResponseMetadata{ModelID: m.modelID, Headers: http.Header{}},
	}
	if requestBody != nil {
		result.Request = RequestMetadata{Body: requestBody}
	}
	data, _ := raw["data"].([]any)
	images := make([]string, 0, len(data))
	imageMeta := make([]map[string]any, 0, len(data))
	respFormat, _ := raw["output_format"].(string)
	// Only fall back to the requested format when the request asked for SVG;
	// raster requests without an explicit response output_format get no guess.
	effectiveFormat := respFormat
	if effectiveFormat == "" && outputFormat == "svg" {
		effectiveFormat = "svg"
	}
	mediaType := imageMediaTypeForFormat(effectiveFormat)

	var mappedSvgUsage map[string]any
	if svgUsage, ok := raw["svg_usage"].(map[string]any); ok && svgUsage != nil {
		mapped := map[string]any{}
		if model, ok := svgUsage["model"].(string); ok {
			mapped["model"] = model
		}
		for wireKey, camelKey := range map[string]string{
			"input_tokens":     "inputTokens",
			"output_tokens":    "outputTokens",
			"reasoning_tokens": "reasoningTokens",
			"total_tokens":     "totalTokens",
		} {
			if v, ok := svgUsage[wireKey].(float64); ok {
				mapped[camelKey] = v
			}
		}
		mappedSvgUsage = mapped
	}

	for _, item := range data {
		obj, ok := item.(map[string]any)
		if !ok {
			continue
		}
		entry := map[string]any{}
		if rp, ok := obj["revised_prompt"].(string); ok {
			entry["revisedPrompt"] = rp
		}
		if mediaType != "" {
			entry["mediaType"] = mediaType
		}
		if respFormat != "" {
			entry["outputFormat"] = respFormat
		}
		if mappedSvgUsage != nil {
			entry["svgUsage"] = mappedSvgUsage
		}
		if b64, ok := obj["b64_json"].(string); ok {
			decoded, err := base64.StdEncoding.DecodeString(b64)
			if err == nil {
				images = append(images, string(decoded))
			} else {
				images = append(images, b64)
			}
		} else if url, ok := obj["url"].(string); ok {
			images = append(images, url)
		}
		imageMeta = append(imageMeta, entry)
	}
	result.Images = images
	pm := map[string]any{}
	if len(imageMeta) > 0 {
		pm["images"] = imageMeta
	}
	if len(pm) > 0 {
		result.ProviderMetadata = ProviderMetadata{"openai": pm}
	}
	if usage, ok := raw["usage"].(map[string]any); ok {
		u := &ImageUsage{}
		if pt, ok := usage["input_tokens"].(float64); ok {
			u.InputTokens = int(pt)
		}
		if ot, ok := usage["output_tokens"].(float64); ok {
			u.OutputTokens = int(ot)
		}
		u.TotalTokens = u.InputTokens + u.OutputTokens
		if tt, ok := usage["total_tokens"].(float64); ok && u.InputTokens == 0 && u.OutputTokens == 0 {
			u.TotalTokens = int(tt)
		}
		result.Usage = u
		if details, ok := usage["input_tokens_details"].(map[string]any); ok {
			var imageTok, textTok float64
			if v, ok := details["image_tokens"].(float64); ok {
				imageTok = v
			}
			if v, ok := details["text_tokens"].(float64); ok {
				textTok = v
			}
			n := len(data)
			if n > 0 {
				imagePerImg, textPerImg := distributeTokenDetails(int(imageTok), int(textTok), n)
				// Stash per-image token detail into providerMetadata.openai.images.
				for i, entry := range imageMeta {
					if i < n {
						entry["imageTokens"] = imagePerImg[i]
						entry["textTokens"] = textPerImg[i]
					}
				}
			}
		}
	}
	return result, nil
}

func imageMediaTypeForFormat(format string) string {
	switch format {
	case "png":
		return "image/png"
	case "jpeg":
		return "image/jpeg"
	case "webp":
		return "image/webp"
	case "gif":
		return "image/gif"
	case "svg":
		return "image/svg+xml"
	default:
		return ""
	}
}

// distributeTokenDetails splits a total image/text token count across N
// images, with the remainder going to the last image so the sum equals
// the original total.
func distributeTokenDetails(totalImageTokens, totalTextTokens, n int) (imagePerImg, textPerImg []int) {
	if n <= 0 {
		return nil, nil
	}
	imagePerImg = make([]int, n)
	textPerImg = make([]int, n)
	imgBase := totalImageTokens / n
	imgRem := totalImageTokens % n
	txtBase := totalTextTokens / n
	txtRem := totalTextTokens % n
	for i := 0; i < n; i++ {
		imagePerImg[i] = imgBase
		textPerImg[i] = txtBase
	}
	if imgRem > 0 {
		imagePerImg[n-1] += imgRem
	}
	if txtRem > 0 {
		textPerImg[n-1] += txtRem
	}
	return imagePerImg, textPerImg
}

// SupportsFileInputs reports whether the model accepts file inputs (nil = unknown).
func (m *openaiImageModel) SupportsFileInputs() *bool {
	switch m.modelID {
	case "dall-e-2", "gpt-image-1", "gpt-image-1-mini", "gpt-image-1.5", "gpt-image-2",
		"gpt-image-2.5-flare", "gpt-image-2.5-flare-2026-09-08",
		"gpt-image-2.5-sunburst", "gpt-image-2.5-sunburst-2026-09-08",
		"gpt-image-2.6-flare", "gpt-image-2.6-sunburst",
		"chatgpt-image-latest":
		v := true
		return &v
	case "dall-e-3":
		v := false
		return &v
	}
	return nil
}

// SupportsMaskInputs reports whether the model accepts mask inputs (nil = unknown).
func (m *openaiImageModel) SupportsMaskInputs() *bool {
	return m.SupportsFileInputs()
}
