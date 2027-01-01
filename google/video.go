package google

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
	"time"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

// googleVideoModel implements the Google Generative AI video model interface.
type googleVideoModel struct {
	provider *googleProvider
	modelID  string
}

// ModelID returns the model's ID string.
func (m *googleVideoModel) ModelID() string { return m.modelID }

// Provider returns the provider name suffix.
func (m *googleVideoModel) Provider() string { return m.provider.name + ".video" }

// MaxVideosPerCall returns the maximum number of videos per call (4).
func (m *googleVideoModel) MaxVideosPerCall() int { return 4 }

// DoGenerate performs a video generation call. It posts to :predictLongRunning
// and polls until the operation completes.
func (m *googleVideoModel) DoGenerate(ctx context.Context, opts VideoGenerateOptions) (*VideoGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}

	rawOpts := cloneProviderOptions(opts.ProviderOptions)
	vertexLike := isVertexLike(m.provider.baseURL, m.provider.useVertexAIHeaders, rawOpts)
	merged := mergeGoogleNamespaces(rawOpts, vertexLike)
	videoOpts, recognizedKeys := videoModelOptionsFromProviderOptions(merged)
	if videoOpts.PollIntervalMs != nil && *videoOpts.PollIntervalMs <= 0 {
		return nil, InvalidPromptError{Message: "pollIntervalMs must be a positive number"}
	}

	var warnings []Warning
	if opts.Duration > 0 {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "duration",
			Details: "duration is not supported for video generation; use providerOptions.google.durationSeconds instead.",
		})
	}
	for _, frame := range opts.FrameImages {
		ft := frameImageType(frame)
		if ft != "first_frame" && ft != "last_frame" {
			warnings = append(warnings, Warning{
				Type:    "unsupported",
				Feature: "frameImages",
				Details: fmt.Sprintf("unsupported frame type %q; expected \"first_frame\" or \"last_frame\". Frame will be ignored.", ft),
			})
		}
	}
	if len(opts.FrameImages) > 0 && len(opts.InputReferences) > 0 {
		warnings = append(warnings, Warning{
			Type:    "unsupported",
			Feature: "inputReferences",
			Details: "inputReferences cannot be combined with frameImages; inputReferences will be ignored.",
		})
	}

	// Build instances[0].
	instance := map[string]any{"prompt": opts.Prompt}

	if startImage := resolveStartImage(opts); startImage != nil {
		if image := convertFileToGoogleImage(*startImage, &warnings); image != nil {
			instance["image"] = image
		}
	}

	if lastFrameImage := getLastFrameImage(opts); lastFrameImage != nil {
		if lastFrame := convertFileToGoogleImage(*lastFrameImage, &warnings); lastFrame != nil {
			instance["lastFrame"] = lastFrame
		}
	}

	if inputReferences := getInputReferences(opts); inputReferences != nil {
		refImages := make([]map[string]any, 0, len(inputReferences))
		for _, ref := range inputReferences {
			if converted := convertInputReferenceImage(ref, &warnings); converted != nil {
				refImages = append(refImages, converted)
			}
		}
		if len(refImages) > 0 {
			instance["referenceImages"] = refImages
		}
	} else if len(videoOpts.ReferenceImages) > 0 {
		refImages := make([]map[string]any, 0, len(videoOpts.ReferenceImages))
		for _, ri := range videoOpts.ReferenceImages {
			if converted := convertProviderReferenceImage(ri); converted != nil {
				refImages = append(refImages, converted)
			}
		}
		if len(refImages) > 0 {
			instance["referenceImages"] = refImages
		}
	}

	// Build parameters.
	parameters := map[string]any{}
	if opts.N > 0 {
		parameters["sampleCount"] = opts.N
	}
	if opts.AspectRatio != "" {
		parameters["aspectRatio"] = opts.AspectRatio
	}
	if opts.Resolution != "" {
		parameters["resolution"] = mapResolution(opts.Resolution)
	}
	if opts.Duration > 0 {
		parameters["durationSeconds"] = opts.Duration
	}
	if opts.Seed != nil {
		parameters["seed"] = *opts.Seed
	}
	if videoOpts.PersonGeneration != "" {
		parameters["personGeneration"] = videoOpts.PersonGeneration
	}
	if videoOpts.NegativePrompt != "" {
		parameters["negativePrompt"] = videoOpts.NegativePrompt
	}
	// Passthrough: forward unrecognized google namespace keys.
	recognized := map[string]struct{}{}
	for _, k := range recognizedKeys {
		recognized[k] = struct{}{}
	}
	for k, v := range merged {
		if _, ok := recognized[k]; ok {
			continue
		}
		if isVideoBodyReservedKey(k) {
			continue
		}
		parameters[k] = v
	}

	body := internal.APIVideoOperationRequest{
		Instances:  []map[string]any{instance},
		Parameters: parameters,
	}
	bodyBytes, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	// POST :predictLongRunning
	postResp, err := m.provider.executeJSON(ctx, "/"+getModelPath(m.modelID)+":predictLongRunning", bodyBytes, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}

	var opResp internal.APIVideoOperationResponse
	if err := json.Unmarshal(postResp.Body, &opResp); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse :predictLongRunning response", Data: string(postResp.Body)}
	}
	if opResp.Name == "" {
		return nil, &APICallError{
			Message:   "predictLongRunning response missing operation name",
			Type:      "GOOGLE_VIDEO_GENERATION_ERROR",
			Retryable: false,
			Status:    postResp.Status,
			Headers:   postResp.Headers,
			RequestID: postResp.RequestID,
			Body:      postResp.Body,
		}
	}

	// Poll until done.
	pollInterval := defaultPollIntervalMs
	if videoOpts.PollIntervalMs != nil {
		pollInterval = *videoOpts.PollIntervalMs
	}
	pollTimeout := defaultPollTimeoutMs
	if videoOpts.PollTimeoutMs != nil {
		pollTimeout = *videoOpts.PollTimeoutMs
	}

	// Validate provider-returned operation name before credentialed polling.
	pollPath, err := operationPollPath(opResp.Name)
	if err != nil {
		return nil, &APICallError{
			Message:   err.Error(),
			Type:      "GOOGLE_VIDEO_GENERATION_ERROR",
			Retryable: false,
		}
	}

	deadline := time.NewTimer(time.Duration(pollTimeout) * time.Millisecond)
	defer deadline.Stop()
	ticker := time.NewTicker(time.Duration(pollInterval) * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-deadline.C:
			return nil, &APICallError{
				Message:   "video generation timed out after " + formatMs(pollTimeout),
				Type:      "GOOGLE_VIDEO_GENERATION_TIMEOUT",
				Retryable: false,
			}
		case <-ticker.C:
			getResp, err := m.provider.executeGet(ctx, "/"+pollPath, cloneHeader(opts.Headers))
			if err != nil {
				return nil, err
			}
			var status internal.APIVideoOperationResponse
			if err := json.Unmarshal(getResp.Body, &status); err != nil {
				return nil, &APICallError{
					Message:   "failed to parse operation status response",
					Type:      "GOOGLE_VIDEO_GENERATION_ERROR",
					Retryable: false,
					Status:    getResp.Status,
					Headers:   getResp.Headers,
					RequestID: getResp.RequestID,
					Body:      getResp.Body,
				}
			}
			if status.Done {
				if status.Response == nil || len(status.Response.Predictions) == 0 {
					return nil, &APICallError{
						Message:   "operation completed but no generatedSamples returned",
						Type:      "GOOGLE_VIDEO_GENERATION_ERROR",
						Retryable: false,
						Status:    getResp.Status,
						Headers:   getResp.Headers,
						RequestID: getResp.RequestID,
						Body:      getResp.Body,
					}
				}
				uris := make([]string, len(status.Response.Predictions))
				var apiKey string
				keyResolved := false
				for i, pred := range status.Response.Predictions {
					// Append the API key only when the response-supplied URI
					// stays on the provider's own origin; otherwise the key
					// would leak to whatever host the response names.
					if isSameOrigin(pred.Video.URI, m.provider.baseURL) {
						if !keyResolved {
							var err error
							apiKey, err = m.provider.resolveAPIKey(ctx)
							if err != nil {
								return nil, err
							}
							keyResolved = true
						}
						uris[i] = appendKey(pred.Video.URI, apiKey)
					} else {
						uris[i] = pred.Video.URI
					}
				}
				return &VideoGenerateResult{
					Videos:   uris,
					Warnings: warnings,
					ProviderMetadata: ProviderMetadata{
						"google": map[string]any{"operationName": opResp.Name},
					},
					Request:  RequestMetadata{Body: append([]byte(nil), bodyBytes...)},
					Response: responseMetadata(getResp.Headers, append([]byte(nil), getResp.Body...), "", m.modelID),
				}, nil
			}
		case <-ctx.Done():
			return nil, &APICallError{
				Message:   "video generation aborted",
				Type:      "GOOGLE_VIDEO_GENERATION_ABORTED",
				Retryable: false,
			}
		}
	}
}

// frameImageType returns FrameType when set, falling back to Role.
func frameImageType(frame FrameImage) string {
	if frame.FrameType != "" {
		return frame.FrameType
	}
	return frame.Role
}

func getFirstFrameImage(opts VideoGenerateOptions) *ImageFile {
	for i := range opts.FrameImages {
		if frameImageType(opts.FrameImages[i]) == "first_frame" {
			return &opts.FrameImages[i].Image
		}
	}
	return nil
}

func resolveStartImage(opts VideoGenerateOptions) *ImageFile {
	if first := getFirstFrameImage(opts); first != nil {
		return first
	}
	return opts.Image
}

func getLastFrameImage(opts VideoGenerateOptions) *ImageFile {
	for i := range opts.FrameImages {
		if frameImageType(opts.FrameImages[i]) == "last_frame" {
			return &opts.FrameImages[i].Image
		}
	}
	return nil
}

func getInputReferences(opts VideoGenerateOptions) []ImageFile {
	if len(opts.FrameImages) > 0 {
		return nil
	}
	if len(opts.InputReferences) > 0 {
		return opts.InputReferences
	}
	return nil
}

func convertFileToGoogleImage(file ImageFile, warnings *[]Warning) map[string]any {
	switch file.Type {
	case "url", "reference":
		if strings.HasPrefix(file.URL, "gs://") {
			mimeType := file.MediaType
			if mimeType == "" {
				mimeType = "image/png"
			}
			return map[string]any{
				"gcsUri":   file.URL,
				"mimeType": mimeType,
			}
		}
		*warnings = append(*warnings, Warning{
			Type:    "unsupported",
			Feature: "URL-based image input",
			Details: "Google Generative AI video models require base64-encoded images or GCS URIs. URL will be ignored.",
		})
		return nil
	case "data", "":
		data := file.Base64
		if data == "" && len(file.Data) > 0 {
			data = base64.StdEncoding.EncodeToString(file.Data)
		}
		if data == "" {
			return nil
		}
		mimeType := file.MediaType
		if mimeType == "" {
			mimeType = "image/png"
		}
		// Veo's predictLongRunning endpoint uses Vertex-style image payloads,
		// not Gemini generateContent inlineData.
		return map[string]any{
			"bytesBase64Encoded": data,
			"mimeType":           mimeType,
		}
	default:
		return nil
	}
}

func convertProviderReferenceImage(ri ReferenceImage) map[string]any {
	if ri.BytesBase64Encoded != "" {
		return map[string]any{
			"image": map[string]any{
				"bytesBase64Encoded": ri.BytesBase64Encoded,
				"mimeType":           "image/png",
			},
			"referenceType": "asset",
		}
	}
	if ri.GcsUri != "" {
		return map[string]any{
			"image": map[string]any{
				"gcsUri":   ri.GcsUri,
				"mimeType": "image/png",
			},
			"referenceType": "asset",
		}
	}
	return nil
}

func convertInputReferenceImage(file ImageFile, warnings *[]Warning) map[string]any {
	image := convertFileToGoogleImage(file, warnings)
	if image == nil {
		return nil
	}
	return map[string]any{
		"image":         image,
		"referenceType": "asset",
	}
}

// operationPollPath validates a provider-returned operation resource name and
// returns its segment-encoded path (without leading slash) for credentialed
// polling, rejecting empty segments, ".", "..", "?", and "#".
func operationPollPath(name string) (string, error) {
	if name == "" || strings.HasPrefix(name, "/") || strings.HasSuffix(name, "/") {
		return "", fmt.Errorf("google: invalid video operation name %q", name)
	}
	if strings.ContainsAny(name, "?#\\") {
		return "", fmt.Errorf("google: invalid video operation name %q: query strings, fragments, and backslashes are not allowed", name)
	}
	parts := strings.Split(name, "/")
	for i, seg := range parts {
		if seg == "" || seg == "." || seg == ".." {
			return "", fmt.Errorf("google: invalid video operation name %q", name)
		}
		parts[i] = encodePathSegment(seg)
	}
	return strings.Join(parts, "/"), nil
}

// isSameOrigin reports whether rawURL has the same http(s) origin (scheme,
// case-insensitive hostname, and effective port) as baseURL. It fails closed,
// returning false for empty, malformed, relative, or non-http(s) URLs.
func isSameOrigin(rawURL, baseURL string) bool {
	if rawURL == "" || baseURL == "" {
		return false
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	b, err := url.Parse(baseURL)
	if err != nil {
		return false
	}
	uScheme := strings.ToLower(u.Scheme)
	bScheme := strings.ToLower(b.Scheme)
	if (uScheme != "http" && uScheme != "https") || uScheme != bScheme {
		return false
	}
	uHost := strings.ToLower(u.Hostname())
	bHost := strings.ToLower(b.Hostname())
	if uHost == "" || bHost == "" || uHost != bHost {
		return false
	}
	return effectivePort(u, uScheme) == effectivePort(b, bScheme)
}

func effectivePort(u *url.URL, scheme string) string {
	if p := u.Port(); p != "" {
		return p
	}
	switch scheme {
	case "http":
		return "80"
	case "https":
		return "443"
	default:
		return ""
	}
}

// mapResolution converts pixel dimension strings to Google resolution labels.
func mapResolution(resolution string) string {
	switch resolution {
	case "1280x720":
		return "720p"
	case "1920x1080":
		return "1080p"
	case "3840x2160":
		return "4k"
	default:
		return resolution
	}
}

// appendKey appends ?key=<apiKey> (or &key= if uri already has a query) to uri.
func appendKey(uri, apiKey string) string {
	if uri == "" || apiKey == "" {
		return uri
	}
	u, err := url.Parse(uri)
	if err != nil {
		return uri
	}
	q := u.Query()
	q.Set("key", apiKey)
	u.RawQuery = q.Encode()
	return u.String()
}

// formatMs formats milliseconds as a human-readable string.
func formatMs(ms int) string {
	d := time.Duration(ms) * time.Millisecond
	s := d.String()
	s = strings.TrimSuffix(s, "0ms")
	s = strings.TrimSuffix(s, "0s")
	return s
}

// isVideoBodyReservedKey reports whether k is managed explicitly by this
// implementation and must not be spread from passthrough.
func isVideoBodyReservedKey(k string) bool {
	switch k {
	case "prompt", "image", "lastFrame", "referenceImages", "sampleCount", "aspectRatio",
		"resolution", "durationSeconds", "seed", "personGeneration",
		"negativePrompt", "instances", "parameters":
		return true
	}
	return false
}

const defaultPollIntervalMs = 10_000
const defaultPollTimeoutMs = 600_000
