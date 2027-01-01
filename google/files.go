package google

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

const defaultFilesPollIntervalMs = 2000
const defaultFilesPollTimeoutMs = 300_000

// googleFiles implements the Files interface for the Google Generative AI provider.
type googleFiles struct {
	provider *googleProvider
}

// filesUploadOptionsFromProviderOptions parses the typed FilesUploadProviderOptions view
// from the merged google provider-options namespace.
func filesUploadOptionsFromProviderOptions(merged map[string]any) FilesUploadProviderOptions {
	out := FilesUploadProviderOptions{}
	if merged == nil {
		return out
	}
	if v, ok := merged["displayName"].(string); ok {
		out.DisplayName = v
	}
	if ms, ok := toInt(merged["pollIntervalMs"]); ok {
		out.PollIntervalMs = &ms
	}
	if ms, ok := toInt(merged["pollTimeoutMs"]); ok {
		out.PollTimeoutMs = &ms
	}
	return out
}

// Upload performs a Google resumable file upload: initiates, uploads bytes,
// and polls until the file is ACTIVE or FAILED.
func (f *googleFiles) Upload(ctx context.Context, data []byte, opts FilesUploadOptions) (*FilesUploadResult, error) {
	if f.provider.err != nil {
		return nil, f.provider.err
	}

	if ctx.Err() != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return nil, &APICallError{
				Message:   "file upload timed out after " + formatMs(defaultFilesPollTimeoutMs),
				Type:      "GOOGLE_FILES_UPLOAD_TIMEOUT",
				Retryable: false,
			}
		}
		return nil, &APICallError{
			Message:   "file upload aborted",
			Type:      "GOOGLE_FILES_UPLOAD_ABORTED",
			Retryable: false,
		}
	}

	rawOpts := cloneProviderOptions(opts.ProviderOptions)
	vertexLike := isVertexLike(f.provider.baseURL, f.provider.useVertexAIHeaders, rawOpts)
	merged := mergeGoogleNamespaces(rawOpts, vertexLike)
	filesOpts := filesUploadOptionsFromProviderOptions(merged)

	pollInterval := defaultFilesPollIntervalMs
	if filesOpts.PollIntervalMs != nil {
		if *filesOpts.PollIntervalMs <= 0 {
			return nil, InvalidPromptError{Message: "pollIntervalMs must be a positive number"}
		}
		pollInterval = *filesOpts.PollIntervalMs
	}
	pollTimeout := defaultFilesPollTimeoutMs
	if filesOpts.PollTimeoutMs != nil {
		pollTimeout = *filesOpts.PollTimeoutMs
	}

	// Warn on unsupported filename option.
	if opts.Filename != "" {
		f.provider.logger.Warn("unsupported filename option", "feature", "filename", "details", "filename is not used; displayName is set via providerOptions.google.displayName.")
	}

	mediaType := opts.MediaType
	if mediaType == "" {
		mediaType = "application/octet-stream"
	}

	// ---- Step 1: initiate resumable upload ----
	initURL, err := f.provider.rootRequestURL("/upload/v1beta/files")
	if err != nil {
		return nil, err
	}
	initBody := map[string]any{}
	if filesOpts.DisplayName != "" {
		initBody["file"] = map[string]any{"display_name": filesOpts.DisplayName}
	}
	initBodyBytes, err := json.Marshal(initBody)
	if err != nil {
		return nil, err
	}

	initHeaders := cloneHeader(opts.Headers)
	initHeaders.Set("X-Goog-Upload-Protocol", "resumable")
	initHeaders.Set("X-Goog-Upload-Command", "start")
	initHeaders.Set("X-Goog-Upload-Header-Content-Length", fmt.Sprintf("%d", len(data)))
	initHeaders.Set("X-Goog-Upload-Header-Content-Type", mediaType)

	resp, err := f.provider.executeBufferedURL(ctx, http.MethodPost, initURL, "application/json", initBodyBytes, initHeaders)
	if err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return nil, &APICallError{
				Message:   "file upload timed out after " + formatMs(defaultFilesPollTimeoutMs),
				Type:      "GOOGLE_FILES_UPLOAD_TIMEOUT",
				Retryable: false,
			}
		}
		if ctx.Err() == context.Canceled {
			return nil, &APICallError{
				Message:   "file upload aborted",
				Type:      "GOOGLE_FILES_UPLOAD_ABORTED",
				Retryable: false,
			}
		}
		return nil, &APICallError{
			Message:   "files upload init request failed",
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Cause:     err,
		}
	}

	uploadURL := resp.Headers.Get("X-Goog-Upload-Url")
	if uploadURL == "" {
		return nil, &APICallError{
			Message:   "X-Goog-Upload-Url header missing in upload init response",
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Status:    resp.Status,
			Headers:   resp.Headers,
			RequestID: resp.RequestID,
			Body:      resp.Body,
		}
	}

	// ---- Step 2: upload bytes ----
	// Validate the server-supplied upload URL matches provider origin before
	// forwarding freshly resolved auth and caller headers.
	resolvedUploadURL, err := resolveSameOriginUploadURL(uploadURL, f.provider.baseURL)
	if err != nil {
		return nil, &APICallError{
			Message:   err.Error(),
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Cause:     err,
		}
	}
	uploadReq, err := http.NewRequestWithContext(ctx, http.MethodPost, resolvedUploadURL, bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	headers, err := f.provider.resolveHeadersForCall(uploadReq.Context(), cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}
	for k, values := range headers {
		for _, v := range values {
			uploadReq.Header.Add(k, v)
		}
	}
	uploadReq.Header.Set("X-Goog-Upload-Offset", "0")
	uploadReq.Header.Set("X-Goog-Upload-Command", "upload, finalize")
	uploadReq.Header.Set("Content-Type", mediaType)

	f.provider.logger.Debug("google files upload bytes", "url", resolvedUploadURL)
	uploadResp, err := f.provider.fetch.Do(uploadReq)
	if err != nil {
		return nil, &APICallError{
			Message:   "files upload bytes request failed",
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Cause:     err,
		}
	}
	defer uploadResp.Body.Close()

	if uploadResp.StatusCode < 200 || uploadResp.StatusCode >= 300 {
		body, _, _ := readLimited(uploadResp.Body, f.provider.maxErrorResponseBytes)
		return nil, &APICallError{
			Message:   "files upload bytes returned non-success status",
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Status:    uploadResp.StatusCode,
			Headers:   cloneHeader(uploadResp.Header),
			RequestID: uploadResp.Header.Get("x-request-id"),
			Body:      body,
		}
	}

	uploadBody, _, err := readLimited(uploadResp.Body, f.provider.maxResponseBodyBytes)
	if err != nil {
		return nil, err
	}

	var fileResp internal.APIFileResponse
	if err := json.Unmarshal(uploadBody, &fileResp); err != nil {
		return nil, &APICallError{
			Message:   "failed to parse file upload response",
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
			Retryable: false,
			Status:    uploadResp.StatusCode,
			Headers:   cloneHeader(uploadResp.Header),
			RequestID: uploadResp.Header.Get("x-request-id"),
			Body:      uploadBody,
		}
	}

	// ---- Step 3: poll until ACTIVE or FAILED ----
	if fileResp.File.State == "ACTIVE" {
		return buildFilesResult(&fileResp.File, mediaType), nil
	}
	if fileResp.File.State == "FAILED" {
		return nil, &APICallError{
			Message:   "file upload failed on the server",
			Type:      "GOOGLE_FILES_UPLOAD_FAILED",
			Retryable: false,
		}
	}

	// Validate the provider-returned resource name before constructing the
	// credentialed poll path so malformed names cannot escape /files/<id>.
	pollPath, err := filePollPath(fileResp.File.Name)
	if err != nil {
		return nil, &APICallError{
			Message:   err.Error(),
			Type:      "GOOGLE_FILES_UPLOAD_ERROR",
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
				Message:   "file upload timed out after " + formatMs(pollTimeout),
				Type:      "GOOGLE_FILES_UPLOAD_TIMEOUT",
				Retryable: false,
			}
		case <-ctx.Done():
			return nil, &APICallError{
				Message:   "file upload aborted",
				Type:      "GOOGLE_FILES_UPLOAD_ABORTED",
				Retryable: false,
			}
		case <-ticker.C:
			if ctxErr := ctx.Err(); ctxErr != nil {
				if ctxErr == context.DeadlineExceeded {
					return nil, &APICallError{
						Message:   "file upload timed out after " + formatMs(pollTimeout),
						Type:      "GOOGLE_FILES_UPLOAD_TIMEOUT",
						Retryable: false,
					}
				}
				return nil, &APICallError{
					Message:   "file upload aborted",
					Type:      "GOOGLE_FILES_UPLOAD_ABORTED",
					Retryable: false,
				}
			}
			getResp, err := f.provider.executeGet(ctx, "/"+pollPath, cloneHeader(opts.Headers))
			if err != nil {
				return nil, err
			}
			var pollResp internal.APIFileResponse
			if err := json.Unmarshal(getResp.Body, &pollResp); err != nil {
				return nil, &APICallError{
					Message:   "failed to parse file status response",
					Type:      "GOOGLE_FILES_UPLOAD_ERROR",
					Retryable: false,
					Status:    getResp.Status,
					Headers:   getResp.Headers,
					RequestID: getResp.RequestID,
					Body:      getResp.Body,
				}
			}
			if pollResp.File.State == "ACTIVE" {
				return buildFilesResult(&pollResp.File, mediaType), nil
			}
			if pollResp.File.State == "FAILED" {
				return nil, &APICallError{
					Message:   "file upload failed on the server",
					Type:      "GOOGLE_FILES_UPLOAD_FAILED",
					Retryable: false,
					Status:    getResp.Status,
					Headers:   getResp.Headers,
					RequestID: getResp.RequestID,
					Body:      getResp.Body,
				}
			}
		}
	}
}

// encodePathSegment encodes a raw identifier as a single URL path segment with
// JavaScript encodeURIComponent semantics. Standalone "." and ".." segments are
// double-encoded (%252E / %252E%252E) so URL parsers and proxies cannot normalize
// them into parent-directory traversal after percent-decoding.
func encodePathSegment(segment string) string {
	const hex = "0123456789ABCDEF"
	var b strings.Builder
	b.Grow(len(segment))
	for i := 0; i < len(segment); i++ {
		c := segment[i]
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
			c == '-' || c == '_' || c == '.' || c == '!' || c == '~' || c == '*' ||
			c == '\'' || c == '(' || c == ')' {
			b.WriteByte(c)
		} else {
			b.WriteByte('%')
			b.WriteByte(hex[c>>4])
			b.WriteByte(hex[c&0x0f])
		}
	}
	switch b.String() {
	case ".":
		return "%252E"
	case "..":
		return "%252E%252E"
	default:
		return b.String()
	}
}

// filePollPath validates a provider-returned file resource name and returns the
// encoded "files/<id>" path (without a leading slash) for credentialed polling.
// Only an exact "files/<id>" shape is accepted: no traversal, dot segments, extra
// slashes, absolute URLs, non-"files" prefixes, or query/fragment injection.
func filePollPath(name string) (string, error) {
	parts := strings.Split(name, "/")
	if len(parts) != 2 || parts[0] != "files" || parts[1] == "" || parts[1] == "." || parts[1] == ".." {
		return "", fmt.Errorf("google: invalid file resource name %q: expected files/<id>", name)
	}
	if strings.ContainsAny(name, "?#") {
		return "", fmt.Errorf("google: invalid file resource name %q: query strings and fragments are not allowed", name)
	}
	return encodePathSegment(parts[0]) + "/" + encodePathSegment(parts[1]), nil
}

// buildFilesResult assembles the FilesUploadResult from file metadata.
func buildFilesResult(file *internal.APIFileMetadata, mediaType string) *FilesUploadResult {
	mimeType := file.MimeType
	if mimeType == "" {
		mimeType = mediaType
	}
	meta := map[string]any{
		"name":        file.Name,
		"displayName": file.DisplayName,
		"mimeType":    file.MimeType,
		"sizeBytes":   file.SizeBytes,
		"state":       file.State,
		"uri":         file.URI,
	}
	if file.CreateTime != "" {
		meta["createTime"] = file.CreateTime
	}
	if file.UpdateTime != "" {
		meta["updateTime"] = file.UpdateTime
	}
	if file.ExpirationTime != "" {
		meta["expirationTime"] = file.ExpirationTime
	}
	if file.SHA256Hash != "" {
		meta["sha256Hash"] = file.SHA256Hash
	}
	return &FilesUploadResult{
		ProviderReference: map[string]any{"google": file.URI},
		MediaType:         mimeType,
		ProviderMetadata:  ProviderMetadata{"google": meta},
	}
}
