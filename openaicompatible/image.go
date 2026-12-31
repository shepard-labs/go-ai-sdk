package openaicompatible

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"
)

const maxImageDownloadRedirects = 10

var (
	imageNow                  = time.Now
	errHTTPSDowngradeRedirect = errors.New("openaicompatible: redirect from HTTPS to HTTP was blocked")
	errTooManyRedirects       = fmt.Errorf("openaicompatible: stopped after %d redirects", maxImageDownloadRedirects)
	errUnsupportedImageScheme = errors.New("openaicompatible: unsupported image URL scheme")
	errInvalidRedirectURL     = errors.New("openaicompatible: invalid redirect location")
)

type nonRetryableDownloadError struct{ err error }

func (e *nonRetryableDownloadError) Error() string { return e.err.Error() }
func (e *nonRetryableDownloadError) Unwrap() error { return e.err }

type imageResponse struct {
	Data []struct {
		B64JSON string `json:"b64_json"`
		URL     string `json:"url"`
	} `json:"data"`
	Usage *struct {
		InputTokens  *int `json:"input_tokens"`
		OutputTokens *int `json:"output_tokens"`
		TotalTokens  *int `json:"total_tokens"`
	} `json:"usage"`
}

type imageBlob struct {
	FieldName string
	Data      []byte
	MediaType string
}

func (m *openAICompatibleImageModel) DoGenerate(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	if m.provider.err != nil {
		return nil, m.provider.err
	}
	if len(opts.Files) == 0 {
		return m.doGenerateImage(ctx, opts)
	}
	return m.doEditImage(ctx, opts)
}

func (m *openAICompatibleImageModel) doGenerateImage(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	providerOptions := mergeNormalizedImageProviderOptions(m.provider.name, opts.ProviderOptions)
	bodyMap := map[string]any{
		"model":  m.modelID,
		"prompt": opts.Prompt,
		"n":      opts.N,
	}
	if opts.Size != "" {
		bodyMap["size"] = opts.Size
	}
	for k, v := range providerOptions {
		if v != nil {
			bodyMap[k] = v
		}
	}
	body, err := json.Marshal(bodyMap)
	if err != nil {
		return nil, err
	}
	endpointURL, err := m.provider.requestURL(endpointImageGenerations)
	if err != nil {
		return nil, err
	}
	perCallHeaders := cloneHeader(opts.Headers)
	resp, err := m.provider.executeJSON(ctx, endpointImageGenerations, body, perCallHeaders)
	if err != nil {
		return nil, err
	}
	return m.parseImageResponse(ctx, endpointURL, perCallHeaders, resp, RequestMetadata{Body: append([]byte(nil), body...)}, imageWarnings(opts))
}

func (m *openAICompatibleImageModel) doEditImage(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	providerOptions := mergeNormalizedImageProviderOptions(m.provider.name, opts.ProviderOptions)
	fields, formFields, err := imageEditFields(m.modelID, opts, providerOptions)
	if err != nil {
		return nil, err
	}
	blobs, err := m.imageBlobs(ctx, opts)
	if err != nil {
		return nil, err
	}
	endpointURL, err := m.provider.requestURL(endpointImageEdits)
	if err != nil {
		return nil, err
	}
	perCallHeaders := cloneHeader(opts.Headers)
	resp, err := m.provider.executeMultipart(ctx, endpointImageEdits, perCallHeaders, func(w *multipart.Writer) error {
		for _, field := range fields {
			if err := w.WriteField(field.name, field.value); err != nil {
				return err
			}
		}
		for _, blob := range blobs {
			if err := writeImagePart(w, blob); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return m.parseImageResponse(ctx, endpointURL, perCallHeaders, resp, RequestMetadata{FormFields: formFields}, imageWarnings(opts))
}

func (m *openAICompatibleImageModel) parseImageResponse(ctx context.Context, endpointURL string, perCallHeaders http.Header, resp *apiResponse, request RequestMetadata, warnings []Warning) (*ImageGenerateResult, error) {
	var decoded imageResponse
	if err := json.Unmarshal(resp.Body, &decoded); err != nil {
		return nil, err
	}
	var usage *ImageUsage
	if decoded.Usage != nil {
		usage = &ImageUsage{
			InputTokens:  decoded.Usage.InputTokens,
			OutputTokens: decoded.Usage.OutputTokens,
			TotalTokens:  decoded.Usage.TotalTokens,
		}
	}
	hasURLOnly := false
	for _, item := range decoded.Data {
		if item.B64JSON == "" && item.URL == "" {
			return nil, InvalidResponseDataError{
				Message: "Expected b64_json or url in the image response.",
				Data:    string(resp.Body),
			}
		}
		if item.B64JSON == "" {
			if _, err := parseAllowedImageURL(item.URL); err != nil {
				return nil, err
			}
			hasURLOnly = true
		}
	}
	images := make([]string, len(decoded.Data))
	var imageBytes [][]byte
	if !hasURLOnly {
		for i, item := range decoded.Data {
			images[i] = item.B64JSON
		}
	} else {
		imageBytes = make([][]byte, len(decoded.Data))
		for i, item := range decoded.Data {
			if item.B64JSON == "" {
				continue
			}
			raw, err := base64.StdEncoding.DecodeString(item.B64JSON)
			if err != nil {
				return nil, InvalidResponseDataError{
					Message: fmt.Sprintf("Invalid base64 image data at index %d: %v", i, err),
					Data:    string(resp.Body),
				}
			}
			imageBytes[i] = raw
			images[i] = item.B64JSON
		}
		for i, item := range decoded.Data {
			if item.B64JSON != "" {
				continue
			}
			downloaded, err := m.provider.downloadImageResponseURL(ctx, item.URL, endpointURL, perCallHeaders)
			if err != nil {
				return nil, err
			}
			imageBytes[i] = downloaded
			images[i] = base64.StdEncoding.EncodeToString(downloaded)
		}
	}
	return &ImageGenerateResult{
		Images:     images,
		ImageBytes: imageBytes,
		Usage:      usage,
		Warnings:   warnings,
		Request:    request,
		Response:   ImageResponseMetadata{Timestamp: imageNow(), ModelID: m.modelID, Headers: cloneHeader(resp.Headers)},
	}, nil
}

func imageWarnings(opts ImageGenerateOptions) []Warning {
	var warnings []Warning
	if opts.AspectRatio != "" {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "aspectRatio", Details: "This model does not support aspect ratio. Use size instead."})
	}
	if opts.Seed != nil {
		warnings = append(warnings, Warning{Type: "unsupported", Feature: "seed"})
	}
	return warnings
}

type imageField struct{ name, value string }

// mergeNormalizedImageProviderOptions normalizes camelCase image provider
// option keys within each provider namespace before merging the raw provider
// name and its camelCase alias so camelCase-namespace values override earlier
// snake_case values cleanly.
func mergeNormalizedImageProviderOptions(name string, opts ProviderOptions) map[string]any {
	merged := map[string]any{}
	mergeNamespace := func(key string) {
		ns, ok := opts[key]
		if !ok {
			return
		}
		normalized := maps.Clone(ns)
		normalizeImageProviderOptions(normalized)
		maps.Copy(merged, normalized)
	}
	mergeNamespace(name)
	if camel := toCamelCase(name); camel != name {
		mergeNamespace(camel)
	}
	return merged
}

// normalizeImageProviderOptions maps camelCase image provider option keys
// (responseFormat, outputFormat, outputCompression) to their OpenAI wire
// snake_case equivalents without injecting defaults such as response_format.
func normalizeImageProviderOptions(providerOptions map[string]any) {
	if len(providerOptions) == 0 {
		return
	}
	for _, mapping := range [][2]string{
		{"responseFormat", "response_format"},
		{"outputFormat", "output_format"},
		{"outputCompression", "output_compression"},
	} {
		camel, snake := mapping[0], mapping[1]
		if v, ok := providerOptions[camel]; ok {
			if existing, exists := providerOptions[snake]; !exists || existing == nil {
				providerOptions[snake] = v
			}
			delete(providerOptions, camel)
		}
	}
}

func imageEditFields(modelID string, opts ImageGenerateOptions, providerOptions map[string]any) ([]imageField, map[string][]string, error) {
	var fields []imageField
	formFields := map[string][]string{}
	add := func(name, value string) {
		fields = append(fields, imageField{name: name, value: value})
		formFields[name] = append(formFields[name], value)
	}
	add("model", modelID)
	if opts.Prompt != "" {
		add("prompt", opts.Prompt)
	}
	add("n", strconv.Itoa(opts.N))
	if opts.Size != "" {
		add("size", opts.Size)
	}
	normalizeImageProviderOptions(providerOptions)
	for k, v := range providerOptions {
		value, ok, err := formFieldValue(v)
		if err != nil {
			return nil, nil, err
		}
		if ok {
			add(k, value)
		}
	}
	return fields, formFields, nil
}

func formFieldValue(v any) (string, bool, error) {
	if v == nil {
		return "", false, nil
	}
	switch value := v.(type) {
	case string:
		return value, true, nil
	case bool:
		return strconv.FormatBool(value), true, nil
	case int:
		return strconv.Itoa(value), true, nil
	case int8:
		return strconv.FormatInt(int64(value), 10), true, nil
	case int16:
		return strconv.FormatInt(int64(value), 10), true, nil
	case int32:
		return strconv.FormatInt(int64(value), 10), true, nil
	case int64:
		return strconv.FormatInt(value, 10), true, nil
	case uint:
		return strconv.FormatUint(uint64(value), 10), true, nil
	case uint8:
		return strconv.FormatUint(uint64(value), 10), true, nil
	case uint16:
		return strconv.FormatUint(uint64(value), 10), true, nil
	case uint32:
		return strconv.FormatUint(uint64(value), 10), true, nil
	case uint64:
		return strconv.FormatUint(value, 10), true, nil
	case float32:
		return strconv.FormatFloat(float64(value), 'f', -1, 32), true, nil
	case float64:
		return strconv.FormatFloat(value, 'f', -1, 64), true, nil
	default:
		encoded, err := json.Marshal(value)
		if err != nil {
			return "", false, err
		}
		return string(encoded), true, nil
	}
}

func (m *openAICompatibleImageModel) imageBlobs(ctx context.Context, opts ImageGenerateOptions) ([]imageBlob, error) {
	blobs := make([]imageBlob, 0, len(opts.Files)+1)
	for _, file := range opts.Files {
		data, mediaType, err := m.convertImageFile(ctx, file)
		if err != nil {
			return nil, err
		}
		blobs = append(blobs, imageBlob{FieldName: "image", Data: data, MediaType: mediaType})
	}
	if opts.Mask != nil {
		data, mediaType, err := m.convertImageFile(ctx, *opts.Mask)
		if err != nil {
			return nil, err
		}
		blobs = append(blobs, imageBlob{FieldName: "mask", Data: data, MediaType: mediaType})
	}
	return blobs, nil
}

func (m *openAICompatibleImageModel) convertImageFile(ctx context.Context, file ImageFile) ([]byte, string, error) {
	switch file.Type {
	case "bytes":
		return append([]byte(nil), file.Data...), file.MediaType, nil
	case "base64":
		data, err := base64.StdEncoding.DecodeString(file.Base64)
		if err != nil {
			return nil, "", err
		}
		return data, file.MediaType, nil
	case "url":
		data, mediaType, err := m.provider.downloadImageURL(ctx, file.URL)
		if err != nil {
			return nil, "", err
		}
		return data, mediaType, nil
	default:
		return nil, "", fmt.Errorf("openaicompatible: unsupported image file type %q", file.Type)
	}
}

func writeImagePart(w *multipart.Writer, blob imageBlob) error {
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, blob.FieldName, blob.FieldName))
	if blob.MediaType != "" {
		header.Set("Content-Type", blob.MediaType)
	}
	part, err := w.CreatePart(header)
	if err != nil {
		return err
	}
	_, err = part.Write(blob.Data)
	return err
}

func (p *openAICompatibleProvider) executeMultipart(ctx context.Context, path string, perCall http.Header, build func(*multipart.Writer) error) (*apiResponse, error) {
	if p.err != nil {
		return nil, p.err
	}
	requestURL, err := p.requestURL(path)
	if err != nil {
		return nil, err
	}
	var lastErr error
	for attempt := 0; attempt <= p.retry.MaxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		headers, err := p.resolveRequestHeaders(ctx, perCall)
		if err != nil {
			return nil, err
		}
		var body bytes.Buffer
		writer := multipart.NewWriter(&body)
		if err := build(writer); err != nil {
			return nil, err
		}
		if err := writer.Close(); err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, requestURL, bytes.NewReader(body.Bytes()))
		if err != nil {
			return nil, err
		}
		for k, values := range headers {
			for _, v := range values {
				req.Header.Add(k, v)
			}
		}
		req.Header.Set("Content-Type", writer.FormDataContentType())
		if p.generateID != nil {
			req.Header.Set("x-request-id", p.generateID())
		}
		resp, err := p.fetch.Do(req)
		if err != nil {
			lastErr = err
			if !shouldRetry(resp, err) || attempt == p.retry.MaxRetries {
				return nil, err
			}
			if waitErr := p.waitBeforeRetry(ctx, attempt, resp, err); waitErr != nil {
				return nil, waitErr
			}
			continue
		}
		if resp == nil {
			lastErr = &APICallError{Message: "fetcher returned nil response and nil error", Retryable: true}
			if attempt == p.retry.MaxRetries {
				return nil, lastErr
			}
			if waitErr := p.waitBeforeRetry(ctx, attempt, nil, lastErr); waitErr != nil {
				return nil, waitErr
			}
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			apiErr := p.readAPIError(resp)
			lastErr = apiErr
			if apiErr.Retryable && attempt < p.retry.MaxRetries {
				if waitErr := p.waitBeforeRetry(ctx, attempt, resp, apiErr); waitErr != nil {
					return nil, waitErr
				}
				continue
			}
			return nil, apiErr
		}
		return p.readResponse(resp)
	}
	return nil, lastErr
}

func (p *openAICompatibleProvider) downloadImageURL(ctx context.Context, imageURL string) ([]byte, string, error) {
	return p.downloadImage(ctx, imageURL, func(context.Context) (http.Header, error) {
		return p.userAgentOnlyHeaders(), nil
	})
}

func (p *openAICompatibleProvider) downloadImageResponseURL(ctx context.Context, imageURL, endpointURL string, perCall http.Header) ([]byte, error) {
	targetURL, err := parseAllowedImageURL(imageURL)
	if err != nil {
		return nil, err
	}
	baseURL, err := url.Parse(endpointURL)
	if err != nil {
		return nil, err
	}
	isSameOrigin := sameOrigin(targetURL, baseURL)
	data, _, err := p.downloadImage(ctx, imageURL, func(ctx context.Context) (http.Header, error) {
		if isSameOrigin {
			return p.resolveRequestHeaders(ctx, perCall)
		}
		return p.userAgentOnlyHeaders(), nil
	})
	return data, err
}

func (p *openAICompatibleProvider) userAgentOnlyHeaders() http.Header {
	headers := http.Header{}
	if ua := p.headers.Get("User-Agent"); ua != "" {
		headers.Set("User-Agent", ua)
	}
	return headers
}

func (p *openAICompatibleProvider) downloadImage(ctx context.Context, imageURL string, resolveHeaders func(context.Context) (http.Header, error)) ([]byte, string, error) {
	parsedURL, err := parseAllowedImageURL(imageURL)
	if err != nil {
		return nil, "", err
	}
	var lastErr error
	for attempt := 0; attempt <= p.retry.MaxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, "", err
		}
		initialHeaders, err := resolveHeaders(ctx)
		if err != nil {
			return nil, "", err
		}
		resp, err := p.doSafeImageGet(ctx, parsedURL, initialHeaders)
		if err != nil {
			if resp != nil && resp.Body != nil {
				drainAndClose(resp.Body)
			}
			lastErr = err
			if isNonRetryableDownloadError(err) || !shouldRetry(resp, err) || attempt == p.retry.MaxRetries {
				return nil, "", err
			}
			if waitErr := p.waitBeforeRetry(ctx, attempt, resp, err); waitErr != nil {
				return nil, "", waitErr
			}
			continue
		}
		if resp == nil {
			lastErr = &APICallError{Message: "fetcher returned nil response and nil error", Retryable: true}
			if attempt == p.retry.MaxRetries {
				return nil, "", lastErr
			}
			if waitErr := p.waitBeforeRetry(ctx, attempt, nil, lastErr); waitErr != nil {
				return nil, "", waitErr
			}
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			apiErr := p.readAPIError(resp)
			lastErr = apiErr
			if apiErr.Retryable && attempt < p.retry.MaxRetries {
				if waitErr := p.waitBeforeRetry(ctx, attempt, resp, apiErr); waitErr != nil {
					return nil, "", waitErr
				}
				continue
			}
			return nil, "", apiErr
		}
		defer resp.Body.Close()
		body, truncated, err := readLimited(resp.Body, p.maxResponseBodyBytes)
		if err != nil {
			return nil, "", err
		}
		if truncated {
			return nil, "", &APICallError{
				Message:   "response body exceeded maximum size",
				Status:    resp.StatusCode,
				Headers:   cloneHeader(resp.Header),
				RequestID: resp.Header.Get("x-request-id"),
				Body:      body,
				Truncated: true,
				Retryable: false,
			}
		}
		return body, resp.Header.Get("Content-Type"), nil
	}
	return nil, "", lastErr
}

func (p *openAICompatibleProvider) doSafeImageGet(ctx context.Context, startURL *url.URL, initialHeaders http.Header) (*http.Response, error) {
	if httpClient, ok := p.fetch.(*http.Client); ok {
		client := *httpClient
		client.Jar = nil
		origCheckRedirect := httpClient.CheckRedirect
		client.CheckRedirect = func(req *http.Request, via []*http.Request) error {
			if len(via) > maxImageDownloadRedirects {
				return errTooManyRedirects
			}
			prev := via[len(via)-1]
			if isHTTPSDowngrade(prev.URL, req.URL) {
				return errHTTPSDowngradeRedirect
			}
			if !isAllowedImageScheme(req.URL) {
				return fmt.Errorf("%w: %q", errUnsupportedImageScheme, req.URL.Scheme)
			}
			for _, v := range via {
				if !sameOrigin(v.URL, req.URL) {
					stripNonUserAgentHeaders(req.Header)
					break
				}
			}
			if origCheckRedirect != nil {
				if err := origCheckRedirect(req, via); err != nil {
					if errors.Is(err, http.ErrUseLastResponse) {
						return err
					}
					return &nonRetryableDownloadError{err: err}
				}
			}
			return nil
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, startURL.String(), nil)
		if err != nil {
			return nil, err
		}
		copyHeaders(req.Header, initialHeaders)
		return client.Do(req)
	}

	currentURL := startURL
	currentHeaders := cloneHeader(initialHeaders)
	for redirects := 0; ; redirects++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, currentURL.String(), nil)
		if err != nil {
			return nil, err
		}
		copyHeaders(req.Header, currentHeaders)
		resp, err := p.fetch.Do(req)
		if err != nil || resp == nil {
			return resp, err
		}
		if !isRedirectStatus(resp.StatusCode) {
			return resp, nil
		}
		location := resp.Header.Get("Location")
		if location == "" {
			return resp, nil
		}
		drainAndClose(resp.Body)
		if redirects >= maxImageDownloadRedirects {
			return nil, errTooManyRedirects
		}
		locURL, err := url.Parse(location)
		if err != nil {
			return nil, fmt.Errorf("%w %q: %w", errInvalidRedirectURL, location, err)
		}
		nextURL := currentURL.ResolveReference(locURL)
		if isHTTPSDowngrade(currentURL, nextURL) {
			return nil, errHTTPSDowngradeRedirect
		}
		if !isAllowedImageScheme(nextURL) {
			return nil, fmt.Errorf("%w: %q", errUnsupportedImageScheme, nextURL.Scheme)
		}
		if !sameOrigin(currentURL, nextURL) {
			stripNonUserAgentHeaders(currentHeaders)
		}
		currentURL = nextURL
	}
}

func parseAllowedImageURL(raw string) (*url.URL, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return nil, err
	}
	if !isAllowedImageScheme(u) {
		return nil, fmt.Errorf("%w: %q", errUnsupportedImageScheme, u.Scheme)
	}
	return u, nil
}

func isAllowedImageScheme(u *url.URL) bool {
	if u == nil || u.Hostname() == "" {
		return false
	}
	return strings.EqualFold(u.Scheme, "http") || strings.EqualFold(u.Scheme, "https")
}

func isHTTPSDowngrade(from, to *url.URL) bool {
	return from != nil && to != nil &&
		strings.EqualFold(from.Scheme, "https") &&
		strings.EqualFold(to.Scheme, "http")
}

func isRedirectStatus(status int) bool {
	switch status {
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther, http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
		return true
	default:
		return false
	}
}

func isNonRetryableDownloadError(err error) bool {
	if _, ok := errors.AsType[*nonRetryableDownloadError](err); ok {
		return true
	}
	return errors.Is(err, errHTTPSDowngradeRedirect) ||
		errors.Is(err, errTooManyRedirects) ||
		errors.Is(err, errUnsupportedImageScheme) ||
		errors.Is(err, errInvalidRedirectURL) ||
		errors.Is(err, context.Canceled) ||
		errors.Is(err, context.DeadlineExceeded)
}

func sameOrigin(a, b *url.URL) bool {
	if a == nil || b == nil {
		return false
	}
	if a.Scheme == "" || b.Scheme == "" || a.Hostname() == "" || b.Hostname() == "" {
		return false
	}
	return strings.EqualFold(a.Scheme, b.Scheme) &&
		strings.EqualFold(a.Hostname(), b.Hostname()) &&
		effectivePort(a) == effectivePort(b)
}

func effectivePort(u *url.URL) string {
	if port := u.Port(); port != "" {
		return port
	}
	switch strings.ToLower(u.Scheme) {
	case "http":
		return "80"
	case "https":
		return "443"
	default:
		return ""
	}
}

func stripNonUserAgentHeaders(h http.Header) {
	ua := slices.Clone(h.Values("User-Agent"))
	clear(h)
	for _, v := range ua {
		h.Add("User-Agent", v)
	}
}

func copyHeaders(dst, src http.Header) {
	for k, values := range src {
		for _, v := range values {
			dst.Add(k, v)
		}
	}
}

func cloneProviderOptions(opts ProviderOptions) ProviderOptions {
	if opts == nil {
		return nil
	}
	out := make(ProviderOptions, len(opts))
	for key, values := range opts {
		cloned := make(map[string]any, len(values))
		for k, v := range values {
			cloned[k] = v
		}
		out[key] = cloned
	}
	return out
}
