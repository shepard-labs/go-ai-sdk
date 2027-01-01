package openrouter

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const defaultImageMediaType = "image/png"

var (
	zeroPrefix      = netip.MustParsePrefix("0.0.0.0/8")
	cgnatPrefix     = netip.MustParsePrefix("100.64.0.0/10")
	benchmarkPrefix = netip.MustParsePrefix("198.18.0.0/15")
)

type imageModel struct {
	provider *openRouterProvider
	modelID  string
	options  ImageOptions
}

func (m *imageModel) ModelID() string           { return m.modelID }
func (m *imageModel) Provider() string          { return "openrouter.image" }
func (m *imageModel) MaxImagesPerCall() int     { return defaultMaxImages }
func (m *imageModel) SupportsFileInputs() *bool { return new(true) }
func (m *imageModel) SupportsMaskInputs() *bool { return new(false) }

func (m *imageModel) DoGenerate(ctx context.Context, opts ImageGenerateOptions) (*ImageGenerateResult, error) {
	if m.modelID == "" {
		return nil, ErrMissingModelID
	}
	if opts.Mask != nil {
		return nil, UnsupportedFunctionalityError{Message: "image inpainting (mask parameter)"}
	}
	body := map[string]any{"model": m.modelID, "prompt": opts.Prompt}
	if opts.N > 0 {
		body["n"] = opts.N
	}
	if opts.Size != "" {
		body["size"] = opts.Size
	}
	if opts.AspectRatio != "" {
		body["aspect_ratio"] = opts.AspectRatio
	}
	if opts.Quality != "" {
		body["quality"] = opts.Quality
	}
	if opts.Background != "" {
		body["background"] = opts.Background
	}
	if opts.OutputCompression != nil {
		body["output_compression"] = *opts.OutputCompression
	}
	if opts.Seed != nil {
		body["seed"] = *opts.Seed
	}
	if len(opts.InputFiles) > 0 {
		references := make([]map[string]any, 0, len(opts.InputFiles))
		for _, f := range opts.InputFiles {
			references = append(references, imageInputReference(f))
		}
		body["input_references"] = references
	}
	if m.options.User != "" {
		body["user"] = m.options.User
	}
	mergeBody(body, m.provider.extraBody)
	mergeBody(body, m.options.ExtraBody)
	mergeOpenRouterOptionsExcluding(body, opts.ProviderOptions, "provider")
	applyMergedProviderRouting(
		body,
		[]any{
			m.options.Provider,
			mapValue(m.provider.extraBody, "provider"),
			mapValue(m.options.ExtraBody, "provider"),
		},
		opts.ProviderOptions,
	)

	var resp imageResponse
	_, h, err := m.provider.postJSONOnce(ctx, "/images", body, opts.Headers, &resp)
	if err != nil {
		return nil, err
	}
	if len(resp.Data) == 0 {
		return nil, NoContentGeneratedError{Message: "No images in response"}
	}

	images, imageData, err := m.resolveImages(ctx, resp.Data, resp.ExpiresAt)
	if err != nil {
		return nil, err
	}

	imageMetadata := make([]map[string]any, len(resp.Data))
	hasMetadata := false
	for i, item := range resp.Data {
		meta := map[string]any{}
		if item.URL != "" {
			meta["url"] = item.URL
		}
		if item.MediaType != "" {
			meta["mediaType"] = item.MediaType
		}
		if item.URL != "" && resp.ExpiresAt != nil {
			meta["expiresAt"] = *resp.ExpiresAt
		}
		if len(meta) > 0 {
			hasMetadata = true
		}
		imageMetadata[i] = meta
	}

	var metadata ProviderMetadata
	if hasMetadata {
		metadata = ProviderMetadata{
			"openrouter": map[string]any{
				"images": imageMetadata,
			},
		}
	}

	rb, _ := json.Marshal(body)
	var usage *ImageUsage
	if resp.Usage != nil {
		usage = &ImageUsage{
			InputTokens:  resp.Usage.PromptTokens,
			OutputTokens: resp.Usage.CompletionTokens,
			TotalTokens:  resp.Usage.TotalTokens,
		}
	}
	return &ImageGenerateResult{
		Images:           images,
		ImageData:        imageData,
		Warnings:         []Warning{},
		ProviderMetadata: metadata,
		Usage:            usage,
		Request:          RequestMetadata{Body: rb},
		Response: ImageResponseMetadata{
			ID:        resp.ID,
			ModelID:   cmp.Or(resp.Model, m.modelID),
			Headers:   h,
			Timestamp: time.Now(),
		},
	}, nil
}

func (m *imageModel) resolveImages(ctx context.Context, data []imageResponseItem, expiresAt *int64) ([]string, []ImageData, error) {
	// Validate all response items up front before issuing any downloads.
	downloadIndices := make([]int, 0, len(data))
	for i, item := range data {
		hasB64 := strings.TrimSpace(item.Base64) != ""
		hasURL := strings.TrimSpace(item.URL) != ""
		if !hasB64 && !hasURL {
			return nil, nil, InvalidResponseDataError{Message: "image response item must include either b64_json or url"}
		}
		if !hasB64 && !strings.HasPrefix(item.URL, "data:") {
			downloadIndices = append(downloadIndices, i)
		}
	}

	images := make([]string, len(data))
	imageData := make([]ImageData, len(data))

	// Resolve inline b64_json and data: URLs directly.
	for i, item := range data {
		var expires int64
		if item.URL != "" && expiresAt != nil {
			expires = *expiresAt
		}
		if b64 := strings.TrimSpace(item.Base64); b64 != "" {
			mediaType := item.MediaType
			if payload, mt, ok := parseBase64DataURL(b64); ok {
				b64 = payload
				mediaType = cmp.Or(mediaType, mt)
			}
			images[i] = b64
			imageData[i] = ImageData{
				Base64:    b64,
				URL:       item.URL,
				MediaType: mediaType,
				ExpiresAt: expires,
			}
			continue
		}
		if strings.HasPrefix(item.URL, "data:") {
			payload, mt, ok := parseBase64DataURL(item.URL)
			if !ok {
				return nil, nil, InvalidResponseDataError{Message: "invalid image data URL"}
			}
			images[i] = payload
			imageData[i] = ImageData{
				Base64:    payload,
				URL:       item.URL,
				MediaType: cmp.Or(item.MediaType, mt),
				ExpiresAt: expires,
			}
		}
	}

	if len(downloadIndices) == 0 {
		return images, imageData, nil
	}

	if len(downloadIndices) == 1 {
		idx := downloadIndices[0]
		item := data[idx]
		raw, err := m.downloadImageURL(ctx, item.URL)
		if err != nil {
			return nil, nil, err
		}
		b64 := base64.StdEncoding.EncodeToString(raw)
		var expires int64
		if expiresAt != nil {
			expires = *expiresAt
		}
		images[idx] = b64
		imageData[idx] = ImageData{
			Base64:    b64,
			URL:       item.URL,
			MediaType: item.MediaType,
			ExpiresAt: expires,
		}
		return images, imageData, nil
	}

	downloadCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var (
		firstErrOnce sync.Once
		firstErr     error
		wg           sync.WaitGroup
	)
	for _, idx := range downloadIndices {
		item := data[idx]
		wg.Go(func() {
			raw, err := m.downloadImageURL(downloadCtx, item.URL)
			if err != nil {
				firstErrOnce.Do(func() { firstErr = err })
				cancel()
				return
			}
			b64 := base64.StdEncoding.EncodeToString(raw)
			var expires int64
			if expiresAt != nil {
				expires = *expiresAt
			}
			images[idx] = b64
			imageData[idx] = ImageData{
				Base64:    b64,
				URL:       item.URL,
				MediaType: item.MediaType,
				ExpiresAt: expires,
			}
		})
	}
	wg.Wait()

	if firstErr != nil {
		return nil, nil, firstErr
	}
	return images, imageData, nil
}

func (p *openRouterProvider) imageDownloadFetcher() Fetcher {
	p.imageClientOnce.Do(func() {
		client, ok := p.fetch.(*http.Client)
		if !ok {
			p.imageClient = p.fetch
			return
		}
		cloned := *client
		origCheckRedirect := client.CheckRedirect
		cloned.CheckRedirect = func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("stopped after 10 redirects")
			}
			if err := validateImageDownloadURL(req.URL.String(), p.baseURL); err != nil {
				return err
			}
			if origCheckRedirect != nil {
				return origCheckRedirect(req, via)
			}
			return nil
		}
		var baseTr *http.Transport
		if client.Transport == nil {
			baseTr = http.DefaultTransport.(*http.Transport)
		} else if tr, ok := client.Transport.(*http.Transport); ok && (p.usesDefaultFetch || tr.DialContext == nil) {
			baseTr = tr
		}
		if baseTr != nil {
			tr := baseTr.Clone()
			tr.DialContext = newSafeImageDialContext(p.baseURL)
			cloned.Transport = tr
		}
		p.imageClient = &cloned
	})
	return p.imageClient
}

func newSafeImageDialContext(trustedBaseURL string) func(ctx context.Context, network, addr string) (net.Conn, error) {
	trustedHost, trustedPort := trustedOriginHostPort(trustedBaseURL)
	plainDialer := &net.Dialer{
		Timeout:   30 * time.Second,
		KeepAlive: 30 * time.Second,
	}
	safeDialer := &net.Dialer{
		Timeout:   30 * time.Second,
		KeepAlive: 30 * time.Second,
		Control: func(_, address string, _ syscall.RawConn) error {
			host, _, err := net.SplitHostPort(address)
			if err != nil {
				return fmt.Errorf("refusing to download image from invalid address %q: %w", address, err)
			}
			addr, err := netip.ParseAddr(host)
			if err != nil {
				return fmt.Errorf("refusing to download image from invalid IP %q: %w", host, err)
			}
			if isDisallowedImageIP(addr.Unmap()) {
				return fmt.Errorf("refusing to download image from private or loopback IP %q", host)
			}
			return nil
		},
	}
	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		if trustedHost != "" {
			if host, port, err := net.SplitHostPort(addr); err == nil &&
				strings.EqualFold(host, trustedHost) && port == trustedPort {
				return plainDialer.DialContext(ctx, network, addr)
			}
		}
		return safeDialer.DialContext(ctx, network, addr)
	}
}

func trustedOriginHostPort(trustedBaseURL string) (host, port string) {
	if trustedBaseURL == "" {
		return "", ""
	}
	u, err := url.Parse(trustedBaseURL)
	if err != nil || u.Hostname() == "" {
		return "", ""
	}
	return u.Hostname(), normalizedPort(u)
}

func (m *imageModel) downloadImageURL(ctx context.Context, rawURL string) ([]byte, error) {
	if err := validateImageDownloadURL(rawURL, m.provider.baseURL); err != nil {
		return nil, &APICallError{Message: err.Error(), Retryable: false, Cause: err}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, &APICallError{Message: err.Error(), Retryable: false, Cause: err}
	}
	resp, err := m.provider.imageDownloadFetcher().Do(req)
	if err != nil {
		return nil, &APICallError{Message: err.Error(), Retryable: false, Cause: err}
	}
	var raw []byte
	var readErr error
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		raw, readErr = readLimitedStrict(resp.Body, m.provider.maxResponseBodyBytes)
	} else {
		raw, readErr = readLimited(resp.Body, m.provider.maxErrorResponseBytes)
	}
	_ = resp.Body.Close()
	if readErr != nil {
		return nil, &APICallError{Message: readErr.Error(), Retryable: false, Cause: readErr}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		apiErr := parseAPIError(resp.StatusCode, raw)
		apiErr.Retryable = false
		return nil, apiErr
	}
	return raw, nil
}

func validateImageDownloadURL(rawURL, trustedBaseURL string) error {
	u, err := url.Parse(rawURL)
	if err != nil {
		return fmt.Errorf("invalid image URL %q: %w", rawURL, err)
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return fmt.Errorf("refusing to download image from unsupported scheme %q", u.Scheme)
	}
	host := u.Hostname()
	if host == "" {
		return fmt.Errorf("invalid image URL %q: missing host", rawURL)
	}

	if sameOrigin(u, trustedBaseURL) {
		return nil
	}

	normalizedHost := strings.ToLower(strings.TrimSuffix(host, "."))
	if normalizedHost == "localhost" ||
		strings.HasSuffix(normalizedHost, ".localhost") ||
		strings.HasSuffix(normalizedHost, ".local") ||
		strings.HasSuffix(normalizedHost, ".internal") {
		return fmt.Errorf("refusing to download image from private host %q", host)
	}

	if addr, err := netip.ParseAddr(normalizedHost); err == nil {
		if isDisallowedImageIP(addr.Unmap()) {
			return fmt.Errorf("refusing to download image from private or loopback IP %q", host)
		}
		return nil
	}
	if isNonCanonicalIPv4(normalizedHost) {
		return fmt.Errorf("refusing to download image from non-canonical IP host %q", host)
	}
	return nil
}

// isNonCanonicalIPv4 detects decimal, hex, octal, or shorthand IPv4 literals
// (e.g. "2130706433", "0x7f000001", "0177.0.0.1", "127.1") that netip.ParseAddr
// does not parse as canonical dotted-quad IPv4.
func isNonCanonicalIPv4(host string) bool {
	parts := strings.Split(host, ".")
	if len(parts) == 0 || len(parts) > 4 {
		return false
	}
	for _, part := range parts {
		if part == "" {
			return false
		}
		if _, err := strconv.ParseUint(part, 0, 32); err != nil {
			return false
		}
	}
	return true
}

func sameOrigin(u *url.URL, trustedBaseURL string) bool {
	if trustedBaseURL == "" {
		return false
	}
	trusted, err := url.Parse(trustedBaseURL)
	if err != nil || trusted.Hostname() == "" {
		return false
	}
	if !strings.EqualFold(u.Scheme, trusted.Scheme) {
		return false
	}
	if !strings.EqualFold(u.Hostname(), trusted.Hostname()) {
		return false
	}
	return normalizedPort(u) == normalizedPort(trusted)
}

func normalizedPort(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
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

func isDisallowedImageIP(addr netip.Addr) bool {
	return addr.IsLoopback() ||
		addr.IsPrivate() ||
		addr.IsLinkLocalUnicast() ||
		addr.IsLinkLocalMulticast() ||
		addr.IsMulticast() ||
		addr.IsUnspecified() ||
		zeroPrefix.Contains(addr) ||
		cgnatPrefix.Contains(addr) ||
		benchmarkPrefix.Contains(addr)
}

func parseBase64DataURL(s string) (payload, mediaType string, ok bool) {
	rest, isData := strings.CutPrefix(s, "data:")
	if !isData {
		return "", "", false
	}
	header, body, hasComma := strings.Cut(rest, ",")
	if !hasComma || !strings.HasSuffix(header, ";base64") || body == "" {
		return "", "", false
	}
	mt, _, _ := strings.Cut(header, ";")
	return body, mt, true
}

func imageInputReference(f FileContent) map[string]any {
	media := cmp.Or(f.MediaType, defaultImageMediaType)
	var refURL string
	switch v := f.Data.(type) {
	case string:
		if strings.HasPrefix(v, "http://") || strings.HasPrefix(v, "https://") || strings.HasPrefix(v, "data:") {
			refURL = v
		} else {
			refURL = "data:" + media + ";base64," + v
		}
	case []byte:
		refURL = "data:" + media + ";base64," + base64.StdEncoding.EncodeToString(v)
	default:
		f.MediaType = media
		refURL, _ = fileURL(f)
	}
	return map[string]any{"type": "image_url", "image_url": map[string]any{"url": refURL}}
}

type imageResponseItem struct {
	Base64    string `json:"b64_json"`
	URL       string `json:"url"`
	MediaType string `json:"media_type"`
}

type imageResponse struct {
	ID        string              `json:"id"`
	Model     string              `json:"model"`
	Created   int64               `json:"created"`
	ExpiresAt *int64              `json:"expires_at"`
	Data      []imageResponseItem `json:"data"`
	Usage     *struct {
		PromptTokens     int     `json:"prompt_tokens"`
		CompletionTokens int     `json:"completion_tokens"`
		TotalTokens      int     `json:"total_tokens"`
		Cost             float64 `json:"cost"`
	} `json:"usage"`
}
