package anthropic

import (
	"context"
	"errors"
	"math/rand"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"os"
	"strings"
	"time"
)

const defaultBaseURL = "https://api.anthropic.com/v1"
const anthropicVersion = "2023-06-01"
const defaultMaxResponseBodyBytes int64 = 32 << 20
const defaultMaxErrorBodyBytes int64 = 1 << 20

var ErrMultipleAuthMethods = errors.New("anthropic: APIKey and AuthToken cannot both be set")

// ErrMultipleAuthTokens is reported when both AuthToken and AuthTokenProvider
// are configured. Set only one static or provider-based token source.
var ErrMultipleAuthTokens = errors.New("anthropic: AuthToken and AuthTokenProvider cannot both be set")

type Fetcher interface {
	Do(req *http.Request) (*http.Response, error)
}

type IDGenerator func() string

// AuthTokenProvider resolves a bearer token for an outgoing request. A function
// value covers both synchronous providers (returning a cached or static token)
// and asynchronous ones (performing a token exchange or refresh over the network
// while honoring ctx). It receives the in-flight request's context.
type AuthTokenProvider func(ctx context.Context) (string, error)

type RetryOptions struct {
	MaxRetries int
	BaseDelay  time.Duration
	MaxDelay   time.Duration
	Jitter     bool
}

type ProviderSettings struct {
	BaseURL   string
	APIKey    string
	AuthToken string
	// AuthTokenProvider supplies a bearer token for each request, enabling
	// refreshable credentials. It cannot be combined with AuthToken or APIKey;
	// when set, environment credential fallback is skipped just like AuthToken.
	AuthTokenProvider     AuthTokenProvider
	Headers               http.Header
	Fetch                 Fetcher
	GenerateID            IDGenerator
	Name                  string
	Logger                Logger
	Retry                 *RetryOptions
	MaxResponseBodyBytes  int64
	MaxErrorResponseBytes int64
}

var Anthropic = CreateAnthropic(ProviderSettings{})

type anthropicProvider struct {
	baseURL               string
	headers               http.Header
	fetch                 Fetcher
	authTokenProvider     AuthTokenProvider
	generateID            IDGenerator
	name                  string
	logger                Logger
	retry                 RetryOptions
	maxResponseBodyBytes  int64
	maxErrorResponseBytes int64
	err                   error
}

func CreateAnthropic(opts ProviderSettings) Provider {
	baseURL := normalizeBaseURL(opts.BaseURL)
	p := &anthropicProvider{
		baseURL:               baseURL,
		headers:               make(http.Header),
		fetch:                 opts.Fetch,
		authTokenProvider:     opts.AuthTokenProvider,
		generateID:            opts.GenerateID,
		name:                  valueOrDefault(opts.Name, "anthropic"),
		logger:                opts.Logger,
		retry:                 defaultRetryOptions(opts.Retry),
		maxResponseBodyBytes:  maxPositiveOrDefault(opts.MaxResponseBodyBytes, defaultMaxResponseBodyBytes),
		maxErrorResponseBytes: maxPositiveOrDefault(opts.MaxErrorResponseBytes, defaultMaxErrorBodyBytes),
	}
	if parsed, err := url.ParseRequestURI(baseURL); err != nil || parsed.Scheme == "" || parsed.Host == "" {
		if err == nil {
			err = errors.New("base URL must include a scheme and host")
		}
		p.err = &InvalidBaseURLError{URL: baseURL, Cause: err}
	}
	if p.logger == nil {
		p.logger = noopLogger{}
	}
	if p.fetch == nil {
		p.fetch = defaultHTTPClient()
	}

	for k, values := range opts.Headers {
		for _, v := range values {
			p.headers.Add(k, v)
		}
	}

	apiKey := opts.APIKey
	authToken := opts.AuthToken
	hasTokenProvider := opts.AuthTokenProvider != nil
	if apiKey == "" && authToken == "" && !hasTokenProvider {
		apiKey = os.Getenv("ANTHROPIC_API_KEY")
		authToken = os.Getenv("ANTHROPIC_AUTH_TOKEN")
	}
	if p.err == nil {
		switch {
		case apiKey != "" && (authToken != "" || hasTokenProvider):
			p.err = ErrMultipleAuthMethods
		case authToken != "" && hasTokenProvider:
			p.err = ErrMultipleAuthTokens
		}
	}
	if apiKey != "" {
		p.headers.Set("x-api-key", apiKey)
	}
	if authToken != "" {
		p.headers.Set("Authorization", "Bearer "+authToken)
	}
	p.headers.Set("anthropic-version", anthropicVersion)
	p.headers.Set("User-Agent", "ai-sdk-go/anthropic/"+Version)

	return p
}

func normalizeBaseURL(baseURL string) string {
	if baseURL == "" {
		return defaultBaseURL
	}
	if baseURL == "https://api.anthropic.com" || baseURL == "https://api.anthropic.com/" {
		return defaultBaseURL
	}
	return baseURL
}

func defaultRetryOptions(opts *RetryOptions) RetryOptions {
	retry := RetryOptions{MaxRetries: 2, BaseDelay: 200 * time.Millisecond, MaxDelay: 2 * time.Second, Jitter: true}
	if opts == nil {
		return retry
	}
	retry.MaxRetries = opts.MaxRetries
	if opts.BaseDelay > 0 {
		retry.BaseDelay = opts.BaseDelay
	}
	if opts.MaxDelay > 0 {
		retry.MaxDelay = opts.MaxDelay
	}
	retry.Jitter = opts.Jitter
	if opts.MaxRetries < 0 {
		retry.MaxRetries = 0
	}
	if retry.MaxDelay < retry.BaseDelay {
		retry.MaxDelay = retry.BaseDelay
	}
	return retry
}

func defaultHTTPClient() *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 100
	transport.MaxIdleConnsPerHost = 20
	transport.IdleConnTimeout = 90 * time.Second
	transport.TLSHandshakeTimeout = 10 * time.Second
	transport.ExpectContinueTimeout = time.Second
	transport.ResponseHeaderTimeout = 2 * time.Minute
	return &http.Client{
		Transport: preSendMarkingTransport{base: transport},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

type preSendMarkingTransport struct{ base http.RoundTripper }

func (t preSendMarkingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	wroteRequest := false
	trace := &httptrace.ClientTrace{WroteRequest: func(httptrace.WroteRequestInfo) {
		wroteRequest = true
	}}
	req = req.WithContext(httptrace.WithClientTrace(req.Context(), trace))
	resp, err := t.base.RoundTrip(req)
	if err != nil && !wroteRequest {
		return resp, NewPreSendTransportError(err)
	}
	return resp, err
}

func (p *anthropicProvider) retryDelay(attempt int, resp *http.Response) time.Duration {
	if resp != nil {
		if delay, ok := retryAfterDelay(resp.Header.Get("Retry-After")); ok {
			return delay
		}
	}
	delay := p.retry.BaseDelay
	for range attempt {
		delay *= 2
		if delay >= p.retry.MaxDelay {
			delay = p.retry.MaxDelay
			break
		}
	}
	if p.retry.Jitter && delay > 0 {
		return time.Duration(rand.Int63n(int64(delay)))
	}
	return delay
}

func retryAfterDelay(value string) (time.Duration, bool) {
	if value == "" {
		return 0, false
	}
	if seconds, err := time.ParseDuration(value + "s"); err == nil {
		return seconds, true
	}
	when, err := http.ParseTime(value)
	if err != nil {
		return 0, false
	}
	delay := time.Until(when)
	if delay < 0 {
		delay = 0
	}
	return delay, true
}

func (p *anthropicProvider) Model(modelID string, opts ...ModelOptions) LanguageModel {
	return p.LanguageModel(modelID, opts...)
}

func (p *anthropicProvider) LanguageModel(modelID string, opts ...ModelOptions) LanguageModel {
	mo := ModelOptions{StructuredOutputMode: StructuredOutputModeAuto}
	toolStreaming := true
	mo.ToolStreaming = &toolStreaming
	if len(opts) > 0 {
		mo = opts[0]
		if mo.StructuredOutputMode == "" {
			mo.StructuredOutputMode = StructuredOutputModeAuto
		}
		if mo.ToolStreaming == nil {
			mo.ToolStreaming = &toolStreaming
		}
	}
	return &anthropicLanguageModel{provider: p, modelID: modelID, options: mo}
}

func (p *anthropicProvider) Chat(modelID string, opts ...ModelOptions) LanguageModel {
	return p.LanguageModel(modelID, opts...)
}

func (p *anthropicProvider) Messages(modelID string, opts ...ModelOptions) LanguageModel {
	return p.LanguageModel(modelID, opts...)
}

func (p *anthropicProvider) Tools() Tools { return Tools{ToolNameMapping: ToolNameMapping{}} }
func (p *anthropicProvider) Name() string { return p.name }
func (p *anthropicProvider) Err() error   { return p.err }

func valueOrDefault(value, fallback string) string {
	if value != "" {
		return value
	}
	return fallback
}

func maxPositiveOrDefault(value, fallback int64) int64 {
	if value > 0 {
		return value
	}
	return fallback
}

func (p *anthropicProvider) headersForOptions(opts ModelOptions) (http.Header, error) {
	betas, err := betaHeadersForOptions(opts, p.headers.Values("anthropic-beta"))
	if err != nil {
		return nil, err
	}
	headers := make(http.Header)
	for k, values := range p.headers {
		for _, v := range values {
			headers.Add(k, v)
		}
	}
	for _, beta := range betas {
		headers.Add("anthropic-beta", beta)
	}
	return headers, nil
}

// NOTE: upstream @ai-sdk/anthropic@4.0.129 defaults to mcp-client-2025-04-04 when
// no explicit MCP connector beta is given, but this package has already moved to
// mcp-client-2025-11-20 (with mcp_toolset toolsets) by default, so keep it.
const defaultMCPBeta = "mcp-client-2025-11-20"
const mcpToolsetsMinBeta = "mcp-client-2025-11-20"
const mcpConnectorConflictMessage = "Select only one MCP connector beta across headers and anthropicBeta."

func splitBetaValues(values []string) []string {
	var out []string
	for _, value := range values {
		for _, beta := range strings.Split(value, ",") {
			beta = strings.TrimSpace(beta)
			if beta != "" {
				out = append(out, beta)
			}
		}
	}
	return out
}

// explicitMCPBeta returns the lowercased single distinct mcp-client-* beta
// explicitly supplied across header values and AnthropicBeta, or "" when none
// was given.
func explicitMCPBeta(headerBetas, anthropicBeta []string) (string, error) {
	seen := map[string]struct{}{}
	selected := ""
	for _, beta := range splitBetaValues(append(append([]string(nil), headerBetas...), anthropicBeta...)) {
		beta = strings.ToLower(beta)
		if !strings.HasPrefix(beta, "mcp-client-") {
			continue
		}
		if _, ok := seen[beta]; ok {
			continue
		}
		seen[beta] = struct{}{}
		selected = beta
	}
	if len(seen) > 1 {
		return "", &InvalidArgumentError{Argument: "anthropic-beta", Message: mcpConnectorConflictMessage}
	}
	return selected, nil
}

func betaHeadersForOptions(opts ModelOptions, headerBetas []string) ([]string, error) {
	explicitMCP, err := explicitMCPBeta(headerBetas, opts.AnthropicBeta)
	if err != nil {
		return nil, err
	}
	seen := map[string]struct{}{}
	for _, beta := range splitBetaValues(headerBetas) {
		seen[strings.ToLower(beta)] = struct{}{}
	}
	var betas []string
	add := func(beta string) {
		if beta == "" {
			return
		}
		key := strings.ToLower(beta)
		if _, ok := seen[key]; ok {
			return
		}
		seen[key] = struct{}{}
		betas = append(betas, beta)
	}
	if opts.StructuredOutputMode != "" && opts.StructuredOutputMode != StructuredOutputModeAuto {
		add("structured-outputs-2025-11-13")
	}
	if opts.Container != nil && len(opts.Container.Skills) > 0 {
		add("skills-2025-10-02")
		add("files-api-2025-04-14")
	}
	if len(opts.MCPServers) > 0 && explicitMCP == "" {
		add(defaultMCPBeta)
	}
	if opts.ContextManagement != nil && len(opts.ContextManagement.Edits) > 0 {
		add("context-management-2025-06-27")
		for _, edit := range opts.ContextManagement.Edits {
			if _, ok := edit.(CompactEdit); ok {
				add("compact-2026-01-12")
			}
		}
	}
	if opts.TaskBudget != nil {
		add("task-budgets-2026-03-13")
	}
	if opts.Speed == "fast" {
		add("fast-mode-2026-02-01")
	}
	if thinking := opts.effectiveThinking; thinking != nil {
		if thinking.Display == string(ThinkingDisplayUpdates) {
			add("thinking-display-updates-2026-08-18")
		}
		if thinking.BlockBinding != nil {
			add("thinking-binding-controls-2026-08-01")
		}
	} else if opts.Thinking != nil {
		if opts.Thinking.Display == ThinkingDisplayUpdates {
			add("thinking-display-updates-2026-08-18")
		}
		if opts.Thinking.BlockBinding != nil {
			add("thinking-binding-controls-2026-08-01")
		}
	}
	for _, tool := range opts.RequestTools {
		switch tool.ID {
		case "anthropic.code_execution_20250522":
			add("code-execution-2025-05-22")
		case "anthropic.code_execution_20250825", "anthropic.code_execution_20260120":
			add("code-execution-2025-08-25")
		case "anthropic.computer_20251124":
			add("computer-use-2025-11-24")
		// NOTE: anthropic.computer_toolset_20260801 intentionally has no beta
		// case: upstream @ai-sdk/anthropic@4.0.79 prepare-tools adds no beta
		// for the computer toolset, so none is required here either.
		case "anthropic.text_editor_20250728":
			add("text-editor-2025-07-28")
		case "anthropic.web_fetch_20250910":
			add("web-fetch-2025-09-10")
		case "anthropic.web_search_20250305":
			add("web-search-2025-03-05")
		case "anthropic.web_fetch_20260209", "anthropic.web_search_20260209", "anthropic.web_fetch_20260318", "anthropic.web_search_20260318":
			add("code-execution-web-tools-2026-02-09")
		case "anthropic.advisor_20260301":
			add("advisor-tool-2026-03-01")
		}
		if len(tool.InputExamples) > 0 || len(tool.AllowedCallers) > 0 {
			add("advanced-tool-use-2025-11-20")
		}
	}
	for _, beta := range opts.promptBetas {
		add(beta)
	}
	for _, beta := range splitBetaValues(opts.AnthropicBeta) {
		add(beta)
	}
	return betas, nil
}
