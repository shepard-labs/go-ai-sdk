package google

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"unicode/utf8"
)

// ErrMissingBaseURL is returned when ProviderSettings.BaseURL is empty and no
// default can be applied (should not occur in normal usage since CreateGoogle
// falls back to defaultBaseURL).
var ErrMissingBaseURL = errors.New("google: BaseURL is required")

// ErrMissingAPIKey is returned by [CreateGoogle] when no API key is provided via
// ProviderSettings.APIKey and GOOGLE_GENERATIVE_AI_API_KEY is not set.
var ErrMissingAPIKey = errors.New("google: APIKey is required (or set GOOGLE_GENERATIVE_AI_API_KEY env)")

// APIError holds a parsed Google API error object from the response body.
// Type and Status both carry the Google RPC status name (e.g. "UNAVAILABLE");
// Code may be numeric (Google RPC) or a string (Decisions API).
type APIError struct {
	Type    string
	Status  string
	Message string
	Param   any
	Code    any
	Details []any
}

// Error implements the error interface.
func (e APIError) Error() string {
	if e.Type == "" {
		return e.Message
	}
	return e.Type + ": " + e.Message
}

// APICallError represents a failed Google API call. It carries the HTTP status,
// parsed error fields, raw body, retryability flag, and the original cause when
// available. Use errors.As to extract it from wrapped errors.
type APICallError struct {
	Message   string
	Type      string
	Code      any
	Param     any
	Status    int
	Retryable bool
	Headers   http.Header
	RequestID string
	URL       string
	Body      []byte
	Details   []any
	Truncated bool
	Cause     error
}

// Error implements the error interface.
func (e *APICallError) Error() string {
	if e == nil {
		return ""
	}
	if e.Status != 0 {
		return fmt.Sprintf("google: API call failed with status %d: %s", e.Status, e.Message)
	}
	return "google: API call failed: " + e.Message
}

// Unwrap returns the underlying cause error.
func (e *APICallError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// InvalidPromptError is returned when the prompt structure is invalid, e.g. a
// system message that appears after user messages.
type InvalidPromptError struct{ Message string }

// Error implements the error interface.
func (e InvalidPromptError) Error() string { return "google: invalid prompt: " + e.Message }

// InvalidResponseDataError is returned when the provider returns a response that
// cannot be parsed according to the expected schema.
type InvalidResponseDataError struct {
	Message string
	Data    any
}

// Error implements the error interface.
func (e InvalidResponseDataError) Error() string {
	return "google: invalid response data: " + e.Message
}

// UnsupportedFunctionalityError is returned when the caller requests a capability
// that this provider or model does not support.
type UnsupportedFunctionalityError struct{ Functionality string }

// Error implements the error interface.
func (e UnsupportedFunctionalityError) Error() string {
	return "google: unsupported functionality: " + e.Functionality
}

// TooManyEmbeddingValuesForCallError is returned when the caller supplies more
// embedding input values than MaxEmbeddingsPerCall allows.
type TooManyEmbeddingValuesForCallError struct {
	Provider             string
	ModelID              string
	MaxEmbeddingsPerCall int
	Values               int
}

// Error implements the error interface.
func (e TooManyEmbeddingValuesForCallError) Error() string {
	return fmt.Sprintf("google: too many embedding values for provider %s model %s: max %d, got %d",
		e.Provider, e.ModelID, e.MaxEmbeddingsPerCall, e.Values)
}

// ErrorParseInput is the argument passed to a custom ProviderErrorStructure.Parse
// function.
type ErrorParseInput struct {
	Status    int
	Headers   http.Header
	Body      []byte
	Truncated bool
}

// ProviderErrorStructure provides optional hooks for customizing error parsing.
// When Parse is set it is tried first; on failure the default Google error parser
// is used as a fallback. IsRetryable overrides the default retry logic.
type ProviderErrorStructure struct {
	Parse          func(ErrorParseInput) (any, error)
	ErrorToMessage func(any) string
	IsRetryable    func(*http.Response, any) bool
}

// googleAPIErrorBody is the wire shape of a Google error response body.
// Decisions API errors use a string code and omit status; stream errors may
// carry a null code.
//
//	{ "error": { "code": <int|string|null>, "message": <string>, "status": <string>, "details": [...] } }
type googleAPIErrorBody struct {
	Error struct {
		Code    any    `json:"code"`
		Message string `json:"message"`
		Status  string `json:"status"`
		Details []any  `json:"details,omitempty"`
	} `json:"error"`
}

func buildAPICallError(resp *http.Response, body []byte, truncated bool, structure ProviderErrorStructure) *APICallError {
	status := 0
	headers := http.Header{}
	requestID := ""
	if resp != nil {
		status = resp.StatusCode
		headers = cloneHeader(resp.Header)
		requestID = headers.Get("x-request-id")
	}
	input := ErrorParseInput{Status: status, Headers: headers, Body: body, Truncated: truncated}
	parsed, parseErr := parseGoogleError(input, structure)
	apiErr, _ := parsed.(APIError)
	message := ""
	if parseErr == nil && parsed != nil && structure.ErrorToMessage != nil {
		message = structure.ErrorToMessage(parsed)
	}
	if message == "" {
		message = apiErr.Message
	}
	if message == "" {
		message = rawBodyFallbackMessage(status, body)
	}
	retryable := defaultRetryableStatus(status)
	if parseErr == nil && parsed != nil && structure.IsRetryable != nil {
		retryable = structure.IsRetryable(resp, parsed)
	}
	return &APICallError{
		Message:   message,
		Type:      apiErr.Type,
		Code:      apiErr.Code,
		Param:     apiErr.Param,
		Status:    status,
		Retryable: retryable,
		Headers:   headers,
		RequestID: requestID,
		Body:      append([]byte(nil), body...),
		Details:   apiErr.Details,
		Truncated: truncated,
		Cause:     parseErr,
	}
}

func parseGoogleError(input ErrorParseInput, structure ProviderErrorStructure) (any, error) {
	if structure.Parse != nil {
		if parsed, err := structure.Parse(input); err == nil {
			return parsed, nil
		}
	}
	return defaultParseGoogleError(input)
}

func defaultParseGoogleError(input ErrorParseInput) (any, error) {
	var decoded googleAPIErrorBody
	if err := json.Unmarshal(input.Body, &decoded); err != nil {
		return APIError{}, err
	}
	if decoded.Error.Message == "" {
		return APIError{}, errors.New("google: error message missing")
	}
	return APIError{
		Message: decoded.Error.Message,
		Type:    decoded.Error.Status,
		Status:  decoded.Error.Status,
		Code:    decoded.Error.Code,
		Details: decoded.Error.Details,
	}, nil
}

func rawBodyFallbackMessage(status int, body []byte) string {
	trimmed := strings.TrimSpace(string(body))
	if len(trimmed) > 0 && utf8.ValidString(trimmed) {
		return trimmed
	}
	return fmt.Sprintf("API call failed with status %d", status)
}

func defaultRetryableStatus(status int) bool {
	switch status {
	case http.StatusRequestTimeout, // 408
		http.StatusConflict,        // 409
		http.StatusTooManyRequests: // 429
		return true
	}
	return status >= 500
}

// MapGoogleErrorStatusToHTTPStatusCode maps a Google RPC status name (such as
// "UNAVAILABLE" or "RESOURCE_EXHAUSTED") to its HTTP status code equivalent.
// It returns 0 when the status name is unknown. Mirrors
// mapGoogleErrorStatusToHttpStatusCode in @ai-sdk/google.
func MapGoogleErrorStatusToHTTPStatusCode(status string) int {
	switch status {
	case "CANCELLED":
		return 499
	case "INVALID_ARGUMENT", "FAILED_PRECONDITION", "OUT_OF_RANGE":
		return 400
	case "DEADLINE_EXCEEDED":
		return 504
	case "NOT_FOUND":
		return 404
	case "ALREADY_EXISTS", "ABORTED":
		return 409
	case "PERMISSION_DENIED":
		return 403
	case "UNAUTHENTICATED":
		return 401
	case "RESOURCE_EXHAUSTED":
		return 429
	case "UNIMPLEMENTED":
		return 501
	case "UNKNOWN", "INTERNAL", "DATA_LOSS":
		return 500
	case "UNAVAILABLE":
		return 503
	default:
		return 0
	}
}

// newStreamAPICallError builds an *APICallError from an error envelope received
// inside a stream chunk, where no non-2xx HTTP response status is available.
// An explicit numeric code takes precedence; otherwise statusCode is derived
// from the Google RPC status name. Used by chat_stream.go error handling.
func newStreamAPICallError(url string, code any, status string, message string, details []any, body []byte) *APICallError {
	statusCode, ok := googleErrorNumericCode(code)
	if !ok {
		statusCode = MapGoogleErrorStatusToHTTPStatusCode(status)
	}
	return &APICallError{
		URL:       url,
		Message:   message,
		Type:      status,
		Status:    statusCode,
		Code:      code,
		Details:   details,
		Retryable: defaultRetryableStatus(statusCode),
		Body:      append([]byte(nil), body...),
	}
}

func googleErrorNumericCode(code any) (int, bool) {
	switch v := code.(type) {
	case int:
		return v, v > 0
	case int32:
		return int(v), v > 0
	case int64:
		if v <= 0 || v > math.MaxInt {
			return 0, false
		}
		return int(v), true
	case float32:
		return floatToPositiveInt(float64(v))
	case float64:
		return floatToPositiveInt(v)
	case json.Number:
		n, err := v.Int64()
		if err != nil || n <= 0 || n > math.MaxInt {
			return 0, false
		}
		return int(n), true
	default:
		return 0, false
	}
}

func floatToPositiveInt(f float64) (int, bool) {
	if math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f || f < 1 || f >= float64(math.MaxInt) {
		return 0, false
	}
	return int(f), true
}
