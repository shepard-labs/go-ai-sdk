package openaicompatible

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"
)

// ErrMissingBaseURL is returned by [CreateOpenAICompatible] and model calls
// when ProviderSettings.BaseURL is empty.
var ErrMissingBaseURL = errors.New("openaicompatible: BaseURL is required")

// ErrMissingName is returned by [CreateOpenAICompatible] and model calls when
// ProviderSettings.Name is empty or all whitespace.
var ErrMissingName = errors.New("openaicompatible: Name is required")

// APIError holds a parsed OpenAI-compatible API error object from the
// response body error field.
type APIError struct {
	Type    string
	Message string
	Param   any
	Code    any
}

func (e APIError) Error() string {
	if e.Type == "" {
		return e.Message
	}
	return e.Type + ": " + e.Message
}

// APICallError represents a failed OpenAI-compatible API call. It carries the
// HTTP status, parsed error fields, raw body, retryability flag, and the
// original cause when available. Use errors.As to extract it from wrapped
// errors.
type APICallError struct {
	Message   string
	Type      string
	Code      any
	Param     any
	Status    int
	Retryable bool
	Headers   http.Header
	RequestID string
	Body      []byte
	Truncated bool
	Cause     error
}

func (e *APICallError) Error() string {
	if e == nil {
		return ""
	}
	if e.Status != 0 {
		return fmt.Sprintf("openaicompatible: API call failed with status %d: %s", e.Status, e.Message)
	}
	return "openaicompatible: API call failed: " + e.Message
}

func (e *APICallError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// UnsupportedFunctionalityError is returned when the caller requests a
// capability that the OpenAI-compatible provider does not support, such as
// audio URLs or provider-defined tools.
type UnsupportedFunctionalityError struct{ Functionality string }

func (e UnsupportedFunctionalityError) Error() string {
	return "openaicompatible: unsupported functionality: " + e.Functionality
}

// InvalidPromptError is returned when the prompt structure is invalid for the
// requested model type, such as a system message in a non-initial position for
// completion models.
type InvalidPromptError struct{ Message string }

func (e InvalidPromptError) Error() string { return "openaicompatible: invalid prompt: " + e.Message }

// InvalidResponseDataError is returned when the provider returns a response
// that cannot be parsed according to the expected schema.
type InvalidResponseDataError struct {
	Message string
	Data    any
}

func (e InvalidResponseDataError) Error() string {
	return "openaicompatible: invalid response data: " + e.Message
}

// TooManyEmbeddingValuesForCallError is returned when the caller supplies more
// embedding input values than the model's MaxEmbeddingsPerCall limit allows.
type TooManyEmbeddingValuesForCallError struct {
	Provider             string
	ModelID              string
	MaxEmbeddingsPerCall int
	Values               []string
}

func (e TooManyEmbeddingValuesForCallError) Error() string {
	return fmt.Sprintf("openaicompatible: too many embedding values for provider %s model %s: max %d, got %d", e.Provider, e.ModelID, e.MaxEmbeddingsPerCall, len(e.Values))
}

// NoSuchProviderReferenceError is returned when a [FileReference] does not
// contain an entry for the target provider.
type NoSuchProviderReferenceError struct {
	Provider  string
	Reference map[string]string
}

func (e NoSuchProviderReferenceError) Error() string {
	return fmt.Sprintf("openaicompatible: no provider file reference found for provider %q", e.Provider)
}

// ErrorParseInput is the argument passed to a custom [ProviderErrorStructure]
// Parse function.
type ErrorParseInput struct {
	Status    int
	Headers   http.Header
	Body      []byte
	Truncated bool
}

// ProviderErrorStructure provides optional hooks for customizing error parsing.
// When Parse is set, it is tried first; on failure the default OpenAI-
// compatible parser is used as a fallback. IsRetryable overrides the default
// retry logic for non-2xx responses.
type ProviderErrorStructure struct {
	Parse          func(ErrorParseInput) (any, error)
	ErrorToMessage func(any) string
	IsRetryable    func(*http.Response, any) bool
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
	parsed, parseErr := parseProviderError(input, structure)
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
		Truncated: truncated,
		Cause:     parseErr,
	}
}

func parseProviderError(input ErrorParseInput, structure ProviderErrorStructure) (any, error) {
	if structure.Parse != nil {
		if parsed, err := structure.Parse(input); err == nil {
			return parsed, nil
		}
	}
	return defaultParseError(input)
}

func defaultParseError(input ErrorParseInput) (any, error) {
	var decoded struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Param   any    `json:"param"`
			Code    any    `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(input.Body, &decoded); err != nil {
		return APIError{}, err
	}
	if decoded.Error.Message == "" {
		return APIError{}, errors.New("openaicompatible: error message missing")
	}
	return APIError{Message: decoded.Error.Message, Type: decoded.Error.Type, Param: decoded.Error.Param, Code: decoded.Error.Code}, nil
}

func rawBodyFallbackMessage(status int, body []byte) string {
	trimmed := strings.TrimSpace(string(body))
	if len(trimmed) > 0 && utf8.ValidString(trimmed) {
		return trimmed
	}
	return fmt.Sprintf("API call failed with status %d", status)
}

func defaultRetryableStatus(status int) bool {
	return status == http.StatusTooManyRequests || status >= 500
}

// StreamProviderError is a provider error delivered mid-stream (e.g. a
// Responses SSE "error" event). It carries the originating provider name,
// the wire error code, and a message, and wraps the derived *APICallError
// so both errors.As(err, &StreamProviderError{}) and
// errors.As(err, &APICallError{}) succeed.
type StreamProviderError struct {
	Provider string
	Code     any
	Message  string
	Cause    *APICallError
}

func (e *StreamProviderError) Error() string {
	if e == nil {
		return ""
	}
	base := "openaicompatible: stream error from provider " + e.Provider
	if e.Code != nil {
		if s := fmt.Sprint(e.Code); s != "" && s != "<nil>" {
			base += fmt.Sprintf(" (code %v)", e.Code)
		}
	}
	if e.Message != "" {
		base += ": " + e.Message
	}
	return base
}

// Unwrap returns the derived *APICallError, if any.
func (e *StreamProviderError) Unwrap() error {
	if e == nil || e.Cause == nil {
		return nil
	}
	return e.Cause
}
