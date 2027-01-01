package openrouter

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math/rand"
	"net/http"
	"reflect"
	"strings"
	"time"
)

func cloneHeader(h http.Header) http.Header {
	out := make(http.Header)
	for k, values := range h {
		for _, v := range values {
			out.Add(k, v)
		}
	}
	return out
}

func mergeHeader(dst, src http.Header) {
	for k, values := range src {
		dst.Del(k)
		for _, v := range values {
			dst.Add(k, v)
		}
	}
}

func cloneMap(in map[string]any) map[string]any {
	return maps.Clone(in)
}

func cloneStringMap(in map[string]string) map[string]string {
	return maps.Clone(in)
}

func mergeBody(dst map[string]any, src map[string]any) {
	maps.Copy(dst, src)
}

func mapValue(m map[string]any, key string) any {
	if m == nil {
		return nil
	}
	return m[key]
}

func mergeOpenRouterOptions(dst map[string]any, opts ProviderOptions) {
	mergeOpenRouterOptionsExcluding(dst, opts)
}

func mergeOpenRouterOptionsExcluding(dst map[string]any, opts ProviderOptions, exclude ...string) {
	or := cloneMap(opts.OpenRouter())
	if or == nil {
		return
	}
	if v, ok := or["cacheControl"]; ok {
		if _, exists := or["cache_control"]; !exists {
			or["cache_control"] = v
		}
		delete(or, "cacheControl")
	}
	for _, key := range exclude {
		delete(or, key)
	}
	mergeBody(dst, or)
}

// mergeProviderRouting resolves OpenRouter provider routing preferences by
// shallow-merging configured sources (in ascending precedence order) with an
// optional call-time runtime provider value.
//
// An explicit nil runtime value (hasRuntime && runtime == nil) clears routing
// entirely and returns (nil, false). Non-object values (primitives, slices,
// time.Time, typed nil pointers) are ignored safely.
func mergeProviderRouting(configured []any, runtime any, hasRuntime bool) (map[string]any, bool) {
	if hasRuntime && isNullRuntimeValue(runtime) {
		return nil, false
	}
	var merged map[string]any
	matched := false
	apply := func(src any) {
		obj, ok := routingObject(src)
		if !ok {
			return
		}
		if merged == nil {
			merged = make(map[string]any, len(obj))
		}
		maps.Copy(merged, obj)
		matched = true
	}
	for _, src := range configured {
		apply(src)
	}
	if hasRuntime {
		apply(runtime)
	}
	if !matched {
		return nil, false
	}
	return merged, true
}

func isNullRuntimeValue(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	return (rv.Kind() == reflect.Pointer || rv.Kind() == reflect.Map) && rv.IsNil()
}

func routingObject(src any) (map[string]any, bool) {
	if src == nil {
		return nil, false
	}
	if m, ok := src.(map[string]any); ok {
		if m == nil {
			return nil, false
		}
		return m, true
	}
	rv := reflect.ValueOf(src)
	for rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return nil, false
		}
		rv = rv.Elem()
	}
	isStruct := rv.Kind() == reflect.Struct && rv.Type() != reflect.TypeFor[time.Time]()
	isStringMap := rv.Kind() == reflect.Map && rv.Type().Key().Kind() == reflect.String && !rv.IsNil()
	if !isStruct && !isStringMap {
		return nil, false
	}
	b, err := json.Marshal(src)
	if err != nil {
		return nil, false
	}
	trimmed := bytes.TrimSpace(b)
	if !bytes.HasPrefix(trimmed, []byte("{")) {
		return nil, false
	}
	var out map[string]any
	if err := json.Unmarshal(trimmed, &out); err != nil || out == nil {
		return nil, false
	}
	return out, true
}

func applyMergedProviderRouting(body map[string]any, configured []any, opts ProviderOptions) {
	var runtime any
	var hasRuntime bool
	if or := opts.OpenRouter(); or != nil {
		runtime, hasRuntime = or["provider"]
	}
	if merged, ok := mergeProviderRouting(configured, runtime, hasRuntime); ok {
		body["provider"] = merged
	} else {
		delete(body, "provider")
	}
}

func (p *openRouterProvider) postJSON(ctx context.Context, path string, body map[string]any, headers http.Header, out any) ([]byte, http.Header, error) {
	requestBody, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	return p.doJSON(ctx, http.MethodPost, path, requestBody, headers, out)
}

func (p *openRouterProvider) postJSONURL(ctx context.Context, fullURL string, body map[string]any, headers http.Header, out any) ([]byte, http.Header, error) {
	requestBody, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	return p.doJSONURLAttempts(ctx, http.MethodPost, fullURL, requestBody, headers, out, p.retry.MaxRetries)
}

func (p *openRouterProvider) postJSONOnce(ctx context.Context, path string, body map[string]any, headers http.Header, out any) ([]byte, http.Header, error) {
	requestBody, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	return p.doJSONAttempts(ctx, http.MethodPost, path, requestBody, headers, out, 0)
}

func (p *openRouterProvider) getJSON(ctx context.Context, path string, headers http.Header, out any) ([]byte, http.Header, error) {
	return p.doJSON(ctx, http.MethodGet, path, nil, headers, out)
}

func (p *openRouterProvider) doJSON(ctx context.Context, method, path string, body []byte, headers http.Header, out any) ([]byte, http.Header, error) {
	return p.doJSONAttempts(ctx, method, path, body, headers, out, p.retry.MaxRetries)
}

func (p *openRouterProvider) doJSONAttempts(ctx context.Context, method, path string, body []byte, headers http.Header, out any, maxRetries int) ([]byte, http.Header, error) {
	return p.doJSONURLAttempts(ctx, method, p.baseURL+path, body, headers, out, maxRetries)
}

func (p *openRouterProvider) doJSONURLAttempts(ctx context.Context, method, fullURL string, body []byte, headers http.Header, out any, maxRetries int) ([]byte, http.Header, error) {
	contentType := ""
	if body != nil {
		contentType = "application/json"
	}
	raw, respHeaders, err := p.doRawAttempts(ctx, method, fullURL, body, contentType, headers, maxRetries)
	if err != nil {
		return raw, respHeaders, err
	}
	if apiErr := apiErrorPayload(200, raw); apiErr != nil {
		return raw, respHeaders, apiErr
	}
	if out != nil && len(strings.TrimSpace(string(raw))) > 0 {
		if err := json.Unmarshal(raw, out); err != nil {
			return raw, respHeaders, InvalidResponseDataError{Message: err.Error()}
		}
	}
	return raw, respHeaders, nil
}

func (p *openRouterProvider) doRawAttempts(ctx context.Context, method, fullURL string, body []byte, contentType string, headers http.Header, maxRetries int) ([]byte, http.Header, error) {
	var lastErr error
	var lastResp *http.Response
	for attempt := 0; attempt <= maxRetries; attempt++ {
		if attempt > 0 {
			if ctx.Err() != nil {
				return nil, nil, ctx.Err()
			}
			delay := p.retryDelay(attempt-1, lastResp)
			select {
			case <-time.After(delay):
			case <-ctx.Done():
				return nil, nil, ctx.Err()
			}
		}
		var rdr io.Reader
		if body != nil {
			rdr = bytes.NewReader(body)
		}
		req, err := http.NewRequestWithContext(ctx, method, fullURL, rdr)
		if err != nil {
			return nil, nil, err
		}
		if contentType != "" {
			req.Header.Set("Content-Type", contentType)
		}
		mergeHeader(req.Header, p.requestHeaders(headers))
		resp, err := p.fetch.Do(req)
		lastResp = resp
		if err != nil {
			if ctx.Err() != nil {
				return nil, nil, ctx.Err()
			}
			lastErr = err
			if attempt < maxRetries {
				continue
			}
			return nil, nil, &APICallError{Message: err.Error(), Retryable: true, Cause: err}
		}
		var raw []byte
		var readErr error
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			raw, readErr = readLimitedStrict(resp.Body, p.maxResponseBodyBytes)
		} else {
			raw, readErr = readLimited(resp.Body, p.maxErrorResponseBytes)
		}
		_ = resp.Body.Close()
		if readErr != nil {
			return nil, resp.Header, readErr
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			apiErr := parseAPIError(resp.StatusCode, raw)
			apiErr.Retryable = retryableStatus(resp.StatusCode)
			if apiErr.Retryable && attempt < maxRetries {
				lastErr = apiErr
				continue
			}
			return raw, resp.Header, apiErr
		}
		return raw, resp.Header, nil
	}
	return nil, nil, lastErr
}

func readLimited(r io.Reader, limit int64) ([]byte, error) {
	if limit <= 0 {
		return io.ReadAll(r)
	}
	return io.ReadAll(io.LimitReader(r, limit))
}

func readLimitedStrict(r io.Reader, limit int64) ([]byte, error) {
	if limit <= 0 {
		return io.ReadAll(r)
	}
	b, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, fmt.Errorf("openrouter: response body exceeds maximum allowed size of %d bytes", limit)
	}
	return b, nil
}

type apiErrorMetadata struct {
	Raw          any    `json:"raw"`
	ProviderName string `json:"provider_name"`
}

type apiErrorObject struct {
	Message  string            `json:"message"`
	Code     any               `json:"code"`
	Type     string            `json:"type"`
	Param    any               `json:"param"`
	Metadata *apiErrorMetadata `json:"metadata"`
}

func parseAPIError(status int, body []byte) *APICallError {
	if err := apiErrorPayload(status, body); err != nil {
		return err
	}
	msg := strings.TrimSpace(string(body))
	if msg == "" {
		msg = http.StatusText(status)
	}
	return &APICallError{StatusCode: status, Message: msg, Body: body, Retryable: retryableStatus(status)}
}

func apiErrorPayload(status int, body []byte) *APICallError {
	var payload struct {
		Error  *apiErrorObject `json:"error"`
		UserID string          `json:"user_id"`
	}
	if json.Unmarshal(body, &payload) != nil || payload.Error == nil {
		return nil
	}
	return buildAPICallError(status, payload.Error, payload.UserID, body, retryableStatus(status))
}

func buildAPICallError(status int, errObj *apiErrorObject, userID string, body []byte, retryable bool) *APICallError {
	msg := extractErrorMessage(errObj)
	var rawStr, providerName, paramStr string
	if errObj.Metadata != nil {
		providerName = errObj.Metadata.ProviderName
		if errObj.Metadata.Raw != nil {
			if s, ok := errObj.Metadata.Raw.(string); ok {
				rawStr = s
			} else if b, err := json.Marshal(errObj.Metadata.Raw); err == nil {
				rawStr = string(b)
			}
		}
	}
	if errObj.Param != nil {
		if s, ok := errObj.Param.(string); ok {
			paramStr = s
		} else {
			paramStr = fmt.Sprint(errObj.Param)
		}
	}
	return &APICallError{
		StatusCode:   status,
		Message:      msg,
		Code:         errObj.Code,
		Type:         errObj.Type,
		Param:        paramStr,
		Raw:          rawStr,
		ProviderName: providerName,
		UserID:       userID,
		Body:         body,
		Retryable:    retryable,
	}
}

func extractErrorMessage(errObj *apiErrorObject) string {
	if errObj == nil {
		return ""
	}
	fallback := errObj.Message
	if fallback == "" && errObj.Code != nil {
		fallback = fmt.Sprint(errObj.Code)
	}
	if errObj.Metadata == nil {
		return fallback
	}
	var parts []string
	if errObj.Metadata.ProviderName != "" {
		parts = append(parts, "["+errObj.Metadata.ProviderName+"]")
	}
	rawMsg := extractRawMessage(errObj.Metadata.Raw)
	if rawMsg != "" && rawMsg != errObj.Message {
		parts = append(parts, rawMsg)
	} else if fallback != "" {
		parts = append(parts, fallback)
	}
	return strings.Join(parts, " ")
}

func extractRawMessage(raw any) string {
	switch v := raw.(type) {
	case string:
		var parsed any
		if json.Unmarshal([]byte(v), &parsed) == nil {
			if obj, ok := parsed.(map[string]any); ok {
				return extractRawMessage(obj)
			}
		}
		return v
	case map[string]any:
		for _, field := range []string{"message", "error", "detail", "details", "msg"} {
			val, ok := v[field]
			if !ok || val == nil {
				continue
			}
			if s, ok := val.(string); ok && s != "" {
				return s
			}
			if nestedObj, ok := val.(map[string]any); ok {
				if nested := extractRawMessage(nestedObj); nested != "" {
					return nested
				}
			}
		}
	}
	return ""
}

func retryableStatus(status int) bool {
	return status == http.StatusTooManyRequests || status >= 500 || status == http.StatusRequestTimeout
}

func (p *openRouterProvider) retryDelay(attempt int, resp *http.Response) time.Duration {
	if resp != nil {
		if d, ok := retryAfterDelay(resp.Header.Get("Retry-After")); ok {
			return d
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
	d := time.Until(when)
	if d < 0 {
		d = 0
	}
	return d, true
}
