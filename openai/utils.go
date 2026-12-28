package openai

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"reflect"
	"strings"
	"time"
)

// defaultOpenAIRetry returns a default retry options struct, applying user
// overrides from opts.
func defaultOpenAIRetry(opts *RetryOptions) RetryOptions {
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

func openaiDefaultIfZero(value, fallback int64) int64 {
	if value > 0 {
		return value
	}
	return fallback
}

func openaiDefaultHTTPClient() *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 100
	transport.MaxIdleConnsPerHost = 20
	transport.IdleConnTimeout = 90 * time.Second
	transport.TLSHandshakeTimeout = 10 * time.Second
	transport.ExpectContinueTimeout = time.Second
	transport.ResponseHeaderTimeout = 2 * time.Minute
	return &http.Client{Transport: transport}
}

type openaiNoopLogger struct{}

func (openaiNoopLogger) Debug(string, ...any) {}
func (openaiNoopLogger) Info(string, ...any)  {}
func (openaiNoopLogger) Warn(string, ...any)  {}
func (openaiNoopLogger) Error(string, ...any) {}

// retryAfterDelay parses a Retry-After header value.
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

// retryJitter is a helper that returns a random sub-duration of d.
func retryJitter(d time.Duration, jitter bool) time.Duration {
	if jitter && d > 0 {
		return time.Duration(rand.Int63n(int64(d)))
	}
	return d
}

// intPtr returns a pointer to v.
func intPtr(v int) *int { return &v }

// floatPtr returns a pointer to v.
func floatPtr(v float64) *float64 { return &v }

// stringPtr returns a pointer to v.
func stringPtr(v string) *string { return &v }

// boolPtr returns a pointer to v.
func boolPtr(v bool) *bool { return &v }

// intValueOrZero dereferences v, returning 0 if v is nil.
func intValueOrZero(v *int) int {
	if v == nil {
		return 0
	}
	return *v
}

// derefString returns the value of s, or fallback if s is nil.
func derefString(s *string, fallback string) string {
	if s == nil {
		return fallback
	}
	return *s
}

// stringifyJSONValue renders v as a JSON string (strings are always JSON-quoted).
// Values are marshaled with encoding/json first so struct tags, json.RawMessage,
// and custom MarshalJSON behavior are preserved; values encoding/json cannot
// marshal (cycles, NaN/Inf, channels, etc.) fall back to a cycle-safe sanitizer
// that replaces cycles with "[Circular]".
func stringifyJSONValue(v any) string {
	if out, err := json.Marshal(v); err == nil {
		return string(out)
	}
	safe := sanitizeJSONValue(reflect.ValueOf(v), map[jsonVisit]bool{})
	out, err := json.Marshal(safe)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(out)
}

type jsonVisit struct {
	typ reflect.Type
	ptr uintptr
}

func sanitizeJSONValue(v reflect.Value, ancestors map[jsonVisit]bool) any {
	if !v.IsValid() {
		return nil
	}
	if v.Kind() == reflect.Interface {
		if v.IsNil() {
			return nil
		}
		return sanitizeJSONValue(v.Elem(), ancestors)
	}
	if v.Kind() == reflect.Pointer && v.IsNil() {
		return nil
	}
	if v.CanInterface() {
		if marshaler, ok := v.Interface().(json.Marshaler); ok {
			raw, err := marshaler.MarshalJSON()
			if err != nil {
				return fmt.Sprint(v.Interface())
			}
			return json.RawMessage(raw)
		}
		if err, ok := v.Interface().(error); ok && !typeHasExportedFields(v.Type()) {
			return err.Error()
		}
	}
	switch v.Kind() {
	case reflect.Pointer:
		visit := jsonVisit{typ: v.Type(), ptr: v.Pointer()}
		if ancestors[visit] {
			return "[Circular]"
		}
		ancestors[visit] = true
		defer delete(ancestors, visit)
		return sanitizeJSONValue(v.Elem(), ancestors)
	case reflect.Map:
		if v.IsNil() {
			return nil
		}
		visit := jsonVisit{typ: v.Type(), ptr: v.Pointer()}
		if ancestors[visit] {
			return "[Circular]"
		}
		ancestors[visit] = true
		defer delete(ancestors, visit)
		out := make(map[string]any, v.Len())
		iter := v.MapRange()
		for iter.Next() {
			out[fmt.Sprint(iter.Key().Interface())] = sanitizeJSONValue(iter.Value(), ancestors)
		}
		return out
	case reflect.Slice:
		if v.IsNil() {
			return nil
		}
		if v.Type().Elem().Kind() == reflect.Uint8 {
			return append([]byte(nil), v.Bytes()...)
		}
		if v.Len() > 0 {
			visit := jsonVisit{typ: v.Type(), ptr: v.Pointer()}
			if ancestors[visit] {
				return "[Circular]"
			}
			ancestors[visit] = true
			defer delete(ancestors, visit)
		}
		out := make([]any, v.Len())
		for i := range v.Len() {
			out[i] = sanitizeJSONValue(v.Index(i), ancestors)
		}
		return out
	case reflect.Array:
		out := make([]any, v.Len())
		for i := range v.Len() {
			out[i] = sanitizeJSONValue(v.Index(i), ancestors)
		}
		return out
	case reflect.Struct:
		out := map[string]any{}
		typ := v.Type()
		for i := range v.NumField() {
			field := typ.Field(i)
			if field.PkgPath != "" && !field.Anonymous {
				continue
			}
			name, omitEmpty, skip := jsonFieldName(field)
			if skip {
				continue
			}
			if omitEmpty && isEmptyJSONValue(v.Field(i)) {
				continue
			}
			value := sanitizeJSONValue(v.Field(i), ancestors)
			if field.Anonymous && name == "" {
				if fields, ok := value.(map[string]any); ok {
					for k, val := range fields {
						out[k] = val
					}
					continue
				}
			}
			if name == "" {
				name = field.Name
			}
			out[name] = value
		}
		return out
	case reflect.Float32, reflect.Float64:
		f := v.Float()
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Sprint(v.Interface())
		}
		return v.Interface()
	case reflect.Complex64, reflect.Complex128, reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return fmt.Sprint(v.Interface())
	default:
		if v.CanInterface() {
			return v.Interface()
		}
		return fmt.Sprint(v)
	}
}

func jsonFieldName(field reflect.StructField) (name string, omitEmpty bool, skip bool) {
	tag, ok := field.Tag.Lookup("json")
	if !ok {
		return "", false, false
	}
	name, opts, _ := strings.Cut(tag, ",")
	if name == "-" {
		return "", false, true
	}
	for opt := range strings.SplitSeq(opts, ",") {
		if opt == "omitempty" {
			omitEmpty = true
		}
	}
	return name, omitEmpty, false
}

func typeHasExportedFields(t reflect.Type) bool {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return true
	}
	for i := range t.NumField() {
		if t.Field(i).PkgPath == "" {
			return true
		}
	}
	return false
}

// isEmptyJSONValue mirrors encoding/json's isEmptyValue for omitempty.
func isEmptyJSONValue(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Array, reflect.Map, reflect.Slice, reflect.String:
		return v.Len() == 0
	case reflect.Bool:
		return !v.Bool()
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v.Int() == 0
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return v.Uint() == 0
	case reflect.Float32, reflect.Float64:
		return v.Float() == 0
	case reflect.Interface, reflect.Pointer:
		return v.IsNil()
	}
	return false
}

// mergeProviderOptionsOpenAI merges the "openai" provider options with the
// deprecated "openai-compatible" / "openaiCompatible" keys, in that
// precedence order (later keys win), mirroring mergeChatOpenAIOptions.
func mergeProviderOptionsOpenAI(opts ProviderOptions) (map[string]any, []Warning) {
	merged := map[string]any{}
	var warnings []Warning
	for _, key := range []string{"openai", "openai-compatible", "openaiCompatible"} {
		if _, ok := opts[key]; !ok {
			continue
		}
		if key == "openai-compatible" {
			warnings = append(warnings, Warning{Type: "other", Message: "The 'openai-compatible' key in providerOptions is deprecated. Use 'openai' instead."})
		}
		for k, v := range opts[key] {
			merged[k] = v
		}
	}
	return merged, warnings
}
