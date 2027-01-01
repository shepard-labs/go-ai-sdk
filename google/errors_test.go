package google

import (
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"strings"
	"testing"
)

func TestMapGoogleErrorStatusToHTTPStatusCode(t *testing.T) {
	t.Parallel()
	cases := []struct {
		status string
		want   int
	}{
		{"CANCELLED", 499},
		{"INVALID_ARGUMENT", 400},
		{"FAILED_PRECONDITION", 400},
		{"OUT_OF_RANGE", 400},
		{"DEADLINE_EXCEEDED", 504},
		{"NOT_FOUND", 404},
		{"ALREADY_EXISTS", 409},
		{"ABORTED", 409},
		{"PERMISSION_DENIED", 403},
		{"UNAUTHENTICATED", 401},
		{"RESOURCE_EXHAUSTED", 429},
		{"UNIMPLEMENTED", 501},
		{"UNKNOWN", 500},
		{"INTERNAL", 500},
		{"DATA_LOSS", 500},
		{"UNAVAILABLE", 503},
		// Unknown statuses return 0 (upstream undefined).
		{"", 0},
		{"FUTURE_STATUS", 0},
		{"unavailable", 0},
		{"ABORT", 0},
	}
	for _, tc := range cases {
		t.Run(tc.status, func(t *testing.T) {
			if got := MapGoogleErrorStatusToHTTPStatusCode(tc.status); got != tc.want {
				t.Errorf("MapGoogleErrorStatusToHTTPStatusCode(%q) = %d, want %d", tc.status, got, tc.want)
			}
		})
	}
}

func TestNewStreamAPICallError(t *testing.T) {
	t.Parallel()
	streamURL := "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon:streamGenerateContent?alt=sse"
	cases := []struct {
		name          string
		code          any
		status        string
		wantStatus    int
		wantRetryable bool
	}{
		{"null code UNAVAILABLE", nil, "UNAVAILABLE", 503, true},
		{"numeric code 503", float64(503), "UNAVAILABLE", 503, true},
		{"int code 503", 503, "UNAVAILABLE", 503, true},
		{"json.Number code 429", json.Number("429"), "RESOURCE_EXHAUSTED", 429, true},
		{"null code CANCELLED", nil, "CANCELLED", 499, false},
		{"null code ABORTED", nil, "ABORTED", 409, true},
		{"null code RESOURCE_EXHAUSTED", nil, "RESOURCE_EXHAUSTED", 429, true},
		{"null code DEADLINE_EXCEEDED", nil, "DEADLINE_EXCEEDED", 504, true},
		{"null code PERMISSION_DENIED", nil, "PERMISSION_DENIED", 403, false},
		{"null code UNKNOWN", nil, "UNKNOWN", 500, true},
		{"null code INVALID_ARGUMENT", nil, "INVALID_ARGUMENT", 400, false},
		{"null code UNAUTHENTICATED", nil, "UNAUTHENTICATED", 401, false},
		{"null code NOT_FOUND", nil, "NOT_FOUND", 404, false},
		{"null code FUTURE_STATUS", nil, "FUTURE_STATUS", 0, false},
		{"explicit 400 overrides UNAVAILABLE", float64(400), "UNAVAILABLE", 400, false},
		{"explicit 403 overrides RESOURCE_EXHAUSTED", 403, "RESOURCE_EXHAUSTED", 403, false},
		{"string code without status", "invalid_request", "", 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rawBody := []byte(`{"error":{"message":"Provider error"}}`)
			details := []any{map[string]any{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"}}
			err := newStreamAPICallError(streamURL, tc.code, tc.status, "Provider error", details, rawBody)
			if err == nil {
				t.Fatal("expected non-nil error")
			}
			if err.Status != tc.wantStatus {
				t.Errorf("Status = %d, want %d", err.Status, tc.wantStatus)
			}
			if err.Retryable != tc.wantRetryable {
				t.Errorf("Retryable = %v, want %v (defaultRetryableStatus(%d) = %v)",
					err.Retryable, tc.wantRetryable, err.Status, defaultRetryableStatus(err.Status))
			}
			if err.Retryable != defaultRetryableStatus(err.Status) {
				t.Errorf("Retryable %v does not match defaultRetryableStatus(%d)", err.Retryable, err.Status)
			}
			if err.Message != "Provider error" {
				t.Errorf("Message = %q, want %q", err.Message, "Provider error")
			}
			if err.Type != tc.status {
				t.Errorf("Type = %q, want %q", err.Type, tc.status)
			}
			if err.URL != streamURL {
				t.Errorf("URL = %q, want %q", err.URL, streamURL)
			}
			if string(err.Body) != string(rawBody) {
				t.Errorf("Body = %q, want %q", err.Body, rawBody)
			}
			if len(err.Details) != 1 {
				t.Fatalf("Details = %#v, want 1 entry", err.Details)
			}
			d0 := err.Details[0].(map[string]any)
			if d0["retryDelay"] != "1s" {
				t.Errorf("Details[0].retryDelay = %v, want 1s", d0["retryDelay"])
			}
		})
	}
}

func TestGoogleErrorDetails_RetryInfoPreserved(t *testing.T) {
	t.Parallel()
	// Fixture from upstream 8a2482d3 (google-429-retry-info.json).
	body := []byte(`{
  "error": {
    "code": 429,
    "message": "You exceeded your current quota, please check your plan.",
    "status": "RESOURCE_EXHAUSTED",
    "details": [
      {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [
          {
            "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
          }
        ]
      },
      {
        "@type": "type.googleapis.com/google.rpc.RetryInfo",
        "retryDelay": "34.4s"
      }
    ]
  }
}`)

	// Direct defaultParseGoogleError check.
	parsed, err := defaultParseGoogleError(ErrorParseInput{Status: 429, Body: body})
	if err != nil {
		t.Fatalf("defaultParseGoogleError failed: %v", err)
	}
	apiErr, ok := parsed.(APIError)
	if !ok {
		t.Fatalf("expected APIError, got %T", parsed)
	}
	if apiErr.Message != "You exceeded your current quota, please check your plan." {
		t.Errorf("APIError.Message = %q", apiErr.Message)
	}
	if apiErr.Status != "RESOURCE_EXHAUSTED" || apiErr.Type != "RESOURCE_EXHAUSTED" {
		t.Errorf("APIError Status/Type = %q/%q, want RESOURCE_EXHAUSTED", apiErr.Status, apiErr.Type)
	}
	if apiErr.Code != float64(429) {
		t.Errorf("APIError.Code = %#v, want float64(429)", apiErr.Code)
	}

	// Full buildAPICallError path (HTTP handler).
	resp := &http.Response{
		StatusCode: http.StatusTooManyRequests,
		Header:     http.Header{"Content-Type": []string{"application/json"}, "X-Request-Id": []string{"req-retry-1"}},
	}
	callErr := buildAPICallError(resp, body, false, ProviderErrorStructure{})
	if callErr.Message != "You exceeded your current quota, please check your plan." {
		t.Errorf("APICallError.Message = %q", callErr.Message)
	}
	if callErr.Status != 429 || !callErr.Retryable {
		t.Errorf("Status = %d, Retryable = %v, want 429, true", callErr.Status, callErr.Retryable)
	}
	if callErr.RequestID != "req-retry-1" {
		t.Errorf("RequestID = %q", callErr.RequestID)
	}
	if len(callErr.Details) != 2 {
		t.Fatalf("Details length = %d, want 2 (%#v)", len(callErr.Details), callErr.Details)
	}
	d0 := callErr.Details[0].(map[string]any)
	if d0["@type"] != "type.googleapis.com/google.rpc.QuotaFailure" {
		t.Errorf("Details[0][@type] = %v", d0["@type"])
	}
	violations := d0["violations"].([]any)
	if len(violations) != 1 || violations[0].(map[string]any)["quotaId"] != "GenerateRequestsPerMinutePerProjectPerModel-FreeTier" {
		t.Errorf("QuotaFailure violations = %#v", violations)
	}
	d1 := callErr.Details[1].(map[string]any)
	if d1["@type"] != "type.googleapis.com/google.rpc.RetryInfo" || d1["retryDelay"] != "34.4s" {
		t.Errorf("Details[1] = %#v, want RetryInfo with retryDelay 34.4s", d1)
	}
}

func TestGoogleErrorDetails_NullAndOmitted(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name string
		body string
	}{
		{"omitted", `{"error":{"code":400,"message":"bad request","status":"INVALID_ARGUMENT"}}`},
		{"null", `{"error":{"code":400,"message":"bad request","status":"INVALID_ARGUMENT","details":null}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			resp := &http.Response{StatusCode: 400, Header: http.Header{}}
			callErr := buildAPICallError(resp, []byte(tc.body), false, ProviderErrorStructure{})
			if callErr.Cause != nil {
				t.Fatalf("unexpected parse cause: %v", callErr.Cause)
			}
			if callErr.Details != nil {
				t.Errorf("expected nil Details, got %#v", callErr.Details)
			}
			if callErr.Message != "bad request" {
				t.Errorf("Message = %q", callErr.Message)
			}
		})
	}
}

func TestGoogleErrorStringCode_DecisionsAPI(t *testing.T) {
	t.Parallel()
	// Exact reproduction from upstream 7ea020bd: string code, no status field.
	msg := "* CreateDecisionRequest.questions: must have between 1 and 1000 questions\n"
	body := []byte(`{"error":{"message":"` + strings.TrimSuffix(msg, "\n") + `\n","code":"invalid_request"}}`)

	parsed, parseErr := defaultParseGoogleError(ErrorParseInput{Status: 400, Body: body})
	if parseErr != nil {
		t.Fatalf("defaultParseGoogleError returned error: %v", parseErr)
	}
	apiErr, ok := parsed.(APIError)
	if !ok {
		t.Fatalf("parsed type = %T, want APIError", parsed)
	}
	if apiErr.Message != msg {
		t.Errorf("APIError.Message = %q, want %q", apiErr.Message, msg)
	}
	if apiErr.Code != "invalid_request" {
		t.Errorf("APIError.Code = %#v, want %q", apiErr.Code, "invalid_request")
	}
	if apiErr.Status != "" || apiErr.Type != "" {
		t.Errorf("expected empty Status/Type when omitted, got %q / %q", apiErr.Status, apiErr.Type)
	}

	resp := &http.Response{StatusCode: 400, Header: http.Header{}}
	callErr := buildAPICallError(resp, body, false, ProviderErrorStructure{})
	if callErr.Cause != nil {
		t.Fatalf("unexpected Cause (parse failed): %v", callErr.Cause)
	}
	if callErr.Message != msg {
		t.Errorf("APICallError.Message = %q, want %q", callErr.Message, msg)
	}
	if callErr.Code != "invalid_request" {
		t.Errorf("APICallError.Code = %#v, want %q", callErr.Code, "invalid_request")
	}
	if callErr.Status != 400 {
		t.Errorf("APICallError.Status = %d, want 400", callErr.Status)
	}
	if callErr.Retryable {
		t.Error("expected Retryable=false for HTTP 400")
	}
	if callErr.Error() == "" || !strings.Contains(callErr.Error(), msg) {
		t.Errorf("Error() = %q, want to contain message", callErr.Error())
	}
}

func TestGoogleErrorStringCode_WithStatusAndDetails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		body       string
		httpStatus int
		wantCode   any
		wantStatus string
		wantRetry  bool
	}{
		{
			name:       "string safety code with status and details",
			body:       `{"error":{"code":"safety","message":"Blocked by safety","status":"INVALID_ARGUMENT","details":[{"reason":"SAFETY"}]}}`,
			httpStatus: 400,
			wantCode:   "safety",
			wantStatus: "INVALID_ARGUMENT",
			wantRetry:  false,
		},
		{
			name:       "numeric code with status and details",
			body:       `{"error":{"code":403,"message":"EAP access required","status":"PERMISSION_DENIED","details":[{"reason":"ACCESS_DENIED"}]}}`,
			httpStatus: 403,
			wantCode:   float64(403),
			wantStatus: "PERMISSION_DENIED",
			wantRetry:  false,
		},
		{
			name:       "explicit null code and status omitted",
			body:       `{"error":{"code":null,"message":"overloaded","status":"UNAVAILABLE"}}`,
			httpStatus: 503,
			wantCode:   nil,
			wantStatus: "UNAVAILABLE",
			wantRetry:  true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			parsed, err := defaultParseGoogleError(ErrorParseInput{Status: tc.httpStatus, Body: []byte(tc.body)})
			if err != nil {
				t.Fatalf("defaultParseGoogleError error: %v", err)
			}
			apiErr := parsed.(APIError)
			if apiErr.Code != tc.wantCode {
				t.Errorf("APIError.Code = %#v, want %#v", apiErr.Code, tc.wantCode)
			}
			if apiErr.Status != tc.wantStatus || apiErr.Type != tc.wantStatus {
				t.Errorf("APIError Status/Type = %q/%q, want %q", apiErr.Status, apiErr.Type, tc.wantStatus)
			}

			resp := &http.Response{StatusCode: tc.httpStatus, Header: http.Header{}}
			callErr := buildAPICallError(resp, []byte(tc.body), false, ProviderErrorStructure{})
			if callErr.Cause != nil {
				t.Fatalf("unexpected Cause: %v", callErr.Cause)
			}
			if callErr.Code != tc.wantCode {
				t.Errorf("APICallError.Code = %#v, want %#v", callErr.Code, tc.wantCode)
			}
			if callErr.Type != tc.wantStatus {
				t.Errorf("APICallError.Type = %q, want %q", callErr.Type, tc.wantStatus)
			}
			if callErr.Retryable != tc.wantRetry {
				t.Errorf("Retryable = %v, want %v", callErr.Retryable, tc.wantRetry)
			}
			if tc.name == "numeric code with status and details" {
				if len(callErr.Details) != 1 || callErr.Details[0].(map[string]any)["reason"] != "ACCESS_DENIED" {
					t.Errorf("Details = %#v", callErr.Details)
				}
			}
		})
	}
}

func TestGoogleErrorParseFallbacksAndCustomHooks(t *testing.T) {
	t.Parallel()
	// Missing message -> parse error recorded on Cause, raw body used as fallback message.
	badBody := []byte(`{"error":{"code":"invalid_request"}}`)
	resp := &http.Response{StatusCode: 503, Header: http.Header{}}
	callErr := buildAPICallError(resp, badBody, false, ProviderErrorStructure{})
	if callErr.Cause == nil {
		t.Fatal("expected Cause parse error when message is missing")
	}
	if callErr.Message != string(badBody) {
		t.Errorf("fallback Message = %q, want raw body", callErr.Message)
	}
	if !callErr.Retryable {
		t.Error("expected Retryable=true from HTTP 503 fallback")
	}

	// Custom hooks still receive parsed APIError and can use Details.
	detailsBody := []byte(`{"error":{"code":"invalid_request","message":"denied","details":[{"reason":"QUOTA"}]}}`)
	callErr = buildAPICallError(resp, detailsBody, false, ProviderErrorStructure{
		ErrorToMessage: func(v any) string {
			e := v.(APIError)
			if len(e.Details) == 1 {
				return "custom: " + e.Message
			}
			return e.Message
		},
		IsRetryable: func(r *http.Response, v any) bool { return true },
	})
	if callErr.Message != "custom: denied" {
		t.Errorf("custom ErrorToMessage Message = %q", callErr.Message)
	}
	if !callErr.Retryable {
		t.Error("expected custom IsRetryable override = true")
	}
	if callErr.Code != "invalid_request" {
		t.Errorf("Code = %#v, want invalid_request", callErr.Code)
	}

	// Verify APIError implements error interface with value receiver as before.
	var errIface error = APIError{Type: "INVALID_ARGUMENT", Message: "bad"}
	if !strings.Contains(errIface.Error(), "INVALID_ARGUMENT: bad") {
		t.Errorf("APIError.Error() = %q", errIface.Error())
	}
	var apiCallIface error = &APICallError{Message: "x", Status: 400}
	var extracted *APICallError
	if !errors.As(apiCallIface, &extracted) {
		t.Fatal("errors.As failed on *APICallError")
	}
}

func TestGoogleErrorNumericCode(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		in   any
		want int
		ok   bool
	}{
		{float64(429), 429, true},
		{float32(503), 503, true},
		{float64(200.5), 0, false},
		{math.NaN(), 0, false},
		{math.Inf(1), 0, false},
		{float64(1e20), 0, false},
		{float64(0), 0, false},
		{json.Number("400"), 400, true},
		{int64(404), 404, true},
	} {
		got, ok := googleErrorNumericCode(tc.in)
		if got != tc.want || ok != tc.ok {
			t.Errorf("googleErrorNumericCode(%v) = (%d, %v), want (%d, %v)", tc.in, got, ok, tc.want, tc.ok)
		}
	}
}
