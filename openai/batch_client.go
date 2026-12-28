package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

// endpointBatches is the Batch API collection path, relative to the
// provider base URL (which already carries the /v1 prefix).
const endpointBatches = "/batches"

// maxBatchResultLineBytes bounds a single JSONL row of a batch results
// download (64 MiB), mirroring upstream's default maxLineBytes.
const maxBatchResultLineBytes = 64 << 20

// Batch output file TTL bounds accepted by OpenAI (1 hour to 30 days),
// mirroring upstream outputFileExpiresAfter in openai-batch.ts.
const (
	minBatchOutputTTLSeconds = 3600
	maxBatchOutputTTLSeconds = 2_592_000
)

var supportedBatchEndpoints = map[string]bool{
	"/v1/responses":          true,
	"/v1/chat/completions":   true,
	"/v1/embeddings":         true,
	"/v1/completions":        true,
	"/v1/images/generations": true,
	"/v1/images/edits":       true,
}

// Batch returns the Batch API surface.
func (p *openaiProvider) Batch() Batch {
	if p.batch == nil {
		p.batch = newBatchClient(p)
	}
	return p.batch
}

// Batches is an alias for Batch.
func (p *openaiProvider) Batches() Batch { return p.Batch() }

// CreateBatchOptions carries parameters for creating a batch.
type CreateBatchOptions struct {
	// Model is optional caller bookkeeping and is not sent in POST /batches:
	// OpenAI batch requests carry their model per JSONL input line rather
	// than as a top-level batch field (mirroring upstream openai-batch.ts).
	Model string
	// Endpoint defaults to /v1/responses and must be one of OpenAI's Batch
	// endpoints (/v1/responses, /v1/chat/completions, /v1/completions,
	// /v1/embeddings, /v1/images/generations, /v1/images/edits).
	Endpoint string
	// InputFileID is the ID of a previously uploaded purpose=batch JSONL file.
	InputFileID                   string
	CompletionWindow              string
	Metadata                      map[string]string
	OutputFileExpiresAfterSeconds *int
	ProviderOptions               ProviderOptions
	Headers                       http.Header
}

// ListBatchesOptions carries parameters for listing batches.
type ListBatchesOptions struct {
	Limit *int
	After string
}

// ListBatchOptions is an alias for ListBatchesOptions.
type ListBatchOptions = ListBatchesOptions

// ListBatchesResult is one page of batches from GET /batches.
type ListBatchesResult struct {
	Batches    []*BatchInfo
	HasMore    bool
	LastID     string
	NextCursor string
}

// ListBatchResult is an alias for ListBatchesResult.
type ListBatchResult = ListBatchesResult

// BatchRequestCounts summarizes request progress for a batch.
type BatchRequestCounts struct {
	Total     int
	Completed int
	Failed    int
}

// BatchInfo is the mapped Batch API object.
type BatchInfo struct {
	ID               string
	Status           string
	Endpoint         string
	Model            string
	InputFileID      string
	OutputFileID     string
	ErrorFileID      string
	CreatedAt        *int64
	InProgressAt     *int64
	ExpiresAt        *int64
	CancellingAt     *int64
	CompletedAt      *int64
	FailedAt         *int64
	OutputExpiresAt  *int64
	RequestCounts    *BatchRequestCounts
	Metadata         map[string]string
	ProviderMetadata ProviderMetadata
}

// BatchResultLine is one parsed JSONL row of a batch results file.
type BatchResultLine struct {
	CustomID     string
	StatusCode   int
	RequestID    string
	Body         json.RawMessage
	ErrorMessage string
	ErrorCode    string
	Raw          []byte
}

// openaiBatchClient implements Batch.
type openaiBatchClient struct {
	provider *openaiProvider
}

func newBatchClient(p *openaiProvider) Batch {
	return &openaiBatchClient{provider: p}
}

func (c *openaiBatchClient) CreateBatch(ctx context.Context, opts CreateBatchOptions) (*BatchInfo, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	if opts.InputFileID == "" {
		return nil, InvalidPromptError{Message: "CreateBatchOptions.InputFileID must not be empty"}
	}
	endpoint := opts.Endpoint
	if endpoint == "" {
		endpoint = "/v1/responses"
	}
	if !supportedBatchEndpoints[endpoint] {
		return nil, InvalidPromptError{Message: fmt.Sprintf("unsupported batch endpoint %q", endpoint)}
	}
	window := opts.CompletionWindow
	if window == "" {
		window = "24h"
	} else if window != "24h" {
		return nil, InvalidPromptError{Message: fmt.Sprintf("CompletionWindow must be %q, got %q", "24h", window)}
	}
	outputExpiresAfterSeconds := opts.OutputFileExpiresAfterSeconds
	if outputExpiresAfterSeconds != nil {
		if err := validateBatchOutputTTL(*outputExpiresAfterSeconds); err != nil {
			return nil, err
		}
	}
	if merged, _ := mergeProviderOptionsOpenAI(opts.ProviderOptions); merged != nil {
		if outputExpiresAfterSeconds == nil {
			if raw, ok := merged["outputFileExpiresAfter"]; ok {
				seconds, valid := batchOptionsSeconds(raw)
				if !valid {
					return nil, InvalidPromptError{Message: "outputFileExpiresAfter must be an integer"}
				}
				if seconds != nil {
					if err := validateBatchOutputTTL(*seconds); err != nil {
						return nil, err
					}
					outputExpiresAfterSeconds = seconds
				}
			}
		}
	}
	// Wire body mirrors upstream openai-batch.ts POST /batches: input_file_id,
	// endpoint, completion_window, and optional metadata / output_expires_after.
	body := map[string]any{
		"input_file_id":     opts.InputFileID,
		"endpoint":          endpoint,
		"completion_window": window,
	}
	if len(opts.Metadata) > 0 {
		body["metadata"] = opts.Metadata
	}
	if outputExpiresAfterSeconds != nil {
		body["output_expires_after"] = map[string]any{
			"anchor":  "created_at",
			"seconds": *outputExpiresAfterSeconds,
		}
	}
	encoded, err := jsonMarshal(body)
	if err != nil {
		return nil, err
	}
	resp, err := c.provider.executeJSON(ctx, endpointBatches, encoded, opts.Headers)
	if err != nil {
		return nil, err
	}
	return parseBatchInfo(resp.Body)
}

func (c *openaiBatchClient) RetrieveBatch(ctx context.Context, batchID string) (*BatchInfo, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	if batchID == "" {
		return nil, InvalidPromptError{Message: "batchID must not be empty"}
	}
	resp, err := c.provider.executeBuffered(ctx, http.MethodGet, batchPath(batchID), nil, nil)
	if err != nil {
		return nil, err
	}
	return parseBatchInfo(resp.Body)
}

func (c *openaiBatchClient) ListBatches(ctx context.Context, opts ListBatchesOptions) (*ListBatchesResult, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	query := url.Values{}
	if opts.Limit != nil {
		query.Set("limit", strconv.Itoa(*opts.Limit))
	}
	if opts.After != "" {
		query.Set("after", opts.After)
	}
	path := endpointBatches
	if encoded := query.Encode(); encoded != "" {
		path += "?" + encoded
	}
	resp, err := c.provider.executeBuffered(ctx, http.MethodGet, path, nil, nil)
	if err != nil {
		return nil, err
	}
	var raw struct {
		Data    []batchAPIResponse `json:"data"`
		HasMore bool               `json:"has_more"`
		LastID  string             `json:"last_id"`
	}
	if err := json.Unmarshal(resp.Body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse batch response: " + err.Error()}
	}
	result := &ListBatchesResult{HasMore: raw.HasMore, LastID: raw.LastID}
	if raw.HasMore && raw.LastID != "" {
		result.NextCursor = raw.LastID
	}
	for i := range raw.Data {
		result.Batches = append(result.Batches, mapBatchResponse(raw.Data[i]))
	}
	return result, nil
}

func (c *openaiBatchClient) CancelBatch(ctx context.Context, batchID string) (*BatchInfo, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	if batchID == "" {
		return nil, InvalidPromptError{Message: "batchID must not be empty"}
	}
	resp, err := c.provider.executeJSON(ctx, batchPath(batchID)+"/cancel", []byte("{}"), nil)
	if err != nil {
		return nil, err
	}
	return parseBatchInfo(resp.Body)
}

// DownloadBatchResults downloads the batch output file (or the file named
// by outputFileID) and parses each JSONL row. When outputFileID is empty
// the batch is retrieved first; non-terminal batches are rejected and both
// the output and error files are downloaded when both are present. Rows
// stream with a 64 MiB per-line cap (upstream's default maxLineBytes) rather
// than the smaller whole-body JSON response cap, so large batch output files
// download while individual oversized lines still fail.
func (c *openaiBatchClient) DownloadBatchResults(ctx context.Context, batchID string, outputFileID string) ([]BatchResultLine, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	var fileIDs []string
	if outputFileID != "" {
		fileIDs = []string{outputFileID}
	} else {
		if batchID == "" {
			return nil, InvalidPromptError{Message: "batchID or outputFileID must not be empty"}
		}
		info, err := c.RetrieveBatch(ctx, batchID)
		if err != nil {
			return nil, err
		}
		switch info.Status {
		case "completed", "failed", "expired", "cancelled":
		default:
			return nil, InvalidResponseDataError{Message: fmt.Sprintf("openai batch %q status %q is not complete", batchID, info.Status)}
		}
		if info.OutputFileID != "" {
			fileIDs = append(fileIDs, info.OutputFileID)
		}
		if info.ErrorFileID != "" {
			fileIDs = append(fileIDs, info.ErrorFileID)
		}
		if len(fileIDs) == 0 {
			return nil, InvalidResponseDataError{Message: fmt.Sprintf("openai batch %q has no output file", batchID)}
		}
	}
	var lines []BatchResultLine
	for _, fileID := range fileIDs {
		fileLines, err := c.downloadBatchResultFile(ctx, fileID)
		if err != nil {
			return nil, err
		}
		lines = append(lines, fileLines...)
	}
	return lines, nil
}

// downloadBatchResultFile fetches and parses one batch output file with the
// provider's retry policy for transient transport / HTTP failures, keeping
// line-by-line streaming once a response starts.
func (c *openaiBatchClient) downloadBatchResultFile(ctx context.Context, fileID string) ([]BatchResultLine, error) {
	requestURL, err := c.provider.requestURL(filesFilePath(fileID) + "/content")
	if err != nil {
		return nil, err
	}
	var lastErr error
	for attempt := 0; attempt <= c.provider.retry.MaxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, requestURL, nil)
		if err != nil {
			return nil, err
		}
		callHeaders, err := c.provider.headersForCallCtx(ctx, nil)
		if err != nil {
			return nil, err
		}
		for k, values := range callHeaders {
			for _, v := range values {
				req.Header.Add(k, v)
			}
		}
		if c.provider.generateID != nil {
			req.Header.Set("x-request-id", c.provider.generateID())
		}
		resp, err := c.provider.fetch.Do(req)
		if err != nil {
			lastErr = err
			if attempt == c.provider.retry.MaxRetries || ctx.Err() != nil {
				return nil, err
			}
			if waitErr := c.provider.waitBeforeRetry(ctx, attempt); waitErr != nil {
				return nil, waitErr
			}
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			apiErr := c.provider.readAPIError(resp)
			lastErr = apiErr
			if apiErr.Retryable && attempt < c.provider.retry.MaxRetries {
				if waitErr := c.provider.waitBeforeRetry(ctx, attempt); waitErr != nil {
					return nil, waitErr
				}
				continue
			}
			return nil, apiErr
		}
		defer resp.Body.Close()
		return parseBatchResultReader(resp.Body)
	}
	return nil, lastErr
}

func parseBatchResultLines(body []byte) ([]BatchResultLine, error) {
	return parseBatchResultReader(bytes.NewReader(body))
}

func parseBatchResultReader(r io.Reader) ([]BatchResultLine, error) {
	scanner := bufio.NewScanner(r)
	// Small slack above the limit lets the explicit length check below
	// produce the descriptive size error (\r is stripped by ScanLines).
	scanner.Buffer(make([]byte, 64*1024), maxBatchResultLineBytes+16)
	var lines []BatchResultLine
	for scanner.Scan() {
		raw := scanner.Bytes()
		if len(raw) > maxBatchResultLineBytes {
			return nil, batchLineTooLargeError()
		}
		line := bytes.TrimSpace(raw)
		if len(line) == 0 {
			continue
		}
		result, err := parseBatchResultLine(line)
		if err != nil {
			return nil, err
		}
		lines = append(lines, result)
	}
	if err := scanner.Err(); err != nil {
		if strings.Contains(err.Error(), "token too long") {
			return nil, batchLineTooLargeError()
		}
		return nil, err
	}
	return lines, nil
}

func batchLineTooLargeError() error {
	return fmt.Errorf("openai: batch result line exceeds maximum size of %d bytes", maxBatchResultLineBytes)
}

func parseBatchResultLine(line []byte) (BatchResultLine, error) {
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return BatchResultLine{}, InvalidResponseDataError{Message: "batch result line must be a JSON object", Data: string(line)}
	}
	var parsed struct {
		CustomID string `json:"custom_id"`
		Response *struct {
			StatusCode int             `json:"status_code"`
			RequestID  string          `json:"request_id"`
			Body       json.RawMessage `json:"body"`
		} `json:"response"`
		Error *struct {
			Code    any    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(trimmed, &parsed); err != nil {
		return BatchResultLine{}, InvalidResponseDataError{Message: "failed to parse batch result line: " + err.Error(), Data: string(line)}
	}
	if parsed.CustomID == "" {
		return BatchResultLine{}, InvalidResponseDataError{Message: "batch result line is missing a non-empty custom_id", Data: string(line)}
	}
	if parsed.Response == nil && parsed.Error == nil {
		return BatchResultLine{}, InvalidResponseDataError{Message: "batch result line has neither a response nor an error", Data: string(line)}
	}
	result := BatchResultLine{
		CustomID: parsed.CustomID,
		Raw:      bytes.Clone(line),
	}
	if parsed.Response != nil {
		result.StatusCode = parsed.Response.StatusCode
		result.RequestID = parsed.Response.RequestID
		result.Body = bytes.Clone(parsed.Response.Body)
		if (result.StatusCode < 200 || result.StatusCode >= 300) && parsed.Error == nil {
			var bodyErr openaiErrorBody
			if err := json.Unmarshal(parsed.Response.Body, &bodyErr); err == nil {
				result.ErrorMessage = bodyErr.Error.Message
				result.ErrorCode = batchErrorCodeString(bodyErr.Error.Code)
			}
			if result.ErrorMessage == "" {
				result.ErrorMessage = fmt.Sprintf("OpenAI batch request failed with status code %d.", result.StatusCode)
			}
		}
	}
	if parsed.Error != nil {
		result.ErrorMessage = parsed.Error.Message
		result.ErrorCode = batchErrorCodeString(parsed.Error.Code)
	}
	return result, nil
}

func batchErrorCodeString(code any) string {
	switch c := code.(type) {
	case nil:
		return ""
	case string:
		return c
	default:
		return fmt.Sprint(c)
	}
}

func batchPath(batchID string) string {
	return endpointBatches + "/" + url.PathEscape(batchID)
}

func batchOptionsSeconds(v any) (*int, bool) {
	switch n := v.(type) {
	case nil:
		return nil, true
	case *int:
		if n == nil {
			return nil, true
		}
		return new(*n), true
	case int:
		return new(n), true
	case int8:
		return new(int(n)), true
	case int16:
		return new(int(n)), true
	case int32:
		return new(int(n)), true
	case int64:
		if int64(int(n)) != n {
			return nil, false
		}
		return new(int(n)), true
	case uint:
		if uint64(n) > uint64(math.MaxInt) {
			return nil, false
		}
		return new(int(n)), true
	case uint8:
		return new(int(n)), true
	case uint16:
		return new(int(n)), true
	case uint32:
		if uint64(n) > uint64(math.MaxInt) {
			return nil, false
		}
		return new(int(n)), true
	case uint64:
		if n > uint64(math.MaxInt) {
			return nil, false
		}
		return new(int(n)), true
	case float64:
		if math.Trunc(n) != n || math.IsInf(n, 0) || math.IsNaN(n) || n < math.MinInt || n > math.MaxInt {
			return nil, false
		}
		return new(int(n)), true
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return batchOptionsSeconds(i)
		}
	}
	return nil, false
}

func validateBatchOutputTTL(seconds int) error {
	if seconds < minBatchOutputTTLSeconds || seconds > maxBatchOutputTTLSeconds {
		return InvalidPromptError{Message: fmt.Sprintf(
			"outputFileExpiresAfter must be between %d and %d seconds, got %d",
			minBatchOutputTTLSeconds, maxBatchOutputTTLSeconds, seconds)}
	}
	return nil
}

type batchAPIResponse struct {
	ID              string                 `json:"id"`
	Status          string                 `json:"status"`
	Endpoint        string                 `json:"endpoint"`
	Model           string                 `json:"model"`
	InputFileID     string                 `json:"input_file_id"`
	OutputFileID    *string                `json:"output_file_id"`
	ErrorFileID     *string                `json:"error_file_id"`
	CreatedAt       *int64                 `json:"created_at"`
	InProgressAt    *int64                 `json:"in_progress_at"`
	ExpiresAt       *int64                 `json:"expires_at"`
	CancellingAt    *int64                 `json:"cancelling_at"`
	CompletedAt     *int64                 `json:"completed_at"`
	FailedAt        *int64                 `json:"failed_at"`
	OutputExpiresAt *int64                 `json:"output_expires_at"`
	RequestCounts   *batchRequestCountsAPI `json:"request_counts"`
	Metadata        map[string]string      `json:"metadata"`
}

type batchRequestCountsAPI struct {
	Total     int `json:"total"`
	Completed int `json:"completed"`
	Failed    int `json:"failed"`
}

func parseBatchInfo(body []byte) (*BatchInfo, error) {
	var raw batchAPIResponse
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, InvalidResponseDataError{Message: "failed to parse batch response: " + err.Error()}
	}
	return mapBatchResponse(raw), nil
}

func mapBatchResponse(raw batchAPIResponse) *BatchInfo {
	info := &BatchInfo{
		ID:           raw.ID,
		Status:       raw.Status,
		Endpoint:     raw.Endpoint,
		Model:        raw.Model,
		InputFileID:  raw.InputFileID,
		CreatedAt:    raw.CreatedAt,
		InProgressAt: raw.InProgressAt,
		ExpiresAt:    raw.ExpiresAt,
		CancellingAt: raw.CancellingAt,
		CompletedAt:  raw.CompletedAt,
		FailedAt:     raw.FailedAt,
		Metadata:     raw.Metadata,
	}
	if raw.OutputFileID != nil {
		info.OutputFileID = *raw.OutputFileID
	}
	if raw.ErrorFileID != nil {
		info.ErrorFileID = *raw.ErrorFileID
	}
	// All *_at timestamps are Unix seconds when present.
	info.OutputExpiresAt = raw.OutputExpiresAt
	if raw.RequestCounts != nil {
		info.RequestCounts = &BatchRequestCounts{
			Total:     raw.RequestCounts.Total,
			Completed: raw.RequestCounts.Completed,
			Failed:    raw.RequestCounts.Failed,
		}
	}
	openaiMeta := map[string]any{}
	if info.OutputFileID != "" {
		openaiMeta["outputFileId"] = info.OutputFileID
	}
	if info.ErrorFileID != "" {
		openaiMeta["errorFileId"] = info.ErrorFileID
	}
	// Upstream 47c1403c omits providerMetadata when neither file ID is set.
	if len(openaiMeta) > 0 {
		info.ProviderMetadata = ProviderMetadata{"openai": openaiMeta}
	}
	return info
}
