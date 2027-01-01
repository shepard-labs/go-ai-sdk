package google

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

const (
	googleBatchInlineCreationMaxBytes = 20 << 20  // 20 MiB
	googleBatchInputFileMaxBytes      = 2 << 30   // 2 GiB
	maxGoogleBatchResultLineBytes     = 64 << 20  // 64 MiB
	maxGoogleBatchResultTotalBytes    = 256 << 20 // 256 MiB
)

// BatchRequest is a single text generation request within a Google batch.
type BatchRequest struct {
	ID      string
	ModelID string
	Options GenerateOptions
}

// BatchStartOptions configures a Batch.Start call.
type BatchStartOptions struct {
	Requests   []BatchRequest
	WebhookURL string
	Headers    http.Header
}

// BatchListOptions configures pagination for Batch.List.
type BatchListOptions struct {
	Limit   *int
	Cursor  string
	Headers http.Header
}

// BatchStats summarizes Google batch request counts.
type BatchStats struct {
	RequestCount           *int64 `json:"requestCount,omitempty"`
	SuccessfulRequestCount *int64 `json:"successfulRequestCount,omitempty"`
	FailedRequestCount     *int64 `json:"failedRequestCount,omitempty"`
	PendingRequestCount    *int64 `json:"pendingRequestCount,omitempty"`
}

// BatchInfo represents a Google batch operation and normalized status.
// Status is one of "pending", "completed", "failed", "cancelled", "expired".
type BatchInfo struct {
	ID               string
	Status           string
	RawState         string
	CreatedAt        string
	Stats            *BatchStats
	OutputFile       string
	Error            *APIError
	ProviderMetadata ProviderMetadata
}

// BatchListResult is one page returned by Batch.List.
type BatchListResult struct {
	Batches    []BatchInfo
	NextCursor string
}

// BatchResultLine is one decoded batch item result.
// Status is one of "succeeded", "failed", "cancelled".
type BatchResultLine struct {
	ID       string
	Status   string
	Response *GenerateResult
	Error    *APIError
}

// Batch provides access to the Google Gemini Batch API.
type Batch interface {
	Start(ctx context.Context, opts BatchStartOptions) (*BatchInfo, []Warning, error)
	Get(ctx context.Context, batchID string, headers ...http.Header) (*BatchInfo, error)
	Cancel(ctx context.Context, batchID string, headers ...http.Header) error
	List(ctx context.Context, opts BatchListOptions) (*BatchListResult, error)
	Results(ctx context.Context, batchID string, headers ...http.Header) ([]BatchResultLine, error)
}

type googleBatchClient struct {
	provider *googleProvider
}

func newBatchClient(p *googleProvider) Batch {
	return &googleBatchClient{provider: p}
}

type apiBatchOperation struct {
	Name     string `json:"name"`
	Done     bool   `json:"done"`
	Metadata *struct {
		State      string          `json:"state,omitempty"`
		CreateTime string          `json:"createTime,omitempty"`
		BatchStats *BatchStats     `json:"batchStats,omitempty"`
		Output     *apiBatchOutput `json:"output,omitempty"`
	} `json:"metadata,omitempty"`
	Error *struct {
		Code    any    `json:"code,omitempty"`
		Message string `json:"message,omitempty"`
		Status  string `json:"status,omitempty"`
		Details []any  `json:"details,omitempty"`
	} `json:"error,omitempty"`
	Response *apiBatchOutput `json:"response,omitempty"`
}

type apiBatchOutput struct {
	ResponsesFile    string `json:"responsesFile,omitempty"`
	InlinedResponses *struct {
		InlinedResponses []apiBatchInlinedResult `json:"inlinedResponses,omitempty"`
	} `json:"inlinedResponses,omitempty"`
}

type apiBatchInlinedResult struct {
	Metadata struct {
		Key string `json:"key"`
	} `json:"metadata"`
	Response json.RawMessage `json:"response,omitempty"`
	Error    *apiBatchError  `json:"error,omitempty"`
}

type apiBatchError struct {
	Code    any    `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
	Status  string `json:"status,omitempty"`
	Details []any  `json:"details,omitempty"`
}

type apiBatchListResponse struct {
	Operations    []apiBatchOperation `json:"operations"`
	NextPageToken string              `json:"nextPageToken"`
}

type apiBatchFileLine struct {
	Key      string          `json:"key"`
	Response json.RawMessage `json:"response,omitempty"`
	Error    *apiBatchError  `json:"error,omitempty"`
}

func (c *googleBatchClient) Start(ctx context.Context, opts BatchStartOptions) (*BatchInfo, []Warning, error) {
	if c.provider.err != nil {
		return nil, nil, c.provider.err
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if len(opts.Requests) == 0 {
		return nil, nil, InvalidPromptError{Message: "Google batch requires at least one request."}
	}
	modelID := opts.Requests[0].ModelID
	if modelID == "" {
		return nil, nil, InvalidPromptError{Message: "Google batch request ModelID is required."}
	}
	for _, r := range opts.Requests {
		if r.ModelID != modelID {
			return nil, nil, InvalidPromptError{Message: "Google batch requests must all target the same model."}
		}
		if r.ID == "" {
			return nil, nil, InvalidPromptError{Message: "Google batch request ID is required."}
		}
	}

	displayName := "ai-sdk-batch-" + c.provider.generateID()
	lm := &googleLanguageModel{provider: c.provider, modelID: modelID}
	var allWarnings []Warning

	type inlinedEntry struct {
		Request  map[string]any    `json:"request"`
		Metadata map[string]string `json:"metadata"`
	}
	inlined := make([]inlinedEntry, 0, len(opts.Requests))
	var fileBuf bytes.Buffer
	useFile := false

	inlineBatchMap := map[string]any{"displayName": displayName}
	if opts.WebhookURL != "" {
		inlineBatchMap["webhookConfig"] = map[string]any{"uris": []string{opts.WebhookURL}}
	}
	inlineBatchMap["inputConfig"] = map[string]any{"requests": map[string]any{"requests": []any{}}}
	baseBytes, err := json.Marshal(map[string]any{"batch": inlineBatchMap})
	if err != nil {
		return nil, allWarnings, err
	}
	inlineBytes := len(baseBytes)

	appendJSONL := func(key string, reqBody map[string]any) error {
		line, err := marshalBatchJSONLLine(key, reqBody)
		if err != nil {
			return err
		}
		if int64(fileBuf.Len())+int64(len(line)) > googleBatchInputFileMaxBytes {
			return InvalidPromptError{Message: "Google batch input files must not exceed 2 GB."}
		}
		fileBuf.Write(line)
		return nil
	}

	for _, req := range opts.Requests {
		args, err := lm.getArgs(req.Options)
		if err != nil {
			return nil, allWarnings, err
		}
		contents, system, cw, err := ConvertPromptWithOptions(modelID, req.Options, PromptConvertOptions{
			IncludeFunctionCallIDs: !args.IsVertex,
			IsVertexLike:           args.IsVertexLike,
		})
		if err != nil {
			return nil, allWarnings, err
		}
		body, _, bw, _, err := lm.buildChatRequestWithJSONTool(args, req.Options, contents, system)
		if err != nil {
			return nil, allWarnings, err
		}
		if gc, ok := body["generationConfig"].(map[string]any); ok {
			if _, hasSchema := gc["responseJsonSchema"]; hasSchema {
				return nil, allWarnings, UnsupportedFunctionalityError{
					Functionality: fmt.Sprintf("structured output schemas in Google batches (request %q); set providerOptions.google.structuredOutputs=false to omit the schema", req.ID),
				}
			}
		}
		allWarnings = append(allWarnings, args.Warnings...)
		allWarnings = append(allWarnings, cw...)
		allWarnings = append(allWarnings, bw...)

		entry := inlinedEntry{
			Request:  body,
			Metadata: map[string]string{"key": req.ID},
		}
		if !useFile {
			eb, err := json.Marshal(entry)
			if err != nil {
				return nil, allWarnings, err
			}
			nextSize := inlineBytes + len(eb) + 1
			if nextSize < googleBatchInlineCreationMaxBytes {
				inlined = append(inlined, entry)
				inlineBytes = nextSize
			} else {
				useFile = true
				for _, prev := range inlined {
					if err := appendJSONL(prev.Metadata["key"], prev.Request); err != nil {
						return nil, allWarnings, err
					}
				}
				inlined = nil
				if err := appendJSONL(req.ID, body); err != nil {
					return nil, allWarnings, err
				}
			}
		} else {
			if err := appendJSONL(req.ID, body); err != nil {
				return nil, allWarnings, err
			}
		}
	}

	var perCall http.Header
	if len(opts.Headers) > 0 {
		perCall = cloneHeader(opts.Headers)
	}
	createPath := "/" + getModelPath(modelID) + ":batchGenerateContent"

	if !useFile {
		inlineBatchMap["inputConfig"] = map[string]any{
			"requests": map[string]any{"requests": inlined},
		}
		payload, err := json.Marshal(map[string]any{"batch": inlineBatchMap})
		if err != nil {
			return nil, allWarnings, err
		}
		resp, err := c.provider.executeJSON(ctx, createPath, payload, perCall)
		if err != nil {
			return nil, allWarnings, err
		}
		info, err := parseBatchOperation(resp.Body)
		return info, allWarnings, err
	}

	fileName, fileExpiry, err := c.uploadJSONL(ctx, displayName+"-input", fileBuf.Bytes(), perCall)
	if err != nil {
		return nil, allWarnings, err
	}
	fileBatchMap := map[string]any{
		"displayName": displayName,
		"inputConfig": map[string]any{"fileName": fileName},
	}
	if opts.WebhookURL != "" {
		fileBatchMap["webhookConfig"] = map[string]any{"uris": []string{opts.WebhookURL}}
	}
	payload, err := json.Marshal(map[string]any{"batch": fileBatchMap})
	if err != nil {
		return nil, allWarnings, err
	}
	resp, err := c.provider.executeJSON(ctx, createPath, payload, perCall)
	if err != nil {
		return nil, allWarnings, err
	}
	info, err := parseBatchOperation(resp.Body)
	if err != nil {
		return nil, allWarnings, err
	}
	gm := map[string]any{"inputFileId": fileName}
	if fileExpiry != "" {
		gm["inputFileExpiresAt"] = fileExpiry
	}
	info.ProviderMetadata = ProviderMetadata{"google": gm}
	return info, allWarnings, nil
}

func marshalBatchJSONLLine(key string, req map[string]any) ([]byte, error) {
	b, err := json.Marshal(map[string]any{"key": key, "request": req})
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func (c *googleBatchClient) uploadJSONL(ctx context.Context, displayName string, data []byte, perCall http.Header) (string, string, error) {
	initURL, err := c.provider.rootRequestURL("/upload/v1beta/files")
	if err != nil {
		return "", "", err
	}
	initHeaders := cloneHeader(perCall)
	initHeaders.Set("X-Goog-Upload-Protocol", "resumable")
	initHeaders.Set("X-Goog-Upload-Command", "start")
	initHeaders.Set("X-Goog-Upload-Header-Content-Length", strconv.Itoa(len(data)))
	initHeaders.Set("X-Goog-Upload-Header-Content-Type", "application/jsonl")

	initBody, err := json.Marshal(map[string]any{"file": map[string]any{"display_name": displayName}})
	if err != nil {
		return "", "", err
	}
	apiResp, err := c.provider.executeBufferedURL(ctx, http.MethodPost, initURL, "application/json", initBody, initHeaders)
	if err != nil {
		return "", "", err
	}
	uploadURL := apiResp.Headers.Get("X-Goog-Upload-URL")
	if uploadURL == "" {
		return "", "", InvalidResponseDataError{Message: "missing X-Goog-Upload-URL header from Google Files upload start"}
	}
	resolvedUploadURL, err := resolveSameOriginUploadURL(uploadURL, c.provider.baseURL)
	if err != nil {
		return "", "", err
	}

	uploadReq, err := http.NewRequestWithContext(ctx, http.MethodPost, resolvedUploadURL, bytes.NewReader(data))
	if err != nil {
		return "", "", err
	}
	uploadReq.Header.Set("X-Goog-Upload-Offset", "0")
	uploadReq.Header.Set("X-Goog-Upload-Command", "upload, finalize")
	uploadReq.Header.Set("Content-Type", "application/jsonl")
	uploadResp, err := c.provider.fetch.Do(uploadReq)
	if err != nil {
		return "", "", err
	}
	uploaded, err := c.provider.readResponse(uploadResp)
	if err != nil {
		return "", "", err
	}
	var out struct {
		File struct {
			Name           string `json:"name"`
			ExpirationTime string `json:"expirationTime"`
		} `json:"file"`
	}
	if err := json.Unmarshal(uploaded.Body, &out); err != nil {
		return "", "", InvalidResponseDataError{Message: err.Error(), Data: string(uploaded.Body)}
	}
	if out.File.Name == "" {
		return "", "", InvalidResponseDataError{Message: "missing file.name in batch upload response", Data: string(uploaded.Body)}
	}
	return out.File.Name, out.File.ExpirationTime, nil
}

func (c *googleBatchClient) Get(ctx context.Context, batchID string, headers ...http.Header) (*BatchInfo, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	if strings.TrimSpace(batchID) == "" {
		return nil, InvalidPromptError{Message: "batchID is required."}
	}
	var perCall http.Header
	if len(headers) > 0 {
		perCall = cloneHeader(headers[0])
	}
	resp, err := c.provider.executeGet(ctx, "/"+encodeBatchResourcePath(batchID), perCall)
	if err != nil {
		return nil, err
	}
	return parseBatchOperation(resp.Body)
}

func (c *googleBatchClient) Cancel(ctx context.Context, batchID string, headers ...http.Header) error {
	if c.provider.err != nil {
		return c.provider.err
	}
	if strings.TrimSpace(batchID) == "" {
		return InvalidPromptError{Message: "batchID is required."}
	}
	var perCall http.Header
	if len(headers) > 0 {
		perCall = cloneHeader(headers[0])
	}
	_, err := c.provider.executeJSON(ctx, "/"+encodeBatchResourcePath(batchID)+":cancel", []byte("{}"), perCall)
	return err
}

func (c *googleBatchClient) List(ctx context.Context, opts BatchListOptions) (*BatchListResult, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	q := url.Values{}
	if opts.Limit != nil {
		q.Set("pageSize", strconv.Itoa(*opts.Limit))
	}
	if opts.Cursor != "" {
		q.Set("pageToken", opts.Cursor)
	}
	path := "/batches"
	if len(q) > 0 {
		path += "?" + q.Encode()
	}
	resp, err := c.provider.executeGet(ctx, path, cloneHeader(opts.Headers))
	if err != nil {
		return nil, err
	}
	var page apiBatchListResponse
	if err := json.Unmarshal(resp.Body, &page); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	batches := make([]BatchInfo, 0, len(page.Operations))
	for _, op := range page.Operations {
		batches = append(batches, convertBatchOperation(op))
	}
	return &BatchListResult{Batches: batches, NextCursor: page.NextPageToken}, nil
}

func (c *googleBatchClient) Results(ctx context.Context, batchID string, headers ...http.Header) ([]BatchResultLine, error) {
	if c.provider.err != nil {
		return nil, c.provider.err
	}
	if strings.TrimSpace(batchID) == "" {
		return nil, InvalidPromptError{Message: "batchID is required."}
	}
	var perCall http.Header
	if len(headers) > 0 {
		perCall = cloneHeader(headers[0])
	}
	resp, err := c.provider.executeGet(ctx, "/"+encodeBatchResourcePath(batchID), perCall)
	if err != nil {
		return nil, err
	}
	var op apiBatchOperation
	if err := json.Unmarshal(resp.Body, &op); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(resp.Body)}
	}
	info := convertBatchOperation(op)
	if info.Status == "pending" {
		return nil, InvalidPromptError{Message: fmt.Sprintf("Google batch %q is not complete.", batchID)}
	}

	lm := &googleLanguageModel{provider: c.provider}
	// Inline responses.
	var inlined []apiBatchInlinedResult
	if op.Metadata != nil && op.Metadata.Output != nil && op.Metadata.Output.InlinedResponses != nil {
		inlined = op.Metadata.Output.InlinedResponses.InlinedResponses
	} else if op.Response != nil && op.Response.InlinedResponses != nil {
		inlined = op.Response.InlinedResponses.InlinedResponses
	}
	if inlined != nil {
		out := make([]BatchResultLine, 0, len(inlined))
		for _, item := range inlined {
			out = append(out, convertBatchResultEntry(lm, item.Metadata.Key, item.Response, item.Error))
		}
		return out, nil
	}

	// File responses.
	responsesFile := info.OutputFile
	if responsesFile == "" {
		if info.Status == "completed" {
			return nil, InvalidResponseDataError{Message: fmt.Sprintf("Google batch %q completed without batch output.", batchID), Data: string(resp.Body)}
		}
		return nil, nil
	}

	dlURL, err := c.provider.rootRequestURL("/download/v1beta/" + encodeBatchResourcePath(responsesFile) + ":download?alt=media")
	if err != nil {
		return nil, err
	}
	dlResp, err := c.provider.openWithRetry(ctx, http.MethodGet, dlURL, nil, "", perCall)
	if err != nil {
		return nil, err
	}
	defer dlResp.Body.Close()

	var out []BatchResultLine
	lr := io.LimitReader(dlResp.Body, maxGoogleBatchResultTotalBytes+1)
	var totalBytes int64
	scanner := bufio.NewScanner(lr)
	scanner.Buffer(make([]byte, 64<<10), maxGoogleBatchResultLineBytes)
	for scanner.Scan() {
		totalBytes += int64(len(scanner.Bytes())) + 1
		if totalBytes > maxGoogleBatchResultTotalBytes {
			return nil, InvalidResponseDataError{Message: "Google batch result download exceeded maximum allowed size."}
		}
		lineBytes := bytes.TrimSpace(scanner.Bytes())
		if len(lineBytes) == 0 {
			continue
		}
		var line apiBatchFileLine
		if err := json.Unmarshal(lineBytes, &line); err != nil {
			return nil, InvalidResponseDataError{Message: "invalid batch result JSONL line: " + err.Error(), Data: string(lineBytes)}
		}
		out = append(out, convertBatchResultEntry(lm, line.Key, line.Response, line.Error))
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

func convertBatchResultEntry(lm *googleLanguageModel, key string, respRaw json.RawMessage, errObj *apiBatchError) BatchResultLine {
	if errObj != nil {
		status := "failed"
		if errObj.Status == "CANCELLED" || fmt.Sprint(errObj.Code) == "1" {
			status = "cancelled"
		}
		return BatchResultLine{
			ID:     key,
			Status: status,
			Error: &APIError{
				Type:    errObj.Status,
				Status:  errObj.Status,
				Code:    errObj.Code,
				Message: errObj.Message,
				Details: errObj.Details,
			},
		}
	}
	if len(respRaw) == 0 || bytes.Equal(bytes.TrimSpace(respRaw), []byte("null")) {
		return BatchResultLine{
			ID:     key,
			Status: "failed",
			Error: &APIError{
				Code:    "invalid_batch_result",
				Message: "Google returned a batch result without a response or error.",
			},
		}
	}
	parsed, warnings, err := lm.parseGenerateResponse(respRaw, nil, http.Header{})
	if err != nil {
		return BatchResultLine{
			ID:     key,
			Status: "failed",
			Error:  &APIError{Code: "invalid_response", Message: err.Error()},
		}
	}
	if parsed.Response.ModelID == "" {
		if gm, ok := parsed.ProviderMetadata["google"].(map[string]any); ok {
			if mv, ok := gm["modelVersion"].(string); ok && mv != "" {
				parsed.Response.ModelID = mv
			}
			if parsed.Response.ID == "" {
				if id, ok := gm["responseId"].(string); ok && id != "" {
					parsed.Response.ID = id
				}
			}
		}
		if parsed.Response.ModelID == "" {
			parsed.Response.ModelID = lm.modelID
		}
	}
	parsed.Warnings = warnings
	return BatchResultLine{
		ID:       key,
		Status:   "succeeded",
		Response: parsed,
	}
}

func parseBatchOperation(body []byte) (*BatchInfo, error) {
	var op apiBatchOperation
	if err := json.Unmarshal(body, &op); err != nil {
		return nil, InvalidResponseDataError{Message: err.Error(), Data: string(body)}
	}
	info := convertBatchOperation(op)
	return &info, nil
}

func convertBatchOperation(op apiBatchOperation) BatchInfo {
	rawState := ""
	createdAt := ""
	var stats *BatchStats
	outputFile := ""
	if op.Metadata != nil {
		rawState = op.Metadata.State
		createdAt = op.Metadata.CreateTime
		stats = op.Metadata.BatchStats
		if op.Metadata.Output != nil {
			outputFile = op.Metadata.Output.ResponsesFile
		}
	}
	if outputFile == "" && op.Response != nil {
		outputFile = op.Response.ResponsesFile
	}
	status := normalizeGoogleBatchStatus(rawState, op.Done, op.Error != nil)
	var apiErr *APIError
	if op.Error != nil {
		apiErr = &APIError{
			Type:    op.Error.Status,
			Status:  op.Error.Status,
			Code:    op.Error.Code,
			Message: op.Error.Message,
			Details: op.Error.Details,
		}
	}
	return BatchInfo{
		ID:         op.Name,
		Status:     status,
		RawState:   rawState,
		CreatedAt:  createdAt,
		Stats:      stats,
		OutputFile: outputFile,
		Error:      apiErr,
	}
}

func normalizeGoogleBatchStatus(state string, done bool, hasError bool) string {
	switch strings.ToUpper(state) {
	case "BATCH_STATE_SUCCEEDED", "SUCCEEDED":
		return "completed"
	case "BATCH_STATE_FAILED", "FAILED":
		return "failed"
	case "BATCH_STATE_CANCELLED", "CANCELLED", "BATCH_STATE_CANCELED", "CANCELED":
		return "cancelled"
	case "BATCH_STATE_EXPIRED", "EXPIRED":
		return "expired"
	default:
		if hasError {
			return "failed"
		}
		if done {
			return "completed"
		}
		return "pending"
	}
}

func encodeBatchResourcePath(resource string) string {
	parts := strings.Split(strings.TrimPrefix(resource, "/"), "/")
	for i, seg := range parts {
		parts[i] = encodePathSegment(seg)
	}
	return strings.Join(parts, "/")
}
