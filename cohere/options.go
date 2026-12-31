package cohere

import (
	"fmt"
	"math"
	"strconv"
)

type CohereLanguageModelOptions struct {
	Thinking        *CohereThinkingOptions
	SafetyMode      string
	CitationOptions *CohereCitationOptions
	StrictTools     *bool
	Logprobs        *bool
	Priority        *int
}

type CohereThinkingOptions struct {
	Type        string
	TokenBudget *int
}

type CohereCitationOptions struct {
	Mode string
}

type CohereImagePartProviderOptions struct {
	Detail string
}

type CohereEmbeddingContentPart struct {
	Type     string
	Text     string
	ImageURL string
}

type CohereEmbeddingModelOptions struct {
	EmbeddingType   string
	InputType       string
	Truncate        string
	OutputDimension *int
	Content         [][]CohereEmbeddingContentPart
	HasContent      bool
}

type CohereRerankingModelOptions struct {
	MaxTokensPerDoc *int
	Priority        *int
	RelevantSpans   *CohereRerankingRelevantSpansOptions
}

type CohereRerankingRelevantSpansOptions struct {
	Threshold *float64
	MaxSpans  *int
}

type CohereTranscriptionModelOptions struct {
	Language       string
	Temperature    *float64
	TranscriptMode string
}

func cohereOptions(opts ProviderOptions) map[string]any {
	if opts == nil {
		return nil
	}
	return opts["cohere"]
}

func parseLanguageOptions(opts ProviderOptions) (CohereLanguageModelOptions, error) {
	raw := cohereOptions(opts)
	var out CohereLanguageModelOptions
	if raw == nil {
		return out, nil
	}
	if v, ok := raw["thinking"]; ok && !isNilValue(v) {
		th, err := parseThinkingOption(v)
		if err != nil {
			return out, err
		}
		out.Thinking = th
	}
	if v, ok := raw["safetyMode"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "CONTEXTUAL", "STRICT", "OFF") {
			return out, fmt.Errorf("cohere: invalid safetyMode")
		}
		out.SafetyMode = s
	}
	if v, ok := raw["citationOptions"]; ok && !isNilValue(v) {
		co, err := parseCitationOptions(v)
		if err != nil {
			return out, err
		}
		out.CitationOptions = co
	}
	if v, ok := raw["strictTools"]; ok && !isNilValue(v) {
		b, ok := anyBool(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid strictTools")
		}
		out.StrictTools = &b
	}
	if v, ok := raw["logprobs"]; ok && !isNilValue(v) {
		b, ok := anyBool(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid logprobs")
		}
		out.Logprobs = &b
	}
	if v, ok := raw["priority"]; ok && !isNilValue(v) {
		n, ok := anyInt(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid priority")
		}
		out.Priority = &n
	}
	return out, nil
}

func parseThinkingOption(v any) (*CohereThinkingOptions, error) {
	switch t := v.(type) {
	case *CohereThinkingOptions:
		if t.Type != "" && !oneOf(t.Type, "enabled", "disabled") {
			return nil, fmt.Errorf("cohere: invalid thinking type")
		}
		cp := &CohereThinkingOptions{Type: t.Type}
		if t.TokenBudget != nil {
			n := *t.TokenBudget
			cp.TokenBudget = &n
		}
		return cp, nil
	case CohereThinkingOptions:
		return parseThinkingOption(&t)
	case map[string]any:
		th := &CohereThinkingOptions{}
		if tv, ok := t["type"]; ok && !isNilValue(tv) {
			s, ok := anyString(tv)
			if !ok || !oneOf(s, "enabled", "disabled") {
				return nil, fmt.Errorf("cohere: invalid thinking type")
			}
			th.Type = s
		}
		if bv, ok := t["tokenBudget"]; ok && !isNilValue(bv) {
			n, ok := anyInt(bv)
			if !ok {
				return nil, fmt.Errorf("cohere: invalid thinking tokenBudget")
			}
			th.TokenBudget = &n
		}
		return th, nil
	default:
		return nil, fmt.Errorf("cohere: invalid provider option thinking")
	}
}

func parseCitationOptions(v any) (*CohereCitationOptions, error) {
	switch c := v.(type) {
	case *CohereCitationOptions:
		if c.Mode != "" && !oneOf(c.Mode, "ENABLED", "DISABLED", "FAST", "ACCURATE", "OFF") {
			return nil, fmt.Errorf("cohere: invalid citationOptions mode")
		}
		return &CohereCitationOptions{Mode: c.Mode}, nil
	case CohereCitationOptions:
		return parseCitationOptions(&c)
	case map[string]any:
		co := &CohereCitationOptions{}
		if mv, ok := c["mode"]; ok && !isNilValue(mv) {
			s, ok := anyString(mv)
			if !ok || !oneOf(s, "ENABLED", "DISABLED", "FAST", "ACCURATE", "OFF") {
				return nil, fmt.Errorf("cohere: invalid citationOptions mode")
			}
			co.Mode = s
		}
		return co, nil
	default:
		return nil, fmt.Errorf("cohere: invalid provider option citationOptions")
	}
}

func parseImageOptions(md ProviderMetadata) (CohereImagePartProviderOptions, error) {
	var out CohereImagePartProviderOptions
	if md == nil {
		return out, nil
	}
	raw, ok := md["cohere"]
	if !ok || isNilValue(raw) {
		return out, nil
	}
	switch opt := raw.(type) {
	case *CohereImagePartProviderOptions:
		if opt.Detail != "" && !oneOf(opt.Detail, "auto", "low", "high") {
			return out, fmt.Errorf("cohere: invalid image detail")
		}
		return CohereImagePartProviderOptions{Detail: opt.Detail}, nil
	case CohereImagePartProviderOptions:
		return parseImageOptions(ProviderMetadata{"cohere": &opt})
	case map[string]any:
		return parseImageOptionsMap(opt)
	case ProviderMetadata:
		return parseImageOptionsMap(map[string]any(opt))
	default:
		return out, fmt.Errorf("cohere: invalid provider option image")
	}
}

func parseImageOptionsMap(raw map[string]any) (CohereImagePartProviderOptions, error) {
	var out CohereImagePartProviderOptions
	if v, ok := raw["detail"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "auto", "low", "high") {
			return out, fmt.Errorf("cohere: invalid image detail")
		}
		out.Detail = s
	}
	return out, nil
}

func parseEmbeddingOptions(opts ProviderOptions) (CohereEmbeddingModelOptions, error) {
	raw := cohereOptions(opts)
	var out CohereEmbeddingModelOptions
	if raw == nil {
		return out, nil
	}
	if v, ok := raw["embeddingType"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "float", "int8", "uint8", "binary", "ubinary") {
			return out, fmt.Errorf("cohere: invalid embeddingType")
		}
		out.EmbeddingType = s
	}
	if v, ok := raw["inputType"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "search_document", "search_query", "classification", "clustering", "image") {
			return out, fmt.Errorf("cohere: invalid inputType")
		}
		out.InputType = s
	}
	if v, ok := raw["truncate"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "NONE", "START", "END") {
			return out, fmt.Errorf("cohere: invalid truncate")
		}
		out.Truncate = s
	}
	if v, ok := raw["outputDimension"]; ok && !isNilValue(v) {
		n, ok := anyInt(v)
		if !ok || !oneIntOf(n, 256, 512, 768, 1024, 1536, 2048) {
			return out, fmt.Errorf("cohere: invalid outputDimension")
		}
		out.OutputDimension = &n
	}
	if v, ok := raw["content"]; ok && v != nil {
		content, hasContent, err := parseEmbeddingContent(v)
		if err != nil {
			return out, err
		}
		out.Content = content
		out.HasContent = hasContent
	}
	return out, nil
}

func parseEmbeddingContent(v any) ([][]CohereEmbeddingContentPart, bool, error) {
	switch c := v.(type) {
	case [][]CohereEmbeddingContentPart:
		if c == nil {
			return nil, false, nil
		}
		out := make([][]CohereEmbeddingContentPart, len(c))
		for i, entry := range c {
			if entry == nil {
				continue
			}
			if len(entry) == 0 {
				return nil, false, fmt.Errorf("cohere: invalid content entry %d: must have at least one part", i)
			}
			parts := make([]CohereEmbeddingContentPart, len(entry))
			for j, part := range entry {
				if err := validateEmbeddingContentPart(part); err != nil {
					return nil, false, fmt.Errorf("cohere: invalid content entry %d part %d: %w", i, j, err)
				}
				parts[j] = part
			}
			out[i] = parts
		}
		return out, true, nil
	case [][]map[string]any:
		if c == nil {
			return nil, false, nil
		}
		out := make([][]CohereEmbeddingContentPart, len(c))
		for i, entry := range c {
			if entry == nil {
				continue
			}
			parts, err := parseEmbeddingContentEntry(entry)
			if err != nil {
				return nil, false, fmt.Errorf("cohere: invalid content entry %d: %w", i, err)
			}
			out[i] = parts
		}
		return out, true, nil
	case []any:
		if c == nil {
			return nil, false, nil
		}
		out := make([][]CohereEmbeddingContentPart, len(c))
		for i, entry := range c {
			if entry == nil {
				continue
			}
			parts, err := parseEmbeddingContentEntry(entry)
			if err != nil {
				return nil, false, fmt.Errorf("cohere: invalid content entry %d: %w", i, err)
			}
			out[i] = parts
		}
		return out, true, nil
	default:
		return nil, false, fmt.Errorf("cohere: invalid provider option content")
	}
}

func parseEmbeddingContentEntry(entry any) ([]CohereEmbeddingContentPart, error) {
	switch e := entry.(type) {
	case []CohereEmbeddingContentPart:
		if e == nil {
			return nil, nil
		}
		if len(e) == 0 {
			return nil, fmt.Errorf("must have at least one part")
		}
		parts := make([]CohereEmbeddingContentPart, len(e))
		for j, part := range e {
			if err := validateEmbeddingContentPart(part); err != nil {
				return nil, fmt.Errorf("part %d: %w", j, err)
			}
			parts[j] = part
		}
		return parts, nil
	case []map[string]any:
		if e == nil {
			return nil, nil
		}
		if len(e) == 0 {
			return nil, fmt.Errorf("must have at least one part")
		}
		parts := make([]CohereEmbeddingContentPart, len(e))
		for j, rawPart := range e {
			part, err := parseEmbeddingContentPart(rawPart)
			if err != nil {
				return nil, fmt.Errorf("part %d: %w", j, err)
			}
			parts[j] = part
		}
		return parts, nil
	case []any:
		if e == nil {
			return nil, nil
		}
		if len(e) == 0 {
			return nil, fmt.Errorf("must have at least one part")
		}
		parts := make([]CohereEmbeddingContentPart, len(e))
		for j, rawPart := range e {
			part, err := parseEmbeddingContentPart(rawPart)
			if err != nil {
				return nil, fmt.Errorf("part %d: %w", j, err)
			}
			parts[j] = part
		}
		return parts, nil
	default:
		return nil, fmt.Errorf("expected content part slice or nil")
	}
}

func parseEmbeddingContentPart(raw any) (CohereEmbeddingContentPart, error) {
	switch p := raw.(type) {
	case CohereEmbeddingContentPart:
		if err := validateEmbeddingContentPart(p); err != nil {
			return CohereEmbeddingContentPart{}, err
		}
		return p, nil
	case *CohereEmbeddingContentPart:
		if p == nil {
			return CohereEmbeddingContentPart{}, fmt.Errorf("nil content part")
		}
		if err := validateEmbeddingContentPart(*p); err != nil {
			return CohereEmbeddingContentPart{}, err
		}
		return *p, nil
	case map[string]any:
		typ, ok := p["type"].(string)
		if !ok {
			return CohereEmbeddingContentPart{}, fmt.Errorf("missing or invalid type")
		}
		switch typ {
		case "text":
			text, ok := p["text"].(string)
			if !ok {
				return CohereEmbeddingContentPart{}, fmt.Errorf("text part requires string text")
			}
			return CohereEmbeddingContentPart{Type: "text", Text: text}, nil
		case "image_url":
			imgObj, ok := p["image_url"].(map[string]any)
			if !ok {
				return CohereEmbeddingContentPart{}, fmt.Errorf("image_url part requires image_url object")
			}
			u, ok := imgObj["url"].(string)
			if !ok {
				return CohereEmbeddingContentPart{}, fmt.Errorf("image_url part requires string url")
			}
			return CohereEmbeddingContentPart{Type: "image_url", ImageURL: u}, nil
		default:
			return CohereEmbeddingContentPart{}, fmt.Errorf("unsupported content part type %q", typ)
		}
	default:
		return CohereEmbeddingContentPart{}, fmt.Errorf("invalid content part")
	}
}

func validateEmbeddingContentPart(part CohereEmbeddingContentPart) error {
	switch part.Type {
	case "text", "image_url":
		return nil
	default:
		return fmt.Errorf("unsupported content part type %q", part.Type)
	}
}

func parseRerankingOptions(opts ProviderOptions) (CohereRerankingModelOptions, error) {
	raw := cohereOptions(opts)
	var out CohereRerankingModelOptions
	if raw == nil {
		return out, nil
	}
	if v, ok := raw["maxTokensPerDoc"]; ok && !isNilValue(v) {
		n, ok := anyInt(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid maxTokensPerDoc")
		}
		out.MaxTokensPerDoc = &n
	}
	if v, ok := raw["priority"]; ok && !isNilValue(v) {
		n, ok := anyInt(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid priority")
		}
		out.Priority = &n
	}
	if v, ok := raw["relevantSpans"]; ok && !isNilValue(v) {
		rs, err := parseRelevantSpansOption(v)
		if err != nil {
			return out, err
		}
		out.RelevantSpans = rs
	}
	return out, nil
}

func parseRelevantSpansOption(v any) (*CohereRerankingRelevantSpansOptions, error) {
	switch r := v.(type) {
	case *CohereRerankingRelevantSpansOptions:
		cp := &CohereRerankingRelevantSpansOptions{}
		if r.Threshold != nil {
			f := *r.Threshold
			if math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 1 {
				return nil, fmt.Errorf("cohere: invalid relevantSpans threshold")
			}
			cp.Threshold = &f
		}
		if r.MaxSpans != nil {
			n := *r.MaxSpans
			if n <= 0 {
				return nil, fmt.Errorf("cohere: invalid relevantSpans maxSpans")
			}
			cp.MaxSpans = &n
		}
		return cp, nil
	case CohereRerankingRelevantSpansOptions:
		return parseRelevantSpansOption(&r)
	case map[string]any:
		rs := &CohereRerankingRelevantSpansOptions{}
		if tv, ok := r["threshold"]; ok && !isNilValue(tv) {
			f, ok := anyFloat64(tv)
			if !ok || f < 0 || f > 1 {
				return nil, fmt.Errorf("cohere: invalid relevantSpans threshold")
			}
			rs.Threshold = &f
		}
		if mv, ok := r["maxSpans"]; ok && !isNilValue(mv) {
			n, ok := anyInt(mv)
			if !ok || n <= 0 {
				return nil, fmt.Errorf("cohere: invalid relevantSpans maxSpans")
			}
			rs.MaxSpans = &n
		}
		return rs, nil
	default:
		return nil, fmt.Errorf("cohere: invalid provider option relevantSpans")
	}
}

func parseTranscriptionOptions(opts ProviderOptions) (CohereTranscriptionModelOptions, error) {
	raw := cohereOptions(opts)
	var out CohereTranscriptionModelOptions
	if raw == nil {
		return out, nil
	}
	if v, ok := raw["language"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok {
			return out, fmt.Errorf("cohere: invalid language")
		}
		out.Language = s
	}
	if v, ok := raw["temperature"]; ok && !isNilValue(v) {
		f, ok := anyFloat64(v)
		if !ok || f < 0 || f > 1 {
			return out, fmt.Errorf("cohere: invalid temperature")
		}
		out.Temperature = &f
	}
	if v, ok := raw["transcriptMode"]; ok && !isNilValue(v) {
		s, ok := anyString(v)
		if !ok || !oneOf(s, "verbatim", "clean") {
			return out, fmt.Errorf("cohere: invalid transcriptMode")
		}
		out.TranscriptMode = s
	}
	return out, nil
}

func isNilValue(v any) bool {
	if v == nil {
		return true
	}
	switch p := v.(type) {
	case *int:
		return p == nil
	case *float64:
		return p == nil
	case *bool:
		return p == nil
	case *string:
		return p == nil
	case *CohereThinkingOptions:
		return p == nil
	case *CohereCitationOptions:
		return p == nil
	case *CohereImagePartProviderOptions:
		return p == nil
	case *CohereRerankingRelevantSpansOptions:
		return p == nil
	}
	return false
}

func anyString(v any) (string, bool) {
	switch s := v.(type) {
	case string:
		return s, true
	case *string:
		if s != nil {
			return *s, true
		}
	}
	return "", false
}

func anyBool(v any) (bool, bool) {
	switch b := v.(type) {
	case bool:
		return b, true
	case *bool:
		if b != nil {
			return *b, true
		}
	}
	return false, false
}

func anyFloat64(v any) (float64, bool) {
	var f float64
	switch n := v.(type) {
	case float64:
		f = n
	case float32:
		f = float64(n)
	case int:
		f = float64(n)
	case int8:
		f = float64(n)
	case int16:
		f = float64(n)
	case int32:
		f = float64(n)
	case int64:
		f = float64(n)
	case uint:
		f = float64(n)
	case uint8:
		f = float64(n)
	case uint16:
		f = float64(n)
	case uint32:
		f = float64(n)
	case uint64:
		f = float64(n)
	case *float64:
		if n == nil {
			return 0, false
		}
		f = *n
	default:
		return 0, false
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

func anyInt(v any) (int, bool) {
	const (
		maxIntFloat = float64(1 << (strconv.IntSize - 1))
		minIntFloat = -maxIntFloat
	)
	switch n := v.(type) {
	case int:
		return n, true
	case int8:
		return int(n), true
	case int16:
		return int(n), true
	case int32:
		return int(n), true
	case int64:
		if n < math.MinInt || n > math.MaxInt {
			return 0, false
		}
		return int(n), true
	case uint:
		if n > math.MaxInt {
			return 0, false
		}
		return int(n), true
	case uint8:
		return int(n), true
	case uint16:
		return int(n), true
	case uint32:
		if uint64(n) > uint64(math.MaxInt) {
			return 0, false
		}
		return int(n), true
	case uint64:
		if n > math.MaxInt {
			return 0, false
		}
		return int(n), true
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) || math.Trunc(n) != n || n < minIntFloat || n >= maxIntFloat {
			return 0, false
		}
		return int(n), true
	case float32:
		f := float64(n)
		if math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f || f < minIntFloat || f >= maxIntFloat {
			return 0, false
		}
		return int(f), true
	case *int:
		if n != nil {
			return *n, true
		}
	}
	return 0, false
}

func oneOf(s string, values ...string) bool {
	for _, v := range values {
		if s == v {
			return true
		}
	}
	return false
}

func oneIntOf(n int, values ...int) bool {
	for _, v := range values {
		if n == v {
			return true
		}
	}
	return false
}
