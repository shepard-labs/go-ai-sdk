package google

// GoogleJSONAccumulator assembles JSON for a single streaming function-call
// input from a sequence of APIPartialArg updates. The accumulator is scoped
// to a single function-call id and is reset between calls.
//
// The accumulator mirrors the upstream google-json-accumulator.ts behavior:
// it maintains a path stack of CONTAINER entries (one per object/array
// currently open in the output) and emits JSON text fragments that the
// caller concatenates in order. The container kind is inferred from the
// NEXT path segment: a number index means the current container holds an
// array; a string key means it holds an object.
//
// Path semantics: the path's last segment is the LEAF (the value being
// written). All earlier segments are CONTAINERS. The root is implicit
// and is opened by ensureRoot on the first Push.

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

// GoogleJSONAccumulator is a single-call scoped JSON builder. Zero value is
// ready to use.
type GoogleJSONAccumulator struct {
	pathStack   []pathEntry
	stringOpen  bool
	closed      bool
	accumulated map[string]any // structured view of the current state
}

func (a *GoogleJSONAccumulator) ensureAccumulated() {
	if a.accumulated == nil {
		a.accumulated = map[string]any{}
	}
}

func getChild(cur any, seg any) (any, bool) {
	switch v := cur.(type) {
	case map[string]any:
		switch k := seg.(type) {
		case string:
			val, ok := v[k]
			return val, ok
		case int:
			val, ok := v[strconv.Itoa(k)]
			return val, ok
		}
		return nil, false
	case []any:
		if idx, ok := seg.(int); ok {
			if idx < 0 || idx >= len(v) {
				return nil, false
			}
			return v[idx], true
		}
		return nil, false
	default:
		return nil, false
	}
}

func (a *GoogleJSONAccumulator) getNested(segments []any) (any, bool) {
	if a.accumulated == nil {
		return nil, false
	}
	var cur any = a.accumulated
	for _, seg := range segments {
		next, ok := getChild(cur, seg)
		if !ok {
			return nil, false
		}
		cur = next
	}
	return cur, true
}

func setNestedValue(cur any, segments []any, value any) any {
	if len(segments) == 0 {
		return value
	}
	switch s := segments[0].(type) {
	case string:
		if arr, ok := cur.([]any); ok {
			// Non-index string keys on an array are not array elements and
			// are not serialized into JSON arrays.
			return arr
		}
		m, ok := cur.(map[string]any)
		if !ok || m == nil {
			m = map[string]any{}
		}
		m[s] = setNestedValue(m[s], segments[1:], value)
		return m
	case int:
		if s < 0 {
			return cur
		}
		if m, ok := cur.(map[string]any); ok && m != nil {
			key := strconv.Itoa(s)
			m[key] = setNestedValue(m[key], segments[1:], value)
			return m
		}
		arr, ok := cur.([]any)
		if !ok {
			arr = []any{}
		}
		for len(arr) <= s {
			arr = append(arr, nil)
		}
		arr[s] = setNestedValue(arr[s], segments[1:], value)
		return arr
	default:
		return cur
	}
}

func (a *GoogleJSONAccumulator) setNested(segments []any, value any) {
	a.ensureAccumulated()
	if len(segments) == 0 {
		return
	}
	if m, ok := setNestedValue(a.accumulated, segments, value).(map[string]any); ok {
		a.accumulated = m
	}
}

// canonicalArrayIndex reports whether s is a canonical JS array-index string
// ("0", "1", ... with no leading zeros, signs, or whitespace) below 2^32-1.
func canonicalArrayIndex(s string) (int, bool) {
	if s == "" || (s[0] == '0' && len(s) > 1) {
		return 0, false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, false
		}
	}
	n, err := strconv.ParseUint(s, 10, 32)
	if err != nil || n >= 1<<32-1 {
		return 0, false
	}
	return int(n), true
}

// normalizeAndCheckIndexes normalizes canonical dotted array indexes in place
// (only while traversing an existing array, leaving numeric object keys as
// strings) and checks that every array index is an existing element or the
// next one. A missing or null parent is treated as a new array starting at 0.
func (a *GoogleJSONAccumulator) normalizeAndCheckIndexes(segments []any) bool {
	var cur any = a.accumulated
	if cur == nil {
		cur = map[string]any{}
	}
	for i, seg := range segments {
		pathSegment := seg
		if arr, ok := cur.([]any); ok && arr != nil {
			if s, ok := pathSegment.(string); ok {
				if idx, ok := canonicalArrayIndex(s); ok {
					pathSegment = idx
					segments[i] = idx
				}
			}
		}
		if idx, ok := pathSegment.(int); ok {
			length, hasLength := 0, false
			if arr, ok := cur.([]any); ok {
				length = len(arr)
				hasLength = true
			} else if cur == nil {
				length = 0
				hasLength = true
			}
			if hasLength && idx > length {
				return false
			}
		}
		next, ok := getChild(cur, pathSegment)
		if !ok {
			next = nil
		}
		cur = next
	}
	return true
}

type pathEntry struct {
	segment    any // string for object keys, int for array indices
	isArray    bool
	childCount int
}

// parsePath parses a JSON-path string like "recipe.ingredients[0].name"
// into a list of path segments. Object keys are strings; array indices
// are ints. Returns nil for an empty path.
func (a *GoogleJSONAccumulator) parsePath(path string) ([]any, error) {
	if path == "" {
		return nil, nil
	}
	var out []any
	i := 0
	for i < len(path) {
		if path[i] == '"' {
			// Quoted key.
			j := i + 1
			var sb strings.Builder
			for j < len(path) && path[j] != '"' {
				if path[j] == '\\' && j+1 < len(path) {
					sb.WriteByte(path[j+1])
					j += 2
					continue
				}
				sb.WriteByte(path[j])
				j++
			}
			if j >= len(path) {
				return nil, fmt.Errorf("google: unterminated quoted key in %q", path)
			}
			out = append(out, sb.String())
			i = j + 1
		} else if path[i] == '[' {
			// Array index.
			j := i + 1
			start := j
			for j < len(path) && path[j] >= '0' && path[j] <= '9' {
				j++
			}
			if j == start || j >= len(path) || path[j] != ']' {
				return nil, fmt.Errorf("google: malformed array index in %q", path)
			}
			n, err := strconv.Atoi(path[start:j])
			if err != nil {
				return nil, fmt.Errorf("google: bad array index in %q: %w", path, err)
			}
			out = append(out, n)
			i = j + 1
		} else {
			// Bareword key.
			j := i
			for j < len(path) && path[j] != '.' && path[j] != '[' {
				j++
			}
			out = append(out, path[i:j])
			i = j
		}
		if i < len(path) && path[i] == '.' {
			i++
		}
	}
	return out, nil
}

// Push consumes a single partial-args entry and returns the JSON text
// fragment to append to the call's input. Callers should concatenate each
// returned fragment in order and append Finalize's closing fragment once
// the stream ends. Skipped entries (non-contiguous array indexes, value-less
// terminators on existing paths, root paths, and willContinue placeholders)
// return an empty fragment with no error.
func (a *GoogleJSONAccumulator) Push(arg internal.APIPartialArg) (string, error) {
	if a.closed {
		return "", fmt.Errorf("google: Push after Finalize")
	}

	value, valueJSON, hasValue := resolvePartialArgValue(arg)
	// Vertex terminates an array with a value-less `$.path[]` entry and an
	// object with a value-less `$.path{}` entry. For an empty container, that
	// terminator is the only entry sent for the path.
	isArrayTerminator := !hasValue && strings.HasSuffix(arg.JSONPath, "[]")
	isObjectTerminator := !hasValue && strings.HasSuffix(arg.JSONPath, "{}")
	jsonPath := arg.JSONPath
	if isArrayTerminator || isObjectTerminator {
		jsonPath = jsonPath[:len(jsonPath)-2]
	}
	rawPath := strings.TrimPrefix(jsonPath, "$.")
	if rawPath == "" || rawPath == "$" {
		return "", nil
	}

	segments, err := a.parsePath(rawPath)
	if err != nil {
		return "", err
	}
	if len(segments) == 0 {
		return "", nil
	}
	if !a.normalizeAndCheckIndexes(segments) {
		return "", nil
	}

	existingValue, exists := a.getNested(segments)
	if arg.StringValue != nil && exists {
		if prev, ok := existingValue.(string); ok {
			a.setNested(segments, prev+*arg.StringValue)
			delta := escapeJSONString(*arg.StringValue)
			if !arg.WillContinue {
				delta += a.closeOpenString()
			}
			return delta, nil
		}
	}

	if !hasValue {
		// A value-less entry for a path without a value is an empty container
		// (an empty container has no leaves to stream). Value-less entries for
		// existing paths are string, array, or object terminators. A string
		// terminator closes the open string; container terminators are ignored.
		if exists {
			if _, isStr := existingValue.(string); isStr && !arg.WillContinue {
				return a.closeOpenString(), nil
			}
			return "", nil
		}
		if arg.WillContinue {
			return "", nil
		}

		var containerVal any = map[string]any{}
		if isArrayTerminator {
			containerVal = []any{}
		}
		a.setNested(segments, containerVal)
		return a.emitContainer(segments, isArrayTerminator), nil
	}

	a.setNested(segments, value)
	return a.emitNavigationTo(segments, arg, valueJSON), nil
}

func (a *GoogleJSONAccumulator) closeOpenString() string {
	if !a.stringOpen {
		return ""
	}
	a.stringOpen = false
	return `"`
}

func (a *GoogleJSONAccumulator) ensureRoot() string {
	if len(a.pathStack) == 0 {
		a.pathStack = append(a.pathStack, pathEntry{segment: "", isArray: false, childCount: 0})
		return "{"
	}
	return ""
}

// emitNavigationTo navigates to targetSegments, writes the leaf value, and
// returns the emitted JSON text fragment.
func (a *GoogleJSONAccumulator) emitNavigationTo(targetSegments []any, arg internal.APIPartialArg, valueJSON string) string {
	var fragment strings.Builder
	fragment.WriteString(a.closeOpenString())
	fragment.WriteString(a.ensureRoot())

	targetContainerSegments := targetSegments[:len(targetSegments)-1]
	leafSegment := targetSegments[len(targetSegments)-1]

	commonDepth := a.findCommonStackDepth(targetContainerSegments)
	fragment.WriteString(a.closeDownTo(commonDepth))
	fragment.WriteString(a.openDownTo(targetContainerSegments, leafSegment))
	fragment.WriteString(a.emitLeaf(leafSegment, arg, valueJSON))

	return fragment.String()
}

// emitContainer navigates to targetSegments and opens an empty array or object
// container there, leaving it open on the path stack so children can follow.
func (a *GoogleJSONAccumulator) emitContainer(targetSegments []any, isArray bool) string {
	var fragment strings.Builder
	fragment.WriteString(a.closeOpenString())
	fragment.WriteString(a.ensureRoot())

	commonDepth := a.findCommonStackDepth(targetSegments)
	fragment.WriteString(a.closeDownTo(commonDepth))

	var leafSegment any = ""
	if isArray {
		leafSegment = 0
	}
	fragment.WriteString(a.openDownTo(targetSegments, leafSegment))

	return fragment.String()
}

// findCommonStackDepth returns the deepest stack index (0-based) such that
// the path through [0..commonDepth-1] matches the target container's
// segments. The root is index 0; the first real container is index 1.
func (a *GoogleJSONAccumulator) findCommonStackDepth(target []any) int {
	max := len(a.pathStack) - 1
	if max > len(target) {
		max = len(target)
	}
	common := 0
	for i := 0; i < max; i++ {
		if pathEqual(a.pathStack[i+1].segment, target[i]) {
			common++
		} else {
			break
		}
	}
	return common + 1
}

func pathEqual(a, b any) bool {
	return a == b
}

// closeDownTo closes containers from the deepest down to (but not
// including) targetDepth. Returns the closing characters.
func (a *GoogleJSONAccumulator) closeDownTo(targetDepth int) string {
	if targetDepth > len(a.pathStack) {
		targetDepth = len(a.pathStack)
	}
	var frag strings.Builder
	for len(a.pathStack) > targetDepth {
		entry := a.pathStack[len(a.pathStack)-1]
		a.pathStack = a.pathStack[:len(a.pathStack)-1]
		if entry.isArray {
			frag.WriteByte(']')
		} else {
			frag.WriteByte('}')
		}
	}
	return frag.String()
}

// openDownTo opens new containers from the current depth down to the
// target container, then prepares to receive the leaf.
func (a *GoogleJSONAccumulator) openDownTo(targetContainer []any, leaf any) string {
	var frag strings.Builder
	startIdx := len(a.pathStack) - 1
	for i := startIdx; i < len(targetContainer); i++ {
		seg := targetContainer[i]
		parent := &a.pathStack[len(a.pathStack)-1]
		if parent.childCount > 0 {
			frag.WriteByte(',')
		}
		parent.childCount++
		if ks, ok := seg.(string); ok {
			frag.WriteByte('"')
			frag.WriteString(escapeJSONString(ks))
			frag.WriteByte('"')
			frag.WriteByte(':')
		}
		// Container kind is determined by the next segment (or leaf).
		var childSeg any
		if i+1 < len(targetContainer) {
			childSeg = targetContainer[i+1]
		} else {
			childSeg = leaf
		}
		isArr := false
		switch childSeg.(type) {
		case int, float64:
			isArr = true
		}
		if isArr {
			frag.WriteByte('[')
		} else {
			frag.WriteByte('{')
		}
		a.pathStack = append(a.pathStack, pathEntry{segment: seg, isArray: isArr, childCount: 0})
	}
	return frag.String()
}

// emitLeaf writes the leaf's separator, key (for objects), and value.
func (a *GoogleJSONAccumulator) emitLeaf(leaf any, arg internal.APIPartialArg, valueJSON string) string {
	var frag strings.Builder
	container := &a.pathStack[len(a.pathStack)-1]
	if container.childCount > 0 {
		frag.WriteByte(',')
	}
	container.childCount++
	if ks, ok := leaf.(string); ok {
		frag.WriteByte('"')
		frag.WriteString(escapeJSONString(ks))
		frag.WriteByte('"')
		frag.WriteByte(':')
	}
	if arg.StringValue != nil && arg.WillContinue {
		// Open the string without closing it; remember to close later.
		frag.WriteString(valueJSON[:len(valueJSON)-1]) // strip the closing quote
		a.stringOpen = true
	} else {
		frag.WriteString(valueJSON)
	}
	return frag.String()
}

// resolvePartialArgValue extracts the first non-null typed value from a
// partial arg and returns its Go value and JSON encoding. ok is false when
// the entry carries no value field (a terminator or placeholder).
func resolvePartialArgValue(arg internal.APIPartialArg) (value any, valueJSON string, ok bool) {
	switch {
	case arg.StringValue != nil:
		return *arg.StringValue, jsonStringEncode(*arg.StringValue), true
	case arg.NumberValue != nil:
		s := strconv.FormatFloat(*arg.NumberValue, 'f', -1, 64)
		return *arg.NumberValue, s, true
	case arg.BoolValue != nil:
		if *arg.BoolValue {
			return true, "true", true
		}
		return false, "false", true
	case arg.NullValue != nil:
		return nil, "null", true
	}
	return nil, "", false
}

func jsonStringEncode(s string) string {
	return `"` + escapeJSONString(s) + `"`
}

// Finalize emits any remaining closing characters. The returned string
// closes any open string and any open containers (or returns "{}" if nothing
// was emitted). After Finalize the accumulator must not be used again.
func (a *GoogleJSONAccumulator) Finalize() (string, error) {
	if a.closed {
		return "", nil
	}
	a.closed = true
	a.ensureAccumulated()
	if len(a.pathStack) == 0 {
		a.stringOpen = false
		return "{}", nil
	}
	var b strings.Builder
	b.WriteString(a.closeOpenString())
	b.WriteString(a.closeDownTo(0))
	return b.String(), nil
}

func escapeJSONString(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	return b.String()
}
