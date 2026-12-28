package anthropic

import (
	"net/url"
	"strconv"
	"strings"
	"unicode/utf8"
)

const maxOptionalProperties = 10

var (
	subschemaKeywords     = []string{"additionalProperties", "contains", "else", "if", "items", "not", "then"}
	subschemaListKeywords = []string{"allOf", "anyOf", "oneOf", "prefixItems"}
	subschemaMapKeywords  = []string{"dependentSchemas", "patternProperties", "properties"}
)

// supportsNativeStructuredOutputSchema reports whether Anthropic's native
// structured outputs (output_config.format) can represent a schema without
// rejecting it or losing data.
//
// Rejected: self-referencing schemas, and schemas with too many optional
// properties. Lossy: open objects (maps, free-form objects), which native
// structured outputs close with additionalProperties: false, so the model
// can only return {} for them.
func supportsNativeStructuredOutputSchema(schema any) bool {
	if hasCircularSchemaReference(schema) {
		return false
	}
	stats := getSchemaStats(schema, schema, make(map[string]schemaStats))
	return !stats.hasOpenObject && stats.optionalProperties <= maxOptionalProperties
}

type schemaStats struct {
	optionalProperties int
	hasOpenObject      bool
}

func getSchemaStats(node, root any, refStats map[string]schemaStats) schemaStats {
	var stats schemaStats
	record, ok := node.(map[string]any)
	if !ok {
		return stats
	}
	add := func(child any) {
		childStats := getSchemaStats(child, root, refStats)
		stats.optionalProperties = addOptionalProperties(stats.optionalProperties, childStats.optionalProperties)
		if childStats.hasOpenObject {
			stats.hasOpenObject = true
		}
	}
	if ref, ok := record["$ref"].(string); ok && strings.HasPrefix(ref, "#") {
		resolved, ok := refStats[ref]
		if !ok {
			resolved = getSchemaStats(resolveSchemaPointer(root, ref), root, refStats)
			refStats[ref] = resolved
		}
		stats.optionalProperties = addOptionalProperties(stats.optionalProperties, resolved.optionalProperties)
		if resolved.hasOpenObject {
			stats.hasOpenObject = true
		}
	}
	if isOpenObject(record) {
		stats.hasOpenObject = true
	}
	if properties, ok := record["properties"].(map[string]any); ok {
		required := make(map[string]bool)
		switch req := record["required"].(type) {
		case []any:
			for _, item := range req {
				if name, ok := item.(string); ok {
					required[name] = true
				}
			}
		case []string:
			for _, name := range req {
				required[name] = true
			}
		}
		for name := range properties {
			if !required[name] {
				stats.optionalProperties = addOptionalProperties(stats.optionalProperties, 1)
			}
		}
	}
	for _, keyword := range subschemaKeywords {
		value := record[keyword]
		if list, ok := asSlice(value); ok {
			for _, item := range list {
				add(item)
			}
		} else {
			add(value)
		}
	}
	for _, keyword := range subschemaListKeywords {
		if list, ok := asSlice(record[keyword]); ok {
			for _, item := range list {
				add(item)
			}
		}
	}
	for _, keyword := range subschemaMapKeywords {
		if subschemas, ok := record[keyword].(map[string]any); ok {
			for _, subschema := range subschemas {
				add(subschema)
			}
		}
	}
	return stats
}

func addOptionalProperties(a, b int) int {
	limit := maxOptionalProperties + 1
	if a >= limit || b >= limit || b > limit-a {
		return limit
	}
	return a + b
}

func isOpenObject(node map[string]any) bool {
	additionalProperties := node["additionalProperties"]
	if additionalProperties == true {
		return true
	}
	if _, ok := additionalProperties.(map[string]any); ok {
		return true
	}
	if patternProperties, ok := node["patternProperties"].(map[string]any); ok && len(patternProperties) > 0 {
		return true
	}
	props, hasProps := node["properties"].(map[string]any)
	hasNonNilProps := hasProps && props != nil
	if node["properties"] != nil && !hasProps {
		hasNonNilProps = true
	}
	return isObjectType(node["type"]) && !hasNonNilProps && additionalProperties != false
}

// hasCircularSchemaReference reports whether a JSON schema contains a cycle of
// local $refs, e.g. a tree node whose children reference the node itself.
func hasCircularSchemaReference(schema any) bool {
	visiting := make(map[string]bool)
	visited := make(map[string]bool)
	var visit func(pointer string) bool
	visit = func(pointer string) bool {
		if visiting[pointer] {
			return true
		}
		if visited[pointer] {
			return false
		}
		target := resolveSchemaPointer(schema, pointer)
		if target == nil {
			return false
		}
		visiting[pointer] = true
		isCircular := false
		for _, ref := range collectLocalRefs(target, nil) {
			if visit(ref) {
				isCircular = true
				break
			}
		}
		delete(visiting, pointer)
		visited[pointer] = true
		return isCircular
	}
	return visit("#")
}

func collectLocalRefs(node any, refs []string) []string {
	if list, ok := asSlice(node); ok {
		for _, item := range list {
			refs = collectLocalRefs(item, refs)
		}
		return refs
	}
	record, ok := node.(map[string]any)
	if !ok {
		return refs
	}
	for key, value := range record {
		if key == "$ref" {
			if ref, ok := value.(string); ok && strings.HasPrefix(ref, "#") {
				refs = append(refs, ref)
			}
		} else if isLocalRefMapKeyword(key) {
			if subschemas, ok := value.(map[string]any); ok {
				for _, subschema := range subschemas {
					refs = collectLocalRefs(subschema, refs)
				}
			} else {
				refs = collectLocalRefs(value, refs)
			}
		} else if key != "$defs" && key != "definitions" && !isLocalRefDataKeyword(key) {
			refs = collectLocalRefs(value, refs)
		}
	}
	return refs
}

func isLocalRefMapKeyword(key string) bool {
	switch key {
	case "dependentSchemas", "patternProperties", "properties":
		return true
	default:
		return false
	}
}

func isLocalRefDataKeyword(key string) bool {
	switch key {
	case "const", "default", "enum", "examples":
		return true
	default:
		return false
	}
}

// resolveSchemaPointer resolves a local JSON pointer against schema, returning
// nil when the pointer is invalid or does not match anything.
func resolveSchemaPointer(schema any, pointer string) any {
	if pointer == "#" {
		return schema
	}
	if !strings.HasPrefix(pointer, "#/") {
		return nil
	}
	decoded, err := url.PathUnescape(pointer[2:])
	if err != nil || !utf8.ValidString(decoded) {
		return nil
	}
	current := schema
	for rawSegment := range strings.SplitSeq(decoded, "/") {
		segment := strings.ReplaceAll(strings.ReplaceAll(rawSegment, "~1", "/"), "~0", "~")
		if list, ok := asSlice(current); ok {
			index, err := strconv.Atoi(segment)
			if err != nil || index < 0 || index >= len(list) {
				return nil
			}
			current = list[index]
			continue
		}
		if node, ok := current.(map[string]any); ok {
			value, ok := node[segment]
			if !ok {
				return nil
			}
			current = value
			continue
		}
		return nil
	}
	return current
}

func asSlice(value any) ([]any, bool) {
	switch s := value.(type) {
	case []any:
		return s, true
	case []map[string]any:
		out := make([]any, len(s))
		for i, item := range s {
			out[i] = item
		}
		return out, true
	default:
		return nil, false
	}
}
