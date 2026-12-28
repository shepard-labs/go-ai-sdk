package openai

import (
	"encoding/json"
	"reflect"
	"strings"
)

// normalizeOpenAIJSONSchema rewrites a JSON Schema for OpenAI structured
// outputs, porting upstream normalize-openai-json-schema.ts:
//
//   - Removes the `propertyNames` keyword (OpenAI does not support it;
//     property-name constraints can be left to client-side validation).
//     Non-null propertyNames emit a compatibility warning; an explicit null
//     is removed without a warning (matching upstream `propertyNames != null`).
//     Boolean propertyNames or propertyNames schemas with a non-string `type`
//     return UnsupportedFunctionalityError, matching upstream.
//   - Removes `pattern` values containing regex lookaround, which OpenAI
//     rejects, with a compatibility warning.
//   - Rewrites singleton `allOf: [{$ref: ...}]` wrappers: non-root schemas
//     become a direct `$ref` (siblings preserved); a root singleton local
//     reference (#/definitions/... or #/$defs/...) is expanded by merging
//     the referenced schema under the root's own siblings, because OpenAI
//     requires an object at the root.
//
// Cyclic schema maps return InvalidPromptError instead of recursing forever.
// The input is not mutated. Non-object schemas are returned unchanged.
func normalizeOpenAIJSONSchema(schema any) (any, []Warning, error) {
	root, ok := schemaAsStringMap(schema)
	if !ok {
		return schema, nil, nil
	}
	n := &schemaNormalizer{visiting: make(map[uintptr]bool)}
	normalized, err := n.normalizeSchema(root, true)
	if err != nil {
		return nil, nil, err
	}
	var warnings []Warning
	if n.removedPropertyNames {
		warnings = append(warnings, Warning{
			Type:    "compatibility",
			Feature: "JSON Schema propertyNames",
			Details: "OpenAI does not support JSON Schema propertyNames. It was removed before sending the schema, so OpenAI will not enforce property-name constraints.",
		})
	}
	if n.removedLookaroundPattern {
		warnings = append(warnings, Warning{
			Type:    "compatibility",
			Feature: "JSON Schema pattern with regex lookaround",
			Details: "OpenAI does not support regex lookaround in JSON Schema patterns. The pattern was removed before sending the schema, so OpenAI will not enforce that constraint.",
		})
	}
	return normalized, warnings, nil
}

type schemaNormalizer struct {
	removedPropertyNames     bool
	removedLookaroundPattern bool
	visiting                 map[uintptr]bool
}

func (n *schemaNormalizer) normalizeSchema(schema map[string]any, isRoot bool) (map[string]any, error) {
	ptr := reflect.ValueOf(schema).Pointer()
	if ptr != 0 {
		if n.visiting[ptr] {
			return nil, InvalidPromptError{Message: "cyclic JSON schema"}
		}
		n.visiting[ptr] = true
		defer delete(n.visiting, ptr)
	}

	// Upstream checks `propertyNames != null`: an explicit JSON null is still
	// deleted from the output schema but does not trigger the warning.
	// String schemas (including omitted `type`) warn and are stripped; boolean
	// schemas and schemas whose `type` is present and non-string error upstream.
	if v, present := schema["propertyNames"]; present && v != nil {
		if _, isBool := v.(bool); isBool {
			return nil, UnsupportedFunctionalityError{Functionality: "propertyNames JSON Schema keyword with non-string type"}
		}
		if pn, isMap := schemaAsStringMap(v); isMap {
			if t, hasType := pn["type"]; hasType && t != nil {
				if ts, ok := t.(string); !ok || ts != "string" {
					return nil, UnsupportedFunctionalityError{Functionality: "propertyNames JSON Schema keyword with non-string type"}
				}
			}
		}
		n.removedPropertyNames = true
	}

	normalized := make(map[string]any, len(schema))
	for k, v := range schema {
		if k == "propertyNames" {
			continue
		}
		normalized[k] = v
	}

	if pattern, ok := normalized["pattern"].(string); ok && containsRegexLookaround(pattern) {
		delete(normalized, "pattern")
		n.removedLookaroundPattern = true
	}

	for _, kw := range []string{"properties", "patternProperties", "definitions", "$defs"} {
		if v, ok := normalized[kw]; ok {
			out, err := n.normalizeSchemaRecord(v)
			if err != nil {
				return nil, err
			}
			normalized[kw] = out
		}
	}
	for _, kw := range []string{"additionalProperties", "additionalItems", "contains", "not", "if", "then", "else"} {
		if v, ok := normalized[kw]; ok {
			out, err := n.normalizeDefinition(v)
			if err != nil {
				return nil, err
			}
			normalized[kw] = out
		}
	}
	if v, ok := normalized["items"]; ok {
		if arr, isArr := schemaAsAnySlice(v); isArr {
			out, err := n.normalizeDefinitionSlice(arr)
			if err != nil {
				return nil, err
			}
			normalized["items"] = out
		} else {
			out, err := n.normalizeDefinition(v)
			if err != nil {
				return nil, err
			}
			normalized["items"] = out
		}
	}
	for _, kw := range []string{"allOf", "anyOf", "oneOf"} {
		if v, ok := normalized[kw]; ok {
			if arr, isArr := schemaAsAnySlice(v); isArr {
				out, err := n.normalizeDefinitionSlice(arr)
				if err != nil {
					return nil, err
				}
				normalized[kw] = out
			}
		}
	}
	if v, ok := normalized["dependencies"]; ok {
		if deps, isMap := schemaAsStringMap(v); isMap {
			out := make(map[string]any, len(deps))
			for k, dep := range deps {
				if _, isArr := schemaAsAnySlice(dep); isArr {
					out[k] = dep
				} else {
					norm, err := n.normalizeDefinition(dep)
					if err != nil {
						return nil, err
					}
					out[k] = norm
				}
			}
			normalized["dependencies"] = out
		}
	}

	reference, isSingleton := singletonAllOfReference(normalized)
	if !isSingleton {
		return normalized, nil
	}

	withoutAllOf := make(map[string]any, len(normalized)-1)
	for k, v := range normalized {
		if k == "allOf" {
			continue
		}
		withoutAllOf[k] = v
	}

	if !isRoot {
		withoutAllOf["$ref"] = reference
		return withoutAllOf, nil
	}

	referenced, found := localReferenceSchema(reference, normalized)
	if !found {
		return normalized, nil
	}
	merged := make(map[string]any, len(referenced)+len(withoutAllOf))
	for k, v := range referenced {
		merged[k] = v
	}
	for k, v := range withoutAllOf {
		merged[k] = v
	}
	return merged, nil
}

func (n *schemaNormalizer) normalizeSchemaRecord(v any) (any, error) {
	record, ok := schemaAsStringMap(v)
	if !ok {
		return v, nil
	}
	out := make(map[string]any, len(record))
	for k, def := range record {
		norm, err := n.normalizeDefinition(def)
		if err != nil {
			return nil, err
		}
		out[k] = norm
	}
	return out, nil
}

func (n *schemaNormalizer) normalizeDefinitionSlice(arr []any) ([]any, error) {
	out := make([]any, len(arr))
	for i, item := range arr {
		norm, err := n.normalizeDefinition(item)
		if err != nil {
			return nil, err
		}
		out[i] = norm
	}
	return out, nil
}

func (n *schemaNormalizer) normalizeDefinition(def any) (any, error) {
	if _, isBool := def.(bool); isBool {
		return def, nil
	}
	if m, ok := schemaAsStringMap(def); ok {
		return n.normalizeSchema(m, false)
	}
	return def, nil
}

// singletonAllOfReference returns the $ref when schema.allOf is exactly one
// object whose only key is a string $ref.
func singletonAllOfReference(schema map[string]any) (string, bool) {
	arr, ok := schemaAsAnySlice(schema["allOf"])
	if !ok || len(arr) != 1 {
		return "", false
	}
	only, ok := schemaAsStringMap(arr[0])
	if !ok || len(only) != 1 {
		return "", false
	}
	ref, ok := only["$ref"].(string)
	return ref, ok
}

// localReferenceSchema resolves "#/definitions/<name>" / "#/$defs/<name>"
// (with ~1 -> / and ~0 -> ~ unescaping) against the normalized root schema.
func localReferenceSchema(reference string, schema map[string]any) (map[string]any, bool) {
	var keyword, encodedName string
	switch {
	case strings.HasPrefix(reference, "#/definitions/"):
		keyword, encodedName = "definitions", strings.TrimPrefix(reference, "#/definitions/")
	case strings.HasPrefix(reference, "#/$defs/"):
		keyword, encodedName = "$defs", strings.TrimPrefix(reference, "#/$defs/")
	default:
		return nil, false
	}
	if encodedName == "" {
		return nil, false
	}
	name := strings.ReplaceAll(encodedName, "~1", "/")
	name = strings.ReplaceAll(name, "~0", "~")
	defs, ok := schemaAsStringMap(schema[keyword])
	if !ok {
		return nil, false
	}
	def, ok := schemaAsStringMap(defs[name])
	return def, ok
}

// containsRegexLookaround reports whether pattern uses (?= (?! (?<= or (?<!
// outside a character class and unescaped — a faithful port of upstream.
func containsRegexLookaround(pattern string) bool {
	escaped := false
	inCharacterClass := false
	for i := 0; i < len(pattern); i++ {
		c := pattern[i]
		if escaped {
			escaped = false
			continue
		}
		if c == '\\' {
			escaped = true
			continue
		}
		if c == '[' {
			inCharacterClass = true
			continue
		}
		if c == ']' {
			inCharacterClass = false
			continue
		}
		if !inCharacterClass && c == '(' && i+1 < len(pattern) && pattern[i+1] == '?' {
			if i+2 >= len(pattern) {
				continue
			}
			prefix := pattern[i+2]
			if prefix == '=' || prefix == '!' {
				return true
			}
			if prefix == '<' && i+3 < len(pattern) && (pattern[i+3] == '=' || pattern[i+3] == '!') {
				return true
			}
		}
	}
	return false
}

// schemaAsStringMap coerces v to map[string]any. Typed maps other than
// map[string]any (e.g. map[string]string values inside a []map[string]any
// allOf) are converted through a JSON round-trip.
func schemaAsStringMap(v any) (map[string]any, bool) {
	if v == nil {
		return nil, false
	}
	if m, ok := v.(map[string]any); ok {
		return m, true
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return nil, false
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return nil, false
	}
	return m, true
}

func schemaAsAnySlice(v any) ([]any, bool) {
	if v == nil {
		return nil, false
	}
	if arr, ok := v.([]any); ok {
		return arr, true
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return nil, false
	}
	var arr []any
	if err := json.Unmarshal(raw, &arr); err != nil || arr == nil {
		return nil, false
	}
	return arr, true
}
