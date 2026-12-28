package anthropic

import "slices"

func SanitizeSchema(schema any) any {
	return sanitizeSchemaValue(schema, 0)
}

func sanitizeSchemaValue(value any, depth int) any {
	if depth >= 128 {
		switch value.(type) {
		case map[string]any:
			return map[string]any{}
		case []any, []map[string]any:
			return []any{}
		default:
			return value
		}
	}
	switch v := value.(type) {
	case map[string]any:
		if ref, ok := v["$ref"].(string); ok && ref != "" {
			out := map[string]any{"$ref": ref}
			sanitizeSchemaDefinitions(out, v, depth)
			return out
		}
		out := make(map[string]any, len(v))
		for key, child := range v {
			if unsupportedSchemaKeyword(key) || key == "definitions" || key == "$defs" || key == "oneOf" || key == "properties" || key == "dependentSchemas" {
				continue
			}
			if key == "const" || key == "enum" {
				out[key] = child
				continue
			}
			out[key] = sanitizeSchemaValue(child, depth+1)
		}
		if anyOf, ok := v["anyOf"]; !ok || anyOf == nil {
			if oneOf, ok := v["oneOf"]; ok && oneOf != nil {
				out["anyOf"] = sanitizeSchemaValue(oneOf, depth+1)
			}
		}
		for _, key := range []string{"properties", "dependentSchemas"} {
			if subschemas, ok := v[key].(map[string]any); ok {
				out[key] = sanitizeSubschemaMap(subschemas, depth+1)
			}
		}
		sanitizeSchemaDefinitions(out, v, depth)
		if isObjectType(out["type"]) || out["properties"] != nil {
			out["additionalProperties"] = false
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, child := range v {
			out[i] = sanitizeSchemaValue(child, depth+1)
		}
		return out
	case []map[string]any:
		out := make([]any, len(v))
		for i, child := range v {
			out[i] = sanitizeSchemaValue(child, depth+1)
		}
		return out
	default:
		return value
	}
}

func sanitizeSchemaDefinitions(out, schema map[string]any, depth int) {
	for _, key := range []string{"definitions", "$defs"} {
		if defs, ok := schema[key].(map[string]any); ok {
			out[key] = sanitizeSubschemaMap(defs, depth+1)
		}
	}
}

func sanitizeSubschemaMap(subschemas map[string]any, depth int) map[string]any {
	sanitized := make(map[string]any, len(subschemas))
	for name, subschema := range subschemas {
		sanitized[name] = sanitizeSchemaValue(subschema, depth)
	}
	return sanitized
}

func isObjectType(value any) bool {
	switch t := value.(type) {
	case string:
		return t == "object"
	case []any:
		for _, item := range t {
			if s, ok := item.(string); ok && s == "object" {
				return true
			}
		}
	case []string:
		return slices.Contains(t, "object")
	}
	return false
}

func unsupportedSchemaKeyword(key string) bool {
	switch key {
	case "$schema", "$id", "examples", "default", "readOnly", "writeOnly", "deprecated", "unevaluatedProperties", "patternProperties":
		return true
	default:
		return false
	}
}
