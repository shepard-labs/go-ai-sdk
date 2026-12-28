package anthropic

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
)

func TestSanitizeSchema(t *testing.T) {
	schema := map[string]any{"$schema": "x", "type": "object", "properties": map[string]any{"x": map[string]any{"type": "string", "default": "bad", "examples": []any{"bad"}}, "nested": map[string]any{"type": "object"}}}
	sanitized := SanitizeSchema(schema).(map[string]any)
	if _, ok := sanitized["$schema"]; ok {
		t.Fatalf("schema = %#v", sanitized)
	}
	if sanitized["additionalProperties"] != false {
		t.Fatalf("schema = %#v", sanitized)
	}
	property := sanitized["properties"].(map[string]any)["x"].(map[string]any)
	if _, ok := property["default"]; ok {
		t.Fatalf("property = %#v", property)
	}
	nested := sanitized["properties"].(map[string]any)["nested"].(map[string]any)
	if nested["additionalProperties"] != false {
		t.Fatalf("nested = %#v", nested)
	}
}

func TestSanitizeSchemaPreservesDefsWithRef(t *testing.T) {
	schema := map[string]any{
		"$ref":        "#/$defs/item",
		"description": "sibling dropped by $ref short-circuit",
		"$defs": map[string]any{
			"item": map[string]any{
				"type":     "object",
				"$schema":  "https://json-schema.org/draft/2020-12/schema",
				"default":  "drop",
				"examples": []any{"drop"},
				"properties": map[string]any{
					"name": map[string]any{"type": "string", "default": "drop"},
				},
			},
			"default": map[string]any{"type": "boolean"},
			"empty":   true,
		},
		"definitions": map[string]any{
			"legacy": map[string]any{"type": "string", "default": "drop"},
		},
	}
	sanitized := SanitizeSchema(schema).(map[string]any)
	if sanitized["$ref"] != "#/$defs/item" {
		t.Fatalf("schema = %#v", sanitized)
	}
	if _, ok := sanitized["description"]; ok {
		t.Fatalf("schema = %#v", sanitized)
	}
	defs := sanitized["$defs"].(map[string]any)
	item := defs["item"].(map[string]any)
	if _, ok := item["$schema"]; ok {
		t.Fatalf("item = %#v", item)
	}
	if _, ok := item["default"]; ok {
		t.Fatalf("item = %#v", item)
	}
	if _, ok := item["examples"]; ok {
		t.Fatalf("item = %#v", item)
	}
	if item["additionalProperties"] != false {
		t.Fatalf("item = %#v", item)
	}
	name := item["properties"].(map[string]any)["name"].(map[string]any)
	if _, ok := name["default"]; ok {
		t.Fatalf("name = %#v", name)
	}
	if _, ok := defs["default"]; !ok {
		t.Fatalf("definition named default was dropped: %#v", defs)
	}
	if defs["empty"] != true {
		t.Fatalf("boolean definition changed: %#v", defs["empty"])
	}
	legacy := sanitized["definitions"].(map[string]any)["legacy"].(map[string]any)
	if legacy["type"] != "string" {
		t.Fatalf("legacy = %#v", legacy)
	}
	if _, ok := legacy["default"]; ok {
		t.Fatalf("legacy = %#v", legacy)
	}
}

func TestSanitizeSchemaPreservesDefinitions(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"definitions": map[string]any{
			"address": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"street": map[string]any{"type": "string", "default": "drop", "examples": []any{"drop"}},
				},
			},
		},
		"$defs": map[string]any{
			"id": map[string]any{"type": "string", "deprecated": true},
		},
	}
	sanitized := SanitizeSchema(schema).(map[string]any)
	if sanitized["additionalProperties"] != false {
		t.Fatalf("schema = %#v", sanitized)
	}
	address := sanitized["definitions"].(map[string]any)["address"].(map[string]any)
	if address["additionalProperties"] != false {
		t.Fatalf("address = %#v", address)
	}
	street := address["properties"].(map[string]any)["street"].(map[string]any)
	if _, ok := street["default"]; ok {
		t.Fatalf("street = %#v", street)
	}
	id := sanitized["$defs"].(map[string]any)["id"].(map[string]any)
	if _, ok := id["deprecated"]; ok {
		t.Fatalf("id = %#v", id)
	}
}

func TestSanitizeSchemaPreservesNestedDefs(t *testing.T) {
	schema := map[string]any{
		"$defs": map[string]any{
			"node": map[string]any{
				"type": "object",
				"$defs": map[string]any{
					"leaf": map[string]any{"type": "string", "default": "drop"},
				},
				"properties": map[string]any{
					"child": map[string]any{
						"$ref": "#/$defs/leaf",
						"$defs": map[string]any{
							"leaf": map[string]any{"type": "integer", "examples": []any{1}},
						},
					},
				},
			},
		},
	}
	sanitized := SanitizeSchema(schema).(map[string]any)
	node := sanitized["$defs"].(map[string]any)["node"].(map[string]any)
	leaf := node["$defs"].(map[string]any)["leaf"].(map[string]any)
	if leaf["type"] != "string" {
		t.Fatalf("leaf = %#v", leaf)
	}
	if _, ok := leaf["default"]; ok {
		t.Fatalf("leaf = %#v", leaf)
	}
	child := node["properties"].(map[string]any)["child"].(map[string]any)
	if child["$ref"] != "#/$defs/leaf" {
		t.Fatalf("child = %#v", child)
	}
	nestedLeaf := child["$defs"].(map[string]any)["leaf"].(map[string]any)
	if nestedLeaf["type"] != "integer" {
		t.Fatalf("nestedLeaf = %#v", nestedLeaf)
	}
	if _, ok := nestedLeaf["examples"]; ok {
		t.Fatalf("nestedLeaf = %#v", nestedLeaf)
	}
}

func TestSanitizeSchemaRenamesOneOfToAnyOf(t *testing.T) {
	schema := map[string]any{
		"oneOf": []any{
			map[string]any{"type": "string", "default": "drop"},
			map[string]any{"$ref": "#/$defs/x"},
		},
	}
	sanitized := SanitizeSchema(schema).(map[string]any)
	if _, ok := sanitized["oneOf"]; ok {
		t.Fatalf("schema = %#v", sanitized)
	}
	anyOf := sanitized["anyOf"].([]any)
	if anyOf[0].(map[string]any)["type"] != "string" {
		t.Fatalf("anyOf = %#v", anyOf)
	}
	if _, ok := anyOf[0].(map[string]any)["default"]; ok {
		t.Fatalf("anyOf = %#v", anyOf)
	}
	if anyOf[1].(map[string]any)["$ref"] != "#/$defs/x" {
		t.Fatalf("anyOf = %#v", anyOf)
	}
}

func TestSanitizeSchemaPreservesSpecialPropertyNames(t *testing.T) {
	propertyNames := []string{
		"$ref", "default", "examples", "oneOf", "$defs", "definitions",
		"deprecated", "readOnly", "writeOnly", "$schema", "$id",
		"unevaluatedProperties", "patternProperties", "additionalProperties", "type",
	}
	inputProps := make(map[string]any, len(propertyNames))
	for _, name := range propertyNames {
		inputProps[name] = map[string]any{
			"type":     "object",
			"default":  "strip",
			"examples": []any{"strip"},
			"oneOf": []any{
				map[string]any{"type": "string", "default": "strip"},
			},
		}
	}
	// A $ref-valued subschema under a property literally named "$ref".
	inputProps["$ref"] = map[string]any{
		"$ref":        "#/$defs/real",
		"description": "sibling dropped only inside this subschema",
	}

	schema := map[string]any{
		"type":       "object",
		"properties": inputProps,
		"dependentSchemas": map[string]any{
			"default": map[string]any{
				"type":       "object",
				"properties": map[string]any{"a": map[string]any{"type": "string", "default": "strip"}},
			},
			"$ref":  map[string]any{"type": "string", "examples": []any{"strip"}},
			"oneOf": map[string]any{"type": "integer"},
		},
	}

	sanitized := SanitizeSchema(schema).(map[string]any)
	if sanitized["additionalProperties"] != false {
		t.Fatalf("root additionalProperties = %#v, want false", sanitized["additionalProperties"])
	}

	gotProps, ok := sanitized["properties"].(map[string]any)
	if !ok {
		t.Fatalf("properties type = %T, want map[string]any", sanitized["properties"])
	}
	if len(gotProps) != len(inputProps) {
		t.Fatalf("properties count = %d, want %d: %#v", len(gotProps), len(inputProps), gotProps)
	}
	for _, name := range propertyNames {
		raw, exists := gotProps[name]
		if !exists {
			t.Fatalf("property %q was dropped: %#v", name, gotProps)
		}
		sub, ok := raw.(map[string]any)
		if !ok {
			t.Fatalf("property %q is %T, want map[string]any", name, raw)
		}
		if _, ok := sub["default"]; ok {
			t.Fatalf("property %q subschema default not stripped: %#v", name, sub)
		}
		if _, ok := sub["examples"]; ok {
			t.Fatalf("property %q subschema examples not stripped: %#v", name, sub)
		}
	}

	// The property named "oneOf" must not be renamed to "anyOf" at the properties level.
	if _, ok := gotProps["anyOf"]; ok {
		t.Fatalf("property oneOf was renamed to anyOf: %#v", gotProps)
	}
	refProp := gotProps["$ref"].(map[string]any)
	if refProp["$ref"] != "#/$defs/real" {
		t.Fatalf("$ref property subschema = %#v", refProp)
	}
	if _, ok := refProp["description"]; ok {
		t.Fatalf("$ref property subschema siblings should be dropped inside subschema: %#v", refProp)
	}
	// Other subschemas are still sanitized as schemas (oneOf -> anyOf, closed objects).
	defaultProp := gotProps["default"].(map[string]any)
	if defaultProp["additionalProperties"] != false {
		t.Fatalf("default property subschema not closed: %#v", defaultProp)
	}
	if _, ok := defaultProp["oneOf"]; ok {
		t.Fatalf("default property subschema oneOf not renamed: %#v", defaultProp)
	}
	if anyOf, ok := defaultProp["anyOf"].([]any); !ok || len(anyOf) != 1 {
		t.Fatalf("default property subschema anyOf = %#v", defaultProp["anyOf"])
	}

	gotDeps := sanitized["dependentSchemas"].(map[string]any)
	if len(gotDeps) != 3 {
		t.Fatalf("dependentSchemas keys lost: %#v", gotDeps)
	}
	depDefault := gotDeps["default"].(map[string]any)
	if depDefault["additionalProperties"] != false {
		t.Fatalf("dependentSchemas.default not sanitized as subschema: %#v", depDefault)
	}
	depA := depDefault["properties"].(map[string]any)["a"].(map[string]any)
	if _, ok := depA["default"]; ok {
		t.Fatalf("dependentSchemas.default.properties.a default not stripped: %#v", depA)
	}
	if _, ok := gotDeps["$ref"].(map[string]any)["examples"]; ok {
		t.Fatalf("dependentSchemas.$ref examples not stripped: %#v", gotDeps["$ref"])
	}
	if gotDeps["oneOf"].(map[string]any)["type"] != "integer" {
		t.Fatalf("dependentSchemas.oneOf key or subschema changed: %#v", gotDeps)
	}

	// Original input was not mutated.
	origRef := inputProps["default"].(map[string]any)
	if origRef["default"] != "strip" {
		t.Fatalf("input schema mutated: %#v", origRef)
	}
}

func TestSanitizeSchemaRefShortCircuitRequiresNonEmptyString(t *testing.T) {
	tests := []struct {
		name        string
		schema      map[string]any
		wantShort   bool
		wantRefVal  any
		wantRefKeep bool
	}{
		{
			name:        "empty string ref does not short-circuit",
			schema:      map[string]any{"$ref": "", "description": "keep", "type": "object"},
			wantShort:   false,
			wantRefVal:  "",
			wantRefKeep: true,
		},
		{
			name:        "nil ref does not short-circuit",
			schema:      map[string]any{"$ref": nil, "description": "keep"},
			wantShort:   false,
			wantRefVal:  nil,
			wantRefKeep: true,
		},
		{
			name:        "non-string number ref does not short-circuit",
			schema:      map[string]any{"$ref": 42, "description": "keep"},
			wantShort:   false,
			wantRefVal:  42,
			wantRefKeep: true,
		},
		{
			name:        "non-string bool ref does not short-circuit",
			schema:      map[string]any{"$ref": true, "description": "keep"},
			wantShort:   false,
			wantRefVal:  true,
			wantRefKeep: true,
		},
		{
			name:        "non-empty string ref short-circuits",
			schema:      map[string]any{"$ref": "#/$defs/x", "description": "drop", "$defs": map[string]any{"x": map[string]any{"type": "string"}}},
			wantShort:   true,
			wantRefVal:  "#/$defs/x",
			wantRefKeep: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := SanitizeSchema(tc.schema).(map[string]any)
			if tc.wantRefKeep && !reflect.DeepEqual(got["$ref"], tc.wantRefVal) {
				t.Fatalf("$ref = %#v, want %#v", got["$ref"], tc.wantRefVal)
			}
			desc, hasDesc := got["description"]
			if tc.wantShort {
				if hasDesc {
					t.Fatalf("expected description sibling dropped, got %#v", desc)
				}
				if _, ok := got["$defs"].(map[string]any)["x"]; !ok {
					t.Fatalf("expected $defs preserved alongside $ref: %#v", got)
				}
			} else {
				if !hasDesc || desc != "keep" {
					t.Fatalf("expected description sibling preserved, got %#v (schema=%#v)", got["description"], got)
				}
			}
		})
	}
}

func TestSanitizeSchemaPreservesConstAndEnumVerbatim(t *testing.T) {
	constValue := map[string]any{
		"$ref":  "#",
		"type":  "object",
		"oneOf": []any{map[string]any{"type": "string", "default": "keep-default"}},
		"properties": map[string]any{
			"default": map[string]any{"type": "number", "examples": []any{"keep"}},
		},
	}
	enumValue := []any{
		map[string]any{"$ref": "#", "type": "object", "default": "keep-default"},
		map[string]any{"oneOf": []any{1, 2}, "enum": []any{"nested"}},
		"plain",
		42,
	}
	// Snapshot input via JSON to detect any mutation of nested literals.
	constBefore, err := json.Marshal(constValue)
	if err != nil {
		t.Fatal(err)
	}
	enumBefore, err := json.Marshal(enumValue)
	if err != nil {
		t.Fatal(err)
	}

	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"c": map[string]any{"type": "object", "const": constValue, "default": "strip-me"},
			"e": map[string]any{"type": "string", "enum": enumValue},
		},
		"const": constValue,
		"enum":  enumValue,
	}
	sanitized := SanitizeSchema(schema).(map[string]any)

	gotConstAfter, _ := json.Marshal(constValue)
	gotEnumAfter, _ := json.Marshal(enumValue)
	if !bytes.Equal(constBefore, gotConstAfter) || !bytes.Equal(enumBefore, gotEnumAfter) {
		t.Fatalf("input const/enum mutated: const=%s enum=%s", gotConstAfter, gotEnumAfter)
	}

	topConst, ok := sanitized["const"].(map[string]any)
	if !ok || !reflect.DeepEqual(topConst, constValue) {
		t.Fatalf("top-level const rewritten: %#v", sanitized["const"])
	}
	if _, ok := topConst["additionalProperties"]; ok {
		t.Fatalf("additionalProperties added inside const literal: %#v", topConst)
	}
	innerConstDefault := topConst["properties"].(map[string]any)["default"].(map[string]any)
	if !reflect.DeepEqual(innerConstDefault, map[string]any{"type": "number", "examples": []any{"keep"}}) {
		t.Fatalf("const nested literal filtered: %#v", innerConstDefault)
	}
	topEnum, ok := sanitized["enum"].([]any)
	if !ok || !reflect.DeepEqual(topEnum, enumValue) {
		t.Fatalf("top-level enum rewritten: %#v", sanitized["enum"])
	}
	enumFirst := topEnum[0].(map[string]any)
	if enumFirst["$ref"] != "#" || enumFirst["default"] != "keep-default" {
		t.Fatalf("enum map literal rewritten: %#v", enumFirst)
	}
	if _, ok := enumFirst["additionalProperties"]; ok {
		t.Fatalf("enum map literal treated as schema: %#v", enumFirst)
	}
	enumSecond := topEnum[1].(map[string]any)
	if _, ok := enumSecond["oneOf"]; !ok {
		t.Fatalf("enum literal oneOf renamed to anyOf: %#v", enumSecond)
	}

	props := sanitized["properties"].(map[string]any)
	if props["c"].(map[string]any)["const"] == nil || !reflect.DeepEqual(props["c"].(map[string]any)["const"], constValue) {
		t.Fatalf("property const rewritten: %#v", props["c"])
	}
	if _, ok := props["c"].(map[string]any)["default"]; ok {
		t.Fatalf("schema default keyword not stripped alongside const: %#v", props["c"])
	}
	if !reflect.DeepEqual(props["e"].(map[string]any)["enum"], enumValue) {
		t.Fatalf("property enum rewritten: %#v", props["e"])
	}

	// Explicit nil const is preserved as a key.
	nilConst := SanitizeSchema(map[string]any{"const": nil}).(map[string]any)
	if v, exists := nilConst["const"]; !exists || v != nil {
		t.Fatalf("nil const not preserved: %#v", nilConst)
	}
}

func TestSanitizeSchemaForcesAdditionalPropertiesFalse(t *testing.T) {
	tests := []struct {
		name       string
		schema     map[string]any
		wantAP     any
		wantAPHere bool
	}{
		{
			name:       "object additionalProperties true overwritten",
			schema:     map[string]any{"type": "object", "additionalProperties": true},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "object additionalProperties schema overwritten",
			schema:     map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "object additionalProperties false stays false",
			schema:     map[string]any{"type": "object", "additionalProperties": false},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "property-only schema without type closed",
			schema:     map[string]any{"properties": map[string]any{"x": map[string]any{"type": "string"}}},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "object null union []any with additionalProperties true",
			schema:     map[string]any{"type": []any{"object", "null"}, "additionalProperties": true},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "object null union []string with additionalProperties schema",
			schema:     map[string]any{"type": []string{"object", "null"}, "additionalProperties": map[string]any{"type": "string"}},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "mixed union containing object closed",
			schema:     map[string]any{"type": []any{"string", "object"}},
			wantAP:     false,
			wantAPHere: true,
		},
		{
			name:       "non-object union without properties untouched",
			schema:     map[string]any{"type": []any{"string", "null"}},
			wantAPHere: false,
		},
		{
			name:       "non-object type with additionalProperties true preserved",
			schema:     map[string]any{"type": "string", "additionalProperties": true},
			wantAP:     true,
			wantAPHere: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := SanitizeSchema(tc.schema).(map[string]any)
			ap, ok := got["additionalProperties"]
			if ok != tc.wantAPHere {
				t.Fatalf("additionalProperties presence = %v (%#v), want %v: %#v", ok, ap, tc.wantAPHere, got)
			}
			if tc.wantAPHere && !reflect.DeepEqual(ap, tc.wantAP) {
				t.Fatalf("additionalProperties = %#v, want %#v", ap, tc.wantAP)
			}
		})
	}

	// Nested schemas in anyOf and items also force additionalProperties: false.
	nested := SanitizeSchema(map[string]any{
		"anyOf": []any{
			map[string]any{"properties": map[string]any{"a": map[string]any{"type": "string"}}, "additionalProperties": true},
		},
		"items": map[string]any{"type": []string{"object", "null"}, "additionalProperties": map[string]any{"type": "string"}},
	}).(map[string]any)
	nestedAnyOf := nested["anyOf"].([]any)[0].(map[string]any)
	if nestedAnyOf["additionalProperties"] != false {
		t.Fatalf("nested anyOf object not closed: %#v", nestedAnyOf)
	}
	nestedItems := nested["items"].(map[string]any)
	if nestedItems["additionalProperties"] != false {
		t.Fatalf("nested items object union not closed: %#v", nestedItems)
	}
}

func TestSanitizeSchemaDepthLimitProducesNoNullValues(t *testing.T) {
	// Deep properties nesting (maps) plus $defs and slice branches.
	leaf := map[string]any{"type": "object"}
	propsChain := leaf
	for i := 0; i < 200; i++ {
		propsChain = map[string]any{
			"type":       "object",
			"properties": map[string]any{"child": propsChain},
		}
	}
	defsChain := leaf
	for i := 0; i < 150; i++ {
		defsChain = map[string]any{
			"$defs": map[string]any{"next": defsChain},
		}
	}
	sliceChain := leaf
	for i := 0; i < 150; i++ {
		sliceChain = map[string]any{
			"anyOf": []map[string]any{sliceChain},
			"oneOf": []map[string]any{sliceChain},
		}
	}
	root := map[string]any{
		"type":       "object",
		"properties": map[string]any{"deep": propsChain, "defs": defsChain, "slices": sliceChain},
	}

	sanitized := SanitizeSchema(root)
	data, err := json.Marshal(sanitized)
	if err != nil {
		t.Fatalf("marshal sanitized schema: %v", err)
	}
	if bytes.Contains(data, []byte("null")) {
		t.Fatalf("sanitized schema contains null values at depth cutoff")
	}

	var walk func(v any)
	walk = func(v any) {
		switch node := v.(type) {
		case map[string]any:
			for k, child := range node {
				if child == nil {
					t.Fatalf("nil value under keyword %q: %#v", k, node)
				}
				if k == "type" && child != "object" {
					t.Fatalf("corrupted type value: %#v", child)
				}
				walk(child)
			}
		case []any:
			for _, item := range node {
				if item == nil {
					t.Fatalf("nil slice element in %T", v)
				}
				walk(item)
			}
		}
	}
	walk(sanitized)
}

func TestSanitizeSchemaTypedMapSlices(t *testing.T) {
	schema := map[string]any{
		"anyOf": []map[string]any{
			{"type": "object", "default": "drop", "properties": map[string]any{"a": map[string]any{"type": "string"}}},
			{"oneOf": []map[string]any{{"type": "string", "examples": []any{"drop"}}}},
		},
		"allOf": []map[string]any{
			{"type": "object", "additionalProperties": true},
		},
		"items": []map[string]any{
			{"type": "object"},
		},
	}
	sanitized := SanitizeSchema(schema).(map[string]any)

	anyOf, ok := sanitized["anyOf"].([]any)
	if !ok || len(anyOf) != 2 {
		t.Fatalf("anyOf = %#v (%T), want []any of len 2", sanitized["anyOf"], sanitized["anyOf"])
	}
	first := anyOf[0].(map[string]any)
	if first["additionalProperties"] != false {
		t.Fatalf("typed anyOf[0] not closed: %#v", first)
	}
	if _, ok := first["default"]; ok {
		t.Fatalf("typed anyOf[0] default not stripped: %#v", first)
	}
	second := anyOf[1].(map[string]any)
	innerAnyOf := second["anyOf"].([]any)
	if len(innerAnyOf) != 1 || innerAnyOf[0].(map[string]any)["type"] != "string" {
		t.Fatalf("nested typed oneOf not converted: %#v", second)
	}
	if _, ok := innerAnyOf[0].(map[string]any)["examples"]; ok {
		t.Fatalf("typed oneOf inner examples not stripped: %#v", second)
	}

	allOf := sanitized["allOf"].([]any)
	if allOf[0].(map[string]any)["additionalProperties"] != false {
		t.Fatalf("typed allOf[0] additionalProperties not forced false: %#v", allOf[0])
	}
	items := sanitized["items"].([]any)
	if items[0].(map[string]any)["additionalProperties"] != false {
		t.Fatalf("typed items[0] not closed: %#v", items[0])
	}

	oneOfOnly := SanitizeSchema(map[string]any{
		"oneOf": []map[string]any{{"type": "object"}},
	}).(map[string]any)
	if _, ok := oneOfOnly["oneOf"]; ok {
		t.Fatalf("oneOf key not removed: %#v", oneOfOnly)
	}
	renamed := oneOfOnly["anyOf"].([]any)
	if renamed[0].(map[string]any)["additionalProperties"] != false {
		t.Fatalf("typed oneOf->anyOf not sanitized: %#v", renamed[0])
	}
}
