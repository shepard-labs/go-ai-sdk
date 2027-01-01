package internal

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestJSONSchemaToOpenAPI_EmptyRoot(t *testing.T) {
	got := convertJSONSchemaToOpenAPISchema(map[string]any{})
	if got != nil {
		t.Errorf("empty root: got %v, want nil", got)
	}
}

func TestJSONSchemaToOpenAPI_BooleanSchema(t *testing.T) {
	gotTrue := convertJSONSchemaToOpenAPISchema(true)
	if !reflect.DeepEqual(gotTrue, map[string]any{}) {
		t.Errorf("true schema: got %v, want {}", gotTrue)
	}
	gotFalse := convertJSONSchemaToOpenAPISchema(false)
	wantFalse := map[string]any{"not": map[string]any{}}
	if !reflect.DeepEqual(gotFalse, wantFalse) {
		t.Errorf("false schema: got %v, want %v", gotFalse, wantFalse)
	}
}

func TestJSONSchemaToOpenAPI_SimpleObject(t *testing.T) {
	in := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
			"age":  map[string]any{"type": "integer"},
		},
		"required": []any{"name"},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["type"] != "object" {
		t.Errorf("type = %v, want object", got["type"])
	}
	props := got["properties"].(map[string]any)
	if props["name"].(map[string]any)["type"] != "string" {
		t.Errorf("name type = %v, want string", props["name"])
	}
	if got["required"].([]any)[0] != "name" {
		t.Errorf("required[0] = %v, want name", got["required"])
	}
}

func TestJSONSchemaToOpenAPI_NestedObjects(t *testing.T) {
	in := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"address": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
			},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	addr := got["properties"].(map[string]any)["address"].(map[string]any)
	if addr["type"] != "object" {
		t.Errorf("address.type = %v, want object", addr["type"])
	}
	city := addr["properties"].(map[string]any)["city"].(map[string]any)
	if city["type"] != "string" {
		t.Errorf("address.city.type = %v, want string", city["type"])
	}
}

func TestJSONSchemaToOpenAPI_Array(t *testing.T) {
	in := map[string]any{
		"type": "array",
		"items": map[string]any{
			"type": "string",
		},
		"minItems": 1,
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["type"] != "array" {
		t.Errorf("type = %v, want array", got["type"])
	}
	items := got["items"].(map[string]any)
	if items["type"] != "string" {
		t.Errorf("items.type = %v, want string", items["type"])
	}
	// minItems is passed through verbatim (the wire decoder produces float64;
	// here we use a Go int literal).
	if _, ok := got["minItems"]; !ok {
		t.Errorf("minItems missing from output")
	}
}

func TestJSONSchemaToOpenAPI_Enum(t *testing.T) {
	in := map[string]any{
		"type": "string",
		"enum": []any{"a", "b", "c"},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["type"] != "string" {
		t.Errorf("type = %v, want string", got["type"])
	}
	enum := got["enum"].([]any)
	if len(enum) != 3 || enum[0].(string) != "a" {
		t.Errorf("enum = %v, want [a b c]", enum)
	}
}

func TestJSONSchemaToOpenAPI_Const(t *testing.T) {
	in := map[string]any{
		"const": "fixed",
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	enum, ok := got["enum"].([]any)
	if !ok || len(enum) != 1 || enum[0].(string) != "fixed" {
		t.Errorf("const: got %v, want enum: [fixed]", got)
	}
}

func TestJSONSchemaToOpenAPI_AnyOfWithNull(t *testing.T) {
	in := map[string]any{
		"anyOf": []any{
			map[string]any{"type": "string"},
			map[string]any{"type": "null"},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["type"] != "string" {
		t.Errorf("type = %v, want string", got["type"])
	}
	if got["nullable"] != true {
		t.Errorf("nullable = %v, want true", got["nullable"])
	}
}

func TestJSONSchemaToOpenAPI_AnyOfWithNull_Multiple(t *testing.T) {
	in := map[string]any{
		"anyOf": []any{
			map[string]any{"type": "string"},
			map[string]any{"type": "null"},
			map[string]any{"type": "integer"},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["nullable"] != true {
		t.Errorf("nullable = %v, want true", got["nullable"])
	}
	anyOf, ok := got["anyOf"].([]any)
	if !ok {
		t.Fatalf("anyOf: got %T, want []any", got["anyOf"])
	}
	if len(anyOf) != 2 {
		t.Errorf("anyOf length = %d, want 2", len(anyOf))
	}
}

func TestJSONSchemaToOpenAPI_TypeArrayWithNull(t *testing.T) {
	in := map[string]any{
		"type": []any{"string", "null"},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	if got["type"] != "string" {
		t.Errorf("type = %v, want string", got["type"])
	}
	if got["nullable"] != true {
		t.Errorf("nullable = %v, want true", got["nullable"])
	}
}

func TestJSONSchemaToOpenAPI_OneOf(t *testing.T) {
	in := map[string]any{
		"oneOf": []any{
			map[string]any{"type": "string"},
			map[string]any{"type": "integer"},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	oneOf, ok := got["oneOf"].([]any)
	if !ok {
		t.Fatalf("oneOf: got %T, want []any", got["oneOf"])
	}
	if len(oneOf) != 2 {
		t.Errorf("oneOf length = %d, want 2", len(oneOf))
	}
}

func TestJSONSchemaToOpenAPI_AllOf(t *testing.T) {
	in := map[string]any{
		"allOf": []any{
			map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}},
			map[string]any{"type": "object", "properties": map[string]any{"b": map[string]any{"type": "integer"}}},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in).(map[string]any)
	allOf, ok := got["allOf"].([]any)
	if !ok || len(allOf) != 2 {
		t.Fatalf("allOf: got %v, want 2 entries", got["allOf"])
	}
}

func TestJSONSchemaToOpenAPI_RoundTrip(t *testing.T) {
	in := map[string]any{
		"type":     "object",
		"required": []any{"a"},
		"properties": map[string]any{
			"a": map[string]any{"type": "string"},
		},
	}
	got := convertJSONSchemaToOpenAPISchema(in)
	enc, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var back map[string]any
	if err := json.Unmarshal(enc, &back); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if back["type"] != "object" {
		t.Errorf("roundtrip type = %v, want object", back["type"])
	}
}

func TestJSONSchemaToOpenAPI_Nil(t *testing.T) {
	if got := convertJSONSchemaToOpenAPISchema(nil); got != nil {
		t.Errorf("nil: got %v, want nil", got)
	}
}

func deepCopyJSON(t *testing.T, v any) any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal snapshot: %v", err)
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("unmarshal snapshot: %v", err)
	}
	return out
}

func TestSanitizeResponseJSONSchema_ConstToEnum(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"response": map[string]any{
				"oneOf": []any{
					map[string]any{
						"type": "object",
						"properties": map[string]any{
							"type": map[string]any{"type": "string", "const": "fruit"},
						},
						"required":             []any{"type"},
						"additionalProperties": false,
					},
				},
			},
		},
		"required":             []any{"response"},
		"additionalProperties": false,
		"$defs": map[string]any{
			"label": map[string]any{"type": "string", "const": "produce"},
		},
	}
	snapshot := deepCopyJSON(t, schema)

	got := SanitizeResponseJSONSchema(schema)
	want := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"response": map[string]any{
				"oneOf": []any{
					map[string]any{
						"type": "object",
						"properties": map[string]any{
							"type": map[string]any{"type": "string", "enum": []any{"fruit"}},
						},
						"required":             []any{"type"},
						"additionalProperties": false,
					},
				},
			},
		},
		"required":             []any{"response"},
		"additionalProperties": false,
		"$defs": map[string]any{
			"label": map[string]any{"type": "string", "enum": []any{"produce"}},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("SanitizeResponseJSONSchema mismatch:\ngot:  %#v\nwant: %#v", got, want)
	}

	// Input must not be mutated.
	if !reflect.DeepEqual(schema, snapshot) {
		t.Errorf("input schema was mutated:\ngot:  %#v\nwant: %#v", schema, snapshot)
	}

	// Mutating the output must not affect the input (fresh maps).
	gotMap := got.(map[string]any)
	gotProps := gotMap["properties"].(map[string]any)
	gotProps["injected"] = true
	if _, ok := schema["properties"].(map[string]any)["injected"]; ok {
		t.Errorf("output shares mutable map with input")
	}
}

func TestSanitizeResponseJSONSchema_PropertyOrderingPreserved(t *testing.T) {
	schema := map[string]any{
		"type":             "object",
		"propertyOrdering": []any{"reasoning", "answer", "items"},
		"properties": map[string]any{
			"reasoning": map[string]any{"type": "string"},
			"answer": map[string]any{
				"type":             "object",
				"propertyOrdering": []string{"text", "kind"},
				"properties": map[string]any{
					"kind": map[string]any{"type": "string", "const": "final"},
					"text": map[string]any{"type": "string"},
				},
			},
			"items": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":             "object",
					"propertyOrdering": []any{"id", "label"},
					"properties": map[string]any{
						"id":    map[string]any{"type": "integer"},
						"label": map[string]any{"type": "string", "const": "row"},
					},
				},
			},
		},
		"$defs": map[string]any{
			"Node": map[string]any{
				"type":             "object",
				"propertyOrdering": []any{"name"},
				"properties":       map[string]any{"name": map[string]any{"type": "string"}},
			},
		},
	}

	got, ok := SanitizeResponseJSONSchema(schema).(map[string]any)
	if !ok {
		t.Fatal("expected map result")
	}

	if !reflect.DeepEqual(got["propertyOrdering"], []any{"reasoning", "answer", "items"}) {
		t.Errorf("root propertyOrdering = %#v", got["propertyOrdering"])
	}
	props := got["properties"].(map[string]any)
	answer := props["answer"].(map[string]any)
	if !reflect.DeepEqual(answer["propertyOrdering"], []string{"text", "kind"}) {
		t.Errorf("nested propertyOrdering = %#v, want []string{\"text\", \"kind\"}", answer["propertyOrdering"])
	}
	answerProps := answer["properties"].(map[string]any)
	kind := answerProps["kind"].(map[string]any)
	if !reflect.DeepEqual(kind, map[string]any{"type": "string", "enum": []any{"final"}}) {
		t.Errorf("nested const schema = %#v", kind)
	}

	itemObj := props["items"].(map[string]any)["items"].(map[string]any)
	if !reflect.DeepEqual(itemObj["propertyOrdering"], []any{"id", "label"}) {
		t.Errorf("array items propertyOrdering = %#v", itemObj["propertyOrdering"])
	}
	itemLabel := itemObj["properties"].(map[string]any)["label"].(map[string]any)
	if !reflect.DeepEqual(itemLabel, map[string]any{"type": "string", "enum": []any{"row"}}) {
		t.Errorf("array items const schema = %#v", itemLabel)
	}

	nodeDef := got["$defs"].(map[string]any)["Node"].(map[string]any)
	if !reflect.DeepEqual(nodeDef["propertyOrdering"], []any{"name"}) {
		t.Errorf("$defs propertyOrdering = %#v", nodeDef["propertyOrdering"])
	}
}

func TestSanitizeResponseJSONSchema_AllLocationsAndConstValues(t *testing.T) {
	schema := map[string]any{
		"const":       nil, // JSON null const -> enum: [null]
		"type":        "string",
		"description": "keep me",
		"enum":        []any{"a", "b"}, // overwritten by const per upstream precedence
		"properties": map[string]any{
			// Property literally named "const" must not be treated as a schema keyword.
			"const":     map[string]any{"type": "string", "const": "inner"},
			"boolTrue":  map[string]any{"const": true},
			"boolFalse": map[string]any{"const": false},
			"zero":      map[string]any{"const": 0},
			"emptyStr":  map[string]any{"const": ""},
			"tuple": map[string]any{
				"type":  "array",
				"items": []any{map[string]any{"const": "first"}, true, false},
			},
			"freeForm": map[string]any{
				"type":                 "object",
				"additionalProperties": map[string]any{"const": "value"},
			},
			"closed": map[string]any{"additionalProperties": false},
			"open":   map[string]any{"additionalProperties": true},
			"combinators": map[string]any{
				"anyOf": []any{map[string]any{"const": "a"}, map[string]any{"type": "null"}},
				"oneOf": []any{map[string]any{"const": 1}, true},
				"allOf": []any{map[string]any{"const": "c"}, false},
			},
			"recursive": map[string]any{"$ref": "#/$defs/Tree"},
		},
		"$defs": map[string]any{
			"Tree": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"next": map[string]any{"$ref": "#/$defs/Tree", "const": "leaf"},
				},
			},
			"Flag": true,
		},
		"definitions": map[string]any{
			"Legacy": map[string]any{"const": "legacy-val"},
		},
	}
	before, err := json.Marshal(schema)
	if err != nil {
		t.Fatal(err)
	}

	got := SanitizeResponseJSONSchema(schema).(map[string]any)

	if _, ok := got["const"]; ok {
		t.Errorf("root const not removed")
	}
	enum, ok := got["enum"].([]any)
	if !ok || len(enum) != 1 || enum[0] != nil {
		t.Errorf("root enum = %#v, want []any{nil}", got["enum"])
	}
	if got["type"] != "string" || got["description"] != "keep me" {
		t.Errorf("root sibling fields not preserved: %#v", got)
	}

	props := got["properties"].(map[string]any)
	wantProps := map[string]map[string]any{
		"const":     {"type": "string", "enum": []any{"inner"}},
		"boolTrue":  {"enum": []any{true}},
		"boolFalse": {"enum": []any{false}},
		"zero":      {"enum": []any{0}},
		"emptyStr":  {"enum": []any{""}},
	}
	for name, want := range wantProps {
		gotProp := props[name].(map[string]any)
		// Compare JSON-normalized to avoid int vs float64 literal mismatch.
		gotNorm := deepCopyJSON(t, gotProp)
		wantNorm := deepCopyJSON(t, want)
		if !reflect.DeepEqual(gotNorm, wantNorm) {
			t.Errorf("property %q = %#v, want %#v", name, gotProp, want)
		}
	}

	tuple := props["tuple"].(map[string]any)["items"].([]any)
	if len(tuple) != 3 || !reflect.DeepEqual(tuple[0], map[string]any{"enum": []any{"first"}}) || tuple[1] != true || tuple[2] != false {
		t.Errorf("tuple items = %#v", tuple)
	}

	apMap := props["freeForm"].(map[string]any)["additionalProperties"].(map[string]any)
	if !reflect.DeepEqual(apMap, map[string]any{"enum": []any{"value"}}) {
		t.Errorf("additionalProperties schema = %#v", apMap)
	}
	if props["closed"].(map[string]any)["additionalProperties"] != false {
		t.Errorf("additionalProperties false not preserved")
	}
	if props["open"].(map[string]any)["additionalProperties"] != true {
		t.Errorf("additionalProperties true not preserved")
	}

	comb := props["combinators"].(map[string]any)
	anyOf := comb["anyOf"].([]any)
	if !reflect.DeepEqual(anyOf[0], map[string]any{"enum": []any{"a"}}) || !reflect.DeepEqual(anyOf[1], map[string]any{"type": "null"}) {
		t.Errorf("anyOf = %#v", anyOf)
	}
	oneOf := comb["oneOf"].([]any)
	if !reflect.DeepEqual(oneOf[0], map[string]any{"enum": []any{float64(1)}}) && !reflect.DeepEqual(oneOf[0], map[string]any{"enum": []any{1}}) {
		t.Errorf("oneOf[0] = %#v", oneOf[0])
	}
	if oneOf[1] != true {
		t.Errorf("oneOf bool entry not preserved: %#v", oneOf[1])
	}
	allOf := comb["allOf"].([]any)
	if !reflect.DeepEqual(allOf[0], map[string]any{"enum": []any{"c"}}) || allOf[1] != false {
		t.Errorf("allOf = %#v", allOf)
	}

	tree := got["$defs"].(map[string]any)["Tree"].(map[string]any)
	nextProp := tree["properties"].(map[string]any)["next"].(map[string]any)
	if nextProp["$ref"] != "#/$defs/Tree" || !reflect.DeepEqual(nextProp["enum"], []any{"leaf"}) {
		t.Errorf("$defs recursive ref/const = %#v", nextProp)
	}
	if got["$defs"].(map[string]any)["Flag"] != true {
		t.Errorf("boolean $defs schema not preserved")
	}
	legacy := got["definitions"].(map[string]any)["Legacy"].(map[string]any)
	if !reflect.DeepEqual(legacy, map[string]any{"enum": []any{"legacy-val"}}) {
		t.Errorf("definitions Legacy = %#v", legacy)
	}

	after, err := json.Marshal(schema)
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Errorf("input schema was mutated:\nbefore: %s\nafter:  %s", before, after)
	}
}

func TestSanitizeResponseJSONSchema_SpecialInputs(t *testing.T) {
	if got := SanitizeResponseJSONSchema(nil); got != nil {
		t.Errorf("nil: got %#v, want nil", got)
	}
	if got := SanitizeResponseJSONSchema(true); got != true {
		t.Errorf("true: got %#v, want true", got)
	}
	if got := SanitizeResponseJSONSchema(false); got != false {
		t.Errorf("false: got %#v, want false", got)
	}
	inSlice := []any{map[string]any{"const": "x"}, true, false}
	gotSlice, ok := SanitizeResponseJSONSchema(inSlice).([]any)
	if !ok || len(gotSlice) != 3 {
		t.Fatalf("slice result = %#v", gotSlice)
	}
	if !reflect.DeepEqual(gotSlice[0], map[string]any{"enum": []any{"x"}}) || gotSlice[1] != true || gotSlice[2] != false {
		t.Errorf("slice elements = %#v", gotSlice)
	}
	if !reflect.DeepEqual(inSlice[0], map[string]any{"const": "x"}) {
		t.Errorf("input slice element map was mutated")
	}
}
