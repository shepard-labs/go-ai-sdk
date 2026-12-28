package anthropic

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestSupportsNativeStructuredOutputSchema(t *testing.T) {
	optionalProps := func(n int) map[string]any {
		props := make(map[string]any, n)
		for i := 0; i < n; i++ {
			props[fmt.Sprintf("p%d", i)] = map[string]any{"type": "string"}
		}
		return props
	}

	tests := []struct {
		name   string
		schema any
		want   bool
	}{
		{
			name:   "closed empty object",
			schema: map[string]any{"type": "object", "additionalProperties": false},
			want:   true,
		},
		{
			name:   "open object additionalProperties true",
			schema: map[string]any{"type": "object", "additionalProperties": true},
			want:   false,
		},
		{
			name:   "open object additionalProperties schema",
			schema: map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
			want:   false,
		},
		{
			name:   "free-form object",
			schema: map[string]any{"type": "object"},
			want:   false,
		},
		{
			name:   "object union type without properties",
			schema: map[string]any{"type": []any{"object", "null"}},
			want:   false,
		},
		{
			name:   "object union string slice without properties",
			schema: map[string]any{"type": []string{"object", "null"}, "additionalProperties": false},
			want:   true,
		},
		{
			name:   "patternProperties makes object open",
			schema: map[string]any{"type": "object", "patternProperties": map[string]any{"^x": map[string]any{"type": "string"}}},
			want:   false,
		},
		{
			name:   "object with properties and closed additionalProperties",
			schema: map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}, "additionalProperties": false},
			want:   true,
		},
		{
			name:   "nested open object in items",
			schema: map[string]any{"type": "object", "additionalProperties": false, "properties": map[string]any{"items": map[string]any{"type": "array", "items": map[string]any{"type": "object"}}}},
			want:   false,
		},
		{
			name:   "nested open object in anyOf",
			schema: map[string]any{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "object", "additionalProperties": true}}},
			want:   false,
		},
		{
			name:   "10 optional properties",
			schema: map[string]any{"type": "object", "properties": optionalProps(10), "additionalProperties": false},
			want:   true,
		},
		{
			name:   "11 optional properties",
			schema: map[string]any{"type": "object", "properties": optionalProps(11), "additionalProperties": false},
			want:   false,
		},
		{
			name: "required properties not counted as optional",
			schema: map[string]any{
				"type":                 "object",
				"properties":           optionalProps(15),
				"required":             []string{"p0", "p1", "p2", "p3", "p4"},
				"additionalProperties": false,
			},
			want: true,
		},
		{
			name: "required []any not counted as optional",
			schema: map[string]any{
				"type":                 "object",
				"properties":           optionalProps(12),
				"required":             []any{"p0", "p1"},
				"additionalProperties": false,
			},
			want: true,
		},
		{
			name: "optional properties summed across nested objects",
			schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"outer": map[string]any{"type": "object", "properties": optionalProps(6)},
				},
				"additionalProperties": false,
			},
			want: true,
		},
		{
			name: "optional properties summed across nested objects exceeding limit",
			schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"outer": map[string]any{"type": "object", "properties": optionalProps(7)},
					"extra": map[string]any{"type": "object", "properties": optionalProps(5)},
				},
				"additionalProperties": false,
			},
			want: false,
		},
		{
			name: "direct self reference",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties":           map[string]any{"self": map[string]any{"$ref": "#"}},
			},
			want: false,
		},
		{
			name: "self-referencing $defs cycle",
			schema: map[string]any{
				"$ref": "#/$defs/node",
				"$defs": map[string]any{
					"node": map[string]any{
						"type":                 "object",
						"additionalProperties": false,
						"properties":           map[string]any{"children": map[string]any{"type": "array", "items": map[string]any{"$ref": "#/$defs/node"}}},
					},
				},
			},
			want: false,
		},
		{
			name: "mutual $ref cycle through properties",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties":           map[string]any{"a": map[string]any{"$ref": "#/$defs/a"}},
				"$defs": map[string]any{
					"a": map[string]any{"properties": map[string]any{"b": map[string]any{"$ref": "#/$defs/b"}}},
					"b": map[string]any{"properties": map[string]any{"a": map[string]any{"$ref": "#/$defs/a"}}},
				},
			},
			want: false,
		},
		{
			name: "unused circular $defs ignored",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties":           map[string]any{"name": map[string]any{"type": "string"}},
				"$defs": map[string]any{
					"unused": map[string]any{"$ref": "#/$defs/unused"},
				},
			},
			want: true,
		},
		{
			name: "non-circular $ref to $defs at boundary",
			schema: map[string]any{
				"$ref": "#/$defs/payload",
				"$defs": map[string]any{
					"payload": map[string]any{"type": "object", "properties": optionalProps(10), "additionalProperties": false},
				},
			},
			want: true,
		},
		{
			name: "non-circular $ref to $defs counted at each reference site",
			schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"left":  map[string]any{"$ref": "#/$defs/leaf"},
					"right": map[string]any{"$ref": "#/$defs/leaf"},
				},
				"required":             []string{"left", "right"},
				"additionalProperties": false,
				"$defs": map[string]any{
					"leaf": map[string]any{"type": "object", "properties": optionalProps(6), "additionalProperties": false},
				},
			},
			want: false,
		},
		{
			name: "non-circular $ref to open $defs propagates open object",
			schema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"map": map[string]any{"$ref": "#/$defs/dict"}},
				"required":             []string{"map"},
				"additionalProperties": false,
				"$defs": map[string]any{
					"dict": map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "string"}},
				},
			},
			want: false,
		},
		{
			name: "data keywords with ref-like objects are not circular",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"choice": map[string]any{
						"enum":     []any{map[string]any{"$ref": "#"}},
						"const":    map[string]any{"$ref": "#"},
						"default":  map[string]any{"$ref": "#"},
						"examples": []any{map[string]any{"$ref": "#"}},
					},
				},
			},
			want: true,
		},
		{
			name:   "nil schema",
			schema: nil,
			want:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := supportsNativeStructuredOutputSchema(tc.schema); got != tc.want {
				t.Fatalf("supportsNativeStructuredOutputSchema() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestBuildStructuredOutputSchemaRepresentability(t *testing.T) {
	optionalProps := func(n int) map[string]any {
		props := make(map[string]any, n)
		for i := 0; i < n; i++ {
			props[fmt.Sprintf("p%d", i)] = map[string]any{"type": "string"}
		}
		return props
	}
	selfRefSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties":           map[string]any{"name": map[string]any{"type": "string"}, "children": map[string]any{"type": "array", "items": map[string]any{"$ref": "#"}}},
	}
	representableRefSchema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"node": map[string]any{"$ref": "#/$defs/node"}},
		"required":   []string{"node"},
		"$defs": map[string]any{
			"node": map[string]any{"type": "object", "properties": map[string]any{"value": map[string]any{"type": "string"}}, "additionalProperties": false},
		},
	}

	const (
		nativeModel    = "claude-sonnet-4-5"
		rejectingModel = "claude-sonnet-5-5"
		autoMode       = StructuredOutputModeAuto
		outputFormat   = StructuredOutputModeOutputFormat
		jsonTool       = StructuredOutputModeJSONTool
	)

	tests := []struct {
		name        string
		modelID     string
		mode        StructuredOutputMode
		schema      any
		wantNative  bool
		wantUpgrade bool
	}{
		{
			name:       "auto open object additionalProperties true uses JSON tool",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object", "additionalProperties": true},
			wantNative: false,
		},
		{
			name:       "auto free-form object uses JSON tool",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object"},
			wantNative: false,
		},
		{
			name:       "auto closed object uses native output",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}, "additionalProperties": false},
			wantNative: true,
		},
		{
			name:       "auto 10 optional properties uses native output",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object", "properties": optionalProps(10), "additionalProperties": false},
			wantNative: true,
		},
		{
			name:       "auto 11 optional properties uses JSON tool",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object", "properties": optionalProps(11), "additionalProperties": false},
			wantNative: false,
		},
		{
			name:       "auto self-referencing schema uses JSON tool",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     selfRefSchema,
			wantNative: false,
		},
		{
			name:       "auto non-circular $ref schema uses native output",
			modelID:    nativeModel,
			mode:       autoMode,
			schema:     representableRefSchema,
			wantNative: true,
		},
		{
			name:       "explicit outputFormat open object still uses native output",
			modelID:    nativeModel,
			mode:       outputFormat,
			schema:     map[string]any{"type": "object", "additionalProperties": true},
			wantNative: true,
		},
		{
			name:       "explicit outputFormat self-referencing schema still uses native output",
			modelID:    rejectingModel,
			mode:       outputFormat,
			schema:     selfRefSchema,
			wantNative: true,
		},
		{
			name:        "rejecting model jsonTool open object stays JSON tool without upgrade",
			modelID:     rejectingModel,
			mode:        jsonTool,
			schema:      map[string]any{"type": "object", "additionalProperties": true},
			wantNative:  false,
			wantUpgrade: false,
		},
		{
			name:        "rejecting model jsonTool free-form object stays JSON tool without upgrade",
			modelID:     rejectingModel,
			mode:        jsonTool,
			schema:      map[string]any{"type": "object"},
			wantNative:  false,
			wantUpgrade: false,
		},
		{
			name:        "rejecting model jsonTool self-referencing schema stays JSON tool",
			modelID:     rejectingModel,
			mode:        jsonTool,
			schema:      selfRefSchema,
			wantNative:  false,
			wantUpgrade: false,
		},
		{
			name:        "rejecting model jsonTool representable schema upgrades to outputFormat",
			modelID:     rejectingModel,
			mode:        jsonTool,
			schema:      map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}}, "additionalProperties": false},
			wantNative:  true,
			wantUpgrade: true,
		},
		{
			name:       "rejecting model auto open object stays JSON tool",
			modelID:    rejectingModel,
			mode:       autoMode,
			schema:     map[string]any{"type": "object", "additionalProperties": true},
			wantNative: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			model := CreateAnthropic(ProviderSettings{}).Model(tc.modelID, ModelOptions{StructuredOutputMode: tc.mode}).(*anthropicLanguageModel)
			outputConfig, tools, choice, disableParallel, warnings := model.buildStructuredOutput(&StructuredOutput{Name: "out", Schema: tc.schema}, nil, model.options)

			if tc.wantNative {
				if outputConfig == nil || outputConfig.Format == nil || outputConfig.Format.Type != "json_schema" || len(tools) != 0 || choice != nil || disableParallel {
					t.Fatalf("expected native structured output, got config=%#v tools=%#v choice=%#v disableParallel=%v", outputConfig, tools, choice, disableParallel)
				}
				// Sanitize step still runs on native output.
				if _, ok := outputConfig.Format.Schema.(map[string]any); !ok {
					t.Fatalf("native schema not sanitized map: %#v", outputConfig.Format.Schema)
				}
			} else {
				if outputConfig != nil {
					t.Fatalf("expected JSON tool path (nil OutputConfig), got %#v", outputConfig)
				}
				if len(tools) != 1 || tools[0].Name != "json" || tools[0].Description != "Respond with JSON matching the requested schema." {
					t.Fatalf("unexpected JSON tools: %#v", tools)
				}
				if _, ok := tools[0].InputSchema.(map[string]any); !ok {
					t.Fatalf("JSON tool InputSchema was not sanitized: %#v", tools[0].InputSchema)
				}
				if choice == nil || choice.Type != "required" || choice.Name != "json" || !choice.DisableParallelToolUse || !disableParallel {
					t.Fatalf("JSON tool choice wire shape changed: choice=%#v disableParallel=%v", choice, disableParallel)
				}
			}

			upgradeWarnings := 0
			for _, w := range warnings {
				if strings.Contains(w.Message, "forced tool use (jsonTool structured output) is not supported") {
					upgradeWarnings++
				}
			}
			if (tc.wantUpgrade && upgradeWarnings != 1) || (!tc.wantUpgrade && upgradeWarnings != 0) {
				t.Fatalf("upgrade warnings = %d (all warnings: %#v), wantUpgrade=%v", upgradeWarnings, warnings, tc.wantUpgrade)
			}
		})
	}
}

func TestBuildStructuredOutputFallsBackBeforeSanitize(t *testing.T) {
	// patternProperties is stripped by SanitizeSchema and open objects get
	// additionalProperties:false. The decision must use the original schema,
	// and the JSON tool fallback must receive the unsanitized original schema
	// so open/pattern schemas are not defeated (upstream passes raw schema to
	// jsonResponseTool).
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"tags": map[string]any{"type": "object", "patternProperties": map[string]any{"^k": map[string]any{"type": "string"}}},
		},
		"additionalProperties": false,
	}
	model := CreateAnthropic(ProviderSettings{}).Model("claude-sonnet-4-5").(*anthropicLanguageModel)
	outputConfig, tools, _, _, _ := model.buildStructuredOutput(nil, &ResponseFormat{Type: "json", Schema: schema}, ModelOptions{StructuredOutputMode: StructuredOutputModeAuto})
	if outputConfig != nil || len(tools) != 1 || tools[0].Name != "json" {
		t.Fatalf("expected JSON tool fallback, got config=%#v tools=%#v", outputConfig, tools)
	}
	sent := tools[0].InputSchema.(map[string]any)
	sentTags := sent["properties"].(map[string]any)["tags"].(map[string]any)
	if _, ok := sentTags["patternProperties"]; !ok {
		t.Fatalf("JSON tool fallback must preserve patternProperties: %#v", sent)
	}
	if _, ok := sentTags["additionalProperties"]; ok {
		t.Fatalf("JSON tool fallback must not inject additionalProperties:false into open tags object: %#v", sentTags)
	}
	// Native outputConfig path still sanitizes.
	outputConfig, _, _, _, _ = model.buildStructuredOutput(nil, &ResponseFormat{Type: "json", Schema: schema}, ModelOptions{StructuredOutputMode: StructuredOutputModeOutputFormat})
	if outputConfig == nil || outputConfig.Format == nil {
		t.Fatalf("expected native outputConfig, got %#v", outputConfig)
	}
	nativeTags := outputConfig.Format.Schema.(map[string]any)["properties"].(map[string]any)["tags"].(map[string]any)
	if _, ok := nativeTags["patternProperties"]; ok || nativeTags["additionalProperties"] != false {
		t.Fatalf("native outputConfig schema should still be sanitized: %#v", nativeTags)
	}
	// Caller's schema must not be mutated.
	origTags := schema["properties"].(map[string]any)["tags"].(map[string]any)
	if _, ok := origTags["patternProperties"]; !ok {
		t.Fatalf("original schema mutated: %#v", schema)
	}
	if _, ok := origTags["additionalProperties"]; ok {
		t.Fatalf("original schema gained additionalProperties: %#v", schema)
	}
}

func TestResolveSchemaPointer(t *testing.T) {
	schema := map[string]any{
		"$defs": map[string]any{
			"a/b": map[string]any{"type": "string"},
			"a~b": map[string]any{"type": "number"},
			"a b": map[string]any{"type": "boolean"},
		},
		"allOf": []any{
			map[string]any{"type": "integer"},
			map[string]any{"$ref": "#/$defs/a~1b"},
		},
	}
	target := map[string]any{"type": "null"}
	schema["target"] = target

	tests := []struct {
		pointer string
		want    any
	}{
		{"#", schema},
		{"#/$defs/a~1b", map[string]any{"type": "string"}},
		{"#/$defs/a~0b", map[string]any{"type": "number"}},
		{"#/%24defs/a%20b", map[string]any{"type": "boolean"}},
		{"#/allOf/0", map[string]any{"type": "integer"}},
		{"#/allOf/1", map[string]any{"$ref": "#/$defs/a~1b"}},
		{"#/$defs/missing", nil},
		{"#/allOf/2", nil},
		{"#/allOf/-1", nil},
		{"#/$defs/a~1b/type/deeper", nil},
		{"https://example.com/schema.json", nil},
		{"#/%zz", nil},
	}
	for _, tc := range tests {
		if got := resolveSchemaPointer(schema, tc.pointer); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("resolveSchemaPointer(%q) = %#v, want %#v", tc.pointer, got, tc.want)
		}
	}
}

func TestResolveSchemaPointerTypedMapSlices(t *testing.T) {
	list := []map[string]any{
		{"type": "string"},
		{"$ref": "#/$defs/target"},
	}
	schema := map[string]any{
		"allOf": list,
		"$defs": map[string]any{"target": map[string]any{"type": "boolean"}},
	}
	tests := []struct {
		pointer string
		want    any
	}{
		{"#/allOf/0", map[string]any{"type": "string"}},
		{"#/allOf/1", map[string]any{"$ref": "#/$defs/target"}},
		{"#/allOf/2", nil},
		{"#/allOf/-1", nil},
		{"#/allOf/abc", nil},
		{"#/allOf", list},
	}
	for _, tc := range tests {
		if got := resolveSchemaPointer(schema, tc.pointer); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("resolveSchemaPointer(%q) = %#v, want %#v", tc.pointer, got, tc.want)
		}
	}
}

func TestSupportsNativeStructuredOutputSchemaTypedMapSlices(t *testing.T) {
	optionalProps := func(n int) map[string]any {
		props := make(map[string]any, n)
		for i := 0; i < n; i++ {
			props[fmt.Sprintf("p%d", i)] = map[string]any{"type": "string"}
		}
		return props
	}
	closedObjectWithOptional := func(n int) map[string]any {
		return map[string]any{
			"type":                 "object",
			"properties":           optionalProps(n),
			"additionalProperties": false,
		}
	}

	tests := []struct {
		name   string
		schema any
		want   bool
	}{
		{
			name:   "open object in anyOf []map[string]any",
			schema: map[string]any{"anyOf": []map[string]any{{"type": "string"}, {"type": "object"}}},
			want:   false,
		},
		{
			name:   "open object in allOf []map[string]any",
			schema: map[string]any{"allOf": []map[string]any{{"type": "string"}, {"type": "object", "additionalProperties": true}}},
			want:   false,
		},
		{
			name:   "open object in oneOf []map[string]any",
			schema: map[string]any{"oneOf": []map[string]any{{"type": "string"}, {"type": "object", "additionalProperties": map[string]any{"type": "string"}}}},
			want:   false,
		},
		{
			name:   "open object in items []map[string]any",
			schema: map[string]any{"type": "array", "items": []map[string]any{{"type": "string"}, {"type": "object"}}},
			want:   false,
		},
		{
			name:   "open object in prefixItems []map[string]any",
			schema: map[string]any{"prefixItems": []map[string]any{{"type": "object", "patternProperties": map[string]any{"^x": map[string]any{"type": "string"}}}}},
			want:   false,
		},
		{
			name:   "closed objects in anyOf and allOf []map[string]any",
			schema: map[string]any{"anyOf": []map[string]any{{"type": "string"}, closedObjectWithOptional(3)}, "allOf": []map[string]any{closedObjectWithOptional(4)}},
			want:   true,
		},
		{
			name:   "optional properties summed through allOf []map[string]any exceeding limit",
			schema: map[string]any{"allOf": []map[string]any{closedObjectWithOptional(6), closedObjectWithOptional(6)}},
			want:   false,
		},
		{
			name:   "optional properties summed through oneOf []map[string]any within limit",
			schema: map[string]any{"oneOf": []map[string]any{closedObjectWithOptional(5), closedObjectWithOptional(5)}},
			want:   true,
		},
		{
			name:   "optional properties summed through items []map[string]any exceeding limit",
			schema: map[string]any{"items": []map[string]any{closedObjectWithOptional(7), closedObjectWithOptional(4)}},
			want:   false,
		},
		{
			name:   "direct self ref in anyOf []map[string]any",
			schema: map[string]any{"anyOf": []map[string]any{{"type": "string"}, {"$ref": "#"}}},
			want:   false,
		},
		{
			name:   "direct self ref in allOf []map[string]any",
			schema: map[string]any{"allOf": []map[string]any{{"$ref": "#"}}},
			want:   false,
		},
		{
			name:   "direct self ref in oneOf []map[string]any",
			schema: map[string]any{"oneOf": []map[string]any{{"$ref": "#"}}},
			want:   false,
		},
		{
			name:   "direct self ref in items []map[string]any",
			schema: map[string]any{"type": "array", "items": []map[string]any{{"$ref": "#"}}},
			want:   false,
		},
		{
			name: "circular ref resolved through pointer index into []map[string]any",
			schema: map[string]any{
				"$ref": "#/allOf/0",
				"allOf": []map[string]any{
					{"type": "object", "properties": map[string]any{"child": map[string]any{"$ref": "#/allOf/0"}}},
				},
			},
			want: false,
		},
		{
			name: "non-circular $ref through []map[string]any counts optional properties per reference",
			schema: map[string]any{
				"allOf": []map[string]any{{"$ref": "#/$defs/leaf"}, {"$ref": "#/$defs/leaf"}},
				"$defs": map[string]any{"leaf": closedObjectWithOptional(6)},
			},
			want: false,
		},
		{
			name: "const and enum with []map[string]any-like data not treated as schemas",
			schema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"v": map[string]any{
						"const": map[string]any{"$ref": "#"},
						"enum":  []any{map[string]any{"$ref": "#", "type": "object"}},
					},
				},
			},
			want: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := supportsNativeStructuredOutputSchema(tc.schema); got != tc.want {
				t.Fatalf("supportsNativeStructuredOutputSchema() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestAddOptionalProperties(t *testing.T) {
	limit := maxOptionalProperties + 1
	tests := []struct {
		a, b int
		want int
	}{
		{0, 0, 0},
		{3, 4, 7},
		{maxOptionalProperties, 1, limit},
		{maxOptionalProperties, 2, limit},
		{limit, 0, limit},
		{limit, limit, limit},
		{math.MaxInt, 1, limit},
		{math.MaxInt, math.MaxInt, limit},
	}
	for _, tc := range tests {
		if got := addOptionalProperties(tc.a, tc.b); got != tc.want {
			t.Errorf("addOptionalProperties(%d, %d) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestSupportsNativeStructuredOutputSchemaDiamondDAGNoOverflow(t *testing.T) {
	buildDiamond := func(levels, leafOptional int) map[string]any {
		defs := make(map[string]any, levels+1)
		leafProps := make(map[string]any, leafOptional)
		for i := 0; i < leafOptional; i++ {
			leafProps[fmt.Sprintf("p%d", i)] = map[string]any{"type": "string"}
		}
		defs[fmt.Sprintf("d%d", levels)] = map[string]any{
			"type":                 "object",
			"properties":           leafProps,
			"additionalProperties": false,
		}
		for i := levels - 1; i >= 0; i-- {
			next := fmt.Sprintf("#/$defs/d%d", i+1)
			defs[fmt.Sprintf("d%d", i)] = map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"allOf": []any{
					map[string]any{"$ref": next},
					map[string]any{"$ref": next},
				},
			}
		}
		return map[string]any{"$ref": "#/$defs/d0", "$defs": defs}
	}

	t.Run("small diamond below limit is supported and counted exactly", func(t *testing.T) {
		// 2 doubling levels over 2 optional leaf properties = 8 optional properties.
		schema := buildDiamond(2, 2)
		stats := getSchemaStats(schema, schema, make(map[string]schemaStats))
		if stats.optionalProperties != 8 {
			t.Fatalf("optionalProperties = %d, want 8", stats.optionalProperties)
		}
		if !supportsNativeStructuredOutputSchema(schema) {
			t.Fatalf("expected 8-optional-property diamond to be supported")
		}
	})

	t.Run("small diamond above limit saturates to maxOptionalProperties+1", func(t *testing.T) {
		// 2 doubling levels over 3 optional leaf properties = 12 (> 10).
		schema := buildDiamond(2, 3)
		stats := getSchemaStats(schema, schema, make(map[string]schemaStats))
		if stats.optionalProperties != maxOptionalProperties+1 {
			t.Fatalf("optionalProperties = %d, want saturated %d", stats.optionalProperties, maxOptionalProperties+1)
		}
		if supportsNativeStructuredOutputSchema(schema) {
			t.Fatalf("expected 12-optional-property diamond to be unsupported")
		}
	})

	for _, levels := range []int{63, 64} {
		t.Run(fmt.Sprintf("%d-level acyclic diamond does not overflow", levels), func(t *testing.T) {
			// 63 levels of doubling from 1 optional leaf property would sum to 2^63
			// (overflows int64 negative); 64 levels sum to 2^64 (wraps to 0).
			schema := buildDiamond(levels, 1)
			stats := getSchemaStats(schema, schema, make(map[string]schemaStats))
			if stats.optionalProperties != maxOptionalProperties+1 {
				t.Fatalf("optionalProperties = %d, want saturated %d", stats.optionalProperties, maxOptionalProperties+1)
			}
			if supportsNativeStructuredOutputSchema(schema) {
				t.Fatalf("supportsNativeStructuredOutputSchema() = true for %d-level exponential diamond, want false", levels)
			}
		})
	}
}

func TestSupportsNativeStructuredOutputSchemaTypedNilProperties(t *testing.T) {
	tests := []struct {
		name     string
		node     map[string]any
		wantOpen bool
		wantSupp bool
	}{
		{
			name:     "typed nil properties on object type is open",
			node:     map[string]any{"type": "object", "properties": map[string]any(nil)},
			wantOpen: true,
			wantSupp: false,
		},
		{
			name:     "typed nil properties on object union []any is open",
			node:     map[string]any{"type": []any{"object", "null"}, "properties": map[string]any(nil)},
			wantOpen: true,
			wantSupp: false,
		},
		{
			name:     "typed nil properties on object union []string is open",
			node:     map[string]any{"type": []string{"object", "null"}, "properties": map[string]any(nil)},
			wantOpen: true,
			wantSupp: false,
		},
		{
			name:     "typed nil properties with additionalProperties false is not open",
			node:     map[string]any{"type": "object", "properties": map[string]any(nil), "additionalProperties": false},
			wantOpen: false,
			wantSupp: true,
		},
		{
			name:     "typed nil properties on non-object type is not open",
			node:     map[string]any{"type": "string", "properties": map[string]any(nil)},
			wantOpen: false,
			wantSupp: true,
		},
		{
			name:     "non-nil empty properties map remains non-open",
			node:     map[string]any{"type": "object", "properties": map[string]any{}},
			wantOpen: false,
			wantSupp: true,
		},
		{
			name:     "non-nil non-map properties is not treated as absent",
			node:     map[string]any{"type": "object", "properties": "unexpected"},
			wantOpen: false,
			wantSupp: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isOpenObject(tc.node); got != tc.wantOpen {
				t.Fatalf("isOpenObject() = %v, want %v", got, tc.wantOpen)
			}
			if got := supportsNativeStructuredOutputSchema(tc.node); got != tc.wantSupp {
				t.Fatalf("supportsNativeStructuredOutputSchema() = %v, want %v", got, tc.wantSupp)
			}
		})
	}

	// Nested typed nil properties inside a closed root object must still mark the schema open.
	nested := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"child": map[string]any{"type": "object", "properties": map[string]any(nil)},
		},
	}
	if supportsNativeStructuredOutputSchema(nested) {
		t.Fatalf("expected nested typed nil properties object to be treated as open")
	}
}
