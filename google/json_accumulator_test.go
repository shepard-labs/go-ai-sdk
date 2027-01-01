package google

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

func TestJSONAccumulator_ParsePath(t *testing.T) {
	tests := []struct {
		in   string
		want []any
	}{
		{"name", []any{"name"}},
		{"recipe.ingredients[0].name", []any{"recipe", "ingredients", 0, "name"}},
		{"items[12]", []any{"items", 12}},
		{"a.b.c[0][1][2]", []any{"a", "b", "c", 0, 1, 2}},
		{"", nil},
		{`"weird key".x`, []any{"weird key", "x"}},
	}
	a := &GoogleJSONAccumulator{}
	for _, tt := range tests {
		got, err := a.parsePath(tt.in)
		if err != nil {
			t.Errorf("%q: err = %v", tt.in, err)
			continue
		}
		if !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%q = %v, want %v", tt.in, got, tt.want)
		}
	}
}

func ptrString(s string) *string  { return &s }
func ptrFloat(f float64) *float64 { return &f }
func ptrBool(b bool) *bool        { return &b }
func ptrNull() *string            { return ptrString("null") }

func TestJSONAccumulator_NestedObject(t *testing.T) {
	var a GoogleJSONAccumulator
	out, _ := a.Push(internal.APIPartialArg{JSONPath: "user.name", StringValue: ptrString("alice")})
	if out != `{"user":{"name":"alice"` {
		t.Errorf("step1 got %q, want %q", out, `{"user":{"name":"alice"`)
	}
	out, _ = a.Push(internal.APIPartialArg{JSONPath: "user.age", NumberValue: ptrFloat(30)})
	if out != `,"age":30` {
		t.Errorf("step2 got %q, want %q", out, `,"age":30`)
	}
	closing, _ := a.Finalize()
	if closing != `}}` {
		t.Errorf("finalize got %q, want %q", closing, `}}`)
	}
}

func TestJSONAccumulator_ArrayOfObjects(t *testing.T) {
	var a GoogleJSONAccumulator
	a.Push(internal.APIPartialArg{JSONPath: "items[0].name", StringValue: ptrString("a")})
	a.Push(internal.APIPartialArg{JSONPath: "items[0].qty", NumberValue: ptrFloat(1)})
	out, _ := a.Push(internal.APIPartialArg{JSONPath: "items[1].name", StringValue: ptrString("b")})
	if !strings.Contains(out, `,{"name":"b"`) {
		t.Errorf("step3 got %q, want contains %q", out, `,{"name":"b"`)
	}
	closing, _ := a.Finalize()
	if closing != `}]}` {
		t.Errorf("finalize got %q, want %q", closing, `}]}`)
	}
}

func TestJSONAccumulator_PushObjectSimple(t *testing.T) {
	var a GoogleJSONAccumulator
	out, err := a.Push(internal.APIPartialArg{
		JSONPath:    "name",
		StringValue: ptrString("hello"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if out != `{"name":"hello"` {
		t.Errorf("push got %q, want %q", out, `{"name":"hello"`)
	}
	closing, err := a.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	// String was closed inline by the Push, so Finalize just closes the
	// outer object.
	if closing != `}` {
		t.Errorf("finalize got %q, want %q", closing, `}`)
	}
}

func TestJSONAccumulator_StringContinuation(t *testing.T) {
	var a GoogleJSONAccumulator
	out, _ := a.Push(internal.APIPartialArg{
		JSONPath: "summary", StringValue: ptrString("Hello, "), WillContinue: true,
	})
	if out != `{"summary":"Hello, ` {
		t.Errorf("open got %q, want %q", out, `{"summary":"Hello, `)
	}
	out, _ = a.Push(internal.APIPartialArg{
		JSONPath: "summary", StringValue: ptrString("world!"),
	})
	// A continuation chunk without willContinue closes the string immediately.
	if out != `world!"` {
		t.Errorf("cont got %q, want %q", out, `world!"`)
	}
	closing, _ := a.Finalize()
	if closing != `}` {
		t.Errorf("finalize got %q, want %q", closing, `}`)
	}
}

func TestJSONAccumulator_NoWillContinue(t *testing.T) {
	var a GoogleJSONAccumulator
	a.Push(internal.APIPartialArg{JSONPath: "x", StringValue: ptrString("v")})
	closing, _ := a.Finalize()
	if closing != `}` {
		t.Errorf("got %q, want %q", closing, `}`)
	}
}

// accumulatePartialArgs pushes each arg individually, joins all emitted
// fragments plus Finalize's closing delta, and verifies the joined deltas
// form valid JSON matching the structured accumulated state.
func accumulatePartialArgs(t *testing.T, args ...internal.APIPartialArg) (finalJSON, text string, acc *GoogleJSONAccumulator) {
	t.Helper()
	a := &GoogleJSONAccumulator{}
	var b strings.Builder
	for _, arg := range args {
		frag, err := a.Push(arg)
		if err != nil {
			t.Fatalf("Push(%+v) error: %v", arg, err)
		}
		b.WriteString(frag)
	}
	closing, err := a.Finalize()
	if err != nil {
		t.Fatalf("Finalize error: %v", err)
	}
	b.WriteString(closing)
	text = b.String()

	var decoded any
	if err := json.Unmarshal([]byte(text), &decoded); err != nil {
		t.Fatalf("joined deltas are not valid JSON (%q): %v", text, err)
	}
	if !reflect.DeepEqual(decoded, a.accumulated) {
		t.Fatalf("joined deltas %s decode to %#v, want accumulated state %#v", text, decoded, a.accumulated)
	}
	return text, text, a
}

func TestGoogleJSONAccumulatorStringClosing(t *testing.T) {
	t.Run("should continue a string arg across multiple chunks", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		first, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("Boston"), WillContinue: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if first != `{"location":"Boston` {
			t.Errorf("first delta = %q, want %q", first, `{"location":"Boston`)
		}
		second, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString(", MA"),
		})
		if err != nil {
			t.Fatal(err)
		}
		if second != `, MA"` {
			t.Errorf("continuation delta = %q, want %q", second, `, MA"`)
		}
		closing, _ := a.Finalize()
		if closing != `}` {
			t.Errorf("closing = %q, want %q", closing, `}`)
		}
	})

	t.Run("should close a continued string on its final chunk", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		if _, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("Bos"), WillContinue: true,
		}); err != nil {
			t.Fatal(err)
		}
		res, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("ton"),
		})
		if err != nil {
			t.Fatal(err)
		}
		if res != `ton"` {
			t.Errorf("final chunk delta = %q, want %q", res, `ton"`)
		}
		closing, _ := a.Finalize()
		if closing != `}` {
			t.Errorf("closing = %q, want %q", closing, `}`)
		}
	})

	t.Run("should close a continued string on an empty final chunk", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		if _, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("Boston"), WillContinue: true,
		}); err != nil {
			t.Fatal(err)
		}
		res, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString(""),
		})
		if err != nil {
			t.Fatal(err)
		}
		if res != `"` {
			t.Errorf("final chunk delta = %q, want %q", res, `"`)
		}
		closing, _ := a.Finalize()
		if closing != `}` {
			t.Errorf("closing = %q, want %q", closing, `}`)
		}
	})

	t.Run("should escape special characters in continued strings", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		if _, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.query", StringValue: ptrString(`Boston "Lo`), WillContinue: true,
		}); err != nil {
			t.Fatal(err)
		}
		res, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.query", StringValue: ptrString(`gan"`),
		})
		if err != nil {
			t.Fatal(err)
		}
		if res != `gan\""` {
			t.Errorf("continuation delta = %q, want %q", res, `gan\""`)
		}
		closing, _ := a.Finalize()
		if closing != `}` {
			t.Errorf("closing = %q, want %q", closing, `}`)
		}
	})

	t.Run("should handle string continuation on nested paths", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		start, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.recipe.steps[0]", StringValue: ptrString("Preheat oven"), WillContinue: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if start != `{"recipe":{"steps":["Preheat oven` {
			t.Errorf("start delta = %q", start)
		}
		cont, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.recipe.steps[0]", StringValue: ptrString(" to 375°F."),
		})
		if err != nil {
			t.Fatal(err)
		}
		if cont != ` to 375°F."` {
			t.Errorf("continuation delta = %q, want %q", cont, ` to 375°F."`)
		}
		closing, _ := a.Finalize()
		if start+cont+closing != `{"recipe":{"steps":["Preheat oven to 375°F."]}}` {
			t.Errorf("joined = %q", start+cont+closing)
		}
	})

	t.Run("should close a continued string on a string terminator", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		if _, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("Boston"), WillContinue: true,
		}); err != nil {
			t.Fatal(err)
		}
		res, err := a.Push(internal.APIPartialArg{JSONPath: "$.location"})
		if err != nil {
			t.Fatal(err)
		}
		if res != `"` {
			t.Errorf("terminator delta = %q, want %q", res, `"`)
		}
		closing, _ := a.Finalize()
		if closing != `}` {
			t.Errorf("closing = %q, want %q", closing, `}`)
		}
	})

	t.Run("should ignore value-less entries with willContinue true", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		if _, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", StringValue: ptrString("Bos"), WillContinue: true,
		}); err != nil {
			t.Fatal(err)
		}
		res, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.location", WillContinue: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res != "" {
			t.Errorf("willContinue value-less delta = %q, want empty", res)
		}
		res2, err := a.Push(internal.APIPartialArg{
			JSONPath: "$.other", WillContinue: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res2 != "" {
			t.Errorf("unseen willContinue value-less delta = %q, want empty", res2)
		}
		closing, _ := a.Finalize()
		if closing != `"}` {
			t.Errorf("closing = %q, want %q", closing, `"}`)
		}
	})
}

func TestGoogleJSONAccumulatorEmptyContainers(t *testing.T) {
	t.Run("should treat a value-less arg for a new path as an empty object", func(t *testing.T) {
		a := &GoogleJSONAccumulator{}
		res, err := a.Push(internal.APIPartialArg{JSONPath: "$.something"})
		if err != nil {
			t.Fatal(err)
		}
		if res != `{"something":{` {
			t.Errorf("delta = %q, want %q", res, `{"something":{`)
		}
		if v, ok := a.getNested([]any{"something"}); !ok || !reflect.DeepEqual(v, map[string]any{}) {
			t.Errorf("currentJSON.something = %#v (ok=%v), want empty object", v, ok)
		}
		closing, _ := a.Finalize()
		if res+closing != `{"something":{}}` {
			t.Errorf("finalJSON = %q, want %q", res+closing, `{"something":{}}`)
		}
	})

	t.Run("should skip args with empty jsonPath after stripping $. prefix", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.", StringValue: ptrString("ignored")},
		)
		if finalJSON != `{}` || text != `{}` {
			t.Errorf("got finalJSON=%q text=%q, want {}", finalJSON, text)
		}
	})

	t.Run("should return empty textDelta for empty partialArgs", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t)
		if finalJSON != `{}` || text != `{}` {
			t.Errorf("got finalJSON=%q text=%q, want {}", finalJSON, text)
		}
	})

	t.Run("should keep empty arrays, empty objects, and nested empty arrays", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.id", StringValue: ptrString("x")},
			internal.APIPartialArg{JSONPath: "$.emptyArr[]"},
			internal.APIPartialArg{JSONPath: "$.emptyObj"},
			internal.APIPartialArg{JSONPath: "$.emptyStr", StringValue: ptrString("")},
			internal.APIPartialArg{JSONPath: "$.nested.tags[]"},
			internal.APIPartialArg{JSONPath: "$.zero", NumberValue: ptrFloat(0)},
			internal.APIPartialArg{JSONPath: "$.no", BoolValue: ptrBool(false)},
		)
		want := `{"id":"x","emptyArr":[],"emptyObj":{},"emptyStr":"","nested":{"tags":[]},"zero":0,"no":false}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should keep an empty container as the last argument", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.id", StringValue: ptrString("x"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.nested.tags[]"},
		)
		want := `{"id":"x","nested":{"tags":[]}}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should ignore an array terminator after the array elements", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.tables[0]", StringValue: ptrString("orders"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.tables[0]"},
			internal.APIPartialArg{JSONPath: "$.tables[1]", StringValue: ptrString("customers")},
			internal.APIPartialArg{JSONPath: "$.tables[]"},
		)
		want := `{"tables":["orders","customers"]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should ignore a string terminator", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.location", StringValue: ptrString("Boston"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.location"},
		)
		want := `{"location":"Boston"}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should continue into an empty container when children follow", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.recipe"},
			internal.APIPartialArg{JSONPath: "$.recipe.name", StringValue: ptrString("Lasagna")},
			internal.APIPartialArg{JSONPath: "$.recipe.steps[]"},
			internal.APIPartialArg{JSONPath: "$.recipe.steps[0]", StringValue: ptrString("Cook.")},
		)
		want := `{"recipe":{"name":"Lasagna","steps":["Cook."]}}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should ignore value-less root paths", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$"},
			internal.APIPartialArg{JSONPath: "$[]"},
			internal.APIPartialArg{JSONPath: "${}"},
			internal.APIPartialArg{JSONPath: "$.id", StringValue: ptrString("x")},
		)
		want := `{"id":"x"}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})
}

func TestGoogleJSONAccumulatorArrayIndexBounds(t *testing.T) {
	t.Run("should skip dotted indexes that leave a gap in an existing array", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.items[0]", StringValue: ptrString("a")},
			internal.APIPartialArg{JSONPath: "$.items.3", StringValue: ptrString("ignored")},
			internal.APIPartialArg{JSONPath: "$.items[1]", StringValue: ptrString("b")},
		)
		want := `{"items":["a","b"]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should skip dotted indexes that leave a gap in nested arrays", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.rows[0][0]", NumberValue: ptrFloat(1)},
			internal.APIPartialArg{JSONPath: "$.rows.0.3", NumberValue: ptrFloat(2)},
			internal.APIPartialArg{JSONPath: "$.rows.3.name", StringValue: ptrString("ignored")},
			internal.APIPartialArg{JSONPath: "$.rows[0][1]", NumberValue: ptrFloat(3)},
		)
		want := `{"rows":[[1,3]]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should skip dotted indexes that leave a gap in an empty array", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.items[]"},
			internal.APIPartialArg{JSONPath: "$.items.2"},
			internal.APIPartialArg{JSONPath: "$.items[0]", NumberValue: ptrFloat(1)},
		)
		want := `{"items":[1]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should stream contiguous dotted indexes in existing arrays", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.rows[0][0]", StringValue: ptrString("a"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.rows.0.0", StringValue: ptrString("b")},
			internal.APIPartialArg{JSONPath: "$.rows.0.1", StringValue: ptrString("c")},
			internal.APIPartialArg{JSONPath: "$.rows.1[0]", StringValue: ptrString("d")},
		)
		want := `{"rows":[["ab","c"],["d"]]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	for _, key := range []string{"0", "3", "01", "-0", "1e0"} {
		t.Run("should preserve dotted object key "+key, func(t *testing.T) {
			finalJSON, text, _ := accumulatePartialArgs(t,
				internal.APIPartialArg{JSONPath: "$.items." + key + ".name", StringValue: ptrString("a")},
			)
			want := `{"items":{"` + key + `":{"name":"a"}}}`
			if finalJSON != want || text != want {
				t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
			}
		})
	}

	t.Run("should skip an index that does not start a new array", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.items[20000000]", NumberValue: ptrFloat(1)},
		)
		if finalJSON != `{}` || text != `{}` {
			t.Errorf("got finalJSON=%q text=%q, want {}", finalJSON, text)
		}
	})

	t.Run("should skip an index that leaves a gap in an array", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.items[0]", StringValue: ptrString("a")},
			internal.APIPartialArg{JSONPath: "$.items[5]", StringValue: ptrString("b")},
			internal.APIPartialArg{JSONPath: "$.items[1]", StringValue: ptrString("c")},
		)
		want := `{"items":["a","c"]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should skip an index that does not start an array replacing null", func(t *testing.T) {
		finalJSON, _, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.items", NullValue: ptrNull()},
			internal.APIPartialArg{JSONPath: "$.items[20000000]", NumberValue: ptrFloat(1)},
			internal.APIPartialArg{JSONPath: "$.rows[0]", NullValue: ptrNull()},
			internal.APIPartialArg{JSONPath: "$.rows[0][3000000]", NumberValue: ptrFloat(2)},
		)
		if len(finalJSON) >= 100 {
			t.Errorf("finalJSON length = %d, want < 100 (%s)", len(finalJSON), finalJSON)
		}
	})

	t.Run("should skip an index that leaves a gap in a nested array", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.rows[0][0]", NumberValue: ptrFloat(1)},
			internal.APIPartialArg{JSONPath: "$.rows[0][3000000]", NumberValue: ptrFloat(2)},
			internal.APIPartialArg{JSONPath: "$.rows[2000000].name", StringValue: ptrString("x")},
		)
		want := `{"rows":[[1]]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

}

func TestGoogleJSONAccumulatorObjectTerminators(t *testing.T) {
	t.Run("should treat a path ending in {} as the end of an object", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.destination.to", StringValue: ptrString("board"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.destination.to", StringValue: ptrString("")},
			internal.APIPartialArg{JSONPath: "$.destination{}"},
			internal.APIPartialArg{JSONPath: "$.items[0].name", StringValue: ptrString("a"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.items[0].name", StringValue: ptrString("")},
			internal.APIPartialArg{JSONPath: "$.items[0]{}"},
			internal.APIPartialArg{JSONPath: "$.options{}"},
			internal.APIPartialArg{JSONPath: "$.prompt", StringValue: ptrString("a fox"), WillContinue: true},
			internal.APIPartialArg{JSONPath: "$.prompt", StringValue: ptrString("")},
		)
		want := `{"destination":{"to":"board"},"items":[{"name":"a"}],"options":{},"prompt":"a fox"}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should handle nested empty objects and empty objects inside arrays terminated with {}", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.nested.empty{}"},
			internal.APIPartialArg{JSONPath: "$.nested{}"},
			internal.APIPartialArg{JSONPath: "$.items[0]{}"},
			internal.APIPartialArg{JSONPath: "$.items[1]{}"},
			internal.APIPartialArg{JSONPath: "$.items[]"},
		)
		want := `{"nested":{"empty":{}},"items":[{},{}]}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

	t.Run("should not strip {} from paths that carry a value", func(t *testing.T) {
		finalJSON, text, _ := accumulatePartialArgs(t,
			internal.APIPartialArg{JSONPath: "$.key{}", StringValue: ptrString("a")},
		)
		want := `{"key{}":"a"}`
		if finalJSON != want || text != want {
			t.Errorf("got finalJSON=%q text=%q, want %q", finalJSON, text, want)
		}
	})

}
