package tools

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func view(typ, id, name string) ToolView {
	return ToolView{Type: typ, ID: id, Name: name}
}

func TestPrepareTools_Empty(t *testing.T) {
	out, cfg, w, err := PrepareTools(nil, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	if out != nil || cfg != nil || w != nil {
		t.Errorf("empty input: got %v %v %v, want nil", out, cfg, w)
	}
}

func TestPrepareTools_FunctionTool_BasicShape(t *testing.T) {
	in := []ToolView{view("function", "", "get_weather")}
	in[0].Description = "Get the weather"
	in[0].InputSchema = map[string]any{
		"type":       "object",
		"properties": map[string]any{"city": map[string]any{"type": "string"}},
	}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 {
		t.Fatalf("out = %d, want 1", len(out))
	}
	body := out[0].Body
	if body == nil {
		t.Fatal("body is nil")
	}
	decls, ok := body["functionDeclarations"].([]map[string]any)
	if !ok || len(decls) != 1 {
		t.Fatalf("functionDeclarations: got %+v", body)
	}
	d := decls[0]
	if d["name"] != "get_weather" {
		t.Errorf("name = %v", d["name"])
	}
	if d["description"] != "Get the weather" {
		t.Errorf("description = %v", d["description"])
	}
	// Native JSON Schema is emitted under parametersJsonSchema, not OpenAPI parameters.
	if _, ok := d["parameters"]; ok {
		t.Errorf("legacy parameters key present, want parametersJsonSchema only: %+v", d)
	}
	params, ok := d["parametersJsonSchema"].(map[string]any)
	if !ok {
		t.Fatalf("parametersJsonSchema: got %T", d["parametersJsonSchema"])
	}
	if params["type"] != "object" {
		t.Errorf("parametersJsonSchema.type = %v, want object", params["type"])
	}
}

func TestPrepareTools_GoogleSearch_Empty(t *testing.T) {
	in := []ToolView{view("provider", "google.google_search", "google_search")}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	if out[0].Body["googleSearch"] == nil {
		t.Errorf("googleSearch key missing: %+v", out[0].Body)
	}
}

func TestPrepareTools_GoogleSearch_WithArgs(t *testing.T) {
	in := []ToolView{{
		Type: "provider", ID: "google.google_search", Name: "google_search",
		ArgsSchema: GoogleSearchArgs{
			SearchTypes: &GoogleSearchTypes{
				WebSearch:   map[string]any{"mode": "MODE_UNSPECIFIED"},
				ImageSearch: map[string]any{"mode": "MODE_UNSPECIFIED"},
			},
			TimeRangeFilter: &TimeRangeFilter{StartTime: "2024-01-01T00:00:00Z", EndTime: "2024-12-31T23:59:59Z"},
		},
	}}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	gs, ok := out[0].Body["googleSearch"].(map[string]any)
	if !ok {
		t.Fatalf("googleSearch: %+v", out[0].Body)
	}
	if _, ok := gs["searchTypes"]; !ok {
		t.Errorf("searchTypes missing")
	}
	if _, ok := gs["timeRangeFilter"]; !ok {
		t.Errorf("timeRangeFilter missing")
	}
}

func TestPrepareTools_MixedTools_Gemini3_HasIncludeServerSide(t *testing.T) {
	in := []ToolView{
		view("provider", "google.google_search", "google_search"),
		view("function", "", "get_weather"),
	}
	out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-3-pro-preview"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 2 {
		t.Errorf("out = %d, want 2", len(out))
	}
	if cfg == nil || cfg.IncludeServerSideToolInvocations == nil || !*cfg.IncludeServerSideToolInvocations {
		t.Errorf("expected includeServerSideToolInvocations=true on Gemini 3 mixed, got %+v", cfg)
	}
	if w != nil {
		t.Errorf("expected no warnings on Gemini 3, got %+v", w)
	}
}

func TestPrepareTools_MixedTools_PreGemini3_Warning(t *testing.T) {
	in := []ToolView{
		view("provider", "google.google_search", "google_search"),
		view("function", "", "get_weather"),
	}
	out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	// Pre-Gemini 3: function tools are dropped, only provider tool is emitted.
	if len(out) != 1 {
		t.Errorf("out = %d, want 1 (function tools dropped)", len(out))
	}
	if cfg != nil {
		t.Errorf("cfg: got %+v, want nil", cfg)
	}
	if len(w) == 0 || w[0].Type != "unsupported" {
		t.Errorf("expected unsupported warning, got %+v", w)
	}
}

func TestPrepareTools_ToolChoice_Mapping(t *testing.T) {
	cases := []struct {
		name      string
		choice    *ToolChoiceView
		anyStrict bool
		wantMode  string
	}{
		{"nil choice, no strict", nil, false, ""},
		{"nil choice, strict", nil, true, "VALIDATED"},
		{"auto", &ToolChoiceView{Type: "auto"}, false, "AUTO"},
		{"auto+strict", &ToolChoiceView{Type: "auto"}, true, "VALIDATED"},
		{"none", &ToolChoiceView{Type: "none"}, false, "NONE"},
		{"none+strict", &ToolChoiceView{Type: "none"}, true, "NONE"},
		{"required", &ToolChoiceView{Type: "required"}, false, "ANY"},
		{"required+strict", &ToolChoiceView{Type: "required"}, true, "ANY"},
		{"tool", &ToolChoiceView{Type: "tool", ToolName: "f"}, false, "ANY"},
		{"tool+strict", &ToolChoiceView{Type: "tool", ToolName: "f"}, true, "ANY"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mode, allowed := toolChoiceToMode(tc.choice, tc.anyStrict, false)
			if mode != tc.wantMode {
				t.Errorf("mode = %q, want %q", mode, tc.wantMode)
			}
			if tc.choice != nil && tc.choice.Type == "tool" && len(allowed) != 1 {
				t.Errorf("allowed = %v, want 1 entry", allowed)
			}
		})
	}
}

func TestPrepareTools_VertexRagStore_NonVertex_Warning(t *testing.T) {
	in := []ToolView{view("provider", "google.vertex_rag_store", "vertex_rag_store")}
	in[0].ArgsSchema = VertexRagStoreArgs{RagCorpus: "projects/p/locations/l/ragCorpora/c", TopK: intPtr(5)}
	_, _, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro", IsVertexProvider: false})
	if err != nil {
		t.Fatal(err)
	}
	if len(w) == 0 || w[0].Feature != "vertexRagStore" {
		t.Errorf("expected vertexRagStore warning, got %+v", w)
	}
}

func TestPrepareTools_VertexRagStore_Vertex_OK(t *testing.T) {
	in := []ToolView{view("provider", "google.vertex_rag_store", "vertex_rag_store")}
	in[0].ArgsSchema = VertexRagStoreArgs{RagCorpus: "projects/p/locations/l/ragCorpora/c", TopK: intPtr(5)}
	out, _, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro", IsVertexProvider: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(w) != 0 {
		t.Errorf("expected no warnings, got %+v", w)
	}
	retrieval, ok := out[0].Body["retrieval"].(map[string]any)
	if !ok {
		t.Fatalf("retrieval: %+v", out[0].Body)
	}
	vrs, ok := retrieval["vertex_rag_store"].(map[string]any)
	if !ok {
		t.Fatalf("vertex_rag_store: %+v", retrieval)
	}
	resources, ok := vrs["rag_resources"].(map[string]any)
	if !ok || resources["rag_corpus"] != "projects/p/locations/l/ragCorpora/c" {
		t.Errorf("rag_corpus: %+v", resources)
	}
	if vrs["similarity_top_k"].(int) != 5 {
		t.Errorf("similarity_top_k: %v", vrs["similarity_top_k"])
	}
}

func TestPrepareTools_StreamFunctionCallArguments_VertexStreaming(t *testing.T) {
	t1 := view("function", "", "f1")
	tt := true
	in := []ToolView{t1}
	_, cfg, _, err := PrepareTools(in, PrepareToolsOpts{
		ModelID: "gemini-2.5-pro", IsVertexProvider: true, IsStreaming: true,
		StreamFunctionCallArguments: &tt,
	})
	if err != nil {
		t.Fatal(err)
	}
	if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.StreamFunctionCallArguments == nil || !*cfg.FunctionCallingConfig.StreamFunctionCallArguments {
		t.Errorf("expected streamFunctionCallArguments=true, got %+v", cfg)
	}
}

func TestPrepareTools_StreamFunctionCallArguments_NonVertex_Warning(t *testing.T) {
	tt := true
	in := []ToolView{view("function", "", "f1")}
	_, _, w, err := PrepareTools(in, PrepareToolsOpts{
		ModelID: "gemini-2.5-pro", IsVertexProvider: false,
		StreamFunctionCallArguments: &tt,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(w) == 0 || w[0].Feature != "streamFunctionCallArguments" {
		t.Errorf("expected streamFunctionCallArguments warning, got %+v", w)
	}
}

func TestPrepareTools_FileSearch_WithArgs(t *testing.T) {
	in := []ToolView{view("provider", "google.file_search", "file_search")}
	in[0].ArgsSchema = FileSearchArgs{
		FileSearchStoreNames: []string{"storeA", "storeB"},
		TopK:                 intPtr(10),
		MetadataFilter:       "key=value",
	}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	fs, ok := out[0].Body["fileSearch"].(map[string]any)
	if !ok {
		t.Fatalf("fileSearch: %+v", out[0].Body)
	}
	stores, ok := fs["fileSearchStoreNames"].([]string)
	if !ok || len(stores) != 2 {
		t.Errorf("fileSearchStoreNames: %+v", fs["fileSearchStoreNames"])
	}
	if fs["topK"].(int) != 10 {
		t.Errorf("topK: %v", fs["topK"])
	}
	if fs["metadataFilter"] != "key=value" {
		t.Errorf("metadataFilter: %v", fs["metadataFilter"])
	}
}

func TestPrepareTools_UnknownProviderTool_Passthrough(t *testing.T) {
	in := []ToolView{{
		Type: "provider", ID: "google.custom_thing", Name: "custom_thing",
		ArgsSchema: map[string]any{"foo": "bar"},
	}}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	if out[0].Body["custom_thing"] == nil {
		t.Errorf("expected passthrough custom_thing, got %+v", out[0].Body)
	}
}

func TestPrepareTools_JSONMarshalStable(t *testing.T) {
	in := []ToolView{view("provider", "google.url_context", "url_context")}
	out, _, _, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.5-pro"})
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(out[0].Body)
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != `{"urlContext":{}}` {
		t.Errorf("got %s", b)
	}
}

func intPtr(n int) *int { return &n }

// ---- Tool factory output tests ----

func TestTools_GoogleSearch_Default(t *testing.T) {
	got := tools.GoogleSearch()
	if got.ID != "google.google_search" {
		t.Errorf("ID = %q, want google.google_search", got.ID)
	}
	if got.Name != "google_search" {
		t.Errorf("Name = %q, want google_search", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
	if got.ArgsSchema != nil {
		t.Errorf("ArgsSchema = %v, want nil", got.ArgsSchema)
	}
}

func TestTools_GoogleSearch_WithArgs(t *testing.T) {
	ts := &GoogleSearchTypes{WebSearch: map[string]any{"mode": "MODE_UNSPECIFIED"}}
	tr := &TimeRangeFilter{StartTime: "2024-01-01T00:00:00Z"}
	got := tools.GoogleSearch(GoogleSearchArgs{SearchTypes: ts, TimeRangeFilter: tr})
	if got.ID != "google.google_search" {
		t.Errorf("ID = %q", got.ID)
	}
	args, ok := got.ArgsSchema.(GoogleSearchArgs)
	if !ok {
		t.Fatalf("ArgsSchema type = %T, want GoogleSearchArgs", got.ArgsSchema)
	}
	if args.SearchTypes == nil || args.SearchTypes.WebSearch == nil {
		t.Errorf("SearchTypes missing")
	}
	if args.TimeRangeFilter == nil {
		t.Errorf("TimeRangeFilter missing")
	}
}

func TestTools_EnterpriseWebSearch(t *testing.T) {
	got := tools.EnterpriseWebSearch()
	if got.ID != "google.enterprise_web_search" {
		t.Errorf("ID = %q, want google.enterprise_web_search", got.ID)
	}
	if got.Name != "enterprise_web_search" {
		t.Errorf("Name = %q, want enterprise_web_search", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
	if got.ArgsSchema != nil {
		t.Errorf("ArgsSchema = %v, want nil", got.ArgsSchema)
	}
}

func TestTools_GoogleMaps(t *testing.T) {
	got := tools.GoogleMaps()
	if got.ID != "google.google_maps" {
		t.Errorf("ID = %q, want google.google_maps", got.ID)
	}
	if got.Name != "google_maps" {
		t.Errorf("Name = %q, want google_maps", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
}

func TestTools_UrlContext(t *testing.T) {
	got := tools.UrlContext()
	if got.ID != "google.url_context" {
		t.Errorf("ID = %q, want google.url_context", got.ID)
	}
	if got.Name != "url_context" {
		t.Errorf("Name = %q, want url_context", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
}

func TestTools_FileSearch_Default(t *testing.T) {
	got := tools.FileSearch(FileSearchArgs{})
	if got.ID != "google.file_search" {
		t.Errorf("ID = %q, want google.file_search", got.ID)
	}
	if got.Name != "file_search" {
		t.Errorf("Name = %q, want file_search", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
}

func TestTools_FileSearch_WithArgs(t *testing.T) {
	k := 10
	got := tools.FileSearch(FileSearchArgs{
		FileSearchStoreNames: []string{"store-a", "store-b"},
		TopK:                 &k,
		MetadataFilter:       "key=value",
	})
	args, ok := got.ArgsSchema.(FileSearchArgs)
	if !ok {
		t.Fatalf("ArgsSchema type = %T, want FileSearchArgs", got.ArgsSchema)
	}
	if len(args.FileSearchStoreNames) != 2 {
		t.Errorf("FileSearchStoreNames = %v, want 2 entries", args.FileSearchStoreNames)
	}
	if args.TopK == nil || *args.TopK != 10 {
		t.Errorf("TopK = %v", args.TopK)
	}
	if args.MetadataFilter != "key=value" {
		t.Errorf("MetadataFilter = %q", args.MetadataFilter)
	}
}

func TestTools_CodeExecution(t *testing.T) {
	got := tools.CodeExecution()
	if got.ID != "google.code_execution" {
		t.Errorf("ID = %q, want google.code_execution", got.ID)
	}
	if got.Name != "code_execution" {
		t.Errorf("Name = %q, want code_execution", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
}

func TestTools_VertexRagStore_Default(t *testing.T) {
	got := tools.VertexRagStore(VertexRagStoreArgs{})
	if got.ID != "google.vertex_rag_store" {
		t.Errorf("ID = %q, want google.vertex_rag_store", got.ID)
	}
	if got.Name != "vertex_rag_store" {
		t.Errorf("Name = %q, want vertex_rag_store", got.Name)
	}
	if got.Type != "provider" {
		t.Errorf("Type = %q, want provider", got.Type)
	}
}

func TestTools_VertexRagStore_WithArgs(t *testing.T) {
	k := 5
	got := tools.VertexRagStore(VertexRagStoreArgs{
		RagCorpus: "projects/p/locations/l/ragCorpora/c",
		TopK:      &k,
	})
	args, ok := got.ArgsSchema.(VertexRagStoreArgs)
	if !ok {
		t.Fatalf("ArgsSchema type = %T, want VertexRagStoreArgs", got.ArgsSchema)
	}
	if args.RagCorpus != "projects/p/locations/l/ragCorpora/c" {
		t.Errorf("RagCorpus = %q", args.RagCorpus)
	}
	if args.TopK == nil || *args.TopK != 5 {
		t.Errorf("TopK = %v", args.TopK)
	}
}

func TestTools_Build(t *testing.T) {
	tf := tools.Build()
	// Verify each factory is non-nil and returns the correct tool.
	if got := tf.GoogleSearch(); got.ID != "google.google_search" {
		t.Errorf("GoogleSearch: ID = %q", got.ID)
	}
	if got := tf.EnterpriseWebSearch(); got.ID != "google.enterprise_web_search" {
		t.Errorf("EnterpriseWebSearch: ID = %q", got.ID)
	}
	if got := tf.GoogleMaps(); got.ID != "google.google_maps" {
		t.Errorf("GoogleMaps: ID = %q", got.ID)
	}
	if got := tf.UrlContext(); got.ID != "google.url_context" {
		t.Errorf("UrlContext: ID = %q", got.ID)
	}
	if got := tf.FileSearch(FileSearchArgs{}); got.ID != "google.file_search" {
		t.Errorf("FileSearch: ID = %q", got.ID)
	}
	if got := tf.CodeExecution(); got.ID != "google.code_execution" {
		t.Errorf("CodeExecution: ID = %q", got.ID)
	}
	if got := tf.VertexRagStore(VertexRagStoreArgs{}); got.ID != "google.vertex_rag_store" {
		t.Errorf("VertexRagStore: ID = %q", got.ID)
	}
}

func boolPtr(b bool) *bool { return &b }

func TestPrepareTools_ForcedToolChoice_StrictTools_UseANY(t *testing.T) {
	strictTool := view("function", "", "strict_fn")
	strictTool.Strict = boolPtr(true)
	plainTool := view("function", "", "plain_fn")

	// Named choice for non-strict tool while another tool has strict: true.
	out, cfg, _, err := PrepareTools([]ToolView{strictTool, plainTool}, PrepareToolsOpts{
		ModelID:    "gemini-3-flash-preview",
		ToolChoice: &ToolChoiceView{Type: "tool", ToolName: "plain_fn"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || cfg == nil || cfg.FunctionCallingConfig == nil {
		t.Fatalf("unexpected out/cfg: %+v / %+v", out, cfg)
	}
	if cfg.FunctionCallingConfig.Mode != "ANY" {
		t.Errorf("named tool choice with strict sibling: mode = %q, want ANY", cfg.FunctionCallingConfig.Mode)
	}
	if !reflect.DeepEqual(cfg.FunctionCallingConfig.AllowedFunctionNames, []string{"plain_fn"}) {
		t.Errorf("allowedFunctionNames = %v, want [plain_fn]", cfg.FunctionCallingConfig.AllowedFunctionNames)
	}

	// Required choice on the strict tool itself must still be ANY.
	_, cfg, _, err = PrepareTools([]ToolView{strictTool}, PrepareToolsOpts{
		ModelID:    "gemini-3-flash-preview",
		ToolChoice: &ToolChoiceView{Type: "required"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.Mode != "ANY" {
		t.Errorf("required with strict tool: cfg = %+v, want mode ANY", cfg)
	}

	// Auto / nil choice keeps VALIDATED for strict tools.
	for _, choice := range []*ToolChoiceView{nil, {Type: "auto"}} {
		_, cfg, _, err = PrepareTools([]ToolView{strictTool}, PrepareToolsOpts{
			ModelID:    "gemini-3-flash-preview",
			ToolChoice: choice,
		})
		if err != nil {
			t.Fatal(err)
		}
		if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.Mode != "VALIDATED" {
			t.Errorf("auto/nil with strict tool: cfg = %+v, want mode VALIDATED", cfg)
		}
	}

	// Mixed Gemini 3: auto stays VALIDATED, required/tool become ANY.
	mixedTools := []ToolView{view("provider", "google.google_search", "google_search"), strictTool}
	for _, tc := range []struct {
		choice    *ToolChoiceView
		wantMode  string
		wantNames []string
	}{
		{nil, "VALIDATED", nil},
		{&ToolChoiceView{Type: "auto"}, "VALIDATED", nil},
		{&ToolChoiceView{Type: "required"}, "ANY", nil},
		{&ToolChoiceView{Type: "tool", ToolName: "strict_fn"}, "ANY", []string{"strict_fn"}},
	} {
		_, cfg, _, err = PrepareTools(mixedTools, PrepareToolsOpts{
			ModelID:    "gemini-3-flash-preview",
			ToolChoice: tc.choice,
		})
		if err != nil {
			t.Fatal(err)
		}
		if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.Mode != tc.wantMode {
			t.Fatalf("mixed choice %+v: cfg = %+v, want mode %s", tc.choice, cfg, tc.wantMode)
		}
		if !reflect.DeepEqual(cfg.FunctionCallingConfig.AllowedFunctionNames, tc.wantNames) {
			t.Errorf("mixed choice %+v: allowed = %v, want %v", tc.choice, cfg.FunctionCallingConfig.AllowedFunctionNames, tc.wantNames)
		}
		if cfg.IncludeServerSideToolInvocations == nil || !*cfg.IncludeServerSideToolInvocations {
			t.Errorf("mixed Gemini 3 non-Vertex: expected includeServerSideToolInvocations=true, got %+v", cfg)
		}
	}
}

func TestPrepareTools_ToolChoiceNone_OmitsProviderTools(t *testing.T) {
	providerIDs := []string{
		"google.google_search",
		"google.enterprise_web_search",
		"google.url_context",
		"google.code_execution",
		"google.file_search",
		"google.vertex_rag_store",
		"google.google_maps",
		"google.unknown",
	}

	for _, id := range providerIDs {
		for _, modelID := range []string{"gemini-2.5-flash", "gemini-3-flash-preview", "gemini-4-argon"} {
			for _, isVertex := range []bool{false, true} {
				in := []ToolView{view("provider", id, "disabled")}
				out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{
					ModelID:          modelID,
					ToolChoice:       &ToolChoiceView{Type: "none"},
					IsVertexProvider: isVertex,
				})
				if err != nil {
					t.Fatalf("%s/%s: unexpected err: %v", id, modelID, err)
				}
				if out != nil || cfg != nil || len(w) != 0 {
					t.Errorf("provider-only %s on %s (vertex=%v) with none: got out=%+v cfg=%+v w=%+v, want all nil/empty",
						id, modelID, isVertex, out, cfg, w)
				}
			}
		}
	}

	// Mixed function + provider tools with none: keep function declarations for
	// history, drop all provider tools, use mode NONE, no includeServerSideToolInvocations.
	in := []ToolView{
		view("provider", "google.file_search", "file_search"),
		view("provider", "google.google_search", "google_search"),
		{Type: "provider", ID: "google.url_context", Name: "url_context"},
		view("function", "", "lookup"),
		// Provider tool detected via google. ID heuristic even when Type is empty.
		{Type: "", ID: "google.code_execution", Name: "code_execution"},
	}
	in[3].InputSchema = map[string]any{"type": "object", "properties": map[string]any{}}
	for _, modelID := range []string{"gemini-2.5-flash", "gemini-3-flash-preview", "gemini-4-carbon", "au.gemini-3.5-flash"} {
		out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{
			ModelID:    modelID,
			ToolChoice: &ToolChoiceView{Type: "none"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 1 {
			t.Fatalf("model %s: out = %+v, want 1 functionDeclarations entry", modelID, out)
		}
		body := out[0].Body
		if _, ok := body["functionDeclarations"]; !ok {
			t.Errorf("model %s: functionDeclarations missing: %+v", modelID, body)
		}
		for _, k := range []string{"fileSearch", "googleSearch", "urlContext", "codeExecution", "retrieval"} {
			if _, ok := body[k]; ok {
				t.Errorf("model %s: provider tool key %q present despite toolChoice none", modelID, k)
			}
		}
		if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.Mode != "NONE" {
			t.Errorf("model %s: expected functionCallingConfig.mode NONE, got %+v", modelID, cfg)
		}
		if cfg != nil && cfg.IncludeServerSideToolInvocations != nil {
			t.Errorf("model %s: includeServerSideToolInvocations must not be set with none, got %+v", modelID, cfg)
		}
		if len(w) != 0 {
			t.Errorf("model %s: unexpected warnings: %+v", modelID, w)
		}
	}

	// Control: toolChoice auto keeps provider tools.
	providerOnly := []ToolView{view("provider", "google.google_search", "google_search")}
	out, _, w, err := PrepareTools(providerOnly, PrepareToolsOpts{
		ModelID:    "gemini-3-flash-preview",
		ToolChoice: &ToolChoiceView{Type: "auto"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || out[0].Body["googleSearch"] == nil || len(w) != 0 {
		t.Errorf("toolChoice auto control: out=%+v w=%+v", out, w)
	}
}

func TestIsGemini3_ForwardCompatible(t *testing.T) {
	cases := []struct {
		id   string
		want bool
	}{
		{"gemini-3-pro-preview", true},
		{"gemini-3.1-pro-preview", true},
		{"gemini-3", true},
		{"gemini-4-argon", true},
		{"gemini-4-carbon", true},
		{"gemini-4-hydrogen", true},
		{"gemini-helium", true},
		{"gemini-flash-latest", true},
		{"gemini-flash-lite-latest", true},
		{"gemini-pro-latest", true},
		{"gemini-99-pro-preview", true},
		{"gemini-20-pro", true},
		{"gemini-3-pro-image-preview", true}, // generation is Gemini 3 even though mixed tools are excluded
		{"au.gemini-3.5-flash", true},
		{"eu.gemini-3-flash", true},
		{"models/gemini-3-pro-preview", true},
		{"GEMINI-3-PRO", true},
		{"gemini-2.5-pro", false},
		{"gemini-2.0-flash", false},
		{"gemini-1.5-flash", false},
		{"gemini-1.5-pro", false},
		{"gemini-pro", false},
		{"gemini-pro-vision", false},
		{"models/gemini-pro", false},
		{"eu.gemini-2.5-flash", false},
		{"eu.gemini-2.0-flash", false},
		{"gemini-robotics-er-1.5-preview", false},
		{"my-gemini-3-pro", false}, // not at ^, /, or . boundary
		{"gemma-3-4b-it", false},
		{"imagen-4.0-generate-001", false},
		{"nano-banana-pro-preview", false},
		{"", false},
	}
	for _, tc := range cases {
		t.Run(tc.id, func(t *testing.T) {
			if got := isGemini3(tc.id); got != tc.want {
				t.Errorf("isGemini3(%q) = %v, want %v", tc.id, got, tc.want)
			}
		})
	}
}

func TestPrepareTools_ForwardCompatibleCapabilities(t *testing.T) {
	// Unknown future generations, aliases, and regional Gemini 3+ IDs get modern tools.
	forwardModels := []string{
		"gemini-99-pro-preview",
		"gemini-4-argon",
		"gemini-4-helium",
		"gemini-helium",
		"gemini-flash-latest",
		"gemini-pro-latest",
		"au.gemini-3.5-flash",
		"models/gemini-3-flash-preview",
	}
	for _, modelID := range forwardModels {
		in := []ToolView{
			view("function", "", "getWeather"),
			view("provider", "google.google_search", "google_search"),
			view("provider", "google.enterprise_web_search", "enterprise_web_search"),
			view("provider", "google.url_context", "url_context"),
			view("provider", "google.code_execution", "code_execution"),
			view("provider", "google.file_search", "file_search"),
		}
		out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 6 {
			t.Errorf("%s: len(out) = %d, want 6 (5 provider tools + functionDeclarations): %+v", modelID, len(out), out)
		}
		if len(w) != 0 {
			t.Errorf("%s: expected no warnings, got %+v", modelID, w)
		}
		if cfg == nil || cfg.FunctionCallingConfig == nil || cfg.FunctionCallingConfig.Mode != "VALIDATED" {
			t.Errorf("%s: expected default mixed VALIDATED mode, got %+v", modelID, cfg)
		}
		if cfg == nil || cfg.IncludeServerSideToolInvocations == nil || !*cfg.IncludeServerSideToolInvocations {
			t.Errorf("%s: expected includeServerSideToolInvocations=true on non-Vertex, got %+v", modelID, cfg)
		}

		// Vertex: mixed tools supported with VALIDATED, without server-side invocation flag.
		_, vcfg, vw, err := PrepareTools(in, PrepareToolsOpts{ModelID: modelID, IsVertexProvider: true})
		if err != nil {
			t.Fatal(err)
		}
		if len(vw) != 0 || vcfg == nil || vcfg.FunctionCallingConfig == nil || vcfg.FunctionCallingConfig.Mode != "VALIDATED" {
			t.Errorf("%s (Vertex): expected VALIDATED config without warnings, got cfg=%+v w=%+v", modelID, vcfg, vw)
		}
		if vcfg != nil && vcfg.IncludeServerSideToolInvocations != nil {
			t.Errorf("%s (Vertex): includeServerSideToolInvocations should be omitted, got %+v", modelID, vcfg)
		}
	}

	// Regional Gemini 2.5 keeps Gemini 2 tools + file search but no mixed tools.
	{
		in := []ToolView{
			view("provider", "google.google_search", "google_search"),
			view("provider", "google.file_search", "file_search"),
		}
		out, _, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "eu.gemini-2.5-flash"})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 2 || len(w) != 0 {
			t.Errorf("eu.gemini-2.5-flash provider tools: out=%+v w=%+v, want 2 tools and no warnings", out, w)
		}

		mixed := append([]ToolView{view("function", "", "f")}, in...)
		mout, mcfg, mw, err := PrepareTools(mixed, PrepareToolsOpts{ModelID: "eu.gemini-2.5-flash"})
		if err != nil {
			t.Fatal(err)
		}
		if len(mout) != 2 || mcfg != nil || len(mw) == 0 || mw[0].Type != "unsupported" {
			t.Errorf("eu.gemini-2.5-flash mixed: out=%+v cfg=%+v w=%+v, want provider tools only + unsupported warning", mout, mcfg, mw)
		}
	}

	// Pre-Gemini-2 models omit Gemini 2 provider tools with unsupported warnings.
	for _, modelID := range []string{"gemini-1.5-flash", "gemini-pro", "gemini-pro-vision", "gemini-robotics-er-1.5-preview", "eu.gemini-1.5-flash"} {
		in := []ToolView{
			view("provider", "google.google_search", "google_search"),
			view("provider", "google.url_context", "url_context"),
			view("provider", "google.code_execution", "code_execution"),
			view("provider", "google.google_maps", "google_maps"),
			view("provider", "google.file_search", "file_search"),
		}
		out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 0 || cfg != nil {
			t.Errorf("%s: expected no tools emitted, got out=%+v cfg=%+v", modelID, out, cfg)
		}
		if len(w) != 5 {
			t.Fatalf("%s: expected 5 warnings, got %d (%+v)", modelID, len(w), w)
		}
		for _, warning := range w {
			if warning.Type != "unsupported" || !strings.HasPrefix(warning.Feature, "provider-defined tool google.") {
				t.Errorf("%s: unexpected warning shape: %+v", modelID, warning)
			}
		}
	}

	// Gemini 2.0 supports google_search but not file_search.
	{
		in := []ToolView{
			view("provider", "google.google_search", "google_search"),
			view("provider", "google.file_search", "file_search"),
		}
		out, _, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: "gemini-2.0-flash"})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 1 || out[0].Body["googleSearch"] == nil {
			t.Errorf("gemini-2.0-flash: out = %+v, want only googleSearch", out)
		}
		if len(w) != 1 || w[0].Type != "unsupported" {
			t.Errorf("gemini-2.0-flash: expected 1 unsupported warning for file_search, got %+v", w)
		}
	}
}

func TestPrepareTools_ImageModelExclusions(t *testing.T) {
	imageModels := []string{
		"gemini-3-pro-image-preview",
		"gemini-3.1-flash-image-preview",
		"gemini-2.5-flash-image",
		"gemini-2.5-flash-image-preview",
		"gemini-nano-banana-2.1",
		"nano-banana-pro-preview",
	}
	for _, modelID := range imageModels {
		// url_context and code_execution excluded; google_search retained.
		in := []ToolView{
			view("provider", "google.url_context", "url_context"),
			view("provider", "google.code_execution", "code_execution"),
			view("provider", "google.google_search", "google_search"),
		}
		out, cfg, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 1 || out[0].Body["googleSearch"] == nil {
			t.Errorf("%s: expected only googleSearch, got %+v", modelID, out)
		}
		if cfg != nil {
			t.Errorf("%s: expected nil toolConfig, got %+v", modelID, cfg)
		}
		if len(w) != 2 || w[0].Type != "unsupported" || w[1].Type != "unsupported" {
			t.Fatalf("%s: expected 2 unsupported warnings, got %+v", modelID, w)
		}
		if w[0].Feature != "provider-defined tool google.url_context" || w[1].Feature != "provider-defined tool google.code_execution" {
			t.Errorf("%s: unexpected warning features: %+v", modelID, w)
		}

		// Only unsupported tools -> no tools emitted.
		out, cfg, w, err = PrepareTools([]ToolView{view("provider", "google.url_context", "url_context")}, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 0 || cfg != nil || len(w) != 1 {
			t.Errorf("%s: url_context-only: out=%+v cfg=%+v w=%+v", modelID, out, cfg, w)
		}

		// Mixed function + provider tools unsupported on image models, even Gemini 3 image models.
		mixed := []ToolView{
			view("function", "", "testFunction"),
			view("provider", "google.google_search", "google_search"),
		}
		mout, mcfg, mw, err := PrepareTools(mixed, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(mout) != 1 || mout[0].Body["googleSearch"] == nil {
			t.Errorf("%s: mixed: expected googleSearch only, got %+v", modelID, mout)
		}
		if _, hasDecls := mout[0].Body["functionDeclarations"]; hasDecls {
			t.Errorf("%s: mixed: functionDeclarations must not be present", modelID)
		}
		if mcfg != nil {
			t.Errorf("%s: mixed: expected nil toolConfig, got %+v", modelID, mcfg)
		}
		if len(mw) != 1 || mw[0].Type != "unsupported" || mw[0].Feature != "combination of function and provider-defined tools" {
			t.Errorf("%s: mixed: expected 1 mixed unsupported warning, got %+v", modelID, mw)
		}
	}

	// File search follows model file-search capability on image models.
	for _, tc := range []struct {
		modelID string
		want    bool
	}{
		{"gemini-3.1-flash-image-preview", true},
		{"gemini-3-pro-image-preview", true},
		{"gemini-nano-banana-2.1", true},
		{"gemini-2.5-flash-image", true},
		{"nano-banana-pro-preview", false},
	} {
		out, _, w, err := PrepareTools([]ToolView{view("provider", "google.file_search", "file_search")}, PrepareToolsOpts{ModelID: tc.modelID})
		if err != nil {
			t.Fatal(err)
		}
		if tc.want {
			if len(out) != 1 || out[0].Body["fileSearch"] == nil || len(w) != 0 {
				t.Errorf("%s: expected fileSearch supported, got out=%+v w=%+v", tc.modelID, out, w)
			}
		} else if len(out) != 0 || len(w) != 1 || w[0].Type != "unsupported" {
			t.Errorf("%s: expected fileSearch unsupported, got out=%+v w=%+v", tc.modelID, out, w)
		}
	}

	// Non-image controls still support url_context and code_execution.
	for _, modelID := range []string{"gemini-3-pro-preview", "gemini-2.5-flash", "gemini-4-argon", "gemini-helium"} {
		in := []ToolView{
			view("provider", "google.url_context", "url_context"),
			view("provider", "google.code_execution", "code_execution"),
		}
		out, _, w, err := PrepareTools(in, PrepareToolsOpts{ModelID: modelID})
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != 2 || out[0].Body["urlContext"] == nil || out[1].Body["codeExecution"] == nil || len(w) != 0 {
			t.Errorf("%s: control: expected urlContext and codeExecution, got out=%+v w=%+v", modelID, out, w)
		}
	}
}

func TestPrepareTools_ParametersJsonSchema_PreservesNativeSchema(t *testing.T) {
	inputSchema := map[string]any{
		"type":             "object",
		"propertyOrdering": []any{"condition", "limit"},
		"properties": map[string]any{
			"condition": map[string]any{"$ref": "#/$defs/Condition"},
			"limit": map[string]any{
				"type":        "integer",
				"const":       float64(10),
				"description": "max results",
				"minimum":     float64(0),
			},
			"tags": map[string]any{
				"type":     "array",
				"minItems": float64(1),
				"maxItems": float64(5),
				"items": map[string]any{
					"type":             "object",
					"propertyOrdering": []any{"name"},
					"properties": map[string]any{
						"name": map[string]any{"type": "string", "enum": []any{"x", "y"}},
					},
				},
			},
		},
		"required": []any{"condition"},
		"$defs": map[string]any{
			"Condition": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"children": map[string]any{
						"type":  "array",
						"items": map[string]any{"$ref": "#/$defs/Condition"},
					},
				},
			},
		},
	}

	// Snapshot input via JSON round-trip to verify PrepareTools does not mutate it.
	raw, err := json.Marshal(inputSchema)
	if err != nil {
		t.Fatal(err)
	}
	var snapshot map[string]any
	if err := json.Unmarshal(raw, &snapshot); err != nil {
		t.Fatal(err)
	}

	fn := view("function", "", "search")
	fn.Description = "Search with a condition tree"
	fn.InputSchema = inputSchema

	out, _, _, err := PrepareTools([]ToolView{fn}, PrepareToolsOpts{ModelID: "gemini-2.5-flash"})
	if err != nil {
		t.Fatal(err)
	}
	decls, ok := out[0].Body["functionDeclarations"].([]map[string]any)
	if !ok || len(decls) != 1 {
		t.Fatalf("functionDeclarations: %+v", out)
	}
	decl := decls[0]
	if _, ok := decl["parameters"]; ok {
		t.Errorf("legacy parameters field present: %+v", decl)
	}
	gotSchema, ok := decl["parametersJsonSchema"].(map[string]any)
	if !ok {
		t.Fatalf("parametersJsonSchema type = %T", decl["parametersJsonSchema"])
	}
	if !reflect.DeepEqual(gotSchema, snapshot) {
		t.Errorf("parametersJsonSchema did not preserve schema verbatim:\ngot:  %#v\nwant: %#v", gotSchema, snapshot)
	}
	if !reflect.DeepEqual(inputSchema, snapshot) {
		t.Errorf("input schema was mutated by PrepareTools")
	}
}
