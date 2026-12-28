package tools

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"testing"

	anthropic "github.com/shepard-labs/go-ai-sdk/anthropic"
)

func TestPrepareToolsOptions(t *testing.T) {
	deferLoading := true
	eager := true
	prepared := PrepareTools([]anthropic.Tool{{Name: "tool"}}, anthropic.ToolOptions{DeferLoading: &deferLoading, EagerInputStreaming: &eager, AllowedCallers: []anthropic.ToolCallCaller{"caller"}})
	if prepared[0].DeferLoading == nil || !*prepared[0].DeferLoading || prepared[0].EagerInputStreaming == nil || !*prepared[0].EagerInputStreaming || prepared[0].AllowedCallers[0] != "caller" {
		t.Fatalf("prepared = %#v", prepared[0])
	}
}

func TestProviderToolConstructors(t *testing.T) {
	max := 10
	zoom := true
	tests := []anthropic.Tool{
		Bash_20241022(),
		Bash_20250124(),
		CodeExecution_20250522(),
		CodeExecution_20250825(),
		CodeExecution_20260120(),
		Computer_20251124(800, 600, 1, zoom),
		TextEditor_20250728(&max),
		Memory_20250818(),
		WebFetch_20260209(&max, []string{"example.com"}, nil, &anthropic.CitationsConfig{Enabled: true}, &max),
		WebSearch_20260209(&max, nil, []string{"blocked.com"}, &anthropic.UserLocation{Country: "US"}),
		ToolSearchRegex_20251119(),
		ToolSearchBm25_20251119(),
		Advisor_20260301("claude", &max, &anthropic.CachingConfig{Enabled: true}),
	}
	for _, tool := range tests {
		if tool.ID == "" || tool.Name == "" || !tool.ProviderExecuted {
			t.Fatalf("tool = %#v", tool)
		}
	}
	if *tests[5].EnableZoom != true || *tests[6].MaxCharacters != 10 || tests[8].AllowedDomains[0] != "example.com" || tests[12].AdvisorModel != "claude" {
		t.Fatalf("tools = %#v", tests)
	}
}

func TestWebToolAllowedCallers(t *testing.T) {
	max := 10
	useCache := true
	callers := []anthropic.ToolCallCaller{"direct", "code"}

	factories := []struct {
		name        string
		withCallers func([]anthropic.ToolCallCaller) anthropic.Tool
	}{
		{"WebFetch_20250910", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20250910(&max, []string{"example.com"}, nil, nil, &max, c...)
		}},
		{"WebFetch_20260209", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260209(&max, []string{"example.com"}, nil, nil, &max, c...)
		}},
		{"WebFetch_20260318", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260318(&max, []string{"example.com"}, nil, nil, &max, &useCache, "excluded", c...)
		}},
		{"WebSearch_20250305", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20250305(&max, []string{"example.com"}, nil, nil, c...)
		}},
		{"WebSearch_20260209", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20260209(&max, []string{"example.com"}, nil, nil, c...)
		}},
		{"WebSearch_20260318", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20260318(&max, []string{"example.com"}, nil, nil, "excluded", c...)
		}},
	}

	for _, f := range factories {
		t.Run(f.name, func(t *testing.T) {
			withCallers := f.withCallers(callers)
			if !reflect.DeepEqual(withCallers.AllowedCallers, callers) {
				t.Fatalf("AllowedCallers = %#v, want %#v", withCallers.AllowedCallers, callers)
			}
			if withCallers.MaxUses == nil || *withCallers.MaxUses != max || withCallers.AllowedDomains[0] != "example.com" {
				t.Fatalf("existing params shifted: %#v", withCallers)
			}
			if strings.HasSuffix(f.name, "20260318") {
				if withCallers.ResponseInclusion != "excluded" {
					t.Fatalf("ResponseInclusion = %q, want %q", withCallers.ResponseInclusion, "excluded")
				}
				if strings.HasPrefix(f.name, "WebFetch") && (withCallers.UseCache == nil || !*withCallers.UseCache) {
					t.Fatalf("UseCache = %#v, want true", withCallers.UseCache)
				}
			}

			data, err := json.Marshal(withCallers)
			if err != nil {
				t.Fatal(err)
			}
			var wire map[string]any
			if err := json.Unmarshal(data, &wire); err != nil {
				t.Fatal(err)
			}
			gotCallers, ok := wire["allowed_callers"].([]any)
			if !ok || len(gotCallers) != len(callers) || gotCallers[0] != "direct" || gotCallers[1] != "code" {
				t.Fatalf("wire allowed_callers = %#v, want %v", wire["allowed_callers"], callers)
			}

			withoutCallers := f.withCallers(nil)
			if withoutCallers.AllowedCallers != nil {
				t.Fatalf("nil AllowedCallers = %#v, want nil", withoutCallers.AllowedCallers)
			}
			data, err = json.Marshal(withoutCallers)
			if err != nil {
				t.Fatal(err)
			}
			wire = nil
			if err := json.Unmarshal(data, &wire); err != nil {
				t.Fatal(err)
			}
			if _, ok := wire["allowed_callers"]; ok {
				t.Fatalf("wire should omit allowed_callers when nil, got %s", data)
			}
		})
	}
}

type fetcherFunc func(*http.Request) (*http.Response, error)

func (f fetcherFunc) Do(req *http.Request) (*http.Response, error) { return f(req) }

func TestWebToolAllowedCallersBetaHeader(t *testing.T) {
	factories := []func([]anthropic.ToolCallCaller) anthropic.Tool{
		func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20250910(nil, nil, nil, nil, nil, c...)
		},
		func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260209(nil, nil, nil, nil, nil, c...)
		},
		func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260318(nil, nil, nil, nil, nil, nil, "", c...)
		},
		func(c []anthropic.ToolCallCaller) anthropic.Tool { return WebSearch_20250305(nil, nil, nil, nil, c...) },
		func(c []anthropic.ToolCallCaller) anthropic.Tool { return WebSearch_20260209(nil, nil, nil, nil, c...) },
		func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20260318(nil, nil, nil, nil, "", c...)
		},
	}

	for _, makeTool := range factories {
		for _, tc := range []struct {
			name    string
			callers []anthropic.ToolCallCaller
			want    bool
		}{
			{"with allowedCallers", []anthropic.ToolCallCaller{"code"}, true},
			{"without allowedCallers", nil, false},
		} {
			t.Run(makeTool(nil).ID+"/"+tc.name, func(t *testing.T) {
				var betaHeaders []string
				var wireBody struct {
					Tools []map[string]any `json:"tools"`
				}
				fetcher := fetcherFunc(func(req *http.Request) (*http.Response, error) {
					betaHeaders = req.Header.Values("anthropic-beta")
					rawBody, err := io.ReadAll(req.Body)
					if err != nil {
						return nil, err
					}
					if err := json.Unmarshal(rawBody, &wireBody); err != nil {
						return nil, err
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{"application/json"}},
						Body:       io.NopCloser(strings.NewReader(`{"id":"msg_1","model":"claude-3-haiku-20240307","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)),
					}, nil
				})
				model := anthropic.CreateAnthropic(anthropic.ProviderSettings{APIKey: "key", BaseURL: "https://example.test", Fetch: fetcher}).Model("claude-3-haiku-20240307")
				_, err := model.DoGenerate(context.Background(), anthropic.GenerateOptions{
					MaxTokens: 10,
					Tools:     []anthropic.Tool{makeTool(tc.callers)},
				})
				if err != nil {
					t.Fatal(err)
				}
				hasAdvanced := slices.Contains(betaHeaders, "advanced-tool-use-2025-11-20")
				if hasAdvanced != tc.want {
					t.Fatalf("anthropic-beta = %#v, want advanced-tool-use-2025-11-20 present=%v", betaHeaders, tc.want)
				}
				if len(wireBody.Tools) != 1 {
					t.Fatalf("wire tools = %#v, want exactly 1 tool", wireBody.Tools)
				}
				gotCallers, present := wireBody.Tools[0]["allowed_callers"]
				if !tc.want {
					if present {
						t.Fatalf("wire tools[0].allowed_callers present when omitted: %#v", wireBody.Tools[0])
					}
					return
				}
				callers, ok := gotCallers.([]any)
				if !present || !ok || !reflect.DeepEqual(callers, []any{"code"}) {
					t.Fatalf("wire tools[0].allowed_callers = %#v (present=%v), want [\"code\"]", gotCallers, present)
				}
			})
		}
	}
}

func TestWebToolConstructorsBackwardCompatibleCalls(t *testing.T) {
	tools := []anthropic.Tool{
		WebFetch_20250910(nil, nil, nil, nil, nil),
		WebFetch_20260209(nil, nil, nil, nil, nil),
		WebFetch_20260318(nil, nil, nil, nil, nil, nil, ""),
		WebSearch_20250305(nil, nil, nil, nil),
		WebSearch_20260209(nil, nil, nil, nil),
		WebSearch_20260318(nil, nil, nil, nil, ""),
	}
	for _, tool := range tools {
		if tool.AllowedCallers != nil {
			t.Fatalf("%s AllowedCallers = %#v, want nil", tool.ID, tool.AllowedCallers)
		}
	}

	var nilCallers []anthropic.ToolCallCaller
	nilExpanded := []anthropic.Tool{
		WebFetch_20250910(nil, nil, nil, nil, nil, nilCallers...),
		WebFetch_20260209(nil, nil, nil, nil, nil, nilCallers...),
		WebFetch_20260318(nil, nil, nil, nil, nil, nil, "", nilCallers...),
		WebSearch_20250305(nil, nil, nil, nil, nilCallers...),
		WebSearch_20260209(nil, nil, nil, nil, nilCallers...),
		WebSearch_20260318(nil, nil, nil, nil, "", nilCallers...),
	}
	for _, tool := range nilExpanded {
		if tool.AllowedCallers != nil {
			t.Fatalf("%s AllowedCallers with nil... = %#v, want nil", tool.ID, tool.AllowedCallers)
		}
	}
}

func TestWebToolAllowedCallersDoesNotAliasInput(t *testing.T) {
	max := 10
	useCache := true
	factories := []struct {
		name string
		make func(c []anthropic.ToolCallCaller) anthropic.Tool
	}{
		{"WebFetch_20250910", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20250910(&max, nil, nil, nil, nil, c...)
		}},
		{"WebFetch_20260209", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260209(&max, nil, nil, nil, nil, c...)
		}},
		{"WebFetch_20260318", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebFetch_20260318(&max, nil, nil, nil, nil, &useCache, "", c...)
		}},
		{"WebSearch_20250305", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20250305(&max, nil, nil, nil, c...)
		}},
		{"WebSearch_20260209", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20260209(&max, nil, nil, nil, c...)
		}},
		{"WebSearch_20260318", func(c []anthropic.ToolCallCaller) anthropic.Tool {
			return WebSearch_20260318(&max, nil, nil, nil, "", c...)
		}},
	}

	for _, f := range factories {
		t.Run(f.name, func(t *testing.T) {
			callers := []anthropic.ToolCallCaller{"direct", "code"}
			tool := f.make(callers)
			callers[0] = "mutated"
			callers = append(callers[:0], "overwritten")
			if !reflect.DeepEqual(tool.AllowedCallers, []anthropic.ToolCallCaller{"direct", "code"}) {
				t.Fatalf("AllowedCallers = %#v, want [direct code]", tool.AllowedCallers)
			}
		})
	}
}

func TestToolNameMapping(t *testing.T) {
	if ToolNameMapping["anthropic.code_execution_20250522"] != "code_execution" || ToolNameMapping["anthropic.text_editor_20250728"] != "str_replace_based_edit_tool" || ToolNameMapping["anthropic.advisor_20260301"] != "advisor" {
		t.Fatalf("mapping = %#v", ToolNameMapping)
	}
}

func TestContainerIdForwarding(t *testing.T) {
	options, err := ForwardAnthropicContainerIdFromLastStep([]Step{
		{MessageMetadata: anthropic.MessageMetadata{"container": anthropic.ContainerInfo{ID: "old"}}},
		{ProviderMetadata: anthropic.ProviderMetadata{"containerID": "new"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if options.Container == nil || options.Container.ID != "new" {
		t.Fatalf("options = %#v", options)
	}
}
