package openai

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCodeInterpreterContainerUpstreamFields(t *testing.T) {
	container := &CodeInterpreterContainer{
		Type:        "auto",
		MemoryLimit: stringPtr("4g"),
		NetworkPolicy: &CodeInterpreterNetworkPolicy{
			Type:           "allowlist",
			AllowedDomains: []string{"example.com"},
			DomainSecrets: []CodeInterpreterDomainSecret{
				{Domain: "example.com", Name: "token", Value: "secret"},
			},
		},
	}
	out, err := json.Marshal(container)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		`"memory_limit":"4g"`,
		`"network_policy"`,
		`"allowed_domains":["example.com"]`,
		`"domain_secrets"`,
		`"domain":"example.com"`,
		`"name":"token"`,
		`"value":"secret"`,
	} {
		if !strings.Contains(string(out), want) {
			t.Errorf("container JSON %s missing %s", out, want)
		}
	}
}

func TestMCPArgsTunnelID(t *testing.T) {
	args := MCPArgs{ServerLabel: "srv", TunnelID: stringPtr("tun_123")}
	out, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"tunnelId":"tun_123"`) {
		t.Errorf("MCP JSON %s missing tunnelId", out)
	}
}

func TestWebSearchArgsImageFields(t *testing.T) {
	args := WebSearchArgs{
		SearchContentTypes: []string{"text", "image"},
		ImageSettings:      &WebSearchImageSettings{Caption: boolPtr(true), MaxResults: intPtr(3)},
	}
	out, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		`"searchContentTypes":["text","image"]`,
		`"imageSettings"`,
		`"caption":true`,
		`"maxResults":3`,
	} {
		if !strings.Contains(string(out), want) {
			t.Errorf("web search JSON %s missing %s", out, want)
		}
	}
}

func TestConvertedChatUpstreamToolPayloads(t *testing.T) {
	m := &openaiChatLanguageModel{modelID: "gpt-4o"}

	t.Run("webSearch converts camelCase args to chat wire fields", func(t *testing.T) {
		tools, _, err := m.convertChatTools([]Tool{{
			Type: "provider",
			ID:   "openai.webSearch",
			Args: WebSearchArgs{
				SearchContentTypes: []string{"text", "image"},
				ImageSettings:      &WebSearchImageSettings{Caption: boolPtr(true), MaxResults: intPtr(3)},
			},
		}})
		if err != nil {
			t.Fatalf("convertChatTools: %v", err)
		}
		ws := tools[0]
		// Struct Args go through a JSON round-trip in coerceArgs ([]any).
		sct, ok := ws["search_content_types"].([]any)
		if !ok || len(sct) != 2 || sct[0] != "text" || sct[1] != "image" {
			t.Errorf("search_content_types = %#v", ws["search_content_types"])
		}
		is, ok := ws["image_settings"].(map[string]any)
		if !ok || is["caption"] != true {
			t.Fatalf("image_settings = %#v", ws["image_settings"])
		}
		// Struct round-trip through coerceArgs produces float64 for maxResults.
		if is["max_results"] != float64(3) {
			t.Errorf("max_results = %#v, want 3", is["max_results"])
		}
		if _, has := ws["imageSettings"]; has {
			t.Errorf("camelCase imageSettings leaked into wire payload: %v", ws)
		}

		// Map Args with []string also convert.
		tools2, _, err := m.convertChatTools([]Tool{{
			Type: "provider",
			ID:   "openai.webSearch",
			Args: map[string]any{
				"searchContentTypes": []string{"image"},
				"imageSettings":      map[string]any{"max_results": 2},
			},
		}})
		if err != nil {
			t.Fatalf("convertChatTools map args: %v", err)
		}
		ws2 := tools2[0]
		if sct2, ok := ws2["search_content_types"].([]string); !ok || len(sct2) != 1 || sct2[0] != "image" {
			t.Errorf("map args search_content_types = %#v", ws2["search_content_types"])
		}
		if is2, ok := ws2["image_settings"].(map[string]any); !ok || is2["max_results"] != 2 {
			t.Errorf("map args image_settings = %#v", ws2["image_settings"])
		}
	})

	t.Run("mcp converts tunnelId and omits server_url when unset", func(t *testing.T) {
		tools, _, err := m.convertChatTools([]Tool{{
			Type: "provider",
			ID:   "openai.mcp",
			Args: MCPArgs{ServerLabel: "srv", TunnelID: stringPtr("tun_123")},
		}})
		if err != nil {
			t.Fatalf("convertChatTools: %v", err)
		}
		mcp := tools[0]
		if mcp["type"] != "mcp" || mcp["tunnel_id"] != "tun_123" || mcp["server_label"] != "srv" {
			t.Errorf("mcp payload = %v", mcp)
		}
		if _, has := mcp["server_url"]; has {
			t.Errorf("server_url must be omitted when unset: %v", mcp)
		}
	})
}
