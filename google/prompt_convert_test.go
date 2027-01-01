package google

import (
	"encoding/json"
	"net/url"
	"reflect"
	"strings"
	"testing"

	"github.com/shepard-labs/go-ai-sdk/google/internal"
)

func TestConvertPrompt_SystemHoisted(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			SystemMessage{Content: "be concise"},
			UserMessage{Content: []UserContent{TextContent{Text: "hello"}}},
		},
	}
	contents, system, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if system == nil {
		t.Fatal("expected system instruction, got nil")
	}
	if len(system.Parts) != 1 || system.Parts[0].Text != "be concise" {
		t.Errorf("system parts = %+v, want [be concise]", system.Parts)
	}
	if len(contents) != 1 {
		t.Fatalf("contents = %d, want 1", len(contents))
	}
	if contents[0].Role != "user" {
		t.Errorf("role = %q, want user", contents[0].Role)
	}
}

func TestConvertPrompt_SystemAfterUser_Errors(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			SystemMessage{Content: "nope"},
		},
	}
	_, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "system messages are only supported at the beginning") {
		t.Errorf("error = %v, want system-after-user message", err)
	}
}

func TestConvertPrompt_GemmaPrepend(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			SystemMessage{Content: "be terse"},
			UserMessage{Content: []UserContent{TextContent{Text: "hello"}}},
		},
	}
	contents, system, _, err := ConvertPrompt("gemma-3-4b-it", opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if system != nil {
		t.Errorf("Gemma: system = %+v, want nil", system)
	}
	if len(contents) != 1 {
		t.Fatalf("contents = %d, want 1", len(contents))
	}
	parts := contents[0].Parts
	if len(parts) < 2 {
		t.Fatalf("parts len = %d, want >= 2", len(parts))
	}
	if !strings.HasPrefix(parts[0].Text, "be terse") {
		t.Errorf("part[0] = %q, want prefix 'be terse'", parts[0].Text)
	}
	if parts[1].Text != "hello" {
		t.Errorf("part[1] = %q, want 'hello'", parts[1].Text)
	}
}

func TestConvertPrompt_ImageData(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				TextContent{Text: "what's in this image?"},
				ImageContent{Source: ImageSource{Type: "data", MediaType: "image/png", Data: "AAA="}},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 1 {
		t.Fatalf("contents = %d, want 1", len(contents))
	}
	parts := contents[0].Parts
	if len(parts) != 2 {
		t.Fatalf("parts = %d, want 2", len(parts))
	}
	if parts[1].InlineData == nil || parts[1].InlineData.MimeType != "image/png" || parts[1].InlineData.Data != "AAA=" {
		t.Errorf("image inline data = %+v, want image/png AAA=", parts[1].InlineData)
	}
}

func TestConvertPrompt_ImageURL(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				ImageContent{Source: ImageSource{Type: "url", MediaType: "image/jpeg", URL: "https://x/y.jpg"}},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[0].Parts[0]
	if p.FileData == nil || p.FileData.FileURI != "https://x/y.jpg" {
		t.Errorf("fileData = %+v, want https://x/y.jpg", p.FileData)
	}
}

func TestConvertPrompt_Audio(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				AudioContent{Source: ImageSource{Type: "data", MediaType: "audio/mp3", Data: "BBB="}},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[0].Parts[0]
	if p.InlineData == nil || p.InlineData.MimeType != "audio/mp3" {
		t.Errorf("audio inlineData = %+v", p.InlineData)
	}
}

func TestConvertPrompt_VideoURL(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				VideoContent{Source: ImageSource{Type: "url", URL: "https://youtu.be/abc123"}},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[0].Parts[0]
	if p.FileData == nil || p.FileData.FileURI != "https://youtu.be/abc123" {
		t.Errorf("video fileData = %+v", p.FileData)
	}
}

func TestConvertPrompt_FileBytes(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				FileContent{Data: []byte("hi"), MediaType: "text/plain"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[0].Parts[0]
	if p.InlineData == nil || p.InlineData.MimeType != "text/plain" {
		t.Errorf("file inlineData = %+v", p.InlineData)
	}
}

func TestConvertPrompt_FileURLString(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				FileContent{Data: "https://x/y.pdf", MediaType: "application/pdf"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[0].Parts[0]
	if p.FileData == nil || p.FileData.FileURI != "https://x/y.pdf" || p.FileData.MimeType != "application/pdf" {
		t.Errorf("expected fileData{application/pdf, https://x/y.pdf}, got %+v", p)
	}
}

func TestConvertPrompt_Reasoning(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
			AssistantMessage{Content: []AssistantContent{
				ReasoningContent{Text: "thinking...", Signature: "sig-1"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 2 {
		t.Fatalf("contents = %d, want 2", len(contents))
	}
	p := contents[1].Parts[0]
	if p.Text != "thinking..." {
		t.Errorf("text = %q, want thinking...", p.Text)
	}
	if p.Thought == nil || !*p.Thought {
		t.Errorf("thought = %v, want true", p.Thought)
	}
	if p.ThoughtSignature != "sig-1" {
		t.Errorf("thoughtSignature = %q, want sig-1", p.ThoughtSignature)
	}
}

func TestConvertPrompt_ToolCallSignatureRoundtrip(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "go"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolName:         "get_weather",
					ToolCallID:       "call-1",
					Input:            []byte(`{"city":"sf"}`),
					ProviderMetadata: ProviderMetadata{"google": map[string]any{"thoughtSignature": "sig-tool"}},
				},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[1].Parts[0]
	if p.FunctionCall == nil || p.FunctionCall.Name != "get_weather" {
		t.Fatalf("functionCall = %+v", p.FunctionCall)
	}
	if p.ThoughtSignature != "sig-tool" {
		t.Errorf("thoughtSignature = %q, want sig-tool", p.ThoughtSignature)
	}
}

func TestConvertPrompt_Gemini3_SkipSentinelInjected(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "go"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolName:   "search",
					ToolCallID: "call-1",
					Input:      []byte(`{}`),
				},
			}},
		},
	}
	contents, _, warnings, err := ConvertPrompt(ModelGemini3ProPreview, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	p := contents[1].Parts[0]
	if p.ThoughtSignature != SkipThoughtSignatureValidator {
		t.Errorf("thoughtSignature = %q, want sentinel", p.ThoughtSignature)
	}
	found := false
	for _, w := range warnings {
		if w.Feature == "thoughtSignature" {
			found = true
		}
	}
	if !found {
		t.Errorf("expected thoughtSignature warning, got %+v", warnings)
	}
}

func TestConvertPrompt_ServerToolPairing_AppendsToLastModel(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "search"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolName:         "google_search",
					ToolCallID:       "srv-1",
					Input:            []byte(`{}`),
					ProviderMetadata: ProviderMetadata{"google": map[string]any{"serverToolType": "google_search"}},
				},
			}},
			ToolMessage{
				Content: []ToolContent{
					ToolResultContent{
						ToolCallID:      "srv-1",
						Output:          ToolResultOutput{Type: "text", Value: "result"},
						ProviderOptions: ProviderOptions{"google": map[string]any{"serverToolType": "google_search"}},
					},
				},
			},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini3ProPreview, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 2 {
		t.Fatalf("contents = %d, want 2 (user, model-with-appended-tool-response)", len(contents))
	}
	if contents[1].Role != "model" {
		t.Errorf("contents[1].role = %q, want model (appended)", contents[1].Role)
	}
	if len(contents[1].Parts) != 2 {
		t.Fatalf("model content parts = %d, want 2 (call + response)", len(contents[1].Parts))
	}
	if contents[1].Parts[1].ToolResponse == nil {
		t.Errorf("expected toolResponse part appended to model content, got %+v", contents[1].Parts[1])
	}
}

func TestConvertPrompt_FunctionResponse_Legacy(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "weather?"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "weather", ToolCallID: "t1", Input: []byte(`{}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{ToolCallID: "t1", Output: ToolResultOutput{Type: "text", Value: "sunny, 70F"}},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Find the user content with the functionResponse.
	var frPart *internal.APIPart
	for _, c := range contents {
		if c.Role == "user" {
			for i, p := range c.Parts {
				if p.FunctionResponse != nil {
					frPart = &contents[len(contents)-1].Parts[i]
				}
			}
		}
	}
	if frPart == nil || frPart.FunctionResponse == nil {
		t.Fatalf("expected a functionResponse part, got %+v", contents)
	}
	if frPart.FunctionResponse.Name != "t1" {
		t.Errorf("functionResponse.name = %q, want t1", frPart.FunctionResponse.Name)
	}
}

func TestConvertPrompt_FunctionResponse_Gemini3_ContentWithImage(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "x"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "render", ToolCallID: "t2", Input: []byte(`{}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolCallID: "t2",
					Output: ToolResultOutput{
						Type: "content",
						Value: []ContentPart{
							{Text: "rendered:"},
							{InlineData: &InlineDataPart{MimeType: "image/png", Data: "PNG"}},
						},
					},
				},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini3ProPreview, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	var frPart *internal.APIPart
	for i, c := range contents {
		if c.Role == "user" {
			for j, p := range c.Parts {
				if p.FunctionResponse != nil {
					frPart = &contents[i].Parts[j]
				}
			}
		}
	}
	if frPart == nil {
		t.Fatalf("expected a functionResponse part, got %+v", contents)
	}
	if frPart.FunctionResponse.Name != "t2" {
		t.Errorf("functionResponse.name = %q, want t2", frPart.FunctionResponse.Name)
	}
	if len(frPart.FunctionResponse.Parts) != 1 {
		t.Errorf("functionResponse.parts = %d, want 1", len(frPart.FunctionResponse.Parts))
	}
	if frPart.FunctionResponse.Parts[0].InlineData == nil || frPart.FunctionResponse.Parts[0].InlineData.MimeType != "image/png" {
		t.Errorf("functionResponse.parts[0].inlineData = %+v", frPart.FunctionResponse.Parts[0].InlineData)
	}
}

func TestConvertPrompt_AssistantToolResult_Dropped(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "x"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "f", ToolCallID: "c", Input: []byte(`{}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{ToolCallID: "c", Output: ToolResultOutput{Type: "text", Value: "ok"}},
			}},
			AssistantMessage{Content: []AssistantContent{
				TextContent{Text: "got it"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// After the user-tool-result, the next "model" content should only have
	// the text part, not a tool-result.
	var lastModel *internal.APIContent
	for i := range contents {
		if contents[i].Role == "model" {
			lastModel = &contents[i]
		}
	}
	if lastModel == nil {
		t.Fatal("no model content")
	}
	for _, p := range lastModel.Parts {
		if p.FunctionResponse != nil || p.ToolResponse != nil {
			t.Errorf("assistant side: tool result must be dropped, got %+v", p)
		}
	}
}

func TestConvertPrompt_ExecutableCode(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			AssistantMessage{Content: []AssistantContent{
				ExecutableCodeContent{Language: "PYTHON", Code: "print(1)"},
				CodeExecutionResultContent{Outcome: "OUTCOME_OK", Output: "1"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	parts := contents[0].Parts
	if len(parts) != 2 {
		t.Fatalf("parts = %d, want 2", len(parts))
	}
	if parts[0].ExecutableCode == nil || parts[0].ExecutableCode.Code != "print(1)" {
		t.Errorf("executableCode = %+v", parts[0].ExecutableCode)
	}
	if parts[1].CodeExecutionResult == nil || parts[1].CodeExecutionResult.Output != "1" {
		t.Errorf("codeExecutionResult = %+v", parts[1].CodeExecutionResult)
	}
}

func TestConvertPrompt_VertexNamespace_Fallback(t *testing.T) {
	opts := GenerateOptions{
		ProviderOptions: ProviderOptions{
			"googleVertex": map[string]any{
				"responseModalities": []any{"TEXT"},
			},
		},
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "hi"}}},
		},
	}
	// When not vertex-like, vertex options are ignored.
	_, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// And we don't check GoogleOptions here; the test is just that prompt
	// conversion does not depend on provider options, so no error.
}

func TestConvertPrompt_EmptyMessages(t *testing.T) {
	contents, system, _, err := ConvertPrompt(ModelGemini35Flash, GenerateOptions{Messages: nil})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 0 {
		t.Errorf("contents = %d, want 0", len(contents))
	}
	if system != nil {
		t.Errorf("system = %+v, want nil", system)
	}
}

func TestConvertPrompt_AllUserContent(t *testing.T) {
	// Mix of Text, Image, File into a single user message.
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				TextContent{Text: "look:"},
				ImageContent{Source: ImageSource{Type: "data", MediaType: "image/jpeg", Data: "A"}},
				FileContent{Data: "https://x/y.txt"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	parts := contents[0].Parts
	if len(parts) != 3 {
		t.Errorf("parts = %d, want 3", len(parts))
	}
}

func TestConvertPrompt_CodeExecutionReplay(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "compute 2+2 and get weather"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolCallID:       "ce-1",
					ToolName:         "code_execution",
					ProviderExecuted: true,
					Input:            json.RawMessage(`{"language":"PYTHON","code":"print(2+2)"}`),
				},
				ToolCallContent{
					ToolCallID:       "fn-1",
					ToolName:         "weather",
					Input:            json.RawMessage(`{"city":"sf"}`),
					ProviderMetadata: ProviderMetadata{"google": map[string]any{"thoughtSignature": "sig-fn"}},
				},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolCallID: "ce-1",
					Output: ToolResultOutput{
						Type:  "json",
						Value: map[string]any{"outcome": "OUTCOME_OK", "output": "4\n"},
					},
				},
				ToolResultContent{
					ToolCallID: "fn-1",
					Output:     ToolResultOutput{Type: "text", Value: "sunny"},
				},
			}},
		},
	}
	contents, _, warnings, err := ConvertPromptWithOptions(ModelGemini3FlashPreview, opts, PromptConvertOptions{
		IncludeFunctionCallIDs: false,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(warnings) != 0 {
		t.Errorf("expected zero warnings, got %+v", warnings)
	}
	if len(contents) != 3 {
		t.Fatalf("contents = %d, want 3 (user, model, user)", len(contents))
	}
	modelParts := contents[1].Parts
	if len(modelParts) != 3 {
		t.Fatalf("model parts = %d, want 3 (executableCode, functionCall, codeExecutionResult), got %+v", len(modelParts), modelParts)
	}
	if modelParts[0].ExecutableCode == nil || modelParts[0].ExecutableCode.Language != "PYTHON" || modelParts[0].ExecutableCode.Code != "print(2+2)" {
		t.Errorf("part[0] = %+v, want executableCode PYTHON print(2+2)", modelParts[0])
	}
	if modelParts[0].ThoughtSignature != "" {
		t.Errorf("executableCode should not get thoughtSignature sentinel, got %q", modelParts[0].ThoughtSignature)
	}
	if modelParts[1].FunctionCall == nil || modelParts[1].FunctionCall.ID != "" || modelParts[1].FunctionCall.Name != "weather" {
		t.Errorf("part[1] = %+v, want functionCall weather without id", modelParts[1])
	}
	if modelParts[2].CodeExecutionResult == nil || modelParts[2].CodeExecutionResult.Outcome != "OUTCOME_OK" || modelParts[2].CodeExecutionResult.Output != "4\n" {
		t.Errorf("part[2] = %+v, want codeExecutionResult OUTCOME_OK", modelParts[2])
	}
	if len(contents[2].Parts) != 1 || contents[2].Parts[0].FunctionResponse == nil {
		t.Fatalf("user tool response = %+v, want single functionResponse", contents[2].Parts)
	}
	if contents[2].Parts[0].FunctionResponse.ID != "" {
		t.Errorf("Vertex functionResponse.id = %q, want empty", contents[2].Parts[0].FunctionResponse.ID)
	}
}

func TestConvertPrompt_CodeExecutionReplay_DoubleEncodedInput(t *testing.T) {
	encoded, _ := json.Marshal(`{"language":"PYTHON","code":"print(1)"}`)
	opts := GenerateOptions{
		Messages: []Message{
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{
					ToolCallID:       "ce-str",
					ToolName:         "code_execution",
					ProviderExecuted: true,
					Input:            json.RawMessage(encoded),
				},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini3FlashPreview, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(contents) != 1 || contents[0].Parts[0].ExecutableCode == nil || contents[0].Parts[0].ExecutableCode.Code != "print(1)" {
		t.Fatalf("unexpected executableCode: %+v", contents)
	}
}

func TestConvertPrompt_IncludeFunctionCallIDs(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "go"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "lookup", ToolCallID: "call-42", Input: json.RawMessage(`{"q":"x"}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{ToolCallID: "call-42", Output: ToolResultOutput{Type: "text", Value: "ok"}},
			}},
		},
	}

	devContents, _, _, err := ConvertPrompt("gemini-2.5-flash", opts)
	if err != nil {
		t.Fatalf("ConvertPrompt error: %v", err)
	}
	if devContents[1].Parts[0].FunctionCall.ID != "call-42" {
		t.Errorf("developer API functionCall.id = %q, want call-42", devContents[1].Parts[0].FunctionCall.ID)
	}
	if devContents[2].Parts[0].FunctionResponse.ID != "call-42" {
		t.Errorf("developer API functionResponse.id = %q, want call-42", devContents[2].Parts[0].FunctionResponse.ID)
	}

	vertexContents, _, _, err := ConvertPromptWithOptions("gemini-2.5-flash", opts, PromptConvertOptions{
		IncludeFunctionCallIDs: false,
	})
	if err != nil {
		t.Fatalf("ConvertPromptWithOptions error: %v", err)
	}
	if vertexContents[1].Parts[0].FunctionCall.ID != "" {
		t.Errorf("vertex functionCall.id = %q, want empty", vertexContents[1].Parts[0].FunctionCall.ID)
	}
	if vertexContents[2].Parts[0].FunctionResponse.ID != "" {
		t.Errorf("vertex functionResponse.id = %q, want empty", vertexContents[2].Parts[0].FunctionResponse.ID)
	}
}

func TestConvertPrompt_LegacyToolResultContentFiles(t *testing.T) {
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{TextContent{Text: "read pdf"}}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "read_doc", ToolCallID: "c1", Input: json.RawMessage(`{}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolCallID: "c1",
					Output: ToolResultOutput{
						Type: "content",
						Value: []ContentPart{
							{Text: "summary"},
							{InlineData: &InlineDataPart{MimeType: "application/pdf", Data: "UERG"}},
							{InlineData: &InlineDataPart{MimeType: "image/png", Data: "UE5H"}},
						},
					},
				},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt("gemini-2.5-flash", opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	parts := contents[2].Parts
	if len(parts) != 5 {
		t.Fatalf("parts = %d, want 5, got %+v", len(parts), parts)
	}
	if parts[0].FunctionResponse == nil {
		t.Errorf("parts[0] should be functionResponse, got %+v", parts[0])
	}
	if parts[1].InlineData == nil || parts[1].InlineData.MimeType != "application/pdf" || parts[1].InlineData.Data != "UERG" {
		t.Errorf("parts[1] = %+v, want pdf inlineData", parts[1])
	}
	if !strings.Contains(parts[2].Text, "returned this file as a response") {
		t.Errorf("parts[2].Text = %q, want file marker", parts[2].Text)
	}
	if parts[3].InlineData == nil || parts[3].InlineData.MimeType != "image/png" || parts[3].InlineData.Data != "UE5H" {
		t.Errorf("parts[3] = %+v, want png inlineData", parts[3])
	}
	if !strings.Contains(parts[4].Text, "returned this image as a response") {
		t.Errorf("parts[4].Text = %q, want image marker", parts[4].Text)
	}
}

func TestConvertPrompt_ToolResultErrorSemantics(t *testing.T) {
	tests := []struct {
		name      string
		output    ToolResultOutput
		wantKey   string
		wantValue any
	}{
		{
			name:      "error-text",
			output:    ToolResultOutput{Type: "error-text", Value: "boom"},
			wantKey:   "error",
			wantValue: "boom",
		},
		{
			name:      "error-json",
			output:    ToolResultOutput{Type: "error-json", Value: map[string]any{"code": "E_FAIL"}},
			wantKey:   "error",
			wantValue: map[string]any{"code": "E_FAIL"},
		},
		{
			name:      "error-json with $ref is stringified",
			output:    ToolResultOutput{Type: "error-json", Value: map[string]any{"$ref": "#/defs/Err"}},
			wantKey:   "error",
			wantValue: `{"$ref":"#/defs/Err"}`,
		},
		{
			name:      "execution-denied with reason",
			output:    ToolResultOutput{Type: "execution-denied", Reason: "blocked by policy"},
			wantKey:   "error",
			wantValue: "blocked by policy",
		},
		{
			name:      "execution-denied default message",
			output:    ToolResultOutput{Type: "execution-denied"},
			wantKey:   "error",
			wantValue: "Tool call execution denied.",
		},
		{
			name:      "json with $ref is stringified under content",
			output:    ToolResultOutput{Type: "json", Value: map[string]any{"$ref": "#/defs/Item"}},
			wantKey:   "content",
			wantValue: `{"$ref":"#/defs/Item"}`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts := GenerateOptions{
				Messages: []Message{
					ToolMessage{Content: []ToolContent{
						ToolResultContent{ToolCallID: "c1", Output: tc.output},
					}},
				},
			}
			contents, _, _, err := ConvertPrompt("gemini-2.5-flash", opts)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			var decoded map[string]any
			if err := json.Unmarshal(contents[0].Parts[0].FunctionResponse.Response, &decoded); err != nil {
				t.Fatalf("invalid response JSON: %v", err)
			}
			if len(decoded) != 1 {
				t.Errorf("response keys = %+v, want only %q", decoded, tc.wantKey)
			}
			if !reflect.DeepEqual(decoded[tc.wantKey], tc.wantValue) {
				t.Errorf("response[%q] = %#v, want %#v", tc.wantKey, decoded[tc.wantKey], tc.wantValue)
			}
		})
	}
}

func TestConvertPrompt_Gemini3_ParallelSignedFunctionCalls(t *testing.T) {
	t.Run("signed first skips sentinel on subsequent unsigned", func(t *testing.T) {
		opts := GenerateOptions{
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{
					ToolCallContent{
						ToolName:         "a",
						ToolCallID:       "1",
						Input:            json.RawMessage(`{}`),
						ProviderMetadata: ProviderMetadata{"google": map[string]any{"thoughtSignature": "sig-1"}},
					},
					TextContent{Text: "between"},
					ToolCallContent{ToolName: "b", ToolCallID: "2", Input: json.RawMessage(`{}`)},
					ToolCallContent{ToolName: "c", ToolCallID: "3", Input: json.RawMessage(`{}`)},
				}},
			},
		}
		contents, _, warnings, err := ConvertPrompt(ModelGemini3FlashPreview, opts)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(warnings) != 0 {
			t.Errorf("expected no warnings for valid parallel call turn, got %+v", warnings)
		}
		parts := contents[0].Parts
		if parts[0].ThoughtSignature != "sig-1" {
			t.Errorf("part[0].sig = %q, want sig-1", parts[0].ThoughtSignature)
		}
		if parts[2].ThoughtSignature != "" || parts[3].ThoughtSignature != "" {
			t.Errorf("subsequent parallel calls should stay unsigned, got %q and %q", parts[2].ThoughtSignature, parts[3].ThoughtSignature)
		}
	})

	t.Run("signed server tool call does not seed flag", func(t *testing.T) {
		opts := GenerateOptions{
			Messages: []Message{
				AssistantMessage{Content: []AssistantContent{
					ToolCallContent{
						ToolName:   "google_search",
						ToolCallID: "srv-1",
						Input:      json.RawMessage(`{}`),
						ProviderMetadata: ProviderMetadata{"google": map[string]any{
							"serverToolType":   "google_search",
							"thoughtSignature": "sig-srv",
						}},
					},
					ToolCallContent{ToolName: "fn", ToolCallID: "fn-1", Input: json.RawMessage(`{}`)},
				}},
			},
		}
		contents, _, warnings, err := ConvertPrompt(ModelGemini3FlashPreview, opts)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if contents[0].Parts[1].ThoughtSignature != SkipThoughtSignatureValidator {
			t.Errorf("unsigned function call after signed server call should get sentinel, got %q", contents[0].Parts[1].ThoughtSignature)
		}
		if len(warnings) != 1 || warnings[0].Feature != "thoughtSignature" {
			t.Errorf("expected 1 thoughtSignature warning, got %+v", warnings)
		}
	})
}

func TestConvertPrompt_GCSURIUnescaped(t *testing.T) {
	rawGCS := "gs://my-bucket/folder/My File.pdf"
	parsed, err := url.Parse(rawGCS)
	if err != nil {
		t.Fatalf("url.Parse failed: %v", err)
	}
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				FileContent{Data: parsed, MediaType: "application/pdf"},
				FileContent{Data: rawGCS, MediaType: "application/pdf"},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini35Flash, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for i, p := range contents[0].Parts {
		if p.FileData == nil || p.FileData.FileURI != rawGCS {
			t.Errorf("part[%d].fileData = %+v, want %q", i, p.FileData, rawGCS)
		}
	}
}

func TestConvertPrompt_ToolResultFileData_GCSAndFilesAPI(t *testing.T) {
	filesURI := "https://generativelanguage.googleapis.com/v1beta/files/abc123"
	gcsURI := "gs://my-bucket/dir/My Doc.pdf"
	opts := GenerateOptions{
		Messages: []Message{
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolCallID: "t1",
					Output: ToolResultOutput{
						Type: "content",
						Value: []ContentPart{
							{FileData: &FileDataPart{MimeType: "application/pdf", FileURI: filesURI}},
							{FileData: &FileDataPart{MimeType: "application/pdf", FileURI: gcsURI}},
							{FileData: &FileDataPart{MimeType: "application/zip", FileURI: gcsURI}},
						},
					},
				},
			}},
		},
	}

	// Developer API: accepts Google Files API, stringifies gs://.
	devContents, _, _, err := ConvertPromptWithOptions(ModelGemini3FlashPreview, opts, PromptConvertOptions{
		IncludeFunctionCallIDs: true,
		IsVertexLike:           false,
	})
	if err != nil {
		t.Fatalf("dev error: %v", err)
	}
	devFR := devContents[0].Parts[0].FunctionResponse
	if len(devFR.Parts) != 1 || devFR.Parts[0].FileData == nil || devFR.Parts[0].FileData.FileURI != filesURI {
		t.Errorf("dev fr.Parts = %+v, want single Files API fileData", devFR.Parts)
	}

	// Vertex: accepts supported gs:// MIME (pdf), stringifies Files API and unsupported zip MIME.
	vtxContents, _, _, err := ConvertPromptWithOptions(ModelGemini3FlashPreview, opts, PromptConvertOptions{
		IncludeFunctionCallIDs: false,
		IsVertexLike:           true,
	})
	if err != nil {
		t.Fatalf("vertex error: %v", err)
	}
	vtxFR := vtxContents[0].Parts[0].FunctionResponse
	if len(vtxFR.Parts) != 1 || vtxFR.Parts[0].FileData == nil || vtxFR.Parts[0].FileData.FileURI != gcsURI {
		t.Errorf("vertex fr.Parts = %+v, want single gs:// pdf fileData", vtxFR.Parts)
	}
	var resp map[string]any
	if err := json.Unmarshal(vtxFR.Response, &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	contentStr, _ := resp["content"].(string)
	if !strings.Contains(contentStr, filesURI) || !strings.Contains(contentStr, "application/zip") {
		t.Errorf("vertex response.content = %q, want stringified unsupported file parts", contentStr)
	}
}

func TestConvertPrompt_PerPartFileMetadata(t *testing.T) {
	po := ProviderOptions{
		"google": map[string]any{
			"videoMetadata":       map[string]any{"startOffset": "1s", "endOffset": "10s", "fps": 2},
			"mediaResolution":     map[string]any{"level": "MEDIA_RESOLUTION_HIGH"},
			"mediaProcessing":     "AGENTIC",
			"documentMetadata":    map[string]any{"startPage": 1, "endPage": 3},
			"spreadsheetMetadata": map[string]any{"sheetIndex": 2, "visibleCells": "A1:C5"},
			"audioMetadata":       map[string]any{"startOffset": "0s", "endOffset": "5s"},
			"imageMetadata":       map[string]any{"referenceType": "BASE_IMAGE"},
		},
	}
	opts := GenerateOptions{
		Messages: []Message{
			UserMessage{Content: []UserContent{
				FileContent{Data: "https://x/v.mp4", MediaType: "video/mp4", ProviderOptions: po},
			}},
			AssistantMessage{Content: []AssistantContent{
				ToolCallContent{ToolName: "inspect", ToolCallID: "t1", Input: json.RawMessage(`{}`)},
			}},
			ToolMessage{Content: []ToolContent{
				ToolResultContent{
					ToolCallID: "t1",
					Output: ToolResultOutput{
						Type: "content",
						Value: []ContentPart{
							{InlineData: &InlineDataPart{MimeType: "image/png", Data: "UE5H"}, ProviderOptions: po},
						},
					},
				},
			}},
		},
	}
	contents, _, _, err := ConvertPrompt(ModelGemini3FlashPreview, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	partsToCheck := []struct {
		name string
		part internal.APIPart
	}{
		{"user file part", contents[0].Parts[0]},
		{"tool result part", contents[2].Parts[0].FunctionResponse.Parts[0]},
	}
	for _, tc := range partsToCheck {
		p := tc.part
		if p.VideoMetadata["startOffset"] != "1s" {
			t.Errorf("%s videoMetadata = %+v", tc.name, p.VideoMetadata)
		}
		if p.MediaResolution["level"] != "MEDIA_RESOLUTION_HIGH" {
			t.Errorf("%s mediaResolution = %+v", tc.name, p.MediaResolution)
		}
		if p.MediaProcessing != "AGENTIC" {
			t.Errorf("%s mediaProcessing = %q, want AGENTIC", tc.name, p.MediaProcessing)
		}
		if p.DocumentMetadata["endPage"] != 3 {
			t.Errorf("%s documentMetadata = %+v", tc.name, p.DocumentMetadata)
		}
		if p.SpreadsheetMetadata["visibleCells"] != "A1:C5" {
			t.Errorf("%s spreadsheetMetadata = %+v", tc.name, p.SpreadsheetMetadata)
		}
		if p.AudioMetadata["endOffset"] != "5s" {
			t.Errorf("%s audioMetadata = %+v", tc.name, p.AudioMetadata)
		}
		if p.ImageMetadata["referenceType"] != "BASE_IMAGE" {
			t.Errorf("%s imageMetadata = %+v", tc.name, p.ImageMetadata)
		}
	}
}
