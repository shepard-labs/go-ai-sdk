package openaicompatible

import "testing"

func TestPublicTypesAndMarkers(t *testing.T) {
	var _ Message = SystemMessage{}
	var _ Message = UserMessage{}
	var _ Message = AssistantMessage{}
	var _ Message = ToolMessage{}
	var _ UserContent = TextContent{}
	var _ UserContent = FileContent{}
	var _ AssistantContent = TextContent{}
	var _ AssistantContent = ReasoningContent{}
	var _ AssistantContent = ToolCallContent{}
	var _ ToolContent = ToolResultContent{}
	var _ Content = TextContent{}
	var _ Content = ReasoningContent{}
	var _ Content = ToolCallContent{}
	var _ StreamPart = StreamStart{}
	var _ StreamPart = StreamResponseMetadata{}
	var _ StreamPart = StreamTextStart{}
	var _ StreamPart = StreamTextDelta{}
	var _ StreamPart = StreamTextEnd{}
	var _ StreamPart = StreamReasoningStart{}
	var _ StreamPart = StreamReasoningDelta{}
	var _ StreamPart = StreamReasoningEnd{}
	var _ StreamPart = StreamToolInputStart{}
	var _ StreamPart = StreamToolInputDelta{}
	var _ StreamPart = StreamToolInputEnd{}
	var _ StreamPart = StreamToolCall{}
	var _ StreamPart = StreamFinish{}
	var _ StreamPart = StreamError{}
	var _ StreamPart = StreamRaw{}
	var _ Delta = StreamTextDelta{}
	var _ Delta = StreamReasoningDelta{}
	var _ Delta = StreamToolInputDelta{}
	_ = GenerateOptions{}
	_ = StreamOptions{}
	_ = EmbedOptions{}
	_ = ImageGenerateOptions{}
	_ = Tool{}
	_ = ToolChoice{}
	_ = ResponseFormat{}
	_ = StructuredOutput{}
	_ = GenerateResult{}
	_ = StreamResult{}
	_ = EmbedResult{}
	_ = ImageGenerateResult{}
	_ = RequestMetadata{}
	_ = ResponseMetadata{}
	_ = StreamResponse{}
	_ = ImageResponseMetadata{}
	_ = ProviderMetadata{}
	_ = MessageMetadata{}
	_ = Warning{}
	_ = FinishReason{}
	_ = Usage{}
	_ = EmbeddingUsage{}
	_ = ChatOptions{}
	_ = CompletionOptions{}
	_ = EmbeddingOptions{}
	_ = ErrorParseInput{}
	_ = ProviderErrorStructure{}
	_ = APIError{}
	_ = APICallError{}
	_ = UnsupportedFunctionalityError{}
	_ = InvalidPromptError{}
	_ = InvalidResponseDataError{}
	_ = TooManyEmbeddingValuesForCallError{}
	_ = NoSuchProviderReferenceError{}
	_ = FileReference{Reference: map[string]string{"acme": "file-1"}}
	_ = InlineTextData{Text: "hello"}
	_ = ImageUsage{}
	_ = ImageOptions{}
	_ = PromptTokensDetails{}
	_ = PreparedChatRequest{}
	var _ APIKeyResolver
	var _ HeadersResolver
	var _ MapReasoningFunc

	opts := GenerateOptions{Reasoning: ReasoningHigh}
	if opts.Reasoning != "high" {
		t.Fatalf("Reasoning = %q, want high", opts.Reasoning)
	}
	imgRes := ImageGenerateResult{
		ImageBytes: [][]byte{[]byte("png")},
		Usage:      &ImageUsage{},
	}
	if len(imgRes.ImageBytes) != 1 || imgRes.Usage == nil {
		t.Fatalf("ImageGenerateResult = %#v", imgRes)
	}
	efforts := map[ReasoningEffort]string{
		ReasoningNone:            "none",
		ReasoningMinimal:         "minimal",
		ReasoningLow:             "low",
		ReasoningMedium:          "medium",
		ReasoningHigh:            "high",
		ReasoningXHigh:           "xhigh",
		ReasoningMax:             "max",
		ReasoningProviderDefault: "provider-default",
	}
	for got, want := range efforts {
		if string(got) != want {
			t.Fatalf("ReasoningEffort = %q, want %q", got, want)
		}
	}
	t.Log("public type surface compiles")
}
