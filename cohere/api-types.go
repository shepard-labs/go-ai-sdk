package cohere

import "encoding/json"

type cohereDocument struct {
	Data map[string]any `json:"data"`
}

type coherePrompt struct {
	Messages  []map[string]any
	Documents []cohereDocument
	Warnings  []Warning
}

type cohereChatResponse struct {
	ID           *string               `json:"id"`
	GenerationID *string               `json:"generation_id"`
	Message      cohereResponseMessage `json:"message"`
	FinishReason string                `json:"finish_reason"`
	Usage        json.RawMessage       `json:"usage"`
	Logprobs     *[]CohereLogprob      `json:"logprobs"`
}

type cohereResponseMessage struct {
	Role      string                   `json:"role"`
	Content   []cohereResponseContent  `json:"content"`
	ToolPlan  *string                  `json:"tool_plan"`
	ToolCalls []cohereResponseToolCall `json:"tool_calls"`
	Citations []cohereCitation         `json:"citations"`
}

type cohereResponseContent struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	Thinking string `json:"thinking"`
}

type cohereResponseToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type cohereCitation struct {
	Start   *int                   `json:"start,omitempty"`
	End     *int                   `json:"end,omitempty"`
	Text    *string                `json:"text,omitempty"`
	Sources []CohereCitationSource `json:"sources,omitempty"`
	Type    *string                `json:"type,omitempty"`
}

type cohereStreamType struct {
	Type string `json:"type"`
}

type cohereStreamContentChunk struct {
	Type  string `json:"type"`
	Index int    `json:"index"`
	Delta struct {
		Message struct {
			Content struct {
				Type     string  `json:"type"`
				Text     *string `json:"text"`
				Thinking *string `json:"thinking"`
			} `json:"content"`
		} `json:"message"`
	} `json:"delta"`
	Logprobs *CohereLogprob `json:"logprobs"`
}

type cohereStreamContentEnd struct {
	Type  string `json:"type"`
	Index int    `json:"index"`
}

type cohereStreamCitationStart struct {
	Type  string `json:"type"`
	Index *int   `json:"index,omitempty"`
	Delta *struct {
		Message *struct {
			Citations json.RawMessage `json:"citations"`
		} `json:"message"`
	} `json:"delta"`
}

type cohereStreamMessageStart struct {
	Type         string  `json:"type"`
	ID           *string `json:"id"`
	GenerationID *string `json:"generation_id"`
}

type cohereStreamMessageEnd struct {
	Type  string `json:"type"`
	Delta struct {
		FinishReason string          `json:"finish_reason"`
		Usage        json.RawMessage `json:"usage"`
	} `json:"delta"`
}

type cohereStreamToolPlanDelta struct {
	Type  string `json:"type"`
	Delta struct {
		Message struct {
			ToolPlan string `json:"tool_plan"`
		} `json:"message"`
	} `json:"delta"`
}

type cohereStreamToolCallChunk struct {
	Type  string `json:"type"`
	Delta struct {
		Message struct {
			ToolCalls struct {
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
	} `json:"delta"`
}
