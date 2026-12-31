package cohere

import (
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"testing"
)

func TestEmbeddingTypesAndResponseDecoding(t *testing.T) {
	cases := []struct {
		name          string
		optionValue   string
		expectedType  string
		responseBody  string
		expectedVecs  [][]float64
		expectedToken int
	}{
		{
			name:          "default float",
			optionValue:   "",
			expectedType:  "float",
			responseBody:  `{"embeddings":{"float":[[0.1,-0.2,0.3],[0.4,0.5,-0.6]]},"meta":{"billed_units":{"input_tokens":12}}}`,
			expectedVecs:  [][]float64{{0.1, -0.2, 0.3}, {0.4, 0.5, -0.6}},
			expectedToken: 12,
		},
		{
			name:          "explicit float with sibling key",
			optionValue:   "float",
			expectedType:  "float",
			responseBody:  `{"embeddings":{"float":[[1.5,2.5]],"base64":["ignored"]},"meta":{"billed_units":{"input_tokens":4}}}`,
			expectedVecs:  [][]float64{{1.5, 2.5}},
			expectedToken: 4,
		},
		{
			name:          "int8",
			optionValue:   "int8",
			expectedType:  "int8",
			responseBody:  `{"embeddings":{"int8":[[-128,0,127]]},"meta":{"billed_units":{"input_tokens":5}}}`,
			expectedVecs:  [][]float64{{-128, 0, 127}},
			expectedToken: 5,
		},
		{
			name:          "uint8",
			optionValue:   "uint8",
			expectedType:  "uint8",
			responseBody:  `{"embeddings":{"uint8":[[0,128,255]]},"meta":{"billed_units":{"input_tokens":6}}}`,
			expectedVecs:  [][]float64{{0, 128, 255}},
			expectedToken: 6,
		},
		{
			name:          "binary",
			optionValue:   "binary",
			expectedType:  "binary",
			responseBody:  `{"embeddings":{"binary":[[-128,42,127]]},"meta":{"billed_units":{"input_tokens":7}}}`,
			expectedVecs:  [][]float64{{-128, 42, 127}},
			expectedToken: 7,
		},
		{
			name:          "ubinary",
			optionValue:   "ubinary",
			expectedType:  "ubinary",
			responseBody:  `{"embeddings":{"ubinary":[[0,42,255]]},"meta":{"billed_units":{"input_tokens":8}}}`,
			expectedVecs:  [][]float64{{0, 42, 255}},
			expectedToken: 8,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, tc.responseBody)}}
			p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

			opts := EmbedOptions{Values: []string{"hello"}}
			if tc.optionValue != "" {
				opts.ProviderOptions = ProviderOptions{"cohere": {"embeddingType": tc.optionValue}}
			}

			res, err := p.EmbeddingModel(ModelEmbedV50Pro).DoEmbed(t.Context(), opts)
			if err != nil {
				t.Fatalf("DoEmbed failed: %v", err)
			}
			if !reflect.DeepEqual(res.Embeddings, tc.expectedVecs) {
				t.Fatalf("embeddings = %#v, want %#v", res.Embeddings, tc.expectedVecs)
			}
			if res.Usage == nil || res.Usage.Tokens != tc.expectedToken {
				t.Fatalf("usage = %#v, want tokens=%d", res.Usage, tc.expectedToken)
			}
			if len(res.Warnings) != 0 {
				t.Fatalf("expected no warnings, got %#v", res.Warnings)
			}

			body := decodeBody(t, fetch.bodies[0])
			types, ok := body["embedding_types"].([]any)
			if !ok || len(types) != 1 || types[0] != tc.expectedType {
				t.Fatalf("embedding_types = %#v, want [%q]", body["embedding_types"], tc.expectedType)
			}
			if body["input_type"] != "search_query" {
				t.Fatalf("default input_type = %#v, want search_query", body["input_type"])
			}
			if _, hasInputs := body["inputs"]; hasInputs {
				t.Fatalf("unexpected inputs key when content is absent: %#v", body)
			}
		})
	}
}

func TestEmbeddingMissingFormatResponseErrors(t *testing.T) {
	cases := []struct {
		name          string
		embeddingType string
		responseBody  string
	}{
		{
			name:          "requested int8 missing when only float returned",
			embeddingType: "int8",
			responseBody:  `{"embeddings":{"float":[[0.1,0.2]]},"meta":{"billed_units":{"input_tokens":3}}}`,
		},
		{
			name:          "requested format is null",
			embeddingType: "ubinary",
			responseBody:  `{"embeddings":{"ubinary":null},"meta":{"billed_units":{"input_tokens":3}}}`,
		},
		{
			name:          "embeddings object missing",
			embeddingType: "float",
			responseBody:  `{"meta":{"billed_units":{"input_tokens":3}}}`,
		},
		{
			name:          "null inner vector",
			embeddingType: "float",
			responseBody:  `{"embeddings":{"float":[null]},"meta":{"billed_units":{"input_tokens":3}}}`,
		},
		{
			name:          "wrong type for embeddings array",
			embeddingType: "binary",
			responseBody:  `{"embeddings":{"binary":"not-an-array"},"meta":{"billed_units":{"input_tokens":3}}}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fetch := &mockFetcher{responses: []*http.Response{jsonResp(200, tc.responseBody)}}
			p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

			_, err := p.EmbeddingModel(ModelEmbedV40).DoEmbed(t.Context(), EmbedOptions{
				Values:          []string{"hello"},
				ProviderOptions: ProviderOptions{"cohere": {"embeddingType": tc.embeddingType}},
			})
			if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
				t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
			}
		})
	}
}

func TestEmbeddingDimensionsPrecedenceAndModels(t *testing.T) {
	cases := []struct {
		name            string
		modelID         string
		dimensions      *int
		outputDimension any
		wantDimension   *int
	}{
		{
			name:          "neither set omits output_dimension",
			modelID:       ModelEmbedV50Pro,
			wantDimension: nil,
		},
		{
			name:          "top-level dimensions embed-v5.0-pro 768",
			modelID:       ModelEmbedV50Pro,
			dimensions:    new(768),
			wantDimension: new(768),
		},
		{
			name:          "top-level dimensions embed-v5.0-fast 2048",
			modelID:       ModelEmbedV50Fast,
			dimensions:    new(2048),
			wantDimension: new(2048),
		},
		{
			name:            "provider option outputDimension embed-v5.0-pro 768",
			modelID:         ModelEmbedV50Pro,
			outputDimension: 768,
			wantDimension:   new(768),
		},
		{
			name:            "provider option outputDimension embed-v5.0-fast 2048",
			modelID:         ModelEmbedV50Fast,
			outputDimension: 2048,
			wantDimension:   new(2048),
		},
		{
			name:            "provider option outputDimension embed-v4.0 1536",
			modelID:         ModelEmbedV40,
			outputDimension: 1536,
			wantDimension:   new(1536),
		},
		{
			name:            "provider option outputDimension takes precedence over top-level dimensions",
			modelID:         ModelEmbedV50Pro,
			dimensions:      new(1024),
			outputDimension: 768,
			wantDimension:   new(768),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fetch := &mockFetcher{responses: []*http.Response{
				jsonResp(200, `{"embeddings":{"float":[[0.1,0.2]]},"meta":{"billed_units":{"input_tokens":3}}}`),
			}}
			p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

			opts := EmbedOptions{
				Values:     []string{"hello"},
				Dimensions: tc.dimensions,
			}
			if tc.outputDimension != nil {
				opts.ProviderOptions = ProviderOptions{"cohere": {"outputDimension": tc.outputDimension}}
			}

			res, err := p.EmbeddingModel(tc.modelID).DoEmbed(t.Context(), opts)
			if err != nil {
				t.Fatalf("DoEmbed failed: %v", err)
			}
			if len(res.Warnings) != 0 {
				t.Fatalf("unexpected warnings: %#v", res.Warnings)
			}

			body := decodeBody(t, fetch.bodies[0])
			rawDim, present := body["output_dimension"]
			if tc.wantDimension == nil {
				if present {
					t.Fatalf("output_dimension = %#v, want omitted", rawDim)
				}
				return
			}
			if !present || int(rawDim.(float64)) != *tc.wantDimension {
				t.Fatalf("output_dimension = %#v (present=%v), want %d", rawDim, present, *tc.wantDimension)
			}
		})
	}
}

func TestEmbeddingImageAndMultimodalContentInputs(t *testing.T) {
	t.Run("image input with inputType image and image_tokens usage", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"embeddings":{"float":[[0.5,0.6]]},"meta":{"billed_units":{"image_tokens":512}}}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		dataURI := "data:image/png;base64,iVBORw0KGgo="
		res, err := p.EmbeddingModel(ModelEmbedV40).DoEmbed(t.Context(), EmbedOptions{
			Values: []string{""},
			ProviderOptions: ProviderOptions{
				"cohere": {
					"inputType": "image",
					"content": [][]CohereEmbeddingContentPart{
						{{Type: "image_url", ImageURL: dataURI}},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoEmbed failed: %v", err)
		}
		if res.Usage == nil || res.Usage.Tokens != 512 {
			t.Fatalf("usage = %#v, want 512", res.Usage)
		}

		body := decodeBody(t, fetch.bodies[0])
		if body["input_type"] != "image" {
			t.Fatalf("input_type = %#v, want image", body["input_type"])
		}
		if _, hasTexts := body["texts"]; hasTexts {
			t.Fatalf("texts must not be sent when content is set: %#v", body)
		}
		if _, hasImages := body["images"]; hasImages {
			t.Fatalf("images must not be sent; upstream uses inputs: %#v", body)
		}
		wantInputs := []any{
			map[string]any{
				"content": []any{
					map[string]any{
						"type":      "image_url",
						"image_url": map[string]any{"url": dataURI},
					},
				},
			},
		}
		if !reflect.DeepEqual(body["inputs"], wantInputs) {
			t.Fatalf("inputs = %#v, want %#v", body["inputs"], wantInputs)
		}
	})

	t.Run("mixed multimodal batch with nil fallback and summed input+image tokens", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"embeddings":{"float":[[1],[2],[3],[4]]},"meta":{"billed_units":{"input_tokens":10,"image_tokens":256}}}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		imgA := "data:image/png;base64,AAA="
		imgB := "data:image/jpeg;base64,BBB="
		res, err := p.EmbeddingModel(ModelEmbedV50Pro).DoEmbed(t.Context(), EmbedOptions{
			Values: []string{"text only", "", "caption before image", ""},
			ProviderOptions: ProviderOptions{
				"cohere": {
					"content": []any{
						nil,
						[]map[string]any{
							{"type": "image_url", "image_url": map[string]any{"url": imgA}},
						},
						[]CohereEmbeddingContentPart{
							{Type: "image_url", ImageURL: imgB},
							{Type: "text", Text: "trailing note"},
						},
						nil,
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoEmbed failed: %v", err)
		}
		if res.Usage == nil || res.Usage.Tokens != 266 {
			t.Fatalf("usage = %#v, want 266", res.Usage)
		}

		body := decodeBody(t, fetch.bodies[0])
		if _, hasTexts := body["texts"]; hasTexts {
			t.Fatalf("texts must not be sent when content is set")
		}
		wantInputs := []any{
			map[string]any{
				"content": []any{
					map[string]any{"type": "text", "text": "text only"},
				},
			},
			map[string]any{
				"content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgA}},
				},
			},
			map[string]any{
				"content": []any{
					map[string]any{"type": "text", "text": "caption before image"},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgB}},
					map[string]any{"type": "text", "text": "trailing note"},
				},
			},
			map[string]any{
				"content": []any{
					map[string]any{"type": "text", "text": ""},
				},
			},
		}
		if !reflect.DeepEqual(body["inputs"], wantInputs) {
			t.Fatalf("inputs = %#v\nwant   = %#v", body["inputs"], wantInputs)
		}
	})

	t.Run("embed v3 image response without token counts reports 0 usage", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"embeddings":{"float":[[0.1,0.2]]},"meta":{"billed_units":{"images":1}}}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		res, err := p.EmbeddingModel(ModelEmbedEnglishV30).DoEmbed(t.Context(), EmbedOptions{
			Values: []string{""},
			ProviderOptions: ProviderOptions{
				"cohere": {
					"inputType": "image",
					"content": [][]CohereEmbeddingContentPart{
						{{Type: "image_url", ImageURL: "data:image/png;base64,AAA="}},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoEmbed failed: %v", err)
		}
		if res.Usage == nil || res.Usage.Tokens != 0 {
			t.Fatalf("usage = %#v, want 0", res.Usage)
		}
	})

	t.Run("content length mismatch returns InvalidArgumentError before network call", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		_, err := p.EmbeddingModel(ModelEmbedV40).DoEmbed(t.Context(), EmbedOptions{
			Values: []string{"one", "two"},
			ProviderOptions: ProviderOptions{
				"cohere": {
					"content": [][]CohereEmbeddingContentPart{
						{{Type: "image_url", ImageURL: "data:image/png;base64,AAA="}},
					},
				},
			},
		})
		argErr, ok := errors.AsType[InvalidArgumentError](err)
		if !ok {
			t.Fatalf("err = %T (%v), want InvalidArgumentError", err, err)
		}
		if argErr.Argument != "providerOptions" {
			t.Fatalf("argument = %q, want providerOptions", argErr.Argument)
		}
		wantMsg := "The number of providerOptions.cohere.content entries (1) must match the number of values (2)."
		if argErr.Message != wantMsg {
			t.Fatalf("message = %q, want %q", argErr.Message, wantMsg)
		}
		if len(fetch.requests) != 0 {
			t.Fatalf("expected 0 requests, got %d", len(fetch.requests))
		}
	})

	t.Run("max embeddings per call enforced with content", func(t *testing.T) {
		fetch := &mockFetcher{}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		values := make([]string, 97)
		content := make([][]CohereEmbeddingContentPart, 97)
		_, err := p.EmbeddingModel(ModelEmbedV50Pro).DoEmbed(t.Context(), EmbedOptions{
			Values: values,
			ProviderOptions: ProviderOptions{
				"cohere": {"content": content},
			},
		})
		if _, ok := errors.AsType[TooManyEmbeddingValuesForCallError](err); !ok {
			t.Fatalf("err = %T (%v), want TooManyEmbeddingValuesForCallError", err, err)
		}
		if len(fetch.requests) != 0 {
			t.Fatalf("expected 0 requests, got %d", len(fetch.requests))
		}
	})
}

func TestRerankingRelevantSpans(t *testing.T) {
	t.Run("request serialization with threshold and maxSpans and response metadata decoding", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{
				"id": "rerank-5-id",
				"results": [
					{
						"index": 1,
						"relevance_score": 0.94,
						"relevant_spans": [
							{"start": 0, "end": 18, "score": 0.91},
							{"start": 25, "end": 40, "score": 0.62}
						]
					},
					{
						"index": 0,
						"relevance_score": 0.12
					},
					{
						"index": 2,
						"relevance_score": 0.05,
						"relevant_spans": null
					}
				]
			}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		res, err := p.RerankingModel(ModelRerankV50Pro).DoRerank(t.Context(), RerankOptions{
			Query:     "capital of France",
			Documents: TextDocuments("Berlin is in Germany.", "Paris is the capital of France.", "Tokyo is in Japan."),
			TopN:      new(3),
			ProviderOptions: ProviderOptions{
				"cohere": {
					"relevantSpans": CohereRerankingRelevantSpansOptions{
						Threshold: new(0.25),
						MaxSpans:  new(2),
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("DoRerank failed: %v", err)
		}

		body := decodeBody(t, fetch.bodies[0])
		wantRS := map[string]any{
			"mode":      "enabled",
			"threshold": 0.25,
			"max_spans": float64(2),
		}
		if !reflect.DeepEqual(body["relevant_spans"], wantRS) {
			t.Fatalf("relevant_spans = %#v, want %#v", body["relevant_spans"], wantRS)
		}
		if len(res.Warnings) != 0 {
			t.Fatalf("expected no warnings, got %#v", res.Warnings)
		}

		wantRanking := []RankedDocument{
			{Index: 1, RelevanceScore: 0.94},
			{Index: 0, RelevanceScore: 0.12},
			{Index: 2, RelevanceScore: 0.05},
		}
		if !reflect.DeepEqual(res.Ranking, wantRanking) {
			t.Fatalf("ranking = %#v, want %#v", res.Ranking, wantRanking)
		}

		cohereMeta, ok := res.ProviderMetadata["cohere"].(map[string]any)
		if !ok {
			t.Fatalf("providerMetadata.cohere missing or wrong type: %#v", res.ProviderMetadata)
		}
		spans, ok := cohereMeta["relevantSpans"].([]CohereRerankingDocumentSpans)
		if !ok {
			t.Fatalf("providerMetadata.cohere.relevantSpans wrong type: %#v", cohereMeta["relevantSpans"])
		}
		wantSpans := []CohereRerankingDocumentSpans{
			{
				Index: 1,
				Spans: []CohereRerankingRelevantSpan{
					{Start: 0, End: 18, Score: 0.91},
					{Start: 25, End: 40, Score: 0.62},
				},
			},
			{
				Index: 0,
				Spans: []CohereRerankingRelevantSpan{},
			},
			{
				Index: 2,
				Spans: []CohereRerankingRelevantSpan{},
			},
		}
		if !reflect.DeepEqual(spans, wantSpans) {
			t.Fatalf("relevantSpans = %#v\nwant          = %#v", spans, wantSpans)
		}
		if spans[1].Spans == nil || spans[2].Spans == nil {
			t.Fatalf("missing/null relevant_spans must decode to empty non-nil slice, not nil")
		}

		// Verify JSON serialization matches upstream CohereRerankingProviderMetadata schema.
		rawMeta, err := json.Marshal(res.ProviderMetadata)
		if err != nil {
			t.Fatalf("marshal providerMetadata: %v", err)
		}
		var metaObj map[string]any
		if err := json.Unmarshal(rawMeta, &metaObj); err != nil {
			t.Fatalf("unmarshal providerMetadata: %v", err)
		}
		cohereJSON := metaObj["cohere"].(map[string]any)
		if _, ok := cohereJSON["relevantSpans"].([]any); !ok {
			t.Fatalf("unexpected serialized providerMetadata: %s", string(rawMeta))
		}
	})

	t.Run("empty relevantSpans object uses defaults and zero threshold is preserved", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"r1","results":[{"index":0,"relevance_score":0.8,"relevant_spans":[{"start":1,"end":5,"score":0.8}]}]}`),
			jsonResp(200, `{"id":"r2","results":[{"index":0,"relevance_score":0.8}]}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		_, err := p.RerankingModel(ModelRerankV50Fast).DoRerank(t.Context(), RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc"),
			ProviderOptions: ProviderOptions{
				"cohere": {"relevantSpans": map[string]any{}},
			},
		})
		if err != nil {
			t.Fatalf("DoRerank empty relevantSpans failed: %v", err)
		}
		body0 := decodeBody(t, fetch.bodies[0])
		if !reflect.DeepEqual(body0["relevant_spans"], map[string]any{"mode": "enabled"}) {
			t.Fatalf("body0 relevant_spans = %#v, want {mode:enabled}", body0["relevant_spans"])
		}

		_, err = p.RerankingModel(ModelRerankV50Fast).DoRerank(t.Context(), RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc"),
			ProviderOptions: ProviderOptions{
				"cohere": {"relevantSpans": map[string]any{"threshold": 0.0}},
			},
		})
		if err != nil {
			t.Fatalf("DoRerank zero threshold failed: %v", err)
		}
		body1 := decodeBody(t, fetch.bodies[1])
		wantZero := map[string]any{"mode": "enabled", "threshold": 0.0}
		if !reflect.DeepEqual(body1["relevant_spans"], wantZero) {
			t.Fatalf("body1 relevant_spans = %#v, want %#v", body1["relevant_spans"], wantZero)
		}
	})

	t.Run("omitted relevantSpans leaves ProviderMetadata nil and omits request field", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"r3","results":[{"index":0,"relevance_score":0.75}]}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		res, err := p.RerankingModel(ModelRerankV35).DoRerank(t.Context(), RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc"),
		})
		if err != nil {
			t.Fatalf("DoRerank failed: %v", err)
		}
		if res.ProviderMetadata != nil {
			t.Fatalf("ProviderMetadata = %#v, want nil", res.ProviderMetadata)
		}
		body := decodeBody(t, fetch.bodies[0])
		if _, present := body["relevant_spans"]; present {
			t.Fatalf("relevant_spans should be omitted when option not set: %#v", body)
		}
	})

	t.Run("missing results field returns InvalidResponseDataError", func(t *testing.T) {
		fetch := &mockFetcher{responses: []*http.Response{
			jsonResp(200, `{"id":"r4"}`),
		}}
		p := CreateCohere(ProviderSettings{APIKey: "key", Fetch: fetch, Retry: &RetryOptions{MaxRetries: 0}})

		_, err := p.RerankingModel(ModelRerankV50Pro).DoRerank(t.Context(), RerankOptions{
			Query:     "q",
			Documents: TextDocuments("doc"),
		})
		if _, ok := errors.AsType[InvalidResponseDataError](err); !ok {
			t.Fatalf("err = %T (%v), want InvalidResponseDataError", err, err)
		}
	})
}
