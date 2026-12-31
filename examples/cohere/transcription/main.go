package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/shepard-labs/go-ai-sdk/cohere"
)

const apiKey = "your-cohere-api-key"

func main() {
	if len(os.Args) < 2 {
		log.Fatalf("usage: %s <path-to-audio.mp3>\n", os.Args[0])
	}
	audio, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatalf("Error reading audio file: %v", err)
	}

	provider := cohere.CreateCohere(cohere.ProviderSettings{
		APIKey: apiKey,
	})
	if err := provider.Err(); err != nil {
		log.Fatalf("Error creating provider: %v", err)
	}

	model := provider.TranscriptionModel(cohere.ModelCohereTranscribe20)

	fmt.Println("Sending audio to Cohere for transcription...")

	result, err := model.DoGenerate(context.Background(), cohere.TranscriptionOptions{
		Audio:                  audio,
		Filename:               filepath.Base(os.Args[1]),
		MediaType:              "audio/mpeg",
		TimestampGranularities: []string{"word"},
		ProviderOptions: cohere.ProviderOptions{
			"cohere": {
				"language":       "auto",
				"transcriptMode": "verbatim",
			},
		},
	})
	if err != nil {
		log.Fatalf("Error transcribing audio: %v", err)
	}

	fmt.Printf("\nTranscript:\n%s\n", result.Text)
	if result.Language != "" {
		fmt.Printf("\nLanguage: %s\n", result.Language)
	}
	if result.Duration != nil {
		fmt.Printf("Duration: %.2fs\n", *result.Duration)
	}
	if len(result.Words) > 0 {
		fmt.Println("\nWords:")
		for _, w := range result.Words {
			fmt.Printf("  %.2fs–%.2fs  %s\n", w.StartSecond, w.EndSecond, w.Text)
		}
	}
}
