package google

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

// mockSpeechFetcher is a Fetcher that routes requests to a test server handler.
type mockSpeechFetcher struct {
	server *httptest.Server
}

func newSpeechMockFetcher(handler func(http.ResponseWriter, *http.Request)) *mockSpeechFetcher {
	m := &mockSpeechFetcher{}
	m.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handler(w, r)
	}))
	return m
}

func (f *mockSpeechFetcher) Do(req *http.Request) (*http.Response, error) {
	return http.DefaultClient.Do(req)
}

func (f *mockSpeechFetcher) URL() string { return f.server.URL }

func (f *mockSpeechFetcher) Close() { f.server.Close() }

// stubSpeechProvider returns a googleProvider with the given Fetcher.
func stubSpeechProvider(fetch *mockSpeechFetcher) *googleProvider {
	return &googleProvider{
		baseURL: fetch.URL(),
		name:    "google",
		headers: http.Header{},
		fetch:   fetch,
		apiKey:  "test-key",
		logger:  noopLogger{},
	}
}

// stubSpeechModel returns a legacy Gemini 2.5 googleSpeechModel for testing.
func stubSpeechModel(fetch *mockSpeechFetcher) *googleSpeechModel {
	return stubSpeechModelFor(fetch, "gemini-2.5-flash-preview-tts")
}

// stubSpeechModelFor returns a googleSpeechModel for the specified modelID.
func stubSpeechModelFor(fetch *mockSpeechFetcher, modelID string) *googleSpeechModel {
	return &googleSpeechModel{provider: stubSpeechProvider(fetch), modelID: modelID}
}

// pcmData returns 1 second of 24000 Hz mono s16le silence as raw bytes.
func pcmData() []byte {
	return make([]byte, 48000)
}

// pcmBase64 returns base64 of pcmData().
func pcmBase64() string {
	return base64.StdEncoding.EncodeToString(pcmData())
}

// nativeWAVBase64 is a minimal valid RIFF/WAVE payload (8 bytes of audio).
const nativeWAVBase64 = "UklGRiwAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQgAAAABAgMEBQYHCA=="

func nativeWAVBytes(t *testing.T) []byte {
	t.Helper()
	b, err := base64.StdEncoding.DecodeString(nativeWAVBase64)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// ---- WAV header tests ----

func TestWrapWAVHeader_DoesNotDoubleWrapNativeWAV(t *testing.T) {
	t.Parallel()
	wav := nativeWAVBytes(t)
	out := wrapWAVHeader(wav, 24000)
	if !bytes.Equal(out, wav) {
		t.Fatalf("wrapWAVHeader modified native WAV: got len %d, want %d", len(out), len(wav))
	}
	// Verify returned slice is a copy.
	out[0] = 'X'
	if wav[0] != 'R' {
		t.Fatal("wrapWAVHeader aliased input WAV slice")
	}
}

func TestWAVHeader_44Bytes(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader([]byte{}, 24000)
	if len(hdr) != 44 {
		t.Errorf("WAV header length = %d, want 44", len(hdr))
	}
}

func TestWAVHeader_RIFF(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if string(hdr[0:4]) != "RIFF" {
		t.Errorf("hdr[0:4] = %q, want RIFF", string(hdr[0:4]))
	}
}

func TestWAVHeader_WAVE(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if string(hdr[8:12]) != "WAVE" {
		t.Errorf("hdr[8:12] = %q, want WAVE", string(hdr[8:12]))
	}
}

func TestWAVHeader_Fmt(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if string(hdr[12:16]) != "fmt " {
		t.Errorf("hdr[12:16] = %q, want 'fmt '", string(hdr[12:16]))
	}
}

func TestWAVHeader_Subchunk1Size(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if hdr[16] != 16 || hdr[17] != 0 || hdr[18] != 0 || hdr[19] != 0 {
		t.Errorf("subchunk1Size = %v, want 16", hdr[16:20])
	}
}

func TestWAVHeader_AudioFormatPCM(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if hdr[20] != 1 || hdr[21] != 0 {
		t.Errorf("audioFormat = %v, want 1 (PCM)", hdr[20:22])
	}
}

func TestWAVHeader_Mono(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if hdr[22] != 1 || hdr[23] != 0 {
		t.Errorf("numChannels = %v, want 1", hdr[22:24])
	}
}

func TestWAVHeader_SampleRate24000(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	want := [4]byte{192, 93, 0, 0}
	if hdr[24] != want[0] || hdr[25] != want[1] || hdr[26] != want[2] || hdr[27] != want[3] {
		t.Errorf("sampleRate bytes = %v, want %v", hdr[24:28], want)
	}
}

func TestWAVHeader_SampleRate44100(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 44100)
	want := [4]byte{68, 172, 0, 0}
	if hdr[24] != want[0] || hdr[25] != want[1] || hdr[26] != want[2] || hdr[27] != want[3] {
		t.Errorf("sampleRate bytes = %v, want %v", hdr[24:28], want)
	}
}

func TestWAVHeader_BytesPerSec(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	want := [4]byte{128, 187, 0, 0}
	if hdr[28] != want[0] || hdr[29] != want[1] || hdr[30] != want[2] || hdr[31] != want[3] {
		t.Errorf("bytesPerSec = %v, want %v", hdr[28:32], want)
	}
}

func TestWAVHeader_BlockAlign(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if hdr[32] != 2 || hdr[33] != 0 {
		t.Errorf("blockAlign = %v, want 2", hdr[32:34])
	}
}

func TestWAVHeader_BitsPerSample16(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if hdr[34] != 16 || hdr[35] != 0 {
		t.Errorf("bitsPerSample = %v, want 16", hdr[34:36])
	}
}

func TestWAVHeader_Data(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader(pcmData(), 24000)
	if string(hdr[36:40]) != "data" {
		t.Errorf("hdr[36:40] = %q, want 'data'", string(hdr[36:40]))
	}
}

func TestWAVHeader_DataSize(t *testing.T) {
	t.Parallel()
	raw := pcmData()
	hdr := wrapWAVHeader(raw, 24000)
	want := uint32(len(raw))
	got := uint32(hdr[40]) | uint32(hdr[41])<<8 | uint32(hdr[42])<<16 | uint32(hdr[43])<<24
	if got != want {
		t.Errorf("dataSize = %d, want %d", got, want)
	}
}

func TestWAVHeader_PCMFollowsHeader(t *testing.T) {
	t.Parallel()
	raw := pcmData()
	out := wrapWAVHeader(raw, 24000)
	if len(out) != 44+len(raw) {
		t.Fatalf("output length = %d, want %d", len(out), 44+len(raw))
	}
	for i, b := range raw {
		if out[44+i] != b {
			t.Errorf("out[44+%d] = %d, want %d (PCM byte mismatch)", i, out[44+i], b)
		}
	}
}

func TestWAVHeader_EmptyPCM(t *testing.T) {
	t.Parallel()
	hdr := wrapWAVHeader([]byte{}, 24000)
	if len(hdr) != 44 {
		t.Errorf("header length with empty PCM = %d, want 44", len(hdr))
	}
	want := uint32(36)
	got := uint32(hdr[4]) | uint32(hdr[5])<<8 | uint32(hdr[6])<<16 | uint32(hdr[7])<<24
	if got != want {
		t.Errorf("file size = %d, want %d", got, want)
	}
}

// ---- parseMimeRate tests ----

func TestSpeech_ParseMimeRate_SpacedParameter(t *testing.T) {
	t.Parallel()
	if got := parseMimeRate("audio/mulaw; rate=24000; channels=1"); got != 24000 {
		t.Errorf("parseMimeRate = %d, want 24000", got)
	}
}

func TestParseMimeRate_24000(t *testing.T) {
	t.Parallel()
	got := parseMimeRate("audio/L16;rate=24000")
	if got != 24000 {
		t.Errorf("parseMimeRate = %d, want 24000", got)
	}
}

func TestParseMimeRate_44100(t *testing.T) {
	t.Parallel()
	got := parseMimeRate("audio/L16;rate=44100")
	if got != 44100 {
		t.Errorf("parseMimeRate = %d, want 44100", got)
	}
}

func TestParseMimeRate_NoRate(t *testing.T) {
	t.Parallel()
	got := parseMimeRate("audio/L16")
	if got != 0 {
		t.Errorf("parseMimeRate = %d, want 0", got)
	}
}

func TestParseMimeRate_Empty(t *testing.T) {
	t.Parallel()
	got := parseMimeRate("")
	if got != 0 {
		t.Errorf("parseMimeRate = %d, want 0", got)
	}
}

// ---- GetGoogleSpeechInput tests ----

func TestGetGoogleSpeechInput(t *testing.T) {
	t.Parallel()

	t.Run("extracts transcript text from turns preserving unicode and tags", func(t *testing.T) {
		got := GetGoogleSpeechInput("Ignored top-level text", "", ProviderOptions{
			"google": {
				"turns": []any{
					map[string]any{
						"text":           "Hello <sigh>",
						"speechMetadata": map[string]any{"speaker": "Alice", "style": "whispering"},
					},
					map[string]any{
						"text":           "世界 👋",
						"speechMetadata": map[string]any{"speaker": "Bob"},
					},
				},
			},
		})
		if got.Text != "Hello <sigh>世界 👋" || got.UsesCustomVoice {
			t.Errorf("got %+v", got)
		}
	})

	t.Run("preserves empty structured transcript over top-level text", func(t *testing.T) {
		got := GetGoogleSpeechInput("Ignored", "", ProviderOptions{
			"google": {"turns": []any{map[string]any{"text": ""}}},
		})
		if got.Text != "" {
			t.Errorf("Text = %q, want empty", got.Text)
		}
	})

	t.Run("supports typed SpeechTurn slice", func(t *testing.T) {
		got := GetGoogleSpeechInput("Ignored", "", ProviderOptions{
			"google": {"turns": []SpeechTurn{{Text: "One "}, {Text: "two"}}},
		})
		if got.Text != "One two" {
			t.Errorf("Text = %q, want 'One two'", got.Text)
		}
	})

	t.Run("leaves malformed turns to provider validation", func(t *testing.T) {
		cases := []ProviderOptions{
			nil,
			{},
			{"google": nil},
			{"google": {"turns": []any{}}},
			{"google": {"turns": "Hello"}},
			{"google": {"turns": []any{nil}}},
			{"google": {"turns": []any{map[string]any{"text": 123}}}},
			{"google": {"turns": []any{map[string]any{"text": "Partial"}, map[string]any{}}}},
			{"openai": {"turns": []any{map[string]any{"text": "Other"}}}},
		}
		for _, po := range cases {
			got := GetGoogleSpeechInput("Hello", "", po)
			if got.Text != "Hello" || got.UsesCustomVoice {
				t.Errorf("po=%#v got %+v, want {Text:Hello UsesCustomVoice:false}", po, got)
			}
		}
	})

	t.Run("detects custom top-level voices", func(t *testing.T) {
		for _, voice := range []string{"voice_test", "voicekey_test"} {
			if !GetGoogleSpeechInput("Hello", voice, nil).UsesCustomVoice {
				t.Errorf("voice %q should be flagged as custom", voice)
			}
		}
		if GetGoogleSpeechInput("Hello", "Kore", nil).UsesCustomVoice {
			t.Error("Kore should not be flagged as custom")
		}
	})

	t.Run("detects custom voice key in multiSpeakerVoiceConfig regardless of value", func(t *testing.T) {
		for _, val := range []any{"voice_test", "voicekey_test", "unprefixed", "", nil} {
			got := GetGoogleSpeechInput("Hello", "", ProviderOptions{
				"google": {
					"multiSpeakerVoiceConfig": map[string]any{
						"speakerVoiceConfigs": []any{
							map[string]any{
								"speaker": "Joe",
								"voiceConfig": map[string]any{
									"voice":               val,
									"prebuiltVoiceConfig": map[string]any{"voiceName": "Kore"},
								},
							},
						},
					},
				},
			})
			if !got.UsesCustomVoice {
				t.Errorf("voice=%#v should be flagged as custom", val)
			}
		}
	})
}

// ---- speechModelOptionsFromProviderOptions tests ----

func TestSpeechModelOptions_Default(t *testing.T) {
	t.Parallel()
	opts, recognized := speechModelOptionsFromProviderOptions(nil)
	if opts.MultiSpeakerVoiceConfig != nil {
		t.Error("MultiSpeakerVoiceConfig should be nil for nil merged")
	}
	if len(recognized) != 0 {
		t.Errorf("recognized = %v, want []", recognized)
	}
}

func TestSpeechModelOptions_MultiSpeakerVoiceConfig(t *testing.T) {
	t.Parallel()
	merged := map[string]any{
		"multiSpeakerVoiceConfig": map[string]any{
			"speakerVoiceConfigs": []any{
				map[string]any{
					"speaker": "speaker_1",
					"voiceConfig": map[string]any{
						"voiceName": "Kore",
					},
				},
				map[string]any{
					"speaker": "speaker_2",
					"voiceConfig": map[string]any{
						"prebuiltVoiceConfig": map[string]any{"voiceName": "Puck"},
					},
				},
			},
		},
	}
	opts, recognized := speechModelOptionsFromProviderOptions(merged)
	if opts.MultiSpeakerVoiceConfig == nil {
		t.Fatal("MultiSpeakerVoiceConfig is nil")
	}
	svcs := opts.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs
	if len(svcs) != 2 {
		t.Fatalf("len(svcs) = %d, want 2", len(svcs))
	}
	if svcs[0].Speaker != "speaker_1" || svcs[0].VoiceConfig.VoiceName != "Kore" {
		t.Errorf("svcs[0] = %+v, want Speaker=speaker_1 VoiceName=Kore", svcs[0])
	}
	if svcs[1].Speaker != "speaker_2" || svcs[1].VoiceConfig.VoiceName != "Puck" {
		t.Errorf("svcs[1] = %+v, want Speaker=speaker_2 VoiceName=Puck", svcs[1])
	}
	if len(recognized) != 1 || recognized[0] != "multiSpeakerVoiceConfig" {
		t.Errorf("recognized = %v, want [multiSpeakerVoiceConfig]", recognized)
	}
}

func TestSpeechModelOptions_StructuredFields(t *testing.T) {
	t.Parallel()
	rf := map[string]any{"audio": map[string]any{"mimeType": "AUDIO_MULAW"}}
	merged := map[string]any{
		"speechMetadata": map[string]any{"speaker": "Alice", "style": "calm"},
		"turns": []any{
			map[string]any{
				"text":           "Hi",
				"speechMetadata": map[string]any{"speaker": "Alice", "style": "cheerful"},
			},
			map[string]any{"text": "Bye"},
		},
		"responseFormat": rf,
	}
	opts, recognized := speechModelOptionsFromProviderOptions(merged)
	if opts.SpeechMetadata == nil || opts.SpeechMetadata.Speaker != "Alice" || opts.SpeechMetadata.Style != "calm" {
		t.Errorf("SpeechMetadata = %+v", opts.SpeechMetadata)
	}
	if len(opts.Turns) != 2 || opts.Turns[0].Text != "Hi" || opts.Turns[0].SpeechMetadata == nil || opts.Turns[0].SpeechMetadata.Style != "cheerful" {
		t.Errorf("Turns = %+v", opts.Turns)
	}
	if opts.Turns[1].SpeechMetadata != nil {
		t.Errorf("Turns[1].SpeechMetadata = %+v, want nil", opts.Turns[1].SpeechMetadata)
	}
	if !reflect.DeepEqual(opts.ResponseFormat, rf) {
		t.Errorf("ResponseFormat = %#v, want %#v", opts.ResponseFormat, rf)
	}
	rf["mutated"] = true
	if _, ok := opts.ResponseFormat["mutated"]; ok {
		t.Error("ResponseFormat aliased caller map")
	}
	if len(recognized) != 3 {
		t.Errorf("recognized = %v, want 3 keys", recognized)
	}
}

// ---- Legacy DoGenerate tests ----

func TestSpeech_DoGenerate_DefaultVoice_Kore(t *testing.T) {
	t.Parallel()
	var capturedBody map[string]any
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if err := decodeJSON(r.Body, &capturedBody); err != nil {
			t.Fatalf("failed to decode body: %v", err)
		}
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if len(result.Audio) == 0 {
		t.Error("Audio should not be empty")
	}

	genCfg := capturedBody["generationConfig"].(map[string]any)
	speechConfig := genCfg["speechConfig"].(map[string]any)
	voiceConfig := speechConfig["voiceConfig"].(map[string]any)
	pvc := voiceConfig["prebuiltVoiceConfig"].(map[string]any)
	if pvc["voiceName"] != "Kore" {
		t.Errorf("voiceName = %q, want 'Kore'", pvc["voiceName"])
	}
}

func TestSpeech_DoGenerate_DefaultSampleRate_24000(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	meta := result.ProviderMetadata["google"].(map[string]any)
	if meta["sampleRate"] != 24000 {
		t.Errorf("sampleRate = %v, want 24000", meta["sampleRate"])
	}
}

func TestSpeech_DoGenerate_WAVOutputFormat(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:         "hello",
		OutputFormat: "wav",
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if len(result.Audio) != 44+len(pcmData()) {
		t.Errorf("Audio length = %d, want %d (44-byte WAV header + PCM)", len(result.Audio), 44+len(pcmData()))
	}
	if string(result.Audio[0:4]) != "RIFF" {
		t.Errorf("Audio[0:4] = %q, want 'RIFF'", string(result.Audio[0:4]))
	}
	if string(result.Audio[8:12]) != "WAVE" {
		t.Errorf("Audio[8:12] = %q, want 'WAVE'", string(result.Audio[8:12]))
	}
}

func TestSpeech_DoGenerate_LegacyPreservesNativeWAV(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/wav",
							"data": "` + nativeWAVBase64 + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if !bytes.Equal(result.Audio, nativeWAVBytes(t)) {
		t.Fatalf("Audio modified native WAV: got len %d, want %d", len(result.Audio), len(nativeWAVBytes(t)))
	}
}

func TestSpeech_DoGenerate_PCMOutputFormat(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:         "hello",
		OutputFormat: "pcm",
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if len(result.Audio) != len(pcmData()) {
		t.Errorf("Audio length = %d, want %d (raw PCM, no header)", len(result.Audio), len(pcmData()))
	}
	if !hasWarning(result.Warnings, "unsupported", "outputFormat:pcm") {
		t.Error("expected warning for pcm outputFormat")
	}
}

func TestSpeech_DoGenerate_MultiSpeakerVoiceConfig(t *testing.T) {
	t.Parallel()
	var capturedBody map[string]any
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if err := decodeJSON(r.Body, &capturedBody); err != nil {
			t.Fatalf("failed to decode body: %v", err)
		}
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:            "s1: hello",
		Voice:           "Femma",
		Instructions:    "narrate",
		ProviderOptions: ProviderOptions{"google": map[string]any{"multiSpeakerVoiceConfig": map[string]any{"speakerVoiceConfigs": []any{map[string]any{"speaker": "s1", "voiceConfig": map[string]any{"voiceName": "Kore"}}}}}},
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}

	genCfg := capturedBody["generationConfig"].(map[string]any)
	speechConfig := genCfg["speechConfig"].(map[string]any)
	if _, ok := speechConfig["voiceConfig"]; ok {
		t.Error("voiceConfig should not be present when multiSpeakerVoiceConfig is set")
	}
	msvc := speechConfig["multiSpeakerVoiceConfig"].(map[string]any)
	svcs := msvc["speakerVoiceConfigs"].([]any)
	if len(svcs) != 1 {
		t.Fatalf("len(svcs) = %d, want 1", len(svcs))
	}
	svc := svcs[0].(map[string]any)
	if svc["speaker"] != "s1" {
		t.Errorf("speaker = %q, want 's1'", svc["speaker"])
	}
}

func TestSpeech_DoGenerate_LegacyRejectsStructuredTurnsAndMetadata(t *testing.T) {
	t.Parallel()
	for _, po := range []ProviderOptions{
		{"google": {"turns": []any{map[string]any{"text": "hi"}}}},
		{"google": {"speechMetadata": map[string]any{"style": "excited"}}},
	} {
		called := false
		mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
			called = true
		})
		m := stubSpeechModelFor(mf, "gemini-3.1-flash-tts-preview")
		_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hi", ProviderOptions: po})
		mf.Close()
		if _, ok := errors.AsType[InvalidPromptError](err); !ok {
			t.Fatalf("po=%#v err=%T (%v), want InvalidPromptError", po, err, err)
		}
		if called {
			t.Fatalf("po=%#v sent HTTP request before failing validation", po)
		}
	}
}

func TestSpeech_DoGenerate_Warnings_Speed(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:  "hello",
		Speed: 1.5,
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if !hasWarning(result.Warnings, "unsupported", "speed") {
		t.Error("expected warning for speed")
	}
}

// TestSpeech_DoGenerate_LanguageForwarding verifies 3c6fb432 forwards explicit
// language codes as speechConfig.languageCode for single-voice and multi-speaker
// requests, omits "" and "auto", and emits no unsupported-language warning.
func TestSpeech_DoGenerate_LanguageForwarding(t *testing.T) {
	t.Parallel()

	multiSpeaker := map[string]any{
		"speakerVoiceConfigs": []any{
			map[string]any{"speaker": "Joe", "voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": "Kore"}}},
			map[string]any{"speaker": "Jane", "voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": "Puck"}}},
		},
	}

	cases := []struct {
		name     string
		modelID  string
		opts     SpeechGenerateOptions
		wantCode string
		wantSet  bool
	}{
		{
			name:     "legacy single voice explicit de-DE",
			modelID:  "gemini-2.5-flash-preview-tts",
			opts:     SpeechGenerateOptions{Text: "Hallo.", Language: "de-DE"},
			wantCode: "de-DE",
			wantSet:  true,
		},
		{
			name:    "legacy single voice auto omitted",
			modelID: "gemini-2.5-flash-preview-tts",
			opts:    SpeechGenerateOptions{Text: "Hello.", Language: "auto"},
			wantSet: false,
		},
		{
			name:    "legacy single voice empty omitted",
			modelID: "gemini-2.5-flash-preview-tts",
			opts:    SpeechGenerateOptions{Text: "Hello.", Language: ""},
			wantSet: false,
		},
		{
			name:     "modern single voice bare ISO en",
			modelID:  "gemini-3.8-flash-tts",
			opts:     SpeechGenerateOptions{Text: "Hello.", Language: "en"},
			wantCode: "en",
			wantSet:  true,
		},
		{
			name:    "modern multi speaker explicit de-DE",
			modelID: "gemini-3.8-flash-tts",
			opts: SpeechGenerateOptions{
				Text:     "",
				Language: "de-DE",
				ProviderOptions: ProviderOptions{
					"google": {
						"multiSpeakerVoiceConfig": multiSpeaker,
						"turns": []any{
							map[string]any{"text": "Hallo.", "speechMetadata": map[string]any{"speaker": "Joe"}},
							map[string]any{"text": "Hi.", "speechMetadata": map[string]any{"speaker": "Jane"}},
						},
					},
				},
			},
			wantCode: "de-DE",
			wantSet:  true,
		},
		{
			name:    "modern multi speaker auto omitted",
			modelID: "gemini-3.8-flash-tts",
			opts: SpeechGenerateOptions{
				Text:     "",
				Language: "auto",
				ProviderOptions: ProviderOptions{
					"google": {
						"multiSpeakerVoiceConfig": multiSpeaker,
						"turns": []any{
							map[string]any{"text": "Hello.", "speechMetadata": map[string]any{"speaker": "Joe"}},
						},
					},
				},
			},
			wantSet: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				if err := decodeJSON(r.Body, &capturedBody); err != nil {
					t.Fatalf("decode body: %v", err)
				}
				w.Write([]byte(`{
					"candidates": [{
						"content": {
							"parts": [{
								"inlineData": {
									"mimeType": "audio/wav",
									"data": "` + nativeWAVBase64 + `"
								}
							}]
						}
					}]
				}`))
			})
			defer mf.Close()

			m := stubSpeechModelFor(mf, tc.modelID)
			result, err := m.DoGenerate(t.Context(), tc.opts)
			if err != nil {
				t.Fatalf("DoGenerate failed: %v", err)
			}
			for _, w := range result.Warnings {
				if w.Feature == "language" {
					t.Errorf("unexpected language warning: %+v", w)
				}
			}
			sc := capturedBody["generationConfig"].(map[string]any)["speechConfig"].(map[string]any)
			got, ok := sc["languageCode"]
			if ok != tc.wantSet {
				t.Fatalf("languageCode present = %v, want %v (speechConfig=%#v)", ok, tc.wantSet, sc)
			}
			if tc.wantSet && got != tc.wantCode {
				t.Errorf("languageCode = %v, want %q", got, tc.wantCode)
			}
		})
	}
}

func TestSpeech_DoGenerate_Warnings_UnknownOutputFormat(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:         "hello",
		OutputFormat: "mp3",
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if string(result.Audio[0:4]) != "RIFF" {
		t.Errorf("Audio[0:4] = %q, want 'RIFF' (fallback to wav)", string(result.Audio[0:4]))
	}
	if !hasWarning(result.Warnings, "unsupported", "outputFormat") {
		t.Error("expected warning for unknown outputFormat")
	}
}

func TestSpeech_DoGenerate_Warnings_MultiSpeakerWithVoice(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:            "s1: hello",
		Voice:           "Femma",
		ProviderOptions: ProviderOptions{"google": map[string]any{"multiSpeakerVoiceConfig": map[string]any{"speakerVoiceConfigs": []any{map[string]any{"speaker": "s1", "voiceConfig": map[string]any{"voiceName": "Kore"}}}}}},
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if !hasWarning(result.Warnings, "unsupported", "voice with multiSpeakerVoiceConfig") {
		t.Error("expected warning for voice with multiSpeakerVoiceConfig")
	}
}

func TestSpeech_DoGenerate_Warnings_MultiSpeakerWithInstructions(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	result, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:            "s1: hello",
		Instructions:    "narrate",
		ProviderOptions: ProviderOptions{"google": map[string]any{"multiSpeakerVoiceConfig": map[string]any{"speakerVoiceConfigs": []any{map[string]any{"speaker": "s1", "voiceConfig": map[string]any{"voiceName": "Kore"}}}}}},
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}
	if !hasWarning(result.Warnings, "unsupported", "instructions with multiSpeakerVoiceConfig") {
		t.Error("expected warning for instructions with multiSpeakerVoiceConfig")
	}
}

func TestSpeech_DoGenerate_Instructions_Prepended(t *testing.T) {
	t.Parallel()
	var capturedBody map[string]any
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if err := decodeJSON(r.Body, &capturedBody); err != nil {
			t.Fatalf("failed to decode body: %v", err)
		}
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{
		Text:         "hello",
		Instructions: "read slowly",
	})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}

	contents := capturedBody["contents"].([]any)
	parts := contents[0].(map[string]any)["parts"].([]any)
	text := parts[0].(map[string]any)["text"].(string)
	if text != "read slowly: hello" {
		t.Errorf("text = %q, want 'read slowly: hello'", text)
	}
}

func TestSpeech_DoGenerate_ResponseModalities_AUDIO(t *testing.T) {
	t.Parallel()
	var capturedBody map[string]any
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		if err := decodeJSON(r.Body, &capturedBody); err != nil {
			t.Fatalf("failed to decode body: %v", err)
		}
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": [{
						"inlineData": {
							"mimeType": "audio/L16;rate=24000",
							"data": "` + pcmBase64() + `"
						}
					}]
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if err != nil {
		t.Fatalf("DoGenerate failed: %v", err)
	}

	genCfg := capturedBody["generationConfig"].(map[string]any)
	modalities := genCfg["responseModalities"].([]any)
	if len(modalities) != 1 || modalities[0] != "AUDIO" {
		t.Errorf("responseModalities = %v, want [AUDIO]", modalities)
	}
}

// ---- Gemini 3.8 TTS tests (26933191) ----

func TestGemini38TTS_StructuredMetadataAndTurns(t *testing.T) {
	t.Parallel()
	modernModels := []string{
		"gemini-3.8-flash-tts",
		"gemini-3.8-flash-lite-tts",
		"custom-tts-model",
	}
	multiSpeaker := map[string]any{
		"speakerVoiceConfigs": []any{
			map[string]any{"speaker": "Joe", "voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": "Kore"}}},
			map[string]any{"speaker": "Jane", "voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": "Puck"}}},
		},
	}

	for _, modelID := range modernModels {
		t.Run(modelID+"/instructions mapped to speechMetadata", func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				decodeJSON(r.Body, &capturedBody)
				w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/wav","data":"` + nativeWAVBase64 + `"}}]}}]}`))
			})
			defer mf.Close()

			result, err := stubSpeechModelFor(mf, modelID).DoGenerate(t.Context(), SpeechGenerateOptions{
				Text:         "Hello. <laugh> How are you?",
				Instructions: "whispering",
			})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			parts := capturedBody["contents"].([]any)[0].(map[string]any)["parts"].([]any)
			p0 := parts[0].(map[string]any)
			if p0["text"] != "Hello. <laugh> How are you?" {
				t.Errorf("text = %q", p0["text"])
			}
			sm := p0["speechMetadata"].(map[string]any)
			if sm["style"] != "whispering" {
				t.Errorf("speechMetadata = %#v, want style=whispering", sm)
			}
			if !bytes.Equal(result.Audio, nativeWAVBytes(t)) {
				t.Error("native WAV was modified")
			}
			if len(result.Warnings) != 0 {
				t.Errorf("warnings = %+v, want none", result.Warnings)
			}
		})

		t.Run(modelID+"/empty style overrides instructions", func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				decodeJSON(r.Body, &capturedBody)
				w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/wav","data":"` + nativeWAVBase64 + `"}}]}}]}`))
			})
			defer mf.Close()

			_, err := stubSpeechModelFor(mf, modelID).DoGenerate(t.Context(), SpeechGenerateOptions{
				Text:         "Hello",
				Instructions: "excited",
				ProviderOptions: ProviderOptions{
					"google": {"speechMetadata": map[string]any{"style": ""}},
				},
			})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			p0 := capturedBody["contents"].([]any)[0].(map[string]any)["parts"].([]any)[0].(map[string]any)
			sm := p0["speechMetadata"].(map[string]any)
			style, ok := sm["style"]
			if !ok || style != "" {
				t.Errorf("speechMetadata = %#v, want explicit style:\"\"", sm)
			}
		})

		t.Run(modelID+"/multi-speaker turns with speaker and style override", func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				decodeJSON(r.Body, &capturedBody)
				w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/wav","data":"` + nativeWAVBase64 + `"}}]}}]}`))
			})
			defer mf.Close()

			result, err := stubSpeechModelFor(mf, modelID).DoGenerate(t.Context(), SpeechGenerateOptions{
				Text:         "",
				Instructions: "speaking slowly",
				ProviderOptions: ProviderOptions{
					"google": {
						"multiSpeakerVoiceConfig": multiSpeaker,
						"turns": []any{
							map[string]any{"text": "Hi.", "speechMetadata": map[string]any{"speaker": "Joe"}},
							map[string]any{"text": "<sigh> Hello.", "speechMetadata": map[string]any{"speaker": "Jane", "style": ""}},
						},
					},
				},
			})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			parts := capturedBody["contents"].([]any)[0].(map[string]any)["parts"].([]any)
			if len(parts) != 2 {
				t.Fatalf("len(parts) = %d, want 2", len(parts))
			}
			want0 := map[string]any{"text": "Hi.", "speechMetadata": map[string]any{"speaker": "Joe", "style": "speaking slowly"}}
			want1 := map[string]any{"text": "<sigh> Hello.", "speechMetadata": map[string]any{"speaker": "Jane", "style": ""}}
			if !reflect.DeepEqual(parts[0], want0) || !reflect.DeepEqual(parts[1], want1) {
				t.Errorf("parts = %#v", parts)
			}
			if len(result.Warnings) != 0 {
				t.Errorf("warnings = %+v, want none", result.Warnings)
			}
		})

		t.Run(modelID+"/warns when turns replace non-empty text", func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				decodeJSON(r.Body, &capturedBody)
				w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/wav","data":"` + nativeWAVBase64 + `"}}]}}]}`))
			})
			defer mf.Close()

			result, err := stubSpeechModelFor(mf, modelID).DoGenerate(t.Context(), SpeechGenerateOptions{
				Text:            "Ignored",
				ProviderOptions: ProviderOptions{"google": {"turns": []any{map[string]any{"text": "Spoken"}}}},
			})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			if !hasWarning(result.Warnings, "unsupported", "text") {
				t.Errorf("warnings = %+v, want feature=text", result.Warnings)
			}
			p0 := capturedBody["contents"].([]any)[0].(map[string]any)["parts"].([]any)[0].(map[string]any)
			if p0["text"] != "Spoken" {
				t.Errorf("parts[0].text = %q, want Spoken", p0["text"])
			}
		})
	}
}

func TestGemini38TTS_Validation(t *testing.T) {
	t.Parallel()
	multiSpeaker := map[string]any{
		"speakerVoiceConfigs": []any{
			map[string]any{"speaker": "Joe", "voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": "Kore"}}},
		},
	}

	cases := []struct {
		name    string
		opts    SpeechGenerateOptions
		wantMsg string
	}{
		{
			name:    "top-level voice_ custom voice",
			opts:    SpeechGenerateOptions{Text: "Hello", Voice: "voice_custom"},
			wantMsg: "Custom voices are not supported",
		},
		{
			name:    "top-level voicekey_ custom voice",
			opts:    SpeechGenerateOptions{Text: "Hello", Voice: "voicekey_custom"},
			wantMsg: "Custom voices are not supported",
		},
		{
			name: "multi-speaker custom voice field",
			opts: SpeechGenerateOptions{
				Text: "",
				ProviderOptions: ProviderOptions{
					"google": {
						"turns": []any{map[string]any{"text": "Hello", "speechMetadata": map[string]any{"speaker": "Joe"}}},
						"multiSpeakerVoiceConfig": map[string]any{
							"speakerVoiceConfigs": []any{
								map[string]any{"speaker": "Joe", "voiceConfig": map[string]any{"voice": "voice_custom"}},
							},
						},
					},
				},
			},
			wantMsg: "Custom voices are not supported",
		},
		{
			name: "conflicting global speechMetadata and turns",
			opts: SpeechGenerateOptions{
				Text: "",
				ProviderOptions: ProviderOptions{
					"google": {
						"speechMetadata": map[string]any{"style": "excited"},
						"turns":          []any{map[string]any{"text": "Hello"}},
					},
				},
			},
			wantMsg: "Set speechMetadata on each turn",
		},
		{
			name: "missing speaker in multi-speaker turn",
			opts: SpeechGenerateOptions{
				Text: "",
				ProviderOptions: ProviderOptions{
					"google": {
						"multiSpeakerVoiceConfig": multiSpeaker,
						"turns":                   []any{map[string]any{"text": "Hello", "speechMetadata": map[string]any{}}},
					},
				},
			},
			wantMsg: "Every multi-speaker turn must specify",
		},
		{
			name: "unconfigured speaker in multi-speaker turn",
			opts: SpeechGenerateOptions{
				Text: "",
				ProviderOptions: ProviderOptions{
					"google": {
						"multiSpeakerVoiceConfig": multiSpeaker,
						"turns":                   []any{map[string]any{"text": "Hello", "speechMetadata": map[string]any{"speaker": "Unknown"}}},
					},
				},
			},
			wantMsg: "Every multi-speaker turn must specify",
		},
		{
			name: "labelled transcript without structured turns",
			opts: SpeechGenerateOptions{
				Text:            "Joe: Hi.",
				ProviderOptions: ProviderOptions{"google": {"multiSpeakerVoiceConfig": multiSpeaker}},
			},
			wantMsg: "Every multi-speaker turn must specify",
		},
		{
			name:    "empty top-level transcript",
			opts:    SpeechGenerateOptions{Text: "", Instructions: "Whisper"},
			wantMsg: "non-empty transcript",
		},
		{
			name: "empty turns even with non-empty top-level text",
			opts: SpeechGenerateOptions{
				Text:            "Ignored",
				ProviderOptions: ProviderOptions{"google": {"turns": []any{map[string]any{"text": ""}}}},
			},
			wantMsg: "non-empty transcript",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			called := false
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				called = true
			})
			defer mf.Close()

			_, err := stubSpeechModelFor(mf, "gemini-3.8-flash-tts").DoGenerate(t.Context(), tc.opts)
			ip, ok := errors.AsType[InvalidPromptError](err)
			if !ok {
				t.Fatalf("err = %T (%v), want InvalidPromptError", err, err)
			}
			if !strings.Contains(ip.Message, tc.wantMsg) {
				t.Errorf("err.Message = %q, want substring %q", ip.Message, tc.wantMsg)
			}
			if called {
				t.Fatal("sent HTTP request before failing validation")
			}
		})
	}
}

func TestGemini38TTS_OutputFormats(t *testing.T) {
	t.Parallel()
	raw := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	rawB64 := base64.StdEncoding.EncodeToString(raw)

	cases := []struct {
		format    string
		wantMime  string
		respMime  string
		respData  string
		wantAudio []byte
		wantRate  int
	}{
		{"pcm", "AUDIO_L16", "audio/l16; rate=24000; channels=1", rawB64, raw, 24000},
		{"audio/l16", "AUDIO_L16", "audio/l16; rate=24000; channels=1", rawB64, raw, 24000},
		{"mulaw", "AUDIO_MULAW", "audio/mulaw; rate=24000; channels=1", rawB64, raw, 24000},
		{"audio/mulaw", "AUDIO_MULAW", "audio/mulaw; rate=24000; channels=1", rawB64, raw, 24000},
		{"alaw", "AUDIO_ALAW", "audio/alaw; rate=16000; channels=1", rawB64, raw, 16000},
		{"audio/alaw", "AUDIO_ALAW", "audio/alaw; rate=16000; channels=1", rawB64, raw, 16000},
		{"wav", "AUDIO_WAV", "audio/wav", nativeWAVBase64, nativeWAVBytes(t), 24000},
		{"audio/wav", "AUDIO_WAV", "audio/wav", nativeWAVBase64, nativeWAVBytes(t), 24000},
	}

	for _, tc := range cases {
		t.Run(tc.format, func(t *testing.T) {
			var capturedBody map[string]any
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				decodeJSON(r.Body, &capturedBody)
				w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"` + tc.respMime + `","data":"` + tc.respData + `"}}]}}]}`))
			})
			defer mf.Close()

			result, err := stubSpeechModelFor(mf, "gemini-3.8-flash-tts").DoGenerate(t.Context(), SpeechGenerateOptions{
				Text:         "Hello",
				OutputFormat: tc.format,
			})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			rf := capturedBody["generationConfig"].(map[string]any)["responseFormat"].(map[string]any)
			audioFmt := rf["audio"].(map[string]any)
			if audioFmt["mimeType"] != tc.wantMime {
				t.Errorf("responseFormat.audio.mimeType = %v, want %q", audioFmt["mimeType"], tc.wantMime)
			}
			if !bytes.Equal(result.Audio, tc.wantAudio) {
				t.Errorf("Audio = %v, want %v", result.Audio, tc.wantAudio)
			}
			if len(result.Warnings) != 0 {
				t.Errorf("warnings = %+v, want none", result.Warnings)
			}
			meta := result.ProviderMetadata["google"].(map[string]any)
			if meta["sampleRate"] != tc.wantRate {
				t.Errorf("sampleRate = %v, want %d", meta["sampleRate"], tc.wantRate)
			}
		})
	}
}

// ---- Usage propagation test (8c659885) ----

func TestSpeech_DoGenerate_UsagePropagated(t *testing.T) {
	t.Parallel()
	for _, modelID := range []string{"gemini-2.5-flash-preview-tts", "gemini-3.8-flash-tts"} {
		t.Run(modelID, func(t *testing.T) {
			mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
				w.Write([]byte(`{
					"candidates": [{
						"content": {
							"parts": [{
								"inlineData": {
									"mimeType": "audio/wav",
									"data": "` + nativeWAVBase64 + `"
								}
							}]
						}
					}],
					"usageMetadata": {
						"promptTokenCount": 6,
						"cachedContentTokenCount": 5,
						"candidatesTokenCount": 67,
						"totalTokenCount": 73,
						"candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 67}]
					}
				}`))
			})
			defer mf.Close()

			result, err := stubSpeechModelFor(mf, modelID).DoGenerate(t.Context(), SpeechGenerateOptions{Text: "Hello."})
			if err != nil {
				t.Fatalf("DoGenerate error = %v", err)
			}
			if result.Usage.InputTokens.Total == nil || *result.Usage.InputTokens.Total != 6 {
				t.Errorf("InputTokens.Total = %v, want 6", result.Usage.InputTokens.Total)
			}
			if result.Usage.InputTokens.CacheRead == nil || *result.Usage.InputTokens.CacheRead != 5 {
				t.Errorf("InputTokens.CacheRead = %v, want 5", result.Usage.InputTokens.CacheRead)
			}
			if result.Usage.InputTokens.NoCache == nil || *result.Usage.InputTokens.NoCache != 1 {
				t.Errorf("InputTokens.NoCache = %v, want 1", result.Usage.InputTokens.NoCache)
			}
			if result.Usage.OutputTokens.Total == nil || *result.Usage.OutputTokens.Total != 67 {
				t.Errorf("OutputTokens.Total = %v, want 67", result.Usage.OutputTokens.Total)
			}
			if result.Usage.OutputTokens.Text == nil || *result.Usage.OutputTokens.Text != 67 {
				t.Errorf("OutputTokens.Text = %v, want 67", result.Usage.OutputTokens.Text)
			}
			if len(result.Usage.Raw) == 0 {
				t.Error("Usage.Raw is empty, want raw usageMetadata JSON")
			}
		})
	}
}

// ---- Error tests ----

func TestSpeech_DoGenerate_EmptyAudio(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{
			"candidates": [{
				"content": {
					"parts": []
				}
			}]
		}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_SPEECH_GENERATION_ERROR" {
		t.Errorf("Type = %q, want GOOGLE_SPEECH_GENERATION_ERROR", apiErr.Type)
	}
}

func TestSpeech_DoGenerate_NoCandidates(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"candidates": []}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	apiErr, ok := errors.AsType[*APICallError](err)
	if !ok {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
	if apiErr.Type != "GOOGLE_SPEECH_GENERATION_ERROR" {
		t.Errorf("Type = %q, want GOOGLE_SPEECH_GENERATION_ERROR", apiErr.Type)
	}
}

func TestSpeech_DoGenerate_APIError(t *testing.T) {
	t.Parallel()
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"error": {"message": "internal error"}}`))
	})
	defer mf.Close()
	m := stubSpeechModel(mf)

	_, err := m.DoGenerate(t.Context(), SpeechGenerateOptions{Text: "hello"})
	if _, ok := errors.AsType[*APICallError](err); !ok {
		t.Fatalf("expected *APICallError, got %T: %v", err, err)
	}
}

// decodeJSON reads all bytes from r and unmarshals them into out.
func decodeJSON(r io.Reader, out *map[string]any) error {
	data, err := io.ReadAll(r)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, out)
}

func TestSpeech_NormalizedModelAndResponseFormatNoWAVWrap(t *testing.T) {
	if usesStructuredSpeechModel("models/gemini-2.5-flash-preview-tts") {
		t.Error("expected prefixed gemini-2.5 TTS model to be legacy")
	}
	if usesStructuredSpeechModel("GEMINI-3.1-FLASH-TTS") {
		t.Error("expected uppercased gemini-3.1 TTS model to be legacy")
	}

	rawPCM := []byte{1, 2, 3, 4}
	mf := newSpeechMockFetcher(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/L16;rate=24000","data":"` + base64.StdEncoding.EncodeToString(rawPCM) + `"}}]}}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`))
	})
	defer mf.Close()

	p := &googleProvider{baseURL: mf.URL(), name: "google", headers: http.Header{}, fetch: mf, apiKey: "k", logger: noopLogger{}}
	res, err := p.SpeechModel("gemini-3.8-flash-tts").DoGenerate(t.Context(), SpeechGenerateOptions{
		Text: "hi",
		ProviderOptions: ProviderOptions{
			"google": {"responseFormat": map[string]any{"audio": map[string]any{"mimeType": "AUDIO_L16"}}},
		},
	})
	if err != nil {
		t.Fatalf("DoGenerate: %v", err)
	}
	if !bytes.Equal(res.Audio, rawPCM) {
		t.Errorf("expected raw PCM bytes without WAV header, got %v", res.Audio)
	}
}
