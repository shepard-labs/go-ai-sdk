package openai

import (
	"bytes"
	"encoding/base64"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestValidateDownloadURLSSRFGuard(t *testing.T) {
	blocked := []string{
		"file:///etc/passwd",
		"ftp://example.com/a.png",
		"data:image/png;base64,AAAA",
		"gopher://example.com/",
		"ws://example.com/a.png",
		"http:///path-only",
		"https://",
		"not a url with spaces",
		"http://localhost/a.png",
		"http://LOCALHOST./a.png",
		"http://sub.localhost/a.png",
		"http://foo.local/a.png",
		"http://foo.local./a.png",
		"http://metadata.google.internal/a.png",
		"http://127.0.0.1/a.png",
		"http://127.8.9.10:8080/a.png",
		"http://10.0.0.5/a.png",
		"http://172.16.0.1/a.png",
		"http://172.31.255.255/a.png",
		"http://192.168.1.1/a.png",
		"http://0.0.0.0/a.png",
		"http://169.254.169.254/latest/meta-data",
		"http://169.254.1.1/a.png",
		"http://100.64.0.1/a.png",
		"http://100.127.255.254/a.png",
		"http://224.0.0.1/a.png",
		"http://239.255.1.1/a.png",
		"http://[::1]/a.png",
		"http://[::]/a.png",
		"http://[fe80::1]/a.png",
		"http://[fc00::1]/a.png",
		"http://[fd12:3456::1]/a.png",
		"http://[ff02::1]/a.png",
		"http://[ff00::1]/a.png",
		"http://[::ffff:127.0.0.1]/a.png",
		"http://[::ffff:10.0.0.1]/a.png",
		"http://[::ffff:169.254.169.254]/a.png",
		"http://[::ffff:192.168.0.1]/a.png",
	}
	for _, raw := range blocked {
		if u, err := validateDownloadURL(raw); err == nil {
			t.Errorf("validateDownloadURL(%q) = %v, want error", raw, u)
		}
	}

	allowed := []string{
		"https://cdn.test/image.png",
		"http://example.com/a.jpg",
		"HTTPS://CDN.TEST/UPPER.PNG",
		"https://93.184.216.34/a.png",
		"http://100.63.255.255/a.png",
		"http://100.128.0.1/a.png",
		"https://localhost.example.com/a.png",
	}
	for _, raw := range allowed {
		if _, err := validateDownloadURL(raw); err != nil {
			t.Errorf("validateDownloadURL(%q) unexpected error: %v", raw, err)
		}
	}
}

func TestImageDownloadURLBlocksPrivateAndMetadataTargets(t *testing.T) {
	var rtCalls int
	rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		rtCalls++
		return response(200, "secret"), nil
	})
	p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
	p.downloadFetch = &http.Client{Transport: rt}
	m := p.Image("gpt-image-1").(*openaiImageModel)

	for _, target := range []string{
		"http://127.0.0.1/admin",
		"http://169.254.169.254/latest/meta-data/iam",
		"http://[::1]/",
		"http://localhost:8080/",
		"file:///etc/passwd",
	} {
		_, _, err := m.downloadURL(t.Context(), target)
		if err == nil {
			t.Errorf("downloadURL(%q) should fail SSRF validation", target)
		}
	}
	if rtCalls != 0 {
		t.Errorf("transport should never be hit for blocked URLs, got %d calls", rtCalls)
	}
}

func TestImageDownloadRedirectPolicy(t *testing.T) {
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}

	t.Run("redirect to metadata IP blocked and auto-redirect disabled on client", func(t *testing.T) {
		var mu sync.Mutex
		var fetched []string
		autoRedirectChecks := 0
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			mu.Lock()
			fetched = append(fetched, req.URL.String())
			mu.Unlock()
			resp := response(302, "")
			switch req.URL.String() {
			case "https://cdn.test/start.png":
				resp.Header.Set("Location", "/step2.png")
			case "https://cdn.test/step2.png":
				resp.Header.Set("Location", "http://169.254.169.254/latest/meta-data")
			default:
				return response(200, string(pngBytes)), nil
			}
			return resp, nil
		})
		origClient := &http.Client{
			Transport: rt,
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				autoRedirectChecks++
				return nil
			},
		}
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = origClient

		_, _, err := p.Image("gpt-image-1").(*openaiImageModel).downloadURL(t.Context(), "https://cdn.test/start.png")
		if err == nil {
			t.Fatal("expected error for redirect to cloud metadata IP")
		}
		if autoRedirectChecks != 0 {
			t.Errorf("original client CheckRedirect should not run (redirects must be manual), ran %d times", autoRedirectChecks)
		}
		if origClient.CheckRedirect == nil {
			t.Error("original http.Client must not be mutated by downloadURL")
		}
		mu.Lock()
		defer mu.Unlock()
		for _, u := range fetched {
			if strings.Contains(u, "169.254.169.254") {
				t.Errorf("metadata IP request should never be issued: %v", fetched)
			}
		}
		if len(fetched) != 2 {
			t.Errorf("expected 2 hop requests before block, got %d: %v", len(fetched), fetched)
		}
	})

	t.Run("HTTPS to HTTP downgrade rejected", func(t *testing.T) {
		var urls []string
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			urls = append(urls, req.URL.String())
			if req.URL.String() == "https://cdn.test/a.png" {
				resp := response(302, "")
				resp.Header.Set("Location", "http://cdn.test/b.png")
				return resp, nil
			}
			return response(200, string(pngBytes)), nil
		})
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = &http.Client{Transport: rt}

		_, _, err := p.Image("gpt-image-1").(*openaiImageModel).downloadURL(t.Context(), "https://cdn.test/a.png")
		if err == nil || !strings.Contains(err.Error(), "downgrade") {
			t.Fatalf("expected HTTPS->HTTP downgrade error, got %v", err)
		}
		if len(urls) != 1 {
			t.Errorf("downgrade target must not be requested: %v", urls)
		}
	})

	t.Run("relative redirects resolve and succeed", func(t *testing.T) {
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			switch req.URL.String() {
			case "https://cdn.test/dir/a.png":
				resp := response(307, "")
				resp.Header.Set("Location", "sub/b.png")
				return resp, nil
			case "https://cdn.test/dir/sub/b.png":
				resp := response(308, "")
				resp.Header.Set("Location", "../final/pic.png")
				return resp, nil
			case "https://cdn.test/dir/final/pic.png":
				resp := response(200, string(pngBytes))
				resp.Header.Set("Content-Type", "image/png")
				return resp, nil
			default:
				return response(404, "unexpected"), nil
			}
		})
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = &http.Client{Transport: rt}
		data, ct, err := p.Image("gpt-image-1").(*openaiImageModel).downloadURL(t.Context(), "https://cdn.test/dir/a.png")
		if err != nil {
			t.Fatalf("downloadURL: %v", err)
		}
		if !bytes.Equal(data, pngBytes) || ct != "image/png" {
			t.Errorf("data=%q ct=%q", data, ct)
		}
	})

	t.Run("redirect loop capped at 10 hops", func(t *testing.T) {
		calls := 0
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			calls++
			resp := response(302, "")
			resp.Header.Set("Location", "https://cdn.test/loop.png")
			return resp, nil
		})
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = &http.Client{Transport: rt}
		_, _, err := p.Image("gpt-image-1").(*openaiImageModel).downloadURL(t.Context(), "https://cdn.test/loop.png")
		if err == nil {
			t.Fatal("expected redirect limit error")
		}
		if calls != maxImageDownloadRedirects+1 {
			t.Errorf("requests = %d, want %d (initial + 10 hops)", calls, maxImageDownloadRedirects+1)
		}
	})

	t.Run("redirect to non-http scheme rejected", func(t *testing.T) {
		rt := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			resp := response(302, "")
			resp.Header.Set("Location", "file:///etc/passwd")
			return resp, nil
		})
		p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
		p.downloadFetch = &http.Client{Transport: rt}
		_, _, err := p.Image("gpt-image-1").(*openaiImageModel).downloadURL(t.Context(), "https://cdn.test/a.png")
		if err == nil {
			t.Fatal("expected error for file:// redirect")
		}
	})
}

func TestImageEditSSRFBlocksBeforeUploadAndDownload(t *testing.T) {
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	p.downloadFetch = &http.Client{Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		t.Errorf("unexpected network round trip to %s", req.URL)
		return response(200, "x"), nil
	})}
	_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "edit",
		Files:  []ImageFile{{Type: "url", URL: "http://169.254.169.254/latest/meta-data"}},
	})
	if err == nil {
		t.Fatal("expected SSRF error")
	}
	if f.count() != 0 {
		t.Errorf("no upload POST expected on SSRF rejection, got %d", f.count())
	}
}

func TestWriteMultipartFileCRLFInjection(t *testing.T) {
	pngHeader := []byte{0x89, 'P', 'N', 'G', 0, 0, 0, 0}
	cases := []struct {
		name     string
		field    string
		filename string
		ct       string
	}{
		{
			name:     "CRLF in field and filename and content-type",
			field:    "image\"\r\nX-Field-Injected: yes",
			filename: "../../evil\"\r\nX-File-Injected: yes.png",
			ct:       "image/png\r\nX-CT-Injected: yes",
		},
		{
			name:     "bare LF and control chars",
			field:    "img\nX-LF: 1",
			filename: "a\nX-LF-File: 1\x00\x7f.png",
			ct:       "image/png\nX-CT-LF: 1",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			payload := []byte("payload-bytes")
			var buf bytes.Buffer
			w := multipart.NewWriter(&buf)
			if err := writeMultipartFile(w, tc.field, tc.filename, tc.ct, payload); err != nil {
				t.Fatalf("writeMultipartFile: %v", err)
			}
			if err := w.Close(); err != nil {
				t.Fatalf("close: %v", err)
			}
			raw := buf.String()
			for _, bad := range []string{"\r\nX-Field-Injected:", "\r\nX-File-Injected:", "\r\nX-CT-Injected:", "\nX-LF:", "\nX-LF-File:", "\nX-CT-LF:"} {
				if strings.Contains(raw, bad) {
					t.Errorf("injected raw sequence %q found in multipart body:\n%q", bad, raw)
				}
			}
			// Must parse cleanly as exactly one multipart file part.
			form, err := multipart.NewReader(bytes.NewReader(buf.Bytes()), w.Boundary()).ReadForm(1 << 20)
			if err != nil {
				t.Fatalf("ReadForm on generated multipart failed: %v", err)
			}
			totalFiles := 0
			for fieldName, fhs := range form.File {
				totalFiles += len(fhs)
				for _, fh := range fhs {
					if fh.Filename == "" || fh.Filename == "." || fh.Filename == ".." ||
						strings.ContainsAny(fh.Filename, "/\\\r\n") {
						t.Errorf("unsafe parsed filename %q under field %q", fh.Filename, fieldName)
					}
					if hasControlChars(fh.Header.Get("Content-Type")) {
						t.Errorf("control chars in part Content-Type: %q", fh.Header.Get("Content-Type"))
					}
					if _, _, err := mime.ParseMediaType(fh.Header.Get("Content-Type")); err != nil {
						t.Errorf("invalid part Content-Type %q: %v", fh.Header.Get("Content-Type"), err)
					}
				}
			}
			if totalFiles != 1 {
				t.Errorf("expected exactly 1 file part, got %d (injection created extra parts)", totalFiles)
			}
		})
	}

	// Degenerate filenames "", ".", ".." produce clean non-empty basenames.
	for _, badName := range []string{"", ".", "..", "/", "../.."} {
		var buf bytes.Buffer
		w := multipart.NewWriter(&buf)
		if err := writeMultipartFile(w, "image", badName, "image/png", pngHeader); err != nil {
			t.Fatalf("writeMultipartFile(%q): %v", badName, err)
		}
		w.Close()
		form, err := multipart.NewReader(bytes.NewReader(buf.Bytes()), w.Boundary()).ReadForm(1 << 20)
		if err != nil || len(form.File["image"]) != 1 {
			t.Fatalf("expected 1 image file part for filename %q, err=%v", badName, err)
		}
		got := form.File["image"][0].Filename
		if got == "" || got == "." || got == ".." {
			t.Errorf("filename %q sanitized to unsafe %q", badName, got)
		}
	}
}

func TestMarkupDataURLMIMEValidationAndSizeCap(t *testing.T) {
	m := &openaiImageModel{provider: newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1"), modelID: "gpt-image-1"}
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4}

	// Data URL MIME with CRLF injection attempt falls back to sniffed image MIME.
	dirty := "data:image/png\r\nX-DataURL-Inject: 1;base64," + base64.StdEncoding.EncodeToString(pngBytes)
	data, name, ct, err := m.loadMarkup(t.Context(), dirty)
	if err != nil {
		t.Fatalf("loadMarkup: %v", err)
	}
	if !bytes.Equal(data, pngBytes) || hasControlChars(ct) || ct != "image/png" {
		t.Errorf("dirty data URL result name=%q ct=%q len=%d", name, ct, len(data))
	}

	// Invalid MIME syntax falls back cleanly without header injection.
	badMIME := "data:not a mime type;base64," + base64.StdEncoding.EncodeToString(pngBytes)
	_, _, ct2, err := m.loadMarkup(t.Context(), badMIME)
	if err != nil {
		t.Fatalf("loadMarkup badMIME: %v", err)
	}
	if hasControlChars(ct2) || ct2 == "" {
		t.Errorf("invalid data URL MIME produced unsafe ct %q", ct2)
	}

	// Base64 markup > 32 MiB rejected.
	huge := make([]byte, maxImageDownloadBytes+1)
	huge[0], huge[1], huge[2], huge[3] = 0x89, 'P', 'N', 'G'
	tooBig := "data:image/png;base64," + base64.StdEncoding.EncodeToString(huge)
	_, _, _, err = m.loadMarkup(t.Context(), tooBig)
	if err == nil || !strings.Contains(err.Error(), "32 MiB") {
		t.Fatalf("expected 32 MiB markup cap error, got %v", err)
	}
}

func TestImageEditMultiImageFieldNaming(t *testing.T) {
	for _, tc := range []struct {
		name       string
		files      int
		wantField  string
		otherField string
	}{
		{"single image uses image", 1, "image", "image[]"},
		{"multiple images all use image[]", 3, "image[]", "image"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &upstreamMediaFetcher{}
			p := newOpenAIForTest(f, "https://example.test/v1")
			files := make([]ImageFile, tc.files)
			for i := range files {
				files[i] = ImageFile{Type: "bytes", Data: []byte("img"), MediaType: "image/png"}
			}
			_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{Prompt: "edit", Files: files})
			if err != nil {
				t.Fatalf("DoGenerate: %v", err)
			}
			form := parseUpstreamMediaMultipart(t, f.lastContentType(t), f.lastBody(t))
			if got := len(form.File[tc.wantField]); got != tc.files {
				t.Errorf("%s parts = %d, want %d", tc.wantField, got, tc.files)
			}
			if got := len(form.File[tc.otherField]); got != 0 {
				t.Errorf("unexpected %s parts = %d", tc.otherField, got)
			}
		})
	}
}

func TestImageEditDownloadsOnceAcrossRetries(t *testing.T) {
	newRetryingProvider := func(mainF *upstreamMediaFetcher) (*openaiProvider, *upstreamMediaFetcher) {
		dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			resp := response(200, "fake-image-bytes")
			resp.Header.Set("Content-Type", "image/png")
			return resp, nil
		}}
		p := newOpenAIForTest(mainF, "https://example.test/v1")
		p.downloadFetch = dl
		p.retry.MaxRetries = 2
		p.retry.BaseDelay = time.Nanosecond
		p.retry.MaxDelay = time.Nanosecond
		p.retry.Jitter = false
		return p, dl
	}

	t.Run("files and mask downloaded once despite 3 upload attempts", func(t *testing.T) {
		mainF := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(500, `{"error":{"message":"server boom","type":"server_error"}}`), nil
		}}
		p, dl := newRetryingProvider(mainF)
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files: []ImageFile{
				{Type: "url", URL: "https://cdn.test/a.png"},
				{Type: "url", URL: "https://cdn.test/b.png"},
			},
			Mask: &ImageFile{Type: "url", URL: "https://cdn.test/mask.png"},
		})
		if err == nil {
			t.Fatal("expected upload failure after retries")
		}
		if mainF.count() != 3 {
			t.Errorf("upload attempts = %d, want 3", mainF.count())
		}
		if dl.count() != 3 {
			t.Errorf("downloadFetch calls = %d, want 3 (2 files + 1 mask, no per-retry re-download)", dl.count())
		}
	})

	t.Run("markup URL downloaded once despite 3 upload attempts", func(t *testing.T) {
		mainF := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
			return response(503, `{"error":{"message":"busy","type":"server_error"}}`), nil
		}}
		p, dl := newRetryingProvider(mainF)
		_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
			Prompt: "edit",
			Files:  []ImageFile{{Type: "url", URL: "https://cdn.test/a.png"}},
			ProviderOptions: ProviderOptions{"openai": map[string]any{
				"markup": "https://cdn.test/markup.png",
			}},
		})
		if err == nil {
			t.Fatal("expected upload failure after retries")
		}
		if mainF.count() != 3 {
			t.Errorf("upload attempts = %d, want 3", mainF.count())
		}
		if dl.count() != 2 {
			t.Errorf("downloadFetch calls = %d, want 2 (1 file + 1 markup, no per-retry re-download)", dl.count())
		}
	})
}

func TestImagePreFlightValidationBeforeAnyDownload(t *testing.T) {
	invalidCases := []struct {
		name  string
		model string
		po    map[string]any
	}{
		{"n nil", "gpt-image-1", map[string]any{"n": nil}},
		{"n string", "gpt-image-1", map[string]any{"n": "2"}},
		{"n fractional", "gpt-image-1", map[string]any{"n": 2.5}},
		{"n zero", "gpt-image-1", map[string]any{"n": 0}},
		{"n negative", "gpt-image-1", map[string]any{"n": -1}},
		{"outputCompression negative", "gpt-image-1", map[string]any{"outputCompression": -1}},
		{"outputCompression > 100", "gpt-image-1", map[string]any{"outputCompression": 101}},
		{"outputCompression fractional", "gpt-image-1", map[string]any{"outputCompression": 50.5}},
		{"outputCompression string", "gpt-image-1", map[string]any{"outputCompression": "50"}},
		{"outputFormat gif on edit", "gpt-image-2.6-flare", map[string]any{"outputFormat": "gif"}},
		{"outputFormat unknown on edit", "gpt-image-1", map[string]any{"outputFormat": "bmp"}},
		{"background invalid enum", "gpt-image-1", map[string]any{"background": "purple"}},
		{"moderation invalid enum on edit", "gpt-image-1", map[string]any{"moderation": "strict"}},
		{"moderation non-gpt-image on edit", "dall-e-2", map[string]any{"moderation": "low"}},
		{"inputFidelity non-gpt-image", "dall-e-2", map[string]any{"inputFidelity": "high"}},
		{"inputFidelity invalid enum", "gpt-image-1", map[string]any{"inputFidelity": "extreme"}},
		{"svg effort invalid enum", "gpt-image-2.6-flare", map[string]any{"svg": map[string]any{"reasoning": map[string]any{"effort": "ultra"}}}},
		{"safetyIdentifier 129 multibyte runes", "gpt-image-1", map[string]any{"safetyIdentifier": strings.Repeat("é", 129)}},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			dl := &upstreamMediaFetcher{fn: func(req *http.Request, body []byte) (*http.Response, error) {
				return response(200, "img"), nil
			}}
			mainF := &upstreamMediaFetcher{}
			p := newOpenAIForTest(mainF, "https://example.test/v1")
			p.downloadFetch = dl
			_, err := p.Image(tc.model).DoGenerate(t.Context(), ImageGenerateOptions{
				Prompt:          "edit",
				Files:           []ImageFile{{Type: "url", URL: "https://cdn.test/input.png"}},
				ProviderOptions: ProviderOptions{"openai": tc.po},
			})
			assertInvalidPromptErr(t, err)
			if dl.count() != 0 {
				t.Errorf("URL must not be downloaded on invalid options, got %d downloads", dl.count())
			}
			if mainF.count() != 0 {
				t.Errorf("no HTTP upload expected on invalid options, got %d", mainF.count())
			}
		})
	}

	// 128 multibyte runes (256 bytes) is within 128-character limit.
	f := &upstreamMediaFetcher{}
	p := newOpenAIForTest(f, "https://example.test/v1")
	_, err := p.Image("gpt-image-1").DoGenerate(t.Context(), ImageGenerateOptions{
		Prompt: "valid",
		ProviderOptions: ProviderOptions{"openai": map[string]any{
			"safetyIdentifier":  strings.Repeat("é", 128),
			"outputCompression": 0,
		}},
	})
	if err != nil {
		t.Errorf("128 rune safetyIdentifier and outputCompression 0 should pass: %v", err)
	}
}

func TestImageFilenameAndMIMEDerivation(t *testing.T) {
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0, 0, 0, 0}
	jpgBytes := []byte{0xff, 0xd8, 0xff, 0xe0, 0, 0, 0, 0}

	// Base64 filename derived from MediaType / magic bytes.
	b64JPG := base64.StdEncoding.EncodeToString(jpgBytes)
	_, name, ct := imageFileData(ImageFile{Type: "base64", Base64: b64JPG, MediaType: "image/jpeg"})
	if name != "image.jpg" || ct != "image/jpeg" {
		t.Errorf("base64 jpeg with MediaType = %q/%q, want image.jpg/image/jpeg", name, ct)
	}
	b64PNG := base64.StdEncoding.EncodeToString(pngBytes)
	_, name2, ct2 := imageFileData(ImageFile{Type: "base64", Base64: b64PNG})
	if name2 != "image.png" || ct2 != "image/png" {
		t.Errorf("base64 png from magic bytes = %q/%q, want image.png/image/png", name2, ct2)
	}

	// Downloaded filename: URL basename used only with known image extension.
	if got := imageDownloadFilename("https://cdn.test/source.png", jpgBytes, "image/jpeg"); got != "source.png" {
		t.Errorf("known ext URL basename = %q, want source.png", got)
	}
	if got := imageDownloadFilename("https://cdn.test/no-extension-id", nil, "image/jpeg"); got != "image.jpg" {
		t.Errorf("extensionless URL filename = %q, want image.jpg", got)
	}
	if got := imageDownloadFilename("https://cdn.test/file.exe", jpgBytes, "text/html"); got != "image.jpg" {
		t.Errorf("non-image ext URL filename with magic bytes = %q, want image.jpg", got)
	}
	if got := imageDownloadFilename("https://cdn.test/", jpgBytes, "image/jpeg"); got != "image.jpg" {
		t.Errorf("root URL filename = %q, want image.jpg", got)
	}
}

func TestParseImageResponseSVGMetadataAndRasterFallback(t *testing.T) {
	p := newOpenAIForTest(&upstreamMediaFetcher{}, "https://example.test/v1")
	m := p.Image("gpt-image-2.6-sunburst").(*openaiImageModel)

	// Response omits output_format but request asked for svg -> mediaType falls back to image/svg+xml.
	res, err := m.parseImageResponse([]byte(`{"data":[{"b64_json":"PHN2Zy8+"}],"svg_usage":{"model":"gpt-5.2","input_tokens":10}}`), nil, "svg")
	if err != nil {
		t.Fatalf("parseImageResponse: %v", err)
	}
	pm := res.ProviderMetadata["openai"].(map[string]any)
	if _, has := pm["svgUsage"]; has {
		t.Errorf("svgUsage should be per-image, not top-level: %v", pm)
	}
	imgs := pm["images"].([]map[string]any)
	if imgs[0]["mediaType"] != "image/svg+xml" {
		t.Errorf("mediaType = %v, want image/svg+xml", imgs[0]["mediaType"])
	}
	su := imgs[0]["svgUsage"].(map[string]any)
	if su["model"] != "gpt-5.2" {
		t.Errorf("svgUsage = %v", su)
	}

	// Raster request with no response output_format must NOT get an svg mediaType.
	resRaster, err := m.parseImageResponse([]byte(`{"data":[{"b64_json":"aGk="}]}`), nil, "png")
	if err != nil {
		t.Fatalf("parseImageResponse raster: %v", err)
	}
	pmR := resRaster.ProviderMetadata["openai"].(map[string]any)
	entryR := pmR["images"].([]map[string]any)[0]
	if mt, has := entryR["mediaType"]; has {
		t.Errorf("raster fallback must not guess mediaType, got %v", mt)
	}
}
