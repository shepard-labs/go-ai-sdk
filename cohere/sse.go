package cohere

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
)

type sseProcessor func(data []byte) bool

func processSSEStream(reader io.Reader, maxLineBytes int64, fn sseProcessor) error {
	if maxLineBytes <= 0 {
		maxLineBytes = defaultMaxResponseBodyBytes
	}
	br := bufio.NewReaderSize(reader, 64*1024)
	var b strings.Builder
	for {
		line, eof, err := readSSELine(br, maxLineBytes)
		if err != nil {
			return err
		}
		if eof && len(line) == 0 {
			break
		}
		if line == "" {
			if b.Len() > 0 {
				data := b.String()
				b.Reset()
				if data == "[DONE]" {
					return nil
				}
				if !fn([]byte(data)) {
					return nil
				}
			}
			if eof {
				break
			}
			continue
		}
		if strings.HasPrefix(line, "data:") {
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if b.Len() > 0 {
				b.WriteByte('\n')
			}
			b.WriteString(data)
		}
		if eof {
			break
		}
	}
	if b.Len() > 0 {
		data := b.String()
		if data != "[DONE]" {
			fn([]byte(data))
		}
	}
	return nil
}

func readSSELine(br *bufio.Reader, maxLineBytes int64) (string, bool, error) {
	var buf []byte
	for {
		frag, err := br.ReadSlice('\n')
		if int64(len(buf))+int64(len(frag)) > maxLineBytes {
			return "", false, fmt.Errorf("cohere: SSE line exceeded maximum size of %d bytes", maxLineBytes)
		}
		buf = append(buf, frag...)
		if err == nil {
			buf = bytes.TrimSuffix(buf, []byte{'\n'})
			buf = bytes.TrimSuffix(buf, []byte{'\r'})
			return string(buf), false, nil
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		if errors.Is(err, io.EOF) {
			buf = bytes.TrimSuffix(buf, []byte{'\r'})
			return string(buf), true, nil
		}
		return "", false, err
	}
}
