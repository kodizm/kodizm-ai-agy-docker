package agybridge

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

// stubHarness drives RunMCPStub in process the way agy does over stdio.
type stubHarness struct {
	in     *io.PipeWriter
	out    *bufio.Reader
	result chan error
}

// serveSocket serves handler on a unix socket the way the bridge does and
// returns the socket path. The directory is short: macOS caps socket paths
// at 104 bytes.
func serveSocket(t *testing.T, handler http.Handler) string {
	t.Helper()

	dir, err := os.MkdirTemp("", "stub-")
	if err != nil {
		t.Fatal(err)
	}

	socket := filepath.Join(dir, "s")

	ln, err := net.Listen("unix", socket)
	if err != nil {
		t.Fatal(err)
	}

	server := &httptest.Server{Listener: ln, Config: &http.Server{Handler: handler}}
	server.Start()

	t.Cleanup(func() {
		server.Close()
		_ = os.RemoveAll(dir)
	})

	return socket
}

// startStub runs the stub on the tools file the bridge writes for a client
// with one tool, read_file.
func startStub(t *testing.T, socket string) *stubHarness {
	t.Helper()

	tools, err := json.Marshal(clientTools([]toolDef{{Name: "read_file", Description: "Reads"}}))
	if err != nil {
		t.Fatal(err)
	}

	return startStubWith(t, socket, string(tools))
}

func startStubWith(t *testing.T, socket, tools string) *stubHarness {
	t.Helper()

	toolsFile := filepath.Join(t.TempDir(), "tools.json")
	writeFile(t, toolsFile, tools)

	env := map[string]string{
		"TOOLS_FILE":     toolsFile,
		"BRIDGE_SOCKET":  socket,
		"BRIDGE_SESSION": "sess-1",
	}

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	h := &stubHarness{in: inW, out: bufio.NewReader(outR), result: make(chan error, 1)}

	go func() {
		h.result <- RunMCPStub(context.Background(), inR, outW, func(k string) string { return env[k] })
		_ = outW.Close()
	}()

	t.Cleanup(func() {
		_ = inW.Close()

		select {
		case err := <-h.result:
			if err != nil {
				t.Errorf("RunMCPStub: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Error("RunMCPStub did not return after stdin closed")
		}
	})

	return h
}

func (h *stubHarness) send(t *testing.T, line string) {
	t.Helper()

	if _, err := io.WriteString(h.in, line+"\n"); err != nil {
		t.Fatal(err)
	}
}

func (h *stubHarness) read(t *testing.T) map[string]any {
	t.Helper()

	line, err := h.out.ReadBytes('\n')
	if err != nil {
		t.Fatalf("read stub output: %v", err)
	}

	var m map[string]any
	if err := json.Unmarshal(line, &m); err != nil {
		t.Fatalf("stub wrote %q: %v", line, err)
	}

	return m
}

func TestMCPStubProtocol(t *testing.T) {
	release := make(chan struct{})
	socket := serveSocket(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/sessions/sess-1/call" {
			t.Errorf("stub called %s %s", r.Method, r.URL.Path)
		}

		var body struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}

		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode bridge call: %v", err)
		}

		// The first call blocks until the second has been answered.
		if string(body.Arguments) == `{"n":1}` {
			<-release
		}

		_ = json.NewEncoder(w).Encode(toolResult{Text: body.Name + " " + string(body.Arguments), IsError: true})
	}))

	h := startStub(t, socket)

	// 1. initialize echoes the protocol version.
	h.send(t, `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`)

	got := h.read(t)
	result := got["result"].(map[string]any)

	if result["protocolVersion"] != "2025-03-26" || result["capabilities"].(map[string]any)["tools"] == nil {
		t.Fatalf("initialize answered %v", got)
	}

	// 2. A notification gets no answer; tools/list answers the file, every
	// tool always loaded and the bridge's read_more beside the client's.
	h.send(t, `{"jsonrpc":"2.0","method":"notifications/initialized"}`)
	h.send(t, `{"jsonrpc":"2.0","id":2,"method":"tools/list"}`)

	got = h.read(t)
	tools := got["result"].(map[string]any)["tools"].([]any)

	if got["id"] != float64(2) || len(tools) != 2 || tools[0].(map[string]any)["name"] != "read_file" ||
		tools[1].(map[string]any)["name"] != "read_more" {
		t.Fatalf("tools/list answered %v", got)
	}

	for _, tool := range tools {
		meta, _ := tool.(map[string]any)["_meta"].(map[string]any)
		if meta["antigravity/alwaysLoad"] != true {
			t.Fatalf("tool %v is not always loaded", tool)
		}
	}

	// 3. Calls run concurrently: the second answers while the first is held.
	h.send(t, `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"read_file","arguments":{"n":1}}}`)
	h.send(t, `{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"read_file","arguments":{"n":2}}}`)

	got = h.read(t)
	assertCallResult(t, got, 4, `read_file {"n":2}`, true)

	close(release)

	got = h.read(t)
	assertCallResult(t, got, 3, `read_file {"n":1}`, true)

	// 4. Any other request with an id gets an empty result.
	h.send(t, `{"jsonrpc":"2.0","id":"p","method":"ping"}`)

	got = h.read(t)
	if got["id"] != "p" || len(got["result"].(map[string]any)) != 0 {
		t.Fatalf("ping answered %v", got)
	}
}

func TestMCPStubReportsTransportFailure(t *testing.T) {
	h := startStub(t, filepath.Join(t.TempDir(), "missing.sock"))
	h.send(t, `{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"read_file"}}`)

	got := h.read(t)
	text := callText(t, got)

	if got["result"].(map[string]any)["isError"] != true || !strings.HasPrefix(text, "bridge error: ") {
		t.Fatalf("transport failure answered %v", got)
	}
}

// outputBridge answers every forwarded call with the text named by the call's
// "kind" argument and records the forwarded tool names.
type outputBridge struct {
	outputs map[string]string
	mu      sync.Mutex
	names   []string
}

func (b *outputBridge) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Name      string `json:"name"`
		Arguments struct {
			Kind string `json:"kind"`
		} `json:"arguments"`
	}

	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)

		return
	}

	b.mu.Lock()
	b.names = append(b.names, body.Name)
	b.mu.Unlock()

	_ = json.NewEncoder(w).Encode(toolResult{Text: b.outputs[body.Arguments.Kind], IsError: body.Arguments.Kind == "failed"})
}

func (b *outputBridge) forwarded() []string {
	b.mu.Lock()
	defer b.mu.Unlock()

	return slices.Clone(b.names)
}

var cutNoticePattern = regexp.MustCompile(
	`\n\[Output cut: (\d+) of (\d+) bytes shown so far, \d+ left\. ` +
		`Call read_more with \{"handle": "(o\d+)"\} for the next part\.\]$`,
)

// readWhole calls read_file with kind, then read_more until a part comes
// without a cut notice, and returns the parts' text without the notices.
// Every part must fit readMoreLimit and be valid UTF-8, and only the first
// carries the result's isError.
func readWhole(t *testing.T, h *stubHarness, kind string) (string, int) {
	t.Helper()

	h.send(t, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_file","arguments":{"kind":"`+
		kind+`"}}}`)

	var whole strings.Builder

	got := h.read(t)
	wantError := kind == "failed"

	for parts := 1; ; parts++ {
		text := callText(t, got)

		if len(text) > readMoreLimit || !utf8.ValidString(text) {
			t.Fatalf("part %d is %d bytes or not UTF-8", parts, len(text))
		}

		if got["result"].(map[string]any)["isError"] != wantError {
			t.Fatalf("part %d isError = %v, want %v", parts, got["result"].(map[string]any)["isError"], wantError)
		}

		wantError = false

		notice := cutNoticePattern.FindStringSubmatchIndex(text)
		if notice == nil {
			whole.WriteString(text)

			return whole.String(), parts
		}

		whole.WriteString(text[:notice[0]])

		if shown := text[notice[2]:notice[3]]; shown != strconv.Itoa(whole.Len()) {
			t.Fatalf("part %d says %s bytes shown, %d were", parts, shown, whole.Len())
		}

		handle := text[notice[6]:notice[7]]

		// agy adds a toolSummary of its own to the arguments.
		h.send(t, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_more",`+
			`"arguments":{"handle":"`+handle+`","toolSummary":"reading on"}}}`)

		got = h.read(t)
	}
}

func TestMCPStubCutsLongResultsIntoReadMoreParts(t *testing.T) {
	var lines strings.Builder
	for i := 0; lines.Len() < 30_000; i++ {
		fmt.Fprintf(&lines, "line %d: %s\n", i, strings.Repeat("diff ", i%40))
	}

	bridge := &outputBridge{outputs: map[string]string{
		"short": "a short result\n",
		"limit": strings.Repeat("x", readMoreLimit),
		"lines": lines.String()[:30_000],
		// 3-byte runes with no newline: every cut lands on a rune boundary.
		"runes":  strings.Repeat("€", 10_000),
		"failed": strings.Repeat("error line\n", 3_000),
	}}
	h := startStub(t, serveSocket(t, bridge))

	t.Run("a result within the limit passes unchanged", func(t *testing.T) {
		for _, kind := range []string{"short", "limit"} {
			if got, parts := readWhole(t, h, kind); got != bridge.outputs[kind] || parts != 1 {
				t.Fatalf("%s came back in %d parts, changed: %v", kind, parts, got != bridge.outputs[kind])
			}
		}
	})

	t.Run("a long result comes back whole through read_more", func(t *testing.T) {
		for _, kind := range []string{"lines", "runes", "failed"} {
			got, parts := readWhole(t, h, kind)
			if got != bridge.outputs[kind] {
				t.Fatalf("%s read back as %d bytes, want %d", kind, len(got), len(bridge.outputs[kind]))
			}

			if parts < 4 {
				t.Fatalf("%s came back in %d parts, want at least 4", kind, parts)
			}
		}
	})

	t.Run("read_more is never forwarded", func(t *testing.T) {
		for _, name := range bridge.forwarded() {
			if name != "read_file" {
				t.Fatalf("the bridge was called for %s", name)
			}
		}
	})

	t.Run("an unknown or finished handle has no more output", func(t *testing.T) {
		for _, handle := range []string{"o99", "o1"} {
			h.send(t, `{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"read_more",`+
				`"arguments":{"handle":"`+handle+`"}}}`)

			got := h.read(t)
			if got["result"].(map[string]any)["isError"] != true ||
				!strings.Contains(callText(t, got), "no more output") {
				t.Fatalf("read_more %s answered %v", handle, got)
			}
		}

		if n := len(bridge.forwarded()); n != 5 {
			t.Fatalf("the bridge was called %d times, want 5 (one per read_file)", n)
		}
	})
}

// A client tool named read_more carries the client's description, so the
// stub forwards it like any other tool.
func TestMCPStubForwardsTheClientsReadMore(t *testing.T) {
	long := strings.Repeat("a long line of the client's answer\n", 1000)
	bridge := &outputBridge{outputs: map[string]string{"own": "the client's answer", "long": long}}

	tools, err := json.Marshal(clientTools([]toolDef{{Name: "read_more", Description: "Client's own"}}))
	if err != nil {
		t.Fatal(err)
	}

	h := startStubWith(t, serveSocket(t, bridge), string(tools))
	h.send(t, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_more","arguments":{"kind":"own"}}}`)

	assertCallResult(t, h.read(t), 1, "the client's answer", false)

	// With no read_more of the bridge's to read parts with, a long result goes whole.
	h.send(t, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_more","arguments":{"kind":"long"}}}`)
	assertCallResult(t, h.read(t), 2, long, false)

	if got := bridge.forwarded(); !slices.Equal(got, []string{"read_more", "read_more"}) {
		t.Fatalf("forwarded %v, want the client's read_more twice", got)
	}
}

// tools/call handlers run concurrently, so parts of several cut results are
// held and read at once; run under -race.
func TestHeldOutputsServeConcurrentReads(t *testing.T) {
	var held heldOutputs

	var wg sync.WaitGroup

	for i := range 8 {
		wg.Go(func() {
			text := strings.Repeat(fmt.Sprintf("line %d of a long tool output\n", i), 2000)

			got := held.first(text)

			for strings.Contains(got, "[Output cut:") {
				handle := got[strings.LastIndex(got, `{"handle": "`)+len(`{"handle": "`):]
				handle = handle[:strings.IndexByte(handle, '"')]

				part, ok := held.more(handle)
				if !ok {
					t.Errorf("handle %s gone mid-read", handle)

					return
				}

				got = part
			}
		})
	}

	wg.Wait()

	if held.bytes != 0 || len(held.byID) != 0 {
		t.Fatalf("still holding %d bytes under %d handles after every read", held.bytes, len(held.byID))
	}
}

func TestHeldOutputsDropTheOldestPastTheCap(t *testing.T) {
	var held heldOutputs

	big := strings.Repeat("x", maxHeldBytes/2)

	for range 3 {
		held.first(big)
	}

	if _, ok := held.more("o1"); ok {
		t.Fatal("o1 is still held past the cap")
	}

	for _, handle := range []string{"o2", "o3"} {
		if _, ok := held.more(handle); !ok {
			t.Fatalf("%s was dropped", handle)
		}
	}

	if held.bytes > maxHeldBytes {
		t.Fatalf("holding %d bytes, cap %d", held.bytes, maxHeldBytes)
	}
}

func assertCallResult(t *testing.T, got map[string]any, id float64, text string, isError bool) {
	t.Helper()

	if got["id"] != id || callText(t, got) != text || got["result"].(map[string]any)["isError"] != isError {
		t.Fatalf("tools/call %v answered %v", id, got)
	}
}

func callText(t *testing.T, got map[string]any) string {
	t.Helper()

	content := got["result"].(map[string]any)["content"].([]any)
	if len(content) != 1 {
		t.Fatalf("want one content item, got %v", got)
	}

	return content[0].(map[string]any)["text"].(string)
}
