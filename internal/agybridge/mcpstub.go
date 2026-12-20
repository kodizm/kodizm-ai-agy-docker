package agybridge

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// stubCallTimeout outlasts the bridge's own hold on a tool call, so the
// bridge, not the stub, decides when a call has waited too long.
const stubCallTimeout = 30 * time.Minute

// readMoreLimit bounds one part of a tool result in bytes, cut notice
// included. It stays clear of agy's 10240-byte cut, past which agy spills the
// rest to a file the model cannot read.
const readMoreLimit = 9000

// maxHeldBytes caps the remainders one stub holds for read_more.
const maxHeldBytes = 16 << 20

// mcpStub is the stdio MCP server agy starts for the client's tools. It
// lists the tools the bridge wrote to TOOLS_FILE and forwards every call to
// the bridge's unix socket BRIDGE_SOCKET for session BRIDGE_SESSION, blocking
// until the bridge has the client's result. A result longer than one part is
// answered in parts: the stub holds the rest and serves it on read_more.
type mcpStub struct {
	tools   json.RawMessage
	callURL string
	client  *http.Client

	// ownReadMore is set when the tools file lists the bridge's read_more,
	// which the stub answers itself and never forwards.
	ownReadMore bool
	held        heldOutputs

	writeMu sync.Mutex
	out     io.Writer
}

// heldOutput is the part of one cut result the model has not read yet.
type heldOutput struct {
	rest  string
	total int
}

// heldOutputs keeps cut results under short handles (o1, o2, ...) for
// read_more. Calls run concurrently, so every access holds mu. Past
// maxHeldBytes the handle touched longest ago goes first.
type heldOutputs struct {
	mu    sync.Mutex
	next  int
	byID  map[string]heldOutput
	order []string
	bytes int
}

type textContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type callToolResult struct {
	Content []textContent `json:"content"`
	IsError bool          `json:"isError"`
}

// RunMCPStub serves MCP over in and out until in ends. getenv supplies
// TOOLS_FILE, BRIDGE_SOCKET and BRIDGE_SESSION.
func RunMCPStub(ctx context.Context, in io.Reader, out io.Writer, getenv func(string) string) error {
	tools, err := os.ReadFile(getenv("TOOLS_FILE"))
	if err != nil {
		return fmt.Errorf("mcp stub tools: %w", err)
	}

	var listed []mcpTool
	if err := json.Unmarshal(tools, &listed); err != nil {
		return fmt.Errorf("mcp stub tools: %w", err)
	}

	socket, session := getenv("BRIDGE_SOCKET"), getenv("BRIDGE_SESSION")
	if socket == "" || session == "" {
		return errors.New("mcp stub: BRIDGE_SOCKET and BRIDGE_SESSION must be set")
	}

	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var dialer net.Dialer

			return dialer.DialContext(ctx, "unix", socket)
		},
	}
	defer transport.CloseIdleConnections()

	stub := &mcpStub{
		tools: tools,
		// The host is a placeholder: every connection dials the socket.
		callURL: "http://agy-bridge/sessions/" + url.PathEscape(session) + "/call",
		client: &http.Client{
			Transport: transport,
			Timeout:   stubCallTimeout,
		},
		ownReadMore: slices.ContainsFunc(listed, func(tool mcpTool) bool {
			return tool.Name == readMoreName && tool.Description == readMoreDescription
		}),
		out: out,
	}

	ctx, cancel := context.WithCancel(ctx)

	var calls sync.WaitGroup

	defer func() {
		cancel()
		calls.Wait()
	}()

	r := bufio.NewReader(in)

	for {
		line, err := r.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			stub.handle(ctx, &calls, line)
		}

		if errors.Is(err, io.EOF) {
			return nil
		}

		if err != nil {
			return fmt.Errorf("mcp stub read: %w", err)
		}
	}
}

func (s *mcpStub) handle(ctx context.Context, calls *sync.WaitGroup, line []byte) {
	var m rpcMessage
	if err := json.Unmarshal(line, &m); err != nil {
		log.Printf("mcp stub: skipped a malformed line (%d bytes)", len(line))

		return
	}

	if !hasID(m.ID) {
		return
	}

	switch m.Method {
	case "initialize":
		s.reply(m.ID, s.initializeResult(m.Params))
	case "tools/list":
		s.reply(m.ID, map[string]json.RawMessage{"tools": s.tools})
	case "tools/call":
		// Calls run concurrently: agy issues parallel calls and each blocks
		// until the client has run it.
		calls.Go(func() {
			s.reply(m.ID, s.call(ctx, m.Params))
		})
	default:
		s.reply(m.ID, struct{}{})
	}
}

func (s *mcpStub) initializeResult(params json.RawMessage) map[string]any {
	var p struct {
		ProtocolVersion json.RawMessage `json:"protocolVersion"`
	}

	version := json.RawMessage(`"2025-06-18"`)
	if json.Unmarshal(params, &p) == nil && !isAbsent(p.ProtocolVersion) {
		version = p.ProtocolVersion
	}

	return map[string]any{
		"protocolVersion": version,
		"capabilities":    map[string]any{"tools": struct{}{}},
		"serverInfo":      map[string]string{"name": "client", "version": "0"},
	}
}

// call answers one tools/call: the bridge's read_more from the held
// remainders, any other tool through the bridge, cut to its first part.
func (s *mcpStub) call(ctx context.Context, params json.RawMessage) callToolResult {
	var p struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}

	if err := json.Unmarshal(params, &p); err != nil {
		return textResult("bridge error: tools/call params: "+err.Error(), true)
	}

	if s.ownReadMore && p.Name == readMoreName {
		return s.readMore(p.Arguments)
	}

	result, err := s.forward(ctx, p.Name, p.Arguments)
	if err != nil {
		result = toolResult{Text: "bridge error: " + err.Error(), IsError: true}
	}

	// Without the bridge's read_more there is nothing to read a cut part
	// with, so the result goes whole and agy cuts it as before.
	if !s.ownReadMore {
		return textResult(result.Text, result.IsError)
	}

	return textResult(s.held.first(result.Text), result.IsError)
}

// readMore answers the bridge's read_more. agy adds argument properties of
// its own, such as toolSummary; only the handle counts.
func (s *mcpStub) readMore(args json.RawMessage) callToolResult {
	var a struct {
		Handle string `json:"handle"`
	}

	if err := json.Unmarshal(compactJSON(args), &a); err != nil {
		return textResult(readMoreName+" arguments: "+err.Error(), true)
	}

	part, ok := s.held.more(a.Handle)
	if !ok {
		return textResult(fmt.Sprintf("There is no more output for handle %q.", a.Handle), true)
	}

	return textResult(part, false)
}

func textResult(text string, isError bool) callToolResult {
	return callToolResult{
		Content: []textContent{{Type: "text", Text: text}},
		IsError: isError,
	}
}

func (s *mcpStub) forward(ctx context.Context, name string, arguments json.RawMessage) (toolResult, error) {
	body, err := json.Marshal(map[string]any{
		"name":      name,
		"arguments": compactJSON(arguments),
	})
	if err != nil {
		return toolResult{}, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.callURL, bytes.NewReader(body))
	if err != nil {
		return toolResult{}, err
	}

	req.Header.Set("Content-Type", "application/json")

	resp, err := s.client.Do(req)
	if err != nil {
		return toolResult{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return toolResult{}, fmt.Errorf("bridge answered %s", resp.Status)
	}

	var result toolResult
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return toolResult{}, fmt.Errorf("bridge answer: %w", err)
	}

	return result, nil
}

func (s *mcpStub) reply(id json.RawMessage, result any) {
	line, err := json.Marshal(rpcResponse{JSONRPC: "2.0", ID: id, Result: result})
	if err != nil {
		log.Printf("mcp stub: encode reply: %v", err)

		return
	}

	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	if _, err := s.out.Write(append(line, '\n')); err != nil {
		log.Printf("mcp stub: write reply: %v", err)
	}
}

// first returns text unchanged when it fits one part, else its first part
// with a cut notice, holding the rest under a new handle.
func (h *heldOutputs) first(text string) string {
	if len(text) <= readMoreLimit {
		return text
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	h.next++
	handle := "o" + strconv.Itoa(h.next)

	part, rest := cutPart(text, handle, len(text))
	h.hold(handle, heldOutput{rest: rest, total: len(text)})

	return part
}

// more returns the next part held under handle, false when the handle is
// unknown, finished or dropped. The last part carries no cut notice and
// frees the handle.
func (h *heldOutputs) more(handle string) (string, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()

	held, ok := h.byID[handle]
	if !ok {
		return "", false
	}

	h.release(handle)

	if len(held.rest) <= readMoreLimit {
		return held.rest, true
	}

	part, rest := cutPart(held.rest, handle, held.total)
	h.hold(handle, heldOutput{rest: rest, total: held.total})

	return part, true
}

// hold stores out under handle as the newest entry, dropping the oldest
// entries while the total would pass maxHeldBytes. A single remainder above
// the cap is still held, since dropping it would lose the result being read.
func (h *heldOutputs) hold(handle string, out heldOutput) {
	for len(h.order) > 0 && h.bytes+len(out.rest) > maxHeldBytes {
		h.release(h.order[0])
	}

	if h.byID == nil {
		h.byID = map[string]heldOutput{}
	}

	h.byID[handle] = out
	h.order = append(h.order, handle)
	h.bytes += len(out.rest)
}

func (h *heldOutputs) release(handle string) {
	h.bytes -= len(h.byID[handle].rest)
	delete(h.byID, handle)
	h.order = slices.DeleteFunc(h.order, func(held string) bool { return held == handle })
}

// cutPart splits text, longer than readMoreLimit, into a part of at most
// readMoreLimit bytes, cut notice included, and the rest. It cuts after the
// last newline in the second half of the window so lines stay whole, else at
// a rune boundary. total is the whole result's length, so the notice counts
// what has been shown across parts.
func cutPart(text, handle string, total int) (part, rest string) {
	// The notice with every count at total is the longest it can get.
	window := readMoreLimit - len("\n"+cutNotice(handle, total, total, total))

	end := window
	if nl := strings.LastIndexByte(text[:window], '\n'); nl >= window/2 {
		end = nl + 1
	} else {
		// Decoded JSON text is valid UTF-8, so a rune start is at most three bytes back.
		for !utf8.RuneStart(text[end]) {
			end--
		}
	}

	shown := total - len(text) + end

	// The clone lets the parts already shown go: a substring would keep the
	// whole result alive past what maxHeldBytes counts.
	return text[:end] + "\n" + cutNotice(handle, shown, total-shown, total), strings.Clone(text[end:])
}

func cutNotice(handle string, shown, left, total int) string {
	return fmt.Sprintf(
		`[Output cut: %d of %d bytes shown so far, %d left. `+
			`Call %s with {"handle": "%s"} for the next part.]`,
		shown,
		total,
		left,
		readMoreName,
		handle,
	)
}
