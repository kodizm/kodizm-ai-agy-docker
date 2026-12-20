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
	"net/http"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	// statusOverloaded is Anthropic's overloaded status; clients retry it.
	statusOverloaded = 529

	failureMessageRunes = 300
)

// agentWaitDelay bounds how long Wait lingers once agy has been killed.
var agentWaitDelay = 5 * time.Second

// apiError is a failure the client sees as an Anthropic error body.
type apiError struct {
	status  int
	kind    string
	message string
	// retryAfter, when set, is the Retry-After the client is told instead of
	// the fixed one.
	retryAfter time.Duration
	// reason names why the bridge itself refused a request, for the request
	// log only; the client never sees it.
	reason string
}

func (e *apiError) Error() string {
	return fmt.Sprintf("%d %s: %s", e.status, e.kind, e.message)
}

// failureKind is what an upstream failure says about the account that ran it.
type failureKind string

const (
	kindOK           failureKind = "ok"
	kindQuota        failureKind = "quota"
	kindRate         failureKind = "rate"
	kindCapacity     failureKind = "capacity"
	kindAuth         failureKind = "auth"
	kindVerification failureKind = "verification"
	kindOther        failureKind = "other"
	// kindExpired is an auth failure on an access-only token that simply ran
	// out: the bridge's own doing, never reported to the source.
	kindExpired failureKind = "expired"
)

// failure is a classified upstream failure. Status is what the client sees;
// RetryAfter is the delay the text named, zero when it named none.
type failure struct {
	Status     int
	Kind       failureKind
	RetryAfter time.Duration
}

// maxRetryAfter caps a parsed delay; agy's longest quota window is a week.
const maxRetryAfter = 7 * 24 * time.Hour

var (
	// agySpillNotice ends every notice agy adds when it cuts a tool result and
	// writes the rest to a file (1.5.14 and 1.6.1 share it).
	agySpillNotice = []byte("You can find the full output in a file at")

	// bannerPrefixes start the text agy streams in place of an answer. A notice
	// missing here reaches the client as an ordinary reply, so the gateway sees
	// a 200 and cannot fail over from it.
	bannerPrefixes = []string{"⚠ API error", "⚠ Agent execution", "⚠ Individual quota", "Authentication required"}

	// bannerStatus is a notice that opens with the status name and code and no
	// "API error" before them: `⚠ RESOURCE_EXHAUSTED (code 429): ...`, seen
	// from Gemini 4 Neon after agy's own retries.
	bannerStatus = regexp.MustCompile(`^⚠\s+[A-Z][A-Z_]+ \(code \d{3}\)`)

	// bannerQuota is the quota notice whatever the group it names: `Individual
	// quota reached. ...`, `Third-party quota reached. ...`, and since 2026-12-12
	// `5-hour third-party usage limit reached. ...`, with or without the sign.
	// Google rewords the group name and the noun, so that part is loose, but the
	// notice must also carry its `Resets in` tail as a real duration (`4h49m16s`):
	// the check runs on every chunk, and a reply that merely opens a line with
	// `The quota reached.` or quotes the notice would otherwise end as a 429 and
	// cool a healthy account for hours. The group name is at most two words.
	bannerQuota = regexp.MustCompile(
		`(?s)^(?:⚠\s*)?[\w-]+(?: [\w-]+)? (?:quota|usage limit) reached\.\s.*\bResets in (?:\d+(?:\.\d+)?(?:ms|h|m|s))+`,
	)

	// retryAfterPattern finds a delay after a word such as retry, reset, delay
	// or after: `retry in 12.5s`, `retryDelay: "30s"`, `quotaResetDelay`,
	// `resets in 1h2m3s`, `after 40` (a bare count is seconds).
	retryAfterPattern = regexp.MustCompile(
		`(?:retry|reset|delay|after)[a-z_]*["']?\s*[:=]?\s*(?:(?:in|after)\s+)?["']?` +
			`((?:\d+(?:\.\d+)?(?:ms|h|m|s))+|\d+(?:\.\d+)?)`,
	)

	statusCodes = map[string]*regexp.Regexp{
		"401": regexp.MustCompile(`\b401\b`),
		"403": regexp.MustCompile(`\b403\b`),
		"429": regexp.MustCompile(`\b429\b`),
		"503": regexp.MustCompile(`\b503\b`),
		"529": regexp.MustCompile(`\b529\b`),
	}

	// emailPattern also catches an address URL-encoded into a query string.
	emailPattern = regexp.MustCompile(`[A-Za-z0-9._%+-]+(?:@|%40)[A-Za-z0-9.-]+\.[A-Za-z]{2,}`)

	// tokenPattern finds a run long enough to be an access token or a key, which
	// agy's stderr must never carry into the bridge's log.
	tokenPattern = regexp.MustCompile(`[A-Za-z0-9_.\-+=]{32,}`)
)

// classifyBanner recognises the text agy streams in place of an answer when
// the upstream call failed, and nil for anything else. agy then retries for
// minutes, so the caller kills it at once rather than waiting the retries out.
func classifyBanner(chunk string) *failure {
	text := strings.TrimSpace(chunk)

	if !slices.ContainsFunc(bannerPrefixes, func(prefix string) bool { return strings.HasPrefix(text, prefix) }) &&
		!bannerStatus.MatchString(text) && !bannerQuota.MatchString(text) {
		return nil
	}

	f := classifyText(text)

	return &f
}

// classifyText classifies a failure by its words alone, the whole text: the
// cut to failureMessageRunes is for the message only. Google's wording is not
// pinned down, so every match is tolerant; the order decides an overlap.
func classifyText(text string) failure {
	lower := strings.ToLower(text)
	f := failure{Status: http.StatusBadGateway, Kind: kindOther, RetryAfter: retryAfterIn(lower)}

	switch {
	case containsAny(lower, "validation_required", "verify your account") ||
		(hasStatus(lower, "403") && strings.Contains(lower, "validat")):
		f.Kind = kindVerification
	case containsAny(lower, "authentication required", "unauthenticated", "invalid_grant") || hasStatus(lower, "401"):
		f.Kind = kindAuth
	case containsAny(lower, "resource_exhausted", "quota", "usage limit reached"):
		f.Status, f.Kind = http.StatusTooManyRequests, kindQuota
	case hasStatus(lower, "429"):
		f.Status, f.Kind = http.StatusTooManyRequests, kindRate
	case containsAny(lower, "unavailable", "overloaded") || hasStatus(lower, "503") || hasStatus(lower, "529"):
		f.Status, f.Kind = statusOverloaded, kindCapacity
	}

	return f
}

// apiError is the failure as the client sees it: 429, 529 or 502.
func (f failure) apiError(message string) *apiError {
	switch f.Status {
	case http.StatusTooManyRequests:
		return &apiError{status: f.Status, kind: "rate_limit_error", message: message}
	case statusOverloaded:
		return &apiError{status: f.Status, kind: "overloaded_error", message: message}
	}

	return &apiError{status: http.StatusBadGateway, kind: "api_error", message: message}
}

// bannerMessage is the failure text fit for the client and the log: trimmed,
// cut, and without an email address.
func bannerMessage(text string) string {
	return truncateRunes(emailPattern.ReplaceAllString(strings.TrimSpace(text), "<email>"), failureMessageRunes)
}

func retryAfterIn(lower string) time.Duration {
	match := retryAfterPattern.FindStringSubmatch(lower)
	if match == nil {
		return 0
	}

	d, err := time.ParseDuration(match[1])
	if err != nil {
		seconds, err := strconv.ParseFloat(match[1], 64)
		if err != nil {
			return 0
		}

		d = time.Duration(seconds * float64(time.Second))
	}

	return min(max(d, 0), maxRetryAfter)
}

func containsAny(s string, words ...string) bool {
	return slices.ContainsFunc(words, func(word string) bool { return strings.Contains(s, word) })
}

func hasStatus(lower, code string) bool {
	return statusCodes[code].MatchString(lower)
}

// agent is one `agy acp` process spoken to in newline-delimited JSON-RPC 2.0.
// agy runs in its own process group so that killing it also takes down the
// helpers it starts, the MCP stub among them.
type agent struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	onChunk func(text string)
	// onPermission decides a session/request_permission: the id of the option
	// to select, or "" to answer cancelled.
	onPermission func(permissionRequest) string
	// onToolCall runs for every tool call agy starts itself (its own web
	// search among them) or hands to the client.
	onToolCall func()
	// onUsage receives each usage_update agy sends after a model call.
	onUsage func(usageUpdate)

	// prompts is what agy takes in a prompt, read by initialize.
	prompts promptCapabilities

	// activity is when agy last showed a sign of life, as unix nanoseconds: a
	// message or thought chunk, a tool call or an update to one, or a request
	// of its own. A command list or a plan says nothing about the turn.
	activity atomic.Int64

	killOnce sync.Once
	killErr  error

	writeMu sync.Mutex
	nextID  atomic.Int64

	mu      sync.Mutex
	waiting map[int64]chan rpcMessage

	readDone chan struct{}
}

type rpcMessage struct {
	ID     json.RawMessage `json:"id"`
	Method string          `json:"method"`
	Params json.RawMessage `json:"params"`
	Result json.RawMessage `json:"result"`
	Error  *rpcError       `json:"error"`
}

type rpcRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int64  `json:"id"`
	Method  string `json:"method"`
	Params  any    `json:"params"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string {
	return fmt.Sprintf("agy error %d: %s", e.Code, truncateRunes(e.Message, failureMessageRunes))
}

// errAgyStart marks a failure to launch agy at all.
var errAgyStart = errors.New("start agy")

// errPermissionDenied marks a turn that agy ended with no text after the
// bridge answered one of its permission requests cancelled: the tool call it
// wanted never ran, so the empty end_turn is a failure, not an answer.
var errPermissionDenied = errors.New("agy ended the turn empty after a cancelled permission request")

// reasonPermissionDenied is the request log's reason for that failure.
const reasonPermissionDenied = "permission_denied"

// agentEnv is the environment agy runs with: the bridge's own without the
// bridge API key, which agy and the model behind it have no use for, with
// agy's self-updater off so a running bridge never changes the agy it pinned,
// and with home as HOME. exec takes the last of duplicate keys, so HOME goes
// last and wins over the bridge's own.
func agentEnv(base []string, home string) []string {
	env := make([]string, 0, len(base)+2)

	for _, entry := range base {
		if strings.HasPrefix(entry, "AGY_BRIDGE_API_KEY=") {
			continue
		}

		env = append(env, entry)
	}

	return append(env, "AGY_CLI_DISABLE_AUTO_UPDATE=true", "HOME="+home)
}

// stderrTailBytes bounds the tail of agy's stderr kept for the failure log.
const stderrTailBytes = 2048

// tailBuffer keeps the last stderrTailBytes bytes written to it: agy's stderr
// is the only place a crash explains itself, and a chatty agy must not grow
// the bridge's memory.
type tailBuffer struct {
	mu  sync.Mutex
	buf []byte
}

func (t *tailBuffer) Write(p []byte) (int, error) {
	n := len(p)
	p = p[max(0, n-stderrTailBytes):]

	t.mu.Lock()
	defer t.mu.Unlock()

	t.buf = append(t.buf, p...)
	t.buf = t.buf[max(0, len(t.buf)-stderrTailBytes):]

	return n, nil
}

// masked is the tail fit for the log: trimmed, without an email address and
// without a token-like run.
func (t *tailBuffer) masked() string {
	t.mu.Lock()
	defer t.mu.Unlock()

	text := emailPattern.ReplaceAllString(string(t.buf), "<email>")

	return strings.TrimSpace(tokenPattern.ReplaceAllString(text, "<redacted>"))
}

// startAgent spawns agy with home as its HOME; cancelling ctx kills it.
// onChunk receives every agent_message_chunk text, onPermission every
// permission request, which it answers with an option id or cancels, and
// onToolCall every tool_call update, onUsage every usage total, all on the
// reader goroutine; none may block. stderr receives agy's
// stderr until the process is reaped.
// extraArgs go between `acp` and `--disable-telemetry`.
func startAgent(
	ctx context.Context,
	bin string,
	extraArgs []string,
	home string,
	stderr io.Writer,
	onChunk func(string),
	onPermission func(permissionRequest) string,
	onToolCall func(),
	onUsage func(usageUpdate),
) (*agent, error) {
	args := append(append([]string{"acp"}, extraArgs...), "--disable-telemetry")

	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.WaitDelay = agentWaitDelay
	cmd.Env = agentEnv(os.Environ(), home)
	cmd.Stderr = stderr

	a := &agent{
		cmd:          cmd,
		onChunk:      onChunk,
		onPermission: onPermission,
		onToolCall:   onToolCall,
		onUsage:      onUsage,
		waiting:      map[int64]chan rpcMessage{},
		readDone:     make(chan struct{}),
	}
	cmd.Cancel = a.kill

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("%w: stdin: %w", errAgyStart, err)
	}

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("%w: stdout: %w", errAgyStart, err)
	}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("%w: %w", errAgyStart, err)
	}

	a.stdin = stdin

	go a.readLoop(stdout)

	return a, nil
}

// kill ends the whole process group agy leads, once: the context and close
// both reach here, and a repeat would hit a group of zombies.
func (a *agent) kill() error {
	a.killOnce.Do(func() {
		a.killErr = syscall.Kill(-a.cmd.Process.Pid, syscall.SIGKILL)
	})

	return a.killErr
}

// close kills agy, reaps it and waits for the reader to stop. Wait closes the
// stdout pipe, which also ends the reader when a stray helper still holds it.
func (a *agent) close() {
	// A group that already exited answers ESRCH, or EPERM on macOS while its
	// members are unreaped zombies.
	err := a.kill()
	if err != nil && !errors.Is(err, syscall.ESRCH) && !errors.Is(err, syscall.EPERM) {
		log.Printf("kill agy: %v", err)
	}

	// The exit status of a process killed on purpose carries nothing.
	_ = a.cmd.Wait()

	<-a.readDone
}

// initialize opens the ACP connection and keeps the prompt content agy
// advertised, which is all a prompt may carry besides text.
func (a *agent) initialize(ctx context.Context) error {
	params := map[string]any{"protocolVersion": 1, "clientCapabilities": struct{}{}}

	// A reply with no result advertises nothing; it is not a failure.
	result, err := a.request(ctx, "initialize", params)
	if err != nil {
		return err
	}

	a.prompts = parsePromptCapabilities(result)

	return nil
}

// call sends a request and waits for its response, decoding the result into
// result when it is not nil.
func (a *agent) call(ctx context.Context, method string, params, result any) error {
	raw, err := a.request(ctx, method, params)
	if err != nil {
		return err
	}

	if result == nil {
		return nil
	}

	if err := json.Unmarshal(raw, result); err != nil {
		return fmt.Errorf("%s result: %w", method, err)
	}

	return nil
}

// request sends a request and returns the raw result of its response, empty
// when the response carried none.
func (a *agent) request(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := a.nextID.Add(1)
	reply := make(chan rpcMessage, 1)

	a.mu.Lock()
	a.waiting[id] = reply
	a.mu.Unlock()

	defer func() {
		a.mu.Lock()
		delete(a.waiting, id)
		a.mu.Unlock()
	}()

	if err := a.send(rpcRequest{JSONRPC: "2.0", ID: id, Method: method, Params: params}); err != nil {
		return nil, fmt.Errorf("%s: %w", method, err)
	}

	var m rpcMessage

	select {
	case m = <-reply:
	case <-a.readDone:
		select {
		case m = <-reply:
		default:
			return nil, fmt.Errorf("%s: agy exited", method)
		}
	case <-ctx.Done():
		return nil, fmt.Errorf("%s: %w", method, ctx.Err())
	}

	if m.Error != nil {
		return nil, fmt.Errorf("%s: %w", method, m.Error)
	}

	return m.Result, nil
}

func (a *agent) send(v any) error {
	line, err := json.Marshal(v)
	if err != nil {
		return err
	}

	a.writeMu.Lock()
	defer a.writeMu.Unlock()

	_, err = a.stdin.Write(append(line, '\n'))

	return err
}

func (a *agent) readLoop(stdout io.Reader) {
	defer close(a.readDone)

	r := bufio.NewReader(stdout)

	for {
		line, err := r.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			a.dispatch(line)
		}

		if err != nil {
			return
		}
	}
}

func (a *agent) dispatch(line []byte) {
	var m rpcMessage
	if err := json.Unmarshal(line, &m); err != nil {
		log.Printf("agy wrote a non JSON-RPC line (%d bytes)", len(line))

		return
	}

	switch {
	case m.Method != "" && hasID(m.ID):
		a.deny(m)
	case m.Method == "session/update":
		a.update(m.Params)
	case m.Method == "":
		a.deliver(m)
	}
}

// deny answers every agent request cancelled, permission prompts above all:
// the client performs each action itself, and an unanswered request stalls
// the turn. The one exception is a permission request onPermission accepts.
func (a *agent) deny(m rpcMessage) {
	outcome := map[string]string{"outcome": "cancelled"}

	if m.Method == "session/request_permission" {
		var request permissionRequest
		if err := json.Unmarshal(m.Params, &request); err != nil {
			request = permissionRequest{}
		}

		if id := a.onPermission(request); id != "" {
			outcome = map[string]string{"outcome": "selected", "optionId": id}
		}
	}

	answer := rpcResponse{JSONRPC: "2.0", ID: m.ID, Result: map[string]any{"outcome": outcome}}

	if err := a.send(answer); err != nil {
		log.Printf("answer agy %s: %v", m.Method, err)

		return
	}

	a.touch()
}

// permissionRequest is the part of agy's session/request_permission the
// bridge reads: what is asked for and the options that answer it.
type permissionRequest struct {
	ToolCall struct {
		Kind  string `json:"kind"`
		Title string `json:"title"`
	} `json:"toolCall"`
	Options []struct {
		ID   string `json:"optionId"`
		Kind string `json:"kind"`
	} `json:"options"`
}

// permissionKind is an ACP kind agy names, a plain lowercase word such as
// fetch, other, allow_once.
var permissionKind = regexp.MustCompile(`^[a-z_]{1,24}$`)

// permissionWord is one word of a title the log may carry.
var permissionWord = regexp.MustCompile(`^[A-Za-z0-9_/-]{1,32}$`)

// optionFor is the id of the option of the given kind, "" when there is none.
func (r permissionRequest) optionFor(kind string) string {
	for _, option := range r.Options {
		if option.Kind == kind && option.ID != "" {
			return option.ID
		}
	}

	return ""
}

// names reports whether the title names one of the client's tools as a whole
// word, with or without agy's mcp_client_ prefix.
func (r permissionRequest) names(tools []string) bool {
	for _, tool := range tools {
		pattern := `(^|[^A-Za-z0-9_])(mcp_client_)?` + regexp.QuoteMeta(tool) + `($|[^A-Za-z0-9_])`

		if regexp.MustCompile(pattern).MatchString(r.ToolCall.Title) {
			return true
		}
	}

	return false
}

// label describes the request for the log without its arguments: the kind,
// the option kinds and the first four words of the title that are plain
// short words. A title can carry a URL, a path or a secret after those, so
// nothing else is read. A part that is not plain is "-".
func (r permissionRequest) label() (kind, words, options string) {
	kind = "-"
	if permissionKind.MatchString(r.ToolCall.Kind) {
		kind = r.ToolCall.Kind
	}

	var kept []string

	for _, word := range strings.Fields(r.ToolCall.Title) {
		if len(kept) == 4 {
			break
		}

		if permissionWord.MatchString(word) {
			kept = append(kept, word)
		} else {
			kept = append(kept, "-")
		}
	}

	var kinds []string

	for _, option := range r.Options {
		if permissionKind.MatchString(option.Kind) {
			kinds = append(kinds, option.Kind)
		}
	}

	return kind, strings.Join(kept, "_"), strings.Join(kinds, ",")
}

// touch notes a sign of life.
func (a *agent) touch() {
	a.activity.Store(time.Now().UnixNano())
}

func (a *agent) update(params json.RawMessage) {
	var p struct {
		Update struct {
			SessionUpdate string `json:"sessionUpdate"`
			// Content is a text block on a message chunk but an array of
			// blocks on a tool_call_update (agy 1.6.1), so it is decoded only
			// for a chunk.
			Content json.RawMessage `json:"content"`
			// RawOutput is, on a tool_call_update (agy 1.6.1), what agy
			// handed the model for the call, read only for its spill notice.
			RawOutput json.RawMessage `json:"rawOutput"`
			// Used is, on a usage_update, the tokens of the model call just
			// made: its context plus its output.
			Used int `json:"used"`
			// Meta carries, on a usage_update, the running total of the
			// prompt's model calls (agy 1.6.1; 1.5.14 sends the update
			// without it).
			Meta struct {
				Antigravity struct {
					TurnUsage *agyUsage `json:"turnUsage"`
				} `json:"antigravity"`
			} `json:"_meta"`
		} `json:"update"`
	}

	if err := json.Unmarshal(params, &p); err != nil {
		log.Printf("agy session/update: %v", err)

		return
	}

	switch p.Update.SessionUpdate {
	case "agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update":
		a.touch()
	}

	// The MCP stub keeps every part under agy's cut, so a spill means agy
	// lowered its limit or measures a part differently, and the model is
	// again missing most of a result. Only the fact is logged, never the text.
	if p.Update.SessionUpdate == "tool_call_update" && bytes.Contains(p.Update.RawOutput, agySpillNotice) {
		log.Printf("warn: agy spilled a tool result to a file the model cannot read")
	}

	switch {
	case p.Update.SessionUpdate == "agent_message_chunk" && len(p.Update.Content) > 0:
		var chunk struct {
			Text string `json:"text"`
		}

		if err := json.Unmarshal(p.Update.Content, &chunk); err != nil {
			log.Printf("agy message chunk: %v", err)

			return
		}

		if chunk.Text != "" {
			a.onChunk(chunk.Text)
		}
	case p.Update.SessionUpdate == "tool_call":
		a.onToolCall()
	case p.Update.SessionUpdate == "usage_update" &&
		(p.Update.Meta.Antigravity.TurnUsage != nil || p.Update.Used > 0):
		a.onUsage(usageUpdate{total: p.Update.Meta.Antigravity.TurnUsage, used: p.Update.Used})
	}
}

// usageUpdate is one usage_update: total, the prompt's running total (agy
// 1.6.1), or nil when agy sent only used, the tokens of the one model call
// just made (agy 1.5.14, whose updates carry nothing else).
type usageUpdate struct {
	total *agyUsage
	used  int
}

func (a *agent) deliver(m rpcMessage) {
	// The bridge numbers its requests; any other id is not an answer to one.
	var id int64
	if err := json.Unmarshal(m.ID, &id); err != nil {
		return
	}

	a.mu.Lock()
	reply, ok := a.waiting[id]
	a.mu.Unlock()

	if !ok {
		return
	}

	// A duplicate answer must not stall the reader.
	select {
	case reply <- m:
	default:
	}
}

func hasID(id json.RawMessage) bool {
	return !isAbsent(id)
}

func truncateRunes(s string, n int) string {
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}

	return string(runes[:n])
}
