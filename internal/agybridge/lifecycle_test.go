package agybridge

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log"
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
)

// Claude Code puts text beside a tool result in the same message: the body of a skill its Skill tool loaded, a
// system reminder, an instruction the user typed while the tool ran. The held turn reads it after the result
// instead of paying a replay of the whole conversation.
func TestTextBesideToolResultsResumesTheHeldTurn(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)

	last := toolResultMessage(map[string]string{calls[0].id: "Launching skill: release-notes"})
	last["content"] = append(last["content"].([]map[string]any), map[string]any{
		"type": "text",
		"text": "Base directory for this skill",
	})

	text, _, stop, _ := b.turn(t, false, append(first, assistantCalls("Let me look.", calls), last))

	// The fake's "Let me look." can land in either response, so only the end of the text is pinned.
	if !strings.HasSuffix(text, "Tool said: Launching skill: release-notes\n\nBase directory for this skill") ||
		stop != "end_turn" {
		t.Fatalf("continuation answered %q, stop %q", text, stop)
	}

	if n := b.spawned(t); n != 1 {
		t.Fatalf("agy started %d times, want once for the whole turn", n)
	}

	b.waitIdle(t)

	line := logLine(logs, `outcome="end_turn"`)
	if !strings.Contains(line, " continued=true ") || !strings.Contains(line, " extra=false ") {
		t.Fatalf("want a plain continuation in the request line:\n%s", line)
	}
}

func TestContinuationWithAnImageBesideResultsReplays(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)
	parked := livePIDs(t)

	// The user pastes a screenshot while the tool runs: a held turn takes text only, so the conversation is replayed.
	last := toolResultMessage(map[string]string{calls[0].id: "file body"})
	last["content"] = append(last["content"].([]map[string]any),
		map[string]any{"type": "text", "text": "Stop. SCRIPT:prompt new instruction"},
		map[string]any{"type": "image", "source": json.RawMessage(pngSource)},
	)

	text, _, stop, _ := b.turn(t, false, append(first, assistantCalls("Let me look.", calls), last))

	for _, want := range []string{"<conversation_history>", "[tool_result " + calls[0].id + "]\nfile body", "new instruction"} {
		if !strings.Contains(text, want) {
			t.Fatalf("replayed prompt lacks %q:\n%s", want, text)
		}
	}

	if stop != "end_turn" || b.spawned(t) != 2 {
		t.Fatalf("stop %q, agy started %d times", stop, b.spawned(t))
	}

	eventually(t, "the interrupted agy to exit", func() bool {
		for _, pid := range livePIDs(t) {
			for _, old := range parked {
				if pid == old {
					return false
				}
			}
		}

		return true
	})

	b.waitIdle(t)

	if line := logLine(logs, `outcome="end_turn"`); !strings.Contains(line, " continued=false ") ||
		!strings.Contains(line, " extra=true ") {
		t.Fatalf("want an extra replay in the request line:\n%s", line)
	}
}

var webFetchTool = map[string]any{"name": "web_fetch", "input_schema": map[string]any{"type": "object"}}

// Claude Code loads a deferred tool through ToolSearch, so the request after a
// tool call can carry a tool the held agy turn never listed. That turn cannot
// call it: the bridge ends it and replays with the current tools. The limits
// are one slot and one parked turn, so the old turn must be gone before the
// new one is admitted.
func TestToolSetGrowthReplaysInAFreshSession(t *testing.T) {
	logs := captureLog(t)
	limits := map[string]string{"AGY_BRIDGE_MAX_CONCURRENT": "1", "AGY_BRIDGE_MAX_PARKED": "1"}
	b := newBridge(t, limits, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)
	parked := livePIDs(t)

	// The result names the script the replayed session runs: it reports the
	// tools agy listed.
	messages := append(first,
		assistantCalls("Let me look.", calls),
		toolResultMessage(map[string]string{calls[0].id: "SCRIPT:tools"}),
	)
	grown := append(slices.Clone(readFileTool), webFetchTool)

	resp := b.post(t, map[string]any{"model": "x", "tools": grown, "messages": messages})
	expectStatus(t, resp, http.StatusOK)

	got := decodeJSON[messageResponse](t, resp)
	if got.Content[0].Text != "read_file,web_fetch,read_more" || got.StopReason != "end_turn" {
		t.Fatalf("grown request answered %+v", got)
	}

	if n := b.spawned(t); n != 2 {
		t.Fatalf("agy started %d times, want 2 (the held turn and the replay)", n)
	}

	eventually(t, "the held agy to exit", func() bool {
		return !slices.ContainsFunc(livePIDs(t), func(pid int) bool { return slices.Contains(parked, pid) })
	})

	b.waitIdle(t)

	// The two client tools and the bridge's read_more.
	if line := logs.String(); !strings.Contains(line, "tools=3 ") || !strings.Contains(line, "continued=false ") ||
		!strings.Contains(line, "tools_grew=true ") {
		t.Fatalf("want the growth replay in the request line:\n%s", line)
	}
}

// Claude Code's compaction sends the conversation with every tool and a reminder that none may be called. A model
// that is offered the tools calls one anyway, the response ends as tool_use and the compaction reads that as an
// empty summary, so a request carrying the reminder runs without the client's tools.
func TestNoToolsReminderRunsWithoutClientTools(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)
	reminder := "\n\nREMINDER: Do NOT call any tools. Respond with plain text only. Tool calls will be rejected."

	// The same request without the reminder lists the tool.
	resp := b.post(t, map[string]any{"model": "x", "tools": readFileTool, "messages": userText("SCRIPT:tools")})
	expectStatus(t, resp, http.StatusOK)

	if got := decodeJSON[messageResponse](t, resp); got.Content[0].Text != "read_file,read_more" {
		t.Fatalf("control request listed %+v, want read_file,read_more", got.Content)
	}

	// Claude Code appends a system message after the last user message on every step.
	withNote := append(userText("SCRIPT:tools"+reminder), map[string]any{"role": "system", "content": "a note from the harness"})

	resp = b.post(t, map[string]any{"model": "x", "tools": readFileTool, "messages": withNote})
	expectStatus(t, resp, http.StatusOK)

	got := decodeJSON[messageResponse](t, resp)
	for _, block := range got.Content {
		if strings.Contains(block.Text, "read_file") {
			t.Fatalf("a request with the reminder still listed the tool: %+v", got.Content)
		}
	}

	if got.StopReason != "end_turn" {
		t.Fatalf("stop_reason = %q, want end_turn", got.StopReason)
	}

	b.waitIdle(t)

	if line := logs.String(); !strings.Contains(line, "tools=0 ") {
		t.Fatalf("want tools=0 in the request line of the reminder request:\n%s", line)
	}
}

// Auto-compaction can fire right after a tool step, so the reminder arrives beside the results of a held turn. That
// turn keeps the tools it opened with, so the request must not ride into it: it replays without the client's tools.
func TestNoToolsReminderBesideResultsReplaysWithoutClientTools(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)

	last := toolResultMessage(map[string]string{calls[0].id: "file body"})
	last["content"] = append(last["content"].([]map[string]any), map[string]any{
		"type": "text",
		"text": "Summarise. SCRIPT:tools\n\nREMINDER: Do NOT call any tools. Respond with plain text only. " +
			"Tool calls will be rejected.",
	})

	resp := b.post(t, map[string]any{
		"model":    "x",
		"tools":    readFileTool,
		"messages": append(first, assistantCalls("Let me look.", calls), last),
	})
	expectStatus(t, resp, http.StatusOK)

	got := decodeJSON[messageResponse](t, resp)
	for _, block := range got.Content {
		if strings.Contains(block.Text, "read_file") {
			t.Fatalf("the compaction still listed the tool: %+v", got.Content)
		}
	}

	if got.StopReason != "end_turn" || b.spawned(t) != 2 {
		t.Fatalf("stop %q, agy started %d times; want end_turn and a replay", got.StopReason, b.spawned(t))
	}

	b.waitIdle(t)

	line := logLine(logs, `outcome="end_turn"`)
	if !strings.Contains(line, " tools=0 ") || !strings.Contains(line, " continued=false ") {
		t.Fatalf("want a replay without tools in the request line:\n%s", line)
	}
}

// Every half minute Claude Code forks a running background agent for a progress label: the whole history, the same
// tools (denied on its own side) and a request for three to five words. Through agy that replays the history into a
// new session, which the model answers with a tool call that nobody takes, so the session parks until the cap
// evicts it. The label comes from the agent's last tool call instead: no session starts, and the live turn the
// fork's tool result shares an id with stays parked and resumes.
func TestProgressLabelRequestStartsNoAgy(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	first := userText("SCRIPT:tool label")

	_, held, _, _ := b.turn(t, false, first)
	if len(held) != 1 {
		t.Fatalf("the first turn held %d calls, want 1", len(held))
	}

	// The fork's history ends in the live turn's tool result; the prompt joins that user message.
	read := []toolUse{{id: held[0].id, name: "Read", input: `{"file_path":"/repo/internal/render.go"}`}}
	fork := lateResult(first, read, "ok")
	last := fork[len(fork)-1]
	last["content"] = append(last["content"].([]map[string]any), map[string]any{"type": "text", "text": progressPrompt})
	fork = append(fork, map[string]any{"role": "system", "content": "a note from the harness"})

	for _, stream := range []bool{false, true} {
		text, calls, stop, use := b.turn(t, stream, fork)

		if text != "Reading render.go" || len(calls) != 0 || stop != "end_turn" {
			t.Fatalf("stream=%t: label request answered %q %+v stop %q, want the label and end_turn", stream, text, calls, stop)
		}

		// A gateway reads a reply without usage as a lost one and books the whole history as its input.
		if use.InputTokens < 1 || use.OutputTokens < 1 {
			t.Fatalf("stream=%t: usage %+v, want the label's own tokens", stream, use)
		}
	}

	if n := b.spawned(t); n != 1 {
		t.Fatalf("agy started %d times, want only the live turn's", n)
	}

	if sessions, calls := b.srv.reg.size(); sessions != 1 || calls != 1 {
		t.Fatalf("registry holds %d sessions and %d calls, want the live turn's one each", sessions, calls)
	}

	// The same prompt in a request that carries no tools is someone's own prompt: it goes on to agy.
	resp := b.post(t, map[string]any{"model": "x", "messages": []map[string]any{{"role": "user", "content": []map[string]any{
		{"type": "text", "text": "SCRIPT:plain"},
		{"type": "text", "text": progressPrompt},
	}}}})
	expectStatus(t, resp, http.StatusOK)

	if got := decodeJSON[messageResponse](t, resp); got.Content[0].Text != "Hello, world" {
		t.Fatalf("a toolless request with the prompt answered %+v, want agy's reply", got.Content)
	}

	if n := b.spawned(t); n != 2 {
		t.Fatalf("agy started %d times, want the live turn's and the toolless request's", n)
	}

	// The live turn still resumes with its result.
	if text, _, _, _ := b.turn(t, false, lateResult(first, held, "ok")); text != "Tool said: ok" {
		t.Fatalf("the live turn answered %q after the label requests", text)
	}

	if n := b.spawned(t); n != 2 {
		t.Fatalf("the continuation started agy: %d spawns, want the same two", n)
	}

	b.waitIdle(t)

	if line := logs.String(); !strings.Contains(line, `outcome="end_turn local"`) {
		t.Fatalf("want the local answer in the request lines:\n%s", line)
	}
}

// agy cannot refresh the access-only token it was spawned with: a parked turn
// whose token is about to run out is not resumed but replayed into a fresh
// session, which takes a fresh token. A login that refreshes itself resumes.
func TestResumeOnANearlyExpiredTokenReplays(t *testing.T) {
	refreshable := testAccount("a")
	refreshable.RefreshToken = "1//r"

	tests := []struct {
		name     string
		account  Account
		spawned  int
		replayed bool
	}{
		{name: "access only", account: testAccount("a"), spawned: 2, replayed: true},
		{name: "refresh token", account: refreshable, spawned: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Every token of the test is inside the margin.
			setVar(t, &resumeMargin, 2*time.Hour)

			logs := captureLog(t)
			b := newBridgeWith(t, nil, newTestSource(tt.account))
			first := userText("SCRIPT:tool")

			_, calls, _, _ := b.turn(t, false, first)

			messages := append(first,
				assistantCalls("Let me look.", calls),
				toolResultMessage(map[string]string{calls[0].id: "SCRIPT:tools"}),
			)

			text, _, stop, _ := b.turn(t, false, messages)

			want := "Tool said: SCRIPT:tools"
			if tt.replayed {
				want = "read_file,read_more"
			}

			if text != want || stop != "end_turn" {
				t.Fatalf("continuation answered %q, stop %q; want %q", text, stop, want)
			}

			if n := b.spawned(t); n != tt.spawned {
				t.Fatalf("agy started %d times, want %d", n, tt.spawned)
			}

			b.waitIdle(t)

			line := logs.String()
			if strings.Contains(line, "token_near_expiry=true ") != tt.replayed ||
				strings.Contains(line, "continued=true ") == tt.replayed {
				t.Fatalf("request lines:\n%s", line)
			}
		})
	}
}

// Only growth reopens the session: the same tools, or fewer, resume the held turn.
func TestUnchangedOrShrunkToolSetResumes(t *testing.T) {
	tests := []struct {
		name  string
		tools any
	}{
		{name: "equal", tools: readFileTool},
		{name: "shrunk", tools: []map[string]any{}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logs := captureLog(t)
			b := newBridge(t, nil)
			first := userText("SCRIPT:tool")

			_, calls, _, _ := b.turn(t, false, first)

			messages := append(first,
				assistantCalls("Let me look.", calls),
				toolResultMessage(map[string]string{calls[0].id: "ok"}),
			)
			resp := b.post(t, map[string]any{"model": "x", "tools": tt.tools, "messages": messages})
			expectStatus(t, resp, http.StatusOK)

			if got := decodeJSON[messageResponse](t, resp); got.Content[0].Text != "Tool said: ok" {
				t.Fatalf("continuation answered %+v", got)
			}

			if n := b.spawned(t); n != 1 {
				t.Fatalf("agy started %d times, want once for the whole turn", n)
			}

			b.waitIdle(t)

			if strings.Contains(logs.String(), "tools_grew=true") || !strings.Contains(logs.String(), "continued=true ") {
				t.Fatalf("want a plain continuation in the request line:\n%s", logs.String())
			}
		})
	}
}

// lateResult is the request a client sends when it finally answers a call.
func lateResult(first []map[string]any, calls []toolUse, result string) []map[string]any {
	return append(slices.Clone(first),
		assistantCalls("Let me look.", calls),
		toolResultMessage(map[string]string{calls[0].id: result}),
	)
}

// Abandoned tool_use turns must not lock fresh requests out: at the cap the
// oldest parked turn goes and the new request is served.
func TestParkedCapEvictsTheOldestTurn(t *testing.T) {
	b := newBridge(t, nil)

	// 1. The cap fills with parked turns, the first the oldest.
	firsts := make([][]map[string]any, b.srv.cfg.MaxParked)
	held := make([][]toolUse, b.srv.cfg.MaxParked)

	for i := range firsts {
		firsts[i] = userText("SCRIPT:tool turn " + strconv.Itoa(i))
		_, held[i], _, _ = b.turn(t, false, firsts[i])
	}

	// 2. A fresh request at the cap is answered, not refused.
	for _, stream := range []bool{false, true} {
		if text, _, stop, _ := b.turn(t, stream, userText("SCRIPT:plain")); text != "Hello, world" || stop != "end_turn" {
			t.Fatalf("fresh turn at the cap answered %q, stop %q", text, stop)
		}
	}

	if n := b.srv.reg.parked(); n != b.srv.cfg.MaxParked-1 {
		t.Fatalf("%d turns parked after the eviction, want %d", n, b.srv.cfg.MaxParked-1)
	}

	// 3. The evicted turn's late result replays on a fresh session.
	spawned := b.spawned(t)

	if text, _, stop, _ := b.turn(t, false, lateResult(firsts[0], held[0], "SCRIPT:plain")); text != "Hello, world" ||
		stop != "end_turn" {
		t.Fatalf("late result of the evicted turn answered %q, stop %q", text, stop)
	}

	if n := b.spawned(t); n != spawned+1 {
		t.Fatalf("agy started %d times for the replay, want 1", n-spawned)
	}

	// 4. The younger turns still resume.
	if text, _, _, _ := b.turn(t, false, lateResult(firsts[1], held[1], "ok")); text != "Tool said: ok" {
		t.Fatalf("a younger parked turn answered %q", text)
	}

	if n := b.spawned(t); n != spawned+1 {
		t.Fatalf("the continuation started agy: %d spawns after the replay", n-spawned-1)
	}
}

func TestEvictedTurnReplays(t *testing.T) {
	logs := captureLog(t)
	limits := map[string]string{"AGY_BRIDGE_MAX_CONCURRENT": "1", "AGY_BRIDGE_MAX_PARKED": "1"}
	b := newBridge(t, limits, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})

	// 1. The second turn evicts the first at the cap of one.
	firstA, firstB := userText("SCRIPT:tool a"), userText("SCRIPT:tool b")
	_, callsA, _, _ := b.turn(t, false, firstA)
	_, callsB, _, _ := b.turn(t, false, firstB)

	if n := b.srv.reg.parked(); n != 1 {
		t.Fatalf("%d turns parked, want only the second", n)
	}

	// 2. The first one's late result replays, evicting the second in turn.
	if text, _, stop, _ := b.turn(t, false, lateResult(firstA, callsA, "SCRIPT:plain")); text != "Hello, world" ||
		stop != "end_turn" {
		t.Fatalf("replay answered %q, stop %q", text, stop)
	}

	// 3. The second one replays too, and nothing holds a slot or a call.
	if text, _, _, _ := b.turn(t, false, lateResult(firstB, callsB, "SCRIPT:plain")); text != "Hello, world" {
		t.Fatalf("second replay answered %q", text)
	}

	b.waitIdle(t)

	if n := b.spawned(t); n != 4 {
		t.Fatalf("agy started %d times, want 4 (two turns, two replays)", n)
	}

	if held := len(b.srv.slots); held != 0 {
		t.Fatalf("%d server slots leaked", held)
	}

	if line := logs.String(); strings.Count(line, "orphan_results=1 ") != 2 || strings.Contains(line, "continued=true ") {
		t.Fatalf("want two replays and no continuation in the request lines:\n%s", line)
	}
}

// A result and an eviction for the same parked turn arrive together: the turn
// either resumes or is evicted and replayed, never both and never neither.
func TestEvictionRacingResume(t *testing.T) {
	b := newBridge(t, map[string]string{"AGY_BRIDGE_MAX_PARKED": "1"})

	for i := range 8 {
		spawned := b.spawned(t)
		first := userText("SCRIPT:tool race " + strconv.Itoa(i))
		_, calls, _, _ := b.turn(t, false, first)

		resumed := b.postAsync(map[string]any{
			"model":    "x",
			"tools":    readFileTool,
			"messages": lateResult(first, calls, "SCRIPT:plain"),
		})
		fresh := b.postAsync(map[string]any{"model": "x", "tools": readFileTool, "messages": userText("SCRIPT:plain")})

		late, evictor := <-resumed, <-fresh

		if evictor.err != nil || evictor.status != http.StatusOK || evictor.text != "Hello, world" {
			t.Fatalf("round %d: fresh request got %+v", i, evictor)
		}

		// One spawn for the turn itself and one for the fresh request; a
		// replay is a third.
		wantSpawns := map[string]int{"Tool said: SCRIPT:plain": 2, "Hello, world": 3}[late.text]
		if late.err != nil || late.status != http.StatusOK || wantSpawns == 0 {
			t.Fatalf("round %d: late result got %+v", i, late)
		}

		if n := b.spawned(t) - spawned; n != wantSpawns {
			t.Fatalf("round %d: late result answered %q with %d spawns, want %d", i, late.text, n, wantSpawns)
		}

		b.waitIdle(t)

		if parked, held := b.srv.reg.parked(), len(b.srv.slots); parked != 0 || held != 0 {
			t.Fatalf("round %d: %d parked turns and %d slots left", i, parked, held)
		}
	}
}

type asyncReply struct {
	status int
	text   string
	err    error
}

// postAsync sends a Messages request from another goroutine, so two can race.
func (b *bridge) postAsync(body any) <-chan asyncReply {
	reply := make(chan asyncReply, 1)

	go func() {
		raw, err := json.Marshal(body)
		if err != nil {
			reply <- asyncReply{err: err}

			return
		}

		resp, err := b.ts.Client().Post(b.ts.URL+"/v1/messages", "application/json", bytes.NewReader(raw))
		if err != nil {
			reply <- asyncReply{err: err}

			return
		}

		defer resp.Body.Close()

		var got messageResponse

		out := asyncReply{status: resp.StatusCode, err: json.NewDecoder(resp.Body).Decode(&got)}
		if len(got.Content) > 0 {
			out.text = got.Content[0].Text
		}

		reply <- out
	}()

	return reply
}

func TestSlotWaitAnswers529BeforeAnyByte(t *testing.T) {
	b := newBridge(t, map[string]string{"AGY_BRIDGE_MAX_CONCURRENT": "1"}, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	hanging := b.do(t, ctx, http.MethodPost, "/v1/messages", map[string]any{
		"model":    "x",
		"stream":   true,
		"messages": userText("SCRIPT:hang"),
	}, nil)
	waitForEvent(t, bufio.NewReader(hanging.Body), "content_block_delta")

	started := time.Now()
	resp := b.post(t, map[string]any{"model": "x", "stream": true, "messages": userText("SCRIPT:plain")})
	expectOverloaded(t, resp)

	if waited := time.Since(started); waited < 200*time.Millisecond || waited > 2*time.Second {
		t.Fatalf("slot wait took %s", waited)
	}
}

// A fresh request that cannot get a server slot must not cost a parked turn its
// life: a parked turn holds no slot, so ending one frees nothing the request can
// use, and a client retrying its 529 would empty the parked turns for nothing.
func TestSlotWaitDoesNotEvictAParkedTurn(t *testing.T) {
	b := newBridge(t, map[string]string{"AGY_BRIDGE_MAX_PARKED": "1"}, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})

	first := userText("SCRIPT:tool parked")
	_, held, _, _ := b.turn(t, false, first)

	// Every server slot is busy: the fresh request waits and is refused.
	for range cap(b.srv.slots) {
		b.srv.slots <- struct{}{}
	}

	expectOverloaded(t, b.post(t, map[string]any{"model": "x", "messages": userText("SCRIPT:plain")}))

	for range cap(b.srv.slots) {
		<-b.srv.slots
	}

	if n := b.srv.reg.parked(); n != 1 {
		t.Fatalf("%d turns parked after the refused request, want the one it must not evict", n)
	}

	if text, _, _, _ := b.turn(t, false, lateResult(first, held, "ok")); text != "Tool said: ok" {
		t.Fatalf("the parked turn answered %q after the refusal", text)
	}
}

func TestParkedTurnReleasesItsSlot(t *testing.T) {
	b := newBridge(t, map[string]string{"AGY_BRIDGE_MAX_CONCURRENT": "1"}, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)

	// 1. The parked turn leaves the only slot to a new one.
	if text, _, _, _ := b.turn(t, false, userText("SCRIPT:plain")); text != "Hello, world" {
		t.Fatalf("new turn beside a parked one answered %q", text)
	}

	// 2. The parked turn takes the slot back to finish.
	messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))
	if text, _, _, _ := b.turn(t, false, messages); text != "Tool said: ok" {
		t.Fatalf("continuation answered %q", text)
	}
}

func TestContinuationWithoutASlotStaysParked(t *testing.T) {
	b := newBridge(t, map[string]string{"AGY_BRIDGE_MAX_CONCURRENT": "1"}, func(cfg *Config) {
		cfg.SlotWait = 200 * time.Millisecond
	})
	first := userText("SCRIPT:tool")

	_, calls, _, _ := b.turn(t, false, first)

	ctx, cancel := context.WithCancel(context.Background())
	hanging := b.do(t, ctx, http.MethodPost, "/v1/messages", map[string]any{
		"model":    "x",
		"stream":   true,
		"messages": userText("SCRIPT:hang"),
	}, nil)
	waitForEvent(t, bufio.NewReader(hanging.Body), "content_block_delta")

	messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))
	body := map[string]any{"model": "x", "stream": true, "tools": readFileTool, "messages": messages}

	// 1. No slot: 529, and the held call is still there to resume.
	expectOverloaded(t, b.post(t, body))

	if _, held := b.srv.reg.size(); held != 1 {
		t.Fatalf("held calls after a failed resume: %d, want 1", held)
	}

	// 2. Once the slot frees up, the same request resumes the same turn.
	cancel()

	if text, _, _, _ := b.turn(t, true, messages); text != "Tool said: ok" {
		t.Fatalf("continuation answered %q", text)
	}

	if n := b.spawned(t); n != 2 {
		t.Fatalf("agy started %d times, want 2 (the turn and the hang)", n)
	}
}

func TestBannerAfterContinuation(t *testing.T) {
	t.Run("before any byte", func(t *testing.T) {
		b := newBridge(t, nil)
		first := userText("SCRIPT:tool429")

		_, calls, _, _ := b.turn(t, true, first)
		messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

		resp := b.post(t, map[string]any{"model": "x", "stream": true, "tools": readFileTool, "messages": messages})
		expectStatus(t, resp, http.StatusTooManyRequests)

		if resp.Header.Get("Retry-After") != "5" {
			t.Fatalf("retry-after %q", resp.Header.Get("Retry-After"))
		}

		b.waitIdle(t)
	})

	t.Run("mid stream", func(t *testing.T) {
		b := newBridge(t, nil)
		first := userText("SCRIPT:tooltext429")

		_, calls, _, _ := b.turn(t, true, first)
		messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

		resp := b.post(t, map[string]any{"model": "x", "stream": true, "tools": readFileTool, "messages": messages})
		expectStatus(t, resp, http.StatusOK)

		events := readSSE(t, resp.Body)
		last := events[len(events)-1]

		if last.name != "error" || last.data["error"].(map[string]any)["type"] != "rate_limit_error" {
			t.Fatalf("stream ended with %v", eventNames(events))
		}

		if text := streamedText(events); strings.Contains(text, "⚠") || text != "Working." {
			t.Fatalf("banner leaked as text: %q", text)
		}

		b.waitIdle(t)
	})
}

func TestCallbacksUseAUnixSocket(t *testing.T) {
	b := newBridge(t, nil)

	// 1. The socket sits in a directory only this user can enter.
	info, err := os.Stat(filepath.Dir(b.srv.socket))
	if err != nil || info.Mode().Perm() != 0o700 {
		t.Fatalf("socket dir: %v, %v", info, err)
	}

	if info, err := os.Stat(b.srv.socket); err != nil || info.Mode().Type() != os.ModeSocket {
		t.Fatalf("socket: %v, %v", info, err)
	}

	// 2. A tool round trip works with no TCP listener at all and a client
	// address that is not loopback: the callback never depends on either.
	first := userText("SCRIPT:tool")
	got := serveDirect(t, b.srv, map[string]any{"model": "x", "tools": readFileTool, "messages": first})

	if got.StopReason != "tool_use" {
		t.Fatalf("first answer %+v", got)
	}

	calls := []toolUse{{id: got.Content[1].ID, name: got.Content[1].Name, input: string(got.Content[1].Input)}}
	messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "via socket"}))

	got = serveDirect(t, b.srv, map[string]any{"model": "x", "tools": readFileTool, "messages": messages})

	if got.Content[0].Text != "Tool said: via socket" {
		t.Fatalf("continuation answered %+v", got)
	}
}

func serveDirect(t *testing.T, srv *Server, body any) messageResponse {
	t.Helper()

	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(raw))
	req.RemoteAddr = "203.0.113.7:4711"
	rec := httptest.NewRecorder()

	srv.ServeHTTP(rec, req)

	var got messageResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}

	return got
}

func TestDisconnectInsideTheBatchWindow(t *testing.T) {
	setVar(t, &batchWindow, time.Second)

	b := newBridge(t, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	resp := b.do(t, ctx, http.MethodPost, "/v1/messages", map[string]any{
		"model":    "x",
		"stream":   true,
		"tools":    readFileTool,
		"messages": userText("SCRIPT:tool"),
	}, nil)
	waitForEvent(t, bufio.NewReader(resp.Body), "content_block_delta")

	// The call is held but still inside the window: the client never sees it.
	eventually(t, "the tool call to be held", func() bool {
		_, held := b.srv.reg.size()

		return held == 1
	})
	cancel()

	b.waitIdle(t)
}

func TestReserveTreatsACancelledSessionAsAnOrphan(t *testing.T) {
	reg := newRegistry()
	s := newSession(context.Background(), reg, make(chan struct{}, 1), time.Minute)
	reg.add(s)

	id, _, ok := reg.hold(s)
	if !ok {
		t.Fatal("hold failed")
	}

	// Expiry cancelled the session; its cleanup has not removed it yet.
	s.cancel()

	if _, _, ok := reg.reserve([]deliveredResult{{id: id}}); ok {
		t.Fatal("reserved a call of a cancelled session")
	}
}

// syncBuffer collects log output written from several goroutines.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()

	return b.buf.String()
}

func captureLog(t *testing.T) *syncBuffer {
	t.Helper()

	buf := &syncBuffer{}
	log.SetOutput(io.MultiWriter(buf, os.Stderr))
	t.Cleanup(func() { log.SetOutput(os.Stderr) })

	return buf
}

func TestRequestLog(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	resp := b.post(t, map[string]any{"model": "evil\nmodel=forged", "messages": userText("SCRIPT:plain")})
	expectStatus(t, resp, http.StatusOK)

	b.waitIdle(t)

	line := logs.String()

	if !strings.Contains(line, `model="evil\nmodel=forged"`) {
		t.Fatalf("model not quoted:\n%s", line)
	}

	if !regexp.MustCompile(`session=[0-9a-f]{8} `).MatchString(line) || regexp.MustCompile(`[0-9a-f]{32}`).MatchString(line) {
		t.Fatalf("want a short session hash and no raw id:\n%s", line)
	}

	if !strings.Contains(line, "denied=1 ") {
		t.Fatalf("want the denied permission request counted:\n%s", line)
	}

	if !strings.Contains(line, " clean=true cleanup_failed=0 ") {
		t.Fatalf("want the clean mode and a clean removal in the line:\n%s", line)
	}

	if !strings.Contains(line, " account=a attempts=1 affinity=miss ") {
		t.Fatalf("want the account, the attempts and the affinity in the line:\n%s", line)
	}
}

// A client that leaves while agy is still opening its session leaves state
// agy never named; the throwaway home takes it along all the same.
func TestInterruptedSessionNewLeavesNoState(t *testing.T) {
	logs := captureLog(t)

	t.Setenv("FAKE_AGY_HANG_NEW", "1")

	b := newBridge(t, nil)

	ctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
	defer cancel()

	raw, err := json.Marshal(map[string]any{"model": "x", "messages": userText("SCRIPT:plain")})
	if err != nil {
		t.Fatal(err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.ts.URL+"/v1/messages", bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}

	// The client gives up while agy has not answered session/new.
	if resp, err := b.ts.Client().Do(req); err == nil {
		_ = resp.Body.Close()
	}

	b.waitIdle(t)
	assertHomesGone(t, b.homes)

	if strings.Contains(logs.String(), "removing agy's home failed") {
		t.Fatalf("an interrupted session/new failed its removal:\n%s", logs.String())
	}
}

func TestRefusedSessionNewLeavesNoState(t *testing.T) {
	logs := captureLog(t)

	t.Setenv("FAKE_AGY_FAIL_NEW", "1")

	b := newBridge(t, nil)

	resp := b.post(t, map[string]any{"model": "x", "messages": userText("SCRIPT:plain")})
	if resp.StatusCode == http.StatusOK {
		t.Fatal("a refused session answered 200")
	}

	b.waitIdle(t)
	assertHomesGone(t, b.homes)

	if strings.Contains(logs.String(), "removing agy's home failed") {
		t.Fatalf("a refused session/new failed its removal:\n%s", logs.String())
	}
}

func TestRequestLogNamesTheBuiltInMode(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, map[string]string{"AGY_BRIDGE_CLEAN": "false"})

	expectStatus(t, b.post(t, map[string]any{"model": "x", "messages": userText("SCRIPT:plain")}), http.StatusOK)
	b.waitIdle(t)

	if !strings.Contains(logs.String(), " clean=false cleanup_failed=0 ") {
		t.Fatalf("want clean=false in the line:\n%s", logs.String())
	}
}

func TestCleanupFailuresAreCountedWithoutPaths(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permissions, so the removal cannot be made to fail")
	}

	logs := captureLog(t)
	b := newBridge(t, nil)
	first := userText("SCRIPT:tool")

	// 1. The turn parks with its home in place; the account dir then turns
	// read only, so the home can no longer be unlinked from it.
	_, calls, _, _ := b.turn(t, false, first)

	accountDir := filepath.Join(b.homes, "a")
	if err := os.Chmod(accountDir, 0o500); err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		_ = os.Chmod(accountDir, 0o700)

		entries, _ := os.ReadDir(accountDir)
		for _, entry := range entries {
			if entry.IsDir() {
				_ = os.RemoveAll(filepath.Join(accountDir, entry.Name()))
			}
		}
	})

	// 2. The turn finishes and its removal fails, counted in its line.
	messages := append(first, assistantCalls("Let me look.", calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))
	if text, _, _, _ := b.turn(t, false, messages); text != "Tool said: ok" {
		t.Fatalf("continuation answered %q", text)
	}

	b.waitIdle(t)

	line := logs.String()

	if !strings.Contains(line, " cleanup_failed=1 ") || !strings.Contains(line, "removing agy's home failed: permission denied") {
		t.Fatalf("want one failed removal counted with its cause:\n%s", line)
	}

	for _, secret := range []string{b.homes, b.home, b.srv.root, fakeSessionID()} {
		if strings.Contains(line, secret) {
			t.Fatalf("log carries %q:\n%s", secret, line)
		}
	}
}

func TestLogsCarryNoPromptToolArgumentOrPath(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, map[string]string{"AGY_BRIDGE_API_KEY": "key-marker-4711"})

	body := map[string]any{
		"model":    "x",
		"system":   "system-marker-4711",
		"tools":    readFileTool,
		"messages": userText("SCRIPT:tool prompt-marker-4711"),
	}
	header := http.Header{"X-Api-Key": {"key-marker-4711"}}

	resp := b.do(t, context.Background(), http.MethodPost, "/v1/messages", body, header)
	expectStatus(t, resp, http.StatusOK)

	got := decodeJSON[messageResponse](t, resp)

	messages := append(userText("SCRIPT:tool prompt-marker-4711"),
		assistantCalls("", []toolUse{{id: got.Content[1].ID, name: "read_file", input: string(got.Content[1].Input)}}),
		toolResultMessage(map[string]string{got.Content[1].ID: "result-marker-4711"}),
	)
	body["messages"] = messages
	expectStatus(t, b.do(t, context.Background(), http.MethodPost, "/v1/messages", body, header), http.StatusOK)
	b.waitIdle(t)

	line := logs.String()

	acct := testAccount("a")

	for _, secret := range []string{
		"marker-4711", "a.txt", b.home, b.homes, b.srv.root, b.srv.workspace, b.srv.socket, fakeSessionID(), "clean-chat",
		".agents", acct.AccessToken, acct.Email,
	} {
		if strings.Contains(line, secret) {
			t.Fatalf("log carries %q:\n%s", secret, line)
		}
	}
}

func TestHungSessionStateIsRemovedWhenTheClientLeaves(t *testing.T) {
	b := newBridge(t, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	resp := b.do(t, ctx, http.MethodPost, "/v1/messages", map[string]any{
		"model":    "x",
		"stream":   true,
		"messages": userText("SCRIPT:hang"),
	}, nil)
	waitForEvent(t, bufio.NewReader(resp.Body), "content_block_delta")
	cancel()

	b.waitIdle(t)
	assertHomesGone(t, b.homes)
}

func TestSessionFailureKeepsLocalDetailInTheLog(t *testing.T) {
	logs := captureLog(t)
	missing := filepath.Join(t.TempDir(), "no-such-agy")
	b := newBridge(t, map[string]string{"AGY_BIN": missing})

	resp := b.post(t, map[string]any{"model": "x", "messages": userText("SCRIPT:plain")})
	expectStatus(t, resp, http.StatusBadGateway)

	got := decodeJSON[errorEnvelope](t, resp)

	if got.Error.Message != "agy failed to start" {
		t.Fatalf("client saw %q", got.Error.Message)
	}

	if !strings.Contains(logs.String(), missing) {
		t.Fatalf("log lacks the detail:\n%s", logs.String())
	}
}

func expectOverloaded(t *testing.T, resp *http.Response) {
	t.Helper()

	expectStatus(t, resp, statusOverloaded)

	if resp.Header.Get("Retry-After") != "5" || resp.Header.Get("Content-Type") != "application/json" {
		t.Fatalf("headers %v", resp.Header)
	}

	if got := decodeJSON[errorEnvelope](t, resp); got.Error.Type != "overloaded_error" {
		t.Fatalf("error body = %+v", got)
	}
}

// A turn agy ends with no text after the bridge cancelled one of its permission requests is a failure the gateway
// walks past, not an empty answer, and the log names the tool without its arguments.
func TestDeniedEmptyTurnFails(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	resp := b.post(t, map[string]any{"model": "x", "messages": userText("SCRIPT:deniedempty")})
	expectStatus(t, resp, http.StatusBadGateway)

	b.waitIdle(t)

	line := logs.String()

	if !strings.Contains(line, "kind=fetch title=read_url_content_-") {
		t.Fatalf("want the denied tool named in the log:\n%s", line)
	}

	if !strings.Contains(line, "reason=permission_denied") {
		t.Fatalf("want the failure reason in the request line:\n%s", line)
	}

	if strings.Contains(line, "s3cret") || strings.Contains(line, "feeds.example.test") {
		t.Fatalf("a URL from the permission title reached the log:\n%s", line)
	}
}

// A permission request that names one of the client's tools is answered with its allow-once option, so the call
// reaches the stub; the same request for a tool the client did not declare stays cancelled.
func TestPermissionRequestForAClientToolIsAllowed(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	if got := b.ask(t, "permitted", readFileTool); got != "allowed" {
		t.Fatalf("answer %q, want the allow option selected", got)
	}

	b.waitIdle(t)

	if line := logs.String(); !strings.Contains(line, "agy permission request for a client tool allowed: kind=other title=Run_mcp_client_read_file options=reject_once,allow_once") {
		t.Fatalf("want the allowed request in the log:\n%s", line)
	}

	resp := b.post(t, map[string]any{"model": "x", "tools": readFileTool, "messages": userText("SCRIPT:deniedempty")})
	expectStatus(t, resp, http.StatusBadGateway)
}

// wantNudge is the follow-up Claude Code 2.1.326 sends after an empty end_turn, word for word.
const wantNudge = "[Your previous response had no visible output. Please continue and produce a user-visible response.]"

// prompts lists, for each fake agy the bridge spawned, the text of every session/prompt it got.
func (b *bridge) prompts(t *testing.T) [][]string {
	t.Helper()

	var all [][]string

	for _, name := range fakePIDs(t, "agy") {
		if slices.Contains(b.agyBefore, name) {
			continue
		}

		_, pid, _ := strings.Cut(filepath.Base(name), "-")

		raw, err := os.ReadFile(filepath.Join(filepath.Dir(name), "prompts-"+pid))
		if err != nil {
			t.Fatal(err)
		}

		var prompts []string
		if err := json.Unmarshal(raw, &prompts); err != nil {
			t.Fatal(err)
		}

		all = append(all, prompts)
	}

	return all
}

// assertNudged fails unless one agy ran the turn and got its prompt and then the nudge, nothing more.
func assertNudged(t *testing.T, b *bridge) {
	t.Helper()

	prompts := b.prompts(t)
	if len(prompts) != 1 || len(prompts[0]) != 2 || prompts[0][1] != wantNudge {
		t.Fatalf("want one agy given its prompt and then the nudge, got %q", prompts)
	}
}

// A turn agy ends with thoughts alone comes back from Claude Code as a request asking for visible output, which no
// held call answers, so it would replay the whole conversation. The bridge asks the same agy session once more and
// streams that answer into the same response.
func TestEmptyEndTurnIsNudgedInTheSameSession(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run("stream="+strconv.FormatBool(stream), func(t *testing.T) {
			logs := captureLog(t)
			b := newBridge(t, nil)

			text, calls, stop, use := b.turn(t, stream, userText("SCRIPT:thinkonly"))
			if text != "Visible after the nudge." || len(calls) != 0 || stop != "end_turn" {
				t.Fatalf("answered %q, calls %+v, stop %q", text, calls, stop)
			}

			// Both prompts are agy model calls: 2 output tokens for the thoughts, 3 for the answer.
			if use.OutputTokens != 5 {
				t.Fatalf("output tokens %d, want both prompts' 5", use.OutputTokens)
			}

			b.waitIdle(t)
			assertNudged(t, b)

			line := logLine(logs, `outcome="end_turn"`)
			if !strings.Contains(line, " nudged=true ") || !strings.Contains(line, " orphan_results=0 ") {
				t.Fatalf("want a nudge and no orphan in the request line:\n%s", line)
			}
		})
	}
}

// The production case: the model's last tool call is answered, and the resumed turn ends with thoughts alone. The
// nudge rides the held session, so the request after it never carries a result nobody holds.
func TestEmptyEndAfterAToolResultIsNudged(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run("stream="+strconv.FormatBool(stream), func(t *testing.T) {
			logs := captureLog(t)
			b := newBridge(t, nil)
			first := userText("SCRIPT:toolthink")

			text, calls, _, _ := b.turn(t, stream, first)
			messages := append(first, assistantCalls(text, calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

			if got, _, stop, _ := b.turn(t, stream, messages); got != "Reviewed." || stop != "end_turn" {
				t.Fatalf("continuation answered %q, stop %q", got, stop)
			}

			b.waitIdle(t)
			assertNudged(t, b)

			line := logLine(logs, `outcome="end_turn"`)
			for _, want := range []string{" continued=true ", " nudged=true ", " orphan_results=0 "} {
				if !strings.Contains(line, want) {
					t.Fatalf("request line lacks %q:\n%s", want, line)
				}
			}

			if first := logLine(logs, `outcome="tool_use"`); !strings.Contains(first, " nudged=false ") {
				t.Fatalf("the tool_use response was not nudged:\n%s", first)
			}
		})
	}
}

// A nudge that makes the model call a tool hands the call out like any other: the turn parks and the result
// resumes it by its id.
func TestNudgeToolCallParksAndResumes(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)
	first := userText("SCRIPT:thinktool")

	text, calls, stop, _ := b.turn(t, false, first)
	if stop != "tool_use" || len(calls) != 1 || !strings.HasPrefix(calls[0].id, "toolu_") {
		t.Fatalf("nudged turn ended %q with calls %+v", stop, calls)
	}

	messages := append(first, assistantCalls(text, calls), toolResultMessage(map[string]string{calls[0].id: "b body"}))

	if got, _, stop, _ := b.turn(t, false, messages); got != "Tool said: b body" || stop != "end_turn" {
		t.Fatalf("continuation answered %q, stop %q", got, stop)
	}

	if n := b.spawned(t); n != 1 {
		t.Fatalf("agy started %d times, want once for the whole turn", n)
	}

	b.waitIdle(t)
	assertNudged(t, b)

	// Only the response that carried the nudge's output is marked.
	if line := logLine(logs, `outcome="tool_use"`); !strings.Contains(line, " nudged=true ") {
		t.Fatalf("want the nudged tool_use response marked:\n%s", line)
	}

	if line := logLine(logs, `outcome="end_turn"`); !strings.Contains(line, " nudged=false ") {
		t.Fatalf("want the response after the resume unmarked:\n%s", line)
	}
}

// The text before the last tool call went out with the tool_use response, so the response after the result is
// still silent and gets the nudge.
func TestEmptyEndAfterTextAndAToolResultIsNudged(t *testing.T) {
	b := newBridge(t, nil)
	first := userText("SCRIPT:texttoolthink")

	text, calls, _, _ := b.turn(t, false, first)
	if text != "Let me look." || len(calls) != 1 {
		t.Fatalf("first response %q, calls %+v", text, calls)
	}

	messages := append(first, assistantCalls(text, calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

	if got, _, stop, _ := b.turn(t, false, messages); got != "Reviewed." || stop != "end_turn" {
		t.Fatalf("continuation answered %q, stop %q", got, stop)
	}

	b.waitIdle(t)
	assertNudged(t, b)
}

// Claude Code sees no visible output when no text block holds anything but whitespace, so a turn that ends with a
// blank chunk is nudged like a silent one. The blank text already relayed stays in the response.
func TestWhitespaceOnlyEndTurnIsNudged(t *testing.T) {
	tests := []struct {
		script string
		want   string
		nudged bool
	}{
		{script: "blankspace", want: " Visible after the nudge.", nudged: true},
		{script: "blanklines", want: "\n\nVisible after the nudge.", nudged: true},
		{script: "blankok", want: " ok "},
	}

	for _, tt := range tests {
		for _, stream := range []bool{false, true} {
			t.Run(tt.script+"/stream="+strconv.FormatBool(stream), func(t *testing.T) {
				logs := captureLog(t)
				b := newBridge(t, nil)

				text, _, stop, _ := b.turn(t, stream, userText("SCRIPT:"+tt.script))
				if text != tt.want || stop != "end_turn" {
					t.Fatalf("answered %q, stop %q, want %q", text, stop, tt.want)
				}

				b.waitIdle(t)

				if tt.nudged {
					assertNudged(t, b)
				} else if prompts := b.prompts(t); len(prompts) != 1 || len(prompts[0]) != 1 {
					t.Fatalf("want one prompt and no nudge, got %q", prompts)
				}

				want := " nudged=" + strconv.FormatBool(tt.nudged) + " "
				if line := logLine(logs, `outcome="end_turn"`); !strings.Contains(line, want) {
					t.Fatalf("request line lacks %q:\n%s", want, line)
				}
			})
		}
	}
}

// Blank text before the last tool call and blank text after its result: the response after the result is still
// empty to Claude Code, so it is nudged.
func TestWhitespaceOnlyEndAfterAToolResultIsNudged(t *testing.T) {
	b := newBridge(t, nil)
	first := userText("SCRIPT:blanktoolthink")

	text, calls, _, _ := b.turn(t, false, first)
	if text != " " || len(calls) != 1 {
		t.Fatalf("first response %q, calls %+v", text, calls)
	}

	messages := append(first, assistantCalls(text, calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

	if got, _, stop, _ := b.turn(t, false, messages); got != "\n\nReviewed." || stop != "end_turn" {
		t.Fatalf("continuation answered %q, stop %q", got, stop)
	}

	b.waitIdle(t)
	assertNudged(t, b)
}

// agy folds a refusal into end_turn for the client, but only a real end_turn is nudged.
func TestRefusalWithoutTextIsNotNudged(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	text, _, stop, _ := b.turn(t, false, userText("SCRIPT:refusal"))
	if text != "" || stop != "end_turn" {
		t.Fatalf("answered %q, stop %q", text, stop)
	}

	b.waitIdle(t)

	if prompts := b.prompts(t); len(prompts) != 1 || len(prompts[0]) != 1 {
		t.Fatalf("want one prompt and no nudge, got %q", prompts)
	}

	if line := logLine(logs, `outcome="end_turn"`); !strings.Contains(line, " nudged=false ") {
		t.Fatalf("want no nudge in the request line:\n%s", line)
	}
}

// contextOf is the input side of a usage, which Claude Code reads as the size of the context.
func contextOf(use usage) int {
	return use.InputTokens + use.CacheReadInputTokens + use.CacheCreationInputTokens
}

// agy 1.6.1 sends its running usage total and starts it over with every session/prompt. A nudged response reports
// the nudge call's context alone, never the first prompt's beside it, and every output once.
func TestNudgedResponseReportsOneContext(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run("stream="+strconv.FormatBool(stream), func(t *testing.T) {
			b := newBridge(t, nil)

			text, _, _, use := b.turn(t, stream, userText("SCRIPT:usagethink"))
			if text != "Visible after the nudge." {
				t.Fatalf("answered %q", text)
			}

			if contextOf(use) != 1100 || use.OutputTokens != 25 {
				t.Fatalf("usage %+v, want the nudge call's context of 1100 and both outputs, 25", use)
			}

			b.waitIdle(t)
		})
	}
}

// A nudge answered with a tool call spans three responses: each reports its own call's context, and their outputs
// add up to agy's total over both prompts.
func TestNudgeToolCallUsageCountsEachCallOnce(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run("stream="+strconv.FormatBool(stream), func(t *testing.T) {
			b := newBridge(t, nil)
			messages := userText("SCRIPT:usagetoolthink")

			var uses []usage

			for _, result := range []string{"a body", "b body"} {
				text, calls, stop, use := b.turn(t, stream, messages)
				if stop != "tool_use" || len(calls) != 1 {
					t.Fatalf("response %d ended %q with calls %+v", len(uses)+1, stop, calls)
				}

				uses = append(uses, use)
				messages = append(messages, assistantCalls(text, calls), toolResultMessage(map[string]string{
					calls[0].id: result,
				}))
			}

			text, _, stop, use := b.turn(t, stream, messages)
			if text != "Tool said: b body" || stop != "end_turn" {
				t.Fatalf("last response %q, stop %q", text, stop)
			}

			uses = append(uses, use)
			out := 0

			for i, use := range uses {
				if contextOf(use) > 1200 {
					t.Fatalf("response %d reports a context of %d, more than any one call's: %+v", i+1, contextOf(use), uses)
				}

				out += use.OutputTokens
			}

			if out != 57 {
				t.Fatalf("outputs add up to %d, want agy's 35 + 22: %+v", out, uses)
			}

			b.waitIdle(t)
			assertNudged(t, b)
		})
	}
}

// A turn with visible text is never nudged, neither at its first end nor after a tool result.
func TestTurnWithTextIsNotNudged(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	if text, _, _, _ := b.turn(t, false, userText("SCRIPT:plain")); text != "Hello, world" {
		t.Fatalf("answered %q", text)
	}

	first := userText("SCRIPT:tool")
	text, calls, _, _ := b.turn(t, false, first)
	messages := append(first, assistantCalls(text, calls), toolResultMessage(map[string]string{calls[0].id: "ok"}))

	if got, _, _, _ := b.turn(t, false, messages); !strings.HasSuffix(got, "Tool said: ok") {
		t.Fatalf("continuation answered %q", got)
	}

	b.waitIdle(t)

	for _, prompts := range b.prompts(t) {
		if len(prompts) != 1 {
			t.Fatalf("an agy got %d prompts, want 1: %q", len(prompts), prompts)
		}
	}

	if lines := logs.String(); strings.Contains(lines, "nudged=true") || strings.Count(lines, " nudged=false ") != 3 {
		t.Fatalf("want three request lines, none nudged:\n%s", lines)
	}
}

// A model that stays silent after the nudge too ends the response empty, as before: one nudge per turn.
func TestDoublyEmptyTurnStopsAfterOneNudge(t *testing.T) {
	logs := captureLog(t)
	b := newBridge(t, nil)

	text, calls, stop, _ := b.turn(t, false, userText("SCRIPT:thinktwice"))
	if text != "" || len(calls) != 0 || stop != "end_turn" {
		t.Fatalf("answered %q, calls %+v, stop %q", text, calls, stop)
	}

	b.waitIdle(t)
	assertNudged(t, b)

	if line := logLine(logs, `outcome="end_turn"`); !strings.Contains(line, " nudged=true ") {
		t.Fatalf("want the nudge in the request line:\n%s", line)
	}
}
