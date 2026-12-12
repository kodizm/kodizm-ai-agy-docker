package agybridge

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestClassifyBanner(t *testing.T) {
	tests := []struct {
		name       string
		chunk      string
		status     int
		kind       failureKind
		retryAfter time.Duration
	}{
		{
			name:   "resource exhausted is quota",
			chunk:  "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Resource has been exhausted.",
			status: http.StatusTooManyRequests,
			kind:   kindQuota,
		},
		{
			name:   "the word quota is quota",
			chunk:  "⚠ API error (attempt 1): code 429: Quota exceeded for Claude and GPT models",
			status: http.StatusTooManyRequests,
			kind:   kindQuota,
		},
		{
			name:   "any other 429 is a rate limit",
			chunk:  "⚠ API error (attempt 1): code 429: Too many requests",
			status: http.StatusTooManyRequests,
			kind:   kindRate,
		},
		{
			name:   "unavailable",
			chunk:  "⚠ API error (attempt 1): UNAVAILABLE (code 503): try later",
			status: statusOverloaded,
			kind:   kindCapacity,
		},
		{
			name:   "overloaded",
			chunk:  "  ⚠ API error (attempt 1): code 529 overloaded",
			status: statusOverloaded,
			kind:   kindCapacity,
		},
		{
			name:   "authentication required",
			chunk:  "Authentication required. Please visit the URL to log in: https://accounts.example.test/auth",
			status: http.StatusBadGateway,
			kind:   kindAuth,
		},
		{
			name:   "status name and code without API error before them",
			chunk:  "⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).",
			status: http.StatusTooManyRequests,
			kind:   kindQuota,
		},
		{
			name:   "unauthenticated",
			chunk:  "⚠ API error (attempt 1): UNAUTHENTICATED (code 401): invalid credentials",
			status: http.StatusBadGateway,
			kind:   kindAuth,
		},
		{
			name:   "invalid grant",
			chunk:  "⚠ Agent execution terminated: oauth2: invalid_grant",
			status: http.StatusBadGateway,
			kind:   kindAuth,
		},
		{
			name:   "validation required",
			chunk:  "⚠ API error (attempt 1): PERMISSION_DENIED (code 403): validation_required",
			status: http.StatusBadGateway,
			kind:   kindVerification,
		},
		{
			name:   "verify your account",
			chunk:  "⚠ API error (attempt 1): code 403: Please verify your account to continue.",
			status: http.StatusBadGateway,
			kind:   kindVerification,
		},
		{
			name:   "a 403 with a validation url",
			chunk:  "⚠ API error (attempt 1): code 403: see https://accounts.example.test/signin/validate?x=1",
			status: http.StatusBadGateway,
			kind:   kindVerification,
		},
		{
			name:   "terminated",
			chunk:  "⚠ Agent execution terminated due to error.",
			status: http.StatusBadGateway,
			kind:   kindOther,
		},
		{
			name:       "a retry delay in seconds",
			chunk:      "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): retry in 12.5s",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 12500 * time.Millisecond,
		},
		{
			name:       "a JSON retryDelay",
			chunk:      `⚠ API error (attempt 1): code 429: {"details":[{"retryDelay": "30s"}]}`,
			status:     http.StatusTooManyRequests,
			kind:       kindRate,
			retryAfter: 30 * time.Second,
		},
		{
			name:       "a quotaResetDelay",
			chunk:      `⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): {"quotaResetDelay":"1h2m3s"}`,
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: time.Hour + 2*time.Minute + 3*time.Second,
		},
		{
			name:       "resets in",
			chunk:      "⚠ API error (attempt 1): code 429: weekly quota for Gemini 4 Argon resets in 5h",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 5 * time.Hour,
		},
		{
			name:       "a bare count after",
			chunk:      "⚠ API error (attempt 1): UNAVAILABLE (code 503): try again after 40",
			status:     statusOverloaded,
			kind:       kindCapacity,
			retryAfter: 40 * time.Second,
		},
		{
			// agy streams this in place of an answer once a five-hour or weekly window is spent.
			name:       "an individual quota notice",
			chunk:      "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 4h43m23s.",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 4*time.Hour + 43*time.Minute + 23*time.Second,
		},
		{
			// The thirdparty group's notice, the one a Claude model meets, as a client printed it (2026-12-03).
			name:       "a third-party quota notice",
			chunk:      "Third-party quota reached. Please switch to Gemini models or upgrade your subscription to increase your limits. Resets in 4h51m29s.",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 4*time.Hour + 51*time.Minute + 29*time.Second,
		},
		{
			// The wording of 2026-12-12: a window name, "usage limit" instead of "quota".
			name:       "a five-hour usage limit notice",
			chunk:      "\n⚠ 5-hour third-party usage limit reached. Switch to Gemini models or wait for your limit to reset. Resets in 4h49m16s.\n",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 4*time.Hour + 49*time.Minute + 16*time.Second,
		},
		{
			name:       "a weekly usage limit notice",
			chunk:      "⚠ Weekly Gemini usage limit reached. Switch to another model or wait for your limit to reset. Resets in 51h0m0s.",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 51 * time.Hour,
		},
		{
			name:       "a signed third-party quota notice",
			chunk:      "⚠ Third-party quota reached. Please switch to Gemini models or upgrade your subscription to increase your limits. Resets in 4h51m29s.",
			status:     http.StatusTooManyRequests,
			kind:       kindQuota,
			retryAfter: 4*time.Hour + 51*time.Minute + 29*time.Second,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := classifyBanner(tt.chunk)

			if got == nil || got.Status != tt.status || got.Kind != tt.kind || got.RetryAfter != tt.retryAfter {
				t.Fatalf("classifyBanner = %+v, want %d %s %s", got, tt.status, tt.kind, tt.retryAfter)
			}
		})
	}
}

func TestClassifyBannerIgnoresOrdinaryText(t *testing.T) {
	for _, chunk := range []string{
		"The API error (code 429) means you are rate limited.",
		"Your quota resets in 5h.",
		"Individual quota reached is the text agy shows once a window is spent.",
		"The quota reached its limit yesterday, so the job was paused.",
		"The quota reached.",
		"The quota reached",
		"- Third-party quota reached.",
		"API quota reached! Try again later.",
		"The 5-hour usage limit reached 100% yesterday. Resets in 4h.",
		"Rate limits: the usage limit reached.\nSee the docs, it Resets in 4h.",
		"Agy prints Third-party quota reached. Please upgrade. Resets in 4h.",
		"Yes the free tier quota reached. Resets in 3 hours according to the dashboard.",
		"In this case the API quota reached. The fix below parses it.\n\n```go\n// Resets in 5m\n```",
		"Your monthly usage limit reached. Once it Resets in 30 days you can continue.",
		"",
	} {
		if got := classifyBanner(chunk); got != nil {
			t.Fatalf("classifyBanner(%q) = %+v, want nil", chunk, got)
		}
	}
}

// A JSON-RPC error carries no banner prefix: the words alone classify it.
func TestClassifyText(t *testing.T) {
	tests := []struct {
		text string
		kind failureKind
	}{
		{text: "Authentication required. Please visit the URL to log in:", kind: kindAuth},
		{text: "request had invalid authentication credentials: 401", kind: kindAuth},
		{text: "RESOURCE_EXHAUSTED", kind: kindQuota},
		{text: "refused", kind: kindOther},
	}

	for _, tt := range tests {
		if got := classifyText(tt.text); got.Kind != tt.kind {
			t.Fatalf("classifyText(%q) = %+v, want %s", tt.text, got, tt.kind)
		}
	}
}

// The message is cut for the client, but the whole banner is classified: a
// delay past the cut still counts.
func TestClassifyBannerParsesBeforeTheCut(t *testing.T) {
	banner := "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): " + strings.Repeat("é", 400) + " retry in 45s"

	if got := classifyBanner(banner); got == nil || got.RetryAfter != 45*time.Second {
		t.Fatalf("classifyBanner = %+v, want a 45s delay", got)
	}

	if n := len([]rune(bannerMessage(banner))); n != failureMessageRunes {
		t.Fatalf("message has %d runes, want %d", n, failureMessageRunes)
	}
}

func TestBannerMessageCarriesNoEmail(t *testing.T) {
	got := bannerMessage("⚠ API error (attempt 1): code 403: verify your account a.b+c@gmail.com at x?hint=a%40gmail.com")

	if strings.Contains(got, "gmail") || strings.Count(got, "<email>") != 2 {
		t.Fatalf("message %q", got)
	}
}

func TestStderrTailKeepsOnlyTheLastBytes(t *testing.T) {
	var tail tailBuffer

	huge := strings.Repeat("x ", 3*stderrTailBytes)
	if n, err := tail.Write([]byte(huge + "end")); n != len(huge)+3 || err != nil {
		t.Fatalf("Write = %d, %v", n, err)
	}

	if _, err := tail.Write([]byte(" mail a@b.co")); err != nil {
		t.Fatal(err)
	}

	got := tail.masked()
	if len(tail.buf) != stderrTailBytes || !strings.HasSuffix(got, "end mail <email>") {
		t.Fatalf("tail holds %d bytes, masked %q", len(tail.buf), got[max(0, len(got)-40):])
	}
}

func TestStderrTailMasksATokenLikeRun(t *testing.T) {
	var tail tailBuffer

	secret := strings.Repeat("a1B2", 12)
	if _, err := tail.Write([]byte("Authorization: Bearer " + secret + " done")); err != nil {
		t.Fatal(err)
	}

	got := tail.masked()
	if strings.Contains(got, secret) || !strings.HasSuffix(got, "Bearer <redacted> done") {
		t.Fatalf("masked %q", got)
	}
}

func TestFailureAPIError(t *testing.T) {
	tests := []struct {
		f      failure
		status int
		kind   string
	}{
		{f: failure{Status: http.StatusTooManyRequests, Kind: kindQuota}, status: http.StatusTooManyRequests, kind: "rate_limit_error"},
		{f: failure{Status: statusOverloaded, Kind: kindCapacity}, status: statusOverloaded, kind: "overloaded_error"},
		{f: failure{Status: http.StatusBadGateway, Kind: kindAuth}, status: http.StatusBadGateway, kind: "api_error"},
	}

	for _, tt := range tests {
		if got := tt.f.apiError("m"); got.status != tt.status || got.kind != tt.kind || got.message != "m" {
			t.Fatalf("apiError = %+v, want %d %s", got, tt.status, tt.kind)
		}
	}
}

func TestParsePromptCapabilities(t *testing.T) {
	both := promptCapabilities{image: true, embeddedContext: true}

	tests := []struct {
		name   string
		result string
		want   promptCapabilities
	}{
		{
			name:   "v1 advertises both",
			result: `{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"image":true,"audio":true,"embeddedContext":true}}}`,
			want:   both,
		},
		{
			name:   "v1 image only",
			result: `{"agentCapabilities":{"promptCapabilities":{"image":true,"embeddedContext":false}}}`,
			want:   promptCapabilities{image: true},
		},
		{
			name:   "v2 draft takes an object as advertised and null as not",
			result: `{"agentCapabilities":{"prompt":{"image":{},"embeddedContext":null}}}`,
			want:   promptCapabilities{image: true},
		},
		{
			name:   "v2 draft advertises both",
			result: `{"agentCapabilities":{"prompt":{"image":{},"audio":{},"embeddedContext":{}}}}`,
			want:   both,
		},
		{
			name:   "either shape counts",
			result: `{"agentCapabilities":{"promptCapabilities":{"image":true},"prompt":{"embeddedContext":{}}}}`,
			want:   both,
		},
		{name: "empty capabilities", result: `{"protocolVersion":1,"agentCapabilities":{}}`},
		{name: "no capabilities", result: `{"protocolVersion":1}`},
		{name: "capabilities of another shape", result: `{"agentCapabilities":"all"}`},
		{
			name:   "flags of another type",
			result: `{"agentCapabilities":{"promptCapabilities":{"image":"true","embeddedContext":1},"prompt":{"image":true}}}`,
		},
		{name: "null result", result: `null`},
		{name: "not json", result: `not json`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := parsePromptCapabilities(json.RawMessage(tt.result)); got != tt.want {
				t.Fatalf("parsePromptCapabilities = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestPermissionLabelKeepsOnlyPlainWords(t *testing.T) {
	tests := []struct {
		name        string
		params      string
		wantKind    string
		wantWords   string
		wantOptions string
	}{
		{"fetch with arguments", `{"toolCall":{"kind":"fetch","title":"read_url_content https://x.test/?t=1"}}`, "fetch", "read_url_content_-", ""},
		{"client tool", `{"toolCall":{"kind":"other","title":"Run mcp_client_Bash now please extra"},"options":[{"optionId":"a","kind":"allow_once"},{"optionId":"b","kind":"reject_once"}]}`, "other", "Run_mcp_client_Bash_now_please", "allow_once,reject_once"},
		{"kind that is not a plain word", `{"toolCall":{"kind":"fetch;x","title":"Read"}}`, "-", "Read", ""},
		{"token as a word", `{"toolCall":{"kind":"fetch","title":"ghp_abcdefghijklmnopqrstuvwxyz0123456789"}}`, "fetch", "-", ""},
		{"no tool call", `{"sessionId":"s"}`, "-", "", ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var request permissionRequest
			if err := json.Unmarshal([]byte(tt.params), &request); err != nil {
				t.Fatal(err)
			}

			kind, words, options := request.label()
			if kind != tt.wantKind || words != tt.wantWords || options != tt.wantOptions {
				t.Fatalf("kind %q words %q options %q, want %q %q %q", kind, words, options, tt.wantKind, tt.wantWords, tt.wantOptions)
			}
		})
	}
}

func TestPermissionRequestNamesClientTools(t *testing.T) {
	request := permissionRequest{}
	request.ToolCall.Title = "Run mcp_client_get_time"

	for tool, want := range map[string]bool{"get_time": true, "time": false, "get": false, "Bash": false} {
		if got := request.names([]string{tool}); got != want {
			t.Fatalf("names(%q) = %t, want %t", tool, got, want)
		}
	}

	request.ToolCall.Title = "Run command ls"
	if request.names([]string{"get_time", "read_file"}) {
		t.Fatal("a title that names no declared tool must not match")
	}
}
