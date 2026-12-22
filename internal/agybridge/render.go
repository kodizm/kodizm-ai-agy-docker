package agybridge

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// toolHint keeps the model on the client's tools: agy's built-in tools are
// denied, so a call to one of them only wastes a step.
const toolHint = "Only call tools whose names start with mcp_client_. Never use built-in tools such as " +
	"run_command, view_file, write_to_file or list_dir: the client performs every action itself."

// messagesRequest is the part of an Anthropic Messages request the bridge reads.
type messagesRequest struct {
	Model    string          `json:"model"`
	Stream   bool            `json:"stream"`
	System   json.RawMessage `json:"system"`
	Messages []message       `json:"messages"`
	Tools    []toolDef       `json:"tools"`
	// OutputConfig and Thinking stay raw: a field of an unexpected shape is no
	// effort, and must not make the whole request a 400.
	OutputConfig json.RawMessage `json:"output_config"`
	Thinking     json.RawMessage `json:"thinking"`
	// ToolChoice stays raw too: only a choice that names one tool is enforced
	// (forcedToolName), any other is logged. MaxTokens is read for the request
	// log only.
	ToolChoice json.RawMessage `json:"tool_choice"`
	MaxTokens  json.RawMessage `json:"max_tokens"`
}

// toolChoiceType is the type of the request's tool_choice, "-" when it has none.
func toolChoiceType(req *messagesRequest) string {
	var choice struct {
		Type string `json:"type"`
	}

	if json.Unmarshal(req.ToolChoice, &choice) != nil {
		return "-"
	}

	// A client string, so it is cut before it reaches the log.
	return cmp.Or(choice.Type[:min(len(choice.Type), toolChoiceLogBytes)], "-")
}

// forcedToolName is the tool the request's tool_choice names, "" when it names
// none or one that is not among tools: refusing every call for a tool agy
// cannot see would leave the model nothing to do.
func forcedToolName(req *messagesRequest, tools []mcpTool) string {
	var choice struct {
		Type string `json:"type"`
		Name string `json:"name"`
	}

	if json.Unmarshal(req.ToolChoice, &choice) != nil || choice.Type != "tool" {
		return ""
	}

	// The bridge's own read_more is among tools, but the client never sees it.
	if !slices.ContainsFunc(tools, func(tool mcpTool) bool {
		return tool.Name == choice.Name && tool.Description != readMoreDescription
	}) {
		return ""
	}

	return choice.Name
}

// toolChoiceLogBytes bounds the tool_choice type written to the request log.
const toolChoiceLogBytes = 32

// maxTokens is the request's max_tokens, 0 when it names none.
func maxTokens(req *messagesRequest) int {
	var n float64

	if json.Unmarshal(req.MaxTokens, &n) != nil {
		return 0
	}

	return int(n)
}

// agy's thinking levels; a model id agy takes is "<base>-<level>". Only the
// Gemini 4 models that publish an Extra High variant take levelXHigh.
const (
	levelLow    = "low"
	levelMedium = "medium"
	levelHigh   = "high"
	levelXHigh  = "xhigh"
)

// levelOrder ranks the levels, lightest first.
var levelOrder = []string{levelLow, levelMedium, levelHigh, levelXHigh}

// requestLevel picks agy's thinking level: an effort wins over a thinking
// budget, and agy's own default, medium, covers adaptive or absent thinking.
// The level is the one asked for; a model that lacks it runs at its nearest
// lighter one (baseModel.agyID).
func requestLevel(req *messagesRequest) string {
	var config struct {
		Effort string `json:"effort"`
	}

	if json.Unmarshal(req.OutputConfig, &config) == nil {
		switch config.Effort {
		case "low":
			return levelLow
		case "medium":
			return levelMedium
		case "high":
			return levelHigh
		case "xhigh", "max":
			return levelXHigh
		}
	}

	// The budget is a float so that a huge or fractional number still decodes.
	var thinking struct {
		Type         string  `json:"type"`
		BudgetTokens float64 `json:"budget_tokens"`
	}

	if json.Unmarshal(req.Thinking, &thinking) != nil {
		return levelMedium
	}

	switch thinking.Type {
	case "disabled":
		return levelLow
	case "enabled":
		// A heuristic: Google's own table maps the Gemini 2.5 budgets 1,024,
		// 8,192 and 24,576 to low, medium and high.
		switch {
		case thinking.BudgetTokens <= 1024:
			return levelLow
		case thinking.BudgetTokens <= 8192:
			return levelMedium
		default:
			return levelHigh
		}
	}

	return levelMedium
}

// imageBytes is the base64 an image block carries, in the messages and inside
// tool results. It is not text agy reads, so a quarter of its bytes says
// nothing about the context. A message that does not decode was refused by the
// render.
func imageBytes(messages []message) int {
	total := 0

	for _, m := range messages {
		if _, blocks, err := decodeContent(m.Content); err == nil {
			total += blocksImageBytes(blocks)
		}
	}

	return total
}

func blocksImageBytes(blocks []contentBlock) int {
	total := 0

	for _, b := range blocks {
		switch b.Type {
		case "image", "document":
			var source struct {
				Type string `json:"type"`
				Data string `json:"data"`
			}

			// A text-source document is text agy reads; only base64 is payload.
			if json.Unmarshal(b.Source, &source) == nil && (b.Type == "image" || source.Type == "base64") {
				total += len(source.Data)
			}
		case "tool_result":
			if _, inner, err := decodeContent(b.Content); err == nil {
				total += blocksImageBytes(inner)
			}
		}
	}

	return total
}

// message holds content that is either a plain string or a block array.
type message struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
	IsError   bool            `json:"is_error"`
	ToolName  string          `json:"tool_name"`
	Source    json.RawMessage `json:"source"`
	// Title stays raw: a document title of an odd shape only loses the name.
	Title json.RawMessage `json:"title"`
}

type toolDef struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
}

// mcpTool is one entry of the stub's tools/list answer.
type mcpTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"inputSchema"`
	Meta        map[string]any  `json:"_meta,omitempty"`
}

// toolResult is a tool call's answer as the bridge hands it to the MCP stub.
type toolResult struct {
	Text    string `json:"text"`
	IsError bool   `json:"is_error"`
}

// deliveredResult is a tool_result the client sent back for a held call.
type deliveredResult struct {
	id     string
	result toolResult
}

// renderPrompt renders the conversation into the one prompt agy takes:
// earlier messages become a history section, the last one follows, and each
// attachment stays where it occurred.
func renderPrompt(messages []message) (prompt, error) {
	return renderCut(messages, nil)
}

// renderCut renders like renderPrompt with plan[i] shortening the content of message i. A nil plan shortens
// nothing; any other plan opens the prompt with the omission note.
func renderCut(messages []message, plan []cuts) (prompt, error) {
	var r promptRenderer

	content := func(i int) (prompt, error) {
		if plan != nil {
			r.cuts = plan[i]
		}

		return r.content(messages[i].Content)
	}

	parts := make([]prompt, 0, 3*len(messages)+3)

	if plan != nil {
		parts = append(parts, textPrompt(omissionNote+"\n\n"))
	}

	switch len(messages) {
	case 0:
		return nil, nil
	case 1:
		only, err := content(0)
		if err != nil {
			return nil, err
		}

		return concat(append(parts, only)), nil
	}

	parts = append(parts, textPrompt("<conversation_history>\n"))

	for i, m := range messages[:len(messages)-1] {
		earlier, err := content(i)
		if err != nil {
			return nil, err
		}

		if i > 0 {
			parts = append(parts, textPrompt("\n\n"))
		}

		parts = append(parts, textPrompt("["+m.Role+"]\n"), earlier)
	}

	last, err := content(len(messages) - 1)
	if err != nil {
		return nil, err
	}

	parts = append(parts, textPrompt("\n</conversation_history>\n\n"), last)

	return concat(parts), nil
}

// systemText joins the text of a system field given as a string or blocks.
func systemText(raw json.RawMessage) (string, error) {
	text, blocks, err := decodeContent(raw)
	if err != nil {
		return "", fmt.Errorf("system: %w", err)
	}

	if blocks == nil {
		return text, nil
	}

	parts := make([]string, 0, len(blocks))

	for _, b := range blocks {
		if b.Type == "text" {
			parts = append(parts, b.Text)
		}
	}

	return strings.Join(parts, "\n\n"), nil
}

// noToolsReminder holds the two phrases of the reminder Claude Code ends its compaction request with
// ("REMINDER: Do NOT call any tools. Respond with plain text only ..."). Either one alone also appears in
// ordinary prompts, so a message needs both.
var noToolsReminder = []string{"Do NOT call any tools", "Respond with plain text only"}

// forbidsTools reports whether the conversation ends in a user message carrying the no-tools reminder. Claude
// Code's compaction forks the conversation with the same tools and asks for a text summary; a model offered the
// tools calls one, the response ends as tool_use, and the compaction fails as an empty summary. Claude Code
// appends system messages after the last user message on every step, so those are skipped.
func forbidsTools(messages []message) bool {
	return lastUserHasAll(messages, noToolsReminder)
}

// The request Claude Code forks a running background agent with, about every half minute, to label its progress:
// the agent's whole history, its tools (denied on the client side) and a prompt of the form "Describe your most
// recent action in 3-5 words using present tense (-ing). ... Do not use tools." The history ends in tool results,
// so the prompt joins that user message as a text block of its own.
const (
	progressLabelStart   = "Describe your most recent action in 3-5 words using present tense (-ing)."
	progressLabelNoTools = "Do not use tools."
)

// asksProgressLabel reports whether the conversation ends in a progress label request: its last text block
// opens a line with the prompt and holds the no-tools sentence. A brief that merely quotes the prompt inside a
// sentence is not one. Answering a real one through agy replays the history into a fresh session, the model
// calls a tool the client has already denied, and the session parks until the cap evicts it.
func asksProgressLabel(messages []message) bool {
	texts := lastUserTexts(messages)
	if len(texts) == 0 {
		return false
	}

	last := texts[len(texts)-1]

	return strings.Contains(last, progressLabelNoTools) &&
		(strings.HasPrefix(last, progressLabelStart) || strings.Contains(last, "\n"+progressLabelStart))
}

// lastUserHasAll reports whether the text of the last user message holds every phrase.
func lastUserHasAll(messages []message, phrases []string) bool {
	text := strings.Join(lastUserTexts(messages), "\n")

	return !slices.ContainsFunc(phrases, func(phrase string) bool { return !strings.Contains(text, phrase) })
}

// lastUserTexts is the text of the last user message, one entry per text block (a plain string is one entry),
// nil when the conversation does not end in a user message. The system messages Claude Code appends after it on
// every step are skipped.
func lastUserTexts(messages []message) []string {
	last := len(messages) - 1
	for last >= 0 && messages[last].Role == "system" {
		last--
	}

	if last < 0 || messages[last].Role != "user" {
		return nil
	}

	text, blocks, err := decodeContent(messages[last].Content)
	if err != nil {
		return nil
	}

	if blocks == nil {
		return []string{text}
	}

	texts := make([]string, 0, len(blocks))

	for _, b := range blocks {
		if b.Type == "text" {
			texts = append(texts, b.Text)
		}
	}

	return texts
}

// maxProgressLabelRunes bounds a progress label: the client shows it in one line beside the agent.
const maxProgressLabelRunes = 48

// progressLabel names the agent's most recent action from the last tool call in its history, in the present
// tense and a few words, which is what the label request asks for. The tool names are Claude Code's.
func progressLabel(messages []message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "assistant" {
			continue
		}

		_, blocks, err := decodeContent(messages[i].Content)
		if err != nil {
			continue
		}

		for j := len(blocks) - 1; j >= 0; j-- {
			if blocks[j].Type == "tool_use" {
				return cutRunes(toolLabel(blocks[j].Name, blocks[j].Input), maxProgressLabelRunes)
			}
		}
	}

	return "Starting work"
}

// toolLabel words one tool call; an input of an unexpected shape only loses the object of the sentence.
func toolLabel(name string, raw json.RawMessage) string {
	var input map[string]any

	_ = json.Unmarshal(raw, &input)

	field := func(keys ...string) string {
		for _, key := range keys {
			if value, ok := input[key].(string); ok && value != "" {
				return value
			}
		}

		return ""
	}

	switch strings.ToLower(name) {
	case "read":
		return "Reading " + baseName(field("file_path", "path"))
	case "edit", "multiedit", "notebookedit":
		return "Editing " + baseName(field("file_path", "notebook_path", "path"))
	case "write":
		return "Writing " + baseName(field("file_path", "path"))
	case "bash":
		command := field("command")

		// A leading "cd <dir> &&" says where, not what.
		if strings.HasPrefix(command, "cd ") {
			if _, rest, found := strings.Cut(command, "&&"); found {
				command = rest
			}
		}

		words := strings.Fields(command)

		return "Running " + cmp.Or(strings.Join(words[:min(len(words), 3)], " "), "a command")
	case "grep":
		return "Searching for " + cmp.Or(field("pattern"), "text")
	case "glob":
		return "Finding " + cmp.Or(field("pattern"), "files")
	case "agent", "task":
		return "Delegating to a subagent"
	default:
		return "Using " + name
	}
}

// baseName is the last element of a path, "files" when there is none.
func baseName(path string) string {
	if i := strings.LastIndexAny(path, `/\`); i >= 0 {
		path = path[i+1:]
	}

	return cmp.Or(path, "files")
}

// cutRunes keeps the first n runes of s.
func cutRunes(s string, n int) string {
	runes := []rune(s)
	if len(runes) <= n {
		return s
	}

	return string(runes[:n])
}

// The bridge's own tool for the parts of a tool result the MCP stub cut: agy cuts any MCP tool result above about
// 10 KB and spills the rest to a file the model has no tool to read. The stub knows the tool is its own by this
// exact description, which a client tool named read_more never carries because clientTools then adds none.
const (
	readMoreName        = "read_more"
	readMoreDescription = "Returns the next part of a tool output that was cut. Call it with the handle the cut " +
		"output names, and again with the same handle until a part ends without a cut notice."
	readMoreSchema = `{"type":"object","properties":{"handle":{"type":"string",` +
		`"description":"The handle the cut output names, such as o1."}},"required":["handle"]}`
)

// alwaysLoadMeta is the tools/list _meta key that makes agy 1.6 expose a tool directly as mcp_client_<name>;
// without it agy hides the tool behind a call_mcp_tool indirection the model misuses.
const alwaysLoadMeta = "antigravity/alwaysLoad"

// clientTools keeps the tools the client runs itself; server tools such as
// web_search carry their own type and are not handed to agy. Every tool is
// always loaded, and a non-empty list gains the bridge's read_more unless the
// client brings a tool of that name.
func clientTools(defs []toolDef) []mcpTool {
	var tools []mcpTool

	meta := map[string]any{
		alwaysLoadMeta: true,
	}

	for _, d := range defs {
		if d.Name == "" || (d.Type != "" && d.Type != "custom") {
			continue
		}

		schema := d.InputSchema
		if isAbsent(schema) {
			schema = json.RawMessage(`{"type":"object"}`)
		}

		tools = append(tools, mcpTool{
			Name:        d.Name,
			Description: d.Description,
			InputSchema: geminiSchema(schema),
			Meta:        meta,
		})
	}

	if len(tools) == 0 || slices.ContainsFunc(tools, func(tool mcpTool) bool { return tool.Name == readMoreName }) {
		return tools
	}

	return append(tools, mcpTool{
		Name:        readMoreName,
		Description: readMoreDescription,
		InputSchema: json.RawMessage(readMoreSchema),
		Meta:        meta,
	})
}

// geminiSchema rewrites a tool schema for Gemini, which agy passes it to as a
// function declaration. Gemini rejects two things other models take, and agy
// then ends the whole turn ("Agent execution terminated"):
//
//   - an enum on any type but string: the enum is removed and its values go
//     into the description, so the model still sees the allowed values;
//   - an array that names no items ("items: missing field"): it gets an empty
//     items schema, which Gemini takes and which allows any element.
//
// A third rewrite is for agy itself, which checks a call's arguments against
// the schema before it hands the call over: an object closed with
// additionalProperties false that names no property can only be empty, so
// agy refuses every key the model sends ("additional properties 'q' not
// allowed") and the client never sees the call. laravel/ai closes every
// nested object it emits, so a free-form map such as a query or a JSON body arrives
// closed; the rewrite drops the closing keyword there.
//
// All three rewrites are valid JSON Schema, so they apply to every model the bridge
// serves, not only to Gemini. The copy agy sees is the only one changed: the
// client keeps its own schema. A schema that needs no rewrite, or that is not
// valid JSON, comes back byte for byte; it is the client's to get right.
func geminiSchema(schema json.RawMessage) json.RawMessage {
	dec := json.NewDecoder(bytes.NewReader(schema))
	dec.UseNumber()

	var root any
	if err := dec.Decode(&root); err != nil || dec.More() {
		return schema
	}

	enums := rewriteEnums(root)
	arrays := fillArrayItems(root)
	objects := openKeylessObjects(root)

	if !enums && !arrays && !objects {
		return schema
	}

	rewritten, err := json.Marshal(root)
	if err != nil {
		return schema
	}

	return rewritten
}

// rewriteEnums walks a decoded schema, rewrites every enum Gemini refuses in
// place and reports whether it changed anything.
func rewriteEnums(node any) bool {
	changed := false

	switch n := node.(type) {
	case map[string]any:
		if values, ok := n["enum"].([]any); ok && !stringEnum(n["type"], values) {
			delete(n, "enum")
			n["description"] = describeAllowed(n["description"], values)
			changed = true
		}

		for _, child := range n {
			changed = rewriteEnums(child) || changed
		}
	case []any:
		for _, child := range n {
			changed = rewriteEnums(child) || changed
		}
	}

	return changed
}

// schemaValues are the keywords whose value is data, not a schema: a constant
// that happens to look like {"type":"array"} is the client's value to keep.
var schemaValues = map[string]bool{
	"const":    true,
	"default":  true,
	"enum":     true,
	"examples": true,
}

// schemaNameMaps are the keywords whose value maps a name to a schema, so a
// key there is a property name even when it reads like a keyword.
var schemaNameMaps = map[string]bool{
	"$defs":             true,
	"definitions":       true,
	"dependencies":      true,
	"dependentSchemas":  true,
	"patternProperties": true,
	"properties":        true,
}

// fillArrayItems walks a decoded schema, gives every array schema that names
// no items an empty items schema in place and reports whether it changed
// anything.
func fillArrayItems(node any) bool {
	return walkSchemas(node, false, func(schema map[string]any) bool {
		if _, ok := schema["items"]; ok || !declaresArray(schema["type"]) {
			return false
		}

		schema["items"] = map[string]any{}

		return true
	})
}

// openKeylessObjects walks a decoded schema, drops additionalProperties false
// in place from every schema that names no property and no property pattern,
// and reports whether it changed anything. A schema that lists its keys stays
// closed: there the keyword is a real fence.
func openKeylessObjects(node any) bool {
	return walkSchemas(node, false, func(schema map[string]any) bool {
		if closed, ok := schema["additionalProperties"].(bool); !ok || closed {
			return false
		}

		if namesKeys(schema["properties"]) || namesKeys(schema["patternProperties"]) {
			return false
		}

		delete(schema, "additionalProperties")

		return true
	})
}

// namesKeys reports whether a properties or patternProperties value names at
// least one key.
func namesKeys(value any) bool {
	keys, ok := value.(map[string]any)

	return ok && len(keys) > 0
}

// walkSchemas calls visit on every schema inside node and reports whether any
// call changed something. names is true while node maps names to schemas: a
// name map (properties) is not a schema itself, and the data keywords
// (schemaValues) are not walked.
func walkSchemas(node any, names bool, visit func(map[string]any) bool) bool {
	changed := false

	switch n := node.(type) {
	case map[string]any:
		if !names {
			changed = visit(n)
		}

		for key, child := range n {
			if !names && schemaValues[key] {
				continue
			}

			changed = walkSchemas(child, !names && schemaNameMaps[key], visit) || changed
		}
	case []any:
		for _, child := range n {
			changed = walkSchemas(child, false, visit) || changed
		}
	}

	return changed
}

// declaresArray reports whether a schema's type is array, alone or in a list
// such as ["array", "null"].
func declaresArray(declared any) bool {
	switch d := declared.(type) {
	case string:
		return d == "array"
	case []any:
		for _, name := range d {
			if text, ok := name.(string); ok && text == "array" {
				return true
			}
		}
	}

	return false
}

// stringEnum reports whether an enum is one Gemini takes: a declared type
// that is string (or absent, or a list such as ["string", "null"]) and values
// that are strings, null allowed.
func stringEnum(declared any, values []any) bool {
	if name, ok := declared.(string); ok && name != "string" {
		return false
	}

	for _, value := range values {
		switch value.(type) {
		case string, nil:
		default:
			return false
		}
	}

	return true
}

// describeAllowed appends an enum's values to a schema description.
func describeAllowed(existing any, values []any) string {
	rendered := make([]string, 0, len(values))

	for _, value := range values {
		switch v := value.(type) {
		case string:
			rendered = append(rendered, strconv.Quote(v))
		case nil:
			rendered = append(rendered, "null")
		default:
			rendered = append(rendered, fmt.Sprint(v))
		}
	}

	allowed := "one of: " + strings.Join(rendered, ", ")

	if text, ok := existing.(string); ok && strings.TrimSpace(text) != "" {
		return strings.TrimSpace(text) + " (" + allowed + ")"
	}

	return "One of: " + strings.Join(rendered, ", ")
}

// toolNames returns the tools' names sorted, duplicates kept.
func toolNames(tools []mcpTool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Name)
	}

	slices.Sort(names)

	return names
}

// toolResults returns the tool_result blocks of the last user message, and
// whether that message carries media beside them (an image, a document) or a
// result carries an attachment agy might take as a block. A held turn can only
// take the results as text, so extra content means the conversation has to be
// replayed instead.
//
// Claude Code puts text beside a tool result (the body of a skill its Skill
// tool loaded, a system reminder, what the user typed while the tool ran) and
// follows it with system messages of its own (a token budget reminder, hook
// context), so the user message is looked for beneath them. That text goes to
// the held turn after the last result, the message's own first, where the
// model would have read it, instead of costing the turn a replay of the whole
// conversation.
func toolResults(messages []message) ([]deliveredResult, bool, error) {
	end := len(messages)

	var notes []string

	for end > 0 && messages[end-1].Role == "system" {
		text, err := contentText(messages[end-1].Content)
		if err != nil {
			return nil, false, err
		}

		if strings.TrimSpace(text) != "" {
			notes = append([]string{text}, notes...)
		}

		end--
	}

	if end == 0 || messages[end-1].Role != "user" {
		return nil, false, nil
	}

	_, blocks, err := decodeContent(messages[end-1].Content)
	if err != nil {
		return nil, false, err
	}

	var (
		results []deliveredResult
		texts   []string
		r       promptRenderer
	)

	extra := false

	for _, b := range blocks {
		if b.Type == "text" {
			if strings.TrimSpace(b.Text) != "" {
				texts = append(texts, b.Text)
			}

			continue
		}

		if b.Type != "tool_result" {
			extra = true

			continue
		}

		result, err := r.result(b)
		if err != nil {
			return nil, false, err
		}

		extra = extra || result.hasMedia()

		results = append(results, deliveredResult{
			id: b.ToolUseID,
			result: toolResult{
				Text:    result.text(),
				IsError: b.IsError,
			},
		})
	}

	if notes = append(texts, notes...); len(results) > 0 && len(notes) > 0 {
		last := &results[len(results)-1].result
		last.Text = strings.TrimRight(last.Text, "\n") + "\n\n" + strings.Join(notes, "\n\n")
	}

	return results, extra, nil
}

// contentText is a message's content as text, every attachment its placeholder.
func contentText(raw json.RawMessage) (string, error) {
	var r promptRenderer

	content, err := r.content(raw)

	return content.text(), err
}

// content renders a message's content, its non-empty blocks one per line.
func (r *promptRenderer) content(raw json.RawMessage) (prompt, error) {
	text, blocks, err := decodeContent(raw)
	if err != nil || blocks == nil {
		return textPrompt(r.cuts[kindText].apply(text)), err
	}

	parts := make([]prompt, 0, len(blocks))

	for _, b := range blocks {
		part, err := r.block(b)
		if err != nil {
			return nil, err
		}

		if len(part) > 0 {
			parts = append(parts, part)
		}
	}

	return joinLines(parts), nil
}

// block renders one block for the prompt; thinking and unknown blocks carry
// nothing agy can use and render empty.
func (r *promptRenderer) block(b contentBlock) (prompt, error) {
	var p prompt

	switch b.Type {
	case "text":
		p.addText(r.cuts[kindText].apply(b.Text))
	case "tool_use":
		p.addText("[tool_use " + b.Name + " " + r.cuts[kindUse].applyJSON(b.Input) + "]")
	case "tool_result":
		result, err := r.result(b)
		if err != nil {
			return nil, err
		}

		p.addText("[tool_result " + b.ToolUseID + "]\n")
		p.add(result)
	case "image":
		p.add(r.image(b.Source))
	case "document":
		p.add(r.document(b))
	}

	return p, nil
}

// result renders a tool_result's content; its attachments follow in place.
func (r *promptRenderer) result(b contentBlock) (prompt, error) {
	text, blocks, err := decodeContent(b.Content)
	if err != nil {
		return nil, fmt.Errorf("tool_result %s: %w", b.ToolUseID, err)
	}

	if blocks == nil {
		return textPrompt(r.cuts[kindResult].apply(text)), nil
	}

	parts := make([]prompt, 0, len(blocks))

	// A ToolSearch result is made of tool_reference blocks only.
	for _, block := range blocks {
		switch block.Type {
		case "text":
			parts = append(parts, textPrompt(r.cuts[kindResult].apply(block.Text)))
		case "tool_reference":
			parts = append(parts, textPrompt("tool_reference: "+block.ToolName))
		case "image":
			parts = append(parts, r.image(block.Source))
		case "document":
			parts = append(parts, r.document(block))
		}
	}

	return joinLines(parts), nil
}

// decodeContent splits string content from block content; blocks is nil for
// string or absent content.
func decodeContent(raw json.RawMessage) (string, []contentBlock, error) {
	if isAbsent(raw) {
		return "", nil, nil
	}

	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return text, nil, nil
	}

	blocks := []contentBlock{}
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", nil, errors.New("content must be a string or an array of blocks")
	}

	return "", blocks, nil
}

// compactJSON renders a tool input on one line; absent input is the empty object.
func compactJSON(raw json.RawMessage) json.RawMessage {
	if isAbsent(raw) {
		return json.RawMessage(`{}`)
	}

	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		return json.RawMessage(`{}`)
	}

	return buf.Bytes()
}

func isAbsent(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)

	return len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null"))
}
