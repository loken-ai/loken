//! Tool / function calling support.
//!
//! The text engine has no native tool-call decode path: it emits raw
//! tokens. This module bridges the OpenAI/Anthropic structured-tool
//! contract onto that raw stream in three steps:
//!
//!   1. **Inject** - turn the request's `tools` array into a system-prompt
//!      block that lists the available functions and shows the model the
//!      exact marker syntax to emit (`build_tool_system_prompt`).
//!   2. **Round-trip** - render prior-turn assistant tool calls and tool
//!      results back into the prompt in the same marker syntax so a
//!      multi-turn agentic loop keeps its history coherent
//!      (`flatten_messages`).
//!   3. **Parse** - scan the generated text for those markers and lift
//!      them back into structured `ToolCall`s (`parse_tool_calls`), with a
//!      streaming variant (`StreamToolScanner`) that streams natural
//!      content until the first tool marker, then buffers the tool region.
//!
//! Marker syntaxes follow the reference implementations (llama.cpp
//! `common/chat.cpp`, vllm `tool_parsers/*`, ollama `template/`): Hermes/
//! Qwen `<tool_call>{json}</tool_call>`, Mistral `[TOOL_CALLS] [..]`,
//! Llama-3 bare JSON (optionally `<|python_tag|>`-prefixed). Unknown
//! families fall back to the Hermes shape, which instruct models follow
//! reliably from the system instruction even when not natively trained on
//! it - the parser, not the model's training, is the correctness lever.

use super::types::{Message, Tool, ToolCall, ToolCallFunction};
use serde_json::Value;

/// Native tool-call marker family for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    /// `<tool_call>{"name":..,"arguments":{..}}</tool_call>` - Qwen,
    /// Hermes-2-Pro, qwen3-coder and every ChatML model. Also the
    /// fallback for unknown families.
    Hermes,
    /// `[TOOL_CALLS] [{"name":..,"arguments":{..}}]` - Mistral, Mixtral,
    /// Devstral.
    Mistral,
    /// Bare JSON `{"name":..,"parameters":{..}}`, optionally prefixed by
    /// `<|python_tag|>` - Llama 3.1 / 3.2.
    Llama3,
    /// `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{..}<|call|>`
    /// - gpt-oss, the harmony format.
    Harmony,
    /// `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` then a
    /// ```json block, closed by `<｜tool▁call▁end｜><｜tool▁calls▁end｜>` - DeepSeek V3 / R1.
    DeepSeek,
    /// A `<｜DSML｜ calls>` block of `<｜DSML｜ invoke name="NAME">` calls, each holding
    /// `<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>` entries -
    /// DeepSeek V4.1. A string parameter is the value as is; any other is the value as JSON.
    DeepSeekDsml,
}

/// Control tokens a tool-call parser reads in the generated text. A vocabulary that makes
/// them control tokens would drop them from a decode that skips those, and the call would
/// reach the client as prose.
pub(crate) const TOOL_MARKERS: [&str; 7] = [
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "[ARGS]",
    "[CALL_ID]",
    "<|python_tag|>",
    "<tool_call>",
    "</tool_call>",
];

impl ToolFormat {
    /// Start markers that, once fully present in the output, indicate the
    /// model has begun a tool call. Used by the streaming scanner to know
    /// when to stop streaming natural content. Ordered longest-first so a
    /// scan can hold back the maximal partial prefix.
    fn start_markers(self) -> &'static [&'static str] {
        match self {
            // ChatML covers two syntaxes. Qwen3-Coder writes a function element, with
            // or without the wrapper around it, and a stream that does not stop at the
            // element sends the call to the user as prose.
            ToolFormat::Hermes => &["<tool_call>", "<function="],
            ToolFormat::Mistral => &["[TOOL_CALLS]"],
            // Llama emits bare JSON; `<|python_tag|>` is the only
            // unambiguous start marker. Bare-JSON detection mid-stream is
            // unreliable, so for Llama we only treat the python tag as a
            // streaming trigger and rely on the end-of-stream parse to
            // catch tag-less JSON.
            ToolFormat::Llama3 => &["<|python_tag|>"],
            ToolFormat::Harmony => &["<|channel|>commentary"],
            ToolFormat::DeepSeek => &[DS_CALLS_BEGIN],
            ToolFormat::DeepSeekDsml => &[DSML_CALLS_OPEN],
        }
    }

    /// End markers that close a call. Empty for the formats whose call ends with its JSON
    /// value.
    fn end_markers(self) -> &'static [&'static str] {
        match self {
            ToolFormat::Hermes => &["</tool_call>", "</function>"],
            ToolFormat::Mistral | ToolFormat::Llama3 => &[],
            ToolFormat::Harmony => &["<|call|>"],
            ToolFormat::DeepSeek => &[DS_CALL_END],
            ToolFormat::DeepSeekDsml => &[DSML_CALLS_CLOSE],
        }
    }

    /// Whether `text` holds a call in this format with its end: a start marker, then an end
    /// marker after it when the format has one.
    fn holds_closed_call(self, text: &str) -> bool {
        let Some(start) = self
            .start_markers()
            .iter()
            .filter_map(|m| text.find(m))
            .min()
        else {
            return false;
        };
        let ends = self.end_markers();
        ends.is_empty() || ends.iter().any(|m| text[start..].contains(m))
    }
}

/// Decide whether tools should be injected for this request: true when a
/// non-empty `tools` array is present AND `tool_choice` is not `none`, in
/// the OpenAI string form (`"none"`) or the Anthropic object form
/// (`{"type":"none"}`).
pub fn should_inject_tools(tools: Option<&Vec<Tool>>, tool_choice: Option<&Value>) -> bool {
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if !has_tools {
        return false;
    }
    let kind = tool_choice.and_then(|v| v.as_str().or_else(|| v.get("type")?.as_str()));
    kind != Some("none")
}

/// The call a `tool_choice` requires, in either dialect: `Some(None)` for any tool
/// (OpenAI `"required"`, Anthropic `{"type":"any"}`), `Some(Some(name))` for one named
/// function (OpenAI `{"type":"function","function":{"name"}}`, Anthropic
/// `{"type":"tool","name"}`), `None` when no call is required.
pub fn forced_call(tool_choice: Option<&Value>) -> Option<Option<String>> {
    let tc = tool_choice?;
    if let Some(s) = tc.as_str() {
        return (s == "required").then_some(None);
    }
    match tc.get("type").and_then(Value::as_str)? {
        "any" | "required" => Some(None),
        "function" => Some(
            tc.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string),
        ),
        "tool" => Some(tc.get("name").and_then(Value::as_str).map(str::to_string)),
        _ => None,
    }
}

/// The tool-call format a model writes: read from its chat template, then from the format
/// markers its vocabulary holds (`vocabulary_markers`) when the template names none. Hermes
/// when neither does, the most widely followed marker shape.
pub fn detect_tool_format(template: Option<&str>, vocabulary: &str) -> ToolFormat {
    template
        .into_iter()
        .chain(std::iter::once(vocabulary))
        .find_map(tool_format_in)
        .unwrap_or(ToolFormat::Hermes)
}

/// The tool-call format whose markers `t` holds, a template or a vocabulary's markers.
fn tool_format_in(t: &str) -> Option<ToolFormat> {
    if t.contains("<|channel|>") {
        return Some(ToolFormat::Harmony);
    }
    if t.contains(DSML_TOKEN) {
        return Some(ToolFormat::DeepSeekDsml);
    }
    if t.contains(DS_CALLS_BEGIN) || t.contains("<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>") {
        return Some(ToolFormat::DeepSeek);
    }
    if t.contains("[TOOL_CALLS]") || t.contains("[AVAILABLE_TOOLS]") {
        return Some(ToolFormat::Mistral);
    }
    if t.contains("<tool_call>") {
        return Some(ToolFormat::Hermes);
    }
    if t.contains("<|python_tag|>") || (t.contains("ipython") && t.contains("<|start_header_id|>"))
    {
        return Some(ToolFormat::Llama3);
    }
    // A ChatML template without an explicit tool marker still emits Hermes-style tool
    // calls when instructed.
    if t.contains("<|im_start|>") {
        return Some(ToolFormat::Hermes);
    }
    None
}

/// Serialize the tools array to the per-line JSON the Hermes/Qwen system
/// block expects: one `{"type":"function","function":{...}}` object per
/// line.
fn tools_as_json_lines(tools: &[Tool]) -> String {
    tools
        .iter()
        .map(|t| serde_json::to_string(t).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Compact JSON array of the tools (Mistral `[AVAILABLE_TOOLS]` shape).
fn tools_as_json_array(tools: &[Tool]) -> String {
    serde_json::to_string(tools).unwrap_or_else(|_| "[]".to_string())
}

/// Derive an extra instruction from OpenAI's `tool_choice`. The engine
/// can't be *forced* to emit a specific call, but a stronger instruction
/// markedly improves compliance:
///   - `"required"` -> must call at least one tool,
///   - `{"type":"function","function":{"name":"X"}}` -> must call `X`,
///   - `"auto"`/`"none"`/absent -> no extra directive (None).
pub fn tool_choice_directive(tool_choice: Option<&Value>) -> Option<String> {
    let tc = tool_choice?;
    // OpenAI string form: "auto" | "none" | "required".
    if let Some(s) = tc.as_str() {
        return match s {
            "required" => Some("You MUST call at least one of the provided tools.".to_string()),
            _ => None,
        };
    }
    // Object form - handle both OpenAI ({"type":"function","function":
    // {"name":"X"}}) and Anthropic ({"type":"any"} / {"type":"tool",
    // "name":"X"}).
    // Specific function by name (OpenAI nests under .function.name,
    // Anthropic puts .name at top level).
    if let Some(name) = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
        .or_else(|| tc.get("name").and_then(|n| n.as_str()))
    {
        return Some(format!("You MUST call the `{name}` function."));
    }
    // Anthropic "any" / OpenAI "required" expressed as a type.
    match tc.get("type").and_then(|t| t.as_str()) {
        Some("any") | Some("required") => {
            Some("You MUST call at least one of the provided tools.".to_string())
        }
        _ => None,
    }
}

/// Build the system-prompt block that advertises the available tools and
/// shows the model the exact marker syntax to emit. `directive` is an
/// optional extra instruction derived from `tool_choice`. Prepended to (or
/// merged into) the system message by `flatten_messages`.
pub fn build_tool_system_prompt(
    format: ToolFormat,
    tools: &[Tool],
    directive: Option<&str>,
) -> String {
    let base = build_tool_system_prompt_base(format, tools);
    match directive {
        Some(d) if !d.is_empty() => format!("{base}\n\n{d}"),
        _ => base,
    }
}

fn build_tool_system_prompt_base(format: ToolFormat, tools: &[Tool]) -> String {
    match format {
        ToolFormat::Hermes => format!(
            "You are a function calling AI model. You are provided with function \
signatures within <tools></tools> XML tags. You may call one or more functions \
to assist with the user query. Don't make assumptions about what values to plug \
into functions.\n\n<tools>\n{tools}\n</tools>\n\nFor each function call, return a \
JSON object with the function name and arguments within <tool_call></tool_call> \
XML tags, one object per call:\n<tool_call>\n{{\"name\": <function-name>, \
\"arguments\": <args-json-object>}}\n</tool_call>",
            tools = tools_as_json_lines(tools)
        ),
        ToolFormat::Mistral => format!(
            "You have access to the following functions. To call a function, emit a \
line beginning with [TOOL_CALLS] followed by a JSON array of objects, each with \
\"name\" and \"arguments\" keys, then stop. Available functions:\n\
[AVAILABLE_TOOLS] {tools} [/AVAILABLE_TOOLS]\n\
Example: [TOOL_CALLS] [{{\"name\": \"fn\", \"arguments\": {{\"x\": 1}}}}]",
            tools = tools_as_json_array(tools)
        ),
        ToolFormat::Llama3 => format!(
            "You have access to the following functions. When you need to call a \
function, respond with a JSON object of the form {{\"name\": <function-name>, \
\"parameters\": <args-json-object>}} and nothing else. You may emit one JSON \
object per function call. Available functions:\n{tools}",
            tools = tools_as_json_lines(tools)
        ),
        ToolFormat::Harmony => format!(
            "# Tools\n\n## functions\n\nnamespace functions {{\n{tools}\n}}\n\nTo call a \
function, write on the commentary channel: <|channel|>commentary \
to=functions.<function-name> <|constrain|>json<|message|><args-json-object><|call|>",
            tools = tools_as_json_lines(tools)
        ),
        ToolFormat::DeepSeek => format!(
            "You have access to the following functions:\n{tools}\n\nTo call one or more \
functions, write exactly: {begin_all}{begin}function{sep}<function-name>\n```json\n\
<args-json-object>\n```{end}{end_all}",
            tools = tools_as_json_lines(tools),
            begin_all = DS_CALLS_BEGIN,
            begin = DS_CALL_BEGIN,
            sep = DS_SEP,
            end = DS_CALL_END,
            end_all = DS_CALLS_END,
        ),
        ToolFormat::DeepSeekDsml => format!(
            "## Tools\n\nYou have access to a set of tools to help answer the user's question. \
You can invoke tools by writing a \"{open}\" block like the following:\n\n\
{open}\n{inv} name=\"$TOOL_NAME\">\n\
{param} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE{param_close}\n\
...\n{inv_close}\n{close}\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types \
(numbers, booleans, arrays, objects), pass the value as JSON and set `string=\"false\"`.\n\n\
### Available Tool Schemas\n\n{tools}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.",
            tools = tools_as_json_lines(tools),
            open = DSML_CALLS_OPEN,
            close = DSML_CALLS_CLOSE,
            inv = DSML_INVOKE_OPEN,
            inv_close = DSML_INVOKE_CLOSE,
            param = DSML_PARAM_OPEN,
            param_close = DSML_PARAM_CLOSE,
        ),
    }
}

/// Render an assistant turn's prior tool calls back into the model's
/// native marker syntax, so replaying conversation history reproduces what
/// the model originally emitted.
fn render_assistant_tool_calls(format: ToolFormat, calls: &[ToolCall]) -> String {
    // V4.1 writes every call of a turn as one block of invokes.
    if format == ToolFormat::DeepSeekDsml {
        let invokes: Vec<String> = calls
            .iter()
            .filter_map(|c| c.function.as_ref())
            .map(|f| {
                let params = dsml_params(f.arguments.as_deref().unwrap_or("{}"));
                format!(
                    "{DSML_INVOKE_OPEN} name=\"{}\">\n{}\n{DSML_INVOKE_CLOSE}",
                    f.name,
                    params.trim_end_matches('\n')
                )
            })
            .collect();
        return format!(
            "{DSML_CALLS_OPEN}\n{}\n{DSML_CALLS_CLOSE}",
            invokes.join("\n")
        );
    }
    let mut out = String::new();
    for call in calls {
        let Some(func) = call.function.as_ref() else {
            continue;
        };
        let name = &func.name;
        let args = func.arguments.as_deref().unwrap_or("{}");
        match format {
            ToolFormat::Hermes => {
                out.push_str(&format!(
                    "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>\n"
                ));
            }
            ToolFormat::Mistral => {
                // One [TOOL_CALLS] line carrying a single-element array;
                // sequential calls produce sequential lines, which the
                // parser re-merges.
                out.push_str(&format!(
                    "[TOOL_CALLS] [{{\"name\": \"{name}\", \"arguments\": {args}}}]\n"
                ));
            }
            ToolFormat::Llama3 => {
                out.push_str(&format!(
                    "{{\"name\": \"{name}\", \"parameters\": {args}}}\n"
                ));
            }
            ToolFormat::Harmony => {
                out.push_str(&format!(
                    "<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}<|call|>\n"
                ));
            }
            ToolFormat::DeepSeek => {
                out.push_str(&format!(
                    "{DS_CALLS_BEGIN}{DS_CALL_BEGIN}function{DS_SEP}{name}\n```json\n{args}\n```{DS_CALL_END}{DS_CALLS_END}\n"
                ));
            }
            ToolFormat::DeepSeekDsml => unreachable!("a DSML turn's calls are one block, above"),
        }
    }
    out
}

/// A JSON object's entries in the order they were written.
struct OrderedObject(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for OrderedObject {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> serde::de::Visitor<'de> for Entries {
            type Value = OrderedObject;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut a: A,
            ) -> Result<OrderedObject, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = a.next_entry::<String, Value>()? {
                    entries.push(entry);
                }
                Ok(OrderedObject(entries))
            }
        }
        d.deserialize_map(Entries)
    }
}

/// One argument object rendered as DSML parameter entries, in the order the call wrote them: a
/// JSON string goes back as it is with `string="true"`; any other value goes back as JSON with
/// `string="false"`, which is how the parser tells the two apart.
fn dsml_params(args_json: &str) -> String {
    let Ok(OrderedObject(map)) = serde_json::from_str::<OrderedObject>(args_json) else {
        return String::new();
    };
    let mut out = String::new();
    for (k, v) in &map {
        let (is_str, val) = match v {
            Value::String(s) => ("true", s.clone()),
            other => ("false", other.to_string()),
        };
        out.push_str(&format!(
            "{DSML_PARAM_OPEN} name=\"{k}\" string=\"{is_str}\">{val}{DSML_PARAM_CLOSE}\n"
        ));
    }
    out
}

/// Render a tool-result message (role `tool`/`function`) into the native
/// observation syntax.
fn render_tool_result(format: ToolFormat, content: &str) -> String {
    match format {
        ToolFormat::Hermes => format!("<tool_response>\n{content}\n</tool_response>"),
        ToolFormat::Mistral => format!("[TOOL_RESULTS] {content} [/TOOL_RESULTS]"),
        ToolFormat::Llama3 => content.to_string(),
        ToolFormat::Harmony => {
            format!(
                "<|start|>functions to=assistant<|channel|>commentary<|message|>{content}<|end|>"
            )
        }
        ToolFormat::DeepSeek => format!("<｜tool▁output▁begin｜>{content}<｜tool▁output▁end｜>"),
        // V4.1 has no standalone tool role: a result is a tool_result block inside the user turn.
        ToolFormat::DeepSeekDsml => format!("<tool_result>{content}</tool_result>"),
    }
}

/// Rewrite the message list so the existing `format_chat_prompt` family
/// formatters can render a tool-augmented conversation without any change:
///   - the tool definitions are injected into the system message (merged
///     if one exists, otherwise prepended),
///   - assistant turns carrying `tool_calls` get those calls appended to
///     their textual content in native marker syntax,
///   - `tool`/`function` result turns get their content wrapped in the
///     native observation syntax.
pub fn flatten_messages(
    messages: &[Message],
    format: ToolFormat,
    tools: &[Tool],
    directive: Option<&str>,
) -> Vec<Message> {
    let tool_block = build_tool_system_prompt(format, tools, directive);
    let mut out: Vec<Message> = Vec::with_capacity(messages.len() + 1);
    let mut injected = false;

    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                // Merge the tool block into the first system message so the
                // model sees a single coherent system turn.
                let merged = if injected {
                    msg.content.clone()
                } else {
                    injected = true;
                    if msg.content.is_empty() {
                        tool_block.clone()
                    } else {
                        format!("{}\n\n{}", msg.content, tool_block)
                    }
                };
                out.push(Message::new("system".to_string(), merged));
            }
            "assistant" => {
                let mut content = msg.content.clone();
                if let Some(calls) = msg.tool_calls.as_ref() {
                    if !calls.is_empty() {
                        if format == ToolFormat::DeepSeekDsml {
                            content.push_str("\n\n");
                        } else if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&render_assistant_tool_calls(format, calls));
                    }
                }
                out.push(Message::new("assistant".to_string(), content));
            }
            // V4.1 has no tool role: results, and the user text that follows them, are the
            // parts of one user turn.
            "tool" | "function" | "user" if format == ToolFormat::DeepSeekDsml => {
                let part = if msg.role == "user" {
                    msg.content.clone()
                } else {
                    render_tool_result(format, &msg.content)
                };
                match out.last_mut() {
                    Some(last) if last.role == "user" => {
                        last.content.push_str("\n\n");
                        last.content.push_str(&part);
                    }
                    _ => out.push(Message::new("user".to_string(), part)),
                }
            }
            "tool" | "function" => {
                let rendered = render_tool_result(format, &msg.content);
                // ChatML carries arbitrary role names; keep `tool` so the
                // model sees an observation turn. The [INST] fallback
                // tags it `(tool)` which is still legible.
                out.push(Message::new("tool".to_string(), rendered));
            }
            _ => out.push(msg.clone()),
        }
    }

    if !injected {
        // No system message existed - prepend one carrying the tool block.
        out.insert(0, Message::new("system".to_string(), tool_block));
    }
    out
}

/// Result of parsing a completed generation for tool calls.
pub struct ToolParseResult {
    /// Natural-language content with tool-call markers stripped out.
    pub content: String,
    /// Structured tool calls lifted from the output.
    pub calls: Vec<ToolCall>,
}

/// Fresh OpenAI-style tool-call id (`call_<hex>`).
fn new_call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

/// Build a `ToolCall` from a parsed name + arguments value. `arguments`
/// is serialized to a JSON string per the OpenAI contract (the function
/// arguments field is a string, not an object).
fn make_call(name: &str, arguments: &Value) -> ToolCall {
    let args_str = if arguments.is_null() {
        "{}".to_string()
    } else if let Some(s) = arguments.as_str() {
        // Already a JSON string - keep verbatim.
        s.to_string()
    } else {
        serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_string())
    };
    ToolCall {
        id: new_call_id(),
        r#type: "function".to_string(),
        function: Some(ToolCallFunction {
            name: name.to_string(),
            arguments: Some(args_str),
        }),
    }
}

/// Lift a single `{"name":..,"arguments"/"parameters":..}` object into a
/// `ToolCall`, accepting either argument key, and `"tool"` for the name.
///
/// The same object nested under a `"function"` key is read the same way.
fn call_from_object(obj: &Value) -> Option<ToolCall> {
    if let Some(inner) = nested_call_object(obj) {
        return call_from_object(inner);
    }
    let name = call_name(obj)?;
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .cloned()
        .unwrap_or_else(|| flat_arguments(obj));
    Some(make_call(name, &args))
}

/// The keys an object may name its call by, in the order they are read.
const NAME_KEYS: [&str; 3] = ["name", "tool", "function"];

/// The name of the call an object writes: a string under `"name"`, `"tool"` or `"function"`.
fn call_name(obj: &Value) -> Option<&str> {
    NAME_KEYS
        .iter()
        .find_map(|k| obj.get(*k).and_then(|v| v.as_str()))
}

/// The arguments of a call written without an arguments object: its other keys.
///
/// `Null` when there are none.
fn flat_arguments(obj: &Value) -> Value {
    let Some(map) = obj.as_object() else {
        return Value::Null;
    };
    let rest: serde_json::Map<String, Value> = map
        .iter()
        .filter(|(k, _)| {
            !NAME_KEYS.contains(&k.as_str()) && k.as_str() != "type" && k.as_str() != "id"
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if rest.is_empty() {
        Value::Null
    } else {
        Value::Object(rest)
    }
}

/// The call object an object holds under `"function"` when it names no call itself.
fn nested_call_object(obj: &Value) -> Option<&Value> {
    if call_name(obj).is_some() {
        return None;
    }
    obj.get("function").filter(|f| f.is_object())
}

/// Whether a JSON value names a call: a string `"name"`, at its top or under `"function"`.
fn names_a_call(v: &Value) -> bool {
    let v = nested_call_object(v).unwrap_or(v);
    v.get("name").and_then(|n| n.as_str()).is_some()
}

/// The complete calls a model wrote inside its reasoning, in its own tool format, with the
/// reasoning left without them as the content.
///
/// `None` when the reasoning holds no call with its end marker, or none that parses.
pub fn calls_in_reasoning(format: ToolFormat, reasoning: &str) -> Option<ToolParseResult> {
    if !format.holds_closed_call(reasoning) {
        return None;
    }
    let parsed = parse_tool_calls_native(format, reasoning);
    (!parsed.calls.is_empty()).then_some(parsed)
}

/// The calls of a finished reply already split into its reasoning and its answer.
///
/// The calls come from the answer.
/// When the answer holds none, the complete calls of the reasoning are lifted out of it, and
/// the reasoning returned is what remains, `None` when nothing does.
/// The content is the answer with its calls taken out.
pub fn parse_reply_tool_calls(
    format: ToolFormat,
    reasoning: Option<String>,
    answer: &str,
) -> (Option<String>, ToolParseResult) {
    let parsed = parse_tool_calls(format, answer);
    if !parsed.calls.is_empty() {
        return (reasoning, parsed);
    }
    let Some(lifted) = reasoning
        .as_deref()
        .and_then(|r| calls_in_reasoning(format, r))
    else {
        return (reasoning, parsed);
    };
    let left = lifted.content.trim().to_string();
    (
        (!left.is_empty()).then_some(left),
        ToolParseResult {
            content: parsed.content,
            calls: lifted.calls,
        },
    )
}

/// Parse a completed generation for tool calls in the given family.
/// Returns the residual natural-language content and any calls found.
/// A JSON schema for one call object, `{"name", "arguments"}`, to constrain a
/// generation to a call when the client requires one (`tool_choice` required, any, or a
/// named function). The bare object is what every format's parser falls back to.
pub fn forced_call_schema(tools: &[Tool], only: Option<&str>) -> Value {
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.function.as_ref().map(|f| f.name.as_str()))
        .filter(|n| only.is_none_or(|o| o == *n))
        .collect();
    serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": names},
            "arguments": {"type": "object"}
        },
        "required": ["name", "arguments"],
        "additionalProperties": false
    })
}

/// The generic `<tool_calls>{json}</tool_calls>` block an agent can instruct a model to emit in
/// its own tool syntax, whatever family loken detected. It matches no family marker, so without
/// this it leaks into the answer as text - which is exactly what a client that carries its own
/// tool prompt (Cline, e.g.) produced. Runs only after the native parse found nothing, so a
/// model speaking its detected family is never overridden. The inner text is one call object,
/// an array of them, or several objects in a row.
fn parse_generic_tool_calls_block(raw: &str) -> ToolParseResult {
    const OPEN: &str = "<tool_calls>";
    const CLOSE: &str = "</tool_calls>";
    if !raw.contains(OPEN) {
        return ToolParseResult {
            content: raw.to_string(),
            calls: Vec::new(),
        };
    }
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = raw;
    while let Some(open_idx) = rest.find(OPEN) {
        content.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + OPEN.len()..];
        let (inner, consumed) = match after_open.find(CLOSE) {
            Some(close_idx) => (
                &after_open[..close_idx],
                open_idx + OPEN.len() + close_idx + CLOSE.len(),
            ),
            // No closing tag - the stream ended inside the block; take the remainder.
            None => (after_open, rest.len()),
        };
        match serde_json::from_str::<Value>(inner.trim()) {
            Ok(Value::Array(items)) => calls.extend(items.iter().filter_map(call_from_object)),
            Ok(obj @ Value::Object(_)) => {
                if let Some(call) = call_from_object(&obj) {
                    calls.push(call);
                }
            }
            // Several objects one after another, which is how more than one call renders in a
            // single block; a whole-value parse fails on that, so scan for the bare objects.
            _ => calls.extend(scan_bare_json_calls(inner).calls),
        }
        if consumed >= rest.len() {
            rest = "";
            break;
        }
        rest = &rest[consumed..];
    }
    content.push_str(rest);
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

pub fn parse_tool_calls(format: ToolFormat, raw: &str) -> ToolParseResult {
    let parsed = parse_tool_calls_native(format, raw);
    if !parsed.calls.is_empty() {
        // A call that reached the client with nothing in its arguments is a parse the text may
        // not deserve: the text is kept at debug level for whoever has to tell which.
        if parsed.calls.iter().any(|c| {
            c.function
                .as_ref()
                .is_some_and(|f| f.arguments.as_deref().is_none_or(|a| a == "{}"))
        }) {
            tracing::debug!("a tool call with no arguments, read from: {raw:?}");
        }
        return parsed;
    }
    // The generic wrapper a client's own tool prompt can induce, caught before it leaks as text.
    let generic = parse_generic_tool_calls_block(raw);
    if !generic.calls.is_empty() {
        return generic;
    }
    if raw.trim_start().starts_with('{') {
        // A constrained generation answers with the bare call object, whatever
        // the model's own syntax.
        let bare = scan_bare_json_calls(raw);
        if !bare.calls.is_empty() {
            return bare;
        }
    }
    parsed
}

fn parse_tool_calls_native(format: ToolFormat, raw: &str) -> ToolParseResult {
    match format {
        ToolFormat::Hermes => parse_hermes(raw),
        ToolFormat::Mistral => parse_mistral(raw),
        ToolFormat::Llama3 => parse_llama3(raw),
        ToolFormat::Harmony => parse_harmony(raw),
        ToolFormat::DeepSeek => parse_deepseek(raw),
        ToolFormat::DeepSeekDsml => parse_deepseek_dsml(raw),
    }
}

/// The DeepSeek V4.1 tool-call markup, whose tag names carry a leading space.
const DSML_TOKEN: &str = "｜DSML｜";
const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const DSML_INVOKE_OPEN: &str = "<｜DSML｜ invoke";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const DSML_PARAM_OPEN: &str = "<｜DSML｜ parameter";
const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

/// The arguments of a call as JSON, whether the model wrote them bare or fenced.
fn call_arguments(fragment: &str) -> Value {
    let t = fragment.trim();
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return v;
    }
    first_json_object(t)
        .and_then(|span| serde_json::from_str::<Value>(span).ok())
        .unwrap_or(Value::Object(Default::default()))
}

/// gpt-oss: every `to=functions.NAME` header opens a call whose arguments follow
/// `<|message|>` up to `<|call|>`; the channel header itself is not content.
fn parse_harmony(raw: &str) -> ToolParseResult {
    const TO: &str = "to=functions.";
    const MSG: &str = "<|message|>";
    const CALL: &str = "<|call|>";
    if !raw.contains(TO) {
        return scan_bare_json_calls(raw);
    }
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = raw;
    while let Some(i) = rest.find(TO) {
        let head = rest[..i].rfind("<|channel|>").unwrap_or(i);
        content.push_str(&rest[..head]);
        let after = &rest[i + TO.len()..];
        let name_end = after
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(after.len());
        let name = &after[..name_end];
        let Some(m) = after.find(MSG) else {
            rest = "";
            break;
        };
        let body = &after[m + MSG.len()..];
        let (json, consumed) = match body.find(CALL) {
            Some(c) => (&body[..c], m + MSG.len() + c + CALL.len()),
            None => (body, after.len()),
        };
        calls.push(make_call(name, &call_arguments(json)));
        rest = &after[consumed.min(after.len())..];
    }
    content.push_str(rest);
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// DeepSeek: the calls sit between the begin/end markers, each naming its function
/// after the separator and carrying its arguments in a fenced JSON block.
fn parse_deepseek(raw: &str) -> ToolParseResult {
    if !raw.contains(DS_CALL_BEGIN) {
        return scan_bare_json_calls(raw);
    }
    let start = raw
        .find(DS_CALLS_BEGIN)
        .or_else(|| raw.find(DS_CALL_BEGIN))
        .unwrap_or(0);
    let mut content = raw[..start].to_string();
    let after_all = raw
        .find(DS_CALLS_END)
        .map(|e| &raw[e + DS_CALLS_END.len()..])
        .unwrap_or("");
    content.push_str(after_all);
    let mut calls = Vec::new();
    let mut rest = &raw[start..];
    while let Some(b) = rest.find(DS_CALL_BEGIN) {
        let seg = &rest[b + DS_CALL_BEGIN.len()..];
        let (seg, next) = match seg.find(DS_CALL_END) {
            Some(e) => (&seg[..e], b + DS_CALL_BEGIN.len() + e + DS_CALL_END.len()),
            None => (seg, rest.len()),
        };
        if let Some(sep) = seg.find(DS_SEP) {
            let named = &seg[sep + DS_SEP.len()..];
            let name_end = named.find('\n').unwrap_or(named.len());
            let name = named[..name_end].trim();
            let args = named[name_end..]
                .trim()
                .trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```");
            if !name.is_empty() {
                calls.push(make_call(name, &call_arguments(args)));
            }
        }
        rest = &rest[next.min(rest.len())..];
    }
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// The value of `key="..."` in the header of a DSML tag, searched only up to the tag's `>` so
/// a value that itself carries `name="..."` is never mistaken for the tag's own attribute.
fn dsml_attr(header: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let i = header.find(&pat)? + pat.len();
    let j = header[i..].find('"')?;
    Some(header[i..i + j].to_string())
}

/// Parse a DeepSeek V4.1 `<｜DSML｜ calls>` block: each `<｜DSML｜ invoke name="NAME">` becomes a
/// call whose arguments are its `<｜DSML｜ parameter>` entries - a `string="true"` value taken as
/// a string, any other parsed as JSON. Text before the block and after its close is the content.
fn parse_deepseek_dsml(raw: &str) -> ToolParseResult {
    let Some(open) = raw.find(DSML_CALLS_OPEN) else {
        return ToolParseResult {
            content: raw.trim().to_string(),
            calls: Vec::new(),
        };
    };
    let mut content = raw[..open].to_string();
    let body_start = open + DSML_CALLS_OPEN.len();
    let (body, after) = match raw[body_start..].find(DSML_CALLS_CLOSE) {
        Some(e) => (
            &raw[body_start..body_start + e],
            &raw[body_start + e + DSML_CALLS_CLOSE.len()..],
        ),
        None => (&raw[body_start..], ""),
    };
    content.push_str(after);

    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(inv) = rest.find(DSML_INVOKE_OPEN) {
        let after_inv = &rest[inv + DSML_INVOKE_OPEN.len()..];
        let head_end = after_inv.find('>').unwrap_or(after_inv.len());
        let name = dsml_attr(&after_inv[..head_end], "name").unwrap_or_default();
        let (inv_body, next) = match after_inv.find(DSML_INVOKE_CLOSE) {
            Some(e) => (
                &after_inv[..e],
                inv + DSML_INVOKE_OPEN.len() + e + DSML_INVOKE_CLOSE.len(),
            ),
            None => (after_inv, rest.len()),
        };

        let mut args = serde_json::Map::new();
        let mut prest = inv_body;
        while let Some(po) = prest.find(DSML_PARAM_OPEN) {
            let after_po = &prest[po + DSML_PARAM_OPEN.len()..];
            let Some(gt) = after_po.find('>') else { break };
            let header = &after_po[..gt];
            let pname = dsml_attr(header, "name").unwrap_or_default();
            let is_string = dsml_attr(header, "string")
                .map(|s| s == "true")
                .unwrap_or(true);
            let val_start = gt + 1;
            let (value, pnext) = match after_po[val_start..].find(DSML_PARAM_CLOSE) {
                Some(e) => (
                    &after_po[val_start..val_start + e],
                    po + DSML_PARAM_OPEN.len() + val_start + e + DSML_PARAM_CLOSE.len(),
                ),
                None => (&after_po[val_start..], prest.len()),
            };
            if !pname.is_empty() {
                let v = if is_string {
                    Value::String(value.to_string())
                } else {
                    serde_json::from_str(value.trim())
                        .unwrap_or_else(|_| Value::String(value.to_string()))
                };
                args.insert(pname, v);
            }
            prest = &prest[pnext.min(prest.len())..];
        }
        if !name.is_empty() {
            calls.push(make_call(&name, &Value::Object(args)));
        }
        rest = &rest[next.min(rest.len())..];
    }
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// Hermes: extract every `<tool_call> ... </tool_call>` block (tolerating a
/// missing final `</tool_call>` when the model hit EOS mid-tag) and parse
/// the inner JSON object. If the model emitted the call as bare JSON
/// without the tags (common - instruct models often ignore the marker
/// instruction and just print `{"name":..,"arguments":..}`), fall back to
/// a bare-JSON scan.
fn parse_hermes(raw: &str) -> ToolParseResult {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    if !raw.contains(OPEN) {
        // Qwen3-Coder drops the wrapper about as often as it writes it, and the function
        // element on its own is just as unambiguous.
        let bare = parse_bare_xml_calls(raw);
        if !bare.calls.is_empty() {
            return bare;
        }
        return scan_bare_json_calls(raw);
    }
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = raw;
    while let Some(open_idx) = rest.find(OPEN) {
        content.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + OPEN.len()..];
        let (inner, consumed) = match after_open.find(CLOSE) {
            Some(close_idx) => (
                &after_open[..close_idx],
                open_idx + OPEN.len() + close_idx + CLOSE.len(),
            ),
            // No closing tag: take the remainder.
            None => (after_open, raw.len()),
        };
        // granite writes every call of a turn as one JSON array inside a single pair of
        // tags. That is valid JSON that is not an object, and the single-object path
        // returned nothing for it: a call the model had made correctly was dropped on
        // its shape, and the user saw the tags as text.
        match serde_json::from_str::<Value>(inner.trim()) {
            Ok(Value::Array(items)) => calls.extend(items.iter().filter_map(call_from_object)),
            _ => {
                if let Some(call) = parse_json_call_object(inner) {
                    calls.push(call);
                }
            }
        }
        if consumed >= rest.len() {
            rest = "";
            break;
        }
        rest = &rest[consumed..];
    }
    content.push_str(rest);
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// Parse a fragment that should hold one `{"name":..,"arguments":..}`
/// object, tolerating leading/trailing whitespace or stray text by
/// scanning for the first balanced JSON object.
fn parse_json_call_object(fragment: &str) -> Option<ToolCall> {
    let trimmed = fragment.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return call_from_object(&v);
    }
    // Qwen3-Coder puts XML inside the same tags, and its own template tells it to. The
    // family is ChatML either way, so the two syntaxes are told apart here rather than by
    // a separate format: one has a JSON object in it, the other has a function element.
    if let Some(call) = parse_xml_call(trimmed) {
        return Some(call);
    }
    // Fall back to extracting the first balanced {...} span.
    let span = first_json_object(trimmed)?;
    let v: Value = serde_json::from_str(span).ok()?;
    call_from_object(&v)
}

/// Function elements written without the `<tool_call>` wrapper around them.
fn parse_bare_xml_calls(raw: &str) -> ToolParseResult {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = raw;
    while let Some(i) = rest.find(FN_OPEN) {
        content.push_str(&rest[..i]);
        let after = &rest[i..];
        let (element, consumed) = match after.find(FN_CLOSE) {
            Some(j) => (&after[..j + FN_CLOSE.len()], i + j + FN_CLOSE.len()),
            None => (after, raw.len()),
        };
        match parse_xml_call(element) {
            Some(call) => calls.push(call),
            // Not a call after all: leave the text where it was.
            None => content.push_str(element),
        }
        if consumed >= rest.len() {
            rest = "";
            break;
        }
        rest = &rest[consumed..];
    }
    content.push_str(rest);
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// One `<function=NAME><parameter=KEY>value</parameter></function>` element.
///
/// Values arrive as text on their own lines. A value that reads as JSON is taken as JSON,
/// because that is how the template writes an object or a list back into the prompt;
/// anything else stays a string. Without the tool's schema to consult there is no better
/// rule, and a path or a pattern never reads as JSON.
fn parse_xml_call(fragment: &str) -> Option<ToolCall> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const P_OPEN: &str = "<parameter=";
    const P_CLOSE: &str = "</parameter>";

    let start = fragment.find(FN_OPEN)? + FN_OPEN.len();
    let rest = &fragment[start..];
    // A model that mixes the two syntaxes writes the JSON call where the name goes. The first
    // `>` is then inside the object or past it, so the object is read as such.
    if let Some(object) =
        first_json_object(rest.trim_start()).filter(|_| rest.trim_start().starts_with('{'))
    {
        if let Some(call) = serde_json::from_str::<Value>(object)
            .ok()
            .and_then(|v| call_from_object(&v))
        {
            return Some(call);
        }
    }
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let body = &rest[name_end + 1..];
    let body = match body.find(FN_CLOSE) {
        Some(i) => &body[..i],
        None => body,
    };

    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(i) = rest.find(P_OPEN) {
        let after = &rest[i + P_OPEN.len()..];
        let Some(key_end) = after.find('>') else {
            break;
        };
        let key = after[..key_end].trim().to_string();
        let value_area = &after[key_end + 1..];
        let (value, consumed) = match (value_area.find(P_CLOSE), closed_by_key(value_area, &key)) {
            // A one-line value the model closed with its key's own tag ends there.
            (p, Some((k, len))) if p.is_none_or(|p| k < p) => {
                (&value_area[..k], key_end + 1 + k + len)
            }
            (Some(j), _) => (&value_area[..j], key_end + 1 + j + P_CLOSE.len()),
            (None, _) => (value_area, after.len()),
        };
        if !key.is_empty() {
            args.insert(key, json_or_string(&unframe(value)));
        }
        let step = i + P_OPEN.len() + consumed;
        if step >= rest.len() {
            break;
        }
        rest = &rest[step..];
    }

    // A body with no parameter elements may name each argument by its own tag.
    if args.is_empty() {
        args = keyed_elements(body);
    }

    Some(ToolCall {
        id: new_call_id(),
        r#type: "function".to_string(),
        function: Some(ToolCallFunction {
            name: name.to_string(),
            arguments: Some(Value::Object(args).to_string()),
        }),
    })
}

/// Where a one-line value written after `<parameter=KEY>` ends at `</KEY`, the tag of its key
/// rather than `</parameter>`, and how many bytes the tag takes up to its `>`: what a model
/// writes when it mixes the element and the parameter syntax. A value spanning lines may be a
/// file's contents and is closed by `</parameter>` alone.
fn closed_by_key(value_area: &str, key: &str) -> Option<(usize, usize)> {
    if key.is_empty() {
        return None;
    }
    let tag = format!("</{key}");
    let at = value_area.find(&tag)?;
    if value_area[..at].trim().contains('\n') {
        return None;
    }
    let tail = &value_area[at + tag.len()..];
    let len = tag.len() + usize::from(tail.starts_with('>'));
    Some((at, len))
}

/// The arguments of a body written as `<KEY>value</KEY>` elements, in their order: the same
/// framing and JSON rule as a parameter element's value.
fn keyed_elements(body: &str) -> serde_json::Map<String, Value> {
    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(open) = rest.find('<') {
        let after = &rest[open + 1..];
        let Some(end) = after.find('>') else { break };
        let key = &after[..end];
        let named = !key.is_empty()
            && key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if !named {
            rest = &after[end + 1..];
            continue;
        }
        let value_area = &after[end + 1..];
        let close = format!("</{key}>");
        let Some(j) = value_area.find(&close) else {
            break;
        };
        args.insert(key.to_string(), json_or_string(&unframe(&value_area[..j])));
        rest = &value_area[j + close.len()..];
    }
    args
}

/// A parameter value with the framing the template put around it taken back off.
///
/// The tag is followed by a newline and the closing tag preceded by one, so a value on
/// one line arrives wrapped in them. A value that spans lines keeps every line it has:
/// the framing is one newline at each end and nothing more, because the value may be the
/// contents of a file.
fn unframe(value: &str) -> String {
    // Either shape of newline: a model that writes the tag on its own line may end that
    // line the way its training data did, and a path carrying a carriage return is a path
    // no tool can open.
    let value = value
        .strip_prefix("\r\n")
        .or_else(|| value.strip_prefix('\n'))
        .unwrap_or(value);
    let value = value
        .strip_suffix("\r\n")
        .or_else(|| value.strip_suffix('\n'))
        .unwrap_or(value);
    // What the value says, with the model's own blank lines at the end set aside. If
    // that is one line, the blank lines were formatting: no path, pattern or number ends
    // in whitespace on purpose.
    let body = value.trim_end_matches(['\n', '\r']);
    if body.contains('\n') {
        return value.to_string();
    }
    body.trim_end().to_string()
}

/// A parameter value as JSON when it reads as JSON, and as a string otherwise.
fn json_or_string(value: &str) -> Value {
    let trimmed = value.trim();
    let looks_structured = trimmed.starts_with(['{', '[', '-'])
        || trimmed.starts_with(|c: char| c.is_ascii_digit())
        || matches!(trimmed, "true" | "false" | "null");
    if looks_structured {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    Value::String(value.to_string())
}

/// Mistral: `[TOOL_CALLS]` followed by a JSON array (or a single object)
/// of `{"name":..,"arguments":..}`.
/// The marker a named Mistral call puts before its arguments.
const ARGS_MARK: &str = "[ARGS]";
/// The marker some Mistral templates put between a call's name and its arguments.
const CALL_ID_MARK: &str = "[CALL_ID]";

fn parse_mistral(raw: &str) -> ToolParseResult {
    const MARK: &str = "[TOOL_CALLS]";
    if !raw.contains(MARK) {
        // Model emitted bare JSON instead of the [TOOL_CALLS] marker.
        return scan_bare_json_calls(raw);
    }
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = raw;
    while let Some(idx) = rest.find(MARK) {
        content.push_str(&rest[..idx]);
        let after = rest[idx + MARK.len()..].trim_start();
        // The newer spelling names the function, then its arguments after [ARGS]:
        // `[TOOL_CALLS]name[ARGS]{..}`, with a `[CALL_ID]n` between them in some templates.
        if let Some(args_at) = after
            .find(ARGS_MARK)
            .filter(|_| !after.starts_with('[') && !after.starts_with('{'))
        {
            let name = after[..args_at]
                .split(CALL_ID_MARK)
                .next()
                .unwrap_or("")
                .trim();
            let tail = &after[args_at + ARGS_MARK.len()..];
            if let Some(span) = first_json_object(tail) {
                if !name.is_empty() {
                    let args = serde_json::from_str::<Value>(span).unwrap_or(Value::Null);
                    calls.push(make_call(name, &args));
                }
                let end = (span.as_ptr() as usize + span.len()) - rest.as_ptr() as usize;
                rest = &rest[end.min(rest.len())..];
                continue;
            }
        }
        // Strip an optional [/TOOL_CALLS] trailer when locating the JSON.
        let after = after.strip_prefix('[').map(|_| after).unwrap_or(after);
        if let Some(span) = first_json_array(after).or_else(|| first_json_object(after)) {
            if let Ok(v) = serde_json::from_str::<Value>(span) {
                match v {
                    Value::Array(items) => {
                        for it in &items {
                            if let Some(c) = call_from_object(it) {
                                calls.push(c);
                            }
                        }
                    }
                    Value::Object(_) => {
                        if let Some(c) = call_from_object(&v) {
                            calls.push(c);
                        }
                    }
                    _ => {}
                }
            }
            // Advance past the parsed span.
            let span_end = (span.as_ptr() as usize + span.len()) - after.as_ptr() as usize;
            let abs = idx
                + MARK.len()
                + (after.as_ptr() as usize - rest[idx + MARK.len()..].as_ptr() as usize)
                + span_end;
            if abs >= rest.len() {
                rest = "";
                break;
            }
            rest = &rest[abs..];
        } else {
            // No JSON after the marker - drop the marker, keep scanning.
            rest = &rest[idx + MARK.len()..];
        }
    }
    content.push_str(rest);
    // Drop a dangling [/TOOL_CALLS] closer if present in residual content.
    let content = content.replace("[/TOOL_CALLS]", "");
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// Llama 3: bare JSON object(s), optionally prefixed by `<|python_tag|>`.
fn parse_llama3(raw: &str) -> ToolParseResult {
    scan_bare_json_calls(raw)
}

/// Scan free text for bare-JSON tool calls - `{"name":..,"arguments":..}`
/// or `{"name":..,"parameters":..}` objects, optionally `<|python_tag|>`-
/// prefixed. Used directly for Llama 3 and as the fallback for every
/// family when the native markers are absent (models frequently emit bare
/// JSON regardless of the marker instruction). Non-call text is preserved
/// as content.
fn scan_bare_json_calls(raw: &str) -> ToolParseResult {
    let stripped = raw.replace("<|python_tag|>", "");
    let trimmed = stripped.trim();
    let mut calls = Vec::new();

    // Fast path: the entire output is one JSON object/array.
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        match &v {
            Value::Object(_) => {
                if let Some(c) = call_from_object(&v) {
                    calls.push(c);
                    return ToolParseResult {
                        content: String::new(),
                        calls,
                    };
                }
            }
            Value::Array(items) => {
                for it in items {
                    if let Some(c) = call_from_object(it) {
                        calls.push(c);
                    }
                }
                if !calls.is_empty() {
                    return ToolParseResult {
                        content: String::new(),
                        calls,
                    };
                }
            }
            _ => {}
        }
    }

    // Otherwise scan for balanced JSON objects that look like calls and
    // keep the surrounding text as content.
    let mut content = String::new();
    let mut search_from = 0usize;
    let bytes = trimmed.as_bytes();
    while let Some(rel) = trimmed[search_from..].find('{') {
        let start = search_from + rel;
        content.push_str(&trimmed[search_from..start]);
        if let Some(span) = first_json_object(&trimmed[start..]) {
            let end = start + span.len();
            if let Ok(v) = serde_json::from_str::<Value>(span) {
                if names_a_call(&v) {
                    if let Some(c) = call_from_object(&v) {
                        calls.push(c);
                    }
                } else {
                    content.push_str(span);
                }
            } else {
                content.push_str(span);
            }
            search_from = end;
        } else {
            // Unbalanced - keep the rest as content.
            content.push_str(&trimmed[start..]);
            search_from = bytes.len();
            break;
        }
    }
    content.push_str(&trimmed[search_from.min(trimmed.len())..]);
    ToolParseResult {
        content: content.trim().to_string(),
        calls,
    }
}

/// Return the first balanced `{...}` substring (respecting nesting and
/// quoted strings), or None if no balanced object exists.
fn first_json_object(s: &str) -> Option<&str> {
    first_balanced(s, b'{', b'}')
}

/// Return the first balanced `[...]` substring.
fn first_json_array(s: &str) -> Option<&str> {
    first_balanced(s, b'[', b']')
}

/// Scan for the first balanced span delimited by `open`/`close`, honoring
/// JSON string quoting and escapes so braces inside strings don't throw
/// off the depth count. Returns a slice of `s`.
fn first_balanced(s: &str, open: u8, close: u8) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == open)?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for i in start..bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            x if x == open => depth += 1,
            x if x == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Largest `k < marker.len()` such that the last `k` bytes of `buf` equal
/// `marker[..k]` - i.e. how many trailing bytes might be the start of a
/// not-yet-complete marker and must be held back from streaming. Markers
/// are ASCII, and ASCII bytes never appear inside a multi-byte UTF-8
/// sequence, so byte-level matching can't split a codepoint.
fn partial_marker_overlap(buf: &str, marker: &str) -> usize {
    let b = buf.as_bytes();
    let m = marker.as_bytes();
    let max = b.len().min(m.len().saturating_sub(1));
    for k in (1..=max).rev() {
        if b[b.len() - k..] == m[..k] {
            return k;
        }
    }
    0
}

/// Streaming scanner: feed it generation deltas; it returns the content
/// that is safe to stream now (holding back any trailing bytes that could
/// be the start of a tool marker), and switches to buffering once a tool
/// region begins. Call `finalize` at end-of-stream to lift the buffered
/// region into structured calls.
pub struct StreamToolScanner {
    format: ToolFormat,
    /// Entire raw output seen so far (content + tool region).
    buf: String,
    /// Bytes of `buf` already returned to the caller as streamed content.
    emitted: usize,
    /// Once a tool start marker is seen, all further bytes are buffered.
    in_tool_region: bool,
    /// Family markers plus the bare-JSON trigger (`{"name"`), since models
    /// frequently emit tool calls as bare JSON without the family marker.
    markers: Vec<&'static str>,
    /// The reasoning of the same reply, read for a call when the answer holds none.
    reasoning: String,
    /// Bytes of `buf` already handed out by [`Self::take_held`].
    held: usize,
}

/// What a finished stream ends with.
pub struct StreamEnd {
    /// The calls of the answer, or when it holds none, the complete calls of the reasoning.
    pub calls: Vec<ToolCall>,
    /// The withheld answer text that is not a call, to send as content.
    pub prose: String,
}

/// Bare-JSON tool-call trigger for streaming. Specific enough that normal
/// prose rarely contains it, so false positives are unlikely; if one does
/// fire, `finalize` finds no call and the caller flushes `unstreamed`.
const BARE_JSON_MARKER: &str = "{\"name\"";

/// The generic `<tool_calls>` wrapper a client's own tool prompt can induce, so the scanner
/// buffers the whole block instead of streaming its prefix as prose; `finalize` then routes it
/// through `parse_tool_calls`, where the generic parser lifts the calls.
const GENERIC_TOOLCALLS_MARKER: &str = "<tool_calls>";

impl StreamToolScanner {
    pub fn new(format: ToolFormat) -> Self {
        let mut markers: Vec<&'static str> = format.start_markers().to_vec();
        markers.push(BARE_JSON_MARKER);
        markers.push(GENERIC_TOOLCALLS_MARKER);
        Self {
            format,
            buf: String::new(),
            emitted: 0,
            in_tool_region: false,
            markers,
            reasoning: String::new(),
            held: 0,
        }
    }

    /// The text of the tool region written since the last call, once the stream is in one.
    /// Empty before the region opens and when nothing new was written.
    pub fn take_held(&mut self) -> String {
        if !self.in_tool_region {
            return String::new();
        }
        let from = self.held.max(self.emitted);
        self.held = self.buf.len();
        self.buf[from..].to_string()
    }

    /// Append a delta of the reasoning. Nothing of it is streamed from here.
    pub fn push_reasoning(&mut self, delta: &str) {
        self.reasoning.push_str(delta);
    }

    /// Append a delta and return the slice of natural content that is now
    /// safe to stream (empty string when nothing is releasable yet or the
    /// stream has entered a tool region).
    pub fn push(&mut self, delta: &str) -> String {
        self.buf.push_str(delta);
        if self.in_tool_region {
            return String::new();
        }
        let markers: &[&str] = &self.markers;
        // Earliest fully-present marker after the emitted boundary.
        let mut first_marker_at: Option<usize> = None;
        for m in markers {
            if let Some(rel) = self.buf[self.emitted..].find(m) {
                let abs = self.emitted + rel;
                first_marker_at = Some(first_marker_at.map_or(abs, |cur| cur.min(abs)));
            }
        }
        if let Some(abs) = first_marker_at {
            // Stream content up to the marker, then buffer the rest.
            let out = self.buf[self.emitted..abs].to_string();
            self.emitted = abs;
            self.in_tool_region = true;
            return out;
        }
        // No complete marker: hold back the largest possible partial
        // marker prefix at the tail so we never stream half a marker.
        let mut hold = 0usize;
        for m in markers {
            hold = hold.max(partial_marker_overlap(&self.buf, m));
        }
        let safe_end = self.buf.len().saturating_sub(hold);
        if safe_end <= self.emitted {
            return String::new();
        }
        let out = self.buf[self.emitted..safe_end].to_string();
        self.emitted = safe_end;
        out
    }

    /// True once the stream has entered a tool-call region.
    #[cfg(test)]
    pub fn in_tool_region(&self) -> bool {
        self.in_tool_region
    }

    /// Parse the full buffered output into structured calls. Any content
    /// already streamed via `push` is not repeated here.
    pub fn finalize(&self) -> Vec<ToolCall> {
        parse_tool_calls(self.format, &self.buf).calls
    }

    /// Buffered bytes that were withheld from streaming (the suspected
    /// tool region). When `finalize` yields no calls - e.g. a bare-JSON
    /// trigger fired on text that wasn't actually a tool call - the caller
    /// should flush this as content so nothing is lost.
    ///
    /// A start marker the model opened and ended on, with no call after it, is not content
    /// and is dropped.
    pub fn unstreamed(&self) -> &str {
        let rest = &self.buf[self.emitted.min(self.buf.len())..];
        if self.markers.contains(&rest.trim()) {
            return "";
        }
        rest
    }

    /// The calls of the finished stream and the withheld text that is not a call.
    ///
    /// The answer's own calls come first.
    /// When it holds none, the complete calls the reasoning holds are the calls, and the
    /// withheld answer text is prose.
    pub fn end(&self) -> StreamEnd {
        let calls = self.finalize();
        if !calls.is_empty() {
            return StreamEnd {
                calls,
                prose: String::new(),
            };
        }
        StreamEnd {
            calls: calls_in_reasoning(self.format, &self.reasoning)
                .map(|p| p.calls)
                .unwrap_or_default(),
            prose: self.unstreamed().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::handlers::vocabulary_markers;

    fn tool(name: &str) -> Tool {
        Tool::function(
            name.to_string(),
            Some("desc".into()),
            Some(serde_json::json!({"type":"object"})),
        )
    }

    /// The tool region comes out of `take_held` as it is written, each byte once.
    #[test]
    fn the_held_region_is_handed_out_as_it_grows() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        assert_eq!(sc.push("Reading it.\n"), "Reading it.\n");
        assert_eq!(sc.take_held(), "");
        assert_eq!(sc.push("<tool_call>\n{\"name\""), "");
        assert_eq!(sc.take_held(), "<tool_call>\n{\"name\"");
        sc.push(": \"read\"}");
        assert_eq!(sc.take_held(), ": \"read\"}");
        assert_eq!(sc.take_held(), "");
    }

    #[test]
    fn a_start_marker_with_no_call_after_it_is_dropped() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        let streamed = sc.push("The crate name is \"loken\".\n<tool_call>");
        assert_eq!(streamed, "The crate name is \"loken\".\n");
        assert!(sc.finalize().is_empty());
        assert_eq!(sc.unstreamed(), "");
    }

    /// The call object nested under `"function"` parses with its arguments, in the tags and
    /// bare.
    #[test]
    fn a_call_nested_under_function_parses() {
        let raw = "<tool_call>\n{\"function\": {\"name\": \"lsp_symbols\", \"parameters\": \
                   {\"path\": \"src/x.rs\", \"query\": \"retry\"}}}\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1, "{}", r.content);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "lsp_symbols");
        let args: Value = serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"path": "src/x.rs", "query": "retry"})
        );
        assert_eq!(r.content, "");

        let raw = "Looking.\n{\"type\": \"function\", \"function\": {\"name\": \"read\", \
                   \"arguments\": {\"path\": \"a.rs\"}}}";
        let r = parse_tool_calls(ToolFormat::Llama3, raw);
        assert_eq!(r.calls.len(), 1, "{}", r.content);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "read");
        assert_eq!(f.arguments.as_deref(), Some("{\"path\":\"a.rs\"}"));
        assert_eq!(r.content, "Looking.");
    }

    /// A tagged call may name its function by a string under `"function"` and may write its
    /// arguments beside the name.
    #[test]
    fn a_call_named_by_its_function_or_with_flat_arguments_parses() {
        let raw = "<tool_call>\n{\"function\": \"grep\", \"parameters\": \
                   {\"pattern\": \"retry\", \"limit\": 10}}\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1, "{}", r.content);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "grep");
        let args: Value = serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args, serde_json::json!({"pattern": "retry", "limit": 10}));

        let raw = "<tool_call>\n{\"tool\": \"lsp_symbols\", \"query\": \"retry\"}\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1, "{}", r.content);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "lsp_symbols");
        let args: Value = serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args, serde_json::json!({"query": "retry"}));
    }

    /// A call the model wrote inside its reasoning, with an answer that holds none, comes out
    /// as a call, and the reasoning keeps its text without it.
    #[test]
    fn a_call_written_in_the_reasoning_is_lifted_out() {
        let text = "I need the symbols first.\n<tool_call>\n{\"name\": \"lsp_symbols\", \
                    \"arguments\": {\"query\": \"retry\"}}\n</tool_call>\n</think>\n\n";
        let (reasoning, answer) = crate::api::thinking::split_thinking_opened(true, text);
        assert_eq!(answer, "");
        let (reasoning, parsed) = parse_reply_tool_calls(ToolFormat::Hermes, reasoning, &answer);
        assert_eq!(reasoning.as_deref(), Some("I need the symbols first."));
        assert_eq!(parsed.calls.len(), 1);
        let f = parsed.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "lsp_symbols");
        assert_eq!(f.arguments.as_deref(), Some("{\"query\":\"retry\"}"));
        assert_eq!(parsed.content, "");

        // A call in the answer wins, and the reasoning is left whole.
        let (reasoning, parsed) = parse_reply_tool_calls(
            ToolFormat::Hermes,
            Some("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>".to_string()),
            "<tool_call>{\"name\": \"b\", \"arguments\": {}}</tool_call>",
        );
        assert_eq!(parsed.calls[0].function.as_ref().unwrap().name, "b");
        assert!(reasoning.unwrap().contains("\"a\""));

        // A marker named in the reasoning, with no closed call after it, stays reasoning.
        let thought = "Should I write <tool_call> now? {\"name\": \"a\"} later.".to_string();
        let (reasoning, parsed) =
            parse_reply_tool_calls(ToolFormat::Hermes, Some(thought.clone()), "Done.");
        assert!(parsed.calls.is_empty());
        assert_eq!(reasoning, Some(thought));
        assert_eq!(parsed.content, "Done.");
    }

    /// Streamed: the reasoning deltas go out as they come, and the call they hold reaches the
    /// end of the stream as a call.
    #[test]
    fn a_call_streamed_in_the_reasoning_ends_as_a_call() {
        let mut split = crate::api::thinking::ThinkSplit::opened(true);
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        let mut reasoning = String::new();
        let mut content = String::new();
        let chunks = [
            "Let me look.\n<tool",
            "_call>\n{\"function\": {\"name\": \"lsp_symbols\", ",
            "\"parameters\": {\"query\": \"retry\"}}}\n</tool_call>\n</thi",
            "nk>\n\n",
        ];
        let mut segments = Vec::new();
        for c in chunks {
            segments.extend(split.push(c));
        }
        segments.extend(split.finish());
        for seg in segments {
            match seg {
                crate::api::thinking::Segment::Thinking(t) => {
                    sc.push_reasoning(&t);
                    reasoning.push_str(&t);
                }
                crate::api::thinking::Segment::Content(c) => content.push_str(&sc.push(&c)),
            }
        }
        assert!(reasoning.contains("<tool_call>"), "{reasoning}");
        assert_eq!(content, "");
        let end = sc.end();
        assert_eq!(end.calls.len(), 1);
        let f = end.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "lsp_symbols");
        assert_eq!(f.arguments.as_deref(), Some("{\"query\":\"retry\"}"));
        assert_eq!(end.prose, "");

        // The withheld answer text that is not a call is kept as prose beside the lifted call.
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        sc.push_reasoning("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>");
        let _ = sc.push("{\"name\": \"x\"");
        let end = sc.end();
        assert_eq!(end.calls.len(), 1);
        assert_eq!(end.prose, "{\"name\": \"x\"");
    }

    #[test]
    fn detect_from_template() {
        assert_eq!(
            detect_tool_format(Some("foo [TOOL_CALLS] bar"), ""),
            ToolFormat::Mistral
        );
        assert_eq!(
            detect_tool_format(Some("<tool_call>"), ""),
            ToolFormat::Hermes
        );
        assert_eq!(
            detect_tool_format(Some("<|im_start|>"), ""),
            ToolFormat::Hermes
        );
        // No template: the vocabulary's markers decide, Hermes when they name none.
        let vocab = |t: &[&str]| vocabulary_markers(t.iter().copied());
        assert_eq!(
            detect_tool_format(None, &vocab(&["[INST]", "[TOOL_CALLS]"])),
            ToolFormat::Mistral
        );
        assert_eq!(
            detect_tool_format(None, &vocab(&["<|start_header_id|>", "<|python_tag|>"])),
            ToolFormat::Llama3
        );
        assert_eq!(
            detect_tool_format(None, &vocab(&["<|im_start|>", "<tool_call>"])),
            ToolFormat::Hermes
        );
        assert_eq!(detect_tool_format(None, ""), ToolFormat::Hermes);
        // A template naming no tool marker leaves the decision to the vocabulary.
        assert_eq!(
            detect_tool_format(
                Some("<\u{ff5c}User\u{ff5c}>{{ m.content }}"),
                &vocab(&["<\u{ff5c}User\u{ff5c}>", "\u{ff5c}DSML\u{ff5c}"])
            ),
            ToolFormat::DeepSeekDsml
        );
    }

    /// Qwen3-Coder's own template tells it to answer in XML inside the same tags every
    /// ChatML model uses. Parsed as JSON it yielded nothing, so the model looked like one
    /// that never calls a tool.
    #[test]
    fn parse_qwen_xml_call() {
        let raw = concat!(
            "I will read it.\n",
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>\nsrc/brew.rs\n</parameter>\n",
            "<parameter=start_line>\n2\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "read_file");
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["path"], "src/brew.rs");
        assert_eq!(args["start_line"], 2);
        assert_eq!(r.content, "I will read it.");
    }

    /// A call that names its tool under `"tool"` is read as a call.
    #[test]
    fn parse_hermes_call_naming_its_tool_under_tool() {
        let raw = "<tool_call>\n{\"tool\": \"read_file\", \"parameters\": {\"path\": \"ledger/invoicing.py\"}}\n";
        let r = parse_hermes(raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "read_file");
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["path"], "ledger/invoicing.py");
        assert!(r.content.is_empty());
    }

    /// A model that writes the JSON call where the XML element puts the name still calls the
    /// tool: the name and the arguments come out of the object.
    #[test]
    fn parse_qwen_xml_with_a_json_call_in_place_of_the_name() {
        let raw = "<tool_call>\n<function={\"name\": \"bash\", \"parameters\": {\"cmd\": \"ls > out\"}}\n</function>\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "bash");
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["cmd"], "ls > out");
        assert!(r.content.is_empty());
    }

    /// A model that closes a one-line value with its key's tag, as `<parameter=path>` then
    /// `</path>`, still names the path it meant, and the next call is not swallowed into it.
    #[test]
    fn parse_qwen_xml_takes_a_value_closed_by_its_key() {
        let raw = concat!(
            "<tool_call>\n<function=read_file>\n<parameter=path>\nledger/discounts.py\n</path>\n",
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=read_file>\n<parameter=path>\nledger/catalogue.py\n</path\n",
            "</function>\n</tool_call>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let paths: Vec<String> = r
            .calls
            .iter()
            .map(|c| {
                let a: serde_json::Value = serde_json::from_str(
                    c.function.as_ref().unwrap().arguments.as_deref().unwrap(),
                )
                .unwrap();
                a["path"].as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(paths, ["ledger/discounts.py", "ledger/catalogue.py"]);
    }

    /// A file's contents may hold the key's tag: a value spanning lines ends at `</parameter>`.
    #[test]
    fn parse_qwen_xml_keeps_a_multiline_value_whole() {
        let raw = concat!(
            "<tool_call>\n<function=write_file>\n<parameter=path>\nicon.svg\n</parameter>\n",
            "<parameter=content>\n<svg>\n<path d=\"M0 0\"></path>\n</content-note>\n</svg>\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let a: serde_json::Value = serde_json::from_str(
            r.calls[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(a["path"], "icon.svg");
        assert_eq!(
            a["content"],
            "<svg>\n<path d=\"M0 0\"></path>\n</content-note>\n</svg>"
        );
    }

    /// A body that names each argument by its own tag, with no parameter elements, calls the
    /// tool with them.
    #[test]
    fn parse_qwen_xml_reads_arguments_named_by_their_tags() {
        let raw = "<tool_call>\n<function=read_file>\n<path>\nledger/orders.py\n</path>\n<start_line>\n3\n</start_line>\n</function>\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let a: serde_json::Value = serde_json::from_str(
            r.calls[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(a["path"], "ledger/orders.py");
        assert_eq!(a["start_line"], 3);
    }

    /// A value that is an object or a list is written back as JSON by the template, so it
    /// comes back as one. Anything else stays the text it was, spaces and all.
    #[test]
    fn parse_qwen_xml_values_keep_their_shape() {
        let raw = concat!(
            "<tool_call>\n<function=edit>\n",
            "<parameter=edits>\n[{\"a\":1}]\n</parameter>\n",
            "<parameter=old>\n  fn main() {\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let f = r.calls[0].function.as_ref().unwrap();
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["edits"][0]["a"], 1);
        assert_eq!(args["old"], "  fn main() {");
    }

    /// A model that writes the tag on its own line may end that line the way its training
    /// data did. A path carrying a carriage return is a path no tool can open.
    #[test]
    fn parse_qwen_xml_survives_a_carriage_return() {
        let raw =
            "<function=read_file>\r\n<parameter=path>\r\nCargo.toml\r\n</parameter>\r\n</function>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let f = r.calls[0].function.as_ref().unwrap();
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["path"], "Cargo.toml");
    }

    /// The model writes its own blank lines before the closing tag. A one-line argument
    /// is a path or a pattern and never ends in whitespace on purpose; a value that
    /// spans lines may be the contents of a file and keeps every line it has.
    #[test]
    fn parse_qwen_xml_takes_the_framing_back_off() {
        let raw = concat!(
            "<function=write_file>\n",
            "<parameter=path>\nsrc/brew.rs\n\n</parameter>\n",
            "<parameter=content>\nline one\n\nline three\n</parameter>\n",
            "</function>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        let f = r.calls[0].function.as_ref().unwrap();
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["path"], "src/brew.rs");
        assert_eq!(args["content"], "line one\n\nline three");
    }

    /// The wrapper is dropped about as often as it is written, and the element on its
    /// own says the same thing.
    #[test]
    fn parse_qwen_xml_without_the_wrapper() {
        let raw = concat!(
            "I will read it.\n<function=read_file>\n",
            "<parameter=path>\nsrc/brew.rs\n</parameter>\n</function>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "read_file");
        assert_eq!(r.content, "I will read it.");
    }

    /// Two calls in a row, the shape an agent turn takes when it reads two files.
    #[test]
    fn parse_qwen_xml_two_calls() {
        let raw = concat!(
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=read_file>\n",
            "<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>"
        );
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 2);
        for (call, want) in r.calls.iter().zip(["a.txt", "b.txt"]) {
            let f = call.function.as_ref().unwrap();
            let args: serde_json::Value =
                serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
            assert_eq!(args["path"], want);
        }
    }

    #[test]
    fn parse_hermes_single() {
        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "get_weather");
        assert_eq!(f.arguments.as_deref().unwrap(), "{\"city\":\"Paris\"}");
        assert_eq!(r.content, "Let me check.");
    }

    #[test]
    fn parse_hermes_multiple() {
        let raw = "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 2);
        assert_eq!(r.calls[1].function.as_ref().unwrap().name, "b");
    }

    #[test]
    fn parse_hermes_unclosed() {
        let raw = "<tool_call>{\"name\":\"a\",\"arguments\":{\"k\":\"v\"}}";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].function.as_ref().unwrap().name, "a");
    }

    /// granite3.1-dense, verbatim: every call of the turn in one JSON array, and no closing
    /// tag because the model reached its end token right after. Valid JSON that is not an
    /// object used to short-circuit to nothing, so a call the model had made correctly was
    /// dropped on its shape and the user saw the tags as text.
    #[test]
    fn parse_hermes_array_of_calls() {
        let raw = "<tool_call>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "get_weather");
        assert_eq!(f.arguments.as_deref().unwrap(), "{\"city\":\"Paris\"}");
        // Two calls in one array stay two calls.
        let raw = "<tool_call>[{\"name\":\"a\",\"arguments\":{}},{\"name\":\"b\",\"arguments\":{\"x\":1}}]</tool_call>";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 2);
        assert_eq!(r.calls[1].function.as_ref().unwrap().name, "b");
    }

    #[test]
    fn parse_mistral_named_calls() {
        let r = parse_tool_calls(
            ToolFormat::Mistral,
            "ok[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.rs\"}[TOOL_CALLS]list_dir[CALL_ID]1[ARGS]{\"path\": \".\"}",
        );
        let names: Vec<&str> = r
            .calls
            .iter()
            .map(|c| c.function.as_ref().unwrap().name.as_str())
            .collect();
        assert_eq!(names, ["read_file", "list_dir"]);
        assert_eq!(r.content, "ok");
    }

    #[test]
    fn parse_mistral_array() {
        let raw = "[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {\"a\": 1}}, {\"name\": \"g\", \"arguments\": {}}]";
        let r = parse_tool_calls(ToolFormat::Mistral, raw);
        assert_eq!(r.calls.len(), 2);
        assert_eq!(r.calls[0].function.as_ref().unwrap().name, "f");
        assert_eq!(r.calls[1].function.as_ref().unwrap().name, "g");
    }

    #[test]
    fn parse_llama3_object() {
        let raw = "{\"name\": \"search\", \"parameters\": {\"q\": \"rust\"}}";
        let r = parse_tool_calls(ToolFormat::Llama3, raw);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(
            r.calls[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
            "{\"q\":\"rust\"}"
        );
    }

    #[test]
    fn parse_llama3_python_tag() {
        let raw = "<|python_tag|>{\"name\": \"f\", \"parameters\": {}}";
        let r = parse_tool_calls(ToolFormat::Llama3, raw);
        assert_eq!(r.calls.len(), 1);
    }

    #[test]
    fn parse_hermes_bare_json_fallback() {
        // Model ignored the <tool_call> instruction and emitted bare JSON.
        let raw = "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Berlin\"}}\n";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert_eq!(r.calls.len(), 1, "bare-JSON fallback should catch it");
        assert_eq!(r.calls[0].function.as_ref().unwrap().name, "get_weather");
        assert_eq!(r.content, "");
    }

    #[test]
    fn parse_mistral_with_surrounding_text() {
        // Exercises the marker-advance + content extraction (text before
        // and after the [TOOL_CALLS] block).
        let raw =
            "Sure, let me check.\n[TOOL_CALLS] [{\"name\":\"f\",\"arguments\":{\"a\":1}}]\nDone.";
        let r = parse_tool_calls(ToolFormat::Mistral, raw);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].function.as_ref().unwrap().name, "f");
        assert!(r.content.contains("Sure, let me check."));
        assert!(r.content.contains("Done."));
    }

    #[test]
    fn parse_mistral_with_close_trailer() {
        let raw = "[TOOL_CALLS] [{\"name\":\"f\",\"arguments\":{}}][/TOOL_CALLS]";
        let r = parse_tool_calls(ToolFormat::Mistral, raw);
        assert_eq!(r.calls.len(), 1);
        assert!(!r.content.contains("[/TOOL_CALLS]"));
    }

    #[test]
    fn parse_mistral_bare_json_fallback() {
        let raw = "{\"name\": \"f\", \"arguments\": {\"a\": 1}}";
        let r = parse_tool_calls(ToolFormat::Mistral, raw);
        assert_eq!(r.calls.len(), 1);
    }

    #[test]
    fn stream_bare_json_detected() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        // Pure bare-JSON tool call split across deltas; nothing streamed.
        assert_eq!(sc.push("{\"name\""), "");
        let _ = sc.push(": \"f\", \"arguments\": {\"x\": 1}}");
        assert!(sc.in_tool_region());
        assert_eq!(sc.finalize().len(), 1);
    }

    #[test]
    fn stream_bare_json_false_trigger_flushes() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        // Marker fires but the object never closes (not a real call).
        let _ = sc.push("{\"name\": \"x\"");
        assert!(sc.in_tool_region());
        // No balanced call object -> finalize empty; buffer is recoverable.
        assert!(sc.finalize().is_empty());
        assert_eq!(sc.unstreamed(), "{\"name\": \"x\"");
    }

    #[test]
    fn no_tool_call_is_plain_content() {
        let raw = "Just a normal answer with no tools.";
        let r = parse_tool_calls(ToolFormat::Hermes, raw);
        assert!(r.calls.is_empty());
        assert_eq!(r.content, raw);
    }

    #[test]
    fn balanced_object_ignores_braces_in_strings() {
        let s = "prefix {\"k\": \"a}b{c\"} suffix";
        assert_eq!(first_json_object(s).unwrap(), "{\"k\": \"a}b{c\"}");
    }

    #[test]
    fn stream_holds_partial_marker() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        // Content then a partial marker prefix split across deltas.
        assert_eq!(sc.push("Hello <to"), "Hello ");
        // "<to" is a prefix of "<tool_call>" - held back, nothing new safe.
        assert_eq!(sc.push("ol"), "");
        // Completes the marker - content already flushed, now in tool region.
        let _ = sc.push("_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>");
        assert!(sc.in_tool_region());
        assert_eq!(sc.finalize().len(), 1);
    }

    #[test]
    fn stream_plain_content_flows() {
        let mut sc = StreamToolScanner::new(ToolFormat::Hermes);
        assert_eq!(sc.push("Hello "), "Hello ");
        assert_eq!(sc.push("world"), "world");
        assert!(!sc.in_tool_region());
        assert!(sc.finalize().is_empty());
    }

    #[test]
    fn stream_generic_tool_calls_block() {
        // A client's own <tool_calls> block, streamed, with a delta boundary inside the marker:
        // the content before it streams, the block buffers, and finalize lifts the call whatever
        // family was detected (deepseek here). This is the path a coding agent actually uses.
        let mut sc = StreamToolScanner::new(ToolFormat::DeepSeekDsml);
        assert_eq!(
            sc.push("I'll explore the repo.\n<tool"),
            "I'll explore the repo.\n"
        );
        assert_eq!(sc.push("_calls>\n"), "");
        assert!(sc.in_tool_region());
        let _ = sc.push("{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}\n</tool_calls>");
        let calls = sc.finalize();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.as_ref().unwrap().name, "bash");
    }

    #[test]
    fn flatten_injects_system() {
        let msgs = vec![Message::new("user".into(), "hi".into())];
        let out = flatten_messages(&msgs, ToolFormat::Hermes, &[tool("f")], None);
        assert_eq!(out[0].role, "system");
        assert!(out[0].content.contains("<tools>"));
        assert!(out[0].content.contains("\"f\""));
    }

    #[test]
    fn tool_choice_directive_shapes() {
        use serde_json::json;
        assert!(tool_choice_directive(None).is_none());
        assert!(tool_choice_directive(Some(&json!("auto"))).is_none());
        assert!(tool_choice_directive(Some(&json!("none"))).is_none());
        assert!(tool_choice_directive(Some(&json!("required")))
            .unwrap()
            .contains("at least one"));
        // OpenAI specific-function form.
        let d = tool_choice_directive(Some(&json!({"type":"function","function":{"name":"f"}})))
            .unwrap();
        assert!(d.contains("`f`"));
        // Anthropic forms.
        assert!(tool_choice_directive(Some(&json!({"type":"any"})))
            .unwrap()
            .contains("at least one"));
        assert!(
            tool_choice_directive(Some(&json!({"type":"tool","name":"g"})))
                .unwrap()
                .contains("`g`")
        );
    }

    #[test]
    fn directive_appended_to_system_block() {
        let msgs = vec![Message::new("user".into(), "hi".into())];
        let out = flatten_messages(
            &msgs,
            ToolFormat::Hermes,
            &[tool("f")],
            Some("You MUST call the `f` function."),
        );
        assert!(out[0].content.contains("You MUST call the `f` function."));
    }

    #[test]
    fn flatten_roundtrips_tool_calls() {
        let assistant = Message {
            role: "assistant".into(),
            content: String::new(),
            images: None,
            audios: None,
            videos: None,
            thinking: None,
            reasoning_content: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                r#type: "function".into(),
                function: Some(ToolCallFunction {
                    name: "f".into(),
                    arguments: Some("{\"x\":1}".into()),
                }),
            }]),
            tool_call_id: None,
            name: None,
        };
        let tool_res = Message {
            role: "tool".into(),
            content: "42".into(),
            images: None,
            audios: None,
            videos: None,
            thinking: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            name: None,
        };
        let out = flatten_messages(
            &[assistant, tool_res],
            ToolFormat::Hermes,
            &[tool("f")],
            None,
        );
        // system injected, then assistant with rendered call, then tool obs.
        assert!(out
            .iter()
            .any(|m| m.role == "assistant" && m.content.contains("<tool_call>")));
        assert!(out
            .iter()
            .any(|m| m.role == "tool" && m.content.contains("<tool_response>")));
    }

    /// A V4.1 conversation as the checkpoint's encoder writes it: the calls of a turn in one
    /// block after a blank line, the results and the user text after them in one user turn.
    #[test]
    fn flatten_writes_a_dsml_conversation_as_the_encoder_does() {
        let m = |role: &str, content: &str| Message::new(role.to_string(), content.to_string());
        let call = |id: &str, name: &str, args: &str| ToolCall {
            id: id.into(),
            r#type: "function".into(),
            function: Some(ToolCallFunction {
                name: name.into(),
                arguments: Some(args.into()),
            }),
        };
        let mut assistant = m("assistant", "Looking.");
        assistant.tool_calls = Some(vec![
            call("a", "bash", "{\"cmd\":\"ls\"}"),
            call("b", "read", "{\"path\":\"x\",\"n\":2}"),
        ]);
        let out = flatten_messages(
            &[
                m("user", "Fix it."),
                assistant,
                m("tool", "a.py"),
                m("tool", "body"),
                m("user", "Go on."),
            ],
            ToolFormat::DeepSeekDsml,
            &[tool("bash"), tool("read")],
            None,
        );
        let roles: Vec<&str> = out.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
        let d = |t: &str| t.replace('|', "\u{ff5c}");
        assert_eq!(
            out[2].content,
            d(
                "Looking.\n\n<|DSML| calls>\n<|DSML| invoke name=\"bash\">\n\
               <|DSML| parameter name=\"cmd\" string=\"true\">ls</|DSML| parameter>\n\
               </|DSML| invoke>\n<|DSML| invoke name=\"read\">\n\
               <|DSML| parameter name=\"path\" string=\"true\">x</|DSML| parameter>\n\
               <|DSML| parameter name=\"n\" string=\"false\">2</|DSML| parameter>\n\
               </|DSML| invoke>\n</|DSML| calls>"
            )
        );
        assert_eq!(
            out[3].content,
            "<tool_result>a.py</tool_result>\n\n<tool_result>body</tool_result>\n\nGo on."
        );
    }

    #[test]
    fn parse_harmony_call_and_content() {
        let raw = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Paris\"}<|call|>";
        let r = parse_tool_calls(ToolFormat::Harmony, raw);
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "get_weather");
        assert!(f.arguments.as_deref().unwrap().contains("Paris"));
        assert_eq!(r.content, "");
        assert_eq!(
            detect_tool_format(None, &vocabulary_markers(["<|start|>", "<|channel|>"])),
            ToolFormat::Harmony
        );
    }

    #[test]
    fn parse_deepseek_fenced_call() {
        let raw = "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let r = parse_tool_calls(ToolFormat::DeepSeek, raw);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].function.as_ref().unwrap().name, "get_weather");
        assert_eq!(r.content, "Let me check.");
        assert_eq!(
            detect_tool_format(None, &vocabulary_markers([DS_CALLS_BEGIN])),
            ToolFormat::DeepSeek
        );
    }

    #[test]
    fn parse_deepseek_v41_dsml_call() {
        // A vocabulary holding the DSML token writes DSML, even beside the older markers.
        assert_eq!(
            detect_tool_format(None, &vocabulary_markers([DS_CALLS_BEGIN, DSML_TOKEN])),
            ToolFormat::DeepSeekDsml
        );
        let raw = "I'll search.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n\
<｜DSML｜ parameter name=\"query\" string=\"true\">weather in Paris</｜DSML｜ parameter>\n\
<｜DSML｜ parameter name=\"limit\" string=\"false\">3</｜DSML｜ parameter>\n\
</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let r = parse_tool_calls(ToolFormat::DeepSeekDsml, raw);
        assert_eq!(r.content, "I'll search.");
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "search");
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        // A string parameter stays a string; a non-string parameter is real JSON.
        assert_eq!(args["query"], "weather in Paris");
        assert_eq!(args["limit"], 3);
        // The tools prompt shows the model the DSML block to emit.
        let p = build_tool_system_prompt_base(ToolFormat::DeepSeekDsml, &[]);
        assert!(p.contains("<｜DSML｜ calls>"));
    }

    #[test]
    fn parse_generic_tool_calls_block_from_a_client_prompt() {
        // A client (Cline) instructs the model in its own <tool_calls>{json}</tool_calls>
        // syntax, which matches no family marker; the fallback lifts it whatever format the
        // model was detected as, instead of leaking the block as text.
        let raw = "I'll explore the repo.\n<tool_calls>\n\
{\"name\":\"bash\",\"arguments\":{\"command\":\"ls -la /repo 2>/dev/null || ls -la .\",\
\"description\":\"List repository root\"}}\n\
</tool_calls>";
        let r = parse_tool_calls(ToolFormat::DeepSeekDsml, raw);
        assert_eq!(r.content, "I'll explore the repo.");
        assert_eq!(r.calls.len(), 1);
        let f = r.calls[0].function.as_ref().unwrap();
        assert_eq!(f.name, "bash");
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["command"], "ls -la /repo 2>/dev/null || ls -la .");
    }
}
