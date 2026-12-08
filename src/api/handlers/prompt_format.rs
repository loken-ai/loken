//! Chat-prompt templating: template fingerprint routing plus the
//! per-family formatters (ChatML/Gemma/Phi/GLM4/DeepSeek/...).

use super::*;

/// Does a raw /api/generate prompt already contain markers from *this* model's
/// chat template family? If yes, the caller pre-templated and we must not re-wrap.
///
/// We detect the template family from a distinctive substring of the template
/// string, then look only for that family's markers in the prompt - this avoids
/// false positives where the prompt legitimately contains markers from an
/// unrelated family (e.g., a DeepSeek prompt quoting `[INST]` as literal text).
pub(crate) fn prompt_already_templated(prompt: &str, template: &str) -> bool {
    // (template fingerprint, prompt markers that identify a pre-wrapped prompt).
    // Fingerprints mirror the family detection in `format_chat_prompt`.
    const FAMILIES: &[(&str, &[&str])] = &[
        ("<｜User｜>", &["<｜User｜>", "<｜Assistant｜>"]),
        ("<｜Assistant｜>", &["<｜User｜>", "<｜Assistant｜>"]),
        ("<|im_start|>", &["<|im_start|>", "<|im_end|>"]),
        ("<start_of_turn>", &["<start_of_turn>", "<end_of_turn>"]),
        ("<|end|>", &["<|user|>", "<|assistant|>", "<|system|>"]),
        ("[gMASK]", &["[gMASK]", "<sop>"]),
        ("[INST]", &["[INST]", "[/INST]"]),
        // Moondream Q/A template - manifest contains literal
        // "Question:" + "Answer:" markers. Pre-templated prompts that
        // already include those should not be re-wrapped.
        ("Question:", &["Question:", "Answer:"]),
    ];
    FAMILIES
        .iter()
        .find(|(fp, _)| template.contains(fp))
        .is_some_and(|(_, markers)| markers.iter().any(|m| prompt.contains(m)))
}

/// The special tokens that say which chat and tool-call format a vocabulary was built
/// for. `vocabulary_markers` keeps the ones a model's vocabulary holds.
pub(crate) const FORMAT_MARKERS: &[&str] = &[
    "<|start|>",
    "<|message|>",
    "<|channel|>",
    "<|turn>",
    "<start_of_turn>",
    "<\u{ff5c}User\u{ff5c}>",
    "<\u{ff5c}Assistant\u{ff5c}>",
    "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>",
    "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>",
    "\u{ff5c}DSML\u{ff5c}",
    "[gMASK]",
    "<|start_of_role|>",
    "<|im_start|>",
    "<tool_call>",
    "<|start_header_id|>",
    "<|python_tag|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "[INST]",
    "[SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]",
    "[TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "[TOOL_CONTENT]",
];

/// The `FORMAT_MARKERS` a vocabulary holds, concatenated in `FORMAT_MARKERS` order. Empty
/// when it holds none.
pub(crate) fn vocabulary_markers<'a>(tokens: impl IntoIterator<Item = &'a str>) -> String {
    let held: std::collections::HashSet<&str> = tokens
        .into_iter()
        .filter(|t| FORMAT_MARKERS.contains(t))
        .collect();
    FORMAT_MARKERS
        .iter()
        .filter(|m| held.contains(*m))
        .copied()
        .collect()
}

/// A template fingerprint for a model that declares no chat template, chosen from the
/// format markers its vocabulary holds (`vocabulary_markers`). The fingerprint carries the
/// markers `format_chat_prompt` routes on; the first format whose markers the vocabulary
/// holds wins. `None` when the vocabulary holds no chat format's markers.
pub(crate) fn template_from_vocabulary(markers: &str) -> Option<String> {
    let holds = |needed: &[&str]| needed.iter().all(|m| markers.contains(m));
    const FORMATS: &[&[&str]] = &[
        &["<|start|>", "<|message|>", "<|channel|>"],
        &["<|turn>"],
        &["<start_of_turn>"],
        &["<\u{ff5c}User\u{ff5c}>", "<\u{ff5c}Assistant\u{ff5c}>"],
        &["[gMASK]"],
        &["<|start_of_role|>"],
        &["<|im_start|>"],
        &["<|start_header_id|>"],
        &["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
    ];
    if let Some(format) = FORMATS.iter().find(|f| holds(f)) {
        return Some(format.concat());
    }
    instruction_markers(markers)
}

/// The fingerprint of the bracket instruction format: every bracket marker the vocabulary
/// holds, which is what `format_mistral_tools` reads the system, call and result spelling
/// from. `None` when the vocabulary holds no `[INST]`.
pub(crate) fn instruction_markers(markers: &str) -> Option<String> {
    markers.contains("[INST]").then(|| {
        FORMAT_MARKERS
            .iter()
            .filter(|m| m.starts_with('[') && m.ends_with(']') && markers.contains(*m))
            .copied()
            .collect()
    })
}

/// Format chat messages into a prompt string using Mistral/Llama chat template.
/// Combines system message + conversation history into a single prompt.
/// Apply a model-specific chat template to messages.
/// Close the assistant turn with an empty thinking block when the caller asked for no
/// reasoning.
///
/// What `enable_thinking=false` renders to for the ChatML reasoning families: an empty
/// `<think></think>` right after the assistant opener, which the model reads as "the
/// thinking is already done" and answers directly. Applied only when the rendered prompt
/// really ends with that opener, so a non-reasoning template is left alone.
///
/// Here rather than in a handler because both the chat and the generate endpoints have to
/// honour the same request field, and the one that did not was silently reasoning anyway.
/// A `template` without a thinking slot gets no empty block: that model does not reason,
/// and it reads the closed block as a finished turn.
pub(crate) fn apply_thinking_preference(
    prompt: &mut String,
    thinking: Option<&str>,
    template: Option<&str>,
) {
    const OPENER: &str = "<|im_start|>assistant\n";
    const HARMONY_SYSTEM: &str = "<|start|>system<|message|>";
    // gpt-oss reads its effort from a `Reasoning:` line of the system turn and cannot
    // stop reasoning altogether: `disabled` becomes its lowest level.
    if let Some(at) = prompt.find(HARMONY_SYSTEM) {
        let level = match thinking {
            Some("low") | Some("medium") | Some("high") => thinking,
            Some("disabled") | Some("none") | Some("minimal") => Some("low"),
            _ => None,
        };
        if let Some(level) = level {
            let line = format!("Reasoning: {level}");
            let head = at + HARMONY_SYSTEM.len();
            if let Some(rel) = prompt[head..].find("Reasoning: ") {
                let start = head + rel;
                let end = prompt[start..]
                    .find('\n')
                    .map(|n| start + n)
                    .unwrap_or(prompt.len());
                prompt.replace_range(start..end, &line);
            } else {
                prompt.insert_str(head, &format!("{line}\n"));
            }
        }
        return;
    }
    const OPENED: &str = "<|im_start|>assistant\n<think>\n";
    if thinking == Some("disabled") && template.is_none_or(template_has_thinking) {
        // A template that opens the thinking block itself rendered it open; it is closed
        // empty, as the template renders with thinking off.
        if prompt.ends_with(OPENED) {
            prompt.truncate(prompt.len() - "<think>\n".len());
        }
        if prompt.ends_with(OPENER) {
            prompt.push_str("<think>\n\n</think>\n\n");
        }
    }
}

/// Whether a chat template has a place for reasoning. Go templates name the fields, Jinja
/// ones the variables.
pub(crate) fn template_has_thinking(template: &str) -> bool {
    template.contains(".Thinking")
        || template.contains("enable_thinking")
        || template.contains("reasoning_content")
}

/// The reasoning effort levels a request can name, lowest first.
pub(crate) const EFFORT_LEVELS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// The effort level `tmpl` is handed for a request that names `level`.
///
/// A template accepts a level when it renders a 1-message conversation with it.
/// An accepted `level` is kept.
/// A rejected one becomes the nearest accepted level above it, else the nearest below it.
/// `level` is kept when the template accepts no level: the probe then fails for another reason.
///
/// `None` when `level` is not in [`EFFORT_LEVELS`] or the template never reads
/// `reasoning_effort`.
pub(crate) fn template_effort(tmpl: &str, level: &str) -> Option<&'static str> {
    let at = EFFORT_LEVELS.iter().position(|l| *l == level)?;
    if !tmpl.contains("{%") || !tmpl.contains("reasoning_effort") {
        return None;
    }
    let probe = [Message::new(
        "user".to_string(),
        "Message of the probe.".to_string(),
    )];
    let accepts = |level: &str| {
        let mut variables = serde_json::Map::new();
        variables.insert("reasoning_effort".to_string(), serde_json::json!(level));
        render_jinja(tmpl, &probe, true, None, false, &variables).is_ok()
    };
    if accepts(EFFORT_LEVELS[at]) {
        return Some(EFFORT_LEVELS[at]);
    }
    let above = EFFORT_LEVELS[at + 1..].iter().copied();
    let below = EFFORT_LEVELS[..at].iter().rev().copied();
    let nearest = above.chain(below).find(|l| accepts(l));
    Some(nearest.unwrap_or(EFFORT_LEVELS[at]))
}

/// Renders the Go template of an Ollama modelfile for one exchange: the `.System`,
/// `.Prompt` and `.Response` fields, `if`/`else`/`end` on them, and the `-` trims.
/// `None` for any other construct - `range`, `with`, `.Messages`, functions - which a
/// caller then answers with the model's own template.
pub(crate) fn render_go_template(tmpl: &str, system: Option<&str>, prompt: &str) -> Option<String> {
    let field = |name: &str| -> Option<&str> {
        match name {
            ".System" => Some(system.unwrap_or("")),
            ".Prompt" => Some(prompt),
            ".Response" => Some(""),
            _ => None,
        }
    };
    let mut out = String::new();
    // Each `if` pushes whether its branch is live; `else` flips it; `end` pops.
    let mut live: Vec<bool> = Vec::new();
    let mut trim_next = false;
    let mut rest = tmpl;
    loop {
        let Some(open) = rest.find("{{") else {
            let tail = if trim_next { rest.trim_start() } else { rest };
            if live.iter().all(|&l| l) {
                out.push_str(tail);
            }
            break;
        };
        let text = &rest[..open];
        let text = if trim_next { text.trim_start() } else { text };
        let after = &rest[open + 2..];
        let close = after.find("}}")?;
        let mut action = after[..close].trim();
        let trim_before = action.starts_with('-');
        trim_next = action.ends_with('-');
        action = action.trim_start_matches('-').trim_end_matches('-').trim();
        let text = if trim_before { text.trim_end() } else { text };
        if live.iter().all(|&l| l) {
            out.push_str(text);
        }
        let emitting = live.iter().all(|&l| l);
        if let Some(cond) = action.strip_prefix("if ") {
            let value = field(cond.trim())?;
            live.push(!value.is_empty());
        } else if action == "else" {
            let last = live.last_mut()?;
            *last = !*last;
        } else if action == "end" {
            live.pop()?;
        } else if action.starts_with('.') {
            let value = field(action)?;
            if emitting {
                out.push_str(value);
            }
        } else {
            return None;
        }
        rest = &after[close + 2..];
    }
    if !live.is_empty() {
        return None;
    }
    Some(out)
}

/// Renders a Jinja chat template - the one the weights file carries under
/// `tokenizer.chat_template`, which is the upstream source of truth for every
/// packager rather than one distributor's wrapper.
///
/// Everything below this function recognises a template by a characteristic
/// token and reproduces its shape by hand, falling through to a generic
/// `[INST]` form when nothing matches. That approximation is why models whose
/// format nobody had fingerprinted closed their turn after a dozen tokens: we
/// held the right template and rendered something else. Evaluating it removes
/// the whole class instead of adding one more fingerprint per model that fails.
/// The Python string methods chat templates call on `message.content` and friends -
/// `startswith`, `split`, `rstrip` - which the template language does not carry. A
/// template that cannot call them renders nothing, and the model silently receives an
/// approximation of its own format.
/// The dict methods a chat template reaches for, on anything that is not a string.
///
/// Templates are written against Python dicts and call `keys`, `values`, `items` and
/// `get` on the tool schemas they are handed. minijinja has none of them, so a template
/// that walks a schema renders nothing and the model receives a reconstruction of its own
/// format instead.
/// JSON written the way the reference implementation writes it: a space after every
/// separator. That is what the templates were authored against, and compact output
/// tokenises the whole tool block differently.
fn spaced_json(v: &minijinja::Value) -> Result<String, minijinja::Error> {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, SpacedJson);
    serde::Serialize::serialize(v, &mut ser).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
    })?;
    String::from_utf8(out)
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
}

/// `tojson(indent=n)`, which the tool templates use to lay a schema out readably.
///
/// The filter took no keyword arguments, so every template that asked for an indent died on
/// "too many arguments" and the model was handed a reconstructed format instead of the one it
/// declares - visible only as a warning in the log. Four of the models here do that:
/// falcon3, granite3-moe, granite3.1-dense and llama3.2.
fn indented_json(v: &minijinja::Value, indent: usize) -> Result<String, minijinja::Error> {
    let pad = " ".repeat(indent);
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(
        &mut out,
        serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes()),
    );
    serde::Serialize::serialize(v, &mut ser).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
    })?;
    String::from_utf8(out)
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
}

/// Removes the `{% generation %}` ... `{% endgeneration %}` pair, a Hugging Face extension
/// that marks the assistant's span so training can mask it. The pair renders to nothing,
/// and minijinja has no such tag: a template that carries it - smollm3 does - did not parse
/// at all, and the model was handed a reconstructed format with only a warning to show for
/// it. The reference renderer treats the pair as transparent, and so does this.
fn strip_generation_tags(tmpl: &str) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let mut rest = tmpl;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else {
            break;
        };
        let tag = &rest[start..start + len + 2];
        let inner = tag
            .trim_start_matches("{%")
            .trim_end_matches("%}")
            .trim_matches(|c: char| c == '-' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if inner != "generation" && inner != "endgeneration" {
            out.push_str(tag);
        }
        rest = &rest[start + len + 2..];
    }
    out.push_str(rest);
    out
}

/// A space after every separator, and nothing else changed.
struct SpacedJson;

impl serde_json::ser::Formatter for SpacedJson {
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
}

fn python_mapping_methods(
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> Result<minijinja::Value, minijinja::Error> {
    use minijinja::{Error, ErrorKind, Value};
    let pairs = || -> Result<Vec<(Value, Value)>, Error> {
        let mut out = Vec::new();
        for key in value.try_iter()? {
            let item = value.get_item(&key)?;
            out.push((key, item));
        }
        Ok(out)
    };
    Ok(match method {
        "keys" => Value::from(value.try_iter()?.collect::<Vec<_>>()),
        "values" => Value::from(pairs()?.into_iter().map(|(_, v)| v).collect::<Vec<_>>()),
        "items" => Value::from(
            pairs()?
                .into_iter()
                .map(|(k, v)| Value::from(vec![k, v]))
                .collect::<Vec<_>>(),
        ),
        // Python returns the default, or None, rather than raising.
        "get" => {
            let key = args.first().cloned().unwrap_or_default();
            match value.get_item(&key) {
                Ok(v) if !v.is_undefined() => v,
                _ => args.get(1).cloned().unwrap_or_default(),
            }
        }
        _ => {
            return Err(Error::new(
                ErrorKind::UnknownMethod,
                format!("{} has no method named {method}", value.kind()),
            ))
        }
    })
}

fn python_string_methods(
    _state: &minijinja::State,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> Result<minijinja::Value, minijinja::Error> {
    use minijinja::{Error, ErrorKind, Value};
    let Some(s) = value.as_str() else {
        return python_mapping_methods(value, method, args);
    };
    let text = |i: usize| -> Result<&str, Error> {
        args.get(i).and_then(Value::as_str).ok_or_else(|| {
            Error::new(
                ErrorKind::MissingArgument,
                format!("{method}: argument {} must be a string", i + 1),
            )
        })
    };
    let chars = |i: usize| args.get(i).and_then(Value::as_str);
    // Python strips whitespace without an argument, any of the given characters with one.
    let cut = |c: char| match chars(0) {
        Some(set) => set.contains(c),
        None => c.is_whitespace(),
    };
    Ok(match method {
        "startswith" => Value::from(s.starts_with(text(0)?)),
        "endswith" => Value::from(s.ends_with(text(0)?)),
        "strip" => Value::from(s.trim_matches(cut)),
        "lstrip" => Value::from(s.trim_start_matches(cut)),
        "rstrip" => Value::from(s.trim_end_matches(cut)),
        "lower" => Value::from(s.to_lowercase()),
        "upper" => Value::from(s.to_uppercase()),
        "replace" => Value::from(s.replace(text(0)?, text(1)?)),
        "find" => Value::from(s.find(text(0)?).map(|i| i as i64).unwrap_or(-1)),
        "count" => Value::from(s.matches(text(0)?).count()),
        "split" => {
            let limit = args.get(1).and_then(|v| i64::try_from(v.clone()).ok());
            let parts: Vec<Value> = match (chars(0), limit) {
                (Some(sep), Some(n)) if n >= 0 => {
                    s.splitn(n as usize + 1, sep).map(Value::from).collect()
                }
                (Some(sep), _) => s.split(sep).map(Value::from).collect(),
                (None, _) => s.split_whitespace().map(Value::from).collect(),
            };
            Value::from(parts)
        }
        "join" => {
            let items: Result<Vec<String>, Error> = args
                .first()
                .ok_or_else(|| Error::new(ErrorKind::MissingArgument, "join: nothing to join"))?
                .try_iter()?
                .map(|v| Ok(v.to_string()))
                .collect();
            Value::from(items?.join(s))
        }
        _ => {
            return Err(Error::new(
                ErrorKind::UnknownMethod,
                format!("string has no method named {method}"),
            ))
        }
    })
}

/// Whether a system or developer message follows a conversation turn.
fn has_late_system(messages: &[Message]) -> bool {
    let is_system = |m: &Message| m.role == "system" || m.role == "developer";
    let lead = messages.iter().take_while(|m| is_system(m)).count();
    messages[lead..].iter().any(is_system)
}

/// How a chat template is rendered beyond the conversation: whether it opens the assistant's
/// turn, whether the last message is continued rather than closed, and the variables a request
/// hands the template (vLLM's `chat_template_kwargs` and `documents`).
#[derive(Debug, Clone)]
pub(crate) struct TemplateOptions {
    pub add_generation_prompt: bool,
    pub continue_final_message: bool,
    pub variables: serde_json::Map<String, serde_json::Value>,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            continue_final_message: false,
            variables: serde_json::Map::new(),
        }
    }
}

#[cfg(test)]
fn render_jinja_template(
    tmpl: &str,
    messages: &[Message],
    add_generation_prompt: bool,
    tools: Option<&[Tool]>,
    thinking_off: bool,
) -> Option<String> {
    render_jinja_template_with(
        tmpl,
        messages,
        add_generation_prompt,
        tools,
        thinking_off,
        &serde_json::Map::new(),
    )
}

/// [`render_jinja_template`] with `variables` in the template's context; a variable the
/// render sets itself keeps the render's value.
fn render_jinja_template_with(
    tmpl: &str,
    messages: &[Message],
    add_generation_prompt: bool,
    tools: Option<&[Tool]>,
    thinking_off: bool,
    variables: &serde_json::Map<String, serde_json::Value>,
) -> Option<String> {
    render_jinja(
        tmpl,
        messages,
        add_generation_prompt,
        tools,
        thinking_off,
        variables,
    )
    .map_err(|why| tracing::warn!("{}", why.warning))
    .ok()
}

/// The text after the content of an assistant turn that ends a conversation, as a Jinja
/// template renders it: the markers the model writes to close its turn.
///
/// A render that fails after the content keeps the text written up to the failure.
/// `None` when the template is not Jinja or never writes the content.
pub(crate) fn assistant_turn_close(tmpl: &str) -> Option<String> {
    const REPLY: &str = "Reply of the probe.";
    if !tmpl.contains("{%") {
        return None;
    }
    let messages = [
        Message::new("user".to_string(), "Question of the probe.".to_string()),
        Message::new("assistant".to_string(), REPLY.to_string()),
    ];
    let rendered = render_jinja(tmpl, &messages, false, None, true, &serde_json::Map::new())
        .unwrap_or_else(|unrendered| unrendered.partial);
    let (_, after) = rendered.rsplit_once(REPLY)?;
    Some(after.to_string())
}

/// The text a Jinja template writes between the reasoning of an assistant turn and its answer,
/// when that text closes a `<think>` block.
///
/// It is read from the template's own render of a turn that carries both.
/// `None` when the template is not Jinja, does not render the reasoning, or writes no
/// `</think>` between the 2.
pub(crate) fn reasoning_close(tmpl: &str) -> Option<String> {
    const THOUGHT: &str = "Reasoning of the probe.";
    const REPLY: &str = "Reply of the probe.";
    if !tmpl.contains("{%") {
        return None;
    }
    let mut reply = Message::new("assistant".to_string(), REPLY.to_string());
    reply.reasoning_content = Some(THOUGHT.to_string());
    let messages = [
        Message::new("user".to_string(), "Question of the probe.".to_string()),
        reply,
    ];
    let variables = serde_json::Map::new();
    let rendered = render_jinja(tmpl, &messages, false, None, false, &variables).ok()?;
    let (_, after) = rendered.rsplit_once(THOUGHT)?;
    let (between, _) = after.split_once(REPLY)?;
    let (_, close) = crate::api::thinking::REASONING_BLOCKS[0];
    between.contains(close).then(|| between.to_string())
}

/// A render that failed.
struct Unrendered {
    /// What a caller that falls back logs.
    warning: String,
    /// The text written before the failure.
    partial: String,
}

impl Unrendered {
    fn before_any_text(warning: String) -> Self {
        Self {
            warning,
            partial: String::new(),
        }
    }
}

/// Renders `tmpl` over `messages`.
fn render_jinja(
    tmpl: &str,
    messages: &[Message],
    add_generation_prompt: bool,
    tools: Option<&[Tool]>,
    thinking_off: bool,
    variables: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, Unrendered> {
    use minijinja::{context, Environment, Value};
    let lifted;
    let messages = if has_late_system(messages) {
        lifted = crate::api::types::lead_system_messages(messages.to_vec());
        &lifted[..]
    } else {
        messages
    };
    // Declared before the environment so the borrow outlives every use of it.
    let stripped = strip_generation_tags(tmpl);
    let tmpl: &str = &stripped;
    // Messages go in whole: a tool-using template reads `tool_calls`, `tool_call_id`
    // and `name` off them, with the call's arguments as an object, the way the
    // upstream templates were written against.
    let msgs: Vec<Value> = messages
        .iter()
        .map(|m| {
            let mut obj = serde_json::json!({"role": m.role, "content": m.content});
            if let Some(calls) = m.tool_calls.as_ref() {
                let calls: Vec<serde_json::Value> = calls
                    .iter()
                    .map(|c| {
                        let name = c
                            .function
                            .as_ref()
                            .map(|f| f.name.clone())
                            .unwrap_or_default();
                        let raw = c
                            .function
                            .as_ref()
                            .and_then(|f| f.arguments.clone())
                            .unwrap_or_default();
                        let arguments = serde_json::from_str::<serde_json::Value>(&raw)
                            .unwrap_or(serde_json::Value::String(raw));
                        serde_json::json!({
                            "id": c.id,
                            "type": c.r#type,
                            "function": {"name": name, "arguments": arguments},
                            "name": name,
                            "arguments": arguments,
                        })
                    })
                    .collect();
                obj["tool_calls"] = serde_json::Value::Array(calls);
            }
            if let Some(id) = m.tool_call_id.as_ref() {
                obj["tool_call_id"] = serde_json::json!(id);
            }
            if let Some(n) = m.name.as_ref() {
                obj["name"] = serde_json::json!(n);
            }
            // A template that keeps the model's reasoning reads it off the message.
            // The OpenAI surface sends it as `reasoning_content`, the Ollama one as `thinking`.
            if let Some(r) = m
                .reasoning_content
                .as_ref()
                .or(m.thinking.as_ref())
                .filter(|r| !r.is_empty())
            {
                obj["reasoning_content"] = serde_json::json!(r);
            }
            Value::from_serialize(obj)
        })
        .collect();
    let tools_value: Option<Value> = tools.map(|t| {
        Value::from_serialize(
            t.iter()
                .map(|tool| {
                    serde_json::json!({
                        "type": tool.r#type,
                        "function": {
                            "name": tool.function.as_ref().map(|f| f.name.clone()),
                            "description": tool.function.as_ref().and_then(|f| f.description.clone()),
                            "parameters": tool.function.as_ref().and_then(|f| f.parameters.clone()),
                        }
                    })
                })
                .collect::<Vec<_>>(),
        )
    });
    let mut env = Environment::new();
    // The whitespace rules a chat template is written against: a block tag drops the
    // newline after it and the indentation before it.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(python_string_methods);
    // Chat templates call this to reject malformed conversations. Without it the
    // render fails outright, so map it to an error the caller turns into a
    // fallback rather than a panic.
    // Functions and methods these templates reach for that minijinja does not
    // ship. Each was named by the fallback log rather than guessed: a template
    // that cannot call them renders nothing and the model silently receives an
    // approximation of its own format.
    // Templates serialise a schema fragment straight into the prompt with it. Without
    // it the tool block renders nothing.
    env.add_filter(
        "tojson",
        |v: minijinja::Value, opts: minijinja::value::Kwargs| -> Result<String, minijinja::Error> {
            let indent: Option<usize> = opts.get("indent")?;
            opts.assert_all_used()?;
            match indent {
                Some(n) => indented_json(&v, n),
                None => spaced_json(&v),
            }
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        // The templates use it to stamp a date into the system prompt. The exact
        // day does not change the model's behaviour, and reading the clock here
        // would make a prompt - and therefore a greedy answer - depend on when it
        // was sent, which no test could then reproduce.
        let _ = fmt;
        "01 Jan 2025".to_string()
    });
    env.add_filter("startswith", |s: String, prefix: String| {
        s.starts_with(&prefix)
    });
    env.add_filter(
        "get",
        |m: minijinja::Value, key: String| -> minijinja::Value {
            m.get_item(&minijinja::Value::from(key)).unwrap_or_default()
        },
    );
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    if let Err(e) = env.add_template("chat", tmpl) {
        return Err(Unrendered::before_any_text(format!(
            "chat template does not parse ({e}); falling back to a reconstructed \
                        format, which is an approximation of what the model asked for"
        )));
    }
    let t = match env.get_template("chat") {
        Ok(t) => t,
        Err(e) => {
            return Err(Unrendered::before_any_text(format!(
                "chat template vanished after parsing ({e}); falling back"
            )));
        }
    };
    // Undefined rather than none when there are no tools. Every template guards with
    // `if not tools is defined`, and a none that is defined walks straight past that
    // guard into `tools | length`, which is where the render dies.
    let tools_value = tools_value.unwrap_or(Value::UNDEFINED);
    // False when the caller turned thinking off: reasoning templates render their own closed
    // thinking block for it.
    //
    // Undefined otherwise, with tools or without: the template applies its own default, or a
    // value the caller set in `variables`.
    let enable_thinking = if thinking_off {
        Value::from(false)
    } else {
        Value::UNDEFINED
    };
    let mut written: Vec<u8> = Vec::new();
    let rendered = t.render_captured_to(
        context! {
            messages => msgs,
            add_generation_prompt => add_generation_prompt,
            tools => tools_value,
            enable_thinking => enable_thinking,
            ..Value::from_serialize(variables)
        },
        &mut written,
    );
    let text = String::from_utf8_lossy(&written).into_owned();
    match rendered {
        Ok(_) => Ok(text),
        Err(e) => {
            // Silence here is the defect this reports. A template that fails to
            // render sends the model a hand-rolled approximation instead of the
            // format it declared, and the only visible symptom is an answer that
            // stops after a few tokens - which reads as a model quirk, not a bug.
            Err(Unrendered {
                warning: format!(
                    "chat template failed to render ({e}); falling back to a \
                            reconstructed format - the model will receive something \
                            other than the format it declares"
                ),
                partial: text,
            })
        }
    }
}

/// Detects the template format from characteristic tokens and applies it.
/// Falls back to a generic Llama-style format if no template is provided.
/// Whether a Jinja template renders tools itself, so a conversation with tools can be
/// given to it whole instead of flattened into text.
pub(crate) fn template_takes_tools(template: Option<&str>) -> bool {
    template.is_some_and(|t| t.contains("{%") && t.contains("tools"))
}

/// Whether a template is written in the Mistral instruction format that carries tools and
/// their results in its own markers.
pub(crate) fn template_is_mistral_tools(template: Option<&str>) -> bool {
    template.is_some_and(|t| t.contains("[AVAILABLE_TOOLS]") || t.contains("[SYSTEM_PROMPT]"))
}

/// A conversation in the Mistral instruction format, written the way the model's own
/// template writes it: which markers it uses and how a call and a result are spelled are
/// read from `tmpl`.
///
/// The system turn goes in `[SYSTEM_PROMPT]` when the template has that marker and before
/// the last user message otherwise; the tools, as a JSON array, go in `[AVAILABLE_TOOLS]`
/// before the last user message; an assistant call is `[TOOL_CALLS]name[CALL_ID]i[ARGS]{..}`,
/// `[TOOL_CALLS]name[ARGS]{..}` or a `[TOOL_CALLS]` JSON list, as the template spells it.
pub(crate) fn format_mistral_tools(
    messages: &[Message],
    tmpl: &str,
    tools: Option<&[crate::api::types::Tool]>,
) -> String {
    let system_block = tmpl.contains("[SYSTEM_PROMPT]");
    let call_ids = tmpl.contains("[CALL_ID]");
    let named_args = tmpl.contains("[ARGS]");
    let tool_content = tmpl.contains("[TOOL_CONTENT]");
    let last_user = messages.iter().rposition(|m| m.role == "user");
    let system: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.as_str())
        .collect();
    let mut out = String::new();
    for (i, m) in messages.iter().enumerate() {
        let last = i + 1 == messages.len();
        match m.role.as_str() {
            "system" | "developer" => {
                if system_block {
                    out.push_str(&format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", m.content));
                }
            }
            "user" => {
                if Some(i) == last_user {
                    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
                        let json = serde_json::to_string(tools).unwrap_or_else(|_| "[]".into());
                        out.push_str(&format!("[AVAILABLE_TOOLS]{json}[/AVAILABLE_TOOLS]"));
                    }
                }
                if !system_block && Some(i) == last_user && !system.is_empty() {
                    out.push_str(&format!(
                        "[INST]{}\n\n{}[/INST]",
                        system.join("\n\n"),
                        m.content
                    ));
                } else {
                    out.push_str(&format!("[INST]{}[/INST]", m.content));
                }
            }
            "assistant" => {
                out.push_str(&m.content);
                let calls: Vec<(&str, &str)> = m
                    .tool_calls
                    .iter()
                    .flatten()
                    .filter_map(|c| c.function.as_ref())
                    .map(|f| (f.name.as_str(), f.arguments.as_deref().unwrap_or("{}")))
                    .collect();
                if !calls.is_empty() {
                    if named_args {
                        for (j, (name, args)) in calls.iter().enumerate() {
                            if call_ids {
                                out.push_str(&format!(
                                    "[TOOL_CALLS]{name}[CALL_ID]{j}[ARGS]{args}"
                                ));
                            } else {
                                out.push_str(&format!("[TOOL_CALLS]{name}[ARGS]{args}"));
                            }
                        }
                    } else {
                        let list: Vec<String> = calls
                            .iter()
                            .map(|(name, args)| {
                                format!("{{\"name\": \"{name}\", \"arguments\": {args}}}")
                            })
                            .collect();
                        out.push_str(&format!("[TOOL_CALLS][{}]", list.join(", ")));
                    }
                }
                if !last {
                    out.push_str("</s>");
                }
            }
            "tool" | "function" => {
                if tool_content {
                    out.push_str(&format!(
                        "[TOOL_RESULTS]0[TOOL_CONTENT]{}[/TOOL_RESULTS]",
                        m.content
                    ));
                } else {
                    out.push_str(&format!(
                        "[TOOL_RESULTS]{{\"content\": {}}}[/TOOL_RESULTS]",
                        m.content
                    ));
                }
            }
            _ => {}
        }
    }
    out
}

/// `format_chat_prompt` with the tools handed to a template that renders them, rendered with
/// `opts`, with `enable_thinking` false when `thinking_off`.
pub(crate) fn format_chat_prompt_with_tools_opts(
    messages: &[Message],
    template: Option<&str>,
    tools: &[Tool],
    thinking_off: bool,
    opts: &TemplateOptions,
) -> String {
    if let Some(tmpl) = template {
        if template_takes_tools(Some(tmpl)) {
            if let Some(rendered) = render_jinja_template_with(
                tmpl,
                messages,
                opts.add_generation_prompt,
                Some(tools),
                thinking_off,
                &opts.variables,
            ) {
                return rendered;
            }
        }
    }
    format_chat_prompt_opts(messages, template, thinking_off, opts)
}

#[cfg(test)]
pub(crate) fn format_chat_prompt(messages: &[Message], template: Option<&str>) -> String {
    format_chat_prompt_thinking(messages, template, false)
}

/// `format_chat_prompt` with `enable_thinking` false for a Jinja template when
/// `thinking_off`, so the template renders its own form of a turn without reasoning.
pub(crate) fn format_chat_prompt_thinking(
    messages: &[Message],
    template: Option<&str>,
    thinking_off: bool,
) -> String {
    format_chat_prompt_opts(
        messages,
        template,
        thinking_off,
        &TemplateOptions::default(),
    )
}

/// [`format_chat_prompt_thinking`] rendered with `opts`. The formats written here rather than
/// by a Jinja template always open the assistant's turn.
pub(crate) fn format_chat_prompt_opts(
    messages: &[Message],
    template: Option<&str>,
    thinking_off: bool,
    opts: &TemplateOptions,
) -> String {
    // Extract system prompt and last user message for legacy templates
    let system = messages
        .iter()
        .find(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .unwrap_or("");
    let prompt = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");

    if let Some(tmpl) = template {
        // A Jinja template is the model's own statement of its format, so
        // evaluate it rather than pattern-match it. `{%` is the discriminator:
        // Jinja has statement blocks, the Go templates a distributor wraps its
        // models in do not.
        if tmpl.contains("{%") {
            if let Some(rendered) = render_jinja_template_with(
                tmpl,
                messages,
                opts.add_generation_prompt,
                None,
                thinking_off,
                &opts.variables,
            ) {
                return rendered;
            }
        }
        if template_is_mistral_tools(Some(tmpl)) {
            return format_mistral_tools(messages, tmpl, None);
        }
        // Detect template type from characteristic tokens
        if tmpl.contains("<|im_start|>") {
            // ChatML: Qwen, InternLM, SmolLM, StableLM
            return format_chatml(messages);
        } else if tmpl.contains("<|turn>") {
            // gemma4:26b Harmony-style vocab
            return format_gemma_harmony(messages);
        } else if tmpl.contains("<start_of_turn>") {
            // Gemma
            return format_gemma(messages);
        } else if tmpl.contains("<|system|>") && tmpl.contains("<|end|>") {
            // Phi
            return format_phi(messages);
        } else if tmpl.contains("[gMASK]") {
            // GLM4
            return format_glm4(system, prompt);
        } else if tmpl.contains("<｜User｜>") || tmpl.contains("<｜Assistant｜>") {
            // DeepSeek (R1, V3): unicode pipe tokens
            return format_deepseek(messages);
        } else if tmpl.contains("Question:") && tmpl.contains("Answer:") {
            // Moondream-style "Question: ... Answer:" template. Matches the
            // Ollama moondream manifest template exactly:
            //   {{ if .Prompt }} Question: {{ .Prompt }}\n\n{{ end }} Answer: {{ .Response }}
            // The default [INST] fallback produces gibberish on phi2-base
            // (moondream's LM) because base phi2 wasn't taught the chat
            // markers - so this branch is required for coherent captioning.
            return format_moondream_qa(messages);
        } else if tmpl.contains("<|start_header_id|>") {
            // Llama 3.x: a header block per turn. Without this branch the declared
            // template matches nothing and the message falls through to the [INST]
            // default below - which is Llama 2's format, from a different family. The
            // model then echoes the markers it was never taught into its own answer.
            return format_llama3(messages);
        } else if tmpl.contains("<|start|>") && tmpl.contains("<|message|>") {
            // OpenAI Harmony (gpt-oss): `<|start|>{role}<|message|>{content}<|end|>` turns.
            return format_openai_harmony(messages);
        } else if tmpl.contains("<|start_of_role|>") {
            // IBM Granite 3.x: <|start_of_role|>{role}<|end_of_role|>{content}
            // <|end_of_text|> per turn, then an assistant role opener. The default
            // [INST] fallback feeds Granite alien tokens: the 1B MoE degenerates to
            // garbage (echoes [/INST]); the larger dense model tolerates it but still
            // drifts from the reference.
            return format_granite(messages);
        }
        // If template doesn't match known patterns, fall through to default
    }

    // Default: Llama/Mistral [INST] format
    let mut out = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => {}
            // OpenAI's "developer" role (o1-mini and later) is
            // semantically a system-prompt extension. Fold its content
            // into the next user turn the same way the legacy system
            // prefix works.
            "developer" => {}
            "user" => {
                if system.is_empty() || !out.is_empty() {
                    out.push_str(&format!("[INST] {} [/INST]", msg.content));
                } else {
                    out.push_str(&format!("[INST] {}\n\n{} [/INST]", system, msg.content));
                }
            }
            "assistant" => out.push_str(&msg.content),
            // tool / function call results - fold as a user-turn so
            // the content reaches the model instead of being silently
            // dropped. Tag the role so the model sees it as observed
            // tool output rather than user input.
            other => {
                out.push_str(&format!("[INST] ({other}) {} [/INST]", msg.content));
            }
        }
    }
    if out.is_empty() {
        prompt.to_string()
    } else {
        out
    }
}

/// ChatML format: <|im_start|>role\ncontent<|im_end|>
/// IBM Granite 3.x chat format:
///   <|start_of_role|>{role}<|end_of_role|>{content}<|end_of_text|>\n   (per turn)
///   <|start_of_role|>assistant<|end_of_role|>                           (generation opener)
/// The final assistant turn (if any) is a continuation: no closing token, no opener.
/// `tool` maps to `tool_response`, `developer` folds into `system`.
/// Llama 3.x: `<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>`,
/// closed by an empty assistant header the model continues from.
///
/// The opening `<|begin_of_text|>` is left to the tokenizer, which adds it.
fn format_llama3(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = match msg.role.as_str() {
            "developer" => "system",
            "tool" => "ipython",
            r => r,
        };
        out.push_str("<|start_header_id|>");
        out.push_str(role);
        out.push_str("<|end_header_id|>\n\n");
        out.push_str(msg.content.trim());
        out.push_str("<|eot_id|>");
    }
    if messages
        .last()
        .map(|m| m.role != "assistant")
        .unwrap_or(true)
    {
        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    out
}

fn format_granite(messages: &[Message]) -> String {
    let mut out = String::new();
    let last = messages.len().saturating_sub(1);
    for (i, msg) in messages.iter().enumerate() {
        let role = match msg.role.as_str() {
            "tool" => "tool_response",
            "developer" => "system",
            r => r,
        };
        out.push_str("<|start_of_role|>");
        out.push_str(role);
        out.push_str("<|end_of_role|>");
        out.push_str(&msg.content);
        if !(i == last && role == "assistant") {
            out.push_str("<|end_of_text|>\n");
        }
    }
    if messages
        .last()
        .map(|m| m.role != "assistant")
        .unwrap_or(true)
    {
        out.push_str("<|start_of_role|>assistant<|end_of_role|>");
    }
    out
}

fn format_chatml(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Gemma format: <start_of_turn>user\ncontent<end_of_turn>
fn format_gemma(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            "user"
        };
        out.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            role, msg.content
        ));
    }
    out.push_str("<start_of_turn>model\n");
    out
}

/// gemma4:26b Harmony format: <|turn>role<turn|>content<|turn>model<turn|>
/// Vocab has asymmetric delimiters (id=105 `<|turn>` opens, id=106 `<turn|>`
/// closes). Verified empirically: `<|turn>user<turn|>What is 2+2?<|turn>model<turn|>`
/// -> clean English completion. Bare prompts -> degenerate HTML (matches Ollama).
/// OpenAI Harmony, as gpt-oss reads it: a system turn carrying the reasoning level (the
/// line `apply_thinking_preference` rewrites), the caller's instructions as a developer
/// turn, one `<|start|>{role}<|message|>{content}<|end|>` per message, then the assistant
/// opener the model continues from.
fn format_openai_harmony(messages: &[Message]) -> String {
    format_harmony(messages, None)
}

/// Whether a template is written in OpenAI's Harmony turn format.
pub(crate) fn template_is_harmony(template: Option<&str>) -> bool {
    template.is_some_and(|t| t.contains("<|start|>") && t.contains("<|message|>"))
}

/// A JSON-schema type as the TypeScript a Harmony tool section declares it with.
fn harmony_ts_type(schema: &serde_json::Value) -> String {
    use serde_json::Value;
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        return values
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join(" | ");
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("string") => "string".into(),
        Some("number") | Some("integer") => "number".into(),
        Some("boolean") => "boolean".into(),
        Some("array") => format!(
            "{}[]",
            schema.get("items").map_or("any".into(), harmony_ts_type)
        ),
        Some("object") => {
            let required: Vec<&str> = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|r| r.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let fields: Vec<String> = schema
                .get("properties")
                .and_then(Value::as_object)
                .map(|props| {
                    props
                        .iter()
                        .map(|(k, v)| {
                            let opt = if required.contains(&k.as_str()) {
                                ""
                            } else {
                                "?"
                            };
                            format!("{k}{opt}: {}", harmony_ts_type(v))
                        })
                        .collect()
                })
                .unwrap_or_default();
            format!("{{ {} }}", fields.join(", "))
        }
        _ => "any".into(),
    }
}

/// The `# Tools` section of a Harmony developer message: each function as a TypeScript
/// type in the `functions` namespace, its description and its parameters' as comments.
fn harmony_tools_section(tools: &[crate::api::types::Tool]) -> String {
    use serde_json::Value;
    let mut out = String::from("# Tools\n\n## functions\n\nnamespace functions {\n\n");
    for f in tools.iter().filter_map(|t| t.function.as_ref()) {
        if let Some(d) = f.description.as_deref().filter(|d| !d.is_empty()) {
            out.push_str(&format!("// {d}\n"));
        }
        let props = f
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
            .filter(|p| !p.is_empty());
        let Some(props) = props else {
            out.push_str(&format!("type {} = () => any;\n\n", f.name));
            continue;
        };
        let required: Vec<&str> = f
            .parameters
            .as_ref()
            .and_then(|p| p.get("required"))
            .and_then(Value::as_array)
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        out.push_str(&format!("type {} = (_: {{\n", f.name));
        for (k, v) in props {
            if let Some(d) = v.get("description").and_then(Value::as_str) {
                out.push_str(&format!("// {d}\n"));
            }
            let opt = if required.contains(&k.as_str()) {
                ""
            } else {
                "?"
            };
            out.push_str(&format!("{k}{opt}: {},\n", harmony_ts_type(v)));
        }
        out.push_str("}) => any;\n\n");
    }
    out.push_str("} // namespace functions");
    out
}

/// A conversation in OpenAI's Harmony format: a system turn naming the channels, a
/// developer turn with the instructions and the tools, prior calls on the commentary
/// channel addressed to their function, results from that function back to the assistant,
/// prior answers on the final channel, then an open assistant turn.
pub(crate) fn format_harmony(
    messages: &[Message],
    tools: Option<&[crate::api::types::Tool]>,
) -> String {
    let tools = tools.filter(|t| !t.is_empty());
    let mut out = String::from(
        "<|start|>system<|message|>Reasoning: medium\n\n# Valid channels: analysis, \
         commentary, final. Channel must be included for every message.",
    );
    if tools.is_some() {
        out.push_str("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    out.push_str("<|end|>");
    let instructions: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.as_str())
        .filter(|c| !c.is_empty())
        .collect();
    if !instructions.is_empty() || tools.is_some() {
        out.push_str("<|start|>developer<|message|>");
        if !instructions.is_empty() {
            out.push_str(&format!("# Instructions\n\n{}", instructions.join("\n\n")));
            if tools.is_some() {
                out.push_str("\n\n");
            }
        }
        if let Some(tools) = tools {
            out.push_str(&harmony_tools_section(tools));
        }
        out.push_str("<|end|>");
    }
    // The function each result answers: by call id when the client sends one, else the
    // calls in order.
    let mut pending: Vec<(Option<String>, String)> = Vec::new();
    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {}
            "assistant" => {
                if !m.content.is_empty() {
                    out.push_str(&format!(
                        "<|start|>assistant<|channel|>final<|message|>{}<|end|>",
                        m.content
                    ));
                }
                for c in m.tool_calls.iter().flatten() {
                    let Some(f) = c.function.as_ref() else {
                        continue;
                    };
                    out.push_str(&format!(
                        "<|start|>assistant<|channel|>commentary to=functions.{} \
                         <|constrain|>json<|message|>{}<|call|>",
                        f.name,
                        f.arguments.as_deref().unwrap_or("{}")
                    ));
                    pending.push((Some(c.id.clone()), f.name.clone()));
                }
            }
            "tool" | "function" => {
                let at = m
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| pending.iter().position(|(p, _)| p.as_ref() == Some(id)))
                    .or(if pending.is_empty() { None } else { Some(0) });
                let name = match at {
                    Some(i) => pending.remove(i).1,
                    None => m.name.clone().unwrap_or_default(),
                };
                out.push_str(&format!(
                    "<|start|>functions.{name} to=assistant<|channel|>commentary<|message|>{}<|end|>",
                    m.content
                ));
            }
            _ => out.push_str(&format!("<|start|>user<|message|>{}<|end|>", m.content)),
        }
    }
    out.push_str("<|start|>assistant");
    out
}

fn format_gemma_harmony(messages: &[Message]) -> String {
    // gemma4: id=105 `<|turn>` opens a turn, id=106 `<turn|>` closes it.
    // Per the model's own GGUF chat_template (Jinja), the structure is
    //   <|turn>{role}\n{content}<turn|>\n
    // repeated per message, then `<|turn>model\n` to open generation.
    // The earlier "<|turn>{role}<turn|>{content}" form (content OUTSIDE the
    // turn, no newlines) was malformed - it orphaned the user text between
    // turns and produced incoherent output on gemma4:12b. roles: user stays
    // `user`, assistant -> `model`, system stays `system`.
    let mut out = String::new();
    for msg in messages {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        out.push_str(&format!("<|turn>{}\n{}<turn|>\n", role, msg.content));
    }
    out.push_str("<|turn>model\n");
    out
}

/// Moondream Q/A format: ` Question: <prompt>\n\n Answer: `
/// Exact byte layout from the Ollama moondream manifest template (leading
/// space before "Question:" and "Answer:" included).
fn format_moondream_qa(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        match msg.role.as_str() {
            // No explicit system role in moondream's template - fold into
            // the question text so the LM still sees it.
            "system" | "developer" => {
                if !msg.content.is_empty() {
                    out.push_str(&format!(" Question: {}\n\n Answer: \n", msg.content));
                }
            }
            "user" => {
                out.push_str(&format!(" Question: {}\n\n Answer: ", msg.content));
            }
            "assistant" => {
                out.push_str(&msg.content);
                out.push('\n');
            }
            other => {
                out.push_str(&format!(
                    " Question: ({other}) {}\n\n Answer: ",
                    msg.content
                ));
            }
        }
    }
    if out.is_empty() {
        // Caller passed empty messages - leave a bare "Answer:" so the
        // model still sees the prompt-completion marker. Avoids producing
        // an empty string that downstream code might treat as a load-only
        // request.
        " Answer: ".to_string()
    } else {
        out
    }
}

/// Phi format: <|system|>\ncontent<|end|>\n<|user|>\ncontent<|end|>\n<|assistant|>
fn format_phi(messages: &[Message]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&format!("<|{}|>\n{}<|end|>\n", msg.role, msg.content));
    }
    out.push_str("<|assistant|>\n");
    out
}

/// GLM4 format: `[gMASK]<sop><|system|>\ncontent<|user|>\ncontent<|assistant|>`
fn format_glm4(system: &str, prompt: &str) -> String {
    let mut out = "[gMASK]<sop>".to_string();
    if !system.is_empty() {
        out.push_str(&format!("<|system|>\n{}", system));
    }
    out.push_str(&format!("<|user|>\n{}<|assistant|>\n", prompt));
    out
}

/// DeepSeek format (R1/V3): <｜User｜>content<｜Assistant｜>content<｜end▁of▁sentence｜>
/// System prompt is prepended verbatim before the first user turn.
fn format_deepseek(messages: &[Message]) -> String {
    let mut out = String::new();
    // System prompt first (no special tokens around it)
    // OpenAI's `developer` role is a system-prompt extension; append
    // its content alongside any system message before the first user
    // turn (DeepSeek folds both into the prefix the same way).
    if let Some(sys) = messages.iter().find(|m| m.role == "system") {
        out.push_str(&sys.content);
    }
    for dev in messages.iter().filter(|m| m.role == "developer") {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&dev.content);
    }
    let non_system: Vec<&Message> = messages
        .iter()
        .filter(|m| m.role != "system" && m.role != "developer")
        .collect();
    let last_idx = non_system.len().saturating_sub(1);
    for (i, msg) in non_system.iter().enumerate() {
        match msg.role.as_str() {
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(&msg.content);
            }
            "assistant" => {
                out.push_str("<｜Assistant｜>");
                out.push_str(&msg.content);
                if i != last_idx {
                    out.push_str("<｜end▁of▁sentence｜>");
                }
            }
            // tool / function: surface as user-turn observed output
            // rather than silently dropping. Tag the role inline so
            // the model can distinguish from genuine user input.
            other => {
                out.push_str("<｜User｜>");
                out.push_str(&format!("({other}) {}", msg.content));
            }
        }
    }
    // Append assistant marker if last message wasn't from assistant
    if non_system.last().map(|m| m.role.as_str()) != Some("assistant") {
        out.push_str("<｜Assistant｜>");
    }
    out
}

#[cfg(test)]
mod tests {
    /// The constructs the Qwen3-Coder template is built out of. Each one of these
    /// failing sent the model a reconstruction of its own format, with the tool block
    /// missing, and the only symptom was an agent that never called a tool.
    /// Templates close a run of tool messages by looking at the neighbours of the one
    /// they are on. Without those the render fails on every turn that carries a tool
    /// result, which is every turn an agent takes after its first.
    #[test]
    fn a_template_can_see_the_messages_either_side() {
        let env = minijinja::Environment::new();
        let ctx = minijinja::context! {
            msgs => minijinja::Value::from_serialize(serde_json::json!([
                {"role": "user"}, {"role": "tool"}, {"role": "tool"}, {"role": "user"},
            ])),
        };
        let out = env
            .render_str(
                "{% for m in msgs %}{% if not loop.last and loop.nextitem.role != 'tool' \
                 %}|{% endif %}{% endfor %}",
                ctx,
            )
            .expect("loop.nextitem is there");
        // One separator, after the last of the two tool messages: that is where the run
        // of them ends, which is the whole reason the template looks at the neighbour.
        assert_eq!(out, "|");
    }

    #[test]
    fn templates_can_walk_a_tool_schema() {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(super::python_string_methods);
        env.add_filter(
            "tojson",
            |v: minijinja::Value| -> Result<String, minijinja::Error> { spaced_json(&v) },
        );
        let ctx = minijinja::context! {
            d => minijinja::Value::from_serialize(serde_json::json!({"a": 1, "b": 2})),
        };
        let render = |src: &str| env.render_str(src, ctx.clone()).unwrap();
        assert_eq!(render("{{ d.keys() | list | join(',') }}"), "a,b");
        assert_eq!(render("{{ d.values() | list | join(',') }}"), "1,2");
        assert_eq!(
            render("{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}"),
            "a=1;b=2;"
        );
        assert_eq!(
            render("{{ d.get('a') }}|{{ d.get('z', 'none') }}"),
            "1|none"
        );
        // Spaced exactly as the reference implementation writes it: the templates were
        // authored against that, and compact output tokenises the tool block differently.
        assert_eq!(render("{{ d | tojson }}"), r#"{"a": 1, "b": 2}"#);
    }

    /// A conversation with no tools has to walk past the template's own guard. minijinja
    /// counts a none as defined, so passing one there skips the guard and dies on the
    /// length test the guard exists to prevent.
    #[test]
    fn a_template_with_no_tools_takes_the_empty_path() {
        let msgs = [crate::api::types::Message::new(
            "user".to_string(),
            "hello".to_string(),
        )];
        let tmpl = "{%- if not tools is defined %}{%- set tools = [] %}{%- endif %}\
                    {%- if tools is iterable and tools | length > 0 %}TOOLS\
                    {%- else %}NONE{%- endif %}{{ messages[0].content }}";
        let out = super::render_jinja_template(tmpl, &msgs, false, None, false);
        assert_eq!(out.as_deref(), Some("NONEhello"));
    }

    #[test]
    fn templates_can_call_python_string_methods() {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(super::python_string_methods);
        let render = |src: &str| env.render_str(src, minijinja::context! {}).unwrap();
        assert_eq!(
            render("{{ '<tool_response>x'.startswith('<tool_response>') }}"),
            "True"
        );
        assert_eq!(render("{{ 'a</think>b'.split('</think>') | last }}"), "b");
        assert_eq!(
            render("{{ 'a</think>b</think>c'.split('</think>', 1) | length }}"),
            "2"
        );
        assert_eq!(
            render("{{ ' x \n'.rstrip() }}|{{ 'xxy'.lstrip('x') }}"),
            " x|y"
        );
        assert_eq!(
            render("{{ 'A b'.lower() }} {{ 'a-b'.replace('-', '+') }}"),
            "a b a+b"
        );
        assert_eq!(
            render("{{ ', '.join(['a', 'b']) }} {{ 'abc'.find('c') }}"),
            "a, b 2"
        );
        assert!(env
            .render_str("{{ 'x'.casefold() }}", minijinja::context! {})
            .is_err());
    }

    use super::*;

    #[test]
    fn prompt_already_templated_detects_each_family() {
        // ChatML - qwen, llama-3 community tunes
        assert!(prompt_already_templated(
            "<|im_start|>user\nhi<|im_end|>",
            "<|im_start|>{{role}}\n{{content}}<|im_end|>",
        ));
        // Gemma
        assert!(prompt_already_templated(
            "<start_of_turn>user\nhi<end_of_turn>",
            "<start_of_turn>{{role}}\n{{content}}<end_of_turn>",
        ));
        // Mistral / Llama-2 [INST]
        assert!(prompt_already_templated(
            "[INST] hi [/INST]",
            "[INST] {{content}} [/INST]"
        ));
    }

    #[test]
    fn prompt_already_templated_rejects_mismatched_family() {
        // Template fingerprint matches ChatML but prompt has gemma markers  -
        // we should NOT report "already templated" because re-applying ChatML
        // is still required.
        assert!(!prompt_already_templated(
            "<start_of_turn>user\nhi<end_of_turn>",
            "<|im_start|>{{role}}\n{{content}}<|im_end|>",
        ));
        // Plain user prompt - no markers anywhere.
        assert!(!prompt_already_templated(
            "just a question",
            "<|im_start|>..."
        ));
    }

    fn msg(role: &str, content: &str) -> crate::api::types::Message {
        crate::api::types::Message::new(role.to_string(), content.to_string())
    }

    #[test]
    fn a_template_reads_the_reasoning_a_client_sends_back() {
        let tmpl = "{% for m in messages %}{{ m.role }}:\
                    {% if m.reasoning_content %}[{{ m.reasoning_content }}]{% endif %}\
                    {{ m.content }}|{% endfor %}";
        let mut openai = msg("assistant", "A1");
        openai.reasoning_content = Some("plan one".into());
        let mut ollama = msg("assistant", "A2");
        ollama.thinking = Some("plan two".into());
        let out = render_jinja_template(
            tmpl,
            &[msg("user", "Q"), openai, ollama, msg("assistant", "A3")],
            false,
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            out,
            "user:Q|assistant:[plan one]A1|assistant:[plan two]A2|assistant:A3|"
        );
    }

    #[test]
    fn format_chatml_wraps_each_message_and_opens_assistant() {
        let out = format_chatml(&[msg("system", "be helpful"), msg("user", "hi")]);
        assert!(out.contains("<|im_start|>system\nbe helpful<|im_end|>"));
        assert!(out.contains("<|im_start|>user\nhi<|im_end|>"));
        // Must end with the open assistant marker so the model continues
        // a turn rather than starting a new conversation.
        assert!(out.ends_with("<|im_start|>assistant\n"), "got: {out}");
    }

    #[test]
    fn format_gemma_renames_assistant_to_model_role() {
        // Gemma uses 'model' on the assistant turn; the wrapper must
        // remap so an OpenAI-shaped conversation still produces a valid
        // gemma prompt.
        let out = format_gemma(&[
            msg("user", "Q1?"),
            msg("assistant", "A1"),
            msg("user", "Q2?"),
        ]);
        assert!(out.contains("<start_of_turn>user\nQ1?<end_of_turn>"));
        assert!(out.contains("<start_of_turn>model\nA1<end_of_turn>"));
        assert!(out.contains("<start_of_turn>user\nQ2?<end_of_turn>"));
        assert!(out.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn a_harmony_template_gets_harmony_turns() {
        let out = format_chat_prompt(
            &[msg("user", "What is 2+2?")],
            Some("<|start|>system<|message|>{{ .Prompt }}<|end|>"),
        );
        assert_eq!(
            out,
            "<|start|>system<|message|>Reasoning: medium\n\n# Valid channels: analysis, \
             commentary, final. Channel must be included for every message.<|end|>\
             <|start|>user<|message|>What is 2+2?<|end|><|start|>assistant"
        );
    }

    #[test]
    fn a_harmony_conversation_declares_tools_and_routes_calls() {
        let tool = crate::api::types::Tool::function(
            "read_file".into(),
            Some("Read a file.".into()),
            Some(serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path."}},
                "required": ["path"]
            })),
        );
        let mut call = msg("assistant", "");
        call.tool_calls = Some(vec![crate::api::types::ToolCall {
            id: "c1".into(),
            r#type: "function".into(),
            function: Some(crate::api::types::ToolCallFunction {
                name: "read_file".into(),
                arguments: Some("{\"path\":\"a.rs\"}".into()),
            }),
        }]);
        let mut result = msg("tool", "fn main() {}");
        result.tool_call_id = Some("c1".into());
        let out = format_harmony(
            &[
                msg("system", "Be brief."),
                msg("user", "Show a.rs"),
                call,
                result,
            ],
            Some(&[tool]),
        );
        assert!(out.contains("'functions'."));
        assert!(out.contains(
            "<|start|>developer<|message|># Instructions\n\nBe brief.\n\n# Tools\n\n## functions\n\n\
             namespace functions {\n\n// Read a file.\ntype read_file = (_: {\n// File path.\n\
             path: string,\n}) => any;\n\n} // namespace functions<|end|>"
        ));
        assert!(out.contains(
            "<|start|>assistant<|channel|>commentary to=functions.read_file \
             <|constrain|>json<|message|>{\"path\":\"a.rs\"}<|call|>\
             <|start|>functions.read_file to=assistant<|channel|>commentary<|message|>fn main() {}<|end|>"
        ));
        assert!(out.ends_with("<|start|>assistant"));
    }

    #[test]
    fn format_gemma_harmony_uses_asymmetric_turn_delimiters() {
        // gemma4: id=105 `<|turn>` opens, id=106 `<turn|>` closes. Content
        // goes INSIDE the turn with newlines, per the model's GGUF
        // chat_template: `<|turn>{role}\n{content}<turn|>\n` + `<|turn>model\n`.
        let out = format_gemma_harmony(&[msg("user", "What is 2+2?")]);
        assert_eq!(out, "<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
    }

    /// Both call shapes have to render. The filter took no keyword arguments, so a template
    /// asking for `tojson(indent=4)` failed its whole render and the model was handed a
    /// reconstructed format instead of the one it declares - falcon3, granite3-moe,
    /// granite3.1-dense and llama3.2 all do that. The no-keyword form is pinned beside it
    /// because accepting keywords must not break the templates that pass none.
    #[test]
    fn a_system_message_sent_after_a_turn_renders_through_a_strict_template() {
        let tmpl = "{% for m in messages %}{% if m.role == 'system' and not loop.first %}\
                    {{ raise_exception('late') }}{% endif %}{{ m.role }}:{{ m.content }};\
                    {% endfor %}";
        let msgs = vec![msg("user", "hi"), msg("system", "note")];
        assert_eq!(
            super::render_jinja_template(tmpl, &msgs, false, None, false).as_deref(),
            Some("system:note;user:hi;")
        );
    }

    #[test]
    fn tojson_renders_with_and_without_an_indent_keyword() {
        let msgs = vec![msg("user", "hi")];
        let plain =
            super::render_jinja_template("{{ messages | tojson }}", &msgs, false, None, false)
                .expect("tojson with no keyword failed to render");
        assert!(plain.contains("\"role\""), "got: {plain}");

        let indented = super::render_jinja_template(
            "{{ messages | tojson(indent=4) }}",
            &msgs,
            false,
            None,
            false,
        )
        .expect("tojson(indent=4) failed to render");
        assert!(
            indented.contains("\n    "),
            "indent not applied: {indented}"
        );

        // granite3.1-dense calls it both ways in one template, empty parentheses included.
        let empty =
            super::render_jinja_template("{{ messages | tojson() }}", &msgs, false, None, false)
                .expect("tojson() with empty parentheses failed to render");
        assert!(empty.contains("\"role\""), "got: {empty}");
    }

    /// The Hugging Face span markers render to nothing and must not reach minijinja, which
    /// has no such statement. Whitespace-control variants included, and nothing else touched.
    #[test]
    fn generation_markers_are_removed_before_parsing() {
        let src = "a{% generation %}b{%- endgeneration -%}c{% if x %}d{% endif %}";
        assert_eq!(
            super::strip_generation_tags(src),
            "abc{% if x %}d{% endif %}"
        );
        // The shape smollm3 uses: the marker on its own line inside the assistant branch of
        // the message loop, whitespace control on the neighbours.
        let src = "{%- for message in messages -%}{%- if message.role == \"assistant\" -%}\n        {% generation %}\n        {%- if r -%}x{%- endif -%}\n        {% endgeneration %}\n    {%- endif -%}{%- endfor -%}";
        let out = super::render_jinja_template(src, &[msg("assistant", "hi")], false, None, false);
        assert!(out.is_some(), "a template carrying the markers must parse");
    }

    /// Every Jinja template a model on this machine declares has to render, with and
    /// without tools. One that fails is replaced by a reconstructed format with nothing but
    /// a warning to show for it, which is how `tojson(indent=4)` left four models receiving
    /// something other than the format they declare, unnoticed for months. The template is
    /// read the way the server reads it, and the test skips itself without the store, like
    /// the tokenizer fixtures do.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs a checkpoint in the model store"
    )]
    fn every_declared_template_renders_with_and_without_tools() {
        // Every repository of every configured store, with the store its manifest sits in.
        let repos: Vec<(std::path::PathBuf, std::fs::DirEntry)> =
            crate::config::Config::load_test()
                .get_ollama_models_dirs()
                .into_iter()
                .flat_map(|store| {
                    std::fs::read_dir(store.join("manifests/registry.ollama.ai/library"))
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(move |repo| (store.clone(), repo))
                })
                .collect();
        let tool: Tool = serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }))
        .expect("a tool");
        let msgs = vec![msg("user", "hi")];
        // A template may require an input a bare question does not carry: shieldgemma
        // concatenates the policy it takes from the system prompt and fails without one,
        // by design. So a template fails only when it renders under neither shape.
        let with_system = vec![msg("system", "Be brief."), msg("user", "hi")];
        let mut failures = Vec::new();
        for (store, repo) in repos {
            let Ok(tags) = std::fs::read_dir(repo.path()) else {
                continue;
            };
            for tag in tags.flatten() {
                let name = format!(
                    "{}:{}",
                    repo.file_name().to_string_lossy(),
                    tag.file_name().to_string_lossy()
                );
                let Some(tmpl) = declared_jinja_template(&store, &tag.path()) else {
                    continue;
                };
                let renders = |tools: Option<&[Tool]>| {
                    super::render_jinja_template(&tmpl, &msgs, true, tools, false).is_some()
                        || super::render_jinja_template(&tmpl, &with_system, true, tools, false)
                            .is_some()
                };
                if !renders(None) {
                    failures.push(format!("{name} without tools"));
                }
                if tmpl.contains("tools") && !renders(Some(std::slice::from_ref(&tool))) {
                    failures.push(format!("{name} with tools"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "templates that fall back to a reconstructed format:\n  {}",
            failures.join("\n  ")
        );
    }

    /// The Jinja template a model's weights carry, resolved as the server resolves it: the
    /// last model layer of the manifest, its header only, the `tokenizer.chat_template` key.
    fn declared_jinja_template(
        store: &std::path::Path,
        manifest: &std::path::Path,
    ) -> Option<String> {
        let text = std::fs::read_to_string(manifest).ok()?;
        let mf: serde_json::Value = serde_json::from_str(&text).ok()?;
        let digest = mf
            .get("layers")?
            .as_array()?
            .iter()
            .rev()
            .find(|l| {
                l.get("mediaType")
                    .and_then(|m| m.as_str())
                    .is_some_and(|m| m.contains("model"))
            })?
            .get("digest")?
            .as_str()?
            .replace(':', "-");
        let header =
            crate::tensor::quantized::gguf_file::open_header(store.join("blobs").join(digest))
                .ok()?;
        let tmpl = header
            .metadata
            .get("tokenizer.chat_template")?
            .to_string()
            .ok()
            .cloned()?;
        tmpl.contains("{%").then_some(tmpl)
    }

    #[test]
    fn format_phi_wraps_every_role_and_opens_assistant() {
        // Phi format applies the same `<|role|>\ncontent<|end|>\n`
        // shape to every message - including `developer` or `tool`
        // roles a future caller might surface. Pin this so a
        // role-renaming change has to update the test.
        let out = format_phi(&[
            msg("system", "S"),
            msg("user", "U"),
            msg("assistant", "A"),
            msg("user", "U2"),
        ]);
        assert!(out.contains("<|system|>\nS<|end|>"));
        assert!(out.contains("<|user|>\nU<|end|>"));
        assert!(out.contains("<|assistant|>\nA<|end|>"));
        assert!(out.contains("<|user|>\nU2<|end|>"));
        assert!(out.ends_with("<|assistant|>\n"), "got: {out}");
    }

    #[test]
    fn format_glm4_prepends_system_and_opens_assistant() {
        // GLM4: `[gMASK]<sop>` is the BOS pair; system + user
        // segments follow. The assistant marker at the end keeps
        // generation flowing into a model turn.
        let with_sys = format_glm4("ground truth", "question?");
        assert!(with_sys.starts_with("[gMASK]<sop>"));
        assert!(with_sys.contains("<|system|>\nground truth"));
        assert!(with_sys.contains("<|user|>\nquestion?<|assistant|>\n"));

        // Empty system: skip the `<|system|>` block but still emit
        // user + assistant.
        let no_sys = format_glm4("", "just ask");
        assert!(no_sys.starts_with("[gMASK]<sop>"));
        assert!(!no_sys.contains("<|system|>"));
        assert!(no_sys.contains("<|user|>\njust ask<|assistant|>\n"));
    }

    #[test]
    fn format_deepseek_folds_system_developer_and_eos_between_turns() {
        // DeepSeek wraps user with `<｜User｜>` and assistant with
        // `<｜Assistant｜>`, inserting `<｜end▁of▁sentence｜>` *between*
        // assistant turns but NOT after the final one (the model is
        // expected to continue from the final assistant marker).
        let out = format_deepseek(&[
            msg("system", "SYS"),
            msg("developer", "DEV"),
            msg("user", "Q1"),
            msg("assistant", "A1"),
            msg("user", "Q2"),
        ]);
        // System prefix comes first, no special wrapping.
        assert!(out.starts_with("SYS"), "got: {out}");
        // Developer content concatenated after a newline.
        assert!(out.contains("SYS\nDEV"), "got: {out}");
        // User and assistant wraps applied.
        assert!(out.contains("<｜User｜>Q1"));
        assert!(out.contains("<｜Assistant｜>A1"));
        assert!(out.contains("<｜User｜>Q2"));
        // Intra-turn EOS appears after A1 (mid-stream), but the
        // string ends with the bare assistant marker so the model
        // generates the next reply.
        assert!(out.contains("<｜Assistant｜>A1<｜end▁of▁sentence｜>"));
        assert!(out.ends_with("<｜Assistant｜>"), "got: {out}");
    }

    #[test]
    fn format_deepseek_omits_trailing_assistant_when_last_is_assistant() {
        // If the conversation ends on an assistant message (e.g.
        // when the caller is just rendering history without
        // requesting a continuation), don't append an extra
        // `<｜Assistant｜>` marker.
        let out = format_deepseek(&[msg("user", "Q"), msg("assistant", "final reply")]);
        assert!(out.ends_with("final reply"), "got: {out}");
        // Exactly one assistant marker - the one wrapping the reply.
        assert_eq!(out.matches("<｜Assistant｜>").count(), 1, "got: {out}");
        // No mid-stream EOS because this is the last turn.
        assert!(!out.contains("<｜end▁of▁sentence｜>"), "got: {out}");
    }

    #[test]
    fn format_deepseek_tags_unknown_roles_inline_as_user_turn() {
        // tool/function results shouldn't be silently dropped. They
        // get a `<｜User｜>(role) content` tag so the model can
        // distinguish observed output from genuine user input.
        let out = format_deepseek(&[
            msg("user", "call f"),
            msg("tool", "result=42"),
            msg("user", "what now?"),
        ]);
        assert!(out.contains("<｜User｜>call f"));
        assert!(out.contains("<｜User｜>(tool) result=42"));
        assert!(out.contains("<｜User｜>what now?"));
        // Ends with assistant marker (last message was a user turn).
        assert!(out.ends_with("<｜Assistant｜>"), "got: {out}");
    }

    #[test]
    fn format_chat_prompt_routes_by_template_fingerprint() {
        let messages = vec![msg("user", "hi")];
        // ChatML
        let out = format_chat_prompt(&messages, Some("<|im_start|>..."));
        assert!(out.contains("<|im_start|>user\nhi<|im_end|>"));
        // Gemma (legacy)
        let out = format_chat_prompt(&messages, Some("<start_of_turn>..."));
        assert!(out.contains("<start_of_turn>user\nhi<end_of_turn>"));
        // Gemma Harmony (must win over legacy gemma in the dispatch order).
        // Structure per the model's GGUF chat_template:
        //   <|turn>{role}\n{content}<turn|>\n ... <|turn>model\n
        let out = format_chat_prompt(&messages, Some("<|turn>{{role}}<turn|>{{content}}"));
        assert!(
            out.starts_with("<|turn>user\nhi<turn|>\n<|turn>model\n"),
            "got: {out}"
        );
        // Phi
        let out = format_chat_prompt(&messages, Some("<|system|>...<|end|>"));
        assert!(out.contains("<|user|>\nhi<|end|>"));
        // DeepSeek (full-width pipes)
        let out = format_chat_prompt(&messages, Some("<｜User｜>...<｜Assistant｜>"));
        assert!(out.contains("hi"));
        // GLM4
        let out = format_chat_prompt(&messages, Some("[gMASK]<sop>..."));
        assert!(out.starts_with("[gMASK]<sop>"));
    }

    /// A declared Llama 3 template must reach its own formatter. It used to match no
    /// fingerprint and fall through to the [INST] default - another family's format,
    /// which the model echoes back instead of answering.
    #[test]
    fn a_llama3_template_is_not_formatted_as_mistral() {
        let msgs = vec![
            Message {
                role: "system".into(),
                content: "be terse".into(),
                images: None,
                audios: None,
                videos: None,
                thinking: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            Message {
                role: "user".into(),
                content: "hello".into(),
                images: None,
                audios: None,
                videos: None,
                thinking: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let out = format_chat_prompt(
            &msgs,
            Some("<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}"),
        );
        assert!(
            !out.contains("[INST]"),
            "fell through to the Mistral default: {out}"
        );
        assert!(
            out.starts_with("<|start_header_id|>system<|end_header_id|>\n\nbe terse<|eot_id|>"),
            "got: {out}"
        );
        assert!(
            out.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"),
            "got: {out}"
        );
        // The vocabulary fallback must reach the same formatter.
        assert_eq!(
            template_from_vocabulary(&vocabulary_markers(["<|start_header_id|>", "<|eot_id|>"]))
                .as_deref(),
            Some("<|start_header_id|>")
        );
    }

    #[test]
    fn format_chat_prompt_falls_through_to_inst_format_on_unknown_template() {
        let messages = vec![msg("system", "be terse"), msg("user", "hello")];
        let out = format_chat_prompt(&messages, Some("some-novel-template-spec"));
        // Unknown template fingerprint -> llama-style [INST] with system
        // folded into the first user turn.
        assert!(
            out.starts_with("[INST] be terse\n\nhello [/INST]"),
            "got: {out}"
        );
    }

    #[test]
    fn format_chat_prompt_handles_unknown_role_via_tag_prefix() {
        // tool / function-call role: should NOT be silently dropped  -
        // wrap as a tagged user turn so the content reaches the model.
        let messages = vec![
            msg("user", "use the calculator"),
            msg("assistant", "ok"),
            msg("tool", "result=42"),
        ];
        let out = format_chat_prompt(&messages, None);
        assert!(
            out.contains("[INST] (tool) result=42 [/INST]"),
            "got: {out}"
        );
    }

    /// A model with no declared template is formatted from the markers its vocabulary
    /// holds, whatever the model is called.
    #[test]
    fn a_vocabulary_picks_the_format_its_markers_belong_to() {
        let pick = |tokens: &[&str]| {
            template_from_vocabulary(&vocabulary_markers(tokens.iter().copied()))
                .unwrap_or_default()
        };
        let user = |t: &str| format_chat_prompt(&[msg("user", "hi")], Some(t));
        let turn = pick(&["<bos>", "<|turn>", "<turn|>"]);
        assert!(user(&turn).starts_with("<|turn>user\nhi<turn|>"), "{turn}");
        let legacy = pick(&["<bos>", "<start_of_turn>", "<end_of_turn>"]);
        assert!(user(&legacy).contains("<start_of_turn>user\nhi<end_of_turn>"));
        let chatml = pick(&["<|startoftext|>", "<|im_start|>", "<|im_end|>"]);
        assert!(user(&chatml).contains("<|im_start|>user\nhi<|im_end|>"));
        let phi = pick(&["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]);
        assert!(user(&phi).contains("<|user|>\nhi<|end|>"));
        let deepseek = pick(&["<\u{ff5c}User\u{ff5c}>", "<\u{ff5c}Assistant\u{ff5c}>"]);
        assert!(user(&deepseek).contains("<\u{ff5c}User\u{ff5c}>hi"));
        let harmony = pick(&["<|start|>", "<|message|>", "<|channel|>", "<|end|>"]);
        assert!(user(&harmony).contains("<|start|>user<|message|>hi<|end|>"));
        // A vocabulary holding both the ChatML and the header markers is ChatML.
        let both = pick(&["<|im_start|>", "<|start_header_id|>", "<tool_call>"]);
        assert!(user(&both).contains("<|im_start|>user"));
        // The instruction format keeps every bracket marker the tool writer reads.
        let inst = pick(&[
            "[INST]",
            "[/INST]",
            "[SYSTEM_PROMPT]",
            "[TOOL_CALLS]",
            "[ARGS]",
        ]);
        assert_eq!(inst, "[INST][SYSTEM_PROMPT][TOOL_CALLS][ARGS]");
        assert!(template_is_mistral_tools(Some(&inst)));
        assert!(template_from_vocabulary(&vocabulary_markers(["<s>", "</s>", "hello"])).is_none());
    }
}

#[cfg(test)]
mod go_template_tests {
    use super::*;

    #[test]
    fn renders_the_common_ollama_shape() {
        let t = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n{{ .Response }}";
        assert_eq!(
            render_go_template(t, Some("be brief"), "hi").unwrap(),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            render_go_template(t, None, "hi").unwrap(),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(render_go_template("{{ range .Messages }}x{{ end }}", None, "hi").is_none());
    }

    /// A template that opens the thinking block itself has it closed empty when the caller
    /// asks for no reasoning, as the template renders with thinking off.
    #[test]
    fn a_thinking_block_the_template_opened_is_closed() {
        let template = "{%- if enable_thinking is defined and enable_thinking is false %}";
        let mut p = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n".to_string();
        apply_thinking_preference(&mut p, Some("disabled"), Some(template));
        assert!(
            p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "{p}"
        );
        let mut q = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n".to_string();
        apply_thinking_preference(&mut q, Some("enabled"), Some(template));
        assert!(q.ends_with("<|im_start|>assistant\n<think>\n"), "{q}");
    }

    /// A caller that turns thinking off gets the template's own form of a turn without
    /// reasoning, left as rendered.
    #[test]
    fn thinking_off_renders_the_templates_own_closed_block() {
        let template = "{%- set enable_thinking = enable_thinking if enable_thinking is defined \
                        else True %}{%- for m in messages %}<|im_start|>{{ m.role }}\n\
                        {{ m.content }}<|im_end|>\n{%- endfor %}{%- if enable_thinking %}\
                        {{- '<|im_start|>assistant\n<think>\n' }}{%- else %}\
                        {{- '<|im_start|>assistant\n<think></think>' }}{%- endif %}";
        let msgs = [crate::api::types::Message::new(
            "user".to_string(),
            "hi".to_string(),
        )];
        let mut off = format_chat_prompt_thinking(&msgs, Some(template), true);
        apply_thinking_preference(&mut off, Some("disabled"), Some(template));
        assert!(
            off.ends_with("<|im_start|>assistant\n<think></think>"),
            "{off}"
        );
        let on = format_chat_prompt_thinking(&msgs, Some(template), false);
        assert!(on.ends_with("<|im_start|>assistant\n<think>\n"), "{on}");
    }

    /// The template of the wide-residual family writes its default reasoning instruction into
    /// a system turn when the caller names no effort, and opens the thinking block.
    #[test]
    fn a_template_with_a_default_reasoning_effort_renders_it() {
        let template = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/qwen4exp/chat_template.jinja"
        ));
        let msgs = [crate::api::types::Message::new(
            "user".to_string(),
            "hi".to_string(),
        )];
        let p = format_chat_prompt_thinking(&msgs, Some(template), false);
        assert!(
            p.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."),
            "{p}"
        );
        assert!(
            p.ends_with("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"),
            "{p}"
        );
    }

    /// The levels a template accepts are read by rendering it.
    /// A rejected level becomes the nearest accepted level above it, else below it.
    #[test]
    fn the_effort_level_is_one_the_template_accepts() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp");
        let strict = std::fs::read_to_string(dir.join("qwen4-chat-template.jinja")).unwrap();
        let effort = |level| template_effort(&strict, level);
        assert_eq!(effort("low"), Some("low"));
        assert_eq!(effort("medium"), Some("high"));
        assert_eq!(effort("high"), Some("high"));
        assert_eq!(effort("xhigh"), Some("xhigh"));
        assert_eq!(effort("max"), Some("xhigh"));
        assert_eq!(effort("enabled"), None);
        let older = std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap();
        assert_eq!(template_effort(&older, "medium"), Some("medium"));
        assert_eq!(template_effort(&older, "max"), Some("xhigh"));
        assert_eq!(template_effort(CHATML_THINKING, "medium"), None);
    }

    /// A ChatML template with a thinking slot and no effort variable.
    const CHATML_THINKING: &str = "{%- for m in messages %}<|im_start|>{{ m.role }}\n\
                                   {{ m.content }}<|im_end|>\n{%- endfor %}\
                                   {%- if enable_thinking is defined %}{%- endif %}";

    /// The constructs of the Qwen4 template that order tool results render in the template
    /// engine as in the reference renderer: a list joined to `[none]`, a sort on an attribute
    /// and the pairs of a mapping.
    #[test]
    fn the_tool_result_ordering_constructs_render() {
        let template = "{%- for m in messages + [none] %}{{ 'end' if m is none else m.role }},\
                        {%- endfor %}\
                        {%- for p in [{'position': 2, 'v': 'b'}, {'position': 0, 'v': 'a'}] \
                        | sort(attribute='position') %}{{ p.v }}{%- endfor %},\
                        {%- for k, v in {'x': 1, 'y': 2} | items %}{{ k }}={{ v }};{%- endfor %}";
        let msgs = [crate::api::types::Message::new(
            "user".to_string(),
            "hi".to_string(),
        )];
        let out = render_jinja(template, &msgs, false, None, false, &serde_json::Map::new())
            .map_err(|e| e.warning)
            .unwrap();
        assert_eq!(out, "user,end,ab,x=1;y=2;");
    }

    #[test]
    fn harmony_effort_is_written_into_the_system_turn() {
        let mut p =
            "<|start|>system<|message|>You are ChatGPT.\nReasoning: medium\n<|end|>".to_string();
        apply_thinking_preference(&mut p, Some("high"), None);
        assert!(p.contains("Reasoning: high"));
        assert!(!p.contains("Reasoning: medium"));
        let mut q = "<|start|>system<|message|>You are ChatGPT.<|end|>".to_string();
        apply_thinking_preference(&mut q, Some("disabled"), None);
        assert!(q.starts_with("<|start|>system<|message|>Reasoning: low\n"));
    }

    /// The DeepSeek V4.1 template against what the checkpoint's own encoder renders for the
    /// same conversations: a system turn then a user, two turns of history, and both with
    /// thinking on, where the encoder leads with its default reasoning effort and opens the
    /// last assistant turn instead of closing it.
    #[test]
    fn the_deepseek_v41_template_renders_as_the_checkpoint_encoder_does() {
        use crate::inference::generic_transformer::wide_sparse_convert::CHAT_TEMPLATE;
        let msg = |role: &str, content: &str| {
            crate::api::types::Message::new(role.to_string(), content.to_string())
        };
        const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
        const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
        const SYS: &str = "<\u{ff5c}System\u{ff5c}>";
        const USER: &str = "<\u{ff5c}User\u{ff5c}>";
        const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
        const EFFORT: &str = "Reasoning Effort: 75 (range 1-100, the higher the value, the \
                              more thorough the reasoning)\n\n";
        let out = format_chat_prompt(
            &[msg("system", "Be brief."), msg("user", "Hi")],
            Some(CHAT_TEMPLATE),
        );
        assert_eq!(
            out,
            format!("{BOS}{SYS}Be brief.{USER}Hi{ASSISTANT}</think>")
        );
        let turns = [
            msg("user", "Hi"),
            msg("assistant", "Hello."),
            msg("user", "Bye"),
        ];
        let out = format_chat_prompt(&turns, Some(CHAT_TEMPLATE));
        assert_eq!(
            out,
            format!("{BOS}{USER}Hi{ASSISTANT}</think>Hello.{EOS}{USER}Bye{ASSISTANT}</think>")
        );
        let thinking = |msgs: &[crate::api::types::Message]| {
            let msgs: Vec<serde_json::Value> = msgs
                .iter()
                .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
                .collect();
            minijinja::Environment::new()
                .render_str(
                    CHAT_TEMPLATE,
                    minijinja::context! {
                        messages => minijinja::Value::from_serialize(&msgs),
                        add_generation_prompt => true,
                        enable_thinking => true,
                    },
                )
                .expect("the template renders with thinking on")
        };
        assert_eq!(
            thinking(&[msg("user", "Hi")]),
            format!("{BOS}{SYS}{EFFORT}{USER}Hi{ASSISTANT}<think>")
        );
        assert_eq!(
            thinking(&turns),
            format!("{BOS}{SYS}{EFFORT}{USER}Hi{ASSISTANT}</think>Hello.{EOS}{USER}Bye{ASSISTANT}<think>")
        );
    }
}
