//! The prompt a chat request prefills, built once for every dialect.
//!
//! The OpenAI, Ollama and Messages routes, the token counter and the cluster router all
//! turn a conversation into text the same way: the model's template, the tools rendered
//! in the model's own syntax, the grammar a required call or a structured output
//! imposes, the caller's thinking preference and the vision sentinel a Qwen3-VL prompt
//! needs. A step written out per route is a step one route forgets.

use super::*;
use crate::api::tool_calls::ToolFormat;

/// What a request says about its prompt, whatever dialect it arrived in.
pub(crate) struct PromptSpec<'a> {
    pub messages: &'a [Message],
    pub tools: Option<&'a Vec<Tool>>,
    /// The raw `tool_choice`, OpenAI or Anthropic shape.
    pub tool_choice: Option<&'a serde_json::Value>,
    /// `disabled`, `enabled` or a level of `EFFORT_LEVELS`; `None` leaves the template's own
    /// behaviour.
    pub thinking: Option<&'a str>,
    /// The grammar the caller's structured-output field asks for. It takes precedence
    /// over the call object a required tool call would impose.
    pub output_grammar: Option<String>,
    /// How the template renders the conversation: the turn it opens, a continued last
    /// message, the variables it is handed.
    pub template: TemplateOptions,
}

pub(crate) use super::prompt_format::TemplateOptions;

/// What a model's files say about how it is prompted: the chat template it declares and
/// the format markers its vocabulary holds (`vocabulary_markers`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ChatFormat {
    pub template: Option<String>,
    pub vocabulary: String,
    /// True for an Ollama package with no template layer.
    /// `/api/generate` sends its prompt as given for such a package.
    pub bare_package: bool,
    /// True for an encoder-decoder checkpoint, whose encoder reads the prompt as its input.
    pub text_to_text: bool,
}

impl ChatFormat {
    /// The template the model is prompted with: the declared one, else the fingerprint
    /// its vocabulary's markers choose.
    pub(crate) fn effective_template(&self) -> Option<String> {
        self.template
            .clone()
            .or_else(|| template_from_vocabulary(&self.vocabulary))
    }
}

/// The chat format a model file or checkpoint directory declares.
///
/// A GGUF file: its header's `tokenizer.chat_template`, and the vocabulary in
/// `tokenizer.ggml.tokens` plus the added tokens of an embedded tokenizer. A directory: the
/// `chat_template` of `tokenizer_config.json` or a `chat_template.jinja`, and the added
/// tokens of both tokenizer files; a directory holding neither is read from the first GGUF
/// file in it.
pub(crate) fn path_chat_format(path: &std::path::Path) -> ChatFormat {
    if path.is_dir() {
        dir_chat_format(path)
    } else {
        gguf_chat_format(path)
    }
}

fn gguf_chat_format(path: &std::path::Path) -> ChatFormat {
    use crate::inference::engine::llm_engine::EMBEDDED_TOKENIZER_KEY;
    let Ok(content) = crate::tensor::quantized::gguf_file::open_header(path) else {
        return ChatFormat::default();
    };
    let md = &content.metadata;
    let text = |key: &str| md.get(key).and_then(|v| v.to_string().ok());
    let embedded: Option<serde_json::Value> =
        text(EMBEDDED_TOKENIZER_KEY).and_then(|j| serde_json::from_str(j).ok());
    let tokens = md
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.to_vec().ok())
        .into_iter()
        .flatten()
        .filter_map(|t| t.to_string().ok().map(String::as_str))
        .chain(embedded.iter().flat_map(added_tokens));
    ChatFormat {
        template: text("tokenizer.chat_template").cloned(),
        vocabulary: vocabulary_markers(tokens),
        bare_package: false,
        text_to_text: false,
    }
}

/// The model files of a folder, by name: the GGUF files that are not a vision projector or a
/// draft head.
fn model_files_in(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            p.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
                && !name.starts_with("mmproj")
                && !name.ends_with(".mtp.gguf")
        })
        .collect();
    files.sort();
    files
}

fn dir_chat_format(dir: &std::path::Path) -> ChatFormat {
    let read_json = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(dir.join(name)).ok()?).ok()
    };
    let config = read_json("tokenizer_config.json");
    let tokenizer = read_json("tokenizer.json");
    // A checkpoint that ships its vocabulary as a tekken file lists its control tokens
    // there and nowhere else.
    let tekken = tokenizer
        .is_none()
        .then(|| read_json("tekken.json"))
        .flatten();
    let template = config
        .as_ref()
        .and_then(|c| declared_template(c.get("chat_template")?))
        .or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok());
    if template.is_none() && config.is_none() && tokenizer.is_none() && tekken.is_none() {
        let mut ggufs = model_files_in(dir);
        if ggufs.is_empty() {
            // A repository that keeps each quantisation in a folder of its own.
            let mut folders: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            folders.sort();
            ggufs = folders
                .iter()
                .map(|f| model_files_in(f))
                .find(|files| !files.is_empty())
                .unwrap_or_default();
        }
        if let Some(first) = ggufs.first() {
            return gguf_chat_format(first);
        }
    }
    let tokens = config
        .iter()
        .chain(tokenizer.iter())
        .chain(tekken.iter())
        .flat_map(added_tokens);
    // A checkpoint whose tokenizer configuration declares no template is a chat model only
    // when it stops on a token that closes a turn; any other is prompted as given.
    let base = template.is_none()
        && config.is_some()
        && !stop_tokens(dir, config.as_ref(), tokenizer.as_ref())
            .iter()
            .any(|t| TURN_ENDS.contains(&t.as_str()));
    ChatFormat {
        template,
        vocabulary: match base {
            true => String::new(),
            false => vocabulary_markers(tokens),
        },
        bare_package: false,
        text_to_text: crate::inference::model::encoder_decoder::claims_checkpoint_dir(dir),
    }
}

/// The tokens that close an assistant's turn in the chat formats `FORMAT_MARKERS` names.
const TURN_ENDS: &[&str] = &[
    "<|im_end|>",
    "<end_of_turn>",
    "<turn|>",
    "<|return|>",
    "<|call|>",
    "<|end|>",
    "<|eot_id|>",
    "<|end_of_role|>",
];

/// The text of the tokens a checkpoint directory stops on: the `eos_token_id` of
/// `generation_config.json` and `config.json`, read through the added tokens of the tokenizer
/// files, and the `eos_token` of the tokenizer configuration.
fn stop_tokens(
    dir: &std::path::Path,
    config: Option<&serde_json::Value>,
    tokenizer: Option<&serde_json::Value>,
) -> Vec<String> {
    let read_json = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(dir.join(name)).ok()?).ok()
    };
    let ids: Vec<u64> = ["generation_config.json", "config.json"]
        .iter()
        .filter_map(|f| read_json(f)?.get("eos_token_id").cloned())
        .flat_map(|v| match v {
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).collect(),
            v => v.as_u64().into_iter().collect::<Vec<_>>(),
        })
        .collect();
    let listed = tokenizer
        .and_then(|t| t.get("added_tokens")?.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| Some((t.get("id")?.as_u64()?, t.get("content")?.as_str()?)));
    let decoded = config
        .and_then(|c| c.get("added_tokens_decoder")?.as_object())
        .into_iter()
        .flatten()
        .filter_map(|(id, t)| Some((id.parse().ok()?, t.get("content")?.as_str()?)));
    let mut stops: Vec<String> = listed
        .chain(decoded)
        .filter(|(id, _)| ids.contains(id))
        .map(|(_, text)| text.to_string())
        .collect();
    let eos = config.and_then(|c| c.get("eos_token"));
    let eos = eos.and_then(|e| e.as_str().or_else(|| e.get("content")?.as_str()));
    stops.extend(eos.map(str::to_string));
    stops
}

/// A `chat_template` entry: a template, or a list of named ones of which `default` (else
/// the first) writes the conversation.
fn declared_template(v: &serde_json::Value) -> Option<String> {
    if let Some(t) = v.as_str() {
        return Some(t.to_string());
    }
    let named = v.as_array()?;
    let template = |e: &serde_json::Value| e.get("template")?.as_str().map(str::to_string);
    named
        .iter()
        .find(|e| e.get("name").and_then(|n| n.as_str()) == Some("default"))
        .or_else(|| named.first())
        .and_then(template)
}

/// The text of a tokenizer file's added tokens: `added_tokens` in `tokenizer.json`,
/// `added_tokens_decoder` in `tokenizer_config.json`, `special_tokens` in a tekken file.
fn added_tokens(json: &serde_json::Value) -> impl Iterator<Item = &str> {
    let special = json
        .get("special_tokens")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("token_str").and_then(|c| c.as_str()));
    let listed = json
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten();
    let decoded = json
        .get("added_tokens_decoder")
        .and_then(|v| v.as_object())
        .into_iter()
        .flat_map(|m| m.values());
    listed
        .chain(decoded)
        .filter_map(|t| t.get("content").and_then(|c| c.as_str()))
        .chain(special)
}

/// The rendered prompt and what the response side needs to read the answer back.
pub(crate) struct PreparedPrompt {
    pub prompt: String,
    pub tools_active: bool,
    pub tool_format: ToolFormat,
    /// The grammar of the answer: the structured output asked for, the call a required tool
    /// call imposes, or the format's call grammar that holds from a call's opener to its end.
    pub grammar: Option<String>,
    /// Whether the template already opened the thinking block.
    pub thinking_opened: bool,
    /// Bytes of `prompt` the next turn of the conversation renders the same.
    pub stable_prefix: Option<usize>,
    /// What the template writes between a turn's reasoning and its answer, `</think>`
    /// included. `None` when the template does not say.
    pub reasoning_close: Option<String>,
}

/// The token a Qwen3-VL prompt carries where the vision encoder's output is spliced; the
/// engine expands it to the image's patch count at prefill.
pub(crate) const QWEN35_IMAGE_SENTINEL: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// `thinking` from OpenAI's `reasoning_effort`: `none` and `minimal` switch thinking
/// off, the levels of `EFFORT_LEVELS` pass through, anything else leaves it on.
pub(crate) fn thinking_from_effort(effort: Option<&str>) -> Option<&'static str> {
    let effort = effort?.to_ascii_lowercase();
    if effort == "none" || effort == "minimal" {
        return Some("disabled");
    }
    let level = super::prompt_format::EFFORT_LEVELS
        .into_iter()
        .find(|l| *l == effort);
    Some(level.unwrap_or("enabled"))
}

/// `thinking` from the template variables a request hands the template: `enable_thinking`
/// false switches thinking off, true leaves it on.
pub(crate) fn thinking_from_variables(
    variables: &serde_json::Map<String, serde_json::Value>,
) -> Option<&'static str> {
    match variables.get("enable_thinking")?.as_bool()? {
        false => Some("disabled"),
        true => Some("enabled"),
    }
}

/// The prompt cut right after the last message's content, so the model continues that
/// message instead of closing it. Unchanged when the content is empty or the template did not
/// write it as given.
fn continued(prompt: String, messages: &[Message]) -> String {
    let Some(last) = messages
        .last()
        .map(|m| m.content.trim())
        .filter(|c| !c.is_empty())
    else {
        return prompt;
    };
    match prompt.rfind(last) {
        Some(at) => prompt[..at + last.len()].to_string(),
        None => {
            tracing::warn!("the template does not write the final message as given; not continued");
            prompt
        }
    }
}

/// `piece`, the first text of an answer that continues `before`, as the tokenizer writes it
/// after `before`.
///
/// The engine decodes the first token of an answer alone.
/// A decoder that writes a space between 2 tokens, or that drops the space of a first token,
/// then loses the space that joins the answer to `before`.
/// `piece` is unchanged when its tokens do not decode to it alone.
pub(crate) async fn continued_piece(engine: &LlmEngine, before: &str, piece: &str) -> String {
    let unchanged = || piece.to_string();
    if piece.is_empty() {
        return unchanged();
    }
    let tokens = |text: &str| {
        let text = text.to_string();
        async move {
            engine
                .tokenize(&text, false)
                .await?
                .ok()
                .map(|(ids, _)| ids)
        }
    };
    let decode = |ids: Vec<u32>| async move { engine.detokenize(&ids).await?.ok() };
    let (Some(head), Some(own)) = (tokens(before.trim()).await, tokens(piece).await) else {
        return unchanged();
    };
    let Some(&last) = head.last() else {
        return unchanged();
    };
    if decode(own.clone()).await.as_deref() != Some(piece) {
        return unchanged();
    }
    let joined: Vec<u32> = std::iter::once(last).chain(own).collect();
    let (Some(lead), Some(joint)) = (decode(vec![last]).await, decode(joined).await) else {
        return unchanged();
    };
    match joint.strip_prefix(lead.as_str()) {
        Some(rest) if rest.ends_with(piece) => rest.to_string(),
        _ => unchanged(),
    }
}

/// The messages with the vision sentinel put in front of the last user turn that carries
/// images, the only turn whose images reach the encoder.
fn with_vision_sentinel(messages: &[Message]) -> Vec<Message> {
    let mut msgs = messages.to_vec();
    if let Some(um) = msgs
        .iter_mut()
        .rev()
        .find(|m| m.role == "user" && m.images.as_ref().is_some_and(|i| !i.is_empty()))
    {
        um.content = format!("{QWEN35_IMAGE_SENTINEL}{}", um.content);
    }
    msgs
}

/// The messages with `sentinel` put in front of the last user turn that carries audio, the
/// only turn whose clip reaches the speech tower.
fn with_audio_sentinel(messages: &[Message], sentinel: &str) -> Vec<Message> {
    let mut msgs = messages.to_vec();
    if let Some(um) = msgs
        .iter_mut()
        .rev()
        .find(|m| m.role == "user" && m.audios.as_ref().is_some_and(|a| !a.is_empty()))
    {
        um.content = format!("{sentinel}{}", um.content);
    }
    msgs
}

/// The template a prompt is rendered with: the format's own, or, for a model prompted in
/// the bracket instruction format, that format's fingerprint from the vocabulary's markers,
/// which routes the render to its writer.
pub(crate) fn prompt_template(format: &ChatFormat, instruction_format: bool) -> Option<String> {
    instruction_format
        .then(|| instruction_markers(&format.vocabulary))
        .flatten()
        .or_else(|| format.effective_template())
}

/// The prompt of a transcription on a model prompted in the bracket instruction format: the
/// clip alone in the user turn, then the language when one is given and the transcription
/// marker, which is what makes the model write the words instead of answering them.
pub(crate) fn transcription_prompt(
    tower: &crate::inference::engine::model_backend::AudioInput,
    language: Option<&str>,
) -> String {
    let language = language.map(|l| format!("lang:{l}")).unwrap_or_default();
    format!(
        "[INST]{}{}[/INST]{language}[TRANSCRIBE]",
        tower.begin, tower.placeholder
    )
}

/// Whether any user turn carries audio.
pub(crate) fn carries_audio(messages: &[Message]) -> bool {
    messages
        .iter()
        .any(|m| m.role == "user" && m.audios.as_ref().is_some_and(|a| !a.is_empty()))
}

/// The clip the speech tower reads: the first clip of the last user turn that carries one.
pub(crate) fn last_user_audio(messages: &[Message]) -> Option<&str> {
    messages
        .iter()
        .rev()
        .filter(|m| m.role == "user")
        .find_map(|m| m.audios.as_ref()?.first())
        .map(String::as_str)
}

/// The clip the vision tower reads: the first clip of the last user turn that carries one.
pub(crate) fn last_user_video(messages: &[Message]) -> Option<&str> {
    messages
        .iter()
        .rev()
        .filter(|m| m.role == "user")
        .find_map(|m| m.videos.as_ref()?.first())
        .map(String::as_str)
}

/// Where a clip's embeddings go in a Qwen3-VL prompt: each temporal patch at its time, as
/// `<t seconds>` and the image sentinel, the whole clip between the vision markers.
fn clip_placeholder(times: &[f64]) -> String {
    let patches: String = times
        .iter()
        .map(|t| format!("<{t:.1} seconds>{QWEN35_IMAGE_SENTINEL}"))
        .collect();
    format!("<|vision_start|>{patches}<|vision_end|>")
}

/// The messages with `placeholder` put in front of the last user turn that carries a clip.
fn with_clip_placeholder(messages: &[Message], placeholder: &str) -> Vec<Message> {
    let mut msgs = messages.to_vec();
    if let Some(um) = msgs
        .iter_mut()
        .rev()
        .find(|m| m.role == "user" && m.videos.as_ref().is_some_and(|v| !v.is_empty()))
    {
        um.content = format!("{placeholder}{}", um.content);
    }
    msgs
}

/// Whether any user turn carries an image.
pub(crate) fn carries_images(messages: &[Message]) -> bool {
    messages
        .iter()
        .any(|m| m.role == "user" && m.images.as_ref().is_some_and(|i| !i.is_empty()))
}

/// The images the vision encoder reads: the last user turn's, empty when it has none.
pub(crate) fn last_user_images(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.images.clone())
        .unwrap_or_default()
}

/// Render a request against a template, the tool-call format read from the template and
/// then from `vocabulary`, the format markers the model's vocabulary holds. Pure: the same
/// inputs give the same prompt on every node, which is what lets a peer be asked about the
/// prompt this node would run.
pub(crate) fn build_prompt(
    spec: &PromptSpec<'_>,
    template: Option<&str>,
    vocabulary: &str,
    vision_sentinel: bool,
    audio_sentinel: Option<&str>,
) -> PreparedPrompt {
    let tools_active = crate::api::tool_calls::should_inject_tools(spec.tools, spec.tool_choice);
    let tool_format = crate::api::tool_calls::detect_tool_format(template, vocabulary);
    let mut owned: Option<Vec<Message>> = None;
    if vision_sentinel && carries_images(spec.messages) {
        owned = Some(with_vision_sentinel(spec.messages));
    }
    if let Some(sentinel) = audio_sentinel.filter(|_| carries_audio(spec.messages)) {
        owned = Some(with_audio_sentinel(
            owned.as_deref().unwrap_or(spec.messages),
            sentinel,
        ));
    }
    let messages: &[Message] = owned.as_deref().unwrap_or(spec.messages);
    // An answer a grammar constrains from its first token has no room to think: a prompt that
    // opens a thinking block would file the whole constrained answer as reasoning.
    let constrained = spec.output_grammar.is_some()
        || spec
            .tools
            .filter(|_| tools_active)
            .is_some_and(|_| crate::api::tool_calls::forced_call(spec.tool_choice).is_some());
    let thinking = if constrained {
        Some("disabled")
    } else {
        spec.thinking
    };
    let thinking_off = thinking == Some("disabled");
    // A template that reads `reasoning_effort` is handed the level the request names, or the
    // nearest level the template accepts.
    // A level the request hands the template itself stays.
    let mut options = spec.template.clone();
    if let Some(level) = thinking
        .zip(template)
        .and_then(|(level, t)| super::prompt_format::template_effort(t, level))
    {
        options
            .variables
            .entry("reasoning_effort")
            .or_insert_with(|| serde_json::json!(level));
    }
    let render = |messages: &[Message]| -> String {
        let mut prompt = match spec.tools.filter(|_| tools_active) {
            Some(tools) if template_takes_tools(template) => format_chat_prompt_with_tools_opts(
                messages,
                template,
                tools,
                thinking_off,
                &options,
            ),
            Some(tools) if template_is_harmony(template) => format_harmony(messages, Some(tools)),
            Some(tools) if template_is_mistral_tools(template) => {
                format_mistral_tools(messages, template.unwrap_or_default(), Some(tools))
            }
            Some(tools) => {
                let directive = crate::api::tool_calls::tool_choice_directive(spec.tool_choice);
                let flat = crate::api::tool_calls::flatten_messages(
                    messages,
                    tool_format,
                    tools,
                    directive.as_deref(),
                );
                format_chat_prompt_opts(&flat, template, thinking_off, &options)
            }
            None => format_chat_prompt_opts(messages, template, thinking_off, &options),
        };
        apply_thinking_preference(&mut prompt, thinking, template);
        if options.continue_final_message {
            prompt = continued(prompt, messages);
        }
        prompt
    };
    let prompt = render(messages);
    let stable_prefix = stable_prefix_len(messages, &prompt, &render);
    let thinking_opened = crate::api::thinking::prompt_opens_thinking(&prompt);
    let forced = spec
        .tools
        .filter(|_| tools_active)
        .zip(crate::api::tool_calls::forced_call(spec.tool_choice))
        .map(|(tools, only)| {
            format!(
                "json_schema:{}",
                crate::api::tool_calls::forced_call_schema(tools, only.as_deref())
            )
        });
    // A call the client leaves to the model is held to the format's call grammar from its
    // opener to its end, and the text around it stays free.
    let lazy = spec
        .tools
        .filter(|_| tools_active)
        .and_then(|tools| {
            crate::api::tool_grammar::lazy_tool_spec(tool_format, tools, thinking_opened)
        })
        .map(|lazy| lazy.to_spec());
    PreparedPrompt {
        prompt,
        tools_active,
        tool_format,
        grammar: spec.output_grammar.clone().or(forced).or(lazy),
        thinking_opened,
        stable_prefix,
        reasoning_close: template.and_then(super::prompt_format::reasoning_close),
    }
}

/// The prompt of an encoder-decoder without a chat template: the last user message alone,
/// which its encoder reads as the input.
pub(crate) fn text_to_text_prompt(messages: &[Message]) -> PreparedPrompt {
    let prompt = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();
    PreparedPrompt {
        prompt,
        tools_active: false,
        tool_format: ToolFormat::Hermes,
        grammar: None,
        thinking_opened: false,
        stable_prefix: None,
        reasoning_close: None,
    }
}

/// Bytes of `prompt` that the next turn of its conversation renders the same: the prompt up to
/// where the template opens the assistant's turn differently for an answer than for a turn to
/// be written. Found by rendering the conversation again with an answer after it and keeping
/// what the two have in common. `None` when the conversation already ends on an answer, or the
/// two have nothing to share.
fn stable_prefix_len(
    messages: &[Message],
    prompt: &str,
    render: &dyn Fn(&[Message]) -> String,
) -> Option<usize> {
    if messages.last().is_none_or(|m| m.role == "assistant") {
        return None;
    }
    let mut answered = messages.to_vec();
    answered.push(Message::new("assistant".to_string(), "ok".to_string()));
    let next = render(&answered);
    let mut shared = prompt
        .bytes()
        .zip(next.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    while shared > 0 && !prompt.is_char_boundary(shared) {
        shared -= 1;
    }
    (shared > 0).then_some(shared)
}

impl APIServer {
    /// A model's chat format: the one cached on its loaded engine, else the one read from
    /// its files (cached on the engine for next time).
    pub(crate) async fn chat_format_for(&self, model_name: &str) -> ChatFormat {
        let cached = {
            let engines = self.engines.read().await;
            engines
                .iter()
                .find(|e| e.model_id == model_name)
                .and_then(|e| e.chat_format.clone())
        };
        if let Some(format) = cached {
            return format;
        }
        let read = self.read_chat_format(model_name);
        let mut engines = self.engines.write().await;
        if let Some(entry) = engines.iter_mut().find(|e| e.model_id == model_name) {
            entry.chat_format = Some(read.clone());
        }
        read
    }

    /// The chat template a model is prompted with: its declared one, else the fingerprint
    /// its vocabulary's markers choose.
    pub(crate) async fn chat_template_for(&self, model_name: &str) -> Option<String> {
        self.chat_format_for(model_name).await.effective_template()
    }

    /// The prompt a request prefills on `engine`. With no engine (the model is not
    /// loaded here) the vision sentinel is left out: only a loaded model says whether it
    /// reads one.
    pub(crate) async fn prepare_prompt(
        &self,
        model_name: &str,
        engine: Option<&LlmEngine>,
        spec: &PromptSpec<'_>,
    ) -> PreparedPrompt {
        let format = self.chat_format_for(model_name).await;
        // A clip the loaded model reads: the prompt states each of its temporal patches, at its
        // time, where the tower's embeddings go. A clip it cannot read is refused at admission.
        let with_clip = match (engine, last_user_video(spec.messages)) {
            (Some(e), Some(clip)) => match e.clip_patch_times(clip).await {
                Ok(Some(times)) => Some(with_clip_placeholder(
                    spec.messages,
                    &clip_placeholder(&times),
                )),
                _ => None,
            },
            _ => None,
        };
        let clip_spec = with_clip.as_deref().map(|messages| PromptSpec {
            messages,
            tools: spec.tools,
            tool_choice: spec.tool_choice,
            thinking: spec.thinking,
            output_grammar: spec.output_grammar.clone(),
            template: spec.template.clone(),
        });
        let spec = clip_spec.as_ref().unwrap_or(spec);
        let vision = match engine {
            Some(e) if carries_images(spec.messages) => e.is_qwen35_vision().await,
            _ => false,
        };
        let tower = match engine {
            Some(e) => e.audio_input().await,
            None => None,
        };
        let template = prompt_template(
            &format,
            tower.as_ref().is_some_and(|a| a.instruction_format),
        );
        if format.text_to_text && template.is_none() {
            return text_to_text_prompt(spec.messages);
        }
        // What opens a clip and marks where its embeddings go, as the loaded model's tower
        // declares it.
        let audio = tower
            .filter(|_| carries_audio(spec.messages))
            .map(|a| format!("{}{}", a.begin, a.placeholder));
        build_prompt(
            spec,
            template.as_deref(),
            &format.vocabulary,
            vision,
            audio.as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::engine::llm_engine::LazyToolSpec;

    fn tool(name: &str) -> Tool {
        serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}}
        }))
        .unwrap()
    }

    fn user(text: &str, images: Option<Vec<String>>) -> Message {
        let mut m = Message::new("user".to_string(), text.to_string());
        m.images = images;
        m
    }

    fn spec<'a>(
        messages: &'a [Message],
        tools: Option<&'a Vec<Tool>>,
        choice: Option<&'a serde_json::Value>,
    ) -> PromptSpec<'a> {
        PromptSpec {
            messages,
            tools,
            tool_choice: choice,
            thinking: None,
            output_grammar: None,
            template: Default::default(),
        }
    }

    /// A clip's prompt states each temporal patch at its time between the vision markers, and
    /// goes in front of the text of the last user turn that carries a clip.
    #[test]
    fn a_clip_states_each_patch_at_its_time() {
        let p = clip_placeholder(&[0.5, 1.5]);
        let one = QWEN35_IMAGE_SENTINEL;
        assert_eq!(
            p,
            format!("<|vision_start|><0.5 seconds>{one}<1.5 seconds>{one}<|vision_end|>")
        );
        let mut clip = Message::new("user".to_string(), "what happens?".to_string());
        clip.videos = Some(vec!["AAAA".to_string()]);
        let msgs = [user("hello", None), clip, user("and then?", None)];
        let out = with_clip_placeholder(&msgs, &p);
        assert_eq!(out[0].content, "hello");
        assert_eq!(out[1].content, format!("{p}what happens?"));
        assert_eq!(out[2].content, "and then?");
    }

    const CHATML: &str ="{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{{ '<|im_start|>assistant\\n' }}";

    /// A required call constrains the generation to the call object in both dialects.
    #[test]
    fn a_required_call_is_a_grammar_in_every_dialect() {
        let msgs = [user("hi", None)];
        let tools = vec![tool("get_weather"), tool("get_time")];
        for choice in [
            serde_json::json!("required"),
            serde_json::json!({"type": "any"}),
        ] {
            let p = build_prompt(
                &spec(&msgs, Some(&tools), Some(&choice)),
                Some(CHATML),
                "",
                false,
                None,
            );
            let g = p.grammar.expect("a required call must set a grammar");
            assert!(g.contains("get_weather") && g.contains("get_time"), "{g}");
        }
        for choice in [
            serde_json::json!({"type": "function", "function": {"name": "get_time"}}),
            serde_json::json!({"type": "tool", "name": "get_time"}),
        ] {
            let p = build_prompt(
                &spec(&msgs, Some(&tools), Some(&choice)),
                Some(CHATML),
                "",
                false,
                None,
            );
            let g = p.grammar.expect("a named call must set a grammar");
            assert!(g.contains("get_time") && !g.contains("get_weather"), "{g}");
        }
        let auto = serde_json::json!("auto");
        let p = build_prompt(
            &spec(&msgs, Some(&tools), Some(&auto)),
            Some(CHATML),
            "",
            false,
            None,
        );
        let g = p
            .grammar
            .expect("a call left to the model has a call grammar");
        assert!(LazyToolSpec::from_spec(&g).is_some(), "{g}");
    }

    /// A call the model may write is held to the format's call grammar from its opener: the
    /// grammar names every tool and starts in the reasoning block the prompt opened.
    /// A request without a tool, or with tools switched off, has no grammar.
    #[test]
    fn a_call_left_to_the_model_is_held_from_its_opener() {
        let msgs = [user("hi", None)];
        let tools = vec![tool("get_weather"), tool("get_time")];
        let auto = serde_json::json!("auto");
        for choice in [None, Some(&auto)] {
            let p = build_prompt(
                &spec(&msgs, Some(&tools), choice),
                Some(CHATML),
                "",
                false,
                None,
            );
            let g = p.grammar.expect("a tool request has a call grammar");
            let lazy = LazyToolSpec::from_spec(&g)
                .expect("a lazy grammar")
                .unwrap();
            assert!(lazy.triggers.contains(&"<tool_call>".to_string()));
            assert!(lazy.lark.contains("get_weather") && lazy.lark.contains("get_time"));
            assert_eq!(lazy.opened_reasoning, None);
        }
        let thinking = format!("{{# enable_thinking #}}{CHATML}");
        let p = build_prompt(
            &spec(&msgs, Some(&tools), None),
            Some(&thinking),
            "",
            false,
            None,
        );
        let lazy = LazyToolSpec::from_spec(&p.grammar.unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(p.thinking_opened, lazy.opened_reasoning.is_some());
        let none = serde_json::json!("none");
        for (tools, choice) in [(None, None), (Some(&tools), Some(&none))] {
            let p = build_prompt(&spec(&msgs, tools, choice), Some(CHATML), "", false, None);
            assert!(p.grammar.is_none());
        }
    }

    /// The audio sentinel goes in front of the last user turn with a clip, and only when
    /// the model's tower declares one.
    #[test]
    fn the_audio_sentinel_leads_the_last_turn_with_a_clip() {
        let mut clip = user("what is said?", None);
        clip.audios = Some(vec!["AAAA".to_string()]);
        let msgs = [user("hello", None), clip];
        let p = build_prompt(
            &spec(&msgs, None, None),
            Some(CHATML),
            "",
            false,
            Some("<a><b>"),
        );
        assert_eq!(p.prompt.matches("<a><b>").count(), 1);
        assert!(p.prompt.contains("<a><b>what is said?"));
        let p = build_prompt(&spec(&msgs, None, None), Some(CHATML), "", false, None);
        assert!(!p.prompt.contains("<a><b>"));
        assert_eq!(last_user_audio(&msgs), Some("AAAA"));
    }

    /// A model prompted in the bracket instruction format is rendered by that format's
    /// writer, not by a file template that writes a default system turn; any other model
    /// keeps its file's template.
    #[test]
    fn an_instruction_format_model_ignores_the_files_template() {
        let format = ChatFormat {
            template: Some(
                "{% set default_system_message = 'You are an agent.' %}{{ bos_token }}\
                 [SYSTEM_PROMPT]{{ default_system_message }}[/SYSTEM_PROMPT]\
                 {% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"
                    .to_string(),
            ),
            vocabulary: "[INST][SYSTEM_PROMPT][TOOL_CALLS]".to_string(),
            bare_package: false,
            text_to_text: false,
        };
        let mut clip = user("Transcribe this audio", None);
        clip.audios = Some(vec!["AAAA".to_string()]);
        let msgs = [clip];
        let render = |instruction_format: bool| {
            let template = prompt_template(&format, instruction_format);
            build_prompt(
                &spec(&msgs, None, None),
                template.as_deref(),
                &format.vocabulary,
                false,
                Some("[BEGIN_AUDIO][AUDIO]"),
            )
            .prompt
        };
        assert_eq!(
            render(true),
            "[INST][BEGIN_AUDIO][AUDIO]Transcribe this audio[/INST]"
        );
        assert!(render(false).contains("You are an agent."));
    }

    /// A transcription on an instruction-format model holds the clip alone, the language and
    /// the transcription marker; without a language the marker follows the turn directly.
    #[test]
    fn a_transcription_prompt_ends_in_the_marker() {
        let tower = crate::inference::engine::model_backend::AudioInput {
            sample_rate: 16_000,
            placeholder: "[AUDIO]".to_string(),
            begin: "[BEGIN_AUDIO]".to_string(),
            instruction_format: true,
        };
        assert_eq!(
            transcription_prompt(&tower, Some("en")),
            "[INST][BEGIN_AUDIO][AUDIO][/INST]lang:en[TRANSCRIBE]"
        );
        assert_eq!(
            transcription_prompt(&tower, None),
            "[INST][BEGIN_AUDIO][AUDIO][/INST][TRANSCRIBE]"
        );
    }

    /// `none` switches tools off in both dialects, and a structured output wins over a
    /// required call.
    #[test]
    fn none_disables_tools_and_output_grammar_wins() {
        let msgs = [user("hi", None)];
        let tools = vec![tool("f")];
        for choice in [
            serde_json::json!("none"),
            serde_json::json!({"type": "none"}),
        ] {
            let p = build_prompt(
                &spec(&msgs, Some(&tools), Some(&choice)),
                Some(CHATML),
                "",
                false,
                None,
            );
            assert!(!p.tools_active);
            assert!(p.grammar.is_none());
        }
        let required = serde_json::json!("required");
        let mut s = spec(&msgs, Some(&tools), Some(&required));
        s.output_grammar = Some("json_object".to_string());
        let p = build_prompt(&s, Some(CHATML), "", false, None);
        assert_eq!(p.grammar.as_deref(), Some("json_object"));
    }

    /// The sentinel goes in front of the last user turn with images, and only when asked.
    #[test]
    fn the_vision_sentinel_marks_the_last_image_turn() {
        let msgs = [
            user("first", Some(vec!["a".to_string()])),
            user("second", Some(vec!["b".to_string()])),
        ];
        let p = build_prompt(&spec(&msgs, None, None), Some(CHATML), "", true, None);
        assert_eq!(p.prompt.matches(QWEN35_IMAGE_SENTINEL).count(), 1);
        assert!(p.prompt.contains(&format!("{QWEN35_IMAGE_SENTINEL}second")));
        let p = build_prompt(&spec(&msgs, None, None), Some(CHATML), "", false, None);
        assert!(!p.prompt.contains(QWEN35_IMAGE_SENTINEL));
    }

    /// A disabled preference closes the thinking block of a template that has one, and
    /// leaves a template without one as it is.
    #[test]
    fn a_disabled_preference_closes_thinking() {
        let msgs = [user("hi", None)];
        let mut s = spec(&msgs, None, None);
        s.thinking = Some("disabled");
        let thinking = format!("{{# enable_thinking #}}{CHATML}");
        let p = build_prompt(&s, Some(&thinking), "", false, None);
        assert!(
            p.prompt.ends_with("<think>\n\n</think>\n\n"),
            "{}",
            p.prompt
        );
        let p = build_prompt(&s, Some(CHATML), "", false, None);
        assert!(
            p.prompt.ends_with("<|im_start|>assistant\n"),
            "{}",
            p.prompt
        );
    }

    /// A reasoning template given tools and no thinking preference renders its own default,
    /// here an opened thinking block.
    /// A caller that turns thinking off gets the template's own closed block.
    #[test]
    fn tools_leave_the_template_its_own_thinking_default() {
        const TEMPLATE: &str = "{%- set enable_thinking = enable_thinking if enable_thinking \
                                is defined else true %}{%- if tools %}<|im_start|>system\n\
                                {%- for t in tools %}{{ t.function.name }}\n{%- endfor %}\
                                <|im_end|>\n{%- endif %}{%- for m in messages %}<|im_start|>\
                                {{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\
                                {%- if enable_thinking %}{{- '<|im_start|>assistant\n<think>\n' }}\
                                {%- else %}{{- '<|im_start|>assistant\n<think></think>' }}\
                                {%- endif %}";
        let msgs = [user("find the retry loop", None)];
        let tools = vec![tool("lsp_symbols")];
        let s = spec(&msgs, Some(&tools), None);
        let p = build_prompt(&s, Some(TEMPLATE), "", false, None);
        assert!(p.tools_active);
        assert!(p.prompt.contains("lsp_symbols"), "{}", p.prompt);
        assert!(
            p.prompt.ends_with("<|im_start|>assistant\n<think>\n"),
            "{}",
            p.prompt
        );
        assert!(p.thinking_opened);
        let mut s = spec(&msgs, Some(&tools), None);
        s.thinking = Some("disabled");
        let p = build_prompt(&s, Some(TEMPLATE), "", false, None);
        assert!(
            p.prompt.ends_with("<|im_start|>assistant\n<think></think>"),
            "{}",
            p.prompt
        );
        assert!(!p.thinking_opened);
    }

    /// A grammar-constrained answer is the content, whatever the template does by default:
    /// the prompt closes the thinking block so the constrained text is not read as reasoning.
    #[test]
    fn a_grammar_closes_thinking_for_the_answer_it_constrains() {
        let msgs = [user("hi", None)];
        let mut s = spec(&msgs, None, None);
        s.output_grammar = Some("json_object".to_string());
        let thinking = format!("{{# enable_thinking #}}{CHATML}");
        let p = build_prompt(&s, Some(&thinking), "", false, None);
        assert!(!p.thinking_opened, "{}", p.prompt);
        assert!(
            p.prompt.ends_with("<think>\n\n</think>\n\n"),
            "{}",
            p.prompt
        );
    }

    #[test]
    fn effort_maps_to_a_thinking_preference() {
        assert_eq!(thinking_from_effort(Some("minimal")), Some("disabled"));
        assert_eq!(thinking_from_effort(Some("HIGH")), Some("high"));
        assert_eq!(thinking_from_effort(Some("xhigh")), Some("xhigh"));
        assert_eq!(thinking_from_effort(Some("max")), Some("max"));
        assert_eq!(thinking_from_effort(Some("other")), Some("enabled"));
        assert_eq!(thinking_from_effort(None), None);
    }

    /// A reasoning cut by its budget is closed the way the template closes the reasoning of a
    /// turn.
    /// The Qwen4-35B-A3B template writes a bare `</think>` before the answer.
    /// The older template of the same architecture writes `\n</think>\n\n`.
    /// A template that renders no reasoning says nothing.
    #[tokio::test]
    async fn a_cut_reasoning_is_closed_as_the_template_closes_it() {
        use crate::api::thinking_budget::{limit, Budget};
        use tokio::sync::mpsc::channel;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp");
        let msgs = [user("hi", None)];
        for (file, closing) in [
            ("qwen4-chat-template.jinja", "</think>"),
            ("chat_template.jinja", "\n</think>\n\n"),
        ] {
            let template = std::fs::read_to_string(dir.join(file)).unwrap();
            let p = build_prompt(&spec(&msgs, None, None), Some(&template), "", false, None);
            assert!(p.thinking_opened, "{file}");
            assert_eq!(p.reasoning_close.as_deref(), Some(closing), "{file}");
            let (tx, rx) = channel(8);
            for chunk in ["a", "b", "c", "d"] {
                tx.try_send(Ok(chunk.to_string())).unwrap();
            }
            drop(tx);
            let budget = Budget {
                tokens: 2,
                opened_by_prompt: p.thinking_opened,
                think_closing: p.reasoning_close.clone(),
            };
            let mut out = limit(rx, budget, move |c| async move {
                let (tx, rx) = channel(1);
                tx.try_send(Ok(format!("<{}>", c.suffix))).unwrap();
                Ok(rx)
            });
            let mut text = String::new();
            while let Some(item) = out.recv().await {
                text.push_str(&item.unwrap());
            }
            assert_eq!(text, format!("ab{closing}<ab{closing}>"), "{file}");
        }
        let p = build_prompt(&spec(&msgs, None, None), Some(CHATML), "", false, None);
        assert_eq!(p.reasoning_close, None);
    }

    /// The Qwen4-35B-A3B template renders each request of the test vector as the reference
    /// renderer does.
    ///
    /// The cases cover the default effort, each level a request can name, thinking off, a turn
    /// with a tool call and tool results given out of order.
    /// A level the template rejects is rendered as the nearest accepted level above it.
    #[test]
    fn the_qwen4_template_renders_as_the_reference_does() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp");
        let template = std::fs::read_to_string(dir.join("qwen4-chat-template.jinja")).unwrap();
        let vector: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("qwen4-template-renders.json")).unwrap(),
        )
        .unwrap();
        let cases = vector["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
            let tools: Option<Vec<Tool>> = case
                .get("tools")
                .map(|t| serde_json::from_value(t.clone()).unwrap());
            let mut s = spec(&messages, tools.as_ref(), None);
            s.thinking = thinking_from_effort(case["reasoning_effort"].as_str());
            let p = build_prompt(&s, Some(&template), "", false, None);
            assert_eq!(p.prompt, case["expected"].as_str().unwrap(), "case {name}");
            assert_eq!(
                p.thinking_opened,
                p.prompt.ends_with("<think>"),
                "case {name}"
            );
        }
    }

    /// A repository that keeps each quantisation in a folder of its own is prompted with the
    /// template its files carry.
    #[test]
    fn a_template_in_a_quantisation_folder_is_found() {
        use crate::tensor::quantized::gguf_file::Value;
        let dir = crate::test_dir("loken-quant-dir");
        let folder = dir.join("Q4");
        std::fs::create_dir_all(&folder).unwrap();
        let header = [
            (
                "general.architecture".to_string(),
                Value::String("llama".into()),
            ),
            (
                "tokenizer.chat_template".to_string(),
                Value::String("{{ messages[0].content }}".into()),
            ),
        ];
        crate::tensor::gguf_write::write_gguf_with_metadata(&folder.join("m.gguf"), &header, &[])
            .unwrap();
        let format = path_chat_format(&dir);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            format.template.as_deref(),
            Some("{{ messages[0].content }}")
        );
    }

    /// A checkpoint whose only vocabulary file is a tekken file is prompted in the
    /// instruction format its control tokens name.
    #[test]
    fn a_tekken_vocabulary_chooses_the_instruction_format() {
        let dir = crate::test_dir("loken-tekken");
        std::fs::create_dir_all(&dir).unwrap();
        let tekken = serde_json::json!({
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
            ],
            "vocab": [],
        });
        std::fs::write(dir.join("tekken.json"), tekken.to_string()).unwrap();
        let format = path_chat_format(&dir);
        std::fs::remove_dir_all(&dir).ok();
        let template = format
            .effective_template()
            .expect("a template from the vocabulary");
        let p = build_prompt(
            &spec(&[user("hi", None)], None, None),
            Some(&template),
            "",
            false,
            None,
        );
        assert!(p.prompt.contains("[INST]hi[/INST]"), "{}", p.prompt);
    }

    /// A checkpoint whose tokenizer configuration declares no template is prompted as given
    /// when it stops on the plain end of text, and in its vocabulary's format when it stops
    /// on the token that closes that format's turn.
    #[test]
    fn a_checkpoint_declaring_no_template_is_prompted_by_its_stop_tokens() {
        let format_with = |eos: u64| {
            let dir = crate::test_dir(&format!("loken-base-{eos}"));
            std::fs::create_dir_all(&dir).unwrap();
            let config = serde_json::json!({
                "eos_token": "<eos>",
                "added_tokens_decoder": {
                    "1": {"content": "<eos>", "special": true},
                    "106": {"content": "<start_of_turn>", "special": true},
                    "107": {"content": "<end_of_turn>", "special": true},
                },
            });
            std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
            let generation = serde_json::json!({"eos_token_id": [1, eos]});
            std::fs::write(dir.join("generation_config.json"), generation.to_string()).unwrap();
            let format = path_chat_format(&dir);
            std::fs::remove_dir_all(&dir).ok();
            format
        };
        assert_eq!(format_with(1).effective_template(), None);
        assert!(format_with(107)
            .effective_template()
            .is_some_and(|t| t.contains("<start_of_turn>")));
    }

    /// The part of a prompt the conversation's next turn renders the same ends where the template
    /// opens the assistant's turn differently for an answer than for a turn to be written.
    #[test]
    fn the_shared_part_ends_where_the_assistants_turn_opens() {
        let render = |messages: &[Message]| -> String {
            let mut out = String::new();
            for m in messages {
                if m.role == "assistant" {
                    out += &format!(
                        "<|im_start|>assistant\n<think>\n\n</think>\n\n{}<|im_end|>\n",
                        m.content
                    );
                } else {
                    out += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content);
                }
            }
            out + "<|im_start|>assistant\n<think>\n"
        };
        let first = [user("question", None)];
        let prompt = render(&first);
        let shared = stable_prefix_len(&first, &prompt, &render).unwrap();
        assert_eq!(
            &prompt[..shared],
            "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        // The next turn's prompt begins with the shared part, whatever the answer was.
        let mut next = first.to_vec();
        next.push(Message::new(
            "assistant".to_string(),
            "a long answer".to_string(),
        ));
        next.push(user("more", None));
        assert!(render(&next).starts_with(&prompt[..shared]));
        let again = stable_prefix_len(&next, &render(&next), &render).unwrap();
        assert!(render(&next)[..again].starts_with(&prompt[..shared]));
    }

    /// vLLM's template options: no assistant opener without `add_generation_prompt`, a
    /// continued final message left open, and the request's variables in the template.
    #[test]
    fn the_template_options_reach_the_render() {
        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}{% if greeting is defined %}{{ greeting }}{% endif %}";
        let msgs = [user("hi", None)];
        let render = |opts: TemplateOptions, msgs: &[Message]| {
            let mut sp = spec(msgs, None, None);
            sp.template = opts;
            build_prompt(&sp, Some(template), "", false, None).prompt
        };
        assert_eq!(
            render(TemplateOptions::default(), &msgs),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        let closed = TemplateOptions {
            add_generation_prompt: false,
            ..TemplateOptions::default()
        };
        assert_eq!(render(closed, &msgs), "<|im_start|>user\nhi<|im_end|>\n");
        let mut vars = serde_json::Map::new();
        vars.insert("greeting".into(), serde_json::json!("hello"));
        let with_vars = TemplateOptions {
            variables: vars,
            ..TemplateOptions::default()
        };
        assert!(render(with_vars, &msgs).ends_with("assistant\nhello"));
        let prefilled = [
            user("hi", None),
            Message::new("assistant".to_string(), "The answer is".to_string()),
        ];
        let continued = TemplateOptions {
            add_generation_prompt: false,
            continue_final_message: true,
            ..TemplateOptions::default()
        };
        assert_eq!(
            render(continued, &prefilled),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nThe answer is"
        );
    }

    /// `enable_thinking` among the template variables is the thinking preference.
    #[test]
    fn enable_thinking_is_the_thinking_preference() {
        let mut vars = serde_json::Map::new();
        assert_eq!(thinking_from_variables(&vars), None);
        vars.insert("enable_thinking".into(), serde_json::json!(false));
        assert_eq!(thinking_from_variables(&vars), Some("disabled"));
        vars.insert("enable_thinking".into(), serde_json::json!(true));
        assert_eq!(thinking_from_variables(&vars), Some("enabled"));
    }

    /// A conversation that already ends on an answer has no turn to share.
    #[test]
    fn a_conversation_ending_on_an_answer_shares_nothing() {
        let render = |_: &[Message]| String::from("x");
        let ended = [Message::new("assistant".to_string(), "done".to_string())];
        assert_eq!(stable_prefix_len(&ended, "x", &render), None);
    }

    /// An encoder-decoder without a template reads the last user message alone.
    #[test]
    fn a_text_to_text_prompt_is_the_last_user_message() {
        let msgs = [
            Message::new("system".to_string(), "Be brief.".to_string()),
            user("translate English to French: Hello", None),
            Message::new("assistant".to_string(), "Bonjour".to_string()),
            user("translate English to German: How old are you?", None),
        ];
        let p = text_to_text_prompt(&msgs);
        assert_eq!(p.prompt, "translate English to German: How old are you?");
        assert!(!p.tools_active && p.grammar.is_none());
    }
}
