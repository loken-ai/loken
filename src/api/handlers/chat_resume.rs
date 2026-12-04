//! The resumption of a relayed OpenAI chat stream whose peer stopped mid-answer.
//!
//! The relaying node keeps the text the client received.
//! When the peer stops before `[DONE]`, the node asks itself to continue that text.
//! The continuation's chunks follow the relayed ones in the same stream.
//! They carry the `id` and `created` of the relayed answer, so the client reads one answer.

use axum::body::Bytes;
use futures::stream::BoxStream;
use futures::StreamExt;
use serde_json::Value;

/// The keys that cap the length of a chat answer, in tokens.
const CAP_KEYS: [&str; 2] = ["max_completion_tokens", "max_tokens"];

/// The data line that ends an OpenAI event stream.
const DONE_EVENT: &[u8] = b"data: [DONE]\n\n";

/// The separator between 2 events of an event stream.
const EVENT_END: &[u8] = b"\n\n";

/// The fields of a chunk that name the answer it belongs to.
const IDENTITY_KEYS: [&str; 2] = ["id", "created"];

/// The body that asks this node to continue `text`, the answer a peer started to `original`.
///
/// The answer so far becomes the final assistant message, and the template continues it.
/// A cap on the answer's length is lowered by the `pieces` already sent.
/// `None` when the original cap is spent or the body has no messages.
pub(crate) fn continuation_body(original: &Value, text: &str, pieces: u64) -> Option<Value> {
    let mut body = original.clone();
    let fields = body.as_object_mut()?;
    for key in CAP_KEYS {
        if let Some(cap) = fields.get(key).and_then(Value::as_u64) {
            let left = cap.checked_sub(pieces).filter(|&n| n > 0)?;
            fields.insert(key.to_string(), left.into());
        }
    }
    let continued_already = fields
        .get("continue_final_message")
        .and_then(Value::as_bool)
        == Some(true);
    let messages = fields.get_mut("messages")?.as_array_mut()?;
    // A request that continued its own assistant message gets that message extended.
    let extends = continued_already
        && messages
            .last()
            .is_some_and(|m| m["role"] == "assistant" && m["content"].is_string());
    if extends {
        let last = messages.last_mut()?;
        let started = last["content"].as_str().unwrap_or_default().to_string();
        last["content"] = Value::String(started + text);
    } else {
        messages.push(serde_json::json!({ "role": "assistant", "content": text }));
    }
    fields.insert("continue_final_message".to_string(), Value::Bool(true));
    fields.insert("add_generation_prompt".to_string(), Value::Bool(false));
    // The client already holds the text so far, so the continuation does not echo it.
    if fields.contains_key("echo") {
        fields.insert("echo".to_string(), Value::Bool(false));
    }
    Some(body)
}

/// What an OpenAI chat stream has passed on so far, read event by event.
///
/// Only complete events are passed on.
/// An event the stream cut in half stays here and never reaches the client.
#[derive(Default)]
pub(crate) struct ChatRelayState {
    /// Bytes of the event not yet complete.
    pending: Vec<u8>,
    /// The text of the `choices[0].delta.content` pieces passed on.
    text: String,
    /// The number of non-empty content pieces passed on.
    pieces: u64,
    /// Whether a piece carried `delta.tool_calls`.
    tool_call: bool,
    /// Whether a piece carried a choice other than the first.
    other_choice: bool,
    /// Whether the first choice carried a `finish_reason`.
    finished: bool,
    /// Whether the stream carried its `[DONE]` event.
    done: bool,
    /// Whether the first data event is dropped when it carries only the role.
    skip_role_opening: bool,
    /// Whether a data event has been read.
    opened: bool,
    /// The identity fields of the first chunk read.
    identity: serde_json::Map<String, Value>,
    /// The identity fields every chunk passed on is given, where it carries them.
    renamed: serde_json::Map<String, Value>,
}

impl ChatRelayState {
    /// The state of a continuation, whose opening chunk with only the role is dropped.
    /// Its chunks are given the identity fields of `answer`, the answer it continues.
    pub(crate) fn continuation(answer: serde_json::Map<String, Value>) -> Self {
        Self {
            skip_role_opening: true,
            renamed: answer,
            ..Self::default()
        }
    }

    /// Read a chunk of the stream and return the complete events the client may receive.
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Vec<u8> {
        self.pending.extend_from_slice(chunk);
        let Some(end) = self
            .pending
            .windows(EVENT_END.len())
            .rposition(|w| w == EVENT_END)
        else {
            return Vec::new();
        };
        let rest = self.pending.split_off(end + EVENT_END.len());
        let complete = std::mem::replace(&mut self.pending, rest);
        let mut passed = Vec::with_capacity(complete.len());
        let mut from = 0;
        while let Some(at) = complete[from..]
            .windows(EVENT_END.len())
            .position(|w| w == EVENT_END)
        {
            let event = &complete[from..from + at + EVENT_END.len()];
            if let Some(kept) = self.read_event(event) {
                passed.extend_from_slice(&kept);
            }
            from += at + EVENT_END.len();
        }
        passed
    }

    /// Record one complete event and return what is passed on of it.
    /// `None` drops the event.
    fn read_event(&mut self, event: &[u8]) -> Option<Vec<u8>> {
        let text = String::from_utf8_lossy(event);
        let data: String = text
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|d| d.strip_prefix(' ').unwrap_or(d))
            .collect::<Vec<_>>()
            .join("\n");
        if data.is_empty() {
            return Some(event.to_vec());
        }
        let first = !self.opened;
        self.opened = true;
        if data == "[DONE]" {
            self.done = true;
            return Some(event.to_vec());
        }
        let Ok(mut chunk) = serde_json::from_str::<Value>(&data) else {
            return Some(event.to_vec());
        };
        if first {
            for key in IDENTITY_KEYS {
                if let Some(v) = chunk.get(key) {
                    self.identity.insert(key.to_string(), v.clone());
                }
            }
        }
        let choices = chunk["choices"].as_array().cloned().unwrap_or_default();
        if first && self.skip_role_opening && role_only(&choices) {
            return None;
        }
        for choice in &choices {
            if choice["index"].as_u64().unwrap_or(0) != 0 {
                self.other_choice = true;
                continue;
            }
            let delta = &choice["delta"];
            if delta["tool_calls"]
                .as_array()
                .is_some_and(|calls| !calls.is_empty())
            {
                self.tool_call = true;
            }
            if let Some(piece) = delta["content"].as_str().filter(|p| !p.is_empty()) {
                self.text.push_str(piece);
                self.pieces += 1;
            }
            if !choice["finish_reason"].is_null() {
                self.finished = true;
            }
        }
        Some(self.renamed_event(event, &mut chunk))
    }

    /// `event`, its chunk given the identity fields of the answer it continues.
    /// An event whose chunk already carries them passes as it is.
    fn renamed_event(&self, event: &[u8], chunk: &mut Value) -> Vec<u8> {
        let Some(fields) = chunk.as_object_mut() else {
            return event.to_vec();
        };
        let mut renamed = false;
        for (key, value) in &self.renamed {
            if let Some(held) = fields.get_mut(key).filter(|held| **held != *value) {
                *held = value.clone();
                renamed = true;
            }
        }
        if !renamed {
            return event.to_vec();
        }
        format!("data: {chunk}\n\n").into_bytes()
    }

    /// The identity fields of the first chunk read.
    pub(crate) fn identity(&self) -> serde_json::Map<String, Value> {
        self.identity.clone()
    }

    /// Whether the stream carried its `[DONE]` event.
    pub(crate) fn done(&self) -> bool {
        self.done
    }

    /// Whether the answer so far can be continued by another node.
    ///
    /// A tool call, a second choice or a finished answer is not continued.
    pub(crate) fn resumable(&self) -> bool {
        !self.done && !self.finished && !self.tool_call && !self.other_choice
    }

    /// Whether the answer is whole without its `[DONE]`: one choice, and it finished.
    pub(crate) fn answered(&self) -> bool {
        self.finished && !self.other_choice
    }

    /// The text passed on and the number of its pieces.
    pub(crate) fn answer(&self) -> (&str, u64) {
        (&self.text, self.pieces)
    }
}

/// Whether a chunk's choices carry the role and nothing else.
fn role_only(choices: &[Value]) -> bool {
    let [choice] = choices else {
        return false;
    };
    let Some(delta) = choice["delta"].as_object() else {
        return false;
    };
    let empty = |v: &Value| match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    };
    delta.contains_key("role")
        && delta.iter().all(|(k, v)| k == "role" || empty(v))
        && choice["finish_reason"].is_null()
}

/// The stream a client receives from a relayed OpenAI chat answer.
///
/// The relayed events pass as they arrive.
/// The stream ends at the relayed `[DONE]` when the peer finishes.
/// A peer that stops after a finished answer gets its `[DONE]` added.
/// A peer that stops mid-answer is followed by the events `resume` returns for the text so far.
/// `closing` ends the stream when the answer cannot be resumed or the continuation fails.
pub(crate) fn resuming_stream<U, R, F>(
    upstream: U,
    resume: R,
    closing: &'static str,
) -> impl futures::Stream<Item = Result<Bytes, std::convert::Infallible>> + Send + 'static
where
    U: futures::Stream<Item = Bytes> + Send + 'static,
    R: FnOnce(String, u64) -> F + Send + 'static,
    F: std::future::Future<Output = Option<BoxStream<'static, Bytes>>> + Send + 'static,
{
    async_stream::stream! {
        let mut relayed = ChatRelayState::default();
        let mut upstream = std::pin::pin!(upstream);
        while let Some(chunk) = upstream.next().await {
            let passed = relayed.push(&chunk);
            if !passed.is_empty() {
                yield Ok(Bytes::from(passed));
            }
        }
        if relayed.done() {
            return;
        }
        if relayed.answered() {
            tracing::warn!("cluster: the peer serving this request stopped after its answer");
            yield Ok(Bytes::from_static(DONE_EVENT));
            return;
        }
        let continued = if relayed.resumable() {
            let (text, pieces) = relayed.answer();
            resume(text.to_string(), pieces).await
        } else {
            None
        };
        let Some(rest) = continued else {
            tracing::warn!("cluster: the peer serving this request stopped before finishing it");
            yield Ok(Bytes::from_static(closing.as_bytes()));
            return;
        };
        tracing::warn!(
            "cluster: the peer serving this request stopped before finishing it - continuing here"
        );
        let mut continuation = ChatRelayState::continuation(relayed.identity());
        let mut rest = std::pin::pin!(rest);
        while let Some(chunk) = rest.next().await {
            let passed = continuation.push(&chunk);
            if !passed.is_empty() {
                yield Ok(Bytes::from(passed));
            }
        }
        if !continuation.done() {
            tracing::warn!("cluster: the continuation of a relayed answer stopped before finishing it");
            yield Ok(Bytes::from_static(closing.as_bytes()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// An event of an OpenAI chat stream carrying `delta` in its first choice.
    fn event(delta: Value) -> String {
        let chunk = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
        });
        format!("data: {chunk}\n\n")
    }

    fn role() -> String {
        event(json!({ "role": "assistant" }))
    }

    fn content(text: &str) -> String {
        event(json!({ "content": text }))
    }

    fn finish() -> String {
        let chunk = json!({
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
        });
        format!("data: {chunk}\n\n")
    }

    const DONE: &str = "data: [DONE]\n\n";
    const CLOSING: &str = "data: {\"error\":{}}\n\ndata: [DONE]\n\n";

    /// The body of a continuation appends the text so far and lowers the cap.
    #[test]
    fn a_continuation_appends_the_answer_and_lowers_the_cap() {
        let original = json!({
            "model": "m",
            "stream": true,
            "max_tokens": 10,
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let body = continuation_body(&original, "Hello wor", 3).unwrap();
        assert_eq!(body["max_tokens"], 7);
        assert_eq!(body["continue_final_message"], true);
        assert_eq!(body["add_generation_prompt"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(
            body["messages"],
            json!([
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": "Hello wor" },
            ])
        );
        assert!(body.get("max_completion_tokens").is_none());
    }

    /// Both caps are lowered, a null cap stays, and a spent cap refuses the continuation.
    #[test]
    fn a_continuation_follows_every_cap_the_body_carries() {
        let original = json!({
            "max_completion_tokens": 5,
            "max_tokens": null,
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let body = continuation_body(&original, "a", 2).unwrap();
        assert_eq!(body["max_completion_tokens"], 3);
        assert!(body["max_tokens"].is_null());
        assert!(continuation_body(&original, "abcde", 5).is_none());
        assert!(continuation_body(&json!({ "max_tokens": 4 }), "a", 1).is_none());
    }

    /// A request that already continued its assistant message gets that message extended.
    #[test]
    fn a_continued_message_is_extended_not_repeated() {
        let original = json!({
            "continue_final_message": true,
            "add_generation_prompt": false,
            "echo": true,
            "messages": [
                { "role": "user", "content": "count" },
                { "role": "assistant", "content": "1, 2" },
            ],
        });
        let body = continuation_body(&original, ", 3", 1).unwrap();
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][1]["content"], "1, 2, 3");
        assert_eq!(body["echo"], false);
    }

    /// The state keeps the content pieces, split across chunks or not.
    #[test]
    fn the_state_keeps_the_content_passed_on() {
        let stream = format!("{}{}{}", role(), content("Hel"), content("lo"));
        let (a, b) = stream.as_bytes().split_at(stream.len() - 7);
        let mut state = ChatRelayState::default();
        let mut passed = state.push(a);
        passed.extend(state.push(b));
        assert_eq!(passed, stream.as_bytes());
        assert_eq!(state.answer(), ("Hello", 2));
        assert!(state.resumable());
        assert!(!state.done());
    }

    /// An event cut short is held back and its content is not counted.
    #[test]
    fn a_cut_event_is_held_back() {
        let whole = content("A");
        let cut = content("B");
        let mut state = ChatRelayState::default();
        let passed = state.push(format!("{whole}{}", &cut[..cut.len() / 2]).as_bytes());
        assert_eq!(passed, whole.as_bytes());
        assert_eq!(state.answer(), ("A", 1));
    }

    /// A tool call, a second choice or a finish bars the resumption, `[DONE]` ends the stream.
    #[test]
    fn the_state_sees_what_bars_a_resumption() {
        let mut tools = ChatRelayState::default();
        tools.push(event(json!({ "tool_calls": [{ "index": 0 }] })).as_bytes());
        assert!(!tools.resumable());

        let mut second = ChatRelayState::default();
        let chunk = json!({ "choices": [{ "index": 1, "delta": { "content": "x" } }] });
        second.push(format!("data: {chunk}\n\n").as_bytes());
        assert!(!second.resumable());
        assert_eq!(second.answer(), ("", 0));

        let mut finished = ChatRelayState::default();
        finished.push(finish().as_bytes());
        assert!(!finished.resumable());

        let mut done = ChatRelayState::default();
        done.push(format!("{}{DONE}", content("x")).as_bytes());
        assert!(done.done());
    }

    /// A continuation drops its opening chunk with the role only, and nothing after it.
    #[test]
    fn a_continuation_drops_its_role_opening() {
        let mut state = ChatRelayState::continuation(Default::default());
        let passed = state.push(format!("{}{}{}", role(), role(), content("x")).as_bytes());
        assert_eq!(passed, format!("{}{}", role(), content("x")).as_bytes());

        let mut state = ChatRelayState::continuation(Default::default());
        let opening = event(json!({ "role": "assistant", "content": "y" }));
        assert_eq!(state.push(opening.as_bytes()), opening.as_bytes());
    }

    /// Collects the stream a client receives.
    fn collect(
        stream: impl futures::Stream<Item = Result<Bytes, std::convert::Infallible>>,
    ) -> String {
        futures::executor::block_on(stream.fold(String::new(), |mut acc, c| async move {
            acc.push_str(std::str::from_utf8(&c.unwrap()).unwrap());
            acc
        }))
    }

    fn chunks(parts: Vec<String>) -> impl futures::Stream<Item = Bytes> + Send + 'static {
        futures::stream::iter(parts.into_iter().map(Bytes::from))
    }

    /// A finished relay passes as it is and never asks for a continuation.
    #[test]
    fn a_finished_relay_is_not_resumed() {
        let parts = vec![role(), content("Hi"), finish(), DONE.to_string()];
        let expected: String = parts.concat();
        let out = collect(resuming_stream(
            chunks(parts),
            |_: String, _: u64| async { panic!("a finished relay is not resumed") },
            CLOSING,
        ));
        assert_eq!(out, expected);
    }

    /// A stopped relay is followed by the continuation, without its role opening.
    #[test]
    fn a_stopped_relay_is_followed_by_its_continuation() {
        let relayed = vec![role(), content("Hel"), content("lo")];
        let cut = content(" there");
        let mut parts = relayed.clone();
        parts.push(cut[..cut.len() / 2].to_string());
        let continuation = vec![
            role(),
            content(" wor"),
            content("ld"),
            finish(),
            DONE.to_string(),
        ];
        let rest = continuation.clone();
        let asked = std::sync::Arc::new(std::sync::Mutex::new(None));
        let seen = asked.clone();
        let out = collect(resuming_stream(
            chunks(parts),
            move |text: String, pieces: u64| async move {
                *seen.lock().unwrap() = Some((text, pieces));
                Some(chunks(rest).boxed())
            },
            CLOSING,
        ));
        assert_eq!(*asked.lock().unwrap(), Some(("Hello".to_string(), 2)));
        assert_eq!(
            out,
            format!("{}{}", relayed.concat(), continuation[1..].concat())
        );
    }

    /// A relay that cannot be resumed, or whose continuation fails, ends with the closing chunk.
    #[test]
    fn an_unresumed_relay_ends_with_the_closing_chunk() {
        let parts = vec![role(), event(json!({ "tool_calls": [{ "index": 0 }] }))];
        let expected = format!("{}{CLOSING}", parts.concat());
        let out = collect(resuming_stream(
            chunks(parts),
            |_: String, _: u64| async { panic!("a tool call is not resumed") },
            CLOSING,
        ));
        assert_eq!(out, expected);

        let parts = vec![role(), content("a")];
        let expected = format!("{}{CLOSING}", parts.concat());
        let out = collect(resuming_stream(
            chunks(parts),
            |_: String, _: u64| async { None },
            CLOSING,
        ));
        assert_eq!(out, expected);

        let parts = vec![role(), content("a")];
        let expected = format!("{}{}{CLOSING}", parts.concat(), content("b"));
        let out = collect(resuming_stream(
            chunks(parts),
            |_: String, _: u64| async { Some(chunks(vec![role(), content("b")]).boxed()) },
            CLOSING,
        ));
        assert_eq!(out, expected, "a continuation that stops is closed");
    }

    /// A continuation's chunks take the `id` and `created` of the answer they continue.
    #[test]
    fn a_continuation_takes_the_identity_of_the_answer() {
        let named = |id: &str, created: u64, delta: Value| {
            let chunk = json!({
                "id": id,
                "created": created,
                "object": "chat.completion.chunk",
                "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
            });
            format!("data: {chunk}\n\n")
        };
        let relayed = vec![
            named("chatcmpl-a", 1, json!({ "role": "assistant" })),
            named("chatcmpl-a", 1, json!({ "content": "Hel" })),
        ];
        let continuation = vec![
            named("chatcmpl-b", 2, json!({ "role": "assistant" })),
            named("chatcmpl-b", 2, json!({ "content": "lo" })),
            DONE.to_string(),
        ];
        let out = collect(resuming_stream(
            chunks(relayed),
            move |_: String, _: u64| async move { Some(chunks(continuation).boxed()) },
            CLOSING,
        ));
        let names: Vec<(Value, Value)> = out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .map(|c| (c["id"].clone(), c["created"].clone()))
            .collect();
        assert_eq!(names, vec![(json!("chatcmpl-a"), json!(1)); 3]);
        assert!(out.ends_with(DONE), "{out}");
    }

    /// A peer that stops after its finished answer gets the `[DONE]` it did not send.
    #[test]
    fn a_relay_stopped_after_its_answer_gets_its_done() {
        let parts = vec![role(), content("a"), finish()];
        let expected = format!("{}{DONE}", parts.concat());
        let out = collect(resuming_stream(
            chunks(parts),
            |_: String, _: u64| async { panic!("a finished answer is not resumed") },
            CLOSING,
        ));
        assert_eq!(out, expected);
    }
}
