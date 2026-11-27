//! An Ollama request with `think: false` gets a `<think>` block back in its answer, tags
//! included, as Ollama returns it.
//! A request with `think: true`, or with no preference, gets the block split out into
//! `thinking`.
//! Both hold on `/api/generate` and `/api/chat`, whole and streamed.
//!
//! The tiny checkpoint writes the same tokens for the same prompt, whatever their words.
//! Renaming 2 of the tokens it writes to the reasoning tags makes it reason.

use super::request_figures_tests::{
    body_text, prompt, server_with_tiny_model, server_with_tiny_vocabulary, MODEL, ROUTES,
};
use super::*;
use serde_json::{json, Value};

/// Tokens each answer may write: enough for a block and an answer after it.
const MAX_TOKENS: u64 = 12;
/// Words of each prompt.
const PROMPT_WORDS: usize = 8;
const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

#[derive(Clone, Copy, Debug)]
enum Route {
    Generate,
    Chat,
}

/// What a route answered: the text of its answer and of its reasoning.
struct Reply {
    response: String,
    thinking: String,
}

/// The JSON lines of an NDJSON body, or the one object of a whole answer.
fn json_lines(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

async fn ask(
    state: &APIServer,
    route: Route,
    words: &str,
    think: Option<bool>,
    stream: bool,
) -> Reply {
    let mut body = json!({
        "model": MODEL,
        "stream": stream,
        "options": {"temperature": 0, "num_predict": MAX_TOKENS, "repeat_penalty": 1.0},
    });
    if let Some(think) = think {
        body["think"] = json!(think);
    }
    let response = match route {
        Route::Generate => {
            body["prompt"] = json!(words);
            body["raw"] = json!(true);
            super::ollama_generate(
                axum::extract::State(state.clone()),
                axum::http::HeaderMap::new(),
                OllamaJson(serde_json::from_value(body).unwrap()),
            )
            .await
        }
        Route::Chat => {
            body["messages"] = json!([{"role": "user", "content": words}]);
            super::ollama_chat(
                axum::extract::State(state.clone()),
                axum::http::HeaderMap::new(),
                OllamaJson(serde_json::from_value(body).unwrap()),
            )
            .await
        }
    }
    .unwrap_or_else(|e| panic!("the {route:?} request is served: {e:?}"));
    let lines = json_lines(&body_text(response).await);
    let field = |key: &str| -> String {
        lines
            .iter()
            .filter_map(|l| match route {
                Route::Generate => l[key].as_str(),
                Route::Chat => l["message"][key].as_str(),
            })
            .collect()
    };
    let answer_key = match route {
        Route::Generate => "response",
        Route::Chat => "content",
    };
    Reply {
        response: field(answer_key),
        thinking: field("thinking"),
    }
}

/// The token each word of an answer of the plain vocabulary stands for.
fn tokens(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|w| {
            w.strip_prefix('t')
                .and_then(|n| n.parse().ok())
                .unwrap_or_else(|| panic!("{w:?} is a word of the plain vocabulary"))
        })
        .collect()
}

/// A prompt and the 2 tokens its answer may take as the reasoning tags, with the answer.
///
/// The opener is the first token written.
/// The closer is the first token not written before it, from the third on, so the block
/// holds at least 1 token.
/// Neither is a token of the prompt nor the unknown token, so renaming them leaves the
/// prompt as it was.
async fn reasoning_tokens(
    plain: &APIServer,
    route: Route,
    think: Option<bool>,
    stream: bool,
    vocab: usize,
) -> (String, u32, u32, String) {
    for first in (1..vocab).step_by(PROMPT_WORDS) {
        let words = prompt(PROMPT_WORDS, vocab, first);
        let reply = ask(plain, route, &words, think, stream).await;
        let written = tokens(&reply.response);
        let prompted = tokens(&words);
        let Some(&open) = written.first() else {
            continue;
        };
        let close = (2..written.len())
            .find(|&k| !written[..k].contains(&written[k]))
            .map(|k| written[k]);
        let Some(close) = close else {
            continue;
        };
        let free = |t: u32| t != 0 && !prompted.contains(&t);
        if free(open) && free(close) {
            return (words, open, close, reply.response);
        }
    }
    panic!("no prompt of the tiny checkpoint is answered with 2 tokens free to rename");
}

/// `text` with each word of a renamed token replaced by its new word.
fn renamed(text: &str, names: &[(u32, &str)]) -> String {
    text.split(' ')
        .map(|w| {
            names
                .iter()
                .find(|(t, _)| w == format!("t{t}"))
                .map_or(w, |(_, name)| name)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn only_think_false_keeps_the_reasoning_in_the_answer() {
    let _one = ROUTES.lock().await;
    let (plain, dir, vocab) = server_with_tiny_model().await;
    let mut dirs = vec![dir];
    let mut servers: std::collections::HashMap<(u32, u32), APIServer> = Default::default();
    let mut departures = Vec::new();
    for route in [Route::Generate, Route::Chat] {
        for think in [Some(false), Some(true), None] {
            for stream in [false, true] {
                let shape = if stream { "streamed" } else { "whole" };
                let case = format!("{route:?} think={think:?} {shape}");
                let (prompt_words, open, close, answer) =
                    reasoning_tokens(&plain, route, think, stream, vocab).await;
                let names = [(open, OPEN), (close, CLOSE)];
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    servers.entry((open, close))
                {
                    let (server, dir, _) = server_with_tiny_vocabulary(&names).await;
                    dirs.push(dir);
                    slot.insert(server);
                }
                let server = &servers[&(open, close)];
                let verbatim = renamed(&answer, &names);
                let (thinking, response) = if think == Some(false) {
                    (String::new(), verbatim.clone())
                } else {
                    let (thinking, response) =
                        crate::api::thinking::split_thinking_opened(false, &verbatim);
                    (thinking.unwrap_or_default(), response)
                };
                assert!(
                    verbatim.trim_start().starts_with(OPEN) && verbatim.contains(CLOSE),
                    "{case}: the renamed answer {verbatim:?} holds a block"
                );
                if think != Some(false) {
                    assert!(
                        !thinking.is_empty(),
                        "{case}: the block of {verbatim:?} holds reasoning"
                    );
                }
                let got = ask(server, route, &prompt_words, think, stream).await;
                if words(&got.response) != words(&response)
                    || words(&got.thinking) != words(&thinking)
                {
                    departures.push(format!(
                        "{case}: answer {:?} and reasoning {:?}, expected {response:?} and \
                         {thinking:?}",
                        got.response, got.thinking
                    ));
                }
            }
        }
    }
    // Every server unloads before any check.
    // No room it kept on a card outlives the test.
    for server in servers.values().chain([&plain]) {
        server
            .unload_model(MODEL)
            .await
            .expect("the tiny checkpoint unloads");
    }
    assert!(departures.is_empty(), "{}", departures.join("\n"));
    for dir in dirs {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
