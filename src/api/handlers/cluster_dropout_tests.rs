//! A request a node hands to a peer survives that peer dropping out, end to end.
//!
//! Node A and node B serve the tiny checkpoint on loopback ports, in 1 process.
//! A is clustered with B and prices B far faster than itself, so A hands its chat requests to B.
//! A proxy in front of B cuts B's answer where the test says, as a machine that drops out does.
//! A streamed answer cut mid-answer is finished by A, as 1 answer, with the text A gives alone.
//! A whole answer cut before it reached A is served by A, with the text A gives alone.

use super::handover_route_tests::{models_dir, CONTEXT, MODEL};
use super::model_manager::LoadedModelEntry;
use super::request_figures_tests::{body_text, data_lines};
use super::*;
use crate::inference::engine::llm_engine::InferenceConfig;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Tokens each answer writes.
const MAX_TOKENS: u64 = 16;
/// Words of the prompt.
const PROMPT_WORDS: usize = 8;
/// How many times faster than A the peer is priced: far beyond the margin a hand-over earns.
const FASTER: f64 = 1000.0;
/// The first bytes of a chat completion request.
const CHAT_REQUEST: &[u8] = b"POST /v1/chat/completions ";
/// The end of the head of an HTTP answer.
const HEAD_END: &[u8] = b"\r\n\r\n";
/// The start of a data event of an event stream.
const EVENT_START: &[u8] = b"data: ";

/// Where the proxy in front of B cuts a chat answer.
#[derive(Clone, Copy, Debug)]
enum Cut {
    /// Before any byte of the answer.
    BeforeAnswer,
    /// After the head of the answer, before its body.
    AfterHead,
    /// After this many data events of the answer.
    AfterEvents(usize),
}

impl Cut {
    /// The bytes of `answer` passed on, once the cut falls inside them.
    fn end(self, answer: &[u8]) -> Option<usize> {
        match self {
            Cut::BeforeAnswer => Some(0),
            Cut::AfterHead => positions(answer, HEAD_END)
                .next()
                .map(|i| i + HEAD_END.len()),
            Cut::AfterEvents(events) => positions(answer, EVENT_START).nth(events),
        }
    }
}

/// Where `pattern` starts in `bytes`, in order.
fn positions<'a>(bytes: &'a [u8], pattern: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
    bytes
        .windows(pattern.len())
        .enumerate()
        .filter(move |(_, w)| *w == pattern)
        .map(|(i, _)| i)
}

/// An instance serving [`MODEL`] from `root`, its lone requests on the serial path.
async fn node(root: &std::path::Path) -> APIServer {
    let engine = Arc::new(LlmEngine::with_config(InferenceConfig {
        model_id: MODEL.to_string(),
        models_dir: Some(root.to_path_buf()),
        context_length: CONTEXT,
        ..InferenceConfig::default()
    }));
    engine
        .load_model()
        .await
        .expect("the tiny checkpoint loads");
    engine.hold_lone_requests_on(false);
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    // The model stays loaded for the whole test.
    state
        .engines
        .write()
        .await
        .push(LoadedModelEntry::new(MODEL.to_string(), engine, Some(-1)));
    state
}

/// Serves `state` on a loopback port and returns its address.
async fn serve(state: &APIServer) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = state.create_router();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

/// A proxy on a loopback port in front of `to`.
/// It cuts the chat answers it passes on where `cut` says, and passes the other answers whole.
/// Returns its URL and the count of the answers it cut.
async fn proxy(to: std::net::SocketAddr, cut: Cut) -> (String, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let cuts = Arc::new(AtomicUsize::new(0));
    let counted = cuts.clone();
    tokio::spawn(async move {
        while let Ok((client, _)) = listener.accept().await {
            tokio::spawn(relay(client, to, cut, counted.clone()));
        }
    });
    (url, cuts)
}

/// Passes 1 connection to `to`.
/// The connection closes on both sides where `cut` falls in a chat answer.
async fn relay(
    client: tokio::net::TcpStream,
    to: std::net::SocketAddr,
    cut: Cut,
    cuts: Arc<AtomicUsize>,
) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let Ok(server) = tokio::net::TcpStream::connect(to).await else {
        return;
    };
    let (mut client_read, mut client_write) = client.into_split();
    let (mut server_read, mut server_write) = server.into_split();
    // The first line of the request says whether it asks for a chat completion.
    let mut head = Vec::new();
    while !head.windows(2).any(|w| w == b"\r\n") {
        match client_read.read_buf(&mut head).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
    }
    let chat = head.starts_with(CHAT_REQUEST);
    if server_write.write_all(&head).await.is_err() {
        return;
    }
    let request = tokio::spawn(async move {
        let _ = tokio::io::copy(&mut client_read, &mut server_write).await;
    });
    if !chat {
        let _ = tokio::io::copy(&mut server_read, &mut client_write).await;
        request.abort();
        return;
    }
    let (mut answer, mut sent) = (Vec::new(), 0);
    loop {
        match server_read.read_buf(&mut answer).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let end = cut
            .end(&answer)
            .map_or(answer.len(), |end| end.min(answer.len()));
        if client_write.write_all(&answer[sent..end]).await.is_err() {
            break;
        }
        sent = end;
        if end < answer.len() {
            cuts.fetch_add(1, Ordering::Relaxed);
            break;
        }
    }
    request.abort();
}

/// Node A, clustered with node B behind a proxy that cuts B's chat answers where `cut` says.
/// Returns A's URL and the count of the answers the proxy cut.
///
/// B is priced [`FASTER`] times faster than A measures itself, with no round trip.
/// A request sent to A right after goes to B.
async fn cluster(root: &std::path::Path, cut: Cut) -> (String, Arc<AtomicUsize>) {
    let b = node(root).await;
    let (b_url, cuts) = proxy(serve(&b).await, cut).await;
    let mut a = node(root).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a_addr = listener.local_addr().unwrap();
    let cluster =
        crate::distributed::cluster::Cluster::new(crate::distributed::cluster::ClusterConfig {
            join: vec![b_url.clone()],
            node_id: "a".to_string(),
            authenticated: true,
            ..Default::default()
        });
    a.attach_cluster(cluster.clone());
    a.set_listen_address(&a_addr.ip().to_string(), a_addr.port());
    let app = a.create_router();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let own = crate::distributed::rate_meter::snapshot(MODEL);
    let unknown = crate::distributed::routing::NodeRates::default();
    let faster =
        |measured: f64, fallback: f64| FASTER * if measured > 0.0 { measured } else { fallback };
    let rates = crate::distributed::routing::NodeRates {
        prefill_tok_per_s: faster(own.prefill_tok_per_s, unknown.prefill_tok_per_s),
        decode_tok_per_s: faster(own.decode_tok_per_s, unknown.decode_tok_per_s),
        model_load_s: own.model_load_s,
        agg_tok_per_s: FASTER * own.agg_tok_per_s,
    };
    let holding = crate::distributed::membership::NodeState {
        models: vec![MODEL.to_string()],
        ..Default::default()
    };
    cluster.observe_peer(
        &"b".to_string(),
        &b_url,
        crate::distributed::cluster_runtime::now_ms(a.cluster_started()),
        holding,
        rates,
        std::collections::HashMap::from([(MODEL.to_string(), rates)]),
        std::collections::HashMap::new(),
        0.0,
    );
    (format!("http://{a_addr}"), cuts)
}

/// The chat request of the tests: `stream` or not, at temperature 0, writing [`MAX_TOKENS`].
fn request(vocab_size: usize, stream: bool) -> Value {
    let prompt = (0..PROMPT_WORDS)
        .map(|i| format!("t{}", (i * 5 + 3) % vocab_size))
        .collect::<Vec<_>>()
        .join(" ");
    json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "ignore_eos": true,
        "stream": stream,
    })
}

/// The body `state` answers to `body` with, served in process without a cluster.
async fn alone(state: &APIServer, body: &Value) -> String {
    let response = super::openai::chat_completion_at(
        state.clone(),
        axum::http::HeaderMap::new(),
        serde_json::from_value(body.clone()).unwrap(),
        crate::api::gate::Priority::Interactive,
    )
    .await
    .unwrap_or_else(|e| panic!("the chat completion is served: {e:?}"));
    body_text(response).await
}

/// The status and the body the node at `url` answers to `body` with.
async fn ask(url: &str, body: &Value) -> (reqwest::StatusCode, String) {
    let response = reqwest::Client::new()
        .post(format!("{url}/v1/chat/completions"))
        .json(body)
        .send()
        .await
        .expect("the node answers");
    let status = response.status();
    (
        status,
        response.text().await.expect("the answer is read whole"),
    )
}

/// The content pieces of the chunks of a chat stream.
fn pieces(chunks: &[Value]) -> Vec<String> {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_answer_survives_its_peer_dropping_out() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let body = request(vocab, true);
    let reference = node(&root).await;
    // A whole answer measures A before it prices its peer.
    alone(&reference, &request(vocab, false)).await;
    // The answer A gives alone.
    let want = pieces(&data_lines(&alone(&reference, &body).await));
    assert!(want.len() > 1, "the answer has no middle to cut: {want:?}");
    // The role chunk and half the content pieces pass before the cut.
    let (a, cuts) = cluster(&root, Cut::AfterEvents(1 + want.len() / 2)).await;

    let (status, sse) = ask(&a, &body).await;
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(status, reqwest::StatusCode::OK, "{sse}");
    assert_eq!(
        cuts.load(Ordering::Relaxed),
        1,
        "the peer's answer was not cut: {sse}"
    );
    assert!(
        sse.ends_with("data: [DONE]\n\n"),
        "the answer did not end: {sse}"
    );
    let chunks = data_lines(&sse);
    assert!(
        chunks.iter().all(|c| c.get("error").is_none()),
        "the answer carries an error: {sse}"
    );
    assert_eq!(pieces(&chunks).concat(), want.concat(), "{sse}");
    let ids: std::collections::HashSet<String> =
        chunks.iter().map(|c| c["id"].to_string()).collect();
    assert_eq!(ids.len(), 1, "the chunks name several answers: {ids:?}");
    let roles = chunks
        .iter()
        .filter(|c| c["choices"][0]["delta"]["role"].is_string())
        .count();
    assert_eq!(roles, 1, "the answer opens more than once: {sse}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whole_answer_is_served_here_when_its_peer_drops_out() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let body = request(vocab, false);
    // The answer A gives alone, which also measures A before it prices its peer.
    let whole: Value = serde_json::from_str(&alone(&node(&root).await, &body).await).unwrap();
    let want = whole["choices"][0]["message"]["content"].clone();
    assert!(want.as_str().is_some_and(|t| !t.is_empty()), "{whole}");

    for cut in [Cut::BeforeAnswer, Cut::AfterHead] {
        let (a, cuts) = cluster(&root, cut).await;
        let (status, answer) = ask(&a, &body).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{cut:?}: {answer}");
        assert_eq!(
            cuts.load(Ordering::Relaxed),
            1,
            "{cut:?}: the peer's answer was not cut: {answer}"
        );
        let answer: Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(answer["choices"][0]["message"]["content"], want, "{cut:?}");
    }
    let _ = std::fs::remove_dir_all(&root);
}
