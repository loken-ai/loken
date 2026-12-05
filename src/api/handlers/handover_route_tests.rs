//! 2 instances in 1 process, each the prefill peer of the other, joined by the
//! `/api/cluster/prefill` route on loopback ports.
//!
//! A long prompt sent to one instance is read by the other and answered by the first with the
//! tokens an instance without a peer gives.
//! A short prompt is read where it arrives.
//! The peer's reading is relayed to the request as it goes.
//! A peer that answers the handover alone still serves.
//! A peer whose model sits in its batch worker reads the prompt on its serial path.
//! A placement whose cache keeps no snapshot refuses the hand-over and reads the prompt itself.
//! An instance measures the hand-over and its own read before it decides between them.

use super::model_manager::LoadedModelEntry;
use super::*;
use crate::inference::engine::llm_engine::InferenceConfig;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

/// The tiny checkpoint the instances serve.
const CHECKPOINT: &str = "tests/vectors/hf/llama";
/// The name the instances know it by, a hub name resolved under their models directory.
pub(super) const MODEL: &str = "test/handover";
/// Tokens each answer may write.
const MAX_TOKENS: u64 = 4;
/// Words of a long prompt: more than the prefill chunk an instance reads at.
const LONG_PROMPT_WORDS: usize = 5000;
/// Words of a short prompt, less than any prefill chunk.
const SHORT_PROMPT_WORDS: usize = 8;
/// Requests of its own a busy peer serves while it reads a prompt for another instance.
const OWN_REQUESTS: usize = 4;
/// Positions the copied checkpoint declares: room for a long prompt and its answer.
/// A card's prefill chunk grows up to the context: this one leaves room past it for a long
/// prompt.
pub(super) const CONTEXT: usize = 6144;

/// The scratch directory of a test, with the checkpoint copied as the hub snapshot of
/// [`MODEL`], its context widened to [`CONTEXT`], and a word-level vocabulary of its size.
pub(super) fn models_dir() -> (std::path::PathBuf, usize) {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT);
    let root = crate::test_dir(&format!(
        "loken-handover-{}",
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let (org, name) = MODEL.split_once('/').unwrap();
    let snapshot = root
        .join(format!("models--{org}--{name}"))
        .join("snapshots")
        .join("main");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::copy(
        src.join("model.safetensors"),
        snapshot.join("model.safetensors"),
    )
    .unwrap();
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    config["max_position_embeddings"] = json!(CONTEXT);
    std::fs::write(snapshot.join("config.json"), config.to_string()).unwrap();
    let vocab_size = config["vocab_size"].as_u64().unwrap() as usize;
    let vocab: ahash::AHashMap<String, u32> = (0..vocab_size as u32)
        .map(|i| (format!("t{i}"), i))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".into())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer
        .save(snapshot.join("tokenizer.json"), false)
        .unwrap();
    (root, vocab_size)
}

/// An instance serving [`MODEL`] from `root`, with `peer` as its prefill peer.
/// Lone requests stay on the serial path, the one that asks a peer.
async fn instance(root: &std::path::Path, peer: Option<String>) -> APIServer {
    instance_with(root, peer, false).await
}

/// [`instance`], its attention layers' caches cut over every card when `context_parallel`.
async fn instance_with(
    root: &std::path::Path,
    peer: Option<String>,
    context_parallel: bool,
) -> APIServer {
    let engine = Arc::new(LlmEngine::with_config(InferenceConfig {
        model_id: MODEL.to_string(),
        models_dir: Some(root.to_path_buf()),
        context_length: CONTEXT,
        prefill_peer: peer,
        context_parallel,
        ..InferenceConfig::default()
    }));
    engine
        .load_model()
        .await
        .expect("the tiny checkpoint loads");
    let chunk = engine.prefill_chunk().await.expect("the model is loaded");
    assert!(
        chunk < LONG_PROMPT_WORDS,
        "a long prompt of {LONG_PROMPT_WORDS} words fits a prefill chunk of {chunk} rows"
    );
    engine.hold_lone_requests_on(false);
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state
        .engines
        .write()
        .await
        .push(LoadedModelEntry::new(MODEL.to_string(), engine, Some(1)));
    state
}

/// The engine of `state` serving [`MODEL`].
async fn engine(state: &APIServer) -> Arc<LlmEngine> {
    state.get_engine(MODEL).await.expect("the model is loaded")
}

/// Keeps the lone requests of `asker` on the serial path, the one that asks a peer.
/// Keeps the lone requests of `peer` in its batch worker and moves its model there with a
/// short request of its own, as a server on a card does.
/// A peer whose placement serves no batch worker stays on its serial path.
/// So does a peer whose card refused the worker's pool, as a card that other instances or
/// processes fill does.
async fn ask(asker: &APIServer, peer: &APIServer, vocab_size: usize) {
    engine(asker).await.hold_lone_requests_on(false);
    let peer_engine = engine(peer).await;
    peer_engine.hold_lone_requests_on(true);
    let batches = peer_engine.batches_where_it_sits().await;
    answer(peer, prompt(SHORT_PROMPT_WORDS, vocab_size, 6)).await;
    let in_worker = peer_engine.is_continuous().await;
    assert!(
        !batches || in_worker || peer_engine.batch_worker_refused(),
        "the peer's model sits where it batches, is not in its batch worker and was not refused one"
    );
    assert!(
        batches || !in_worker,
        "the peer's model sits where it does not batch and is in a batch worker"
    );
}

/// Why the model of `state`, where it sits, takes and gives no hand-over.
async fn refusal(state: &APIServer) -> Option<&'static str> {
    engine(state).await.handover_refusal().await
}

/// Checks a long prompt the asker's cache served `cached` tokens of.
/// The peer handed it over, or the asker's placement refused the hand-over and read it all.
fn assert_handed_over(cached: u64, refusal: Option<&str>) {
    match refusal {
        None => assert!(cached > 0, "the peer did not hand the prompt over"),
        Some(why) => assert_eq!(
            cached, 0,
            "a placement that refuses the hand-over took one: {why}"
        ),
    }
}

/// A prompt of `words` words of the vocabulary, starting at word `first`.
fn prompt(words: usize, vocab_size: usize, first: usize) -> String {
    (0..words)
        .map(|i| format!("t{}", (i * 7 + first) % vocab_size))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The answer of `state` to `prompt` on the Ollama generate route, and the prompt tokens its
/// cache served.
async fn answer(state: &APIServer, prompt: String) -> (String, u64) {
    let mut request = OllamaGenerateRequest::new(MODEL.to_string(), prompt);
    request.stream = false;
    request.options = Some(json!({"temperature": 0, "num_predict": MAX_TOKENS}));
    let response = super::ollama_generate(
        axum::extract::State(state.clone()),
        axum::http::HeaderMap::new(),
        OllamaJson(request),
    )
    .await
    .unwrap_or_else(|e| panic!("the generate request is served: {e:?}"));
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let whole: Value = serde_json::from_slice(&bytes).unwrap();
    (
        whole["response"].as_str().unwrap().to_string(),
        whole["prompt_eval_cached_count"].as_u64().unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_handed_over_between_2_instances_both_ways() {
    // The load and the hand-over are logged with the result.
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    // A prefill slowed by another test would change the rates the hand-over is decided on.
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let a_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let b_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = |l: &tokio::net::TcpListener| format!("http://{}", l.local_addr().unwrap());
    let a = instance(&root, Some(url(&b_port))).await;
    let b = instance(&root, Some(url(&a_port))).await;
    let alone = instance(&root, None).await;
    for (listener, state) in [(a_port, &a), (b_port, &b)] {
        let app = state.create_router();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }

    // Each direction reads a prompt that shares no prefix with the prompts before it.
    for (to, peer, first) in [(&a, &b, 1), (&b, &a, 2)] {
        ask(to, peer, vocab).await;
        let long = prompt(LONG_PROMPT_WORDS, vocab, first);
        let (text, cached) = answer(to, long.clone()).await;
        let (want, read_alone) = answer(&alone, long).await;
        assert_eq!(read_alone, 0, "the instance without a peer read the prompt");
        assert_handed_over(cached, refusal(to).await);
        assert_eq!(text, want, "the handed prompt gave another answer");
    }
    ask(&a, &b, vocab).await;
    let (_, cached) = answer(&a, prompt(SHORT_PROMPT_WORDS, vocab, 3)).await;
    assert_eq!(cached, 0, "a short prompt was handed over");
    let _ = std::fs::remove_dir_all(&root);
}

/// A peer whose batch worker serves requests of its own when a prompt comes to read still
/// hands it over, and its own requests are answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_peer_whose_worker_is_busy_still_hands_a_prompt_over() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let peer_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", peer_port.local_addr().unwrap());
    let a = instance(&root, Some(url)).await;
    let peer = instance(&root, None).await;
    let alone = instance(&root, None).await;
    let app = peer.create_router();
    tokio::spawn(async move { axum::serve(peer_port, app).await.unwrap() });
    ask(&a, &peer, vocab).await;

    let long = prompt(LONG_PROMPT_WORDS, vocab, 9);
    let own = (0..OWN_REQUESTS).map(|i| answer(&peer, prompt(LONG_PROMPT_WORDS, vocab, 20 + i)));
    let ((text, cached), own) =
        tokio::join!(answer(&a, long.clone()), futures::future::join_all(own));
    let (want, _) = answer(&alone, long).await;
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(
        own.len(),
        OWN_REQUESTS,
        "the peer's own requests were not all answered"
    );
    assert_handed_over(cached, refusal(&a).await);
    assert_eq!(text, want, "the handed prompt gave another answer");
}

/// The first long prompt measures the peer and the next one the local read.
/// Every answer is the one an instance without a peer gives.
#[tokio::test(flavor = "multi_thread")]
async fn each_way_is_measured_before_the_measures_decide() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let peer_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", peer_port.local_addr().unwrap());
    let a = instance(&root, Some(url)).await;
    let peer = instance(&root, None).await;
    let alone = instance(&root, None).await;
    let app = peer.create_router();
    tokio::spawn(async move { axum::serve(peer_port, app).await.unwrap() });

    let mut cached = Vec::new();
    for first in [30, 31, 32] {
        ask(&a, &peer, vocab).await;
        let long = prompt(LONG_PROMPT_WORDS, vocab, first);
        let (text, held) = answer(&a, long.clone()).await;
        let (want, _) = answer(&alone, long).await;
        assert_eq!(text, want, "a long prompt gave another answer");
        cached.push(held);
    }
    let refused = refusal(&a).await;
    let _ = std::fs::remove_dir_all(&root);
    match refused {
        None => assert!(cached[0] > 0, "the unmeasured peer was not asked"),
        Some(why) => assert_eq!(
            cached, [0; 3],
            "a placement that refuses the hand-over took one: {why}"
        ),
    }
    assert_eq!(cached[1], 0, "the unmeasured local read was not taken");
}

/// An instance whose cache is cut over 2 cards takes a long prompt that an instance with a whole
/// cache read, and reads one for it.
/// Each answers with the tokens it gives reading the prompt itself.
/// The instance with the cut cache reads the second turn of a conversation from its cache in
/// place: no copy of the first turn left the cards.
#[cfg(feature = "gpu")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs 2 CUDA cards")]
async fn a_prompt_is_handed_over_to_and_from_a_cache_cut_over_cards() {
    // The load and the hand-over are logged with the result.
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let a_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let b_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = |l: &tokio::net::TcpListener| format!("http://{}", l.local_addr().unwrap());
    let a = instance_with(&root, Some(url(&b_port)), false).await;
    let b = instance_with(&root, Some(url(&a_port)), true).await;
    let a_alone = instance_with(&root, None, false).await;
    let b_alone = instance_with(&root, None, true).await;
    for (listener, state) in [(a_port, &a), (b_port, &b)] {
        let app = state.create_router();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    }

    // The cut cache takes a prompt first, then gives one.
    for (to, peer, alone, first) in [(&b, &a, &b_alone, 11), (&a, &b, &a_alone, 12)] {
        ask(to, peer, vocab).await;
        let long = prompt(LONG_PROMPT_WORDS, vocab, first);
        let (text, cached) = answer(to, long.clone()).await;
        let (want, read_alone) = answer(alone, long).await;
        assert_eq!(read_alone, 0, "the instance without a peer read the prompt");
        assert!(cached > 0, "the peer did not hand the prompt over");
        assert_eq!(text, want, "the handed prompt gave another answer");
    }

    let turn = prompt(LONG_PROMPT_WORDS, vocab, 13);
    let (said, _) = answer(&b_alone, turn.clone()).await;
    let next = format!("{turn} {said} {}", prompt(SHORT_PROMPT_WORDS, vocab, 15));
    let (_, cached) = answer(&b_alone, next).await;
    assert!(cached > 0, "the second turn was read again");
    let _ = std::fs::remove_dir_all(&root);
}

/// A long prompt with a Qwen3.5 image is read here on the whole and on the streamed answer: the
/// peer is not asked.
/// A long prompt of text alone is offered to the same peer.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_with_an_image_is_read_here_on_both_paths() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let peer_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", peer_port.local_addr().unwrap());
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = asked.clone();
    // The peer counts the prompts it is offered and reads none.
    let refuse = move || {
        counter.fetch_add(1, Ordering::SeqCst);
        async { axum::http::StatusCode::SERVICE_UNAVAILABLE }
    };
    let app = axum::Router::new().route("/api/cluster/prefill", axum::routing::post(refuse));
    tokio::spawn(async move { axum::serve(peer_port, app).await.unwrap() });
    let a = instance(&root, Some(url)).await;
    let engine = a.get_engine(MODEL).await.expect("the model is loaded");
    let params = || crate::inference::engine::llm_engine::GenerationParams {
        max_tokens: Some(MAX_TOKENS as usize),
        temperature: Some(0.0),
        ..Default::default()
    };

    // The tiny model reads no image: each answer fails after the prompt was placed.
    let long = prompt(LONG_PROMPT_WORDS, vocab, 40);
    engine.attach_qwen35_image().await;
    let _ = engine.generate(&long, params()).await;
    engine.attach_qwen35_image().await;
    if let Ok(mut rx) = engine.generate_stream(&long, params()).await {
        while rx.recv().await.is_some() {}
    }
    let with_image = asked.load(Ordering::SeqCst);
    engine.clear_images().await;
    let text = prompt(LONG_PROMPT_WORDS, vocab, 41);
    let mut rx = engine.generate_stream(&text, params()).await.unwrap();
    while rx.recv().await.is_some() {}
    let refused = engine.handover_refusal().await;
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(
        with_image, 0,
        "a prompt with an image was offered to the peer"
    );
    // A placement that refuses the hand-over offers no prompt to the peer.
    assert_eq!(
        asked.load(Ordering::SeqCst),
        usize::from(refused.is_none()),
        "the prompt of text alone was not offered to the peer as the placement allows: {refused:?}"
    );
}

/// What the comment line of a prompt being read starts with.
const PREFILL_COMMENT: &str = ": loken-prefill ";

/// Report periods the prefill pauses for after each report short of the whole prompt.
const SLOW_PREFILL_PERIODS: u32 = 3;

/// A peer that answers the handover alone, as an instance without the streamed answer does,
/// still reads the prompts of an instance that asks for the stream.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
async fn a_peer_without_the_streamed_answer_still_hands_a_prompt_over() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let peer_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", peer_port.local_addr().unwrap());
    let a = instance(&root, Some(url)).await;
    let peer = instance(&root, None).await;
    let handover_alone =
        |axum::extract::State(state): axum::extract::State<APIServer>,
         axum::Json(req): axum::Json<ClusterPrefillRequest>| async move {
            let bytes = state
                .read_prompt_for_peer(&req.model, &req.prompt, None)
                .await
                .unwrap();
            (
                [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
                bytes,
            )
        };
    let app = axum::Router::new()
        .route("/api/cluster/prefill", axum::routing::post(handover_alone))
        .with_state(peer);
    tokio::spawn(async move { axum::serve(peer_port, app).await.unwrap() });

    let (_, cached) = answer(&a, prompt(LONG_PROMPT_WORDS, vocab, 5)).await;
    let refused = refusal(&a).await;
    let _ = std::fs::remove_dir_all(&root);
    assert_handed_over(cached, refused);
}

/// A streamed chat answer whose prompt the peer reads reports the reading of the whole prompt
/// while the peer reads it, the peer's progress before its handover lands, and the answer's
/// figures in its usage.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
async fn a_prompt_the_peer_reads_is_reported_as_it_is_read() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let peer_port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", peer_port.local_addr().unwrap());
    let a = instance(&root, Some(url)).await;
    let peer = instance(&root, None).await;
    let app = peer.create_router();
    tokio::spawn(async move { axum::serve(peer_port, app).await.unwrap() });

    let pause = crate::api::request_figures::PREFILL_REPORT_PERIOD * SLOW_PREFILL_PERIODS;
    crate::request_metrics::PREFILL_PAUSE_MS.store(pause.as_millis() as u64, Ordering::Relaxed);
    let request = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt(LONG_PROMPT_WORDS, vocab, 4)}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": true,
        "stream_options": {"include_usage": true},
    }))
    .unwrap();
    let response = super::openai::chat_completion_at(
        a.clone(),
        axum::http::HeaderMap::new(),
        request,
        crate::api::gate::Priority::Interactive,
    )
    .await
    .unwrap_or_else(|e| panic!("the chat completion is served: {e:?}"));
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    crate::request_metrics::PREFILL_PAUSE_MS.store(0, Ordering::Relaxed);
    let refused = refusal(&a).await;
    let _ = std::fs::remove_dir_all(&root);

    let sse = String::from_utf8(bytes.to_vec()).unwrap();
    let comments: Vec<(u64, u64)> = sse
        .lines()
        .filter_map(|l| l.strip_prefix(PREFILL_COMMENT))
        .map(|c| {
            let v: Value = serde_json::from_str(c).unwrap();
            (v["done"].as_u64().unwrap(), v["total"].as_u64().unwrap())
        })
        .collect();
    let usage = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .rev()
        .find(|c| c["usage"].is_object())
        .unwrap_or_else(|| panic!("no usage chunk in {sse}"));
    let usage = &usage["usage"];
    let cached = usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("no cached tokens in {usage}"));
    assert_handed_over(cached, refused);
    // A placement that refuses the hand-over reads the prompt itself: no peer reading to relay.
    if refused.is_some() {
        return;
    }
    let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap();
    assert!(
        comments.contains(&(0, prompt_tokens)),
        "no reading of the whole prompt while the peer read it: {comments:?}"
    );
    // Only the peer reads the prompt's tokens short of the whole: the handover covers them.
    assert!(
        comments
            .iter()
            .any(|&(done, total)| total == prompt_tokens && done > 0 && done < total),
        "the peer's reading was not relayed: {comments:?}"
    );
    assert!(usage["loken"].is_object(), "no loken object in {usage}");
}

/// Report periods the prefill pauses for at each chunk it reports short of the whole prompt.
/// The client sees the reading and drops it within the first pause.
const DROP_PAUSE_PERIODS: u32 = 8;

/// Report periods past 1 pause within which the reading stops once the client drops it.
/// A long prompt takes at least 2 chunks, so a reading that goes on takes 1 more pause.
const STOPS_WITHIN_PERIODS: u32 = 2;

/// A client that drops a streamed chat request while its prompt is read stops the reading
/// within a chunk.
/// The stream holds the request's CancelGuard: dropping the response closes the connection and
/// raises the request's flag.
/// The prefill's next chunk report fails with that flag.
/// The engine's running-request count drops back to none within the chunk being read, not when
/// the whole slow read would end.
/// The instance then serves a new short request.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_dropped_mid_prompt_stops_the_reading_within_a_chunk() {
    let _paused = crate::request_metrics::PREFILL_PAUSE_LOCK.lock().await;
    let (root, vocab) = models_dir();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let state = instance(&root, None).await;
    // The engine the server runs requests on, read for its running-request count.
    let running = engine(&state).await;
    let app = state.create_router();
    // Each chunk of the reading is slowed, so the reading is still running when the client
    // drops.
    let period = crate::api::request_figures::PREFILL_REPORT_PERIOD;
    let pause = period * DROP_PAUSE_PERIODS;
    crate::request_metrics::PREFILL_PAUSE_MS.store(pause.as_millis() as u64, Ordering::Relaxed);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    // Send a streamed chat completion with a long prompt and read it until it reports the reading.
    let request = serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt(LONG_PROMPT_WORDS, vocab, 7)}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": true,
    });
    let client = reqwest::Client::new();
    let response = client
        .post(format!("{url}/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .expect("the server answers the streamed request");

    // Read the stream until it reports the reading of the prompt, then drop the response: the
    // connection closes and the handler's CancelGuard raises the request's flag.
    let reported = {
        let mut body = response.bytes_stream();
        let mut seen = false;
        while let Some(frame) = futures::StreamExt::next(&mut body).await {
            if String::from_utf8_lossy(&frame.unwrap()).contains(PREFILL_COMMENT) {
                seen = true;
                break;
            }
        }
        seen
    };
    assert!(
        reported,
        "the prompt reading was never reported to the client"
    );

    // The reading stops within the paused chunk: the request leaves the engine's running count
    // before the pause of the next chunk would end.
    let deadline = std::time::Instant::now() + pause + period * STOPS_WITHIN_PERIODS;
    while running.in_flight() > 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(period / DROP_PAUSE_PERIODS).await;
    }
    crate::request_metrics::PREFILL_PAUSE_MS.store(0, Ordering::Relaxed);
    assert_eq!(
        running.in_flight(),
        0,
        "the prompt kept reading after the client dropped it"
    );

    // The instance serves a new short request once the abandoned reading stopped.
    let (text, cached) = answer(&state, prompt(SHORT_PROMPT_WORDS, vocab, 1)).await;
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        !text.is_empty(),
        "the instance did not answer a new request"
    );
    assert_eq!(cached, 0, "a short prompt was read from the cache");
}
