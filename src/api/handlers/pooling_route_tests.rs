//! The classify, score and pooling routes on loaded models: a checkpoint with a
//! classification head answers each classification task and scores pairs as a cross-encoder,
//! and a model without a head is refused with the reason.

use super::model_manager::LoadedModelEntry;
use super::request_figures_tests::{
    body_text, server_with_tiny_model, server_with_tiny_vocabulary, MODEL,
};
use super::*;
use crate::inference::engine::llm_engine::InferenceConfig;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

/// The tiny checkpoint the heads are added to.
const CHECKPOINT: &str = "tests/vectors/hf/llama";
/// The name the server knows the checkpoint with a head by.
const HEAD_MODEL: &str = "test/classifier";

/// A server serving the tiny checkpoint as a sequence classifier with one label per name of
/// `labels`, and the scratch directory it was written to.
///
/// The language head is dropped and a `score` head is added, as a classifier checkpoint holds
/// them.
async fn server_with_head(labels: &[&str]) -> (APIServer, std::path::PathBuf) {
    use safetensors::tensor::TensorView;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT);
    let dir = crate::test_dir(&format!(
        "loken-classifier-{}",
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let hidden = config["hidden_size"].as_u64().unwrap() as usize;
    let vocab_size = config["vocab_size"].as_u64().unwrap() as u32;
    let context_length = config["max_position_embeddings"].as_u64().unwrap() as usize;
    config["architectures"] = json!(["LlamaForSequenceClassification"]);
    config["id2label"] = labels
        .iter()
        .enumerate()
        .map(|(i, l)| (i.to_string(), json!(l)))
        .collect::<serde_json::Map<_, _>>()
        .into();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let bytes = std::fs::read(src.join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    // A fixed pattern of weights, different for each label.
    let score: Vec<u8> = (0..labels.len() * hidden)
        .map(|i| ((i * 7 % 11) as f32 - 5.0) / 5.0)
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut tensors: Vec<(String, TensorView)> = st
        .tensors()
        .into_iter()
        .filter(|(n, _)| n != "lm_head.weight")
        .collect();
    tensors.push((
        "score.weight".into(),
        TensorView::new(safetensors::Dtype::F32, vec![labels.len(), hidden], &score).unwrap(),
    ));
    let out = safetensors::serialize(tensors, None).unwrap();
    std::fs::write(dir.join("model.safetensors"), out).unwrap();

    let vocab: ahash::AHashMap<String, u32> =
        (0..vocab_size).map(|i| (format!("t{i}"), i)).collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".into())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer.save(dir.join("tokenizer.json"), false).unwrap();

    let engine = Arc::new(LlmEngine::with_config(InferenceConfig {
        model_id: dir.to_string_lossy().to_string(),
        context_length,
        ..InferenceConfig::default()
    }));
    engine
        .load_model()
        .await
        .expect("the tiny classifier loads");
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.engines.write().await.push(LoadedModelEntry::new(
        HEAD_MODEL.to_string(),
        engine,
        Some(1),
    ));
    (state, dir)
}

/// The status and the JSON of a route's answer.
async fn answer(response: Response) -> (axum::http::StatusCode, Value) {
    let status = response.status();
    let text = body_text(response).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

async fn classify(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    answer(openai::pooling::classify(State(state.clone()), Json(body)).await).await
}

async fn score(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    answer(openai::pooling::score(State(state.clone()), Json(body)).await).await
}

async fn pooling(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    let headers = axum::http::HeaderMap::new();
    answer(openai::vllm::pooling(State(state.clone()), headers, Json(body)).await).await
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
}

/// A 2-label head answers `/classify` with its labels, and `/pooling` with the same
/// probabilities, the last token's probabilities among those of `token_classify`.
#[tokio::test(flavor = "multi_thread")]
async fn a_head_answers_classify_and_the_classification_tasks() {
    let (state, dir) = server_with_head(&["negative", "positive"]).await;
    let texts = ["t3 t5 t7", "t9 t1"];
    let (status, v) = classify(&state, json!({"model": HEAD_MODEL, "input": texts})).await;
    assert!(status.is_success(), "{v}");
    assert_eq!(v["object"], "list");
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    for (i, d) in data.iter().enumerate() {
        assert_eq!(d["index"], i);
        assert_eq!(d["num_classes"], 2);
        let probs = floats(&d["probs"]);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{probs:?}");
        let best = if probs[1] > probs[0] {
            "positive"
        } else {
            "negative"
        };
        assert_eq!(d["label"], best);
    }
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() >= 5);

    let (status, pooled) = pooling(
        &state,
        json!({"model": HEAD_MODEL, "task": "classify", "input": texts}),
    )
    .await;
    assert!(status.is_success(), "{pooled}");
    for (d, p) in data.iter().zip(pooled["data"].as_array().unwrap()) {
        assert!(close(&floats(&d["probs"]), &floats(&p["data"])), "{d} {p}");
    }

    let (status, tokens) = pooling(
        &state,
        json!({"model": HEAD_MODEL, "task": "token_classify", "input": texts[0]}),
    )
    .await;
    assert!(status.is_success(), "{tokens}");
    let rows = tokens["data"][0]["data"].as_array().unwrap();
    assert_eq!(rows.len(), 3, "one row per token");
    assert!(close(
        &floats(rows.last().unwrap()),
        &floats(&data[0]["probs"])
    ));

    let (status, v) = score(
        &state,
        json!({"model": HEAD_MODEL, "text_1": "t1", "text_2": "t2"}),
    )
    .await;
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{v}");
    assert!(v.to_string().contains("2 labels"), "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 1-label head scores a pair as a cross-encoder: the pair read together, the sigmoid of
/// the logit, the same score `/classify` gives the 2 texts written one after the other and
/// the same `/v1/rerank` gives.
#[tokio::test(flavor = "multi_thread")]
async fn a_head_with_one_label_scores_pairs_as_a_cross_encoder() {
    let (state, dir) = server_with_head(&["relevant"]).await;
    let (status, v) = score(
        &state,
        json!({"model": HEAD_MODEL, "text_1": "t4 t6", "text_2": ["t8", "t10 t12"]}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    let scores: Vec<f32> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["score"].as_f64().unwrap() as f32)
        .collect();
    assert_eq!(scores.len(), 2);
    let (_, c) = classify(
        &state,
        json!({"model": HEAD_MODEL, "input": ["t4 t6 t8", "t4 t6 t10 t12"]}),
    )
    .await;
    let classified: Vec<f32> = c["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| floats(&d["probs"])[0])
        .collect();
    assert!(close(&scores, &classified), "{scores:?} {classified:?}");

    let reranked = answer(
        openai::openai_rerank(
            State(state.clone()),
            axum::http::HeaderMap::new(),
            Json(json!({"model": HEAD_MODEL, "query": "t4 t6", "documents": ["t8", "t10 t12"]})),
        )
        .await,
    )
    .await
    .1;
    let mut by_index = [0f32; 2];
    for r in reranked["results"].as_array().unwrap() {
        by_index[r["index"].as_u64().unwrap() as usize] =
            r["relevance_score"].as_f64().unwrap() as f32;
    }
    assert!(close(&by_index, &scores), "{reranked}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A model without a head, that does not pool and has no `yes` and `no` tokens, is refused
/// each classification task and the score, with the reason.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_without_a_head_is_refused_with_the_reason() {
    let (state, dir, _) = server_with_tiny_model().await;
    let bad = axum::http::StatusCode::BAD_REQUEST;
    let (status, v) = classify(&state, json!({"model": MODEL, "input": "t1 t2"})).await;
    assert_eq!(status, bad, "{v}");
    assert!(v.to_string().contains("no classification head"), "{v}");
    for task in ["classify", "token_classify"] {
        let (status, v) =
            pooling(&state, json!({"model": MODEL, "task": task, "input": "t1"})).await;
        assert_eq!(status, bad, "{task}: {v}");
        assert!(v.to_string().contains("no classification head"), "{v}");
    }
    let (status, v) = pooling(
        &state,
        json!({"model": MODEL, "task": "draw", "input": "t1"}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    let (status, v) = score(
        &state,
        json!({"model": MODEL, "text_1": "t1", "text_2": "t2"}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    assert!(v.to_string().contains("cannot score"), "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Truncation keeps the last k tokens when `truncate_prompt_tokens` is set.
#[tokio::test(flavor = "multi_thread")]
async fn truncate_prompt_tokens_keeps_last_k_tokens() {
    let (state, dir) = server_with_head(&["negative", "positive"]).await;
    // "t1 t2 t3 t4 t5" is 5 tokens, truncating to 3 should use "t3 t4 t5".
    let text = "t1 t2 t3 t4 t5";

    // Classify with truncate_prompt_tokens: 3.
    let (status, truncated) = classify(
        &state,
        json!({"model": HEAD_MODEL, "input": text, "truncate_prompt_tokens": 3}),
    )
    .await;
    assert!(status.is_success(), "{truncated}");
    let probs_truncated = floats(&truncated["data"][0]["probs"]);
    let tokens_truncated: u64 = truncated["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(tokens_truncated, 3, "should count 3 prompt tokens");

    // Classify the same text without truncation.
    let (status, untruncated) = classify(&state, json!({"model": HEAD_MODEL, "input": text})).await;
    assert!(status.is_success(), "{untruncated}");
    let probs_untruncated = floats(&untruncated["data"][0]["probs"]);
    let tokens_untruncated: u64 = untruncated["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        tokens_untruncated > 3,
        "untruncated should have more tokens"
    );

    // The truncated result differs from the untruncated one.
    assert!(
        !close(&probs_truncated, &probs_untruncated),
        "truncated should differ from untruncated"
    );

    // Compare with /pooling classify on the last 3 tokens ("t3 t4 t5").
    let (status, pooled) = pooling(
        &state,
        json!({"model": HEAD_MODEL, "task": "classify", "input": "t3 t4 t5"}),
    )
    .await;
    assert!(status.is_success(), "{pooled}");
    let probs_pooled = floats(&pooled["data"][0]["data"]);
    assert!(
        close(&probs_truncated, &probs_pooled),
        "{probs_truncated:?} vs {probs_pooled:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// The name the server knows the encoder-decoder checkpoint by.
const ENCODER_DECODER_MODEL: &str = "test/encoder-decoder";

/// A server serving the tiny encoder-decoder checkpoint, and the scratch directory it was
/// written to.
async fn server_with_encoder_decoder() -> (APIServer, std::path::PathBuf) {
    let dir = crate::test_dir("loken-pooling-encoder-decoder");
    let _ = std::fs::remove_dir_all(&dir);
    // The checkpoint sits where the Hugging Face cache keeps a repository.
    let snapshot = dir.join("models--test--t5/snapshots/main");
    crate::inference::model::encoder_decoder::tests::write_tiny_checkpoint(&snapshot);
    let engine = Arc::new(LlmEngine::with_config(InferenceConfig {
        model_id: "test/t5".to_string(),
        models_dir: Some(dir.clone()),
        ..InferenceConfig::default()
    }));
    engine
        .load_model()
        .await
        .expect("the tiny encoder-decoder loads");
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.engines.write().await.push(LoadedModelEntry::new(
        ENCODER_DECODER_MODEL.to_string(),
        engine,
        Some(1),
    ));
    (state, dir)
}

/// The error of an answer has vLLM's shape: a message, the name of the status as the type, no
/// parameter and the status as the code.
fn assert_vllm_error(status: axum::http::StatusCode, v: &Value, kind: &str) {
    let error = v["error"].as_object().unwrap_or_else(|| panic!("{v}"));
    assert_eq!(error.len(), 4, "{v}");
    assert!(error["message"].is_string(), "{v}");
    assert_eq!(error["type"], kind, "{v}");
    assert!(error["param"].is_null(), "{v}");
    assert_eq!(error["code"], status.as_u16(), "{v}");
}

/// A model whose load gives no hidden states of a language model refuses each route with a 400
/// in vLLM's error shape that names the model.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_gives_no_hidden_states_is_refused_by_every_route() {
    let (state, dir) = server_with_encoder_decoder().await;
    let bad = axum::http::StatusCode::BAD_REQUEST;
    let model = ENCODER_DECODER_MODEL;
    let mut answers = vec![
        classify(&state, json!({"model": model, "input": "t1 t2"})).await,
        score(
            &state,
            json!({"model": model, "text_1": "t1", "text_2": "t2"}),
        )
        .await,
    ];
    for task in ["embed", "token_embed", "classify", "token_classify"] {
        answers.push(pooling(&state, json!({"model": model, "task": task, "input": "t1"})).await);
    }
    for (status, v) in &answers {
        assert_eq!(*status, bad, "{v}");
        assert_vllm_error(*status, v, "BadRequestError");
        assert!(v.to_string().contains(model), "{v}");
    }
    let headers = axum::http::HeaderMap::new();
    let embedded = answer(
        openai::openai_embeddings(
            State(state.clone()),
            headers,
            Json(json!({"model": model, "input": "t1"})),
        )
        .await,
    )
    .await;
    assert_eq!(embedded.0, bad, "{}", embedded.1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A language model of the generic route without a head serves the embedding tasks and scores
/// by `yes` against `no`, and refuses the classification tasks in vLLM's error shape.
#[tokio::test(flavor = "multi_thread")]
async fn a_generic_language_model_serves_what_its_hidden_states_and_logits_allow() {
    let (state, dir, _) = server_with_tiny_vocabulary(&[(1, "yes"), (2, "no")]).await;
    let (status, v) = pooling(&state, json!({"model": MODEL, "input": ["t3 t4", "t5"]})).await;
    assert!(status.is_success(), "{v}");
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"].as_array().unwrap().len(), 2);
    assert!(floats(&v["data"][0]["data"]).len() > 1);
    let (status, v) = pooling(
        &state,
        json!({"model": MODEL, "task": "token_embed", "input": "t3 t4 t5"}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    assert_eq!(v["data"][0]["data"].as_array().unwrap().len(), 3);
    assert_eq!(v["usage"]["total_tokens"], 3);
    let (status, v) = score(
        &state,
        json!({"model": MODEL, "text_1": "t3", "text_2": ["t4", "t5"]}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    assert!(v["created"].is_u64(), "{v}");
    for d in v["data"].as_array().unwrap() {
        assert!((0.0..=1.0).contains(&d["score"].as_f64().unwrap()), "{v}");
    }
    let (status, v) = classify(&state, json!({"model": MODEL, "input": "t3"})).await;
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{v}");
    assert_vllm_error(status, &v, "BadRequestError");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A classification is answered with the fields vLLM gives and no more.
#[tokio::test(flavor = "multi_thread")]
async fn a_classification_has_the_fields_vllm_gives() {
    let (state, dir) = server_with_head(&["negative", "positive"]).await;
    let (status, v) = classify(&state, json!({"model": HEAD_MODEL, "input": "t3 t5"})).await;
    assert!(status.is_success(), "{v}");
    let mut keys: Vec<&String> = v["data"][0].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(keys, ["index", "label", "num_classes", "probs"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An encoder classifier answers `/classify` with the labels its configuration names and the
/// scores its reference gives: the logits of a regression head, the softmax of several labels.
/// It loads at the reference fidelity, which computes on a card as the reference does.
#[tokio::test(flavor = "multi_thread")]
async fn an_encoder_classifier_answers_classify_as_its_reference() {
    for name in ["labels", "regression"] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/bert")
            .join(name);
        let config: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let reference: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
                .unwrap();
        let engine = Arc::new(LlmEngine::with_config(InferenceConfig {
            model_id: dir.to_string_lossy().to_string(),
            fidelity: crate::inference::engine::llm_engine::Fidelity::Reference,
            ..InferenceConfig::default()
        }));
        engine.load_model().await.expect("the encoder loads");
        let state = APIServer::new(
            "/nonexistent-ollama-models".to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        state.engines.write().await.push(LoadedModelEntry::new(
            HEAD_MODEL.to_string(),
            engine,
            Some(1),
        ));
        let inputs = reference["inputs"].as_array().unwrap();
        let texts: Vec<&str> = inputs.iter().map(|i| i["text"].as_str().unwrap()).collect();
        let (status, v) = classify(&state, json!({"model": HEAD_MODEL, "input": texts})).await;
        assert!(status.is_success(), "{name}: {v}");
        for (i, input) in inputs.iter().enumerate() {
            let got = floats(&v["data"][i]["probs"]);
            let want = floats(&input["scores"]);
            assert!(
                got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4),
                "{name}: input {i}: {got:?} against {want:?}"
            );
            let best = want
                .iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |b, (j, &x)| if x > b.1 { (j, x) } else { b },
                )
                .0;
            assert_eq!(
                v["data"][i]["label"],
                config["id2label"][best.to_string()],
                "{name}: input {i}"
            );
        }
    }
}
