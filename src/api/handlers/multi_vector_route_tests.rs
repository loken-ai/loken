//! The routes on a multi-vector checkpoint: `/v1/embeddings`, `/pooling` and `/v1/multi-vector`
//! answer one vector per token through the checkpoint's projection, and `/score` and
//! `/v1/rerank` score by late interaction over those vectors.

use super::model_manager::LoadedModelEntry;
use super::request_figures_tests::{body_text, server_with_tiny_model, MODEL};
use super::*;
use crate::inference::engine::llm_engine::InferenceConfig;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

/// The tiny checkpoint the projection is added to.
const CHECKPOINT: &str = "tests/vectors/hf/llama";
/// The name the server knows the multi-vector checkpoint by.
const MV_MODEL: &str = "test/multi-vector";
/// The width of the projected vectors.
const DIM: usize = 4;

/// Where the checkpoint carries its projection.
#[derive(Clone, Copy)]
enum Projection {
    /// A top-level `linear` weight, as a ColBERT checkpoint holds it.
    ColBert,
    /// A sentence-transformers `Dense` module without `Pooling`, as PyLate saves it, with the
    /// query prefix `t7 ` and the document prefix `t8 `.
    SentenceTransformers,
}

/// The projection's weights for a model `hidden` wide, `[DIM, hidden]` row by row.
fn projection(hidden: usize) -> Vec<f32> {
    (0..DIM * hidden)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 6.0)
        .collect()
}

/// The little-endian bytes of `values`.
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// A server serving the tiny checkpoint with a multi-vector projection, and the scratch
/// directory it was written to.
async fn server_with_projection(kind: Projection) -> (APIServer, std::path::PathBuf) {
    use safetensors::tensor::TensorView;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT);
    let dir = crate::test_dir(&format!(
        "loken-multi-vector-{}",
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config: Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let hidden = config["hidden_size"].as_u64().unwrap() as usize;
    let vocab_size = config["vocab_size"].as_u64().unwrap() as u32;
    let context_length = config["max_position_embeddings"].as_u64().unwrap() as usize;
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let bytes = std::fs::read(src.join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let weights = bytes_of(&projection(hidden));
    let mut tensors: Vec<(String, TensorView)> = st.tensors().into_iter().collect();
    match kind {
        Projection::ColBert => tensors.push((
            "linear.weight".into(),
            TensorView::new(safetensors::Dtype::F32, vec![DIM, hidden], &weights).unwrap(),
        )),
        Projection::SentenceTransformers => {
            let modules = json!([
                {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Dense", "type": "pylate.models.Dense.Dense"},
            ]);
            std::fs::write(dir.join("modules.json"), modules.to_string()).unwrap();
            std::fs::create_dir_all(dir.join("1_Dense")).unwrap();
            let dense = json!({"in_features": hidden, "out_features": DIM, "bias": false,
                "activation_function": "torch.nn.modules.linear.Identity"});
            std::fs::write(dir.join("1_Dense/config.json"), dense.to_string()).unwrap();
            let view =
                TensorView::new(safetensors::Dtype::F32, vec![DIM, hidden], &weights).unwrap();
            let out = safetensors::serialize([("linear.weight", view)], None).unwrap();
            std::fs::write(dir.join("1_Dense/model.safetensors"), out).unwrap();
            let prefixes = json!({"query_prefix": "t7 ", "document_prefix": "t8 "});
            std::fs::write(
                dir.join("config_sentence_transformers.json"),
                prefixes.to_string(),
            )
            .unwrap();
        }
    }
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
        .expect("the tiny multi-vector checkpoint loads");
    assert!(engine.is_multi_vector().await, "the projection is read");
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state
        .engines
        .write()
        .await
        .push(LoadedModelEntry::new(MV_MODEL.to_string(), engine, Some(1)));
    (state, dir)
}

/// The status and the JSON of a route's answer.
async fn answer(response: Response) -> (axum::http::StatusCode, Value) {
    let status = response.status();
    let text = body_text(response).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

async fn embeddings(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    let headers = axum::http::HeaderMap::new();
    answer(openai::openai_embeddings(State(state.clone()), headers, Json(body)).await).await
}

async fn rerank(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    let headers = axum::http::HeaderMap::new();
    answer(openai::openai_rerank(State(state.clone()), headers, Json(body)).await).await
}

async fn score(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    answer(openai::pooling::score(State(state.clone()), Json(body)).await).await
}

async fn pooling(state: &APIServer, body: Value) -> (axum::http::StatusCode, Value) {
    let headers = axum::http::HeaderMap::new();
    answer(openai::vllm::pooling(State(state.clone()), headers, Json(body)).await).await
}

/// The vectors of a JSON matrix.
fn matrix(v: &Value) -> Vec<Vec<f32>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect()
}

/// The vectors `/v1/embeddings` gives `text`.
async fn vectors_of(state: &APIServer, text: &str) -> Vec<Vec<f32>> {
    let (status, v) = embeddings(state, json!({"model": MV_MODEL, "input": text})).await;
    assert!(status.is_success(), "{v}");
    matrix(&v["data"][0]["embedding"])
}

/// The score of each result, by the index of its document.
fn by_index(reranked: &Value, n: usize) -> Vec<f32> {
    let mut scores = vec![f32::NAN; n];
    for r in reranked["results"].as_array().unwrap() {
        scores[r["index"].as_u64().unwrap() as usize] =
            r["relevance_score"].as_f64().unwrap() as f32;
    }
    scores
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
}

/// `/v1/embeddings` answers one projected, unit vector per token, the same vectors
/// `/pooling` with `token_embed` and `/v1/multi-vector` give, counted in `usage`.
#[tokio::test(flavor = "multi_thread")]
async fn the_embeddings_route_answers_one_vector_per_token() {
    let (state, dir) = server_with_projection(Projection::ColBert).await;
    let (status, v) = embeddings(
        &state,
        json!({"model": MV_MODEL, "input": ["t1 t2 t3", "t4"]}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    let first = matrix(&v["data"][0]["embedding"]);
    let second = matrix(&v["data"][1]["embedding"]);
    assert!(first.len() >= 3 && !second.is_empty(), "{v}");
    assert_eq!(first.len() - second.len(), 2, "one vector per token");
    for vector in first.iter().chain(&second) {
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert_eq!(vector.len(), DIM);
        assert!((norm - 1.0).abs() < 1e-4, "{norm}");
    }
    assert_eq!(
        v["usage"]["prompt_tokens"].as_u64().unwrap() as usize,
        first.len() + second.len()
    );

    let (status, p) = pooling(
        &state,
        json!({"model": MV_MODEL, "task": "token_embed", "input": ["t1 t2 t3"]}),
    )
    .await;
    assert!(status.is_success(), "{p}");
    assert_eq!(matrix(&p["data"][0]["data"]), first);
    let jina = answer(
        openai::vllm::multi_vector(
            State(state.clone()),
            Json(json!({"model": MV_MODEL, "input": [{"text": "t1 t2 t3"}]})),
        )
        .await
        .unwrap(),
    )
    .await
    .1;
    assert_eq!(matrix(&jina["data"][0]["embeddings"]), first);

    let bad = axum::http::StatusCode::BAD_REQUEST;
    let (status, v) = embeddings(
        &state,
        json!({"model": MV_MODEL, "input": "t1", "encoding_format": "base64"}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    let (status, v) = embeddings(
        &state,
        json!({"model": MV_MODEL, "input": "t1", "dimensions": 2}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `/score` and `/v1/rerank` sum, over the query's vectors, the best dot product with any of
/// the document's.
#[tokio::test(flavor = "multi_thread")]
async fn score_and_rerank_sum_the_best_match_of_each_query_vector() {
    let (state, dir) = server_with_projection(Projection::ColBert).await;
    let docs = ["t3 t4", "t1 t5 t9"];
    let query = vectors_of(&state, "t1 t2").await;
    let mut want = Vec::new();
    for d in docs {
        let doc = vectors_of(&state, d).await;
        want.push(crate::inference::model::embedding::late_interaction(
            &query, &doc,
        ));
    }
    let (status, v) = score(
        &state,
        json!({"model": MV_MODEL, "text_1": "t1 t2", "text_2": docs}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    let scores: Vec<f32> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["score"].as_f64().unwrap() as f32)
        .collect();
    assert!(close(&scores, &want), "{scores:?} {want:?}");

    let (status, r) = rerank(
        &state,
        json!({"model": MV_MODEL, "query": "t1 t2", "documents": docs,
            "return_documents": true}),
    )
    .await;
    assert!(status.is_success(), "{r}");
    assert!(close(&by_index(&r, 2), &want), "{r}");
    let top = &r["results"][0];
    let at = top["index"].as_u64().unwrap() as usize;
    assert_eq!(top["document"], json!({"text": docs[at]}));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A sentence-transformers checkpoint is read with its `Dense` module, and scores a query and
/// a document after the prefixes it declares.
#[tokio::test(flavor = "multi_thread")]
async fn a_sentence_transformers_checkpoint_scores_after_its_prefixes() {
    let (state, dir) = server_with_projection(Projection::SentenceTransformers).await;
    let query = vectors_of(&state, "t7 t1 t2").await;
    let doc = vectors_of(&state, "t8 t3 t1").await;
    assert_eq!(query[0].len(), DIM);
    let want = crate::inference::model::embedding::late_interaction(&query, &doc);
    let (status, v) = score(
        &state,
        json!({"model": MV_MODEL, "text_1": "t1 t2", "text_2": "t3 t1"}),
    )
    .await;
    assert!(status.is_success(), "{v}");
    let got = v["data"][0]["score"].as_f64().unwrap() as f32;
    assert!((got - want).abs() < 1e-4, "{got} {want}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A page image is refused by a multi-vector model without a vision tower, and by a model
/// that is not multi-vector.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_image_needs_a_multi_vector_model_with_a_tower() {
    let page = json!({"content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]});
    let bad = axum::http::StatusCode::BAD_REQUEST;
    let (state, dir) = server_with_projection(Projection::ColBert).await;
    let (status, v) = rerank(
        &state,
        json!({"model": MV_MODEL, "query": "t1", "documents": [page.clone()]}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    assert!(v.to_string().contains("reads no images"), "{v}");
    let (status, v) = score(
        &state,
        json!({"model": MV_MODEL, "text_1": "t1", "text_2": page.clone()}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    let _ = std::fs::remove_dir_all(&dir);

    let (state, dir, _) = server_with_tiny_model().await;
    let (status, v) = rerank(
        &state,
        json!({"model": MODEL, "query": "t1", "documents": [page]}),
    )
    .await;
    assert_eq!(status, bad, "{v}");
    assert!(v.to_string().contains("texts only"), "{v}");
    let _ = std::fs::remove_dir_all(&dir);
}
