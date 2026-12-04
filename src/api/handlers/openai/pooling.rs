//! The scoring, classification and embedding surfaces other servers name differently: Cohere's
//! `/v2/rerank` and `/v2/embed`, vLLM's `/score`, `/classify` and the classification tasks of
//! `/pooling`. Each reads its own request shape, runs the engine work that serves it, and writes
//! its own response shape.

use super::late_interaction::ScoreInput;
use super::*;
use crate::inference::model::reranker::head;
use axum::response::IntoResponse;

/// The JSON a handler answered with, and its status.
async fn answer(resp: Response) -> (axum::http::StatusCode, serde_json::Value) {
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

/// A request id in the shape the clients of these surfaces expect to read.
fn request_id() -> String {
    format!("{:032x}", rand::random::<u128>())
}

/// The strings of a Cohere `documents` array: plain strings, or objects carrying `text`.
fn document_texts(documents: &serde_json::Value) -> Option<Vec<String>> {
    documents
        .as_array()?
        .iter()
        .map(|d| match d {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Object(o) => o.get("text")?.as_str().map(str::to_string),
            _ => None,
        })
        .collect()
}

/// Cohere `/v2/rerank`: `{model, query, documents, top_n, return_documents}` answered with
/// `{id, results: [{index, relevance_score}], meta}`.
pub(crate) async fn cohere_rerank(
    State(state): State<APIServer>,
    headers: axum::http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let Some(documents) = body.get("documents").and_then(document_texts) else {
        return ApiError::Validation(
            "`documents` must be an array of strings or of objects with a `text`".into(),
        )
        .into_response();
    };
    let mut adapted = serde_json::json!({
        "model": body.get("model").cloned().unwrap_or_default(),
        "query": body.get("query").cloned().unwrap_or_default(),
        "documents": documents,
    });
    if let Some(n) = body.get("top_n") {
        adapted["top_n"] = n.clone();
    }
    let return_documents = body
        .get("return_documents")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    adapted["return_documents"] = serde_json::json!(return_documents);
    let (status, v) = answer(openai_rerank(State(state), headers, Json(adapted)).await).await;
    if !status.is_success() {
        return (status, Json(v)).into_response();
    }
    Json(serde_json::json!({
        "id": request_id(),
        "results": v["results"],
        "meta": {
            "api_version": {"version": "2"},
            "billed_units": {"search_units": 1},
        },
    }))
    .into_response()
}

/// The embedding types `/v2/embed` serves.
const COHERE_TYPES: [&str; 6] = ["float", "base64", "int8", "uint8", "ubinary", "binary"];

/// The OpenAI embeddings body a Cohere `/v2/embed` body stands for: `texts` as `input`;
/// `images` (data URIs) and `inputs` (content lists) as one conversation each in
/// `messages`. Exactly one of the three, non-empty, as Cohere requires.
pub(crate) fn cohere_embed_request(body: &serde_json::Value) -> Result<serde_json::Value, String> {
    use serde_json::{json, Value};
    let given: Vec<&str> = ["texts", "images", "inputs"]
        .into_iter()
        .filter(|k| body.get(*k).is_some_and(|v| !v.is_null()))
        .collect();
    let [field] = given.as_slice() else {
        return Err("exactly one of `texts`, `images` or `inputs` must be given".into());
    };
    let items = body[*field]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("`{field}` must be a non-empty array"))?;
    let user = |content: Value| json!([{"role": "user", "content": content}]);
    let mut adapted = json!({"model": body.get("model").cloned().unwrap_or_default()});
    match *field {
        "texts" => {
            let texts: Option<Vec<&str>> = items.iter().map(Value::as_str).collect();
            adapted["input"] = json!(texts.ok_or("`texts` must be an array of strings")?);
        }
        "images" => {
            let conversations: Option<Vec<Value>> = items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|url| user(json!([{"type": "image_url", "image_url": {"url": url}}])))
                })
                .collect();
            adapted["messages"] =
                json!(conversations.ok_or("`images` must be an array of data URIs")?);
        }
        _ => {
            let conversations: Option<Vec<Value>> = items
                .iter()
                .map(|v| v.get("content").filter(|c| c.is_array()).cloned().map(user))
                .collect();
            adapted["messages"] =
                json!(conversations.ok_or("each of `inputs` needs a `content` array")?);
        }
    }
    if let Some(d) = body.get("output_dimension").filter(|d| !d.is_null()) {
        adapted["dimensions"] = d.clone();
    }
    Ok(adapted)
}

/// Cohere `/v2/embed`: `{model, texts | images | inputs, input_type, embedding_types,
/// output_dimension}` answered with `{id, embeddings: {float, base64, int8, uint8, ubinary, binary}, texts, meta,
/// response_type}`. Float and base64 (little-endian f32) embeddings are served.
pub(crate) async fn cohere_embed(
    State(state): State<APIServer>,
    headers: axum::http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let adapted = match cohere_embed_request(&body) {
        Ok(a) => a,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    let texts: Option<Vec<String>> = adapted["input"].as_array().map(|a| {
        a.iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    });
    let types: Vec<String> = body
        .get("embedding_types")
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_else(|| vec!["float".to_string()]);
    if let Some(other) = types.iter().find(|t| !COHERE_TYPES.contains(&t.as_str())) {
        return ApiError::Validation(format!(
            "embedding type `{other}` is not served; ask for `float`, `base64`, `int8`, `uint8`, `ubinary` or `binary`"
        ))
        .into_response();
    }
    let (status, v) = answer(openai_embeddings(State(state), headers, Json(adapted)).await).await;
    if !status.is_success() {
        return (status, Json(v)).into_response();
    }
    let vectors: Vec<serde_json::Value> = v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|d| d["embedding"].clone())
        .collect();
    let mut embeddings = serde_json::Map::new();
    for t in &types {
        let encoded: Vec<serde_json::Value> = match t.as_str() {
            "base64" => vectors.iter().map(base64_vector).collect(),
            "int8" => vectors.iter().map(int8_vector).collect(),
            "uint8" => vectors.iter().map(uint8_vector).collect(),
            "ubinary" => vectors.iter().map(ubinary_vector).collect(),
            "binary" => vectors.iter().map(binary_vector).collect(),
            _ => vectors.clone(),
        };
        embeddings.insert(t.clone(), serde_json::Value::Array(encoded));
    }
    let mut out = serde_json::json!({
        "id": request_id(),
        "embeddings": embeddings,
        "meta": {"api_version": {"version": "2"}},
        "response_type": "embeddings_by_type",
    });
    if let Some(texts) = texts {
        out["texts"] = serde_json::json!(texts);
    }
    Json(out).into_response()
}

/// A float vector as base64 of its little-endian f32 bytes, the way `/v1/embeddings`
/// encodes it.
fn base64_vector(v: &serde_json::Value) -> serde_json::Value {
    use base64::Engine as _;
    let bytes: Vec<u8> = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_f64)
        .flat_map(|x| (x as f32).to_le_bytes())
        .collect();
    serde_json::Value::String(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// The values of a JSON vector, as `f32`.
fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_f64)
        .map(|x| x as f32)
        .collect()
}

/// Each value scaled by the largest magnitude of the vector to -127..=127.
///
/// A vector of zeros gives zeros.
fn int8_of(x: &[f32]) -> Vec<i32> {
    let m = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    x.iter()
        .map(|v| {
            if m == 0.0 {
                0
            } else {
                (v / m * 127.0).round() as i32
            }
        })
        .collect()
}

/// The sign bits, 1 for a positive value, 8 to a byte, the first value in the highest bit.
///
/// The last byte is padded with 0 bits.
fn ubinary_of(x: &[f32]) -> Vec<i32> {
    x.chunks(8)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0, |byte, (i, v)| byte | (i32::from(*v > 0.0) << (7 - i)))
        })
        .collect()
}

fn ints(values: Vec<i32>) -> serde_json::Value {
    serde_json::Value::Array(values.into_iter().map(serde_json::Value::from).collect())
}

/// A float vector as int8, Cohere's `int8` type.
fn int8_vector(v: &serde_json::Value) -> serde_json::Value {
    ints(int8_of(&floats(v)))
}

/// A float vector as uint8: the int8 values plus 128.
fn uint8_vector(v: &serde_json::Value) -> serde_json::Value {
    ints(int8_of(&floats(v)).into_iter().map(|b| b + 128).collect())
}

/// A float vector as its packed sign bits, each byte in 0..=255.
fn ubinary_vector(v: &serde_json::Value) -> serde_json::Value {
    ints(ubinary_of(&floats(v)))
}

/// A float vector as its packed sign bits, each byte minus 128.
fn binary_vector(v: &serde_json::Value) -> serde_json::Value {
    ints(
        ubinary_of(&floats(v))
            .into_iter()
            .map(|b| b - 128)
            .collect(),
    )
}

/// The `truncate_prompt_tokens` of a request: `None` when absent, the number of tokens to keep
/// from the end of each input, or why it is refused.
fn truncation(body: &serde_json::Value, window: Option<usize>) -> Result<Option<usize>, String> {
    let val = match body.get("truncate_prompt_tokens") {
        Some(v) => v,
        None => return Ok(None),
    };
    // Absent or JSON null gives Ok(None) (handled above and below).
    if val.is_null() {
        return Ok(None);
    }
    let k = match val.as_i64() {
        Some(v) => v,
        None => return Err("truncate_prompt_tokens must be an integer".into()),
    };
    if k == -1 {
        Ok(window)
    } else if k <= 0 {
        Err("truncate_prompt_tokens must be positive or -1".into())
    } else {
        Ok(Some(k as usize))
    }
}

/// The pairs a score request names: `text_1` against each of `text_2` when one is a single
/// input, or element by element when both are lists of the same length.
///
/// An input is a string, or vLLM's `{content}` of text and image parts.
pub(crate) fn score_pairs(
    first: &serde_json::Value,
    second: &serde_json::Value,
) -> Result<Vec<(ScoreInput, ScoreInput)>, String> {
    let list = |v: &serde_json::Value| -> Option<Vec<ScoreInput>> {
        match v {
            serde_json::Value::Null => None,
            v => super::late_interaction::score_inputs(v).ok(),
        }
    };
    let (Some(a), Some(b)) = (list(first), list(second)) else {
        return Err(
            "`text_1` and `text_2` must be strings, `content` lists, or arrays of them".into(),
        );
    };
    if a.is_empty() || b.is_empty() {
        return Err("`text_1` and `text_2` must not be empty".into());
    }
    match (a.len(), b.len()) {
        (1, _) => Ok(b.into_iter().map(|d| (a[0].clone(), d)).collect()),
        (_, 1) => Ok(a.into_iter().map(|q| (q, b[0].clone())).collect()),
        (x, y) if x == y => Ok(a.into_iter().zip(b).collect()),
        (x, y) => Err(format!(
            "`text_1` has {x} entries and `text_2` has {y}: send one of them alone, or equal lengths"
        )),
    }
}

/// The engine serving the body's `model`, loaded when it is not, with the name it is served
/// under.
pub(crate) async fn serving_engine(
    state: &APIServer,
    body: &serde_json::Value,
) -> Result<(String, Arc<LlmEngine>), Response> {
    let model = text_field(body, "model");
    if let Err(e) = validate_model_id(&model) {
        return Err(e.into_response());
    }
    let model_name = state.served_model_id(&model).await;
    let keep_alive = state.get_effective_keep_alive(None);
    if let Err(e) = state.ensure_loaded(&model_name, keep_alive).await {
        return Err(
            ApiError::NotFound(format!("model '{model_name}' could not be loaded: {e}"))
                .into_response(),
        );
    }
    let Ok(engine) = state.get_engine(&model_name).await else {
        return Err(ApiError::NotFound(format!("Model '{model_name}' not loaded")).into_response());
    };
    state.reset_expiration(&model_name).await;
    Ok((model_name, engine))
}

/// The refusal of a classification task by a model without a classification head.
fn no_head(model: &str, task: &str) -> ApiError {
    ApiError::Validation(format!(
        "model '{model}' cannot {task}: it has no classification head \
         (no `cls`, `cls.output`, `score` or `classifier` tensor)"
    ))
}

/// The refusal of a read of hidden states by a model whose load does not give them.
pub(crate) async fn no_hidden_states(
    engine: &LlmEngine,
    model: &str,
    task: &str,
) -> Option<String> {
    (!engine.reads_hidden_states().await).then(|| refusal_without_states(model, task))
}

/// The reason a model that gives no hidden states cannot `task`.
pub(crate) fn refusal_without_states(model: &str, task: &str) -> String {
    format!(
        "model '{model}' cannot {task}: its load does not give the hidden states of a \
         language model"
    )
}

/// `response` with the error body of vLLM's shape: `{error: {message, type, param, code}}`,
/// `type` the name of the status and `code` the status.
/// A successful response is returned as it is.
pub(crate) async fn in_vllm_shape(response: Response) -> Response {
    let status = response.status();
    if status.is_success() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX)
        .await
        .unwrap_or_default();
    let found: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
    let message = found["error"]["message"]
        .as_str()
        .or_else(|| found["message"].as_str())
        .map_or_else(
            || String::from_utf8_lossy(&bytes).into_owned(),
            str::to_string,
        );
    let kind = match status.as_u16() {
        400 => "BadRequestError".to_string(),
        404 => "NotFoundError".to_string(),
        500 => "InternalServerError".to_string(),
        _ => format!(
            "{}Error",
            status
                .canonical_reason()
                .unwrap_or("Unknown")
                .replace(' ', "")
        ),
    };
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    let shaped = serde_json::json!({
        "error": {"message": message, "type": kind, "param": null, "code": status.as_u16()}
    });
    (parts, Json(shaped)).into_response()
}

/// One classified input: the scores `activation` makes of the head's `logits` and the label of
/// the highest.
pub(crate) fn classification(
    index: usize,
    logits: &[f32],
    labels: &[String],
    activation: head::Activation,
) -> serde_json::Value {
    let probs = activation.scores(logits);
    let label = labels.get(head::argmax(&probs)).cloned();
    serde_json::json!({
        "index": index,
        "label": label,
        "probs": probs,
        "num_classes": probs.len(),
    })
}

/// vLLM `/classify` and `/v1/classify`: `{model, input}`, `input` a text or a list of texts,
/// answered with `{id, object: "list", created, model, data: [{index, label, probs,
/// num_classes}], usage}` from the model's classification head.
pub(crate) async fn classify(
    State(state): State<APIServer>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    in_vllm_shape(classify_texts(state, body).await).await
}

async fn classify_texts(state: APIServer, body: serde_json::Value) -> Response {
    let texts = match super::vllm::texts_of(body.get("input")) {
        Ok(t) => t,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    // An empty text has no token to read a class from.
    if let Some(i) = texts.iter().position(|t| t.trim().is_empty()) {
        return ApiError::Validation(format!("input {i} is empty")).into_response();
    }
    let (model_name, engine) = match serving_engine(&state, &body).await {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let Some(labels) = engine.classifier_labels().await else {
        return no_head(&model_name, "classify").into_response();
    };
    let activation = engine.classifier_activation().await.unwrap_or_default();
    if let Some(why) = no_hidden_states(&engine, &model_name, "classify").await {
        return ApiError::Validation(why).into_response();
    }
    let trunc_k = match truncation(&body, engine.context_window().await) {
        Ok(t) => t,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    let mut data = Vec::with_capacity(texts.len());
    let mut tokens = 0usize;
    for (i, text) in texts.iter().enumerate() {
        if let Some(k) = trunc_k {
            // Tokenize the text with special tokens added as a prompt is read.
            let Some(res) = engine.tokenize(text, true).await else {
                return ApiError::Internal(format!("classify (idx={i}): no model loaded"))
                    .into_response();
            };
            let (ids, _) = match res {
                Ok(ids) => ids,
                Err(e) => {
                    return ApiError::Internal(format!("classify (idx={i}): tokenize: {e}"))
                        .into_response()
                }
            };
            // Keep the last k ids when there are more.
            let kept: Vec<u32> = if ids.len() > k {
                let start = ids.len() - k;
                ids.into_iter().skip(start).collect()
            } else {
                ids
            };
            tokens += kept.len();
            match engine.classify_ids(kept).await {
                Ok(logits) => data.push(classification(i, &logits, &labels, activation)),
                Err(e) => {
                    return ApiError::Internal(format!("classify (idx={i}): {e}")).into_response();
                }
            }
        } else {
            tokens += engine.count_tokens(text).await.unwrap_or(0);
            match engine.classify(text).await {
                Ok(logits) => data.push(classification(i, &logits, &labels, activation)),
                Err(e) => {
                    return ApiError::Internal(format!("classify (idx={i}): {e}")).into_response();
                }
            }
        }
    }
    Json(serde_json::json!({
        "id": format!("classify-{}", request_id()),
        "object": "list",
        "created": crate::timestamp::now_secs(),
        "model": model_name,
        "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens, "completion_tokens": 0},
    }))
    .into_response()
}

/// vLLM `/pooling` with the task `classify` or `token_classify`: the class probabilities of
/// each input, or of each token of each input, in `data[].data`.
pub(crate) async fn pooled_classes(
    state: &APIServer,
    body: &serde_json::Value,
    per_token: bool,
) -> Response {
    let texts = match super::vllm::texts_of(body.get("input")) {
        Ok(t) => t,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    // An empty text has no token to read a class from.
    if let Some(i) = texts.iter().position(|t| t.trim().is_empty()) {
        return ApiError::Validation(format!("input {i} is empty")).into_response();
    }
    let (model_name, engine) = match serving_engine(state, body).await {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let task = if per_token {
        "token_classify"
    } else {
        "classify"
    };
    let Some(activation) = engine.classifier_activation().await else {
        return no_head(&model_name, task).into_response();
    };
    if let Some(why) = no_hidden_states(&engine, &model_name, task).await {
        return ApiError::Validation(why).into_response();
    }
    let mut data = Vec::with_capacity(texts.len());
    let mut tokens = 0usize;
    for (i, text) in texts.iter().enumerate() {
        let pooled = if per_token {
            engine.classify_tokens(text).await.map(|rows| {
                tokens += rows.len();
                serde_json::json!(rows
                    .iter()
                    .map(|r| activation.scores(r))
                    .collect::<Vec<_>>())
            })
        } else {
            tokens += engine.count_tokens(text).await.unwrap_or(0);
            engine
                .classify(text)
                .await
                .map(|logits| serde_json::json!(activation.scores(&logits)))
        };
        match pooled {
            Ok(v) => data.push(serde_json::json!({"index": i, "object": "pooling", "data": v})),
            Err(e) => return ApiError::Internal(format!("{task} (idx={i}): {e}")).into_response(),
        }
    }
    Json(serde_json::json!({
        "id": format!("pool-{}", request_id()),
        "object": "list",
        "created": crate::timestamp::now_secs(),
        "model": model_name,
        "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }))
    .into_response()
}

/// How a model scores a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scorer {
    /// The sigmoid of its classification head's single logit, the pair read together.
    Head,
    /// The late interaction of the token vectors of the 2 inputs.
    LateInteraction,
    /// The cosine of the embeddings of the 2 texts.
    Cosine,
    /// The probability of `yes` against `no` after the reranker prompt.
    YesNo,
}

/// The scorer of a model whose head has `labels` labels (`None` without a head), that is
/// `multi_vector`, that `embeds` texts, and whose vocabulary has the `yes` and `no` tokens
/// when `yes_no`.
///
/// An error names why the model cannot score.
pub(crate) fn scorer(
    labels: Option<usize>,
    multi_vector: bool,
    embeds: bool,
    yes_no: bool,
) -> Result<Scorer, String> {
    match labels {
        Some(1) => Ok(Scorer::Head),
        Some(n) => Err(format!(
            "its classification head has {n} labels and a score needs 1"
        )),
        None if multi_vector => Ok(Scorer::LateInteraction),
        None if embeds => Ok(Scorer::Cosine),
        None if yes_no => Ok(Scorer::YesNo),
        None => Err(
            "it has no classification head, it does not pool, and its vocabulary has no \
             `yes` and `no` tokens"
                .into(),
        ),
    }
}

/// vLLM `/score` and `/v1/score`: `{model, text_1, text_2}` answered with one relevance score
/// per pair, `{id, object: "list", model, data: [{index, object: "score", score}], usage}`.
///
/// A model with a 1-label classification head scores each pair as a cross-encoder.
/// A multi-vector model scores by late interaction, for texts and page images.
/// An embedding model scores the cosine of the 2 embeddings.
/// Another model scores `yes` against `no` after the reranker prompt.
pub(crate) async fn score(
    State(state): State<APIServer>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    in_vllm_shape(score_pairs_of(state, body).await).await
}

async fn score_pairs_of(state: APIServer, body: serde_json::Value) -> Response {
    let pairs = match score_pairs(
        body.get("text_1").unwrap_or(&serde_json::Value::Null),
        body.get("text_2").unwrap_or(&serde_json::Value::Null),
    ) {
        Ok(p) => p,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    let (model_name, engine) = match serving_engine(&state, &body).await {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let labels = engine.classifier_labels().await.map(|l| l.len());
    let activation = engine.classifier_activation().await.unwrap_or_default();
    let embeds = engine.pools().await || engine.embeds_images();
    let scorer = match scorer(
        labels,
        engine.is_multi_vector().await,
        embeds,
        engine.answers_yes_no().await,
    ) {
        Ok(s) => s,
        Err(why) => {
            return ApiError::Validation(format!("model '{model_name}' cannot score: {why}"))
                .into_response()
        }
    };
    // A head and the token vectors read hidden states, and the cosine reads an embedding.
    let missing = match scorer {
        Scorer::Head | Scorer::LateInteraction => {
            no_hidden_states(&engine, &model_name, "score").await
        }
        Scorer::Cosine => {
            (!engine.embeds_texts().await).then(|| refusal_without_states(&model_name, "score"))
        }
        Scorer::YesNo => None,
    };
    if let Some(why) = missing {
        return ApiError::Validation(why).into_response();
    }
    if scorer != Scorer::LateInteraction
        && pairs
            .iter()
            .any(|(q, d)| q.text().is_none() || d.text().is_none())
    {
        return ApiError::Validation(format!(
            "model '{model_name}' is not multi-vector and scores texts only"
        ))
        .into_response();
    }
    let images = pairs.iter().any(|(q, d)| q.has_image() || d.has_image());
    if let Some(why) = super::late_interaction::refuse_images(&engine, &model_name, images).await {
        return ApiError::Validation(why).into_response();
    }
    let mut embedded: std::collections::HashMap<String, Vec<f32>> = Default::default();
    // The token vectors of each input, read as a query when the flag is set.
    let mut vectors: std::collections::HashMap<(bool, ScoreInput), Vec<Vec<f32>>> =
        Default::default();
    let mut data = Vec::with_capacity(pairs.len());
    let mut tokens = 0usize;
    for (i, (query_input, document_input)) in pairs.into_iter().enumerate() {
        if scorer == Scorer::LateInteraction {
            for (is_query, input) in [(true, &query_input), (false, &document_input)] {
                let key = (is_query, input.clone());
                if vectors.contains_key(&key) {
                    continue;
                }
                match super::late_interaction::input_vectors(
                    &state,
                    &engine,
                    input,
                    is_query,
                    i + 1,
                )
                .await
                {
                    Ok(v) => {
                        vectors.insert(key, v);
                    }
                    Err(e) => {
                        return ApiError::Internal(format!("score (idx={i}): {e}")).into_response()
                    }
                }
            }
            let q = &vectors[&(true, query_input)];
            let d = &vectors[&(false, document_input)];
            tokens += q.len() + d.len();
            let s = crate::inference::model::embedding::late_interaction(q, d);
            data.push(serde_json::json!({"index": i, "object": "score", "score": s}));
            continue;
        }
        let query = query_input.text().unwrap_or_default();
        let document = document_input.text().unwrap_or_default();
        tokens += engine.count_tokens(&query).await.unwrap_or(0)
            + engine.count_tokens(&document).await.unwrap_or(0);
        let scored: Result<f32, String> = match scorer {
            Scorer::Head => engine
                .classify_pair(&query, &document)
                .await
                .map(|l| activation.scores(&l)[0])
                .map_err(|e| e.to_string()),
            Scorer::YesNo => engine
                .rerank_score(query, document, String::new())
                .await
                .map_err(|e| e.to_string()),
            Scorer::Cosine | Scorer::LateInteraction => {
                let mut vectors = Vec::with_capacity(2);
                for text in [query, document] {
                    if !embedded.contains_key(&text) {
                        match engine.generate_embeddings(&text).await {
                            Ok(v) => {
                                embedded.insert(text.clone(), v);
                            }
                            Err(e) => {
                                return ApiError::Internal(format!("score (idx={i}): {e}"))
                                    .into_response()
                            }
                        }
                    }
                    vectors.push(embedded[&text].clone());
                }
                Ok(head::cosine(&vectors[0], &vectors[1]))
            }
        };
        match scored {
            Ok(s) => data.push(serde_json::json!({"index": i, "object": "score", "score": s})),
            Err(e) => {
                return ApiError::Internal(format!("score (idx={i}): {e}")).into_response();
            }
        }
    }
    Json(serde_json::json!({
        "id": format!("score-{}", request_id()),
        "object": "list",
        "created": crate::timestamp::now_secs(),
        "model": model_name,
        "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn documents_are_strings_or_objects_with_text() {
        let got = document_texts(&json!(["a", {"text": "b"}])).unwrap();
        assert_eq!(got, ["a", "b"]);
        assert!(document_texts(&json!(["a", 3])).is_none());
        assert!(document_texts(&json!({"text": "a"})).is_none());
    }

    /// Cohere's three input fields map onto `input` and `messages`; one, and only one, is
    /// taken, and `output_dimension` becomes `dimensions`.
    #[test]
    fn a_cohere_embed_body_maps_onto_the_openai_one() {
        let t = cohere_embed_request(&json!({"model": "m", "texts": ["a", "b"],
            "output_dimension": 8}))
        .unwrap();
        assert_eq!(
            t,
            json!({"model": "m", "input": ["a", "b"], "dimensions": 8})
        );
        let i = cohere_embed_request(&json!({"model": "m",
            "images": ["data:image/png;base64,AAAA"]}))
        .unwrap();
        assert_eq!(
            i["messages"],
            json!([[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]])
        );
        let parts = json!([{"type": "text", "text": "a cat"}]);
        let n = cohere_embed_request(&json!({"inputs": [{"content": parts}]})).unwrap();
        assert_eq!(n["messages"], json!([[{"role": "user", "content": parts}]]));
        assert!(cohere_embed_request(&json!({"texts": ["a"], "images": ["x"]})).is_err());
        assert!(cohere_embed_request(&json!({"texts": []})).is_err());
        assert!(cohere_embed_request(&json!({})).is_err());
        assert!(cohere_embed_request(&json!({"inputs": [{"content": "a"}]})).is_err());
    }

    /// A base64 vector is the little-endian f32 bytes of the floats.
    #[test]
    fn a_base64_vector_is_little_endian_f32() {
        let got = base64_vector(&json!([1.0, -2.5]));
        assert_eq!(got, json!("AACAPwAAIMA="));
    }

    #[test]
    fn a_score_pairs_one_text_with_each_of_the_others() {
        let t = |s: &str| ScoreInput::Text(s.into());
        let p = score_pairs(&json!("q"), &json!(["a", "b"])).unwrap();
        assert_eq!(p, [(t("q"), t("a")), (t("q"), t("b"))]);
        let p = score_pairs(&json!(["q1", "q2"]), &json!("d")).unwrap();
        assert_eq!(p, [(t("q1"), t("d")), (t("q2"), t("d"))]);
        let p = score_pairs(&json!(["q1", "q2"]), &json!(["a", "b"])).unwrap();
        assert_eq!(p, [(t("q1"), t("a")), (t("q2"), t("b"))]);
        let page = json!({"content": [{"type": "image_url", "image_url": {"url": "u"}}]});
        let p = score_pairs(&json!("q"), &json!([page, "b"])).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].1.text(), None);
        assert!(score_pairs(&json!(["q1", "q2"]), &json!(["a", "b", "c"])).is_err());
        assert!(score_pairs(&json!([]), &json!("a")).is_err());
        assert!(score_pairs(&json!(1), &json!("a")).is_err());
    }

    /// A classified input carries the probabilities, their count and the most probable label.
    #[test]
    fn a_classification_names_the_most_probable_label() {
        let labels = vec!["neg".to_string(), "pos".to_string()];
        let c = classification(3, &[0.0, 2.0], &labels, Default::default());
        assert_eq!(c["index"], 3);
        assert_eq!(c["label"], "pos");
        assert_eq!(c["num_classes"], 2);
        let probs: Vec<f64> = c["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_f64().unwrap())
            .collect();
        let e = 2f64.exp();
        assert!((probs[1] - e / (1.0 + e)).abs() < 1e-6, "{probs:?}");
        let one = classification(0, &[-1.0], &["yes".to_string()], Default::default());
        assert_eq!(one["label"], "yes");
        let p = one["probs"][0].as_f64().unwrap();
        assert!((p - 1.0 / (1.0 + 1f64.exp())).abs() < 1e-6);
    }

    /// A 1-label head scores first, then the token vectors of a multi-vector model, then the
    /// embeddings, then the yes and no tokens.
    #[test]
    fn the_scorer_follows_what_the_model_has() {
        assert_eq!(scorer(Some(1), true, true, true), Ok(Scorer::Head));
        assert!(scorer(Some(2), false, true, true)
            .unwrap_err()
            .contains("2 labels"));
        assert_eq!(scorer(None, true, true, true), Ok(Scorer::LateInteraction));
        assert_eq!(scorer(None, false, true, true), Ok(Scorer::Cosine));
        assert_eq!(scorer(None, false, false, true), Ok(Scorer::YesNo));
        assert!(scorer(None, false, false, false)
            .unwrap_err()
            .contains("no classification head"));
    }

    /// The integer and bit encodings follow the spec exactly.
    #[test]
    fn integer_and_bit_encodings_follow_their_definition() {
        let v = json!([0.5, -1.0, 0.25, 0.0, 1.0, -0.5, 0.1, -0.1, 0.9]);
        // int8: m = max |x_i| = 1.0, each value is round(x_i / m * 127)
        let int8 = int8_vector(&v);
        assert_eq!(int8, json!([64, -127, 32, 0, 127, -64, 13, -13, 114]));
        // uint8: int8 + 128
        let uint8 = uint8_vector(&v);
        assert_eq!(uint8, json!([192, 1, 160, 128, 255, 64, 141, 115, 242]));
        // ubinary: sign bits, 1 when x_i > 0, packed 8 to a byte
        // [0.5, -1.0, 0.25, 0.0, 1.0, -0.5, 0.1, -0.1] -> [1,0,1,0,1,0,1,0] = 0b1010_1010 = 170
        // [0.9] -> [1] padded with 7 zeros = 0b1000_0000 = 128
        let ubinary = ubinary_vector(&v);
        assert_eq!(ubinary, json!([170, 128]));
        // binary: each ubinary byte minus 128
        let binary = binary_vector(&v);
        assert_eq!(binary, json!([42, 0]));
    }

    /// Integer vectors rank as the float ones do.
    #[test]
    fn integer_vectors_rank_as_the_float_ones_do() {
        // A fixed linear congruential generator, values in -1..1.
        let mut state = 42u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let dim = 64;
        let query: Vec<f32> = (0..dim).map(|_| next()).collect();
        // Document i is the query plus noise that grows with i, so the float ranking is clear.
        let docs: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                let noise = 0.3 + i as f32 * 0.2;
                query.iter().map(|q| q + noise * next()).collect()
            })
            .collect();
        let best = |score: &dyn Fn(&Vec<f32>) -> f32| -> Vec<usize> {
            let mut order: Vec<usize> = (0..docs.len()).collect();
            order.sort_by(|&a, &b| score(&docs[b]).total_cmp(&score(&docs[a])));
            order
        };
        // Embeddings are compared by cosine, so every ranking is.
        let cosine = |a: &[f32], b: &[f32]| {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (norm(a) * norm(b))
        };
        let as_f32 = |v: Vec<i32>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
        let float = best(&|d| cosine(&query, d));
        let q8 = as_f32(int8_of(&query));
        let int8 = best(&|d| cosine(&q8, &as_f32(int8_of(d))));
        let qb = ubinary_of(&query);
        let bits = best(&|d| {
            let differ: u32 = qb
                .iter()
                .zip(ubinary_of(d))
                .map(|(q, x)| (q ^ x).count_ones())
                .sum();
            (dim as u32 - differ) as f32
        });
        assert_eq!(int8[0], float[0], "int8 {int8:?} float {float:?}");
        assert!(
            bits[..3].contains(&float[0]),
            "bits {bits:?} float {float:?}"
        );
    }

    /// The `truncate_prompt_tokens` parsing rules.
    #[test]
    fn truncation_parses_absent_null_and_valid_values() {
        let body = serde_json::json!({"model": "test"});
        // Absent gives None.
        assert_eq!(truncation(&body, Some(4096)).unwrap(), None);
        // Null gives None.
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": null});
        assert_eq!(truncation(&body, Some(4096)).unwrap(), None);
        // Positive integer gives Some(k).
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": 5});
        assert_eq!(truncation(&body, Some(4096)).unwrap(), Some(5));
        // -1 with a window gives the window.
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": -1});
        assert_eq!(truncation(&body, Some(4096)).unwrap(), Some(4096));
        // -1 with no window gives None.
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": -1});
        assert_eq!(truncation(&body, None).unwrap(), None);
        // 0 is an error.
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": 0});
        assert!(truncation(&body, Some(4096))
            .unwrap_err()
            .contains("truncate_prompt_tokens"));
        // -2 is an error.
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": -2});
        assert!(truncation(&body, Some(4096))
            .unwrap_err()
            .contains("truncate_prompt_tokens"));
        // 3.5 is an error (not an integer).
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": 3.5});
        assert!(truncation(&body, Some(4096))
            .unwrap_err()
            .contains("truncate_prompt_tokens"));
        // "x" is an error (not an integer).
        let body = serde_json::json!({"model": "test", "truncate_prompt_tokens": "x"});
        assert!(truncation(&body, Some(4096))
            .unwrap_err()
            .contains("truncate_prompt_tokens"));
    }
}
