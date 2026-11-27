//! The token vectors of a multi-vector model, and late interaction over them, in the shapes of
//! vLLM's pooling API: `/v1/embeddings` answers one vector per token, and the rerank and score
//! routes sum, over the query's vectors, the best dot product with any of the document's.
//!
//! A query or a document is a string, or vLLM's `{"content": [...]}` of `text` and
//! `image_url` parts.
//! An image is read by the model's vision tower at a placeholder of the prompt, so a page image
//! gives one vector per row the tower writes.

use super::*;
use serde_json::Value;

/// One part of a scored input.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ScorePart {
    Text(String),
    /// An image by its URL: a `data:` URL carrying base64, or an http(s) URL.
    Image(String),
}

/// One query or document of a score.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ScoreInput {
    Text(String),
    /// vLLM's `content` list, in order.
    Parts(Vec<ScorePart>),
}

impl ScoreInput {
    /// The input `v` stands for: a string, an object with a `text` string, or an object with a
    /// `content` list of `text` and `image_url` parts.
    pub(crate) fn parse(v: &Value) -> Result<Self, String> {
        match v {
            Value::String(s) => Ok(ScoreInput::Text(s.clone())),
            Value::Object(o) => {
                if let Some(parts) = o.get("content") {
                    let parts = parts
                        .as_array()
                        .filter(|p| !p.is_empty())
                        .ok_or("`content` must be a non-empty list of parts")?;
                    return parts
                        .iter()
                        .map(score_part)
                        .collect::<Result<Vec<_>, _>>()
                        .map(ScoreInput::Parts);
                }
                o.get("text")
                    .and_then(Value::as_str)
                    .map(|t| ScoreInput::Text(t.to_string()))
                    .ok_or_else(|| "an input object needs `content` or `text`".to_string())
            }
            _ => Err("an input is a string or an object with `content`".into()),
        }
    }

    /// The text of an input without images.
    pub(crate) fn text(&self) -> Option<String> {
        match self {
            ScoreInput::Text(t) => Some(t.clone()),
            ScoreInput::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    ScorePart::Text(t) => Some(t.as_str()),
                    ScorePart::Image(_) => None,
                })
                .collect::<Option<Vec<_>>>()
                .map(|t| t.concat()),
        }
    }

    /// Whether the input holds an image.
    pub(crate) fn has_image(&self) -> bool {
        matches!(self, ScoreInput::Parts(parts) if parts.iter().any(|p| matches!(p, ScorePart::Image(_))))
    }

    /// Whether the input holds no text to read.
    pub(crate) fn is_blank(&self) -> bool {
        self.text().is_some_and(|t| t.trim().is_empty())
    }

    /// The input as vLLM's rerank answers a document: `{text}`, or `{multi_modal}` with its
    /// parts.
    pub(crate) fn document(&self) -> Value {
        match self {
            ScoreInput::Text(t) => serde_json::json!({ "text": t }),
            ScoreInput::Parts(parts) => {
                let parts: Vec<Value> = parts
                    .iter()
                    .map(|p| match p {
                        ScorePart::Text(t) => serde_json::json!({"type": "text", "text": t}),
                        ScorePart::Image(url) => {
                            serde_json::json!({"type": "image_url", "image_url": {"url": url}})
                        }
                    })
                    .collect();
                serde_json::json!({ "multi_modal": parts })
            }
        }
    }
}

/// One `content` part of a scored input.
fn score_part(p: &Value) -> Result<ScorePart, String> {
    match p.get("type").and_then(Value::as_str) {
        Some("text") => p
            .get("text")
            .and_then(Value::as_str)
            .map(|t| ScorePart::Text(t.to_string()))
            .ok_or_else(|| "a `text` part needs a `text` string".to_string()),
        Some("image_url") => {
            let url = match p.get("image_url") {
                Some(Value::String(s)) => Some(s.as_str()),
                Some(o) => o.get("url").and_then(Value::as_str),
                None => None,
            };
            url.map(|u| ScorePart::Image(u.to_string()))
                .ok_or_else(|| "an `image_url` part needs an `image_url.url` string".to_string())
        }
        other => Err(format!(
            "content part type {} is not scored; send `text` or `image_url`",
            other.unwrap_or("(none)")
        )),
    }
}

/// The inputs of a score field: one input, or a list of them.
pub(crate) fn score_inputs(v: &Value) -> Result<Vec<ScoreInput>, String> {
    match v {
        Value::Array(a) => a.iter().map(ScoreInput::parse).collect(),
        one => Ok(vec![ScoreInput::parse(one)?]),
    }
}

/// The prompt and the image URLs of `parts`: each image is the placeholder the model's tower
/// splices at, the parts joined with nothing between them, as vLLM joins them.
fn vision_prompt(parts: &[ScorePart]) -> (String, Vec<&str>) {
    let mut prompt = String::new();
    let mut images = Vec::new();
    for p in parts {
        match p {
            ScorePart::Text(t) => prompt.push_str(t),
            ScorePart::Image(url) => {
                prompt.push_str(super::super::chat_prompt::QWEN35_IMAGE_SENTINEL);
                images.push(url.as_str());
            }
        }
    }
    (prompt, images)
}

/// The refusal of an image by a model that reads none, `None` when `images` is false or the
/// model splices images into its text.
pub(crate) async fn refuse_images(engine: &LlmEngine, model: &str, images: bool) -> Option<String> {
    (images && !engine.is_qwen35_vision().await).then(|| {
        format!("model '{model}' reads no images; a page image needs a model with a vision tower")
    })
}

/// The vectors of the image `url`, alone in its prompt.
async fn image_vectors(
    state: &APIServer,
    engine: &LlmEngine,
    url: &str,
    ordinal: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let parts = [ScorePart::Image(url.to_string())];
    parts_vectors(state, engine, &parts, ordinal).await
}

/// The vectors of `parts` with at least one image.
/// `ordinal` counts the input from one, for the messages.
async fn parts_vectors(
    state: &APIServer,
    engine: &LlmEngine,
    parts: &[ScorePart],
    ordinal: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if !engine.is_qwen35_vision().await {
        return Err("this model reads no images; a page image needs a vision tower".into());
    }
    let (prompt, urls) = vision_prompt(parts);
    let mut images = Vec::with_capacity(urls.len());
    for url in urls {
        images.push(super::image_bytes(state, url, ordinal).await?);
    }
    engine
        .generate_vision_token_embeddings(prompt, images)
        .await
}

/// The token vectors of `input`, read as a query when `query`, else as a document.
/// `ordinal` counts the input from one, for the messages.
pub(crate) async fn input_vectors(
    state: &APIServer,
    engine: &LlmEngine,
    input: &ScoreInput,
    query: bool,
    ordinal: usize,
) -> Result<Vec<Vec<f32>>, String> {
    match (input, input.text()) {
        (ScoreInput::Parts(parts), None) => parts_vectors(state, engine, parts, ordinal).await,
        (_, text) => {
            let text = engine
                .multi_vector_text(&text.unwrap_or_default(), query)
                .await;
            engine
                .generate_token_embeddings(&text)
                .await
                .map_err(|e| e.to_string())
        }
    }
}

/// The token vectors of an embeddings item: a text, or an image alone in its prompt.
/// `ordinal` counts the item from one, for the messages.
pub(crate) async fn item_vectors(
    state: &APIServer,
    engine: &LlmEngine,
    item: &EmbedItem,
    ordinal: usize,
) -> Result<Vec<Vec<f32>>, String> {
    match item {
        EmbedItem::Text(text) => engine
            .generate_token_embeddings(text)
            .await
            .map_err(|e| e.to_string()),
        EmbedItem::Image(url) => image_vectors(state, engine, url, ordinal).await,
    }
}

/// The late-interaction score of each of `documents` against `query`, in order.
/// The query's vectors are read once.
pub(crate) async fn late_interaction_scores(
    state: &APIServer,
    engine: &LlmEngine,
    query: &ScoreInput,
    documents: &[ScoreInput],
) -> Result<Vec<f32>, String> {
    let query_vectors = input_vectors(state, engine, query, true, 1)
        .await
        .map_err(|e| format!("query: {e}"))?;
    let mut scores = Vec::with_capacity(documents.len());
    for (i, doc) in documents.iter().enumerate() {
        let doc_vectors = input_vectors(state, engine, doc, false, i + 1)
            .await
            .map_err(|e| format!("document {i}: {e}"))?;
        scores.push(crate::inference::model::embedding::late_interaction(
            &query_vectors,
            &doc_vectors,
        ));
    }
    Ok(scores)
}

/// The items a token-vector request asks for: the conversations of `messages`, or `input` as a
/// string or a list of strings, of `{text}` objects or of `{image}` objects, as Jina takes them.
pub(crate) fn token_items(body: &Value) -> Result<Vec<EmbedItem>, String> {
    if body.get("messages").is_some() {
        return embed_items(body);
    }
    let item = |(i, v): (usize, &Value)| match v {
        Value::String(s) => Ok(EmbedItem::Text(s.clone())),
        Value::Object(o) => {
            if let Some(t) = o.get("text").and_then(Value::as_str) {
                Ok(EmbedItem::Text(t.to_string()))
            } else if let Some(url) = o.get("image").and_then(Value::as_str) {
                Ok(EmbedItem::Image(url.to_string()))
            } else {
                Err(format!("`input[{i}]` has no `text` or `image`"))
            }
        }
        _ => Err(format!(
            "`input[{i}]` is neither a string nor an object with `text` or `image`"
        )),
    };
    match body.get("input") {
        Some(Value::String(s)) => Ok(vec![EmbedItem::Text(s.clone())]),
        Some(Value::Array(a)) if !a.is_empty() => a.iter().enumerate().map(item).collect(),
        Some(Value::Array(_)) => Err("`input` is empty".into()),
        _ => Err("`input` is a string or a list".into()),
    }
}

/// `/v1/embeddings` for a multi-vector model: one vector per token for each item, as vLLM's
/// token embedding response, `{object: "list", data: [{index, object: "embedding",
/// embedding: [[...], ...]}], model, usage}`.
///
/// `encoding_format` is `float` and `dimensions` is not taken, as vLLM serves them.
/// `usage` counts the vectors.
pub(crate) async fn token_embeddings_response(
    state: &APIServer,
    engine: &LlmEngine,
    model_name: &str,
    items: &[EmbedItem],
    body: &Value,
) -> Response {
    let refuse = |msg: String| ApiError::Validation(msg).into_response();
    if body
        .get("encoding_format")
        .and_then(Value::as_str)
        .is_some_and(|f| !f.eq_ignore_ascii_case("float"))
    {
        return refuse(format!(
            "model '{model_name}' gives one vector per token, as `encoding_format` float only"
        ));
    }
    if body.get("dimensions").is_some_and(|d| !d.is_null()) {
        return refuse(format!(
            "model '{model_name}' gives one vector per token and takes no `dimensions`"
        ));
    }
    let images = items.iter().any(|i| matches!(i, EmbedItem::Image(_)));
    if let Some(why) = refuse_images(engine, model_name, images).await {
        return refuse(why);
    }
    let mut data = Vec::with_capacity(items.len());
    let mut total = 0usize;
    for (index, item) in items.iter().enumerate() {
        match item_vectors(state, engine, item, index + 1).await {
            Ok(vectors) => {
                total += vectors.len();
                data.push(serde_json::json!({
                    "index": index,
                    "object": "embedding",
                    "embedding": vectors,
                }));
            }
            Err(e) => {
                return ApiError::Internal(format!("embeddings (idx={index}): {e}")).into_response()
            }
        }
    }
    Json(serde_json::json!({
        "object": "list",
        "data": data,
        "model": model_name,
        "usage": {"prompt_tokens": total, "total_tokens": total},
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_input_is_a_string_a_text_object_or_content_parts() {
        assert_eq!(
            ScoreInput::parse(&json!("a cat")).unwrap(),
            ScoreInput::Text("a cat".into())
        );
        assert_eq!(
            ScoreInput::parse(&json!({"text": "a cat"})).unwrap(),
            ScoreInput::Text("a cat".into())
        );
        let page = json!({"content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "page 1"},
        ]});
        let got = ScoreInput::parse(&page).unwrap();
        assert_eq!(
            got,
            ScoreInput::Parts(vec![
                ScorePart::Image("data:image/png;base64,AAAA".into()),
                ScorePart::Text("page 1".into()),
            ])
        );
        assert_eq!(got.text(), None);
        assert!(ScoreInput::parse(&json!(3)).is_err());
        assert!(ScoreInput::parse(&json!({"content": []})).is_err());
        assert!(ScoreInput::parse(&json!({"content": [{"type": "audio"}]})).is_err());
    }

    /// Text parts alone read as their text joined with nothing between them.
    #[test]
    fn text_parts_read_as_one_text() {
        let parts = json!({"content": [
            {"type": "text", "text": "a "},
            {"type": "text", "text": "cat"},
        ]});
        assert_eq!(
            ScoreInput::parse(&parts).unwrap().text(),
            Some("a cat".into())
        );
        assert!(ScoreInput::Text("  ".into()).is_blank());
    }

    /// An image stands in the prompt as the placeholder the tower splices at.
    #[test]
    fn an_image_is_the_placeholder_of_its_prompt() {
        let parts = [
            ScorePart::Text("page: ".into()),
            ScorePart::Image("u".into()),
        ];
        let (prompt, images) = vision_prompt(&parts);
        assert_eq!(
            prompt,
            format!(
                "page: {}",
                super::super::super::chat_prompt::QWEN35_IMAGE_SENTINEL
            )
        );
        assert_eq!(images, ["u"]);
    }

    /// A ranked document is answered as vLLM's rerank answers it.
    #[test]
    fn a_document_is_answered_as_text_or_multi_modal() {
        assert_eq!(
            ScoreInput::Text("d".into()).document(),
            json!({"text": "d"})
        );
        let page = ScoreInput::Parts(vec![ScorePart::Image("u".into())]);
        assert_eq!(
            page.document(),
            json!({"multi_modal": [{"type": "image_url", "image_url": {"url": "u"}}]})
        );
    }

    #[test]
    fn a_score_field_is_one_input_or_a_list() {
        assert_eq!(score_inputs(&json!("q")).unwrap().len(), 1);
        assert_eq!(score_inputs(&json!(["a", {"text": "b"}])).unwrap().len(), 2);
        assert_eq!(
            score_inputs(&json!({"content": [{"type": "text", "text": "q"}]}))
                .unwrap()
                .len(),
            1
        );
    }

    /// Token-vector inputs take Jina's `{image}` objects and the conversations of `messages`.
    #[test]
    fn token_items_take_texts_images_and_conversations() {
        let got = token_items(&json!({"input": ["a", {"text": "b"}, {"image": "u"}]})).unwrap();
        assert_eq!(
            got,
            [
                EmbedItem::Text("a".into()),
                EmbedItem::Text("b".into()),
                EmbedItem::Image("u".into())
            ]
        );
        let conv = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "u"}}]}]});
        assert_eq!(token_items(&conv).unwrap(), [EmbedItem::Image("u".into())]);
        assert!(token_items(&json!({"input": []})).is_err());
        assert!(token_items(&json!({"input": [{"audio": "x"}]})).is_err());
    }
}
