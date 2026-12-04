//! The decision route: typed questions about a block of state, each answered with one
//! probability per option from the model's own distribution.
//! The state is read once for all the questions of a request.

use super::{APIServer, ApiError};
use crate::inference::engine::llm_engine::{DecisionKind, DecisionOutcome, DecisionQuestion};
use axum::extract::{Json, State};
use axum::response::{IntoResponse, Response};

/// The state of a request: a string as given, other JSON as indented text.
fn state_of(body: &serde_json::Value) -> Result<String, String> {
    match body.get("state") {
        None | Some(serde_json::Value::Null) => Err("`state` is missing".into()),
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(v) => serde_json::to_string_pretty(v).map_err(|e| e.to_string()),
    }
}

/// The questions of a request, with the name each answer carries back.
fn questions_of(body: &serde_json::Value) -> Result<Vec<(String, DecisionQuestion)>, String> {
    let list = body
        .get("questions")
        .and_then(serde_json::Value::as_array)
        .filter(|l| !l.is_empty())
        .ok_or("`questions` must be a list of at least 1 question")?;
    let mut out = Vec::with_capacity(list.len());
    for (i, q) in list.iter().enumerate() {
        let kind = q
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let kind = DecisionKind::of_name(kind).ok_or_else(|| {
            format!("question {i}: `type` is `choice`, `score` or `yes_no`, not {kind:?}")
        })?;
        let text = q
            .get("question")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string();
        let options = match q.get("options") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .map(|o| o.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("question {i}: `options` must be strings"))?,
            Some(_) => return Err(format!("question {i}: `options` must be a list")),
        };
        let name = q
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| i.to_string(), str::to_string);
        let question =
            DecisionQuestion::new(kind, text, options).map_err(|e| format!("question {i}: {e}"))?;
        out.push((name, question));
    }
    Ok(out)
}

/// The body of the answer to `questions`.
fn answer_body(
    model: &str,
    questions: &[(String, DecisionQuestion)],
    outcome: &DecisionOutcome,
) -> serde_json::Value {
    let answers: Vec<serde_json::Value> = questions
        .iter()
        .zip(&outcome.answers)
        .map(|((name, q), a)| {
            let best = a.probabilities.iter().enumerate().fold(0, |b, (i, p)| {
                if *p > a.probabilities[b] {
                    i
                } else {
                    b
                }
            });
            let options: Vec<serde_json::Value> = q
                .options
                .iter()
                .zip(a.probabilities.iter().zip(&a.logprobs))
                .map(|(o, (p, l))| serde_json::json!({"option": o, "probability": p, "logprob": l}))
                .collect();
            let mut answer = serde_json::json!({
                "name": name,
                "type": q.kind.name(),
                "answer": q.options[best],
                "options": options,
            });
            if q.kind == DecisionKind::Score {
                // The expected level, the lowest one counted 0.
                let expected: f64 = a
                    .probabilities
                    .iter()
                    .enumerate()
                    .map(|(i, p)| i as f64 * p)
                    .sum();
                answer["expected_level"] = serde_json::json!(expected);
            }
            answer
        })
        .collect();
    serde_json::json!({
        "model": model,
        "answers": answers,
        "usage": {
            "prompt_tokens": outcome.rows_read,
            "shared_tokens": outcome.shared_tokens,
        },
    })
}

/// `POST /api/decide`: `{model, state, questions}` answered with one probability per option of
/// each question.
pub(crate) async fn decide(
    State(state): State<APIServer>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let state_text = match state_of(&body) {
        Ok(s) => s,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    let questions = match questions_of(&body) {
        Ok(q) => q,
        Err(why) => return ApiError::Validation(why).into_response(),
    };
    let (model_name, engine) = match super::openai::pooling::serving_engine(&state, &body).await {
        Ok(found) => found,
        Err(refused) => return refused,
    };
    let asked: Vec<DecisionQuestion> = questions.iter().map(|(_, q)| q.clone()).collect();
    match engine.decide(state_text, asked).await {
        Ok(outcome) => Json(answer_body(&model_name, &questions, &outcome)).into_response(),
        Err(e) => ApiError::Internal(format!("decide: {e}")).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::request_figures_tests::{body_text, server_with_tiny_model, MODEL};
    use super::*;
    use serde_json::json;

    async fn asked(state: &APIServer, body: serde_json::Value) -> (u16, serde_json::Value) {
        let response = decide(State(state.clone()), Json(body)).await;
        let status = response.status().as_u16();
        let text = body_text(response).await;
        (status, serde_json::from_str(&text).unwrap_or_default())
    }

    /// Each answer lists its options in the request's order with probabilities that sum to 1.
    /// Its `answer` is the most probable option, and a score also gives its expected level.
    #[tokio::test]
    async fn every_answer_sums_to_one_and_names_its_best_option() {
        let (state, dir, _) = server_with_tiny_model().await;
        let (status, body) = asked(
            &state,
            json!({
                "model": MODEL,
                "state": "t40 t41 t42 t43",
                "questions": [
                    {"name": "team", "type": "choice", "question": "t50", "options": ["t60", "t61", "t62"]},
                    {"type": "score", "question": "t51", "options": ["t70", "t71", "t72"]},
                    {"type": "yes_no", "question": "t52"},
                ],
            }),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let answers = body["answers"].as_array().unwrap();
        assert_eq!(answers.len(), 3);
        assert_eq!(answers[0]["name"], "team");
        assert_eq!(answers[1]["name"], "1");
        assert_eq!(answers[2]["type"], "yes_no");
        for a in answers {
            let options = a["options"].as_array().unwrap();
            let probs: Vec<f64> = options
                .iter()
                .map(|o| o["probability"].as_f64().unwrap())
                .collect();
            assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{a}");
            let best = probs
                .iter()
                .enumerate()
                .fold(0, |b, (i, p)| if *p > probs[b] { i } else { b });
            assert_eq!(a["answer"], options[best]["option"], "{a}");
        }
        assert_eq!(answers[2]["options"][0]["option"], "yes");
        assert!(answers[1]["expected_level"].as_f64().is_some());
        assert!(answers[0].get("expected_level").is_none());
        let usage = &body["usage"];
        assert!(usage["shared_tokens"].as_u64().unwrap() > 0, "{body}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A request without a state, without questions, or with a malformed question answers 400.
    #[tokio::test]
    async fn a_malformed_request_answers_400() {
        let (state, dir, _) = server_with_tiny_model().await;
        let choice = json!({"type": "choice", "question": "q", "options": ["a", "b"]});
        for body in [
            json!({"model": MODEL, "questions": [choice]}),
            json!({"model": MODEL, "state": "s", "questions": []}),
            json!({"model": MODEL, "state": "s", "questions": [{"type": "maybe"}]}),
            json!({"model": MODEL, "state": "s", "questions": [{"type": "choice", "options": ["a"]}]}),
            json!({"model": MODEL, "state": "s", "questions": [{"type": "yes_no", "options": ["a", "b"]}]}),
        ] {
            let (status, answer) = asked(&state, body.clone()).await;
            assert_eq!(status, 400, "{body} answered {answer}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
