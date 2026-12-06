/// EVERY image checkpoint advertises `txt2img`, and none advertises chat: a family that
/// described itself as a chat model would never appear in an image picker.
#[cfg(feature = "image")]
#[test]
fn every_image_family_advertises_that_it_generates_images() {
    let store = crate::api::handlers::media::tests::image_store("caps");
    for id in [
        "flux-schnell",
        "fluxdev",
        "editor",
        "Tongyi-MAI/Z-Image-Turbo",
        "zimage-tune",
        "qwen-tune",
        "flux.2-klein-4b",
        "boogu-image-turbo",
        "sdxl-a",
    ] {
        let facts = crate::api::handlers::media_facts(&store.dir, id);
        let caps = super::models::capabilities_of(facts.as_ref(), None);
        assert!(
            caps.iter().any(|c| c == "txt2img"),
            "{id} ({facts:?}) does not advertise txt2img; it advertises {caps:?}"
        );
        assert!(
            !caps.iter().any(|c| c == "completion"),
            "{id} is an image model but advertises chat: {caps:?}"
        );
    }
    let caps = |id: &str| {
        super::models::capabilities_of(
            crate::api::handlers::media_facts(&store.dir, id).as_ref(),
            None,
        )
    };
    assert!(caps("editor").iter().any(|c| c == "edit"));
    assert!(!caps("fluxdev").iter().any(|c| c == "edit"));
}

use super::*;

#[test]
fn parse_modelfile_from_basic() {
    assert_eq!(
        parse_modelfile_from("FROM llama3:latest"),
        Some("llama3:latest")
    );
    // Lowercase directive accepted.
    assert_eq!(
        parse_modelfile_from("from llama3:latest"),
        Some("llama3:latest")
    );
    // Mixed case + leading whitespace.
    assert_eq!(
        parse_modelfile_from("  From  llama3:latest  "),
        Some("llama3:latest")
    );
    // First FROM line wins; subsequent ones are ignored.
    let mf = "# comment\nFROM mistral:7b\nPARAMETER temperature 0.7\nFROM ignored:tag";
    assert_eq!(parse_modelfile_from(mf), Some("mistral:7b"));
    // CRLF line endings.
    assert_eq!(
        parse_modelfile_from("PARAMETER x 1\r\nFROM gemma:2b\r\n"),
        Some("gemma:2b")
    );
}

#[test]
fn parse_modelfile_from_returns_none() {
    assert_eq!(parse_modelfile_from(""), None);
    assert_eq!(parse_modelfile_from("PARAMETER temperature 0.7"), None);
    // "FROM" without a trailing space is not the directive.
    assert_eq!(parse_modelfile_from("FROMM mistral"), None);
    // Bare "FROM " (trailing whitespace only) - trim() strips the space,
    // so the line no longer matches the "FROM " starts_with check and
    // we never enter the slice path.
    assert_eq!(parse_modelfile_from("FROM "), None);
    assert_eq!(parse_modelfile_from("FROM   "), None);
    // Tab-separated "FROM\tname" is not accepted (spec is space-separated).
    assert_eq!(parse_modelfile_from("FROM\tllama3"), None);
}

#[test]
fn parse_modelfile_from_traversal_passes_back_to_validator() {
    // Parser itself doesn't filter - it surfaces whatever the modelfile
    // contains. validate_model_id is the gate. Confirm the path-traversal
    // string round-trips so the handler's validate_model_id call has
    // something to reject.
    let mf = "FROM ../../../etc/passwd";
    assert_eq!(parse_modelfile_from(mf), Some("../../../etc/passwd"));
    assert!(validate_model_id("../../../etc/passwd").is_err());
}

#[test]
fn normalize_blob_digest_canonicalizes_to_dash_lowerhex() {
    let hex_lc = "a".repeat(64);
    let hex_uc = "A".repeat(64);
    // sha256-lowerhex is the canonical form: identity.
    assert_eq!(
        normalize_blob_digest(&format!("sha256-{hex_lc}")),
        format!("sha256-{hex_lc}")
    );
    // Legacy colon form gets rewritten to the dash form.
    assert_eq!(
        normalize_blob_digest(&format!("sha256:{hex_lc}")),
        format!("sha256-{hex_lc}")
    );
    // Uppercase hex gets lowercased so downstream filesystem lookups
    // hit the same name regardless of how the client cased it.
    assert_eq!(
        normalize_blob_digest(&format!("sha256-{hex_uc}")),
        format!("sha256-{hex_lc}")
    );
    assert_eq!(
        normalize_blob_digest(&format!("sha256:{hex_uc}")),
        format!("sha256-{hex_lc}")
    );
}

#[test]
fn validate_blob_digest_accepts_known_forms() {
    let hex = "a".repeat(64);
    assert!(validate_blob_digest(&format!("sha256-{hex}")).is_ok());
    assert!(validate_blob_digest(&format!("sha256:{hex}")).is_ok());
}

#[test]
fn validate_blob_digest_rejects_traversal_and_bad_hex() {
    assert!(validate_blob_digest("").is_err());
    assert!(validate_blob_digest("../etc").is_err());
    assert!(validate_blob_digest("sha256-").is_err()); // empty hex
    assert!(validate_blob_digest("sha256-short").is_err());
    assert!(validate_blob_digest(&format!("md5-{}", "a".repeat(64))).is_err());
    // Hex with non-hex char.
    let bad_hex = format!("g{}", "a".repeat(63));
    assert!(validate_blob_digest(&format!("sha256-{bad_hex}")).is_err());
}

#[test]
fn estimate_parameter_size_known_sizes() {
    // 4.3 GB GGUF (typical llama-7B Q4_K) -> ~7.2B.
    assert_eq!(estimate_parameter_size(4_300_000_000, "gguf"), "7.2B");
    // 13 GB safetensors at F16 -> ~6.5B.
    assert_eq!(
        estimate_parameter_size(13_000_000_000, "safetensors"),
        "6.5B"
    );
    // Empty / unknown.
    assert_eq!(estimate_parameter_size(0, "gguf"), "unknown");
    // Small under-1B model uses M suffix.
    assert_eq!(estimate_parameter_size(500_000_000, "gguf"), "833M");
}

/// The family and capabilities a media repository reports come from its files.
#[test]
fn a_media_repository_reports_what_its_files_declare() {
    use crate::inference::media_facts::fixture::{json, Scratch};
    let s = Scratch::new("listed-families");
    let repo = |id: &str, config: serde_json::Value| {
        let dir =
            s.0.join("hub")
                .join(format!("models--{}", id.replace('/', "--")));
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        std::fs::write(dir.join("refs/main"), "r").unwrap();
        json(&dir.join("snapshots/r/config.json"), config);
    };
    repo(
        "Owner/asr-model",
        serde_json::json!({"model_type": "whisper"}),
    );
    repo(
        "Owner/asr-ct2",
        serde_json::json!({"alignment_heads": [], "lang_ids": []}),
    );
    repo(
        "Owner/speech",
        serde_json::json!({"model_type": "parler_tts"}),
    );
    repo("Owner/cloner", serde_json::json!({"model": "xtts"}));
    repo("Owner/encoder", serde_json::json!({"model_type": "clip"}));
    repo(
        "Owner/video",
        serde_json::json!({"_class_name": "WanModel"}),
    );
    repo(
        "Owner/text",
        serde_json::json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
    );
    let hf = s.0.to_str().unwrap();
    let listed = |id: &str| {
        let facts = crate::api::handlers::media_facts(hf, id);
        (
            reported_family(facts.as_ref(), None, || None),
            super::models::capabilities_of(facts.as_ref(), None),
        )
    };
    assert_eq!(
        listed("Owner/asr-model"),
        ("whisper".into(), vec!["asr".to_string()])
    );
    // A conversion this build loads no engine for is what it is, and can do nothing here.
    assert_eq!(listed("asr-ct2"), ("whisper".into(), Vec::<String>::new()));
    assert_eq!(
        listed("Owner/speech"),
        ("tts".into(), vec!["tts".to_string()])
    );
    assert_eq!(listed("cloner"), ("tts".into(), Vec::<String>::new()));
    assert_eq!(
        listed("Owner/video"),
        ("video".into(), vec!["video".to_string()])
    );
    // A pipeline component is no model a client can ask for anything, and no chat model.
    assert_eq!(
        listed("Owner/encoder"),
        (String::new(), Vec::<String>::new())
    );
    // A text repository is no media model: its family and capabilities come from its
    // declared architecture, read by the text path.
    assert_eq!(crate::api::handlers::media_facts(hf, "Owner/text"), None);
    assert_eq!(crate::api::handlers::media_facts(hf, "swan-lake-7b"), None);
}

/// A text model's family is what its files declare; its name decides nothing.
#[test]
fn a_text_model_has_no_family_by_name() {
    let empty = crate::test_dir("loken-no-models");
    for id in [
        "gemma4:26b",
        "qwen3-coder:latest",
        "mixtral-8x7b",
        "stablelm-3b",
        "x",
    ] {
        let facts = crate::api::handlers::media_facts(empty.to_str().unwrap(), id);
        assert_eq!(facts, None, "{id}");
        assert_eq!(reported_family(facts.as_ref(), None, || None), "", "{id}");
    }
    assert_eq!(
        reported_family(None, Some("gemma4".into()), || None),
        "gemma4"
    );
    assert_eq!(
        reported_family(None, None, || Some("qwen3".into())),
        "qwen3"
    );
    let dir = crate::test_dir("loken-family");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "olmo2"}"#).unwrap();
    assert_eq!(file_architecture(&dir).as_deref(), Some("olmo2"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn http_status_for_load_error_maps_not_found_keywords() {
    use axum::http::StatusCode;
    assert_eq!(
        http_status_for_load_error("HTTP 404 returned"),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        http_status_for_load_error("model not found"),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        http_status_for_load_error("No such file or directory"),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        http_status_for_load_error("missing config.json"),
        StatusCode::NOT_FOUND
    );
    // Anything else -> 500 so retryable infra issues don't get masked
    // as client errors.
    assert_eq!(
        http_status_for_load_error("CUDA OOM"),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_eq!(
        http_status_for_load_error(""),
        StatusCode::INTERNAL_SERVER_ERROR
    );
}

// -- extract_generation_options --
//
// Maps Ollama's `options` JSON to GenerationParams. Every Ollama
// sampling-knob name -> struct-field mapping is documented; a
// silent rename or type-cast bug would mean callers send e.g.
// `temperature: 0.3` and the server ignores it. Pin the full
// table so a future refactor can't drop a field.

#[test]
fn extract_generation_options_returns_defaults_for_none() {
    let p = extract_generation_options(None);
    // All optional fields are None; stop_sequences is empty Vec.
    assert!(p.max_tokens.is_none());
    assert!(p.temperature.is_none());
    assert!(p.top_p.is_none());
    assert!(p.top_k.is_none());
    assert!(p.seed.is_none());
    assert!(p.stop_sequences.is_empty());
    assert!(p.repeat_penalty.is_none());
    assert!(p.repeat_last_n.is_none());
    assert!(p.context_length.is_none());
    assert!(p.session_id.is_none());
    assert!(p.grammar.is_none());
}

#[test]
fn extract_generation_options_returns_defaults_for_empty_object() {
    let empty = serde_json::json!({});
    let p = extract_generation_options(Some(&empty));
    assert!(p.max_tokens.is_none());
    assert!(p.temperature.is_none());
    assert!(p.session_id.is_none());
}

#[test]
fn extract_generation_options_maps_every_documented_ollama_knob() {
    // Pin the full Ollama -> GenerationParams table. The field
    // names on the JSON side are the wire contract - `num_predict`
    // (not `max_tokens`), `num_ctx` (not `context_length`) - and
    // can't drift without breaking SDK clients.
    let opts = serde_json::json!({
        "num_predict": 256,
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": 40,
        "seed": 42_u64,
        "stop": ["</s>", "Human:"],
        "early_exit_threshold": 0.95,
        "repeat_penalty": 1.15,
        "repeat_last_n": 128,
        "num_ctx": 8192,
        "session_id": "abc-123",
        "grammar": "json_object"
    });
    let p = extract_generation_options(Some(&opts));
    assert_eq!(p.max_tokens, Some(256));
    assert_eq!(p.temperature, Some(0.3));
    assert_eq!(p.top_p, Some(0.9));
    assert_eq!(p.top_k, Some(40));
    assert_eq!(p.seed, Some(42));
    assert_eq!(p.stop_sequences, vec!["</s>", "Human:"]);
    assert_eq!(p.early_exit_threshold, Some(0.95));
    assert_eq!(p.repeat_penalty, Some(1.15));
    assert_eq!(p.repeat_last_n, Some(128));
    assert_eq!(p.context_length, Some(8192));
    assert_eq!(p.session_id.as_deref(), Some("abc-123"));
    assert_eq!(p.grammar.as_deref(), Some("json_object"));
}

#[test]
fn extract_generation_options_ignores_wrong_type_silently() {
    // Wrong-type values fall through to None - matches Ollama's
    // lenient behaviour. Pin so a refactor doesn't start
    // 400-ing on a typoed-type that previously worked.
    let opts = serde_json::json!({
        "temperature": "not-a-number",  // wrong: string
        "top_p": [0.9],                 // wrong: array
        "seed": -5,                     // wrong: signed (u64 only)
        "stop": "single",               // wrong: string (need array)
    });
    let p = extract_generation_options(Some(&opts));
    assert!(p.temperature.is_none());
    assert!(p.top_p.is_none());
    assert!(p.seed.is_none(), "negative int can't fit u64");
    assert!(
        p.stop_sequences.is_empty(),
        "non-array stop falls back to empty"
    );
}

#[test]
fn extract_generation_options_stop_filters_non_string_entries() {
    // `stop` is a mixed-type array - filter to strings only,
    // dropping garbage entries silently (Ollama-compatible).
    let opts = serde_json::json!({
        "stop": ["A", 42, "B", null, "C"]
    });
    let p = extract_generation_options(Some(&opts));
    assert_eq!(p.stop_sequences, vec!["A", "B", "C"]);
}

#[test]
fn estimate_parameter_size_scales_with_format() {
    // GGUF: ~0.6 bytes/param. 4 GB / 0.6 ≈ 6.67B params -> "6.7B".
    assert_eq!(
        estimate_parameter_size(4 * 1024 * 1024 * 1024, "gguf"),
        "7.2B", // 4 GiB / 0.6 = 7.158B
    );
    // safetensors F16: 2 bytes/param. 14 GB / 2 = 7B -> "7.5B".
    // 14 GiB = 14 * 2^30 ≈ 1.503e10 / 2 ≈ 7.516e9
    assert_eq!(
        estimate_parameter_size(14 * 1024 * 1024 * 1024, "safetensors"),
        "7.5B",
    );
    // Small model - under 1B uses 'M' suffix.
    assert_eq!(estimate_parameter_size(600_000_000, "safetensors"), "300M");
    // 0 bytes -> 'unknown' rather than '0M' (prevents misleading
    // "this is a 0-param model" output on /api/show for partial loads).
    assert_eq!(estimate_parameter_size(0, "gguf"), "unknown");
    assert_eq!(estimate_parameter_size(0, "safetensors"), "unknown");
}

#[test]
fn validate_ollama_options_accepts_in_range_and_omitted_fields() {
    // None options -> always Ok.
    assert!(validate_ollama_options(None).is_ok());
    // Empty object -> no keys to validate.
    let empty = serde_json::json!({});
    assert!(validate_ollama_options(Some(&empty)).is_ok());
    // All knobs at sane values.
    let ok = serde_json::json!({
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "num_predict": 256,
        "num_ctx": 8192,
        "top_k": 40,
        "repeat_last_n": 64,
        "stop": ["\n\n", "<end>"],
        "session_id": "abc-123",
    });
    assert!(validate_ollama_options(Some(&ok)).is_ok());
    // num_predict = -1 (until EOS) is the documented sentinel.
    let neg_one = serde_json::json!({"num_predict": -1});
    assert!(validate_ollama_options(Some(&neg_one)).is_ok());
}

#[test]
fn validate_ollama_options_rejects_each_out_of_range_knob() {
    let bad = |obj: serde_json::Value, key: &str| {
        let err =
            validate_ollama_options(Some(&obj)).expect_err(&format!("expected {key} rejection"));
        match err {
            ApiError::Validation(msg) => assert!(
                msg.contains(key),
                "validation message for {key} should mention the field; got: {msg}"
            ),
            other => panic!("expected Validation, got {other:?}"),
        }
    };
    // Temperature: out of [0, 2]. (NaN can't appear here because
    // serde_json's `Value::from(f64::NAN)` already collapses to Null,
    // which short-circuits the field's `as_f64()` to None - so the
    // validator's `!t.is_finite()` guard is belt-and-suspenders only
    // and not exercisable through this JSON-shaped entry point.)
    bad(serde_json::json!({"temperature": 3.0}), "temperature");
    bad(serde_json::json!({"temperature": -0.1}), "temperature");
    // top_p: out of [0, 1].
    bad(serde_json::json!({"top_p": 1.5}), "top_p");
    // repeat_penalty: negative.
    bad(
        serde_json::json!({"repeat_penalty": -0.5}),
        "repeat_penalty",
    );
    // num_predict: < -1 or above the completion cap.
    let past_cap = crate::api::handlers::sampling::MAX_TOKENS_CAP + 1;
    bad(serde_json::json!({"num_predict": -2}), "num_predict");
    bad(serde_json::json!({"num_predict": past_cap}), "num_predict");
    // num_ctx: < 1 or above 1M.
    bad(serde_json::json!({"num_ctx": 0}), "num_ctx");
    bad(serde_json::json!({"num_ctx": 2_000_000}), "num_ctx");
    // top_k: negative or above 1M.
    bad(serde_json::json!({"top_k": -1}), "top_k");
    bad(serde_json::json!({"top_k": 2_000_000}), "top_k");
    // repeat_last_n: same shape.
    bad(serde_json::json!({"repeat_last_n": -1}), "repeat_last_n");
    bad(
        serde_json::json!({"repeat_last_n": past_cap}),
        "repeat_last_n",
    );
    // stop: too many entries.
    bad(
        serde_json::json!({"stop": ["a", "b", "c", "d", "e"]}),
        "stop",
    );
    // stop[0]: entry too long.
    bad(serde_json::json!({"stop": ["x".repeat(300)]}), "stop[0]");
    // session_id: too long.
    bad(
        serde_json::json!({"session_id": "x".repeat(300)}),
        "session_id",
    );
}

/// `keep_alive:0` answers 200 whatever happens, so `done_reason` IS the report.
/// It used to say "unload" unconditionally: a model no engine was holding - every
/// TTS model, before the walk knew that engine - was reported as freed VRAM, and a
/// caller emptying a card for a render had no way to learn otherwise.
#[tokio::test]
async fn keep_alive_zero_does_not_claim_an_unload_it_did_not_do() {
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let mut request =
        OllamaGenerateRequest::new("parler-tts/parler-tts-mini-v1".to_string(), String::new());
    request.keep_alive = Some("0".to_string());
    // No forwarding header: this exercises the local path, which is what an unload is -
    // an instruction addressed to THIS node.
    let resp = ollama_generate(
        axum::extract::State(state),
        axum::http::HeaderMap::new(),
        OllamaJson(request),
    )
    .await
    .expect("an unload of a model that is not loaded is not an error");
    let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["done"], true);
    assert_eq!(
        json["done_reason"], "not_loaded",
        "nothing was resident, so nothing was freed: {json}"
    );
}

/// A request with nothing to generate unloads its model on a keep-alive of 0.
/// It loads the model on any other keep-alive, a negative one included.
#[test]
fn an_empty_request_unloads_on_zero_and_loads_otherwise() {
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let action =
        |keep_alive: &str| EmptyRequest::of(state.get_effective_keep_alive(Some(keep_alive)));
    for unload in ["0", "0s", "0m"] {
        assert_eq!(action(unload), EmptyRequest::Unload, "keep_alive {unload}");
    }
    for load in ["-1", "-5m", "-2h", "-10s", "5m", "30s", "10"] {
        assert_eq!(action(load), EmptyRequest::Load, "keep_alive {load}");
    }
}

/// An empty prompt with a negative keep-alive takes the load path of `/api/generate`.
/// It answers in the shape of a load, as a positive keep-alive does.
/// The model is missing here, so the load reports its failure in that answer.
#[tokio::test]
async fn an_empty_prompt_kept_forever_is_a_load() {
    for keep_alive in ["-1", "5m"] {
        let state = APIServer::new(
            "/nonexistent-ollama-models".to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        let mut request = OllamaGenerateRequest::new("no-such-model".to_string(), String::new());
        request.keep_alive = Some(keep_alive.to_string());
        let resp = ollama_generate(
            axum::extract::State(state),
            axum::http::HeaderMap::new(),
            OllamaJson(request),
        )
        .await
        .unwrap_or_else(|e| panic!("keep_alive {keep_alive}: a load answers, got {e:?}"));
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["done"], true, "keep_alive {keep_alive}: {json}");
        assert_eq!(
            json["done_reason"], "error",
            "keep_alive {keep_alive}: the load of a missing model reports its failure: {json}"
        );
    }
}

/// A chat request with no messages and a negative keep-alive takes the load path of
/// `/api/chat`, as a positive keep-alive does.
#[tokio::test]
async fn an_empty_chat_kept_forever_is_a_load() {
    for keep_alive in ["-1", "5m"] {
        let state = APIServer::new(
            "/nonexistent-ollama-models".to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        let mut request = OllamaChatRequest::new("no-such-model".to_string(), Vec::new());
        request.keep_alive = Some(keep_alive.to_string());
        let error = ollama_chat(
            axum::extract::State(state),
            axum::http::HeaderMap::new(),
            OllamaJson(request),
        )
        .await
        .err()
        .map(|e| format!("{e:?}"))
        .unwrap_or_default();
        assert!(
            error.contains("load no-such-model"),
            "keep_alive {keep_alive}: the load of a missing model reports its failure: {error}"
        );
    }
}

/// A store holding one package.
/// Its manifest names a model blob and, when `template` is given, a template layer.
fn store_with_package(name: &str, template: Option<&str>) -> std::path::PathBuf {
    let root = crate::test_dir(&format!("loken-package-{name}-{}", template.is_some()));
    let manifest_dir = root.join("manifests/registry.ollama.ai/library").join(name);
    let blobs = root.join("blobs");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("sha256-aaaa"), b"not a gguf").unwrap();
    let mut layers = vec![serde_json::json!({
        "mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaaa", "size": 10
    })];
    if let Some(t) = template {
        std::fs::write(blobs.join("sha256-bbbb"), t).unwrap();
        layers.push(serde_json::json!({
            "mediaType": "application/vnd.ollama.image.template", "digest": "sha256:bbbb", "size": 1
        }));
    }
    std::fs::write(
        manifest_dir.join("latest"),
        serde_json::json!({"schemaVersion": 2, "layers": layers}).to_string(),
    )
    .unwrap();
    root
}

/// A package with no template layer is sent the prompt as given.
/// The system text and a blank line come first when there is a system text.
/// A package with a template layer is still rendered in its template.
/// A request template and `raw` are still honoured.
#[tokio::test]
async fn generate_sends_a_prompt_as_given_to_a_package_without_a_template() {
    let bare = store_with_package("bare", None);
    let state = APIServer::new(
        bare.to_string_lossy().to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let request =
        OllamaGenerateRequest::new("bare".to_string(), "Moby Dick, chapter one".to_string());
    assert_eq!(
        generate_prompt(&state, "bare", None, &request).await,
        "Moby Dick, chapter one"
    );
    let mut with_system = request.clone();
    with_system.system = Some("You are Ishmael.".to_string());
    assert_eq!(
        generate_prompt(&state, "bare", None, &with_system).await,
        "You are Ishmael.\n\nMoby Dick, chapter one"
    );
    let packaged = store_with_package("packaged", Some("{{ .Prompt }} [END]"));
    let state = APIServer::new(
        packaged.to_string_lossy().to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    assert!(
        !state.chat_format_for("packaged").await.bare_package,
        "a package with a template layer is not bare"
    );
    let _ = std::fs::remove_dir_all(&bare);
    let _ = std::fs::remove_dir_all(&packaged);
}

/// A preload of a model that cannot be loaded is answered with an error.
#[tokio::test]
async fn a_failed_preload_is_an_error_not_a_load() {
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let mut request = OllamaChatRequest::new("no-such-model".to_string(), Vec::new());
    request.keep_alive = Some("5m".to_string());
    let result = ollama_chat(
        axum::extract::State(state),
        axum::http::HeaderMap::new(),
        OllamaJson(request),
    )
    .await;
    assert!(
        result.is_err(),
        "a model that is not there cannot answer a load"
    );
}

/// A turn with no text is accepted when it carries media or is a tool result.
/// It is refused when it carries nothing.
#[tokio::test]
async fn a_turn_with_no_text_needs_media_or_a_tool_result() {
    let ask = |message: Message| async move {
        let state = APIServer::new(
            "/nonexistent-ollama-models".to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        let request = OllamaChatRequest::new("no-such-model".to_string(), vec![message]);
        ollama_chat(
            axum::extract::State(state),
            axum::http::HeaderMap::new(),
            OllamaJson(request),
        )
        .await
        .err()
        .map(|e| format!("{e:?}"))
        .unwrap_or_default()
    };
    let refused = "content must not be empty";
    assert!(ask(Message::new("user".to_string(), String::new()))
        .await
        .contains(refused));
    let mut with_image = Message::new("user".to_string(), String::new());
    with_image.images = Some(vec!["AAAA".to_string()]);
    assert!(!ask(with_image).await.contains(refused));
    assert!(!ask(Message::new("tool".to_string(), String::new()))
        .await
        .contains(refused));
}

#[test]
fn classify_pull_error_routes_404_keywords_to_notfound() {
    // 404 in the body of an upstream response.
    match classify_pull_error("foo", "HTTP 404 Not Found") {
        ApiError::NotFound(m) => assert!(m.contains("'foo'") && m.contains("not found")),
        other => panic!("expected NotFound, got {other:?}"),
    }
    // 'not found' substring without a numeric code.
    match classify_pull_error("bar", "manifest not found at registry") {
        ApiError::NotFound(_) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
    // Local fs error from a private registry fall-through.
    match classify_pull_error("baz", "No such file or directory") {
        ApiError::NotFound(_) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
    // Anything else -> Internal so retryable network/disk errors
    // surface as 500 rather than misleading 404s.
    match classify_pull_error("qux", "connection reset by peer") {
        ApiError::Internal(m) => assert!(m.contains("Failed to pull")),
        other => panic!("expected Internal, got {other:?}"),
    }
}

/// A model still loading is listed with the count its load last reported, and a loaded
/// model's entry carries no `loading` field.
#[test]
fn ps_lists_a_loading_model_with_its_count() {
    let entry = loading_ps_entry(
        "m:1",
        "sha256:abc",
        LoadProgress {
            phase: "load-model".to_string(),
            done: 4,
            total: 10,
        },
    );
    let json = serde_json::to_value(&entry).unwrap();
    assert_eq!(json["name"], "m:1");
    assert_eq!(json["digest"], "abc");
    assert_eq!(
        json["loading"],
        serde_json::json!({ "phase": "load-model", "done": 4, "total": 10 })
    );
    let mut loaded = entry;
    loaded.loading = None;
    let json = serde_json::to_value(&loaded).unwrap();
    assert!(json.get("loading").is_none());
}

/// A listed model carries the formats its projections run in under `details.running_format`,
/// and a model that does not say leaves the field out.
#[test]
fn ps_carries_the_format_a_model_runs_in() {
    let mut entry = loading_ps_entry(
        "m:1",
        "sha256:abc",
        LoadProgress {
            phase: "load-model".to_string(),
            done: 0,
            total: 1,
        },
    );
    let json = serde_json::to_value(&entry).unwrap();
    assert!(json["details"].get("running_format").is_none());
    entry.details.running_format = Some("bf16".to_string());
    let json = serde_json::to_value(&entry).unwrap();
    assert_eq!(json["details"]["running_format"], "bf16");
}

/// The vision placeholder goes once in front of the prompt of a request whose images the model
/// splices over it.
/// A prompt that already places it, and a model that splices none, keep the prompt as given.
#[test]
fn the_generate_prompt_places_the_image_in_front() {
    let s = crate::api::handlers::chat_prompt::QWEN35_IMAGE_SENTINEL;
    assert_eq!(generate_user_text("describe", true), format!("{s}describe"));
    let placed = format!("look {s} here");
    assert_eq!(generate_user_text(&placed, true), placed);
    assert_eq!(generate_user_text("describe", false), "describe");
}

/// `/api/create` refuses a name whose tag is an absolute path, and writes nothing there.
/// The refusal holds for a model built from blobs and for a system prompt alone.
#[tokio::test]
async fn create_refuses_a_tag_that_leaves_the_store() {
    let dir = crate::test_dir("loken_create_outside");
    let store = dir.join("models");
    std::fs::create_dir_all(store.join("blobs")).unwrap();
    let hex = "a".repeat(64);
    std::fs::write(store.join("blobs").join(format!("sha256-{hex}")), b"gguf").unwrap();
    let outside = dir.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let target = outside.join("out");
    let requests = [
        serde_json::json!({
            "model": format!("x:{}", target.display()),
            "files": {"model.gguf": format!("sha256:{hex}")},
        }),
        serde_json::json!({"model": format!("x:{}", outside.display()), "system": "hi"}),
        serde_json::json!({"model": "x:../../out", "system": "hi"}),
        serde_json::json!({"model": "x:/a/b", "from": "y:/c/d"}),
    ];
    for body in requests {
        let state = APIServer::new(
            store.to_string_lossy().to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        let request: OllamaCreateRequest = serde_json::from_value(body.clone()).unwrap();
        let resp = ollama_create_model(axum::extract::State(state), OllamaJson(request)).await;
        assert!(
            matches!(resp, Err(ApiError::Validation(_))),
            "{body} was not refused as invalid"
        );
    }
    assert!(!target.exists());
    assert!(!outside.join("loken_config.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A tag never holds a separator, and a `:` stands only before the tag.
#[test]
fn validate_model_id_refuses_a_tag_shaped_like_a_path() {
    for id in [
        "x:/etc/passwd",
        "x:/var",
        "x:a/b",
        "C:/models/x",
        "a:b/c",
        "x:",
        ":latest",
        "a//b",
        "a/",
        "a/.b",
        "x:.hidden",
    ] {
        assert!(validate_model_id(id).is_err(), "{id} passed");
    }
    for id in [
        "hf.co/org/repo:Q4_K_M",
        "ns/model:1b",
        "model:latest",
        "C:x",
        "ollama:qwen3:0.6b",
    ] {
        assert!(validate_model_id(id).is_ok(), "{id} refused");
    }
}

/// A blob uploaded twice keeps its first file, whose mapping a loaded model may hold.
/// A body whose hash differs from its name leaves neither the blob nor a partial file.
#[cfg(unix)]
#[tokio::test]
async fn an_uploaded_blob_is_never_rewritten_in_place() {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::MetadataExt;
    let dir = crate::test_dir("loken_blob_upload");
    let state = APIServer::new(
        dir.to_string_lossy().to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let content = b"the weights".to_vec();
    let hex: String = Sha256::digest(&content)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let digest = format!("sha256:{hex}");
    let upload = |body: Vec<u8>, digest: String| {
        let state = state.clone();
        async move {
            ollama_create_blob(
                axum::extract::State(state),
                axum::extract::Path(digest),
                axum::body::Body::from(body),
            )
            .await
        }
    };
    let blob = dir.join("blobs").join(format!("sha256-{hex}"));
    assert!(upload(content.clone(), digest.clone()).await.is_ok());
    let first = std::fs::metadata(&blob).unwrap().ino();
    assert!(upload(content.clone(), digest.clone()).await.is_ok());
    assert_eq!(std::fs::metadata(&blob).unwrap().ino(), first);
    assert_eq!(std::fs::read(&blob).unwrap(), content);

    let other = format!("sha256:{}", "b".repeat(64));
    assert!(matches!(
        upload(content.clone(), other).await,
        Err(ApiError::Validation(_))
    ));
    let left: Vec<String> = std::fs::read_dir(dir.join("blobs"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(left, [format!("sha256-{hex}")]);
    let _ = std::fs::remove_dir_all(&dir);
}
