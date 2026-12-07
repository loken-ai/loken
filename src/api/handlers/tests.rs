/// The gate must refuse by default and accept only what was configured.
///
/// Written because the whole feature is one boolean away from being decorative:
/// `configure_auth` is called after construction, and an implementation that
/// defaulted to "accept" would pass every functional test in this file while
/// leaving the API open.
#[test]
fn the_auth_gate_accepts_only_configured_keys() {
    let keys = vec!["alpha-secret".to_string(), "beta-secret".to_string()];
    let gate = super::AuthGate::new(true, &keys, &[], 0, 10);
    assert!(gate.accepts("alpha-secret"));
    assert!(gate.accepts("beta-secret"));
    // Surrounding whitespace is trimmed on both sides, so a config with a stray
    // newline still works and a header with one is not a different key.
    assert!(gate.accepts("  alpha-secret\n"));
    assert!(!gate.accepts("alpha-secre"), "a prefix must not pass");
    assert!(!gate.accepts("alpha-secrets"), "an extension must not pass");
    assert!(!gate.accepts(""), "empty must not pass");
    assert!(!gate.accepts("ALPHA-SECRET"), "keys are case sensitive");
}

/// require_auth with NO keys must refuse everything. A typo in the config should
/// lock the door, never open it.
#[test]
fn requiring_auth_without_keys_refuses_everything() {
    let gate = super::AuthGate::new(true, &[], &[], 0, 10);
    assert!(!gate.accepts(""));
    assert!(!gate.accepts("anything"));
}

/// CORS stays wide open while unauthenticated - where it protects nothing - and
/// narrows to the named origins once the API carries credentials.
#[test]
fn cors_narrows_once_the_api_is_credentialed() {
    let open = super::AuthGate::new(false, &[], &[], 0, 10);
    // AllowOrigin has no public accessor, so this asserts the branch we can see:
    // the gate's own view of whether it is credentialed.
    assert!(
        !open.required,
        "unauthenticated gate must not be credentialed"
    );
    let closed = super::AuthGate::new(
        true,
        &["k".to_string()],
        &["https://example.test".to_string()],
        0,
        10,
    );
    assert!(closed.required);
    assert_eq!(
        closed.allowed_origins,
        vec!["https://example.test".to_string()]
    );
}
use super::*;

/// A shortened embedding keeps its leading coordinates at unit length.
/// A size that does not shorten leaves it as it was.
#[test]
fn a_shortened_embedding_is_scaled_back_to_unit_length() {
    let mut v = vec![0.5f32; 4];
    shorten_embedding(&mut v, 2);
    assert_eq!(v.len(), 2);
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-6, "norm {norm}");
    let mut same = vec![0.5f32; 4];
    shorten_embedding(&mut same, 4);
    shorten_embedding(&mut same, 0);
    assert_eq!(same, vec![0.5f32; 4]);
    let mut zero = vec![0.0f32; 4];
    shorten_embedding(&mut zero, 2);
    assert_eq!(zero, vec![0.0f32; 2], "a zero vector stays zero");
}

/// The scope a request is served in follows its API key.
/// 2 keys give 2 scopes.
/// The same key gives the same scope twice.
/// No authentication gives the common scope.
#[tokio::test]
async fn the_scope_of_a_request_follows_its_api_key() {
    use crate::inference::engine::cache_scope::CacheScope;
    use tower::ServiceExt;
    let app = |required: bool| {
        let keys = vec!["key-a".to_string(), "key-b".to_string()];
        let auth = Arc::new(AuthGate::new(required, &keys, &[], 0, 10));
        axum::Router::new()
            .route(
                "/probe",
                axum::routing::get(|| async { format!("{:?}", CacheScope::current()) }),
            )
            .layer(axum::middleware::from_fn_with_state(auth, require_api_key))
    };
    let scope_of = |app: axum::Router, key: Option<&'static str>| async move {
        let mut request = axum::http::Request::builder().uri("/probe");
        if let Some(key) = key {
            request = request.header("authorization", format!("Bearer {key}"));
        }
        let response = app
            .oneshot(request.body(axum::body::Body::empty()).unwrap())
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 10)
            .await
            .unwrap();
        String::from_utf8_lossy(&bytes).to_string()
    };
    let a = scope_of(app(true), Some("key-a")).await;
    let b = scope_of(app(true), Some("key-b")).await;
    assert_eq!(
        a,
        scope_of(app(true), Some("key-a")).await,
        "one key, one scope"
    );
    assert_ne!(a, b, "two keys, two scopes");
    assert_eq!(a, format!("{:?}", CacheScope::of_key("key-a")));
    let open = scope_of(app(false), None).await;
    assert_eq!(
        open,
        format!("{:?}", CacheScope::COMMON),
        "no authentication"
    );
}

#[test]
fn available_endpoints_list_includes_critical_routes() {
    // Pins the discoverability hint surfaced in 404 envelopes to
    // the actual route set. A new endpoint registered in
    // create_router but forgotten in the hint will be caught only
    // if it's listed here - so this test acts as a checklist of
    // user-facing routes the GUI / SDK depend on.
    let list = available_endpoints_list();
    let entries: Vec<&str> = list
        .as_array()
        .expect("hint is a JSON array")
        .iter()
        .map(|v| v.as_str().expect("each entry is a string"))
        .collect();

    // Endpoints the GUI / SDK / docs depend on. If any of these
    // disappear from the hint, the user-facing surface lost a
    // discoverability hook - add the route back or update this
    // test to acknowledge its removal.
    for required in [
        "GET /api/tags",
        "POST /api/chat",
        "POST /api/generate",
        "GET /api/models",
        "GET /api/models/loaded",
        "GET /api/inflight",
        "GET /api/layer_perf",
        "GET /api/distributed/devices",
        "POST /v1/chat/completions",
        "POST /v1/completions",
        "POST /v1/embeddings",
        "POST /v1/audio/transcriptions",
        "POST /v1/audio/speech",
        "POST /v1/images/generations",
        "GET /v1/models",
        "GET /health",
        "GET /api/version",
    ] {
        assert!(
            entries.contains(&required),
            "available_endpoints hint missing required route: {required}",
        );
    }
}

#[test]
fn validate_user_id_caps_at_256_chars() {
    // None / empty are fine - represents "no session reuse".
    assert!(validate_user_id(None).is_ok());
    assert!(validate_user_id(Some("")).is_ok());
    // Realistic OpenAI user-ids pass.
    assert!(validate_user_id(Some("user-abc-123")).is_ok());
    assert!(validate_user_id(Some(&"a".repeat(256))).is_ok());
    // Past cap rejects.
    assert!(validate_user_id(Some(&"a".repeat(257))).is_err());
    assert!(validate_user_id(Some(&"x".repeat(10_000))).is_err());
    // Control characters rejected (NUL, newline, tab, escape) so they
    // can't break structured logs or wedge terminals via log display.
    assert!(validate_user_id(Some("user\0null")).is_err());
    assert!(validate_user_id(Some("user\nnewline")).is_err());
    assert!(validate_user_id(Some("user\ttab")).is_err());
    assert!(validate_user_id(Some("user\x1bescape")).is_err());
}

#[test]
fn validate_model_id_accepts_normal_names() {
    assert!(validate_model_id("gemma4:26b").is_ok());
    assert!(validate_model_id("Qwen/Qwen2-7B-Instruct").is_ok());
    assert!(validate_model_id("llama3:latest").is_ok());
    assert!(validate_model_id("openai/whisper-small").is_ok());
    assert!(validate_model_id("parler-tts/parler-tts-mini-v1").is_ok());
}

#[test]
fn validate_model_id_rejects_traversal() {
    assert!(validate_model_id("../etc/passwd").is_err());
    assert!(validate_model_id("foo/../bar").is_err());
    assert!(validate_model_id("..").is_err());
    assert!(validate_model_id("/absolute").is_err());
    assert!(validate_model_id(".hidden").is_err());
    assert!(validate_model_id("foo\\bar").is_err());
    assert!(validate_model_id("foo\x00bar").is_err());
    assert!(validate_model_id("foo\nbar").is_err());
    assert!(validate_model_id("").is_err());
    // Whitespace-only (post fe7d952 + this commit).
    assert!(validate_model_id("   ").is_err());
    assert!(validate_model_id("\t").is_err());
    // Embedded space - model names shouldn't contain spaces.
    assert!(validate_model_id("foo bar").is_err());
    // 257 chars > 256 cap.
    assert!(validate_model_id(&"a".repeat(257)).is_err());
}

#[test]
fn clamp_finite_replaces_nan_and_infinity_with_default() {
    // Finite values pass through clamp.
    assert_eq!(clamp_finite_f64(5.0, 0.0, 30.0, 4.0), 5.0);
    assert_eq!(clamp_finite_f64(-1.0, 0.0, 30.0, 4.0), 0.0);
    assert_eq!(clamp_finite_f64(99.0, 0.0, 30.0, 4.0), 30.0);
    // NaN / ±Infinity collapse to the (clamped) default.
    assert_eq!(clamp_finite_f64(f64::NAN, 0.0, 30.0, 4.0), 4.0);
    assert_eq!(clamp_finite_f64(f64::INFINITY, 0.0, 30.0, 4.0), 4.0);
    assert_eq!(clamp_finite_f64(f64::NEG_INFINITY, 0.0, 30.0, 4.0), 4.0);
    // Default itself out-of-range still gets clamped (defensive).
    assert_eq!(clamp_finite_f64(f64::NAN, 0.0, 30.0, 99.0), 30.0);

    // f32 sibling.
    assert_eq!(clamp_finite_f32(0.5_f32, 0.0, 1.0, 0.0), 0.5);
    assert_eq!(clamp_finite_f32(f32::NAN, 0.0, 1.0, 0.0), 0.0);
    assert_eq!(clamp_finite_f32(f32::INFINITY, 0.0, 1.0, 0.0), 0.0);
}

// -- clamp_finite_f64 (image-gen guidance/strength sanitiser) ----
// The chat path threads caller-supplied JSON floats straight into
// ImageGenParams.{guidance,strength}. NaN strength produces a
// black image (NaN in the noise mix); Inf guidance propagates
// NaN through Flux's embedded-guidance tensor. Pin both pathological
// inputs fall back to the explicit default, and finite values
// outside [lo,hi] get clamped (not rejected) so callers don't
// see 400s for harmless out-of-range values.

#[test]
fn clamp_finite_f64_passes_through_finite_in_range() {
    assert_eq!(clamp_finite_f64(0.5, 0.0, 1.0, 0.75), 0.5);
    assert_eq!(clamp_finite_f64(10.0, 0.0, 30.0, 4.0), 10.0);
}

#[test]
fn clamp_finite_f64_clamps_finite_out_of_range() {
    // Caller-passed 2.0 with strength range [0,1] gets pulled back
    // to 1.0 - not rejected, so a sloppy client doesn't get a 400.
    assert_eq!(clamp_finite_f64(2.0, 0.0, 1.0, 0.75), 1.0);
    // Negative guidance pulled up to 0.
    assert_eq!(clamp_finite_f64(-5.0, 0.0, 30.0, 4.0), 0.0);
}

#[test]
fn clamp_finite_f64_substitutes_default_for_nan_and_inf() {
    // NaN must fall back to the default - propagating NaN through
    // the noise mix would yield a black image with no diagnostic.
    assert_eq!(clamp_finite_f64(f64::NAN, 0.0, 1.0, 0.75), 0.75);
    // +Inf and -Inf would either saturate to the cap or break
    // tensor ops downstream; both go to default.
    assert_eq!(clamp_finite_f64(f64::INFINITY, 0.0, 30.0, 4.0), 4.0);
    assert_eq!(clamp_finite_f64(f64::NEG_INFINITY, 0.0, 30.0, 4.0), 4.0);
}

/// A bad nested Message field used to surface the generic "request
/// validation failed" fallback. Post-68d2e30, the humanizer walks the
/// error tree and surfaces the indexed path + reason. (Uses an empty
/// `role` - `content` is intentionally no longer length-validated so
/// assistant tool-call turns can carry empty content; see the
/// `deserialize_nullable_string` note on Message::content.)
#[test]
fn humanize_validation_walks_nested_messages() {
    use crate::api::types::{ChatCompletionRequest, Message};
    use validator::Validate;

    let mut req = ChatCompletionRequest::new(
        "gpt-4o".to_string(),
        vec![Message::new(String::new(), "hi".to_string())],
    );
    // Trigger top-level validator error too so both paths run.
    req.top_p = Some(2.0);
    let err = req.validate().expect_err("should fail");
    let msg = humanize_validation_error(&err);

    // Nested message path is walked and surfaced.
    assert!(
        msg.contains("messages[0].role"),
        "nested message path missing: {msg}"
    );
    // Top-level: "top_p must be in [0, 1]; got 2"
    assert!(
        msg.contains("top_p") && msg.contains("must be in"),
        "top_level message missing: {msg}"
    );
}

#[test]
fn estimate_token_count_uses_word_count_times_1_3() {
    // Empty string -> 0; ceil(0 * 1.3) = 0.
    assert_eq!(estimate_token_count(""), 0);
    // 1 word -> ceil(1 * 1.3) = 2.
    assert_eq!(estimate_token_count("hello"), 2);
    // 10 words -> ceil(10 * 1.3) = 13.
    let ten = "the quick brown fox jumps over the lazy dog now";
    assert_eq!(estimate_token_count(ten), 13);
    // Whitespace folding: multi-space + leading/trailing trims to 3 words.
    assert_eq!(estimate_token_count("  a  b   c  "), 4);
}

#[test]
fn a_pipeline_component_is_refused_for_what_its_files_declare() {
    use crate::inference::media_facts::fixture::{json, Scratch};
    let s = Scratch::new("components");
    let repo = |id: &str, file: &str, content: serde_json::Value| {
        let dir =
            s.0.join("hub")
                .join(format!("models--{}", id.replace('/', "--")));
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        std::fs::write(dir.join("refs/main"), "r").unwrap();
        json(&dir.join("snapshots/r").join(file), content);
    };
    repo(
        "Owner/encoder",
        "config.json",
        serde_json::json!({"model_type": "clip"}),
    );
    repo(
        "Owner/text-encoder",
        "config.json",
        serde_json::json!({"model_type": "t5"}),
    );
    repo("Owner/tokenizers", "tokenizer.json", serde_json::json!({}));
    repo(
        "Owner/asr",
        "config.json",
        serde_json::json!({"model_type": "whisper"}),
    );
    repo(
        "Owner/speech",
        "config.json",
        serde_json::json!({"model_type": "parler_tts"}),
    );
    repo(
        "Owner/cloner",
        "config.json",
        serde_json::json!({"model": "xtts"}),
    );
    for id in ["Owner--asr", "Owner--speech", "Owner--cloner"] {
        let weights =
            s.0.join(format!("hub/models--{id}/snapshots/r/model.safetensors"));
        std::fs::write(weights, b"").unwrap();
    }
    let hf = s.0.to_str().unwrap();
    for id in ["Owner/encoder", "encoder", "text-encoder"] {
        let hint = non_chat_pipeline_component(hf, id).unwrap_or_default();
        assert!(hint.contains("component"), "{id}: {hint}");
    }
    let hint = non_chat_pipeline_component(hf, "tokenizers").unwrap_or_default();
    assert!(hint.contains("no weights"), "got: {hint}");
    let hint = non_chat_pipeline_component(hf, "cloner").unwrap_or_default();
    assert!(hint.contains("no engine"), "got: {hint}");
    // Transcription and speech reach their own handlers from the chat routes.
    assert!(non_chat_pipeline_component(hf, "Owner/asr").is_none());
    assert!(non_chat_pipeline_component(hf, "speech").is_none());
    // A name no file answers to is left to the normal resolution.
    assert!(non_chat_pipeline_component(hf, "qwen3-coder:latest").is_none());
    assert!(non_chat_pipeline_component(hf, "").is_none());
}

// -- humanize_validation_error --
//
// validate_request() runs validator::Validate on every typed
// /api/* request body. The default ValidationErrors Debug form
// is unreadable JSON; humanize_validation_error turns it into
// a single-line, dotted-path, plain-English message the client
// can show the user. Drift in the message shape would surface
// to users in the 422 response body - pin the canonical forms.

use validator::Validate;

// Min-only ("non-empty" hint) - exercises the specialised
// "must not be empty" branch in humanize_one.
#[derive(Validate)]
struct NonEmpty {
    #[validate(length(min = 1))]
    name: String,
}

// Max-only - exercises the "length must be <= N" branch.
#[derive(Validate)]
struct MaxLen {
    #[validate(length(max = 4))]
    name: String,
}

// Both bounds - exercises the "length must be in [lo, hi]" branch.
#[derive(Validate)]
struct LenBoth {
    #[validate(length(min = 1, max = 4))]
    name: String,
}

#[derive(Validate)]
struct RangeStruct {
    #[validate(range(min = 0, max = 100))]
    temp: i32,
}

#[derive(Validate)]
struct NestedListStruct {
    #[validate(nested)]
    items: Vec<NonEmpty>,
}

#[test]
fn humanize_validation_error_length_empty_field_specialised_message() {
    // length min=1 + actual len 0 (empty string) -> specialised
    // "must not be empty" message. Pin so a regression doesn't
    // surface the generic "length must be >= 1" form, which is
    // less helpful to humans.
    let bad = NonEmpty {
        name: String::new(),
    };
    let err = bad.validate().unwrap_err();
    let msg = humanize_validation_error(&err);
    assert!(msg.contains("name must not be empty"), "got: {msg}");
}

#[test]
fn humanize_validation_error_length_too_long_includes_actual_and_bounds() {
    // length max=4, actual 7 -> "length must be <= 4; got 7"
    // with the actual value so the caller knows by how much.
    let bad = MaxLen {
        name: "abcdefg".to_string(),
    };
    let err = bad.validate().unwrap_err();
    let msg = humanize_validation_error(&err);
    assert!(msg.contains("name length"));
    assert!(msg.contains("<= 4"));
    assert!(msg.contains("got 7"), "got: {msg}");
}

#[test]
fn humanize_validation_error_length_both_bounds_includes_bracket_form() {
    // min + max both set, actual out of range -> "length must be
    // in [min, max]; got N". Pin so the bracket-form arm doesn't
    // get accidentally swapped with the single-bound form.
    let bad = LenBoth {
        name: "abcdefg".to_string(),
    };
    let err = bad.validate().unwrap_err();
    let msg = humanize_validation_error(&err);
    assert!(msg.contains("name length must be in [1, 4]"), "got: {msg}");
    assert!(msg.contains("got 7"), "got: {msg}");
}

#[test]
fn humanize_validation_error_range_includes_bounds_and_actual() {
    // range min=0, max=100, actual -5 -> "must be in [0, 100]; got -5"
    let bad = RangeStruct { temp: -5 };
    let err = bad.validate().unwrap_err();
    let msg = humanize_validation_error(&err);
    assert!(msg.contains("temp must be in [0, 100]"), "got: {msg}");
    assert!(msg.contains("got -5"), "got: {msg}");
}

#[test]
fn humanize_validation_error_walks_nested_list_with_dotted_index_path() {
    // Nested-list errors get the dotted path with the index, so
    // a client knows WHICH item in the array failed. Pin the
    // shape - e.g. "items[1].name must not be empty".
    let bad = NestedListStruct {
        items: vec![
            NonEmpty {
                name: "ok".to_string(),
            },
            NonEmpty {
                name: String::new(),
            }, // index 1 fails
        ],
    };
    let err = bad.validate().unwrap_err();
    let msg = humanize_validation_error(&err);
    assert!(
        msg.contains("items[1].name"),
        "must dot-path into the failing list item; got: {msg}"
    );
    assert!(msg.contains("must not be empty"), "got: {msg}");
}

#[test]
fn humanize_validation_error_empty_errors_falls_back_to_generic() {
    // If somehow the ValidationErrors set is empty (shouldn't
    // happen, but the helper is defensive), use a generic
    // fallback string rather than emitting an empty response.
    let empty = validator::ValidationErrors::new();
    let msg = humanize_validation_error(&empty);
    assert!(!msg.is_empty(), "must never emit empty message");
    assert!(
        msg.contains("validation"),
        "fallback should mention validation; got: {msg}"
    );
}

// -- capabilities -----------------------------------------------

/// A HuggingFace model's vision is read from its files, whatever it is called: a
/// projector beside its GGUF file, or a `vision_config` in its checkpoint's config.
#[test]
fn vision_is_read_from_the_files() {
    let root = crate::test_dir("loken-vision");
    let flat = root.join("flat");
    let ckpt = root.join("ckpt");
    std::fs::create_dir_all(&flat).unwrap();
    std::fs::create_dir_all(&ckpt).unwrap();
    let model = flat.join("model.gguf");
    std::fs::write(&model, b"").unwrap();
    assert!(!files_carry_vision(&model));
    std::fs::write(flat.join("mmproj-model-f16.gguf"), b"").unwrap();
    assert!(files_carry_vision(&model));
    std::fs::write(ckpt.join("config.json"), r#"{"model_type": "x"}"#).unwrap();
    assert!(!files_carry_vision(&ckpt));
    std::fs::write(ckpt.join("config.json"), r#"{"vision_config": {}}"#).unwrap();
    assert!(files_carry_vision(&ckpt));
    std::fs::remove_dir_all(&root).ok();
}

/// A model's speech input is read from its files: a projector beside its GGUF file whose
/// header declares an audio encoder this build reads, or a checkpoint whose configuration
/// declares an `audio_config`. A vision projector beside it is not a speech tower.
#[cfg(feature = "audio")]
#[test]
fn audio_input_is_read_from_the_files() {
    use crate::tensor::gguf_write::write_gguf_with_metadata;
    use crate::tensor::quantized::gguf_file::Value;
    let root = crate::test_dir("loken-audio");
    let flat = root.join("flat");
    let ckpt = root.join("ckpt");
    std::fs::create_dir_all(&flat).unwrap();
    std::fs::create_dir_all(&ckpt).unwrap();
    let model = flat.join("model.gguf");
    std::fs::write(&model, b"").unwrap();
    assert!(!files_carry_audio(&model));

    let header = |kind: &str, audio: bool| {
        vec![
            (
                "general.architecture".to_string(),
                Value::String("clip".to_string()),
            ),
            ("clip.has_audio_encoder".to_string(), Value::Bool(audio)),
            (
                "clip.projector_type".to_string(),
                Value::String(kind.to_string()),
            ),
        ]
    };
    let projector = flat.join("mmproj-model-f16.gguf");
    write_gguf_with_metadata(&projector, &header("pixtral", false), &[]).unwrap();
    assert!(files_carry_vision(&model) && !files_carry_audio(&model));
    // An audio flag with none of the tower's keys is not a tower this build reads.
    write_gguf_with_metadata(&projector, &header("unheard-of", true), &[]).unwrap();
    assert!(!files_carry_audio(&model));
    let mut speech = header("voxtral", true);
    for key in [
        "embedding_length",
        "feed_forward_length",
        "block_count",
        "attention.head_count",
        "num_mel_bins",
        "projector.stack_factor",
        "projection_dim",
    ] {
        speech.push((format!("clip.audio.{key}"), Value::U32(4)));
    }
    speech.push((
        "clip.audio.attention.layer_norm_epsilon".to_string(),
        Value::F32(1e-5),
    ));
    write_gguf_with_metadata(&projector, &speech, &[]).unwrap();
    assert!(files_carry_audio(&model));
    // A repository snapshot is a directory holding both files.
    assert!(files_carry_audio(&flat));

    std::fs::write(ckpt.join("config.json"), r#"{"model_type": "ultravox"}"#).unwrap();
    assert!(!files_carry_audio(&ckpt));
    std::fs::write(
        ckpt.join("config.json"),
        r#"{"model_type": "ultravox", "audio_config": {}}"#,
    )
    .unwrap();
    assert!(files_carry_audio(&ckpt));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_declared_text_model_is_offered_for_chat_or_embedding() {
    // What `/api/tags` advertises drives what an SDK will route at a model: a text LLM that
    // does not say `completion` disappears from every client's model picker. The header's
    // pooling declaration decides between completion and embedding.
    assert_eq!(capabilities_of(None, Some(false)), ["completion"]);
    assert_eq!(capabilities_of(None, Some(true)), ["embedding"]);
    // Files that declare neither a text model nor a media pipeline can do nothing here.
    assert!(capabilities_of(None, None).is_empty());
}

#[test]
fn a_model_that_cannot_chat_is_never_offered_for_it() {
    // Whatever an image, speech or music checkpoint advertises, routing a conversation at
    // it fails, so `completion` must not be among it - even when a text architecture is
    // declared beside it.
    use crate::inference::media_facts::{
        ImageFamily, MediaFacts, MediaKind, SoundKind, SpeechModel, TranscriptionModel,
    };
    for kind in [
        MediaKind::Image(ImageFamily::Flux),
        MediaKind::Image(ImageFamily::ZImage),
        MediaKind::Video,
        MediaKind::Transcription(TranscriptionModel::Whisper),
        MediaKind::Speech(SpeechModel::Parler),
        MediaKind::Sound(SoundKind::ConditionedDiffusion),
        MediaKind::Sound(SoundKind::LatentDiffusion),
        MediaKind::Music,
    ] {
        let facts = MediaFacts {
            kind,
            guidance_embedded: false,
            instruction_edit: false,
            distilled: false,
            fixed_shift: None,
        };
        let caps = capabilities_of(Some(&facts), Some(false));
        assert!(
            !caps.is_empty(),
            "{kind:?} advertises nothing at all, so no client can reach it"
        );
        assert!(
            !caps.contains(&"completion".to_string()),
            "{kind:?} is not a conversational model but advertises chat: {caps:?}"
        );
    }
}

#[test]
fn normalize_model_id_passes_tagged_and_hf_paths() {
    // Ollama tagged name -> unchanged
    assert_eq!(normalize_model_id("qwen3:latest"), "qwen3:latest");
    assert_eq!(normalize_model_id("gemma4:26b"), "gemma4:26b");
    // HuggingFace path -> unchanged (contains '/')
    assert_eq!(
        normalize_model_id("TheBloke/Qwen3-Coder-7B"),
        "TheBloke/Qwen3-Coder-7B",
    );
    // Bare ollama name -> :latest appended
    assert_eq!(normalize_model_id("qwen3"), "qwen3:latest");
    // Edge: empty string -> ":latest" (not ideal but matches current contract
    // - caller validates via validate_model_id first so this can't escape).
    assert_eq!(normalize_model_id(""), ":latest");
}

/// An untagged image model must still match its resident engine.
///
/// Ollama ids are normalised to `name:latest` on the way in, while the image
/// engine records the name it was asked to load. Comparing them raw meant the
/// unload never matched for any untagged image model - and the caller was told it
/// had worked. This pins the shape of the comparison the unload path relies on.
#[test]
fn a_normalised_id_still_matches_its_untagged_resident() {
    let bare = |s: &str| s.strip_suffix(":latest").unwrap_or(s).to_string();
    assert_eq!(bare(&normalize_model_id("qwen-image")), bare("qwen-image"));
    assert_eq!(
        bare(&normalize_model_id("flux-schnell")),
        bare("flux-schnell")
    );
    // A tagged id keeps its tag, so it must not be confused with a different one.
    assert_ne!(
        bare(&normalize_model_id("qwen-image:v2")),
        bare("qwen-image")
    );
    // HuggingFace paths pass through untouched.
    assert_eq!(
        bare(&normalize_model_id("Qwen/Qwen-Image")),
        "Qwen/Qwen-Image"
    );
}

#[test]
fn only_a_streamed_answer_is_watched_for_its_end() {
    use serde_json::json;
    assert!(super::OLLAMA_CHAT.streams(&json!({})));
    assert!(!super::OLLAMA_GENERATE.streams(&json!({"stream": false})));
    assert!(!super::OPENAI_CHAT.streams(&json!({})));
    assert!(super::OPENAI_COMPLETIONS.streams(&json!({"stream": true})));
    assert!(!super::MESSAGES.streams(&json!({"max_tokens": 8})));
}

/// A log line carries lengths and counts, never what a user wrote or a model answered.
#[test]
fn no_log_line_carries_user_text() {
    fn visit(dir: &std::path::Path, hits: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, hits);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let source = std::fs::read_to_string(&path).unwrap();
            for (offset, _) in source.match_indices('!') {
                let head = &source[..offset];
                let Some(name) = head
                    .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                else {
                    continue;
                };
                if !matches!(name, "info" | "warn" | "debug" | "trace" | "error") {
                    continue;
                }
                let tail = &source[offset..];
                let Some(end) = tail.find(");") else { continue };
                let call = &tail[..end];
                let suspect = [
                    "snippet",
                    "user_text",
                    ".prompt,",
                    ".prompt)",
                    "prompt.chars",
                    "text.chars",
                    "content.chars",
                    "stop_sequences)",
                    "messages)",
                    ".content)",
                    "transcript,",
                ];
                if suspect.iter().any(|s| call.contains(s)) {
                    let line = head.matches('\n').count() + 1;
                    hits.push(format!("{}:{line}", path.display()));
                }
            }
        }
    }
    let mut hits = Vec::new();
    visit(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut hits,
    );
    assert!(hits.is_empty(), "log lines carrying user text: {hits:?}");
}

#[cfg(feature = "image")]
#[test]
fn a_peer_holds_an_image_model_under_the_names_its_catalogue_answers_to() {
    use crate::distributed::membership::NodeState;
    let mut peer = NodeState::default();
    assert!(!super::media::holds_image_model(&peer, "z-image-turbo"));
    peer.serves = Some(vec!["qwen3:8b".into(), "Tongyi-MAI/Z-Image-Turbo".into()]);
    assert!(super::media::holds_image_model(&peer, "z-image-turbo"));
    assert!(super::media::holds_image_model(
        &peer,
        "Tongyi-MAI/Z-Image-Turbo:latest"
    ));
    assert!(!super::media::holds_image_model(&peer, "flux-schnell"));
    peer.serves = Some(vec!["lmz/candle-flux".into()]);
    assert!(super::media::holds_image_model(&peer, "flux-schnell"));
}

#[test]
fn a_media_relay_passes_the_peer_answer_through() {
    assert!(super::IMAGES.markers.is_empty());
    assert!(super::VIDEO.closing.is_empty());
    assert!(!super::CONVERSATION.streams(&serde_json::json!({})));
}

#[test]
fn a_repository_without_weights_is_not_advertised() {
    use crate::inference::load::model_manager::ModelMetadata;
    let entry = |source: &str, files: &[&str]| ModelMetadata {
        id: "x".into(),
        name: "x".into(),
        size: 0,
        downloaded_at: String::new(),
        files: files.iter().map(|f| f.to_string()).collect(),
        source: source.into(),
        digest: String::new(),
    };
    assert!(!super::holds_weights(&entry(
        "huggingface",
        &["config.json", "README.md"]
    )));
    assert!(!super::holds_weights(&entry("huggingface", &[])));
    assert!(super::holds_weights(&entry(
        "huggingface",
        &["config.json", "model-00001.safetensors"]
    )));
    assert!(super::holds_weights(&entry(
        "huggingface",
        &["/store/stable-audio/model.safetensors"]
    )));
    assert!(super::holds_weights(&entry("ollama", &[])));
}

/// A released checkpoint the loader serves in place through its model's own source is listed,
/// as the loader routes it: a cache repository whose shard index names the DeepSeek V4.1
/// hyper-connection mix, safetensors and no GGUF.
#[test]
fn a_checkpoint_a_model_source_serves_is_advertised() {
    use crate::inference::load::model_manager::ModelMetadata;
    let hf = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("test-scratch")
        .join(format!("catalogue-checkpoint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&hf);
    let repo = hf.join("hub").join("models--test--released-checkpoint");
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = repo.join("snapshots").join(rev);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs").join("main"), rev).unwrap();
    std::fs::write(
        snapshot.join("config.json"),
        r#"{"architectures": ["TestForCausalLM"]}"#,
    )
    .unwrap();
    std::fs::write(
        snapshot.join("model.safetensors.index.json"),
        r#"{"weight_map": {"layers.0.hc_attn_fn": "model-00001.safetensors"}}"#,
    )
    .unwrap();
    let entry = ModelMetadata {
        id: "test/released-checkpoint".into(),
        name: "test/released-checkpoint".into(),
        size: 0,
        downloaded_at: String::new(),
        files: vec!["config.json".into(), "model-00001.safetensors".into()],
        source: "huggingface".into(),
        digest: String::new(),
    };
    let path = crate::inference::load::huggingface_manager::HuggingFaceManager::new(hf.clone())
        .get_model_path(&entry.id)
        .expect("the repository resolves");
    assert!(
        crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta::claims_checkpoint(
            &path
        )
    );
    assert!(super::text_loader_can_open(&hf.to_string_lossy(), &entry));
    let _ = std::fs::remove_dir_all(&hf);
}

/// The catalogue must not advertise a causal language model the text loader cannot open.
/// A plain safetensors checkpoint of one was listed and failed at load with "model file
/// not found"; an AWQ checkpoint loads; a model that is not a causal LM belongs to another
/// engine and is listed as before. Judged on the configured Hugging Face store.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs a checkpoint in the model store"
)]
fn a_causal_lm_the_text_loader_cannot_open_is_not_advertised() {
    use crate::inference::load::model_manager::ModelMetadata;
    let hf = crate::config::hf_models_dir()
        .to_string_lossy()
        .into_owned();
    let entry = |id: &str, files: &[&str]| ModelMetadata {
        id: id.into(),
        name: id.into(),
        size: 0,
        downloaded_at: String::new(),
        files: files.iter().map(|f| f.to_string()).collect(),
        source: "huggingface".into(),
        digest: String::new(),
    };
    let present = |id: &str| {
        crate::inference::load::huggingface_manager::HuggingFaceManager::new(
            std::path::PathBuf::from(&hf),
        )
        .get_model_path(id)
        .is_some()
    };
    if present("Qwen/Qwen2.5-0.5B-Instruct") {
        assert!(!super::text_loader_can_open(
            &hf,
            &entry(
                "Qwen/Qwen2.5-0.5B-Instruct",
                &["config.json", "model.safetensors"]
            )
        ));
    }
    if present("Qwen/Qwen3-8B-AWQ") {
        assert!(super::text_loader_can_open(
            &hf,
            &entry(
                "Qwen/Qwen3-8B-AWQ",
                &["config.json", "model-00001-of-00002.safetensors"]
            )
        ));
    }
    if present("openai/whisper-small") {
        assert!(super::text_loader_can_open(
            &hf,
            &entry(
                "openai/whisper-small",
                &["config.json", "model.safetensors"]
            )
        ));
    }
    let mut ollama = entry("qwen3:0.6b", &[]);
    ollama.source = "ollama".into();
    assert!(super::text_loader_can_open(&hf, &ollama));
}

#[test]
fn a_media_job_is_listed_while_its_note_lives() {
    let mut jobs = super::MediaJobs::default();
    let first = jobs.start("ace-step-turbo", "sound");
    let second = jobs.start("kyutai", "speech");
    assert_eq!(jobs.running().len(), 2);
    jobs.end(first);
    let left = jobs.running();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].model, "kyutai");
    assert_eq!(left[0].kind, "speech");
    jobs.end(second);
    assert!(jobs.running().is_empty());
}

#[test]
fn a_media_job_carries_its_phase_and_its_placed_parts() {
    use crate::inference::serve::progress::placement::{runs, Placed};
    use crate::tensor::DeviceLocation;
    let mut jobs = super::MediaJobs::default();
    let id = jobs.start("ace-step", "sound");
    assert_eq!(jobs.running()[0].status(), "rendering sound");
    jobs.progress(id, "codes", 12, 300);
    assert_eq!(jobs.running()[0].status(), "rendering sound: codes 12/300");

    let lm = runs(
        [
            DeviceLocation::Cuda { gpu_id: 0 },
            DeviceLocation::Cuda { gpu_id: 1 },
        ],
        8,
    );
    jobs.place(id, "lm", &lm);
    jobs.place(id, "vae", &runs([DeviceLocation::Cpu], 4));
    let parts = &jobs.running()[0].parts;
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].0, "lm");
    assert_eq!(parts[0].1, lm);
    assert_eq!(
        parts[1].1,
        vec![Placed {
            device: DeviceLocation::Cpu,
            layer_start: 0,
            layer_end: 1,
            bytes: 4
        }]
    );

    // A part placed again replaces itself; an empty placement removes it.
    jobs.place(id, "lm", &runs([DeviceLocation::Cpu], 8));
    assert_eq!(jobs.running()[0].parts.len(), 2);
    assert_eq!(jobs.running()[0].parts[1].0, "lm");
    jobs.place(id, "lm", &[]);
    assert_eq!(jobs.running()[0].parts.len(), 1);
    jobs.place(id, "vae", &[]);
    assert!(jobs.running()[0].parts.is_empty());
}

/// The gate a render takes travels with the render: a second render waits on it
/// after the first handler has returned, until the first render is over.
#[tokio::test]
async fn the_media_gate_outlives_the_handler_that_took_it() {
    let state = super::APIServer::new(String::new(), String::new());
    let first = state.media_lock_for("ace-step", "sound").await;
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    // What a streamed handler does: return, with the guard moved into the work.
    let render = tokio::spawn(async move {
        let _held = first;
        let _ = done_rx.await;
    });
    assert_eq!(state.media_jobs().len(), 1);
    let second = tokio::time::timeout(
        std::time::Duration::from_millis(50),
        state.media_lock_for("flux", "image"),
    )
    .await;
    assert!(second.is_err(), "a second render started beside the first");
    let _ = done_tx.send(());
    render.await.unwrap();
    let second = tokio::time::timeout(
        std::time::Duration::from_millis(500),
        state.media_lock_for("flux", "image"),
    )
    .await
    .expect("the gate is free once the first render is over");
    let jobs = state.media_jobs();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].model, "flux");
    drop(second);
    assert!(state.media_jobs().is_empty());
}

#[test]
fn a_model_is_listed_once_per_placed_part_with_its_layers() {
    use crate::inference::serve::progress::placement::{runs, whole};
    use crate::tensor::{Device, DeviceLocation};
    let mut out = Vec::new();
    let parts = vec![
        (
            "lm".to_string(),
            runs(
                [
                    DeviceLocation::Cuda { gpu_id: 0 },
                    DeviceLocation::Cuda { gpu_id: 1 },
                    DeviceLocation::Cuda { gpu_id: 1 },
                ],
                4,
            ),
        ),
        ("mimi".to_string(), whole(&Device::Cpu, 2)),
    ];
    super::ollama::push_parts(&mut out, "kyutai", "loaded", None, Some(7), &parts);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].model, "kyutai (lm)");
    assert_eq!(out[0].num_layers, Some(3));
    assert_eq!(out[0].device.as_deref(), Some("CUDA"));
    assert_eq!(out[0].size_bytes, Some(12));
    let dist = out[0].layer_distribution.as_ref().unwrap();
    assert_eq!(
        (dist[0].device_id, dist[0].layer_start, dist[0].layer_end),
        (0, 0, 0)
    );
    assert_eq!(
        (dist[1].device_id, dist[1].layer_start, dist[1].layer_end),
        (1, 1, 2)
    );
    assert_eq!(out[1].model, "kyutai (mimi)");
    assert_eq!(out[1].device.as_deref(), Some("CPU"));
    // Bytes the parts do not know fall back to what the engine measured.
    assert_eq!(out[1].size_bytes, Some(7));

    // A part with no name is the model itself; no part at all is the status alone.
    let mut out = Vec::new();
    super::ollama::push_parts(
        &mut out,
        "piper",
        "loaded",
        None,
        None,
        &[(String::new(), whole(&Device::Cpu, 6))],
    );
    assert_eq!(out[0].model, "piper");
    assert_eq!(out[0].num_layers, Some(6));
    let mut out = Vec::new();
    super::ollama::push_parts(&mut out, "ace-step", "rendering sound", None, None, &[]);
    assert_eq!(out[0].status, "rendering sound");
    assert!(out[0].layer_distribution.is_none());
}

/// With a key required, every route family of the full router refuses a request without it.
/// The health endpoint stays open.
#[tokio::test]
async fn every_route_family_asks_for_the_key() {
    use tower::ServiceExt;
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.configure_auth(true, &["the-key".to_string()], &[], 0, 10);
    let app = state.create_router();
    let status = |method: &'static str, path: &'static str| {
        let app = app.clone();
        async move {
            let request = axum::http::Request::builder()
                .method(method)
                .uri(path)
                .body(axum::body::Body::empty())
                .unwrap();
            app.oneshot(request).await.unwrap().status()
        }
    };
    for (method, path) in [
        ("GET", "/v1/models"),
        ("GET", "/metrics"),
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/audio/transcriptions"),
        ("POST", "/voice"),
        ("POST", "/v1/images/generations"),
        ("POST", "/api/video/plan"),
        ("GET", "/no/such/route"),
    ] {
        assert_eq!(
            status(method, path).await,
            axum::http::StatusCode::UNAUTHORIZED,
            "{method} {path} answered without the key"
        );
    }
    assert_ne!(
        status("GET", "/health").await,
        axum::http::StatusCode::UNAUTHORIZED
    );
}

/// Status and `access-control-allow-origin` of a GET of `/api/version` on `app`, with
/// each of `headers`.
async fn browser_answer(
    app: &axum::Router,
    headers: &[(&str, &str)],
) -> (axum::http::StatusCode, Option<String>) {
    use tower::ServiceExt;
    let mut request = axum::http::Request::builder().uri("/api/version");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(request.body(axum::body::Body::empty()).unwrap())
        .await
        .unwrap();
    let allowed = response
        .headers()
        .get("access-control-allow-origin")
        .map(|v| v.to_str().unwrap().to_string());
    (response.status(), allowed)
}

/// Without a key, a page from another origin is refused and gets no CORS grant.
/// A loopback page on any port, and a request with no `Origin`, are served.
/// With a key, any origin is served.
#[tokio::test]
async fn without_a_key_only_a_loopback_page_calls_the_api() {
    use axum::http::StatusCode;
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.set_listen_address("127.0.0.1", 11435);
    let open = state.create_router();
    let (status, allowed) = browser_answer(&open, &[("origin", "https://example.org")]).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(allowed, None);
    for origin in [
        "http://localhost:3000",
        "http://127.0.0.1:8080",
        "http://[::1]:5173",
    ] {
        let (status, allowed) = browser_answer(&open, &[("origin", origin)]).await;
        assert_eq!(status, StatusCode::OK, "{origin}");
        assert_eq!(allowed.as_deref(), Some(origin), "{origin}");
    }
    assert_eq!(browser_answer(&open, &[]).await.0, StatusCode::OK);
    assert_eq!(
        browser_answer(&open, &[("origin", "null")]).await.0,
        StatusCode::FORBIDDEN
    );

    state.configure_auth(true, &["the-key".to_string()], &[], 0, 10);
    let keyed = state.create_router();
    let (status, allowed) = browser_answer(
        &keyed,
        &[
            ("origin", "https://example.org"),
            ("authorization", "Bearer the-key"),
            ("host", "example.org"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(allowed.is_some(), "a keyed API grants any origin");
}

/// A CORS preflight from a page of another origin gets no grant without a key.
#[tokio::test]
async fn a_foreign_preflight_gets_no_grant_without_a_key() {
    use tower::ServiceExt;
    let app = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    )
    .create_router();
    let preflight = |origin: &'static str| {
        axum::http::Request::builder()
            .method("OPTIONS")
            .uri("/api/delete")
            .header("origin", origin)
            .header("access-control-request-method", "DELETE")
            .body(axum::body::Body::empty())
            .unwrap()
    };
    let foreign = app
        .clone()
        .oneshot(preflight("https://example.org"))
        .await
        .unwrap();
    assert!(foreign
        .headers()
        .get("access-control-allow-origin")
        .is_none());
    let local = app
        .oneshot(preflight("http://localhost:3000"))
        .await
        .unwrap();
    assert_eq!(
        local.headers().get("access-control-allow-origin").unwrap(),
        "http://localhost:3000"
    );
}

/// Without a key, a `Host` that names neither loopback nor this server is refused, which
/// stops a name rebound to this machine.
/// On a wildcard bind, any address literal names this server.
/// The URL the node advertises names it as well.
#[tokio::test]
async fn without_a_key_a_foreign_host_name_is_refused() {
    use axum::http::StatusCode;
    let host = |app: axum::Router, value: &'static str| async move {
        browser_answer(&app, &[("host", value)]).await.0
    };
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.set_listen_address("127.0.0.1", 11435);
    let app = state.create_router();
    assert_eq!(
        host(app.clone(), "example.org").await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        host(app.clone(), "example.org:11435").await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        host(app.clone(), "203.0.113.5:11435").await,
        StatusCode::FORBIDDEN
    );
    for local in [
        "127.0.0.1:11435",
        "localhost:11435",
        "[::1]:11435",
        "localhost",
    ] {
        assert_eq!(host(app.clone(), local).await, StatusCode::OK, "{local}");
    }

    state.set_listen_address("0.0.0.0", 11435);
    state.add_published_url("http://node-a:11435");
    let app = state.create_router();
    assert_eq!(host(app.clone(), "203.0.113.5:11435").await, StatusCode::OK);
    assert_eq!(host(app.clone(), "node-a:11435").await, StatusCode::OK);
    assert_eq!(
        host(app.clone(), "rebound.example:11435").await,
        StatusCode::FORBIDDEN
    );
}

/// The credential of a request travels to a peer only on a sealed call.
/// The API version travels in both cases.
#[test]
fn a_relay_carries_the_credential_only_when_sealed() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert("authorization", "Bearer the-key".parse().unwrap());
    headers.insert("x-api-key", "the-key".parse().unwrap());
    headers.insert("anthropic-version", "2023-06-01".parse().unwrap());
    let names = |relayed: Vec<(String, String)>| -> Vec<String> {
        relayed.into_iter().map(|(name, _)| name).collect()
    };
    assert_eq!(
        names(relayed_headers_with(&headers, false)),
        ["anthropic-version"]
    );
    assert_eq!(
        names(relayed_headers_with(&headers, true)),
        ["authorization", "x-api-key", "anthropic-version"]
    );
    // This process installs no cluster secret.
    assert_eq!(names(relayed_headers(&headers)), ["anthropic-version"]);
}

/// A node of a cluster without a secret hands no request to a peer and copies no model from
/// it, although it sees the peer hold the model and run it far faster.
/// The same cluster with a secret asks the peer.
#[tokio::test]
async fn a_cluster_without_a_secret_relays_nothing() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer_url = format!("http://{}", listener.local_addr().unwrap());
    let contacts = Arc::new(AtomicUsize::new(0));
    let counted = contacts.clone();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            counted.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });
    let model = "tiny:1b";
    let node = |authenticated: bool| {
        let mut state = APIServer::new(
            "/nonexistent-ollama-models".to_string(),
            "/nonexistent-hf-models".to_string(),
        );
        let cluster =
            crate::distributed::cluster::Cluster::new(crate::distributed::cluster::ClusterConfig {
                join: vec![peer_url.clone()],
                node_id: "a".to_string(),
                authenticated,
                ..Default::default()
            });
        state.attach_cluster(cluster.clone());
        let fast = crate::distributed::routing::NodeRates {
            prefill_tok_per_s: 1e9,
            decode_tok_per_s: 1e9,
            model_load_s: 0.0,
            agg_tok_per_s: 1e9,
        };
        cluster.observe_peer(
            &"b".to_string(),
            &peer_url,
            crate::distributed::cluster_runtime::now_ms(state.cluster_started()),
            crate::distributed::membership::NodeState {
                models: vec![model.to_string()],
                serves: Some(vec![model.to_string()]),
                ..Default::default()
            },
            fast,
            std::collections::HashMap::from([(model.to_string(), fast)]),
            std::collections::HashMap::new(),
            0.0,
        );
        state
    };
    let body = serde_json::json!({"model": model, "prompt": "hello", "stream": false});
    let relay = |state: APIServer| {
        let body = body.clone();
        async move {
            route_to_holder(
                &state,
                &axum::http::HeaderMap::new(),
                model,
                "hello",
                16,
                &OLLAMA_GENERATE,
                &body,
                crate::api::gate::Priority::Interactive,
            )
            .await
            .is_some()
        }
    };

    let open = node(false);
    assert!(open.model_holders(model).is_empty());
    assert!(!relay(open).await, "a relay without a secret");
    assert_eq!(contacts.load(Ordering::SeqCst), 0, "the peer was contacted");

    let sealed = node(true);
    assert_eq!(sealed.model_holders(model), vec![peer_url.clone()]);
    let _ = relay(sealed).await;
    assert!(
        contacts.load(Ordering::SeqCst) > 0,
        "the peer was not asked"
    );
}

/// Status of a GET of `path` on `app` over a connection from `from`, with each of `headers`.
async fn answer_from(
    app: &axum::Router,
    from: &str,
    path: &str,
    headers: &[(&str, &str)],
) -> axum::http::StatusCode {
    use tower::ServiceExt;
    let mut request = axum::http::Request::builder().uri(path);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let mut request = request.body(axum::body::Body::empty()).unwrap();
    request
        .extensions_mut()
        .insert(axum::extract::ConnectInfo(super::RemoteAddr(
            from.parse().unwrap(),
        )));
    app.clone().oneshot(request).await.unwrap().status()
}

/// Without a key, a client on another machine is refused on a client route.
/// Its cluster routes and the health probe still answer, as does a client on this machine.
/// With a key, the client on another machine is served.
#[tokio::test]
async fn without_a_key_only_this_machine_reaches_the_client_routes() {
    use axum::http::StatusCode;
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.set_listen_address("0.0.0.0", 11435);
    let open = state.create_router();
    let far = "203.0.113.5:40000";
    assert_eq!(
        answer_from(&open, far, "/api/version", &[]).await,
        StatusCode::FORBIDDEN
    );
    assert_ne!(
        answer_from(&open, far, "/api/cluster/state", &[]).await,
        StatusCode::FORBIDDEN
    );
    assert_ne!(
        answer_from(&open, far, "/health", &[]).await,
        StatusCode::FORBIDDEN
    );
    for near in ["127.0.0.1:40000", "[::1]:40000", "[::ffff:127.0.0.1]:40000"] {
        assert_eq!(
            answer_from(&open, near, "/api/version", &[]).await,
            StatusCode::OK,
            "{near}"
        );
    }

    state.configure_auth(true, &["the-key".to_string()], &[], 0, 10);
    let keyed = state.create_router();
    assert_eq!(
        answer_from(
            &keyed,
            far,
            "/api/version",
            &[("authorization", "Bearer the-key")]
        )
        .await,
        StatusCode::OK
    );
}

/// Without a key, a request on an encrypted cluster link reaches a cluster route and no client
/// route.
#[tokio::test]
async fn a_sealed_link_reaches_the_cluster_routes_alone_without_a_key() {
    use tower::ServiceExt;
    let app = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    )
    .create_router();
    let sealed = |path: &'static str| {
        let mut request = axum::http::Request::builder()
            .uri(path)
            .body(axum::body::Body::empty())
            .unwrap();
        request
            .extensions_mut()
            .insert(crate::distributed::cluster_link::SealedPeer);
        request
    };
    let status = |path: &'static str| {
        let app = app.clone();
        async move { app.oneshot(sealed(path)).await.unwrap().status() }
    };
    assert_eq!(
        status("/api/version").await,
        axum::http::StatusCode::FORBIDDEN
    );
    assert_ne!(
        status("/api/cluster/state").await,
        axum::http::StatusCode::FORBIDDEN
    );
}

/// A node in no cluster has no pipeline tail route.
/// A node in a cluster without a secret takes no next segment that is not a known peer.
#[tokio::test]
async fn a_pipeline_tail_is_asked_for_only_inside_a_cluster() {
    let request = || {
        serde_json::from_value::<super::system::PipelineTailRequest>(serde_json::json!({
            "model": "tiny:1b", "from": 0, "to": 1, "next": "203.0.113.9:4000"
        }))
        .unwrap()
    };
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let alone = super::system::pipeline_tail_start(
        axum::extract::State(state.clone()),
        axum::Json(request()),
    )
    .await;
    assert!(matches!(alone, Err(ApiError::NotFound(_))));
    state.attach_cluster(crate::distributed::cluster::Cluster::new(
        crate::distributed::cluster::ClusterConfig {
            join: vec!["http://127.0.0.1:1".to_string()],
            node_id: "a".to_string(),
            ..Default::default()
        },
    ));
    let stranger =
        super::system::pipeline_tail_start(axum::extract::State(state), axum::Json(request()))
            .await;
    assert!(matches!(stranger, Err(ApiError::Validation(_))));
}

/// The wire port of a pipeline share listens on the address the API listens on.
/// A share no head connects to stops waiting after its window.
#[test]
fn a_pipeline_tail_listens_where_the_api_does_and_waits_one_window() {
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    assert!(state
        .tail_listener()
        .unwrap()
        .local_addr()
        .unwrap()
        .ip()
        .is_loopback());
    state.set_listen_address("127.0.0.1", 11435);
    let listener = state.tail_listener().unwrap();
    assert!(listener.local_addr().unwrap().ip().is_loopback());
    let waited = crate::distributed::cluster_auth::accept_peer_within(
        &listener,
        None,
        Some(std::time::Duration::from_millis(50)),
    );
    assert_eq!(
        waited.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::TimedOut)
    );
}

/// Without a key, each connection address has a bucket of its own.
#[tokio::test]
async fn anonymous_callers_are_counted_by_their_address() {
    use axum::http::StatusCode;
    use tower::ServiceExt;
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    state.configure_auth(false, &[], &[], 1, 1);
    let app = state.create_router();
    let from = |addr: &str| {
        let mut request = axum::http::Request::builder()
            .uri("/api/version")
            .body(axum::body::Body::empty())
            .unwrap();
        request
            .extensions_mut()
            .insert(axum::extract::ConnectInfo(super::RemoteAddr(
                addr.parse().unwrap(),
            )));
        let app = app.clone();
        async move { app.oneshot(request).await.unwrap().status() }
    };
    assert_eq!(from("127.0.0.1:40000").await, StatusCode::OK);
    assert_eq!(
        from("127.0.0.1:40001").await,
        StatusCode::TOO_MANY_REQUESTS,
        "1 address, 1 bucket, whatever the port"
    );
    assert_eq!(from("127.0.0.2:40000").await, StatusCode::OK);
}

/// Each batch line takes a token of its caller's bucket and waits for one when it is empty.
#[tokio::test]
async fn a_batch_line_takes_a_rate_token() {
    let mut state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    assert!(state.admit_batch_line(Some("c")).await, "no limit");
    state.configure_auth(false, &[], &[], 1, 2);
    assert!(state.admit_batch_line(Some("c")).await);
    assert!(state.admit_batch_line(Some("c")).await);
    let third = tokio::time::timeout(
        std::time::Duration::from_millis(200),
        state.admit_batch_line(Some("c")),
    )
    .await;
    assert!(third.is_err(), "a third line ran past an empty bucket");
    assert!(state.admit_batch_line(Some("d")).await, "another caller");
}

/// The reclaim hooks are registered in a map that lives for the whole process, so they
/// must not hold a server: a strong handle would pin the last server built, and every
/// model it loaded, for as long as the process runs.
#[test]
fn the_reclaim_hooks_hold_their_server_weakly() {
    let state = APIServer::new(
        "/nonexistent-ollama-models".to_string(),
        "/nonexistent-hf-models".to_string(),
    );
    let engines = Arc::downgrade(&state.engines);
    drop(state);
    assert!(
        engines.upgrade().is_none(),
        "the server and its engines are still alive"
    );
}
