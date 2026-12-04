//! Suffix drafting across requests, through the engine on the tiny checkpoint: the answers a
//! model wrote draft its later requests, the text stays the greedy text, and an unload forgets
//! them.

use super::placement_tests::{tiny_model, TinyModel};
use super::*;
use crate::request_metrics::RequestProbe;

/// Tokens each answer writes.
const NEW: usize = 48;

/// The tiny checkpoint loaded on the host.
async fn loaded(tag: &str) -> (LlmEngine, TinyModel) {
    let tiny = tiny_model(tag);
    let engine = LlmEngine::with_config(InferenceConfig {
        model_id: tiny.snapshot.to_string_lossy().to_string(),
        disable_cuda: true,
        ..InferenceConfig::default()
    });
    tokio::task::block_in_place(|| {
        let _turn = crate::inference::place::vram_manager::ledger_turn();
        tokio::runtime::Handle::current()
            .block_on(engine.load_model())
            .expect("the model loads");
    });
    (engine, tiny)
}

/// A prompt of 40 words of the tiny vocabulary, as an agent's request repeats it.
fn agent_prompt() -> String {
    (0..40)
        .map(|i| format!("t{}", 3 + (i * 7) % 120))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Greedy parameters that write [`NEW`] tokens, the end token included.
fn params(probe: Option<Arc<RequestProbe>>) -> GenerationParams {
    GenerationParams {
        max_tokens: Some(NEW),
        temperature: Some(0.0),
        repeat_penalty: Some(1.0),
        rules: RequestRules {
            ignore_eos: true,
            ..RequestRules::default()
        },
        probe,
        ..GenerationParams::default()
    }
}

/// Runs `prompt` from the lookup's first cost, the index emptied first when `forget` is set.
/// Returns the answer and the drafted tokens the model kept.
async fn counted(engine: &LlmEngine, prompt: &str, forget: bool) -> (GenerationResult, u64) {
    if forget {
        engine
            .suffix_index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
    *engine.pld_cost.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    let probe = Arc::new(RequestProbe::default());
    let answer = engine
        .generate(prompt, params(Some(probe.clone())))
        .await
        .expect("the answer");
    let accepted = probe.outcome().map_or(0, |o| o.accepted);
    (answer, accepted)
}

/// Streams `prompt` from the lookup's first cost, the index emptied first when `forget` is set.
/// Returns the streamed text and the drafted tokens the model kept.
async fn streamed(engine: &LlmEngine, prompt: &str, forget: bool) -> (String, u64) {
    if forget {
        engine
            .suffix_index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
    *engine.pld_cost.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    let probe = Arc::new(RequestProbe::default());
    let mut rx = engine
        .generate_stream(prompt, params(Some(probe.clone())))
        .await
        .expect("the stream");
    let mut text = String::new();
    while let Some(chunk) = rx.recv().await {
        text.push_str(&chunk.expect("a chunk"));
    }
    let accepted = probe.outcome().map_or(0, |o| o.accepted);
    (text, accepted)
}

/// Whether the model `engine` loaded verifies drafts eagerly: its verify rows are its steps.
/// A model that does not decodes each token plainly and keeps no drafted token.
async fn verifies_drafts(engine: &LlmEngine) -> bool {
    engine
        .model_state
        .lock()
        .await
        .as_ref()
        .is_some_and(|s| s.model.eager_verify_exact())
}

/// A request repeated, as an agent repeats its work, drafts from the answer it wrote before.
/// It keeps more drafted tokens than the prompt lookup alone, and writes the same greedy text.
/// A model that verifies no draft keeps none and writes the same text.
#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_request_drafts_from_the_earlier_answer_and_writes_the_same_text() {
    let (engine, _tiny) = loaded("suffix-repeat").await;
    let prompt = agent_prompt();
    let first = engine
        .generate(&prompt, params(None))
        .await
        .expect("the first answer");
    assert_eq!(first.eval_count, NEW as u64, "the answer writes its tokens");

    let (alone, alone_kept) = counted(&engine, &prompt, true).await;
    assert_eq!(
        engine.suffix_index.read().unwrap().len(),
        1,
        "the answer is kept"
    );
    let (indexed, indexed_kept) = counted(&engine, &prompt, false).await;
    assert_eq!(alone.tokens, first.tokens, "prompt lookup alone");
    assert_eq!(indexed.tokens, first.tokens, "with the earlier answers");
    assert_eq!(indexed.text, alone.text);
    if verifies_drafts(&engine).await {
        assert!(
            indexed_kept > alone_kept,
            "kept {indexed_kept} drafted tokens with the index, {alone_kept} without"
        );
    } else {
        assert_eq!(indexed_kept, 0, "no draft is verified");
    }

    let (alone, _) = streamed(&engine, &prompt, true).await;
    let (indexed, _) = streamed(&engine, &prompt, false).await;
    assert!(!alone.is_empty());
    assert_eq!(indexed, alone, "the streamed text");
}

/// The streamed and the whole answer keep the same lookup buffer: each token once.
/// A request then keeps as many drafted tokens on either path, with its prompt alone and with
/// 1 earlier answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_request_keeps_as_many_drafts_streamed_as_whole() {
    let (engine, _tiny) = loaded("suffix-paths").await;
    let prompt = agent_prompt();

    let (_, whole_alone) = counted(&engine, &prompt, true).await;
    let (_, streamed_alone) = streamed(&engine, &prompt, true).await;
    assert_eq!(streamed_alone, whole_alone, "the prompt lookup alone");

    counted(&engine, &prompt, true).await;
    let (_, whole_indexed) = counted(&engine, &prompt, false).await;
    counted(&engine, &prompt, true).await;
    let (_, streamed_indexed) = streamed(&engine, &prompt, false).await;
    if verifies_drafts(&engine).await {
        assert!(whole_indexed > whole_alone, "the earlier answer drafts");
    }
    assert_eq!(streamed_indexed, whole_indexed, "with 1 earlier answer");
}

/// A fresh engine whose index already holds the answer drafts it from its first step, and
/// writes the same greedy text as an engine that drafted nothing from it.
/// A model that verifies no draft keeps none and writes the same text.
#[tokio::test(flavor = "multi_thread")]
async fn a_fresh_engine_drafts_a_known_answer_and_writes_the_same_text() {
    let prompt = agent_prompt();
    let (plain_engine, _plain) = loaded("suffix-fresh-plain").await;
    let plain = plain_engine
        .generate(&prompt, params(None))
        .await
        .expect("the plain answer");
    let (engine, _tiny) = loaded("suffix-fresh-drafted").await;
    let prompt_tokens = &plain.tokens[..plain.tokens.len() - NEW];
    let answer = &plain.tokens[plain.tokens.len() - NEW..];
    engine
        .suffix_index
        .write()
        .unwrap()
        .insert(prompt_tokens, answer, u64::MAX / 2);
    let (drafted, kept) = counted(&engine, &prompt, false).await;
    if verifies_drafts(&engine).await {
        assert!(kept > 0, "the known answer drafts");
    } else {
        assert_eq!(kept, 0, "no draft is verified");
    }
    assert_eq!(drafted.tokens, plain.tokens, "the drafted greedy text");
}

/// The model the engine loaded gives each row of a verify the logits of its decode step, where
/// it says it verifies drafts eagerly.
/// After the prompt is read, its cache holds the prompt alone, or reports no length.
#[tokio::test(flavor = "multi_thread")]
async fn the_loaded_model_verifies_as_it_steps() {
    let (engine, _tiny) = loaded("suffix-rows").await;
    let prompt: Vec<u32> = (0..40u32).map(|i| 3 + (i * 7) % 120).collect();
    let rows: Vec<u32> = vec![14, 55, 60, 114, 11, 116, 22, 100, 63];
    let ids = |t: &[u32]| {
        crate::tensor::Tensor::from_vec(t.to_vec(), (1usize, t.len()), &crate::tensor::Device::Cpu)
            .unwrap()
    };
    let flat = |t: crate::tensor::Tensor| {
        t.to_dtype(crate::tensor::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let mut guard = engine.model_state.lock().await;
    let state = guard.as_mut().expect("the loaded model");
    state.model.trim_kv(0);
    state.model.forward(&ids(&prompt), 0).unwrap();
    let held = state.model.kv_len();
    assert!(
        held.is_none_or(|n| n == prompt.len()),
        "the cache holds {held:?} rows after a prompt of {}",
        prompt.len()
    );
    if !state.model.eager_verify_exact() {
        return;
    }
    let step = flat(state.model.forward(&ids(&rows[..1]), prompt.len()).unwrap());
    state.model.trim_kv(prompt.len());
    let verify = flat(state.model.forward_all(&ids(&rows), prompt.len()).unwrap());
    let vocab = step.len();
    let gap = step
        .iter()
        .zip(&verify[..vocab])
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        verify[..vocab] == step[..],
        "row 0 of the verify is {gap:e} off its step"
    );
}

/// An unload forgets the answers of the model.
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_empties_the_index() {
    let (engine, _tiny) = loaded("suffix-unload").await;
    engine
        .generate(&agent_prompt(), params(None))
        .await
        .expect("the answer");
    assert!(!engine.suffix_index.read().unwrap().is_empty());
    engine.unload().await.expect("the unload");
    let index = engine.suffix_index.read().unwrap();
    assert!(index.is_empty());
    assert_eq!(index.bytes(), 0);
}
