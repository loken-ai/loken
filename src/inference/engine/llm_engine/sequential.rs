//! The sequential decode path: one forward per token, every row masked before its draw.
//!
//! A request decodes here when its draw reads more than one row of logits can tell the fast
//! paths: a grammar, the tokens it already wrote (banned words, a minimum length), a mask over
//! the whole row (an allowed list, a probability floor), the special tokens kept in its text,
//! or a prefix it keeps to itself. No prompt-lookup drafts, no captured graphs.
//!
//! A text prompt reuses the prefix the resident KV shares with it, as the other paths do, and
//! leaves its own sequence resident for the next request.
//! A prompt with media, a prefix kept to itself or adapters is prefilled from its first token,
//! and the records of what the resident KV held are dropped, since this path rewrites it.
//!
//! A request that selects adapters decodes here too, one request at a time.
//! Its adapters are selected on the model before its prompt and cleared after its last token.

use super::params::{FinishReason, TokenLogprob};
use super::*;
use crate::inference::engine::decode_step::{record_logprobs, StopTracker, StreamDetokenizer};
use crate::inference::sample::token_rules::TokenRules;

/// The records of the resident KV that a sequential decode reads and leaves.
struct Resident<'a> {
    sessions: &'a Arc<Mutex<HashMap<String, SessionState>>>,
    kv_disk: Option<&'a Arc<crate::inference::cache::kv_disk::KvDiskStore>>,
    model_state: &'a Arc<Mutex<Option<LoadedModelState>>>,
    /// The measures of the engine, which keep the positions its requests ask for.
    pace: &'a super::pace::Pace,
    /// The tokens the request's answer is expected to write.
    answer_tokens: usize,
}

/// The grammar a sequential decode holds its tokens to.
enum Grammar {
    /// From the first token to the last.
    Whole(Box<llguidance::Constraint>),
    /// From the opener of each tool call to the end of that call.
    Calls(Box<super::lazy_grammar::LazyToolGrammar>),
}

/// The grammar `spec` names over the vocabulary of `state`.
/// A call grammar that does not compile leaves the answer free.
fn grammar_of(state: &LoadedModelState, spec: &str) -> AnyResult<Option<Grammar>> {
    let factory = grammar_factory_for(state)?;
    if let Some(lazy) = super::LazyToolSpec::from_spec(spec) {
        return match super::lazy_grammar::LazyToolGrammar::new(lazy?, &factory) {
            Ok(g) => {
                info!("🎯 Tool calls held to the format's call grammar");
                Ok(Some(Grammar::Calls(Box::new(g))))
            }
            Err(e) => {
                warn!("tool calls left free: {e}");
                Ok(None)
            }
        };
    }
    let parser = factory
        .create_parser(parse_grammar_spec(spec)?)
        .map_err(|e| anyhow!("create_parser: {e}"))?;
    info!("🎯 Grammar-constrained decode: spec={spec}");
    Ok(Some(Grammar::Whole(Box::new(llguidance::Constraint::new(
        parser,
    )))))
}

/// Where a sequential decode sends what it produces as it goes.
struct Outlet<'a> {
    /// Each new piece of text; `false` when the receiver is gone.
    text: &'a mut dyn FnMut(String) -> bool,
    /// Each drawn token's log-probability, when the request asked for them.
    logprob: &'a mut dyn FnMut(TokenLogprob),
}

/// One sequential generation, under the model lock, with the request's adapters selected
/// for its forwards alone.
fn decode_sequential(
    state: &mut LoadedModelState,
    config: &InferenceConfig,
    prompt: &str,
    params: GenerationParams,
    cancel: &std::sync::atomic::AtomicBool,
    resident: Resident<'_>,
    out: Outlet<'_>,
) -> AnyResult<GenerationResult> {
    let adapters = params.rules.adapters.clone();
    if adapters.is_empty() {
        return decode_on_selection(state, config, prompt, params, cancel, resident, out);
    }
    let selected = state
        .model
        .select_adapters(&adapters)
        .map_err(|e| anyhow!("{e}"));
    let run = selected
        .and_then(|()| decode_on_selection(state, config, prompt, params, cancel, resident, out));
    // The next request runs on the base whatever this one ended with.
    let cleared = state.model.select_adapters(&[]).map_err(|e| anyhow!("{e}"));
    let result = run?;
    cleared?;
    Ok(result)
}

/// One sequential generation on the adapters the model has selected.
fn decode_on_selection(
    state: &mut LoadedModelState,
    config: &InferenceConfig,
    prompt: &str,
    params: GenerationParams,
    cancel: &std::sync::atomic::AtomicBool,
    resident: Resident<'_>,
    out: Outlet<'_>,
) -> AnyResult<GenerationResult> {
    if state.audio.is_some() {
        return Err(anyhow!(
            "a request with a grammar or token rules cannot carry audio"
        ));
    }
    let mut grammar = match params.grammar.as_deref() {
        Some(spec) => grammar_of(state, spec)?,
        None => None,
    };

    let encoding = super::encode_prompt(&state.tokenizer, prompt)
        .map_err(|e| anyhow!("Tokenization error: {e}"))?;
    let kv_window = effective_kv_window(
        state.context_length,
        config.context_length,
        params.context_length,
    );
    let prompt_tokens = prompt_in_window(
        request_prompt_tokens(&params, encoding.get_ids()),
        kv_window,
        params.max_tokens.unwrap_or(0),
        None,
    )
    .map_err(|e| anyhow!(e))?;
    // The window of the next placement takes the prompts the model is asked for.
    resident
        .pace
        .note_context((prompt_tokens.len() + resident.answer_tokens) as u64);
    let ResolvedGenParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        repeat_penalty,
        repeat_last_n,
    } = resolve_gen_params(
        &params,
        &state.generation_defaults,
        kv_window,
        prompt_tokens.len(),
    );
    let params = params.with_default_stops(&state.generation_defaults.stop);
    let ends = params
        .rules
        .end_tokens(state.eos_token_id, &state.eos_token_ids_extra);
    let rules = TokenRules::new(&params.rules, &state.tokenizer, &ends);
    let skip_special = !params.rules.keep_special_tokens;
    let device = state.device.clone();

    let mut logits_processor =
        LogitsProcessor::from_sampling(seed, build_sampling_from(temperature, top_p, top_k));
    logits_processor.set_logit_bias(params.logit_bias.clone());
    logits_processor.set_top_logprobs(params.top_logprobs);
    let mut logprob_acc: Vec<TokenLogprob> = Vec::new();
    state
        .model
        .set_early_exit_threshold(params.early_exit_threshold);

    // The request says once that its decode replays no recorded graph, and why.
    let cause = match grammar.as_ref() {
        Some(Grammar::Calls(_)) => "the call grammar of its tools",
        Some(Grammar::Whole(_)) => "a grammar",
        None => params
            .rules
            .sequential_cause()
            .or(params.grammar.as_ref().map(|_| "a grammar"))
            .unwrap_or("its rules"),
    };
    info!(
        "🎞️  CUDA graph capture: OFF for this request - {cause} sends it to the sequential path, one eager forward per token"
    );
    // The graphs kept from the last request go, with the buffers they read: this path's
    // single-token forwards would read their frozen rope values.
    #[cfg(feature = "gpu")]
    state.kept_graphs.clear();
    state.model.note_graphs_kept(None);
    state.model.invalidate_graph_state();
    state.exact_prefill = None;

    // An image, a prefix kept to itself or adapters write rows no other prompt shares.
    let shares_rows = super::handover::prompt_is_text_alone(state, false)
        && params.rules.cache_salt.is_none()
        && params.rules.adapters.is_empty();
    let scope = params.cache_scope;
    let reused = if shares_rows {
        let added = state.tokenizer.get_added_tokens_decoder();
        let start = kv_reuse_start(
            state.model.as_mut(),
            resident.sessions,
            &state.name,
            &prompt_tokens,
            false,
            resident.kv_disk.map(|d| d.as_ref()),
            &|t| added.contains_key(&t),
            config.fidelity.shifts_context(),
            scope,
        );
        let start = honest_reuse_start(state.model.as_mut(), start, &prompt_tokens);
        // The entry claims no row the trim removed, whatever becomes of this request.
        if let Some(sess) = resident
            .sessions
            .blocking_lock()
            .get_mut(GLOBAL_PROMPT_CACHE_KEY)
        {
            sess.tokens.truncate(start);
            sess.kv_len = start;
        }
        start
    } else {
        resident.sessions.blocking_lock().clear();
        state.model.reset_kv_from(0);
        0
    };
    // Where the prompt stops being the same in the conversation's next turn: a model that
    // cannot rewind its state keeps the state there.
    let boundary = params
        .stable_prefix
        .filter(|_| shares_rows)
        .and_then(|bytes| {
            stable_prefix_tokens(&state.tokenizer, &encoding, bytes, prompt_tokens.len())
        });
    state.model.set_prefix_boundary(boundary);

    let prefill_start = std::time::Instant::now();
    // An image is prefilled with the prompt as the other paths prefill it.
    // `media` counts the rows it takes beyond the prompt's tokens.
    // `pos` is the rotary position of the next token.
    let qwen35_items = std::mem::take(&mut state.qwen35_vision);
    let pixtral = state
        .image_embeds
        .clone()
        .filter(|_| state.model.is_pixtral_vision());
    let prepended = state
        .image_embeds
        .clone()
        .filter(|_| state.model.is_vision_model());
    let (mut logits, mut pos, media) = if !qwen35_items.is_empty() {
        let (lg, next_pos) =
            state
                .model
                .forward_qwen35_vision(&prompt_tokens, &qwen35_items, &device)?;
        (lg, next_pos, qwen35_vision_extra_kv(&qwen35_items))
    } else if let Some(embeds) = pixtral {
        let (lg, total) = state
            .model
            .forward_pixtral_spliced(&prompt_tokens, &embeds, &device)?;
        (lg, total, total.saturating_sub(prompt_tokens.len()))
    } else if let Some(embeds) = prepended {
        let x = Tensor::new(prompt_tokens.as_slice(), &device)?.unsqueeze(0)?;
        let bos = Tensor::new(&[state.eos_token_id], &device)?.unsqueeze(0)?;
        let lg = state.model.forward_with_img(&bos, &x, &embeds)?;
        let rows = 1 + embeds.dim(1)?;
        (lg, prompt_tokens.len() + rows, rows)
    } else if let Some(lg) = if shares_rows {
        state.model.try_restore_prefix(&prompt_tokens)?
    } else {
        None
    } {
        (lg, prompt_tokens.len(), 0)
    } else {
        let lg = prefill_from(state, &prompt_tokens, reused, resident.sessions)?;
        if shares_rows {
            state.model.set_cache_scope(scope);
            state.model.snapshot_prefix(&prompt_tokens, &lg)?;
        }
        (lg, prompt_tokens.len(), 0)
    };
    let prompt_eval_duration = prefill_start.elapsed().as_nanos() as u64;
    // A conversation state restored from an earlier turn is prompt not read again.
    let cached = if shares_rows {
        reused.max(state.model.prefix_covered())
    } else {
        0
    };

    let mut recent_tokens: Vec<u32> = prompt_tokens.clone();
    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut stop_tracker = StopTracker::new(&params.stop_sequences);
    let mut detok = StreamDetokenizer::default();
    let mut finish = FinishReason::MaxTokens;
    let decode_start = std::time::Instant::now();

    while generated.len() < max_tokens {
        crate::request_metrics::note_decoded(generated.len());
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            finish = FinishReason::Disconnect;
            break;
        }
        let row = logits.to_device(&Device::Cpu)?.squeeze(0)?;
        let mut row = apply_repeat_penalty(&row, &recent_tokens, repeat_penalty, repeat_last_n)?
            .to_dtype(crate::tensor::DType::F32)?
            .to_vec1::<f32>()?;
        match grammar.as_mut() {
            Some(Grammar::Whole(c)) => {
                let res = c.compute_mask().map_err(|e| anyhow!("compute_mask: {e}"))?;
                if res.is_stop() {
                    debug!("Grammar reached stop state at step {}", generated.len());
                    finish = FinishReason::Grammar;
                    break;
                }
                if let Some(mask) = res.sample_mask.as_ref() {
                    for (i, l) in row.iter_mut().enumerate() {
                        if !mask.is_allowed(i as u32) {
                            *l = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            Some(Grammar::Calls(g)) => g.mask(&mut row)?,
            None => {}
        }
        rules
            .apply(&mut row, &generated, temperature)
            .map_err(|e| anyhow!(e))?;
        let next_token = logits_processor.sample_logits(row)?;
        record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
        let grammar_done = match grammar.as_mut() {
            Some(Grammar::Whole(c)) => {
                c.commit_token(Some(next_token))
                    .map_err(|e| anyhow!("commit_token: {e}"))?
                    .stop
            }
            _ => false,
        };
        // An end token ends the generation and is not part of its text.
        if ends.contains(&next_token) {
            finish = FinishReason::Eos;
            break;
        }
        generated.push(next_token);
        recent_tokens.push(next_token);
        // The draw of an end token is not a token written: only a written token's entry goes out.
        for lp in logprob_acc.drain(..) {
            (out.logprob)(lp);
        }

        let piece = detok.step(&state.tokenizer, &generated, skip_special);
        if let Some(Grammar::Calls(g)) = grammar.as_mut() {
            g.advance(next_token, &piece);
        }
        let stopped = stop_tracker.is_active()
            && stop_tracker.push_and_check(&piece, &params.stop_sequences)
            && rules.may_end(generated.len());
        if !piece.is_empty() && !(out.text)(piece) {
            finish = FinishReason::Disconnect;
            break;
        }
        if stopped {
            finish = FinishReason::StopSequence(stop_tracker.matched().unwrap_or_default().into());
            break;
        }
        if grammar_done {
            debug!("Grammar committed final token; stopping");
            finish = FinishReason::Grammar;
            break;
        }
        if generated.len() >= max_tokens {
            break;
        }
        let x = Tensor::new(&[next_token], &device)?.unsqueeze(0)?;
        logits = state.forward(&x, pos)?;
        pos += 1;
    }
    // The decode's last step has run: the model reads what it took of the cards.
    state.model.finish_decode();
    let tail = detok.finish(&state.tokenizer, &generated, skip_special);
    if !tail.is_empty() {
        (out.text)(tail);
    }

    let eval_duration = decode_start.elapsed().as_nanos() as u64;
    let text = state
        .tokenizer
        .decode(&generated, skip_special)
        .map_err(|e| anyhow!("decode: {e}"))?;
    let mut tokens = prompt_tokens.clone();
    tokens.extend_from_slice(&generated);
    if shares_rows {
        leave_resident(state, &resident, tokens.clone(), pos, scope);
    }
    Ok(GenerationResult {
        text,
        tokens,
        prompt_eval_count: prompt_eval_positions(prompt_tokens.len(), cached, media),
        prompt_eval_duration,
        eval_count: generated.len() as u64,
        eval_duration,
        cached_prompt_tokens: cached as u64,
        finish_reason: finish,
        logprobs: Vec::new(),
    })
}

/// The logits after the prompt's tokens from `start` on, read onto the `start` rows the
/// resident KV holds. A resident KV shorter than its record is dropped and the whole prompt
/// read.
fn prefill_from(
    state: &mut LoadedModelState,
    prompt_tokens: &[u32],
    start: usize,
    sessions: &Arc<Mutex<HashMap<String, SessionState>>>,
) -> AnyResult<Tensor> {
    let device = state.device.clone();
    let x = Tensor::new(&prompt_tokens[start..], &device)?.unsqueeze(0)?;
    match state.model.forward_prefill_chunked(&x, start) {
        Ok(lg) => Ok(lg),
        Err(e) if start > 0 && is_resume_length_mismatch(&e) => {
            warn!(
                "prompt cache: resuming at {start} did not fit the resident KV ({e}) - \
                 prefilling the whole prompt instead"
            );
            sessions.blocking_lock().remove(GLOBAL_PROMPT_CACHE_KEY);
            state.model.trim_kv(0);
            let full = Tensor::new(prompt_tokens, &device)?.unsqueeze(0)?;
            Ok(state.model.forward_prefill_chunked(&full, 0)?)
        }
        Err(e) => Err(e.into()),
    }
}

/// Records `tokens`, of which the KV holds the first `kv_len` rows, as the resident sequence
/// the next request reuses, as the other paths record theirs.
fn leave_resident(
    state: &mut LoadedModelState,
    resident: &Resident<'_>,
    tokens: Vec<u32>,
    kv_len: usize,
    scope: crate::inference::engine::cache_scope::CacheScope,
) {
    resident.sessions.blocking_lock().insert(
        GLOBAL_PROMPT_CACHE_KEY.to_string(),
        SessionState {
            tokens: tokens.clone(),
            model_name: state.name.clone(),
            image_hash: None,
            image_prefix_len: 0,
            kv_len,
            scope,
        },
    );
    state.model.set_cache_scope(scope);
    if state.model.snapshot_leaves_the_cards() {
        return;
    }
    match state.model.snapshot_kv(tokens.clone(), kv_len) {
        Err(e) => warn!("kv snapshot skipped: {e}"),
        Ok(()) => {
            if let Some(store) = resident.kv_disk.cloned() {
                spawn_persist(resident.model_state.clone(), store, tokens, scope);
            }
        }
    }
}

/// The figures of a finished sequential generation, for the request metrics and the request's
/// probe. This path does not speculate.
fn record_figures(
    model_id: &str,
    queue_s: f64,
    r: &GenerationResult,
    state: &LoadedModelState,
    probe: Option<&crate::request_metrics::RequestProbe>,
) {
    crate::request_metrics::record_outcome(
        model_id,
        probe,
        crate::request_metrics::RequestOutcome {
            figures: crate::request_metrics::RequestFigures {
                queue_s,
                prefill_s: r.prompt_eval_duration as f64 / 1e9,
                decode_s: r.eval_duration as f64 / 1e9,
                prompt_tokens: r.prompt_eval_count + r.cached_prompt_tokens,
                cached_prompt_tokens: r.cached_prompt_tokens,
                generated_tokens: r.eval_count,
            },
            kv: crate::request_metrics::KvPlace::of(
                state.model.kv_len(),
                state.model.kv_capacity(),
            ),
            ..Default::default()
        },
    );
}

impl LlmEngine {
    /// A whole generation on the sequential path.
    pub(super) async fn generate_sequential(
        &self,
        prompt: String,
        params: GenerationParams,
    ) -> Result<GenerationResult, Box<dyn std::error::Error>> {
        let model_state = self.model_state.clone();
        let sessions = self.sessions.clone();
        let kv_disk = self.kv_disk.clone();
        let config = self.config.clone();
        let pace = self.pace.clone();
        let answer_tokens = self.answer_tokens(params.max_tokens);
        let cancel = params.cancel.clone().unwrap_or_default();
        let probe = params.probe.clone();
        let arrived = std::time::Instant::now();
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<GenerationResult> {
            let _prefill =
                crate::request_metrics::bind_prefill(probe.clone(), Some(cancel.clone()));
            let mut guard = model_state.blocking_lock();
            let queue_s = arrived.elapsed().as_secs_f64();
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("Model not loaded. Load a model first."))?;
            let mut logprobs = Vec::new();
            let mut result = decode_sequential(
                state,
                &config,
                &prompt,
                params,
                &cancel,
                Resident {
                    sessions: &sessions,
                    kv_disk: kv_disk.as_ref(),
                    model_state: &model_state,
                    pace: &pace,
                    answer_tokens,
                },
                Outlet {
                    text: &mut |_| true,
                    logprob: &mut |lp| logprobs.push(lp),
                },
            )?;
            result.logprobs = logprobs;
            record_figures(&config.model_id, queue_s, &result, state, probe.as_deref());
            Ok(result)
        })
        .await;
        match inner {
            Ok(Ok(r)) => Ok(r),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// A generation on the sequential path, its text sent as it is written. A dropped receiver
    /// ends it at the next token; the finished generation's figures go to the stream slot.
    pub(super) async fn generate_stream_sequential(
        &self,
        prompt: String,
        params: GenerationParams,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<String, String>>, Box<dyn std::error::Error>>
    {
        if self.model_state.lock().await.is_none() {
            return Err("Model not loaded.".into());
        }
        let model_state = self.model_state.clone();
        let sessions = self.sessions.clone();
        let kv_disk = self.kv_disk.clone();
        let config = self.config.clone();
        let pace = self.pace.clone();
        let answer_tokens = self.answer_tokens(params.max_tokens);
        let drawn_logprobs = params.drawn_logprobs.clone();
        let stats_slot = self.stream_stats_slot();
        let cancel = params.cancel.clone().unwrap_or_default();
        let probe = params.probe.clone();
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, String>>(64);
        let arrived = std::time::Instant::now();
        std::thread::spawn(move || {
            let _prefill =
                crate::request_metrics::bind_prefill(probe.clone(), Some(cancel.clone()));
            let mut guard = model_state.blocking_lock();
            let queue_s = arrived.elapsed().as_secs_f64();
            let Some(state) = guard.as_mut() else {
                let _ = tx.blocking_send(Err("Model not loaded".to_string()));
                return;
            };
            let run = decode_sequential(
                state,
                &config,
                &prompt,
                params,
                &cancel,
                Resident {
                    sessions: &sessions,
                    kv_disk: kv_disk.as_ref(),
                    model_state: &model_state,
                    pace: &pace,
                    answer_tokens,
                },
                Outlet {
                    text: &mut |piece| tx.blocking_send(Ok(piece)).is_ok(),
                    logprob: &mut |lp| drawn_logprobs.append(&mut vec![lp]),
                },
            );
            match run {
                Ok(r) => {
                    record_figures(&config.model_id, queue_s, &r, state, probe.as_deref());
                    if let Ok(mut slot) = stats_slot.lock() {
                        *slot = Some(StreamStats {
                            eval_count: r.eval_count,
                            eval_duration_ns: r.eval_duration,
                            prompt_eval_count: r.prompt_eval_count,
                            prompt_eval_duration_ns: r.prompt_eval_duration,
                            total_duration_ns: arrived.elapsed().as_nanos() as u64,
                            cached_prompt_tokens: r.cached_prompt_tokens,
                            finish_reason: r.finish_reason,
                            context_tokens: r.tokens,
                        });
                    }
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(e.to_string()));
                }
            }
        });
        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::super::block_draft_tests::{engine_of, params, tokenizer};
    use super::*;
    use crate::inference::generic_transformer::block_draft_tests::{generic_of, toy_files};

    /// The band layout of the small file.
    const LAYOUT: (&[u32], &[u32], &[u32]) = (&[0, 2, 0], &[1], &[1]);

    /// An engine holding the small generic model, whose vocabulary opens a turn with `t1`.
    async fn engine() -> LlmEngine {
        let (file, _) = toy_files(LAYOUT, false);
        let (engine, _) = engine_of(generic_of(file)).await;
        let mut marked = tokenizer();
        marked.add_special_tokens(&[tokenizers::AddedToken::from("t1", true)]);
        if let Some(state) = engine.model_state.lock().await.as_mut() {
            state.tokenizer = std::sync::Arc::new(marked);
        }
        engine
    }

    /// Parameters that take the sequential path.
    fn sequential(new: usize) -> GenerationParams {
        let mut p = params(new);
        p.rules.keep_special_tokens = true;
        assert!(p.rules.decodes_sequentially());
        p
    }

    /// A request on the sequential path reads only what its prompt does not share with the
    /// sequence the request before it left, and answers as a cold read of the whole prompt does.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_sequential_request_reuses_the_prefix_it_shares() {
        let first = "t5 t9 t2 t7 t1 t4 t6 t8 t3";
        let second = format!("{first} t11 t12 t1 t13 t14");
        let new = 6;
        let warm_engine = engine().await;
        let opened = warm_engine.generate(first, sequential(new)).await.unwrap();
        assert_eq!(opened.cached_prompt_tokens, 0, "nothing was resident");
        let warm = warm_engine
            .generate(&second, sequential(new))
            .await
            .unwrap();
        let cold = engine()
            .await
            .generate(&second, sequential(new))
            .await
            .unwrap();
        assert!(warm.cached_prompt_tokens > 0, "the shared prefix is reused");
        assert_eq!(
            warm.prompt_eval_count + warm.cached_prompt_tokens,
            cold.prompt_eval_count,
            "every prompt token is read or reused"
        );
        assert_eq!(warm.tokens, cold.tokens, "the answer of a cold read");
    }
}
