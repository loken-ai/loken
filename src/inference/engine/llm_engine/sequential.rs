//! The sequential decode path: one forward per token, every row masked before its draw.
//!
//! A request decodes here when its draw reads more than one row of logits can tell the fast
//! paths: a grammar, the tokens it already wrote (banned words, a minimum length), a mask over
//! the whole row (an allowed list, a probability floor), the special tokens kept in its text,
//! or a prefix it keeps to itself. No prompt-lookup drafts.
//! Each step runs through the recorded step graph the stream path records, when the request
//! may record it, and the row it leaves is masked and drawn on the host.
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
    /// What a routing ask reads of the caches.
    held_view: &'a super::stream::HeldSlot,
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
    // The caches take the answer's tokens beside the prompt, as on the streaming path.
    state.model.set_answer_tokens(resident.answer_tokens);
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

    // What sends the request to this path, said once with what the path does.
    let cause = match grammar.as_ref() {
        Some(Grammar::Calls(_)) => "the call grammar of its tools",
        Some(Grammar::Whole(_)) => "a grammar",
        None => params
            .rules
            .sequential_cause()
            .or(params.grammar.as_ref().map(|_| "a grammar"))
            .unwrap_or("its rules"),
    };
    // The graphs kept from the last request wait for the decode while nothing they read moved.
    super::step_graph::hold_kept_graphs(state);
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
    let spliced = !qwen35_items.is_empty();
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

    // A spliced image leaves the rotary position behind the cache, where a recorded step
    // places its token.
    let rope_behind =
        super::generate::rope_runs_behind_cache(spliced, Some(pos), state.model.kv_len());
    #[cfg(feature = "gpu")]
    let mut step_graph = {
        let refused = if rope_behind {
            Some("the image left the rotary position behind the cache")
        } else if !params.rules.adapters.is_empty() {
            Some("it selects adapters")
        } else {
            None
        };
        super::step_graph::StepGraph::open(state, &device, refused)
    };
    #[cfg(feature = "gpu")]
    let replays = step_graph.replays();
    #[cfg(not(feature = "gpu"))]
    let replays = {
        let _ = rope_behind;
        false
    };
    let how = match replays {
        true => "each step goes through the step graph, its row masked and drawn on the host",
        false => "one eager forward per token",
    };
    info!("🎞️  {cause} sends this request to the sequential path: {how}");

    let mut recent_tokens: Vec<u32> = prompt_tokens.clone();
    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut stop_tracker = StopTracker::new(&params.stop_sequences);
    let mut detok = StreamDetokenizer::default();
    let mut finish = FinishReason::MaxTokens;
    let decode_start = std::time::Instant::now();
    // A decoded step whose logits are not finite is read again once a request.
    let mut read_again = false;

    while generated.len() < max_tokens {
        crate::request_metrics::note_decoded(generated.len());
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            finish = FinishReason::Disconnect;
            break;
        }
        // MEMORY: bounded by 1 row of logits.
        let row = logits.to_device(&Device::Cpu)?.squeeze(0)?;
        let mut row = apply_repeat_penalty(&row, &recent_tokens, repeat_penalty, repeat_last_n)?
            .to_dtype(crate::tensor::DType::F32)?
            .to_vec1::<f32>()?;
        // A NaN or a positive infinite logit leaves the draw no weight to read.
        // The step is then read again without its recording, from a state of known origin.
        // The rows of a prompt with media are not tokens to read again.
        if !generated.is_empty()
            && !read_again
            && pos == recent_tokens.len()
            && row.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
        {
            read_again = true;
            #[cfg(feature = "gpu")]
            step_graph.give_up(&mut state.model);
            if let Some(again) = read_step_again(state, &recent_tokens)? {
                logits = again;
                continue;
            }
        }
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
        #[cfg(feature = "gpu")]
        let stepped = step(state, &mut step_graph, next_token, &mut pos);
        #[cfg(not(feature = "gpu"))]
        let stepped = step(state, next_token, &mut pos);
        logits = stepped?;
    }
    // The decode's last step has run: the model reads what it took of the cards.
    state.model.finish_decode();
    #[cfg(feature = "gpu")]
    step_graph.finish(state, true);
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
    // A routing ask reads what this request leaves in the caches.
    let sessions = resident.sessions.blocking_lock();
    super::stream::refresh_held_view(
        resident.held_view,
        state,
        sessions.get(GLOBAL_PROMPT_CACHE_KEY),
    );
    drop(sessions);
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

/// The logits of the last of `inputs`, the tokens a decode has read, read again without a
/// recorded step.
/// The model takes back the longest state it kept for `inputs` but the last, and reads the
/// rest of them; without such a state it starts its cache cold and reads them from the start.
/// The last token then runs eagerly, the output of each layer checked: the first that is not
/// finite is reported with its position, once.
/// `None` when the cache of the model cannot start cold.
fn read_step_again(state: &mut LoadedModelState, inputs: &[u32]) -> AnyResult<Option<Tensor>> {
    let (&last, head) = inputs
        .split_last()
        .ok_or_else(|| anyhow!("a step read again has a token"))?;
    let at = head.len();
    let device = state.device.clone();
    state.model.set_prefix_boundary(None);
    if state.model.try_restore_prefix(head)?.is_none() {
        state.model.reset_kv_from(0);
        if state.model.kv_len().is_some_and(|n| n > 0) {
            warn!(
                "the step at position {at} gave logits that are not finite; the model cannot \
                 read it again"
            );
            return Ok(None);
        }
        let x = Tensor::new(head, &device)?.unsqueeze(0)?;
        state.model.forward_prefill_chunked(&x, 0)?;
    }
    let scan = crate::inference::generic_transformer::hetero::NonFiniteScan::begin();
    let x = Tensor::new(&[last], &device)?.unsqueeze(0)?;
    let logits = state.forward(&x, at)?;
    let found = scan
        .finding()
        .map_or("every layer's output is finite".to_string(), |stage| {
            format!("the first output that is not finite is at {stage}")
        });
    warn!(
        "the step at position {at} gave logits that are not finite and was read again eagerly: \
         {found}"
    );
    Ok(Some(logits))
}

/// The logits after `token` at `*pos`, which moves past it.
/// The step runs through the recorded step when the request replays it, eagerly otherwise.
fn step(
    state: &mut LoadedModelState,
    #[cfg(feature = "gpu")] graph: &mut super::step_graph::StepGraph,
    token: u32,
    pos: &mut usize,
) -> AnyResult<Tensor> {
    #[cfg(feature = "gpu")]
    {
        if graph.replays() {
            let x = Tensor::new(&[token], &Device::Cpu)?.unsqueeze(0)?;
            if let super::step_graph::Stepped::Logits(logits) =
                graph.step(&mut state.model, &x, pos)?
            {
                return Ok(logits);
            }
        }
        graph.before_eager(&mut state.model, *pos);
    }
    let x = Tensor::new(&[token], &state.device)?.unsqueeze(0)?;
    let logits = state.forward(&x, *pos)?;
    *pos += 1;
    Ok(logits)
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
        let held_view = self.held_view.clone();
        let kv_disk = self.kv_disk.clone();
        let config = self.config.clone();
        let pace = self.pace.clone();
        let answer_tokens = self.answer_tokens(params.max_tokens);
        let cancel = params.cancel.clone().unwrap_or_default();
        let probe = params.probe.clone();
        let arrived = std::time::Instant::now();
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<GenerationResult> {
            let _notes = crate::inference::place::vram_manager::notes_of(&config.model_id);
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
                    held_view: &held_view,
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
        let held_view = self.held_view.clone();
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
        let on_panic = super::stream::EndsOnPanic::new(tx.clone(), Some(model_state.clone()));
        std::thread::spawn(move || {
            let _on_panic = on_panic;
            let _notes = crate::inference::place::vram_manager::notes_of(&config.model_id);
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
                    held_view: &held_view,
                },
                Outlet {
                    text: &mut |piece| tx.blocking_send(Ok(piece)).is_ok(),
                    logprob: &mut |lp| drawn_logprobs.append(&mut vec![lp]),
                },
            );
            match run {
                Ok(r) => {
                    record_figures(&config.model_id, queue_s, &r, state, probe.as_deref());
                    stats_slot.publish(
                        probe.as_ref(),
                        StreamStats {
                            eval_count: r.eval_count,
                            eval_duration_ns: r.eval_duration,
                            prompt_eval_count: r.prompt_eval_count,
                            prompt_eval_duration_ns: r.prompt_eval_duration,
                            total_duration_ns: arrived.elapsed().as_nanos() as u64,
                            cached_prompt_tokens: r.cached_prompt_tokens,
                            finish_reason: r.finish_reason,
                            context_tokens: r.tokens,
                        },
                    );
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

    /// The prompt of the card tests, past the indexer's budget of the qwen4exp toy.
    #[cfg(feature = "gpu")]
    const CARD_PROMPT: [u32; 20] = [
        5, 9, 2, 7, 1, 4, 6, 8, 3, 11, 12, 1, 13, 14, 10, 15, 2, 9, 4, 6,
    ];

    /// Tokens each card request writes: the warm-up, the recording, its checks and replays.
    #[cfg(feature = "gpu")]
    const CARD_NEW: usize = 12;

    /// The decode token from which a row comes from a replay no eager run checks: the warm-up,
    /// the recording and the checks of a first recording come before it.
    #[cfg(feature = "gpu")]
    const GRAPH_CHECKED: usize = 2 + super::super::decode::GRAPH_VALIDATIONS;

    /// A model of the card tests on card 0.
    #[cfg(feature = "gpu")]
    struct CardModel {
        /// A new copy of the model on card 0.
        load: Box<dyn Fn() -> crate::inference::generic_transformer::GenericHeteroTransformer>,
        /// The tokens of its vocabulary.
        vocab: usize,
    }

    #[cfg(feature = "gpu")]
    impl CardModel {
        /// The qwen4exp toy, which decodes through recurrent, indexed and n-gram layers.
        fn qwen4exp() -> Self {
            use crate::inference::generic_transformer::wide_tests::{toy_on, toy_vocab};
            Self {
                load: Box::new(|| toy_on(Some(0))),
                vocab: toy_vocab(),
            }
        }

        /// The small hybrid of short convolutions and attention, its caches in Q8_0.
        fn hybrid(file: std::sync::Arc<super::super::rerun_tests::File>) -> Self {
            Self {
                load: Box::new(move || {
                    let card = Device::new_cuda(0).expect("card 0");
                    file.load_with(Some(card), super::super::KvQuant::Q8).0
                }),
                vocab: crate::inference::generic_transformer::state_cache_tests::VOCAB,
            }
        }

        /// The dense llama of 2 blocks in `dir`, its caches in Q8_0, whose step a card records.
        fn dense(dir: std::path::PathBuf) -> Self {
            use super::super::multi_model_card_tests::{BLOCKS, VOCAB};
            Self {
                load: Box::new(move || {
                    use crate::inference::place::layer_executor::HeteroPlan;
                    let g =
                        crate::tensor::quantized::gguf_file::open_mapped(dir.join("model.gguf"))
                            .unwrap();
                    let bytes = g.mmap.clone();
                    let card = Device::new_cuda(0).expect("card 0");
                    crate::inference::generic_transformer::GenericHeteroTransformer::from_gguf_with_kv_quant(
                        g.content,
                        &bytes[..],
                        &std::collections::HashMap::from([(0, card)]),
                        &HeteroPlan::forced_gpu(BLOCKS, BLOCKS, 0),
                        super::super::KvQuant::Q8,
                        None,
                    )
                    .unwrap()
                }),
                vocab: VOCAB,
            }
        }

        /// A token the model never writes.
        fn no_token(&self) -> u32 {
            self.vocab as u32 + 1
        }

        /// An engine holding the model, its word `t{i}` token `i`, a turn opened with `t1`, its
        /// end token `end`.
        async fn engine(&self, end: u32) -> LlmEngine {
            use super::super::block_draft_tests::tokenizer_of;
            // The decisions on the step's recording are printed with the result.
            let _ = tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_test_writer()
                .try_init();
            let (engine, _) = engine_of((self.load)()).await;
            // A grammar reads the bytes of each word through the tokenizer's decoder.
            let mut words = tokenizer_of(self.vocab);
            words.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
            words.add_special_tokens(&[tokenizers::AddedToken::from("t1", true).single_word(true)]);
            if let Some(state) = engine.model_state.lock().await.as_mut() {
                state.tokenizer = std::sync::Arc::new(words);
                state.vocab_size = self.vocab;
                state.eos_token_id = end;
            }
            engine
        }

        /// The greedy tokens an eager decode of the model writes after `prompt`, one forward per
        /// token, `end` held back while fewer than `min_tokens` are written.
        fn eager_tokens(
            &self,
            prompt: &[u32],
            new: usize,
            end: u32,
            min_tokens: usize,
        ) -> Vec<u32> {
            use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
            let mut b = GenericBackend((self.load)());
            let x = Tensor::new(prompt, &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            let mut logits = b.forward_prefill_chunked(&x, 0).unwrap();
            let mut out = Vec::new();
            loop {
                let mut row = logits
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_dtype(crate::tensor::DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                if out.len() < min_tokens {
                    if let Some(l) = row.get_mut(end as usize) {
                        *l = f32::NEG_INFINITY;
                    }
                }
                let next = row
                    .iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |best, (i, &l)| {
                        if l > best.1 {
                            (i, l)
                        } else {
                            best
                        }
                    })
                    .0 as u32;
                if next == end {
                    break;
                }
                out.push(next);
                if out.len() >= new {
                    break;
                }
                let x = Tensor::new(&[next], &Device::Cpu)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                logits = b.forward(&x, prompt.len() + out.len() - 1).unwrap();
            }
            out
        }
    }

    /// `tokens` as the words of the card models' tokenizer.
    #[cfg(feature = "gpu")]
    fn words(tokens: &[u32]) -> String {
        tokens
            .iter()
            .map(|t| format!("t{t}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The step the engine's model keeps for the next request, with the model's graph
    /// generation, while the two agree.
    #[cfg(feature = "gpu")]
    async fn kept_step(engine: &LlmEngine) -> Option<(Tensor, Option<(u64, u64)>)> {
        let guard = engine.model_state.lock().await;
        let state = guard.as_ref()?;
        let now = state.model.graph_generation();
        if !state.kept_graphs.current(now) {
            return None;
        }
        let (_, logits) = state.kept_graphs.held()?.step.as_ref()?;
        Some((logits.clone(), now))
    }

    /// A request of `model` held to the call grammar of a tool writes the tokens of the eager
    /// decode, and keeps its recorded step when `records`.
    #[cfg(feature = "gpu")]
    async fn call_grammar_request(model: &CardModel, records: bool) {
        use crate::api::tool_calls::ToolFormat;
        let tools: Vec<crate::api::Tool> = serde_json::from_value(serde_json::json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }}}
        ]))
        .unwrap();
        let end = model.no_token();
        let want = model.eager_tokens(&CARD_PROMPT, CARD_NEW, end, 0);
        let engine = model.engine(end).await;
        let mut p = params(CARD_NEW);
        let spec = crate::api::tool_grammar::lazy_tool_spec(ToolFormat::Hermes, &tools, false)
            .expect("a call grammar for the tool");
        p.grammar = Some(spec.to_spec());
        let got = engine.generate(&words(&CARD_PROMPT), p).await.unwrap();
        assert_eq!(
            &got.tokens[CARD_PROMPT.len()..],
            &want[..],
            "the eager tokens"
        );
        if records {
            assert!(
                kept_step(&engine).await.is_some(),
                "the step was recorded, every check of its replays held, and it is kept"
            );
        }
    }

    /// A request of `model` held to the call grammar of a tool, whose replayed step at position
    /// `at` gives logits that are not a number, writes the tokens of the eager decode: the step
    /// is read again eagerly and the request goes on.
    /// Whether a replayed step at `at` gave those logits.
    #[cfg(feature = "gpu")]
    async fn poisoned_step_request(model: &CardModel, at: usize) -> bool {
        use super::super::step_graph::POISON_REPLAY_AT;
        use crate::api::tool_calls::ToolFormat;
        let tools: Vec<crate::api::Tool> = serde_json::from_value(serde_json::json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }}}
        ]))
        .unwrap();
        let end = model.no_token();
        let want = model.eager_tokens(&CARD_PROMPT, CARD_NEW, end, 0);
        let engine = model.engine(end).await;
        let mut p = params(CARD_NEW);
        let spec = crate::api::tool_grammar::lazy_tool_spec(ToolFormat::Hermes, &tools, false)
            .expect("a call grammar for the tool");
        p.grammar = Some(spec.to_spec());
        *POISON_REPLAY_AT.lock().unwrap() = Some(at);
        let got = engine.generate(&words(&CARD_PROMPT), p).await;
        let poisoned = POISON_REPLAY_AT.lock().unwrap().take().is_none();
        let got = got.unwrap_or_else(|e| panic!("the request failed: {e}"));
        assert_eq!(
            &got.tokens[CARD_PROMPT.len()..],
            &want[..],
            "the eager tokens"
        );
        poisoned
    }

    /// A request of `model` with a minimum length writes the tokens of the eager decode: the
    /// minimum holds the end token back on a replayed row as on an eager one.
    /// The recorded step is kept when `records`.
    #[cfg(feature = "gpu")]
    async fn minimum_length_request(model: &CardModel, records: bool) {
        let free = model.eager_tokens(&CARD_PROMPT, CARD_NEW, model.no_token(), 0);
        // The end token is the free decode's first new token once its step replays unchecked.
        let at = (GRAPH_CHECKED..CARD_NEW)
            .find(|&i| !free[..i].contains(&free[i]))
            .expect("a token the free decode writes for the first time once it replays");
        let end = free[at];
        let want = model.eager_tokens(&CARD_PROMPT, CARD_NEW, end, CARD_NEW);
        assert_ne!(want, free, "the minimum length changes the answer");
        let engine = model.engine(end).await;
        let mut p = params(CARD_NEW);
        p.rules.min_tokens = CARD_NEW;
        assert!(p.rules.decodes_sequentially());
        let got = engine.generate(&words(&CARD_PROMPT), p).await.unwrap();
        assert_eq!(
            &got.tokens[CARD_PROMPT.len()..],
            &want[..],
            "the eager tokens"
        );
        if records {
            assert!(
                kept_step(&engine).await.is_some(),
                "the step was recorded, every check of its replays held, and it is kept"
            );
        }
    }

    /// On a card, a request held to a call grammar records its step, replays it, and writes the
    /// tokens of the eager decode.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_a_request_held_to_a_call_grammar_replays_its_step() {
        use super::super::multi_model_card_tests::{model_on_disk, NARROW};
        let dir = model_on_disk(NARROW);
        call_grammar_request(&CardModel::dense(dir.clone()), true).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// On a card, a request with a minimum length records its step, replays it, and writes the
    /// tokens of the eager decode.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_a_request_with_a_minimum_length_replays_its_step() {
        use super::super::multi_model_card_tests::{model_on_disk, NARROW};
        let dir = model_on_disk(NARROW);
        minimum_length_request(&CardModel::dense(dir.clone()), true).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// On a card, a model with recurrent states writes the tokens of the eager decode for a
    /// request held to a call grammar and for one with a minimum length, whether its step
    /// records and replays or not: the qwen4exp toy through its recurrent, indexed and n-gram
    /// layers, the hybrid through its short convolutions.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_a_recurrent_model_writes_the_eager_tokens_on_the_sequential_path() {
        let file = std::sync::Arc::new(super::super::rerun_tests::File::new("seq-recurrent"));
        for model in [CardModel::qwen4exp(), CardModel::hybrid(file)] {
            call_grammar_request(&model, false).await;
            minimum_length_request(&model, false).await;
        }
    }

    /// On a card, a replayed step whose logits are not a number is read again eagerly: the
    /// request writes the tokens of the eager decode instead of failing, for the dense llama
    /// whose step records and for the qwen4exp toy through its recurrent, indexed and n-gram
    /// layers.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_a_replayed_step_that_is_not_finite_is_read_again_eagerly() {
        use super::super::multi_model_card_tests::{model_on_disk, NARROW};
        let at = CARD_PROMPT.len() + GRAPH_CHECKED + 2;
        let dir = model_on_disk(NARROW);
        let poisoned = poisoned_step_request(&CardModel::dense(dir.clone()), at).await;
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            poisoned,
            "the replayed step gave logits that are not a number"
        );
        poisoned_step_request(&CardModel::qwen4exp(), at).await;
    }

    /// On a card, the step a plain request kept is replayed by the sequential request that reads
    /// its text on, and kept again: nothing the step reads moved.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_the_step_a_plain_request_kept_survives_a_sequential_request() {
        use super::super::multi_model_card_tests::{model_on_disk, NARROW};
        let dir = model_on_disk(NARROW);
        let model = CardModel::dense(dir.clone());
        let engine = model.engine(model.no_token()).await;
        let first = engine
            .generate(&words(&CARD_PROMPT), params(CARD_NEW))
            .await
            .unwrap();
        let (kept, recorded_at) = kept_step(&engine)
            .await
            .expect("the plain request kept its step");
        let want = model.eager_tokens(&first.tokens, CARD_NEW, model.no_token(), 0);
        let got = engine
            .generate(&words(&first.tokens), sequential(CARD_NEW))
            .await
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            got.cached_prompt_tokens > 0,
            "the plain request's text is reused"
        );
        assert_eq!(
            &got.tokens[first.tokens.len()..],
            &want[..],
            "the eager tokens"
        );
        let (still, now) = kept_step(&engine)
            .await
            .expect("the step survived the sequential request");
        assert_eq!(now, recorded_at, "no buffer the step reads moved");
        assert!(
            still.shares_storage(&kept),
            "the sequential request replayed the kept step rather than recording its own"
        );
    }

    /// On a card, a decode that outgrows the caches its recorded step reads records the step
    /// again for the grown caches and goes on replaying it, with the tokens of the eager decode.
    #[cfg(feature = "gpu")]
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    async fn on_a_card_a_decode_past_the_caches_growth_records_its_step_again() {
        use super::super::multi_model_card_tests::{model_on_disk, NARROW};
        use super::super::step_graph::{hold_kept_graphs, StepGraph, Stepped};
        // Past the positions a quantised cache holds before its first growth.
        const NEW: usize = crate::inference::cache::KV_WORKING_WINDOW_TOKENS + 200;
        let dir = model_on_disk(NARROW);
        let model = CardModel::dense(dir.clone());
        let want = model.eager_tokens(&CARD_PROMPT, NEW, model.no_token(), 0);
        let engine = model.engine(model.no_token()).await;
        let mut guard = engine.model_state.lock().await;
        let state = guard.as_mut().unwrap();
        hold_kept_graphs(state);
        let x = Tensor::new(&CARD_PROMPT[..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mut logits = state.model.forward_prefill_chunked(&x, 0).unwrap();
        let mut step = StepGraph::open(state, &Device::Cpu, None);
        assert!(step.replays(), "the dense model records its step");
        let mut pos = CARD_PROMPT.len();
        let mut got = Vec::new();
        // The replays before and after each move of the buffers the step reads.
        let mut replays_at_moves = Vec::new();
        let mut generation = state.model.graph_generation();
        while got.len() < NEW {
            let row = logits
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_dtype(crate::tensor::DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let token = row
                .iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |m, (i, &v)| if v > m.1 { (i, v) } else { m },
                )
                .0 as u32;
            got.push(token);
            let x = Tensor::new(&[token], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            logits = match step.step(&mut state.model, &x, &mut pos).unwrap() {
                Stepped::Logits(l) => l,
                Stepped::Eager => {
                    step.before_eager(&mut state.model, pos);
                    let l = state.forward(&x, pos).unwrap();
                    pos += 1;
                    l
                }
            };
            let now = state.model.graph_generation();
            if now != generation {
                replays_at_moves.push((pos, step.replays));
                generation = now;
            }
        }
        let replays = step.replays;
        let disabled = !step.replays();
        drop(guard);
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("moves at (pos, replays so far): {replays_at_moves:?}; replays {replays}");
        assert_eq!(got, want, "the eager tokens");
        assert!(
            !disabled,
            "the step is recorded again after the caches grew"
        );
        let (moved_at, replays_then) = *replays_at_moves
            .last()
            .expect("the decode outgrows the caches");
        assert!(
            replays > replays_then + ((NEW + CARD_PROMPT.len() - moved_at) / 2) as u64,
            "the decode goes on replaying after the caches grew at {moved_at}"
        );
    }
}
