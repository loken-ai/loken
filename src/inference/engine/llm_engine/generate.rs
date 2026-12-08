//! Part of `impl LlmEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::params::{FinishReason, TokenLogprob};
use super::*;
use crate::inference::engine::decode_step::record_logprobs;

impl LlmEngine {
    /// Unload the current model
    pub async fn unload(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.unlist_kept_memory();
        let mut state = self.model_state.lock().await;
        if let Some(model) = state.take() {
            info!("🔌 Unloading model: {}", model.name);
            // The next load of the model places it with what its prefill was measured to take.
            self.prefill_row_bytes.fetch_max(
                model.model.measured_prefill_row_bytes(),
                std::sync::atomic::Ordering::Relaxed,
            );
            crate::inference::place::vram_manager::residency_changed();
        }
        *self.listing.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        // The answers of the model draft for no other.
        self.suffix_index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.dual_encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.text_to_text
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        // THE PROMPT CACHE DESCRIBES A KV THAT NO LONGER EXISTS.
        //
        // Each entry records how many rows the resident cache held when it was written.
        // Dropping the model empties that cache, and leaving the entries behind lets the
        // next request resume from a position the fresh cache never had: the attention
        // mask is built for the remembered length, the KV tensor has the real one, and
        // the request dies on `broadcast_as: cannot broadcast [1589, 4547] to
        // [1, 16, 1589, 2639]`. Nothing upstream can catch it - the entry names the right
        // model and a genuinely matching prefix of tokens; only the LENGTH is a memory of
        // something that has been freed.
        //
        // It surfaces under exactly the load this server is meant to take: an image
        // render asks for VRAM, the LLM is evicted to make room, and the next chat
        // request resumes into the gap. Clearing every entry is right rather than just
        // the global one - the cache is one resident KV, and it is gone for all of them.
        self.sessions.lock().await.clear();
        // A routing ask finds nothing held once the model is gone.
        *self.held_view.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // A speculative-decode DRAFT engine holds a whole second model. It was not
        // dropped here, so an engine that had ever drafted kept its drafter's
        // weights resident for the process lifetime - VRAM that no /api/ps entry
        // accounts for and that later loads have to plan around.
        if let Some(draft) = self.draft_engine.lock().await.take() {
            // Drop its model state directly rather than recursing into unload()
            // (an async fn cannot call itself without boxing, and the drafter has
            // no drafter of its own): taking the state releases the weights, and
            // the pool trim + cache clears below cover both engines.
            let _ = draft.model_state.lock().await.take();
        }
        // Clear cached model size when unloading
        let mut size = self.cached_model_size.lock().await;
        *size = 0;
        // After all tensors drop, the cudarc stream-ordered allocator
        // keeps freed blocks in a per-device memory pool. nvidia-smi
        // continues to report the pool as in-use, so subsequent
        // HeteroPlan calculations see less free memory than is actually
        // available and may unnecessarily push layers to CPU. Force-trim
        // the default mempool on every CUDA device to return all unused
        // bytes to the system. Safe because no tensors reference these
        // allocations anymore (we just dropped them above).
        #[cfg(feature = "gpu")]
        {
            release_cuda_pools();
        }
        // The MoE expert caches are keyed by weight identity, which no reload reuses, so
        // their entries - full copies of every expert tensor - would otherwise stay resident
        // for the process lifetime: one model-sized leak per reload.
        crate::inference::moe_cuda::clear_expert_cache();
        // CUDA build also caches CPU expert QMatMuls in the moe_cpu twin (used by
        // lfm2/nemotron MoE under `--cpu`); clear it too to avoid the same leak.
        #[cfg(feature = "gpu")]
        crate::inference::moe_cpu::clear_expert_cache();
        // Return freed HEAP to the OS too. Dropping a CPU model frees its
        // buffers to glibc, but the arenas retain them - repeated
        // load/unload cycles accumulate retained RSS until the OOM-killer
        // steps in. malloc_trim releases the retained arena space (no-op on
        // non-glibc).
        #[cfg(target_os = "linux")]
        unsafe {
            libc::malloc_trim(0);
        }
        // The unloaded model's weights no longer count as mapped pages in active use.
        // Its bursts no longer count as room kept back from a host spill.
        // The peak of the process starts again from what it holds now.
        crate::inference::place::heap::release_unloaded();
        release_idle_cards();
        Ok(())
    }

    /// Generate text (non-streaming) with real model inference, through the request
    /// recovery of [`place::recover::retry_on_oom`](crate::inference::place::recover::retry_on_oom).
    ///
    /// The load path re-plans a placement that does not fit and the prefill path shrinks its
    /// chunk; the activation allocations of the decode loop are covered here. The pools hold
    /// blocks that belong to no live tensor, so handing them back is often enough; when it is
    /// not, the idle language models give way, and then this model is re-placed further off
    /// the cards.
    pub async fn generate(
        &self,
        prompt: &str,
        params: GenerationParams,
    ) -> Result<GenerationResult, Box<dyn std::error::Error>> {
        let params = GenerationParams {
            cache_scope: crate::inference::engine::cache_scope::CacheScope::current(),
            ..params
        };
        // The prompt's memory is declared to the other placements while the request runs.
        let _work = self.declare_request_work().await;
        // The request runs beside another engine when the process runs more requests than
        // this engine does.
        let (_, running) = super::batching::requests_on(None);
        let beside = running > self.in_flight();
        let mut followed = self
            .pace
            .follow(params.max_tokens.map(|n| n as u64), beside);
        let out = crate::inference::place::recover::retry_on_oom_for(
            &self.config.model_id,
            &self.config.model_id,
            || self.generate_once(prompt, params.clone()),
            // An abandoned request is not run again.
            |outcome| {
                crate::inference::place::recover::oom_message(outcome)
                    .filter(|_| !params.cancelled())
            },
            release_cuda_pools,
            || crate::inference::place::vram_manager::evict_idle_llm(&self.config.model_id),
            |_, oom| async move { (!self.reload_further_off().await).then(|| Err(oom.into())) },
        )
        .await;
        if let Ok(result) = &out {
            followed.finished(result.eval_count, result.eval_duration as f64 / 1e9);
        }
        out
    }

    /// Reloads the model at the pressure in force, for a request that ran out of memory with
    /// the pools returned and nothing left to evict: the placement that loaded it left the
    /// cards too little room to serve that request.
    /// The conversation states the model keeps go to host memory before the unload.
    /// The model placed again takes them back: the next turn reads only its new tokens.
    ///
    /// The context the request asked the caches to hold, its prompt and its answer, goes to the
    /// new placement.
    /// The room the caches take at that context is declared on each card while the model loads:
    /// the plan offers the model the rest, and the expert slots leave that room free.
    /// The caches of the model placed again then take it, the room a prefill and a decode work
    /// in left whole.
    ///
    /// While the model loads, the kept states give their host memory to a plan that moves layers
    /// to the host, the lowest ranked first.
    pub(super) async fn reload_further_off(&self) -> bool {
        let (kept, need, caches) = {
            let mut guard = self.model_state.lock().await;
            match guard.as_mut().and_then(|s| s.model.generic_mut()) {
                Some(m) => {
                    let need = m.context_need();
                    let caches = match need {
                        0 => Vec::new(),
                        n => m.cache_bytes_by_card(n),
                    };
                    (Some(m.take_kept_states()), need, caches)
                }
                None => (None, 0, Vec::new()),
            }
        };
        if need > 0 {
            self.pace.note_context(need as u64);
        }
        // A cache more on each card stands for a plan that moves a layer between the cards.
        let owner = format!("{} context", self.config.model_id);
        let leases: Vec<_> = caches
            .iter()
            .map(|&(card, bytes, largest)| {
                crate::inference::place::room::hold_on(&owner, card, bytes.saturating_add(largest))
            })
            .collect();
        let kept = kept
            .filter(|k| !k.is_empty())
            .map(|k| std::sync::Arc::new(std::sync::Mutex::new(k)));
        if let Some(states) = &kept {
            let bytes = states.lock().map_or(0, |k| k.host_bytes());
            let held = std::sync::Arc::downgrade(states);
            crate::inference::place::vram_manager::register_host_cache(
                "conversation states kept through a new placement",
                bytes,
                Box::new(move |asked| {
                    held.upgrade()
                        .and_then(|k| k.try_lock().ok().map(|mut k| k.give_back(asked)))
                        .unwrap_or(0)
                }),
            );
        }
        let unloaded = self.unload().await.map_err(|e| e.to_string());
        if let Err(e) = unloaded {
            warn!(
                "{}: unload before the re-placement failed: {e}",
                self.config.model_id
            );
            return false;
        }
        let loaded = self.load_model().await.map_err(|e| e.to_string());
        let kept = kept
            .and_then(|k| std::sync::Arc::try_unwrap(k).ok())
            .and_then(|k| k.into_inner().ok());
        if loaded.is_ok() {
            if let Some(model) = self
                .model_state
                .lock()
                .await
                .as_mut()
                .and_then(|s| s.model.generic_mut())
            {
                // The declared room goes to the caches.
                drop(leases);
                if need > 0 {
                    self.hold_context_after_reload(model, need);
                }
                if let Some(kept) = kept.filter(|k| !k.is_empty()) {
                    model.adopt_kept_states(kept);
                }
            }
        }
        match loaded {
            Ok(()) => true,
            Err(e) => {
                warn!("{}: re-placement failed: {e}", self.config.model_id);
                false
            }
        }
    }

    /// Makes the caches of `model`, just placed again, hold the `need` positions the request
    /// that ran out asked for, from the cards' free memory alone, and says whether they hold
    /// them.
    /// A placement that does not hold them leaves the request to the next rung of the ladder.
    fn hold_context_after_reload(
        &self,
        model: &mut crate::inference::generic_transformer::GenericHeteroTransformer,
        need: usize,
    ) {
        let cards = |model: &crate::inference::generic_transformer::GenericHeteroTransformer| {
            model
                .history_growth_by_card(need)
                .iter()
                .map(|&(card, bytes)| {
                    let free = crate::inference::place::vram_manager::free_on(card).unwrap_or(0);
                    format!(
                        "card {card}: {} MB more with {} MB free",
                        bytes >> 20,
                        free >> 20
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let before = cards(model);
        match model.hold_context(need) {
            Ok(()) => tracing::info!(
                "{}: the new placement holds the {need} positions the conversation needs, its \
                 caches taking {before}",
                self.config.model_id
            ),
            Err(e) => warn!(
                "{}: the new placement does not hold the {need} positions the conversation \
                 needs beside the room its work takes, its caches taking {before}: {e}",
                self.config.model_id
            ),
        }
    }

    pub(super) async fn generate_once(
        &self,
        prompt: &str,
        params: GenerationParams,
    ) -> Result<GenerationResult, Box<dyn std::error::Error>> {
        if let Some(served) = self.text_to_text() {
            return self.generate_text_to_text(served, prompt, params).await;
        }
        // A grammar or token rules take the sequential path, one forward per token.
        if params.grammar.is_some() || params.rules.decodes_sequentially() {
            self.serve_serially().await;
            return self.generate_sequential(prompt.to_string(), params).await;
        }
        // CB-served models: drive the non-stream path through the same worker
        // delegation, collecting the streamed chunks into one result.
        // An admitted request of a model that can batch takes the streamed path too, which
        // moves it into the worker when another request is admitted.
        // A request that reads log-probabilities stays where they are drawn.
        let admitted = self.active.load(std::sync::atomic::Ordering::Acquire) > 0
            && params.top_logprobs.is_none();
        // A prompt read for a peer stays on the serial path, which keeps the snapshot it hands
        // over.
        if params.for_peer && self.is_continuous().await {
            return Err("the model serves from its batch worker, which keeps no snapshot".into());
        }
        if !params.for_peer
            && (self.is_continuous().await || (admitted && self.hands_over_to_worker().await))
        {
            let t0 = std::time::Instant::now();
            // The request's own probe receives its counts from the path that serves it.
            let probe = params.probe.clone().unwrap_or_default();
            let params = GenerationParams {
                probe: Some(probe.clone()),
                ..params
            };
            let mut rx = self.generate_stream_once(prompt, params).await?;
            let mut text = String::new();
            let mut chunks: u64 = 0;
            let mut first: Option<std::time::Duration> = None;
            while let Some(msg) = rx.recv().await {
                match msg {
                    Ok(chunk) => {
                        if first.is_none() {
                            first = Some(t0.elapsed());
                        }
                        chunks += 1; // one emitted chunk ≈ one generated token
                        text.push_str(&chunk);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            let ttft = first.unwrap_or_default();
            // The serial path leaves its counts for the request that streamed: taken here, no
            // later request reads them.
            let _ = self.take_stream_stats(Some(&probe));
            let outcome = probe.outcome();
            let counts = WorkerCounts::of(outcome.as_ref(), chunks);
            // The path that wrote the last token noted why the answer ended.
            let finish_reason = probe.end().unwrap_or(FinishReason::Eos);
            // The request's own times, else the times its client saw.
            let (prompt_eval_duration, eval_duration) = match outcome {
                Some(o) => (o.figures.prefill_ns(), o.figures.decode_ns()),
                None => (
                    ttft.as_nanos() as u64,
                    t0.elapsed().saturating_sub(ttft).as_nanos() as u64,
                ),
            };
            return Ok(GenerationResult {
                text,
                tokens: Vec::new(),
                prompt_eval_count: counts.prompt_eval_count,
                prompt_eval_duration,
                eval_count: counts.eval_count,
                eval_duration,
                cached_prompt_tokens: counts.cached_prompt_tokens,
                finish_reason,
                logprobs: Vec::new(),
            });
        }
        let model_state = self.model_state.clone();
        let cancel = params.cancel.clone().unwrap_or_default();
        let config = self.config.clone();
        let kv_disk = self.kv_disk.clone();
        let prompt = prompt.to_string();
        let answer_tokens = self.answer_tokens(params.answer_cap());
        let context_pace = self.pace.clone();
        // Spec-decode: load the drafter, when one is configured, before the
        // blocking decode; capture a cheap Arc-clone engine for use inside. Output
        // correctness is guaranteed by the UNCHANGED target verify (it samples every
        // position) - the drafter only proposes, so a drafter bug costs speed, never
        // correctness.
        // Spec-decode: capture a cheap Arc-clone engine; the drafter is loaded
        // lazily INSIDE the blocking decode closure via block_on (the drafter load is
        // async + !Send, so it can't be awaited in this Send-required handler future  -
        // block_on on the spawn_blocking thread sidesteps that). Output correctness is
        // guaranteed by the UNCHANGED target verify; the drafter only proposes.
        let spec_engine = self.clone_for_spec();
        // In-memory global prompt cache (captured into the blocking closure).
        let sessions = self.sessions.clone();
        let held_view = self.held_view.clone();
        // Owned: the meter is fed from inside the blocking closure, which cannot borrow self.
        let metered_model = self.config.model_id.clone();
        // A prompt read for a peer is not handed over: the peer that asked waits for it.
        let prefill_peer = self
            .config
            .prefill_peer
            .clone()
            .filter(|_| !params.for_peer);
        let cache_scope = params.cache_scope;
        let for_peer = params.for_peer;
        let probe = params.probe.clone();

        let arrived = std::time::Instant::now();
        let inner_result = tokio::task::spawn_blocking(move || -> AnyResult<GenerationResult> {
            let _notes = crate::inference::place::vram_manager::notes_of(&config.model_id);
            let _prefill = crate::request_metrics::bind_prefill(probe.clone(), Some(cancel.clone()));
            let mut guard = model_state.blocking_lock();
            // Requests to one model take it in turn: the wait for it is the request's queue.
            let queue_s = arrived.elapsed().as_secs_f64();
            let state = guard.as_mut()
                .ok_or_else(|| anyhow!("Model not loaded. Load a model first."))?;

            info!("🤖 Generating with model: {}", state.name);

            // Determinism barrier: when per-thread streams are in use,
            // the tokio blocking-pool thread that runs *this* request can
            // differ from the one that ran the previous request. Per-thread
            // streams are per-CALLING-thread, so without an explicit barrier
            // here the new thread can start submitting work before the
            // previous thread's kernels have physically completed on the
            // GPU - non-deterministic output across calls. Also binds the
            // primary CUDA context to the calling thread (mirrors llama.cpp's
            // `cudaSetDevice` discipline before each backend op).
            #[cfg(feature = "gpu")]
            if state.device.is_cuda() {
                if let Ok(cd) = state.device.as_cuda_device() {
                    let _ = cd.cuda_stream().context().bind_to_thread();
                    let _ = cd.cuda_stream().synchronize();
                }
            }

            // Fix: reset KV cache before prefill. This path does
            // not perform session lookup / prefix-KV reuse (only the
            // streaming path does), but the underlying KV cache is shared
            // across all `generate` calls. Without an explicit trim_kv(0),
            // the cache retains the prior request's K/V; forward(&x, 0)
            // then appends rather than resetting, leaving stale K/V at
            // positions [prompt_len, prior_seq_len). Attention reads those
            // stale positions -> cyclic-3 non-determinism across identical
            // sequential requests at temperature=0 (verified via
            // scripts/repro_task26_determinism.py).
            //
            // trim_kv(0) is a pointer reset (no buffer wipe), ~O(num_layers)
            // and negligible - safe to call even when the cache is empty.
            // NOTE: the unconditional reset moved below - after tokenization the
            // GLOBAL prompt cache may instead trim to a reused prefix length.

            // Tokenize prompt. Its TEXT is user content - log the size, never the text.
            debug!("Tokenizing prompt: {} chars", prompt.len());
            let encoding = super::encode_prompt(&state.tokenizer, prompt.as_str())
                .map_err(|e| anyhow!("Tokenization error: {}", e))?;
            // Robustness: clamp an over-long prompt to the KV window (else prefill
            // overflows the KV cache and the attention mask breaks -> crash).
            // Vision requests splice image embeds into the prefill AFTER
            // tokenization, so reserve their KV positions here - and reject
            // outright when the image alone can't fit the window.
            let kv_window = effective_kv_window(state.context_length, config.context_length, params.context_length);
            let vision_extra = vision_extra_kv(state.image_embeds.as_ref())
                + qwen35_vision_extra_kv(&state.qwen35_vision);
            if vision_extra >= kv_window {
                return Err(anyhow!(
                    "image occupies {vision_extra} KV positions but the context window is only \
                     {kv_window}; increase context_length / num_ctx or use a smaller image"
                ));
            }
            // qwen35-VL keeps its image as a single in-prompt sentinel token  - 
            // clamp around it (the generic BOS+tail clamp would drop it).
            let qwen35_sentinel = if !state.qwen35_vision.is_empty() {
                state.model.qwen35_image_token()
            } else { None };
            // A clip's embeddings replace the placeholder inside the prompt; the prompt is
            // never clamped around them, a prompt that does not fit is refused.
            let audio_split = audio_split_for(state, prompt.as_str(), &params, kv_window)
                .map_err(|e| anyhow!(e))?;
            // The positions a clip's embeddings take beyond the placeholder token they replace.
            let audio_positions = state
                .audio
                .as_ref()
                .filter(|_| audio_split.is_some())
                .and_then(|c| c.embeds.dim(1).ok())
                .map_or(0, |n| n.saturating_sub(1));
            let prompt_tokens: Vec<u32> = match &audio_split {
                Some(a) => a.tokens.clone(),
                None => prompt_in_window(
                    request_prompt_tokens(&params, encoding.get_ids()),
                    kv_window - vision_extra,
                    params.max_tokens.unwrap_or(0),
                    qwen35_sentinel,
                )
                .map_err(|e| anyhow!(e))?,
            };
            state.model.set_answer_tokens(answer_tokens);
            // The window of the next placement takes the prompts the model is asked for.
            context_pace.note_context((prompt_tokens.len() + answer_tokens) as u64);

            // The graphs kept from the last request wait for the decode while nothing they
            // read moved.
            // The decode primes what the graphs read on its first token.
            #[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
            let graphs_kept = super::step_graph::hold_kept_graphs(state);

            // -- GLOBAL prompt cache (ollama parity, non-streaming) -----------
            // A sessionless text request reuses the common prefix of the single
            // resident KV (mirrored under GLOBAL_PROMPT_CACHE_KEY, in-memory only).
            // Same proven trim_kv logic as generate_stream -> greedy-identical. Vision
            // requests fall back to a full reset.
            state.exact_prefill = None;
            // A prompt a peer handed over, recorded once the local read after it ends.
            let mut landed = None;
            let cache_session_start: usize = {
                let disabled = !super::handover::prompt_is_text_alone(state, audio_split.is_some());
                state.model.set_cache_scope(cache_scope);
                if let (Some(peer), false) = (prefill_peer.as_deref(), disabled) {
                    landed = super::handover::pull_prompt_from_peer(
                        state.model.as_mut(),
                        &spec_engine.handover_rates,
                        &state.name,
                        prompt.as_str(),
                        &prompt_tokens,
                        peer,
                    );
                }
                // The tokens a tokenizer never merges with their neighbours open a turn.
                let added = state.tokenizer.get_added_tokens_decoder();
                kv_reuse_start(
                    state.model.as_mut(),
                    &sessions,
                    &state.name,
                    &prompt_tokens,
                    disabled,
                    kv_disk.as_deref(),
                    &|t| added.contains_key(&t),
                    config.fidelity.shifts_context(),
                    cache_scope,
                )
            };

            // The rows of a clip are in no token stream a prefix could match.
            if audio_split.is_some() {
                state.model.reset_kv_from(0);
            }
            let cache_session_start =
                honest_reuse_start(state.model.as_mut(), cache_session_start, &prompt_tokens);

            // MAKE THE CACHE ENTRY HONEST NOW, NOT WHEN THE REQUEST FINISHES.
            //
            // The entry is only rewritten after a generation completes. A request that
            // trims the KV and then never finishes - the client disconnects, the request
            // times out, a decode errors - leaves the resident cache SHORTER than the
            // entry claims. The next request that shares a prefix then resumes from a
            // position those rows were trimmed out of, builds its attention mask for the
            // remembered length, and dies on `broadcast_as: cannot broadcast
            // [1589, 4547] to [1, 16, 1589, 2639]` - the two lengths side by side.
            //
            // Recording the post-trim length immediately can only UNDERSTATE what the
            // cache holds (this request is about to prefill more onto it), and
            // understating costs a re-prefill where overstating costs the request.
            if cache_session_start > 0 {
                let mut g = sessions.blocking_lock();
                if let Some(sess) = g.get_mut(GLOBAL_PROMPT_CACHE_KEY) {
                    sess.tokens.truncate(cache_session_start);
                    sess.kv_len = cache_session_start;
                }
            }

            // Token ids decode back to the prompt, so only the count is logged.
            debug!("Prompt tokens: {}", prompt_tokens.len());

            // Resolve generation parameters: per-request params override config defaults
            // Per-request num_ctx is clamped to the model's loaded context window.
            // Effective context = the actual KV window (config cap ∧ model ∧ request),
            // not the model's advertised max - so max_tokens can't be sized past the
            // KV cache and overrun it during decode.
            let effective_context = effective_kv_window(state.context_length, config.context_length, params.context_length);
            // The KV a vision request consumes = text prompt + spliced image
            // embeds; count both so max_tokens can't push decode past the
            // allocated KV cap (Q8 append fails there -> degenerate output).
            let resolved = resolve_gen_params(&params, &state.generation_defaults, effective_context, prompt_tokens.len() + vision_extra);
            let params = params.with_default_stops(&state.generation_defaults.stop);
            let ends = params.rules.end_tokens(state.eos_token_id, &state.eos_token_ids_extra);
            let ResolvedGenParams {
                max_tokens, repeat_penalty, repeat_last_n, ..
            } = resolved;
            // Clone the device so subsequent state.forward (mutable borrow)
            // doesn't conflict with the previous immutable borrow.
            let device_owned = state.device.clone();
            let device = &device_owned;

            // Build logits processor with resolved parameters
            let mut logits_processor = resolved.make_logits_processor();
            logits_processor.set_logit_bias(params.logit_bias.clone());
            logits_processor.set_top_logprobs(params.top_logprobs);
            let mut logprob_acc: Vec<TokenLogprob> = Vec::new();

            // Track recent tokens for repetition penalty
            let mut recent_tokens: Vec<u32> = prompt_tokens.clone();

            // Set inference modes before forward passes
            state.model.set_early_exit_threshold(params.early_exit_threshold);


            // Batched prefill (all prompt tokens in one forward pass)
            // Where the prompt stops being the same in the conversation's next turn: a model
            // that cannot rewind its state keeps the state there.
            let boundary = if audio_split.is_none() && state.qwen35_vision.is_empty() {
                params.stable_prefix.and_then(|bytes| stable_prefix_tokens(&state.tokenizer, &encoding, bytes, prompt_tokens.len()))
            } else {
                None
            };
            state.model.set_prefix_boundary(boundary);
            // A model that came with a draft head reads the hidden state of every forward from
            // the prefill on: the head drafts from the state before the token it is given.
            let head_capable = config.recorded_drafts && state.model.draft_head_capture(true);
            if head_capable {
                state.model.draft_head_reset();
                state.model.draft_head_vocab(&prompt_tokens);
            }
            let prefill_start = std::time::Instant::now();
            // Prefill only the divergent suffix when the global cache reused a
            // prefix (cache_session_start>0, text path). Vision/no-cache -> start=0 ->
            // full prompt (vision branches below rely on the full sequence).
            let x = Tensor::new(&prompt_tokens[cache_session_start..], device)?.unsqueeze(0)?;
            // qwen35moe (Qwen3-VL) vision takes a DEDICATED prefill (ViT +
            // splice at the image_token sentinel + mRoPE-2D); `pos` becomes the
            // continuing logical mRoPE position. Otherwise the moondream prepend
            // path (or plain text).
            let qwen35_items = std::mem::take(&mut state.qwen35_vision);
            let mut prefill_skipped = false;
            // The rows an image takes in the cache beyond the prompt's tokens.
            let mut vision_positions = 0usize;
            let (vision_prefix_len, mut logits, qwen35_pos) = if let Some(ref a) = audio_split {
                // The embeddings were encoded for this request; the sequence they make is as
                // long as the prefill says, which is where decoding continues.
                let embeds = state.audio.as_ref().map(|c| c.embeds.clone())
                    .ok_or_else(|| anyhow!("the audio was cleared before the prefill"))?;
                let (lg, total) = state.model.forward_audio_spliced(&prompt_tokens, a.at, &embeds)?;
                (None, lg, Some(total))
            } else if !qwen35_items.is_empty() {
                let (lg, next_pos) = state.model.forward_qwen35_vision(&prompt_tokens, &qwen35_items, device)?;
                vision_positions = qwen35_vision_extra_kv(&qwen35_items);
                (None, lg, Some(next_pos))
            } else if let Some(image_embeds) = state
                .image_embeds
                .as_ref()
                .filter(|_| state.model.is_pixtral_vision())
            {
                // Pixtral: embeds spliced INSIDE the prompt ([INST] img [IMG_END] text);
                // the method returns the true total length -> decode position.
                let image_embeds = image_embeds.clone();
                let (lg, total) = state.model.forward_pixtral_spliced(&prompt_tokens, &image_embeds, device)?;
                vision_positions = total.saturating_sub(prompt_tokens.len());
                (None, lg, Some(total))
            } else {
                let vpl = if let (true, Some(ref image_embeds)) = (state.model.is_vision_model(), &state.image_embeds) {
                    // BOS(1) + image embeddings (typically 729 patches for
                    // moondream) get spliced ahead of the text tokens.
                    Some(1 + image_embeds.dim(1)?)
                } else { None };
                vision_positions = vpl.unwrap_or(0);
                let lg = if vpl.is_some() {
                    let image_embeds = state.image_embeds.as_ref().unwrap();
                    let bos_token = Tensor::new(&[state.eos_token_id], device)?.unsqueeze(0)?;
                    state.model.forward_with_img(&bos_token, &x, image_embeds)?
                } else if !state.qwen35_vision.is_empty() {
                    // Image-conditioned: the snapshot keys on text tokens alone,
                    // so it would collide across different images. Always prefill.
                    state.model.forward_prefill_chunked(&x, cache_session_start)?
                } else if let Some(lg) = state.model.try_restore_prefix(&prompt_tokens)? {
                    // Exact-prompt hit on a recurrent hybrid: the whole prefill is
                    // skipped. Variants that reuse via trim_kv never reach this  - 
                    // their `try_restore_prefix` is the default miss.
                    prefill_skipped = true;
                    lg
                } else {
                    // RESUMING IS AN OPTIMISATION; SERVING THE REQUEST IS NOT.
                    //
                    // If the resident KV turns out to be shorter than the cache said, the
                    // mask is built for rows that are not there and the forward fails on
                    // the shape. That is a 500 for a request the machine can perfectly
                    // well answer - so drop the cache, prefill the whole prompt, and
                    // carry on. The cost is the prefill that was being skipped.
                    let lg = match state.model.forward_prefill_chunked(&x, cache_session_start) {
                        Ok(lg) => lg,
                        Err(e) if cache_session_start > 0 && is_resume_length_mismatch(&e) => {
                            warn!(
                                "prompt cache: resuming at {cache_session_start} did not fit the \
                                 resident KV ({e}) - prefilling the whole prompt instead"
                            );
                            {
                                let mut g = sessions.blocking_lock();
                                g.remove(GLOBAL_PROMPT_CACHE_KEY);
                            }
                            state.model.trim_kv(0);
                            let full = Tensor::new(&prompt_tokens[..], device)?.unsqueeze(0)?;
                            state.model.forward_prefill_chunked(&full, 0)?
                        }
                        Err(e) => return Err(e.into()),
                    };
                    state.model.set_cache_scope(cache_scope);
                    state.model.snapshot_prefix(&prompt_tokens, &lg)?;
                    lg
                };
                (vpl, lg, None)
            };
            // A conversation state restored from an earlier turn is prompt not read again.
            let cached_tokens = cache_session_start.max(state.model.prefix_covered());
            // The rows of an image are known once the prefill wrote them.
            let prompt_token_count = prompt_eval_positions(
                prompt_tokens.len(),
                cached_tokens,
                audio_positions + vision_positions,
            );
            // Decode position must account for the vision prefix written into
            // KV alongside the text tokens (moondream: +image_patches), or the
            // qwen35 mRoPE next-position (image compresses positions).
            let mut pos = qwen35_pos.unwrap_or_else(|| prompt_tokens.len() + vision_prefix_len.unwrap_or(0));
            // A spliced vision prompt leaves the rotary position behind the cache length.
            // The recorded step and every draft verify place a token at the cache length.
            // Such a request decodes one eager step at a time, each step rotated at `pos`.
            let rope_behind_cache = rope_runs_behind_cache(!qwen35_items.is_empty(), qwen35_pos, state.model.kv_len());
            // Explicit GPU->CPU transfer for logits before sampling
            logits = match logits.device() {
                Device::Cpu => logits,
                _ => logits.to_device(&Device::Cpu)?,
            };
            // The prefill ends when its logits are on the host: the card's queue is drained by then.
            let prompt_eval_duration = prefill_start.elapsed().as_nanos() as u64;
            if let (Some(landed), Some(peer)) = (landed, prefill_peer.as_deref()) {
                landed.note(&spec_engine.handover_rates, peer, prompt_tokens.len());
            } else if vision_prefix_len.is_none() && audio_split.is_none() {
                spec_engine.handover_rates.note_local_prefill(
                    super::handover_rate::tokens_read(
                        prompt_tokens.len(),
                        cached_tokens,
                        prefill_skipped,
                    ),
                    crate::inference::engine::model_backend::adaptive_prefill_chunk(
                        state.model.prefill_shape(),
                    ),
                    prompt_eval_duration as f64 / 1e9,
                    !for_peer,
                );
            }
            // Diagnostic: fingerprint prefill logits + KV cache state.
            // Goal: localize the cyclic-3 non-determinism to prefill vs. decode.
            // If iter 1's prefill-logits fingerprint matches iter 2's, prefill
            // is deterministic and the bug is in decode. If they differ, the
            // bug is in prefill (kernel non-determinism, mempool reuse, etc).
            //
            // Hash ALL logits + the argmax index - the first 8 weren't enough
            // because the argmax can be anywhere in the vocab.
            {
                // MEMORY: bounded by 1 row of logits.
                let all: Vec<f32> = logits.squeeze(0).ok()
                    .and_then(|t| t.to_vec1::<f32>().ok())
                    .unwrap_or_default();
                let mut h: u64 = 0xcbf29ce484222325; // FNV-1a 64
                for &v in &all {
                    h ^= v.to_bits() as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                let argmax_idx = all.iter().enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    }).0;
                let argmax_val = all.get(argmax_idx).copied().unwrap_or(0.0);
                info!(
                    "🧬 diag: prefill_logits vocab={} fnv1a={:016x} argmax_idx={} argmax_bits={:08x}",
                    all.len(), h, argmax_idx, argmax_val.to_bits()
                );
                // A non-finite logit is a defect upstream, never a property of the prompt - and
                // sampling turns it into an answer. Every position then picks index 0 and the
                // reply is a wall of one token, which reads as a poor model rather than a
                // broken compute path: it took a second machine to notice. Refusing costs one
                // request and names the fault; continuing costs every measurement after it.
                if !all.is_empty() && !argmax_val.is_finite() {
                    error!(
                        "prefill produced non-finite logits (argmax bits {:08x}) - refusing to \
                         sample from them. Neither the model nor the prompt is at fault; this \
                         is the compute path on this device.",
                        argmax_val.to_bits()
                    );
                    // Arm the per-layer scan: this request is already lost, and the next one
                    // will say WHERE the state went bad instead of only that it did.
                    crate::inference::generic_transformer::hetero::SCAN_FOR_NON_FINITE
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    return Err(anyhow::anyhow!("prefill produced non-finite logits on this device"));
                }
            }
            let logits = apply_repeat_penalty(&logits.squeeze(0)?, &recent_tokens, repeat_penalty, repeat_last_n)?;
            let mut next_token = logits_processor.sample(&logits)?;
            // A request that asked for tokens must never return an empty answer. When the greedy
            // first token is an end-of-sequence token - which a base model does for a prompt it
            // reads as already complete, such as a raw document - that one draw is taken again
            // with every end-of-sequence token suppressed, so at least one token is produced.
            // On the architecture-neutral sampling path, so it holds for every model.
            if max_tokens >= 1 && ends.contains(&next_token) {
                next_token = logits_processor.sample_avoiding(&logits, &ends)?;
            }
            record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);

            let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);

            // Prompt-lookup / n-gram speculative decoding. The draft cache is
            // seeded with the full prompt + the first sampled token so even
            // the very first decode step can propose drafts that repeat
            // earlier content (common for code: identifiers, closing
            // brackets, repeated API calls).
            //
            // Enabled only when the model is GenericHetero + CUDA and the
            // model's forward supports multi-token inputs. Not supported for
            // Mistral3/Moondream variants yet.
            // PLD is enabled for any model variant that supports both
            // forward_all (multi-position logits) and trim_kv. Currently
            // GenericHetero (qwen3, deepcoder, deepseek-r1, etc.) and
            // MultiDeviceMistral3 (devstral). The `device.is_cuda()` check
            // is intentionally NOT applied - multi-device variants set the
            // engine-level `device` to CPU but route most layers to GPU
            // internally; speculative decoding still pays off there.
            let pld_capable = state.model.capabilities().pld;
            // A model whose eager rows are not its decode steps verifies drafts through its
            // recorded windows alone.
            let eager_verify_exact = state.model.eager_verify_exact();
            // The buffer holds the prompt and the whole reply, as the streamed path's does.
            let mut pld_cache = super::decode::request_lookup(prompt_tokens.len(), max_tokens);
            if pld_capable {
                // Seed with the prompt. The initial `next_token` (from
                // prefill sampling) is NOT pushed here - the outer loop
                // pushes it at iteration 0 start (same as `generated` /
                // `recent_tokens`) to keep pld_cache in sync.
                pld_cache.push_many(&prompt_tokens);
            }
            // Spec-decode: lazily load the drafter (block_on - we're on a
            // spawn_blocking thread, so this drives the async !Send load without
            // requiring Send), then prefill it with the prompt so its KV is in lockstep
            // with the target. `spec_on` ⟺ drafter loaded AND prefill succeeded.
            let spec_drafter_on = tokio::runtime::Handle::current()
                .block_on(spec_engine.ensure_draft_loaded());
            // A drafter whose cycles lost to plain decoding is not prefilled; the plain steps
            // are then timed so the comparison stays current.
            let drafting = spec_drafter_on && spec_engine.draft_length() > 0;
            let mut spec_on = drafting && !rope_behind_cache && spec_engine.draft_prefill(&prompt_tokens);
            let mut time_plain = spec_drafter_on && !drafting;
            if spec_on { info!("🜂 spec-decode active: drafter proposing for '{}'", state.name); }
            // The model's own draft head drafts when no drafter model does and its cycles are
            // not known to lose to plain decoding; the tokens it reads next start as the one
            // the prefill sampled.
            let mut head_on = head_capable && !spec_on && !rope_behind_cache;
            if head_capable && !head_on {
                state.model.draft_head_capture(false);
            }
            state.model.settle_hot_experts();
            // No model's hot pages are registered or released while this decode's card may
            // wait on a host tier.
            #[cfg(feature = "gpu")]
            let _tier_steps = state.model.hold_tier_steps();
            let cache_at_start = state.model.expert_cache_counters();
            let mut head_tokens: Vec<u32> = vec![next_token];
            // What the head's cycles came to: verifies, of them recorded, and steps it had no
            // guess for.
            let (mut head_cycles, mut head_recorded, mut head_empty): (u64, u64, u64) = (0, 0, 0);
            // What settling the recorded windows cost, summed, and how many settled.
            let (mut settle_secs, mut settles) = (0f64, 0u64);
            let (mut spec_drafted, mut spec_accepted): (u64, u64) = (0, 0);
            let mut pld_stats_drafted: u64 = 0;
            let mut pld_stats_accepted: u64 = 0;
            // Set when prompt lookup is off for the rest of the request.
            // Whether a lookup round pays is the measured cost's call, below.
            let mut pld_cooldown: u32 = 0;
            let mut pld_cost = spec_engine
                .pld_cost
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .carried();
            // A lookup drafts from the request's own tokens and from the model's earlier answers.
            let copies = crate::inference::serve::suffix_index::CopyDrafts::new(
                &spec_engine.suffix_index,
                spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner()).min_odds(),
                cache_scope,
            );

            // Stop sequence suffix buffer: only decode last few tokens instead of all (O(1) vs O(n))
            let mut stop_tracker = StopTracker::new(&params.stop_sequences);

            // Auto-tune: create calibrator if model supports speculative decoding
            #[cfg(feature = "opencl")]
            let mut calibrator = state.model.create_calibrator();
            #[cfg(not(feature = "opencl"))]
            let mut calibrator: Option<crate::inference::serve::speculative_config::SpeculativeCalibrator> = None;

            #[cfg(feature = "opencl")]
            if calibrator.is_some() {
                tracing::info!("🔬 Speculative auto-tune: calibrating ({} baseline + {} spec tokens)...", 4, 4);
            }

            // Spec decode state: None = not decided yet or disabled, Some((k, monitor)) = active
            #[cfg(feature = "opencl")]
            let mut spec_active: Option<(usize, crate::inference::serve::speculative_config::SpeculativeMonitor)> = None;
            #[cfg(feature = "opencl")]
            let mut total_drafted = 0usize;
            #[cfg(feature = "opencl")]
            let mut total_accepted = 0usize;
            // Pre-allocate draft buffers to avoid per-iteration allocation
            #[cfg(feature = "opencl")]
            let mut draft_tokens: Vec<u32> = Vec::with_capacity(8);
            #[cfg(feature = "opencl")]
            let mut draft_hidden_states: Vec<(Tensor, usize)> = Vec::with_capacity(8);

            // CUDA graph: capture forward pass after warmup, replay for subsequent tokens. The
            // graphs kept from the last request are taken when the prefill moved none of the
            // buffers they read; stale ones are dropped with the graph state.
            #[cfg(feature = "gpu")]
            let kept = {
                super::step_graph::take_back_kept_graphs(state);
                let kept = state
                    .kept_graphs
                    .take_current(state.model.graph_generation())
                    .filter(|_| !rope_behind_cache);
                if kept.is_none() && graphs_kept {
                    state.model.invalidate_graph_state();
                }
                kept
            };
            #[cfg(feature = "gpu")]
            let (kept_step, mut verify_graphs, mut graphs_at) = match kept {
                Some((g, at)) => {
                    let mut verify = g.verify;
                    verify.for_next_request();
                    state.model.resume_graph_captured();
                    (g.step, verify, super::decode::RecordedAt::kept(at))
                }
                None => (None, super::decode::VerifyGraphs::default(), super::decode::RecordedAt::default()),
            };
            // A step kept from the last request is replayed from the first token: its first
            // replay is held against an eager step, as the last one of a fresh capture's is.
            #[cfg(feature = "gpu")]
            let mut graph_kept = kept_step.is_some();
            #[cfg(feature = "gpu")]
            let (mut cuda_graph, kept_logits): (Option<super::decode::DecodeGraph>, Option<Tensor>) = match kept_step {
                Some((g, l)) => (Some(g), Some(l)),
                None => (None, None),
            };
            #[cfg(not(feature = "gpu"))]
            let (graph_kept, kept_logits): (bool, Option<Tensor>) = (false, None);
            // Reference to the output logits tensor from graph capture (same addresses on replay)
            let mut graph_logits: Option<Tensor> = kept_logits;
            // Sticky flag: once graph mode trips a fallback (e.g. seq exceeds
            // the captured kv_cache cap), don't keep calling
            // update_graph_state - the layers stay invalidated for the rest
            // of the request.
            let mut graph_disabled_this_request: bool = false;
            // Probations of the step graph that disagreed with the eager step, this request.
            let mut graph_mismatches: usize = 0;
            // PLD-resilient graph-mode warmup/capture triggers.
            // Set after warmup forward succeeds; checked in capture branch.
            let mut graph_warmed: bool = graph_kept;
            let mut graph_capture_attempted: bool = graph_kept;
            // The caches outgrew the recorded step, and the step has not been recorded again since.
            let mut graph_regrown = false;
            // Probation counter (gptoss-style): the captured graph stays on
            // probation - each of the first replays re-validated against an
            // eager forward - until GRAPH_VALIDATIONS consecutive matches.
            #[cfg(feature = "gpu")]
            let mut graph_validations: usize = if graph_kept { super::decode::GRAPH_VALIDATIONS - 1 } else { 0 };
            // Capture MUST happen on the MODEL's compute stream - the one its
            // kernels actually enqueue on. On the native substrate every
            // `Device::new_cuda` owns a fresh stream, so `state.device`'s
            // stream is NOT the model's (capturing it recorded 0 nodes while
            // the forward ran eagerly on the model stream - the fleet-wide
            // dead-graph root cause). Fall back to the engine
            // device's stream for backends that don't expose theirs.
            #[cfg(feature = "gpu")]
            // A model spread over several cards runs its decode on theirs while the engine's
            // device is the host: its own stream is what makes it a card model.
            let cuda_stream = match state.model.model_cuda_stream() {
                Some(s) => Some(Some(s)),
                None if device.is_cuda() => Some(crate::tensor::cuda_ext::stream_of(device).ok()),
                None => None,
            };

            // Graph-mode user-facing toggle removed: auto-detect uses
            // model arch + KV-cache safety as the gate. No manual override.
            // Graph-mode gates depend only on immutable model config (arch,
            // n_layers, kv cache types). Hoist out of the per-token loop  - 
            // kv_state_graph_safe iterates all layers.
            let (graph_eligible, kv_safe_cached) = if state.model.capabilities().graph_mode {
                let auto = state.model.graph_capture_auto_on();
                let kv_safe = state.model.kv_state_graph_safe();
                let split = state.model.needs_split_graph_path();
                // Say the verdict AND its reason, at a level that is actually on. Running
                // uncaptured costs ~717 kernel launches per token and leaves the GPU busy
                // 7.5% of the decode window, and until now the only trace of it was a
                // debug-level `auto_on=false` with no cause - so a model could sit in the
                // capture allow-list, be refused for its KV dtype, and nothing would say so.
                state.model.log_graph_capture_decision();
                tracing::debug!("graph dispatch: auto_on={} kv_safe={} needs_split={} cuda={}",
                    auto, kv_safe, split, device.is_cuda());
                (auto, kv_safe)
            } else {
                (false, false)
            };
            // Each step replays the captured graph, unless the n-gram cache has a draft to
            // verify: that step runs eagerly over the draft, and the next one replays again.
            let graph_auto_on_cached = graph_eligible && kv_safe_cached && !rope_behind_cache;
            let pld_enabled = pld_capable && !rope_behind_cache;
            // A model that drafts from its own head without a recorded step drafts here, as long
            // as no drafter model or recorded head does.
            let native_on = state.model.capabilities().native_draft
                && !spec_on
                && !head_on
                && !rope_behind_cache;
            // use_graph_mode is immutable for a given (model backend, device).
            // Hoist so the per-token loop doesn't redo the capability check
            // + `device.is_cuda()` on every iteration.
            #[cfg(feature = "gpu")]
            let use_graph_mode_cached = state.model.capabilities().graph_mode
                && cuda_stream.as_ref().is_some_and(|s| s.is_some());
            #[cfg(not(feature = "gpu"))]
            let use_graph_mode_cached = state.model.capabilities().graph_mode && device.is_cuda();

            // --- Unified Generation Loop ------------------------------
            let gen_start = std::time::Instant::now();
            let mut decode_diag_first_call = true;
            while !ends.contains(&next_token)
                && generated.len() < max_tokens
                && !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                crate::request_metrics::note_decoded(generated.len());
                let step_start = std::time::Instant::now();
                generated.push(next_token);
                recent_tokens.push(next_token);
                if pld_enabled {
                    pld_cache.push(next_token);
                    pld_cost.plain_token(next_token, || copies.draft(&pld_cache));
                }
                // diag: fingerprint state at the start of the first
                // decode iteration. If next_token + pos are identical across
                // iters but the FORWARD output differs, the bug is in the
                // forward kernels themselves on the FIRST decode shape.
                if decode_diag_first_call {
                    decode_diag_first_call = false;
                    // A token id is content; the position is not.
                    info!("diag: entering first decode iter at pos {pos}");
                }

                if stop_tracker.is_active() {
                    let decoded = state.tokenizer.decode(&[next_token], false).unwrap_or_default();
                    if stop_tracker.push_and_check(&decoded, &params.stop_sequences) {
                        break;
                    }
                }

                if generated.len() >= max_tokens { break; }

                // Determine mode for this token
                #[cfg(feature = "opencl")]
                let use_spec_this_iter = {
                    use crate::inference::serve::speculative_config::CalibrationType;
                    if let Some(ref cal) = calibrator {
                        // During calibration: baseline phase -> normal, spec phase -> spec
                        matches!(cal.phase(), CalibrationType::Speculative)
                    } else if let Some((_, ref monitor)) = spec_active {
                        !monitor.is_disabled()
                    } else {
                        false
                    }
                };
                #[cfg(not(feature = "opencl"))]
                let use_spec_this_iter = false;

                if use_spec_this_iter {
                    #[cfg(feature = "opencl")]
                    {
                        let spec_k = if let Some((k, _)) = &spec_active { *k } else { 2 };
                        let t_spec = Instant::now();

                        // Draft phase (reuse pre-allocated vectors)
                        let t_draft = Instant::now();
                        draft_tokens.clear();
                        draft_hidden_states.clear();
                        let mut draft_token = next_token;
                        let cuda_kv_pos_before = pos;

                        for k in 0..spec_k {
                            let x = Tensor::new(&[draft_token], device)?.unsqueeze(0)?;
                            let (draft_logits, cuda_hidden) = state.model.forward_draft(&x, pos + k)?;
                            let draft_logits = match draft_logits.device() {
                                Device::Cpu => draft_logits,
                                _ => draft_logits.to_device(&Device::Cpu)?,
                            };
                            let draft_logits = apply_repeat_penalty(&draft_logits.squeeze(0)?, &recent_tokens, repeat_penalty, repeat_last_n)?;
                            draft_token = logits_processor.sample(&draft_logits)?;
                            draft_hidden_states.push((cuda_hidden, pos + k));
                            draft_tokens.push(draft_token);
                            recent_tokens.push(draft_token);
                        }
                        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
                        total_drafted += spec_k;

                        // Verify phase
                        let t_verify = Instant::now();
                        let verify_logits_batch = state.model.forward_verify_batch(&draft_hidden_states, cuda_kv_pos_before)?;
                        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

                        // Accept/reject
                        let mut accepted = 0usize;
                        for k in 0..spec_k {
                            let vl = &verify_logits_batch[k];
                            let vl = match vl.device() {
                                Device::Cpu => vl.clone(),
                                _ => vl.to_device(&Device::Cpu)?,
                            };
                            let penalty_tokens = &recent_tokens[..recent_tokens.len() - (spec_k - k)];
                            let vl = apply_repeat_penalty(&vl.squeeze(0)?, penalty_tokens, repeat_penalty, repeat_last_n)?;
                            let verify_token = logits_processor.sample(&vl)?;
                            // Each verify draw is a token written: its log probability is kept.
                            record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);

                            if verify_token == draft_tokens[k] {
                                accepted += 1;
                                generated.push(draft_tokens[k]);
                            } else {
                                generated.push(verify_token);
                                for _ in 0..(spec_k - k) { recent_tokens.pop(); }
                                recent_tokens.push(verify_token);
                                break;
                            }
                        }
                        total_accepted += accepted;

                        let new_pos = cuda_kv_pos_before + accepted + 1;
                        pos = new_pos;
                        if accepted < spec_k {
                            state.model.trim_cuda_kv(new_pos);
                            state.model.trim_opencl_kv(new_pos);
                        }

                        // Full forward for next token
                        let last_accepted = *generated.last().unwrap();
                        let x = Tensor::new(&[last_accepted], device)?.unsqueeze(0)?;
                        let mut logits = state.model.forward(&x, pos)?;
                        pos += 1;
                        logits = match logits.device() {
                            Device::Cpu => logits,
                            _ => logits.to_device(&Device::Cpu)?,
                        };
                        let logits = apply_repeat_penalty(&logits.squeeze(0)?, &recent_tokens, repeat_penalty, repeat_last_n)?;
                        next_token = logits_processor.sample(&logits)?;
                        record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);

                        let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
                        let tokens_produced = accepted + 1; // accepted drafts + 1 verify

                        // Feed calibrator during calibration phase
                        if let Some(ref mut cal) = calibrator {
                            cal.record_draft(draft_ms / spec_k as f64);
                            cal.record_verify(verify_ms / spec_k as f64);
                            cal.record_transfer(2.0); // approximate per-token transfer
                            cal.record_acceptance(spec_k, accepted);
                        }

                        // Feed runtime monitor after calibration
                        if let Some((_, ref mut monitor)) = spec_active {
                            if !monitor.record_cycle(spec_ms, tokens_produced) {
                                // Short-circuited! Continue with normal forward from here
                            }
                        }

                        // Finalize calibration if spec phase is done
                        if let Some(ref mut cal) = calibrator {
                            use crate::inference::serve::speculative_config::CalibrationType;
                            if cal.phase() == CalibrationType::Done && spec_active.is_none() {
                                // Extract baseline_ms before finalize borrows mutably
                                let baseline_ms = {
                                    let bts = cal.baseline_timings_ref();
                                    let mut sorted = bts.to_vec();
                                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                    sorted[sorted.len() / 2]
                                };
                                let decision = cal.finalize();
                                if decision.enabled {
                                    spec_active = Some((decision.k, crate::inference::serve::speculative_config::SpeculativeMonitor::new(baseline_ms, decision.k)));
                                    tracing::info!("🎯 Auto-tune: speculative decoding ENABLED (K={}, predicted {:.2}x speedup)", decision.k, decision.predicted_speedup);
                                } else {
                                    tracing::info!("🎯 Auto-tune: speculative decoding DISABLED ({})", decision.reason);
                                }
                                calibrator = None;
                            }
                        }
                    }
                } else {
                    // --- CUDA forward with graph capture/replay -----
                    // Token 3:  warmup - prime graph buffers (allocates stable pointers)
                    // Token 4:  capture - begin_capture, forward, end_capture
                    // Token 5+: replay  - update state, graph.launch()
                    let token_idx = generated.len();
                    let use_graph_mode = use_graph_mode_cached;

                    // Graph-mode activation: auto-on whenever the loaded model
                    // is on a known-safe arch + ctx - currently gemma4 26B-MoE
                    // (arch=gemma4, 30 layers) - AND the KV state is
                    // graph-safe. KV safety means F-dtype kv_cache holds the
                    // prefill history (Q4/Q8 caches use CPU-side
                    // current_seq_len for offsets, which captures wrong).
                    // `graph_capture_auto_on()` already folds `kv_state_graph_safe()`
                    // in for the GenericHetero backends, but AND the explicit
                    // gate anyway: a backend whose auto-on doesn't imply KV
                    // safety must never reach capture (capturing over an
                    // inconsistent KV records an empty/garbage graph that
                    // REPLAYS silently - constant-token output).
                    // A drafter's step, or an n-gram draft worth verifying, runs eagerly: no
                    // graph state is prepared, warmed, captured or replayed for it.
                    // The head's guesses for this step, from the hidden state the last step left
                    // it: a step with guesses verifies them, one without replays the plain step.
                    let head_draft_started = std::time::Instant::now();
                    // The head guesses once the step is recorded: a window is held against the
                    // recorded step's kernels, which an eager step before the recording does not
                    // run (its indexed attention selects on the host).
                    #[cfg(feature = "gpu")]
                    let step_recorded = cuda_graph.is_some();
                    #[cfg(not(feature = "gpu"))]
                    let step_recorded = false;
                    let head_draft: Vec<u32> = if head_on && step_recorded {
                        // The head drafts as far as the window carries, each guess while it is
                        // confident enough.
                        use crate::inference::engine::decode_step::{DRAFT_MAX, HEAD_MIN_ODDS};
                        let want = match state.model.verify_window_rows() {
                            0 => DRAFT_MAX,
                            rows => DRAFT_MAX.min(rows - 1),
                        };
                        spec_engine.learn_expert_cost(&state.model);
                        let want = spec_engine.head_draft_rows(want);
                        state.model.draft_head_tokens(&head_tokens, want, HEAD_MIN_ODDS)
                    } else {
                        // Before the step is recorded the head drafts nothing, but reads the
                        // step's pair so that its history follows the sequence.
                        if head_on && !graph_disabled_this_request && !head_tokens.is_empty() {
                            let _ = state.model.draft_head_tokens(&head_tokens, 0, 0.0);
                            head_tokens.clear();
                        }
                        Vec::new()
                    };
                    let head_draft_secs = head_draft_started.elapsed().as_secs_f64();
                    if head_on && head_draft.is_empty() {
                        head_empty += 1;
                    }
                    // A copy is drafted only where its verify runs: a draft no verify takes
                    // would only move its step off the recorded step.
                    let copies_verified = eager_verify_exact
                        || (config.recorded_drafts
                            && graph_auto_on_cached
                            && kv_safe_cached
                            && use_graph_mode
                            && !graph_disabled_this_request);
                    let verify_step = spec_on
                        || !head_draft.is_empty()
                        || (pld_enabled
                            && copies_verified
                            && pld_cooldown == 0
                            && copies.draft(&pld_cache).len() >= 2);
                    let graph_enabled = graph_auto_on_cached && kv_safe_cached && !verify_step;
                    // Option-E split path (commit 787986a): F-dtype-only
                    // models route through prepare_all_kv (uncaptured) +
                    // compute_all_from_kv (captured) to avoid the
                    // scatter_set ILLEGAL_ADDRESS bug at first replay.
                    // Q4/Q8 arches keep the legacy single-pass path.
                    let needs_split = state.model.needs_split_graph_path();
                    let mut split_token_ids: Option<Tensor> = None;
                    if graph_enabled && use_graph_mode && !graph_disabled_this_request {
                        let x = Tensor::new(&[next_token], &Device::Cpu)?.unsqueeze(0)?;
                        // A live graph that replays no further than this position (its
                        // recorded sequence ceiling) is dropped and a new one recorded from
                        // here: warmup at this token, capture at the next. When the state
                        // cannot be prepared even without a graph (the F-dtype cache
                        // outgrew the graph buffers), the rest of the request runs eagerly.
                        // Caches that outgrow the step again before it is recorded anew grew by
                        // less than the recording needs: the rest of the request runs eagerly.
                        let prepared = match state.model.update_graph_state(pos) {
                            Ok(()) => Ok(()),
                            Err(e) if graph_regrown => Err(e),
                            Err(e) => {
                                #[cfg(feature = "gpu")]
                                { cuda_graph = None; }
                                graph_logits = None;
                                state.model.invalidate_graph_state();
                                #[cfg(feature = "gpu")]
                                verify_graphs.clear();
                                match state.model.update_graph_state(pos) {
                                    Ok(()) => {
                                        info!("graph replay ended at pos={pos} ({e}); recording a new graph from here");
                                        graph_regrown = true;
                                        graph_warmed = false;
                                        graph_capture_attempted = false;
                                        Ok(())
                                    }
                                    Err(again) => Err(again),
                                }
                            }
                        };
                        match prepared {
                            Ok(()) => {
                                if needs_split {
                                    // Split path: prepare_all_kv (called below
                                    // before capture/replay) writes the embed,
                                    // QKV, RoPE, KV append. Stash input_ids for
                                    // those call sites; skip embed_for_graph.
                                    split_token_ids = Some(x);
                                } else {
                                    state.model.embed_for_graph(&x)?;
                                }
                            }
                            Err(e) => {
                                warn!("update_graph_state failed at pos={pos}: {e}. Disabling graph for rest of request.");
                                #[cfg(feature = "gpu")]
                                { cuda_graph = None; }
                                graph_logits = None;
                                graph_disabled_this_request = true;
                                // Drop per-layer graph buffers so the next
                                // forward takes the non-graph path
                                // (`forward_attn` keys on
                                // `graph_rope_cos.is_some()`).
                                // Order: invalidate (drops arena-backed
                                // transients as no-ops) BEFORE freeing the
                                // capture arena.
                                state.model.invalidate_graph_state();
                                #[cfg(feature = "gpu")]
                                verify_graphs.clear();
                            }
                        }
                    }

                    // Graph REPLAY (tokens 5+).
                    // Split path: prepare_all_kv must run uncaptured BEFORE
                    // borrowing cuda_graph for the replay launch. Do it
                    // here so failure can disable graph cleanly.
                    #[cfg(feature = "gpu")]
                    if cuda_graph.is_some() {
                        if let Some(ref tok_ids) = split_token_ids {
                            if let Err(e) = state.model.prepare_all_kv(tok_ids, pos) {
                                warn!("prepare_all_kv failed at pos={pos}: {e}. Disabling graph for rest of request.");
                                cuda_graph = None;
                                graph_logits = None;
                                graph_disabled_this_request = true;
                                // Transients first, then the arena (see
                                // update_graph_state failure path above).
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                            }
                        }
                    }
                    // per-token re-capture path for archs whose
                    // captured graphs hold position-dependent pointers
                    // (phi2's KV scatter/logits store/sampling-dst go
                    // stale on replay -> ILLEGAL_ADDRESS without this).
                    // Auto-on for phi2 only - other archs use the cheaper
                    // capture-once-replay-many path.
                    let recapture = state.model.recapture_each_token();
                    // Recapture path: each replay re-records forward into the
                    // graph (capturing CURRENT pointers), then ExecUpdate
                    // patches the exec graph, then launch executes with the
                    // new pointers. The recapture forward's OUTPUT tensor
                    // becomes the new logits_ref - the prior warmup-time
                    // logits buffer is stale because the new forward's
                    // sub-tensors are different fresh-alloc pointers.
                    //
                    // Per llama.cpp ggml-cuda.cu:4400-4430 pattern. Capture
                    // mode RECORDS kernel submissions; execution waits
                    // until graph.launch() below.
                    #[cfg(feature = "gpu")]
                    if recapture {
                        if let (Some(graph), Some(Some(stream))) =
                            (cuda_graph.as_mut().and_then(|g| g.single_mut()), cuda_stream.as_ref())
                        {
                            let _ = stream.synchronize();
                            // populate disabled with gate revert. Code stays
                            // accessible by un-commenting when gemma4 graph
                            // mode is unblocked.
                            if let Err(e) = crate::tensor::cuda_ext::begin_capture(stream) {
                                warn!("recapture begin_capture failed: {e:?}; falling back");
                            } else {
                                let new_logits_res: Result<crate::tensor::Tensor, crate::tensor::Error> =
                                    if let Some(ref _tok_ids) = split_token_ids {
                                        state.model.compute_all_from_kv_captured()
                                    } else {
                                        state.model.forward_from_hidden()
                                    };
                                match new_logits_res {
                                    Ok(new_logits) => {
                                        // Try cheap in-place update first; if
                                        // the per-token graph differs
                                        // structurally (phi2: cuBLAS-selected
                                        // matmul function-handle drift),
                                        // fall back to a full re-instantiate
                                        // automatically. llama.cpp's
                                        // ggml_cuda_graph_update_executable
                                        // pattern. Re-instantiate is ~50-200
                                        // µs for a 2-3K-node graph - still
                                        // a win versus paying per-launch
                                        // overhead on the non-graph path
                                        // (~3 ms/token saved on phi2).
                                        use crate::tensor::cuda_ext::UpdateOutcome;
                                        match graph.end_capture_or_reinstantiate() {
                                            Ok(outcome) => {
                                                if matches!(outcome, UpdateOutcome::Reinstantiated) {
                                                    tracing::debug!("graph re-instantiated at pos={pos} (structural diff handled)");
                                                }
                                                // DEFENSE IN DEPTH: a re-record that
                                                // produced 0 nodes would replay as a
                                                // no-op -> frozen logits -> constant
                                                // tokens. Discard and go eager.
                                                if graph.num_nodes().unwrap_or(0) == 0 {
                                                    warn!("re-captured CUDA graph has 0 nodes at pos={pos}; discarding and falling back to eager decode");
                                                    cuda_graph = None;
                                                    graph_logits = None;
                                                    graph_disabled_this_request = true;
                                                    state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                                } else {
                                                    graph_logits = Some(new_logits);
                                                }
                                            }
                                            Err(e) => {
                                                warn!("end_capture_or_reinstantiate failed: {e:?}; clearing graph");
                                                cuda_graph = None;
                                                graph_logits = None;
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        // forward failed mid-capture; clean
                                        // up via end_capture and reset.
                                        let _ = crate::tensor::cuda_ext::end_capture(stream);
                                        cuda_graph = None;
                                        graph_logits = None;
                                    }
                                }
                            }
                        }
                    }
                    // A recurrent state advances with the replay, so the probation below, which
                    // runs the same step again, starts from a copy of it.
                    // Without that copy the step runs once, eagerly, and the request records
                    // no graph again.
                    #[cfg(feature = "gpu")]
                    let rerun = if graph_enabled
                        && cuda_graph.is_some()
                        && graph_logits.is_some()
                        && graph_validations < super::decode::GRAPH_VALIDATIONS
                    {
                        let rerun = super::decode::Rerun::take(&*state.model, pos);
                        if !rerun.allows_rerun() {
                            cuda_graph = None;
                            graph_logits = None;
                            graph_kept = false;
                            graph_disabled_this_request = true;
                            state.model.invalidate_graph_state();
                            verify_graphs.clear();
                        }
                        rerun
                    } else {
                        super::decode::Rerun::From(Vec::new())
                    };
                    #[cfg(feature = "gpu")]
                    let graph_pair = match (cuda_graph.as_mut(), graph_logits.as_ref()) {
                        (Some(g), Some(l)) if graph_enabled => Some((g, l)),
                        _ => None,
                    };
                    #[cfg(feature = "gpu")]
                    if let Some((graph, logits_ref)) = graph_pair {
                        // Sync to ensure all state updates (embed_for_graph,
                        // update_graph_state) are visible to the graph launch.
                        if let Some(Some(ref stream)) = cuda_stream {
                            let _ = stream.synchronize();
                        }
                        use super::decode::GRAPH_VALIDATIONS;
                        let mut kept_unchecked = false;
                        match graph.launch(&mut state.model) {
                            Ok(()) => {
                                // Sync AFTER launch so subsequent gpu_sample
                                // (which reads logits_ref) waits for the
                                // graph to finish writing them. The graph
                                // captured ops use cudaMallocAsync internally;
                                // without sync, the next kernel's read may
                                // race with graph ops or hit freed memory.
                                if let Some(Some(ref stream)) = cuda_stream {
                                    let _ = crate::tensor::cuda_ext::synchronize_yielding(stream);
                                }
                                // Probation self-validation (gptoss-style):
                                // each of the first GRAPH_VALIDATIONS replays
                                // must match an eager forward at the same
                                // (token, pos). Snapshot the replay argmax
                                // FIRST (the eager re-run writes the same
                                // stable logits buffer), then re-run eagerly
                                // (KV write at pos is idempotent) and compare.
                                // On mismatch: sample the CORRECT eager
                                // logits, discard the graph, decode the rest
                                // of the request eagerly - a resurrected
                                // graph path can never emit replay garbage.
                                if graph_validations < GRAPH_VALIDATIONS {
                                    // MEMORY: bounded by 1 row of logits.
                                    let rep_logits: Option<Vec<f32>> = logits_ref
                                        .flatten_all().ok()
                                        .and_then(|t| t.to_vec1::<f32>().ok());
                                    let rep_argmax: Option<u32> = logits_ref
                                        .flatten_all().ok()
                                        .and_then(|t| t.argmax(0).ok())
                                        .and_then(|t| t.to_scalar::<u32>().ok());
                                    rerun.restore(&mut *state.model)?;
                                    let eager = if needs_split {
                                        state.model.compute_all_from_kv_captured()
                                    } else {
                                        state.model.forward_from_hidden()
                                    };
                                    match eager {
                                        Ok(eag) => {
                                            if let Some(Some(ref stream)) = cuda_stream {
                                                let _ = stream.synchronize();
                                            }
                                            let eag_argmax = eag.flatten_all()?
                                                .argmax(0)?.to_scalar::<u32>()?;
                                            let agrees = rep_argmax == Some(eag_argmax)
                                                // MEMORY: bounded by 1 row of logits.
                                                || rep_logits.as_ref().is_some_and(|g| {
                                                    eag.flatten_all()
                                                        .and_then(|t| t.to_vec1::<f32>())
                                                        .is_ok_and(|e| {
                                                            crate::inference::engine::decode_step::replay_agrees(g, &e)
                                                        })
                                                });
                                            if agrees {
                                                graph_validations += 1;
                                                graph_kept = false;
                                                if graph_validations == GRAPH_VALIDATIONS {
                                                    info!("graph replays matched the eager step {GRAPH_VALIDATIONS} times by pos={pos}");
                                                }
                                            } else {
                                                warn!("CUDA graph replay!=eager at pos={pos} (argmax {:?} vs {}); the step is recorded again, the request decodes eagerly after repeated disagreements",
                                                    rep_argmax, eag_argmax);
                                                cuda_graph = None;
                                                graph_logits = None;
                                                // A step kept from the last request is recorded
                                                // again from here, as a fresh request records it.
                                                graph_mismatches += usize::from(!graph_kept);
                                                graph_disabled_this_request = graph_mismatches >= super::decode::REPLAY_MISMATCHES_TO_GIVE_UP;
                                                if !graph_disabled_this_request {
                                                    // A near tie flips on the last bits of an expert computed on the host in one run and on
                                                    // the card in the other: the step is recorded again before the request gives it up.
                                                    graph_warmed = false;
                                                    graph_capture_attempted = false;
                                                }
                                                if std::mem::take(&mut graph_kept) {
                                                    graph_warmed = false;
                                                    graph_capture_attempted = false;
                                                    graph_validations = 0;
                                                }
                                                // Drop arena-backed transients
                                                // BEFORE freeing the arena
                                                // (arena-range drops are no-ops
                                                // only while it is alive).
                                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                                pos += 1;
                                                let logits_1d = eag.squeeze(0)?;
                                                next_token = gpu_sample(
                                                    &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                    &mut logits_processor,
                                                )?;
                                                record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                                if head_on {
                                                    // The eager forward left the step's row to the head.
                                                    head_tokens.clear();
                                                    head_tokens.push(next_token);
                                                }
                                                continue;
                                            }
                                        }
                                        Err(e) if graph_kept => {
                                            warn!("graph probation eager forward failed at pos={pos}: {e}; the kept graph is recorded again");
                                            // The step runs again from the states it started from.
                                            if rerun.holds_states() {
                                                rerun.restore(&mut *state.model)?;
                                            }
                                            kept_unchecked = true;
                                        }
                                        // The failed eager step left the recurrent states neither
                                        // before nor after the step: they go back to before it,
                                        // and the step runs again eagerly.
                                        Err(e) if rerun.holds_states() => {
                                            warn!("graph probation eager forward failed at pos={pos}: {e}; the step runs again eagerly");
                                            rerun.restore(&mut *state.model)?;
                                            kept_unchecked = true;
                                        }
                                        Err(e) => {
                                            warn!("graph probation eager forward failed at pos={pos}: {e}; trusting replay");
                                            graph_validations += 1;
                                        }
                                    }
                                }
                                if kept_unchecked {
                                    // The step runs again eagerly below, from the state the
                                    // replay started from, and is recorded anew.
                                    cuda_graph = None;
                                    graph_logits = None;
                                    state.model.invalidate_graph_state();
                                    verify_graphs.clear();
                                    graph_kept = false;
                                    graph_capture_attempted = false;
                                    graph_validations = 0;
                                    // The warm-up below reads the step's buffers, made again
                                    // here; a model that cannot make them runs the step eagerly.
                                    let x = Tensor::new(&[next_token], &Device::Cpu)?.unsqueeze(0)?;
                                    let primed = state.model.update_graph_state(pos).and_then(|()| {
                                        if needs_split { Ok(()) } else { state.model.embed_for_graph(&x) }
                                    });
                                    match primed {
                                        Ok(()) => graph_warmed = false,
                                        Err(e) => {
                                            warn!("graph state not made again at pos={pos}: {e}; eager decode for rest of request");
                                            state.model.invalidate_graph_state();
                                            graph_disabled_this_request = true;
                                            graph_capture_attempted = true;
                                        }
                                    }
                                } else {
                                pos += 1;
                                // Host KV bookkeeping: the replay advanced the
                                // quantized caches device-side only; mirror the
                                // post-token length into the host counters so
                                // the NEXT request's trim/prefix-reuse sees the
                                // true occupancy.
                                state.model.sync_kv_len_for_graph(pos);
                                let logits_1d = logits_ref.squeeze(0)?;
                                next_token = gpu_sample(
                                    &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                    &mut logits_processor,
                                )?;
                                record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                let plain_secs = step_start.elapsed().as_secs_f64();
                                pld_cost.plain_step(plain_secs);
                                // What a plain step costs is what the head's cycles are weighed
                                // against; the head reads the step's token with the hidden state
                                // the step left.
                                if head_capable {
                                    spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner()).record(0, 0, 0.0, plain_secs);
                                }
                                // The head reads the step's token with the row the step left:
                                // its next guess takes the pair in, so its history goes on.
                                if head_on {
                                    state.model.step_feature();
                                    head_tokens.clear();
                                    head_tokens.push(next_token);
                                }
                                continue;
                                }
                            }
                            Err(e) => {
                                warn!("Graph replay failed: {e}, falling back to normal forward");
                                // A replay that failed part way goes back to the recurrent
                                // states the step started from.
                                if rerun.holds_states() {
                                    rerun.restore(&mut *state.model)?;
                                }
                                cuda_graph = None;
                                graph_logits = None;
                                graph_disabled_this_request = !graph_kept;
                                if std::mem::take(&mut graph_kept) {
                                    graph_warmed = false;
                                    graph_capture_attempted = false;
                                    graph_validations = 0;
                                }
                                // Same teardown order as the mismatch path:
                                // transients first, then the arena.
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                            }
                        }
                    }

                    // Graph-mode warmup: prime stable buffers.
                    // changed `== 3` to `>= 3 && !graph_warmed`.
                    // lowered threshold 3 -> 1 after sweep:
                    // medium gap drops -3.3 % -> -2.7 % (t=2) -> -2.3 % (t=1)
                    // -> -2.7 % (t=0). t=1 is the sweet spot - earlier
                    // captures (t=0) miss some KV-state stabilization on
                    // first decode iter.
                    #[cfg(feature = "gpu")]
                    if graph_enabled && cuda_graph.is_none() && token_idx >= 1 && !graph_warmed && use_graph_mode {
                        let logits = if let Some(ref tok_ids) = split_token_ids {
                            // Split path: prepare_all_kv + compute_all_from_kv
                            // both run uncaptured at warmup. Primes Q+KV buffers
                            // AND attention/FFN paths for first replay.
                            state.model.forward_from_hidden_split(tok_ids, pos)?
                        } else {
                            state.model.forward_from_hidden()?
                        };

                        //  isolation probe REMOVED - it
                        // proved arena==non-arena (correct); residual bug is in
                        // split-path layer compute, isolated via per-layer
                        // numerical diff in compute_all_from_kv vs `run_layers`. The probe's extra
                        // compute_all_from_kv_captured runs polluted the
                        // per-layer once-counters, so it's gone.

                        pos += 1;
                        graph_warmed = true;
                        let logits_1d = logits.squeeze(0)?;
                        next_token = gpu_sample(
                            &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                            &mut logits_processor,
                        )?;
                        record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                        if head_on {
                            // The eager forward left the step's row to the head.
                            head_tokens.clear();
                            head_tokens.push(next_token);
                        }
                        continue;
                    }

                    // Graph capture (once per request, on the iteration after
                    // warmup).
                    //
                    // Restored (was silently dead fleet-wide
                    // since the substrate flip): the capture runs on the
                    // MODEL's stream (see `cuda_stream` above) with the
                    // gptoss/lfm2 treatment - per-slice event tracking off at
                    // load (hetero_cuda_devs creation), cuBLAS + mmvq
                    // workspaces pinned (update_graph_state one-time block),
                    // transients routed through an adaptively-sized capture
                    // arena (double on overflow -> 0 MEM_ALLOC nodes), the
                    // capture token launched once (a capture only RECORDS  - 
                    // the logits buffer is not written until the graph runs),
                    // and the first replays validated on probation against an
                    // eager forward. Rationale + history in
                    // generic_transformer/graph.rs::graph_capture_auto_on.
                    // was `== 4`; now `graph_warmed && !attempted`
                    // so it fires on the next iter after warmup regardless of
                    // exact token_idx (see warmup comment above for PLD context).
                    #[cfg(feature = "gpu")]
                    let should_capture = graph_enabled && cuda_graph.is_none() && graph_warmed && !graph_capture_attempted && use_graph_mode;
                    #[cfg(feature = "gpu")]
                    if should_capture {
                        graph_capture_attempted = true;
                        // Fresh gate re-check at the moment of capture:
                        // `kv_safe_cached` was hoisted at request start, but KV
                        // safety is DYNAMIC - a mid-request KV drop (e.g. a
                        // failed Q8 append past the cache cap) flips
                        // `kv_state_graph_safe()` to false. Capturing over that
                        // state records an empty/incoherent graph whose replay
                        // is silent garbage. Capture happens once per request,
                        // so the per-layer scan is off the hot path.
                        if !state.model.kv_state_graph_safe() {
                            warn!("KV state no longer graph-safe at pos={pos}; skipping graph capture (eager decode for rest of request)");
                            graph_disabled_this_request = true;
                            state.model.invalidate_graph_state();
                                verify_graphs.clear();
                        } else if let Some(Some(ref stream)) = cuda_stream {
                            stream.synchronize()
                                .map_err(|e| crate::tensor::Error::msg(format!("sync before capture: {e}")))?;

                            // Split path: prepare_all_kv must run OUTSIDE the
                            // capture region so its scatter_set (with fresh K
                            // pointer) doesn't get baked into the graph.
                            if let Some(ref tok_ids) = split_token_ids {
                                state.model.prepare_all_kv(tok_ids, pos)?;
                            }

                            // Record + 0-node defense + histogram + upload -
                            // shared with the streaming decode loop (see
                            // `capture_decode_graph`).
                            match capture_decode_graph(&mut state.model, stream, pos, needs_split) {
                                Some((g, logits)) => {
                                    // A capture only RECORDS - the logits buffer
                                    // was never written for THIS token (sampling
                                    // it now would re-emit the warmup token).
                                    // Launch the recorded graph once so the
                                    // capture token's forward actually executes,
                                    // then run probation validation #1 against an
                                    // eager forward at the same (token, pos).
                                    // The probation runs the step a second time from the
                                    // recurrent states it started from.
                                    // Without a copy of them the graph is not run and the
                                    // step runs once, eagerly.
                                    let rerun = super::decode::Rerun::take(&*state.model, pos);
                                    let launched = if rerun.allows_rerun() {
                                        g.launch(&mut state.model)
                                    } else {
                                        Err(crate::tensor::Error::msg("the recurrent states were not copied"))
                                    };
                                    match launched {
                                        Ok(()) => {
                                            let _ = stream.synchronize();
                                            let rep_argmax: Option<u32> = logits
                                                .flatten_all().ok()
                                                .and_then(|t| t.argmax(0).ok())
                                                .and_then(|t| t.to_scalar::<u32>().ok());
                                            // MEMORY: bounded by 1 row of logits.
                                            let rep_logits: Option<Vec<f32>> = logits
                                                .flatten_all().ok()
                                                .and_then(|t| t.to_vec1::<f32>().ok());
                                            rerun.restore(&mut *state.model)?;
                                            let eager = if needs_split {
                                                state.model.compute_all_from_kv_captured()
                                            } else {
                                                state.model.forward_from_hidden()
                                            };
                                            match eager {
                                                Ok(eag) => {
                                                    let _ = stream.synchronize();
                                                    let eag_argmax = eag.flatten_all()?
                                                        .argmax(0)?.to_scalar::<u32>()?;
                                                    let agrees = rep_argmax == Some(eag_argmax)
                                                        // MEMORY: bounded by 1 row of logits.
                                                        || rep_logits.as_ref().is_some_and(|g| {
                                                            eag.flatten_all()
                                                                .and_then(|t| t.to_vec1::<f32>())
                                                                .is_ok_and(|e| crate::inference::engine::decode_step::replay_agrees(g, &e))
                                                        });
                                                    if agrees {
                                                        graph_validations += 1;
                                                        pos += 1;
                                                        // Host KV sync + freeze quantized-KV
                                                        // growth/seq-ceiling for the lifetime
                                                        // of the captured graph.
                                                        state.model.sync_kv_len_for_graph(pos);
                                                        state.model.mark_graph_captured();
                                                        let logits_1d = logits.squeeze(0)?;
                                                        next_token = gpu_sample(
                                                            &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                            &mut logits_processor,
                                                        )?;
                                                        record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                                        if head_on {
                                                            // The head reads the step's token with the row the step left.
                                                            state.model.step_feature();
                                                            head_tokens.clear();
                                                            head_tokens.push(next_token);
                                                        }
                                                        graph_logits = Some(logits);
                                                        graphs_at.note(state.model.graph_generation());
                                                        graph_regrown = false;
                                                        cuda_graph = Some(g);
                                                        continue;
                                                    }
                                                    warn!("CUDA graph capture-launch!=eager at pos={pos} (argmax {:?} vs {}); the step is recorded again, the request decodes eagerly after repeated disagreements",
                                                        rep_argmax, eag_argmax);
                                                    drop(g);
                                                    graph_mismatches += 1;
                                                    graph_disabled_this_request = graph_mismatches >= super::decode::REPLAY_MISMATCHES_TO_GIVE_UP;
                                                    if !graph_disabled_this_request {
                                                        // A near tie flips on the last bits of an expert computed on the host in one run and on
                                                        // the card in the other: the step is recorded again before the request gives it up.
                                                        graph_warmed = false;
                                                        graph_capture_attempted = false;
                                                    }
                                                    pos += 1;
                                                    let logits_1d = eag.squeeze(0)?;
                                                    next_token = gpu_sample(
                                                        &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                        &mut logits_processor,
                                                    )?;
                                                    record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                                    state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                                    if head_on {
                                                    // The eager forward left the step's row to the head.
                                                    head_tokens.clear();
                                                    head_tokens.push(next_token);
                                                }
                                                continue;
                                                }
                                                // The failed eager step left the recurrent states
                                                // neither before nor after the step: they go back to
                                                // before it, and the step runs once more, eagerly.
                                                Err(e) if rerun.holds_states() => {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; eager decode for rest of request");
                                                    rerun.restore(&mut *state.model)?;
                                                    drop(g);
                                                    graph_disabled_this_request = true;
                                                    let logits = if needs_split {
                                                        state.model.compute_all_from_kv_captured()?
                                                    } else {
                                                        state.model.forward_from_hidden()?
                                                    };
                                                    pos += 1;
                                                    let logits_1d = logits.squeeze(0)?;
                                                    next_token = gpu_sample(
                                                        &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                        &mut logits_processor,
                                                    )?;
                                                    record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    continue;
                                                }
                                                Err(e) => {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; trusting captured graph");
                                                    graph_validations += 1;
                                                    pos += 1;
                                                    state.model.sync_kv_len_for_graph(pos);
                                                    state.model.mark_graph_captured();
                                                    let logits_1d = logits.squeeze(0)?;
                                                    next_token = gpu_sample(
                                                        &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                        &mut logits_processor,
                                                    )?;
                                                    record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                                    if head_on {
                                                            // The head reads the step's token with the row the step left.
                                                            state.model.step_feature();
                                                            head_tokens.clear();
                                                            head_tokens.push(next_token);
                                                        }
                                                        graph_logits = Some(logits);
                                                    graphs_at.note(state.model.graph_generation());
                                                    graph_regrown = false;
                                                    cuda_graph = Some(g);
                                                    continue;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            warn!("Captured graph not run at pos={pos}: {e}; eager decode for rest of request");
                                            drop(g);
                                            if crate::inference::place::ladder::is_out_of_memory(&e) {
                                                state.model.graph_out_of_card_memory();
                                            }
                                            graph_disabled_this_request = true;
                                            // A launch that failed part way goes back to the
                                            // recurrent states the step started from.
                                            if rerun.holds_states() {
                                                rerun.restore(&mut *state.model)?;
                                            }
                                            let logits = if needs_split {
                                                state.model.compute_all_from_kv_captured()?
                                            } else {
                                                state.model.forward_from_hidden()?
                                            };
                                            pos += 1;
                                            let logits_1d = logits.squeeze(0)?;
                                            next_token = gpu_sample(
                                                &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                                &mut logits_processor,
                                            )?;
                                            record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                            state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                            continue;
                                        }
                                    }
                                }
                                _ => {
                                    // Capture failed - a capture only RECORDS, so
                                    // the forward never executed and the logits
                                    // were never written. Compute this token
                                    // eagerly and decode the rest of the request
                                    // on the plain (non-graph) path.
                                    graph_disabled_this_request = true;
                                    let logits = if needs_split {
                                        state.model.compute_all_from_kv_captured()?
                                    } else {
                                        state.model.forward_from_hidden()?
                                    };
                                    pos += 1;
                                    let logits_1d = logits.squeeze(0)?;
                                    next_token = gpu_sample(
                                        &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                                        &mut logits_processor,
                                    )?;
                                    record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                    state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                    continue;
                                }
                            }
                        }
                    }

                    // The graph's forwards append to the cache on the card without advancing
                    // its host length; an eager step after them starts where they left it.
                    #[cfg(feature = "gpu")]
                    if graph_warmed {
                        state.model.sync_kv_len_for_graph(pos);
                    }

                    // Prompt-lookup / n-gram speculative decoding.
                    //
                    // Try to draft K tokens from the rolling token buffer.
                    // If lookup returns a non-empty draft, verify it in one
                    // batched forward with seq_len = K+1 (current token +
                    // drafts). Sample each output position, accept the
                    // longest prefix that matches the draft, and trim the
                    // KV cache back to the accepted length on partial match.
                    // tried gemma4:latest first-30-decode-tokens
                    // PLD skip (hypothesis: cold-start window has 0%
                    // acceptance). Bench result: gemma4:latest short +44% ->
                    // +3.2%, medium -3.3% -> -10.3%, long +15% -> -10.1%.
                    // Hypothesis WRONG - PLD acceptance is high from token 1
                    // for gemma4:latest. The "first-tokens-slow" finding has
                    // a different root cause (likely mempool warmup or graph
                    // capture overhead). Not retrying.
                    // PLD long-ctx gate (CPU-only): the multi-token verify bails the
                    // single-token zero-alloc executor -> slow Tensor-path attention whose
                    // cost grows with context. Measured (qwen3 CPU): PLD is neutral at
                    // <=~1500 ctx but CATASTROPHIC at 2.5K (decode 4.7->2.8 tok/s, -40%)  - 
                    // the slow verify-attention dwarfs the n-gram accept benefit, turning a
                    // +18%-vs-ollama win into a -30% loss. Disable PLD past a context
                    // threshold - on BOTH CPU and GPU. The earlier "GPU verify is fast ->
                    // CPU-only" gate was wrong: on GPU too, PLD's long-ctx accept collapse
                    // makes the per-position verify GEMVs a net loss (qwen3/deepcoder 2.5K
                    // loss->tie once gated). (Proper fix = cpu_q8_kv::attention_multi.)
                    let pld_active = pld_enabled
                        && copies_verified
                        && pld_cooldown == 0
                        && pld_cost.worth_trying();
                    pld_cooldown = pld_cooldown.saturating_sub(1);
                    // Spec-decode: when a drafter is active, draft K tokens from
                    // it (its KV is at `pos`, in lockstep with the target). Otherwise
                    // fall back to the n-gram PLD draft. Either way the verify below
                    // re-samples every position -> output is the target's greedy.
                    // The draft length is learned across cycles (decode_step::DraftLength).
                    let cycle_start = head_draft_started;
                    let mut draft_secs = 0.0;
                    let want = if spec_on {
                        spec_engine.learn_expert_cost(&state.model);
                        spec_engine.draft_length()
                    } else if head_on {
                        crate::inference::engine::decode_step::DRAFT_MAX
                    } else if native_on {
                        spec_engine.learn_expert_cost(&state.model);
                        spec_engine.draft_length()
                    } else {
                        0
                    };
                    if spec_on && want == 0 {
                        // Plain decoding pays more; the drafter's cache is left behind for good.
                        spec_on = false;
                        time_plain = true;
                    }
                    if head_on && want == 0 {
                        // Plain decoding pays more for now: the head follows the plain steps
                        // until the policy tries it again.
                        time_plain = true;
                    }
                    if native_on && want == 0 {
                        // Plain steps are timed so the policy can try the head again.
                        time_plain = true;
                    }
                    let mut native_round = false;
                    let draft: Vec<u32> = if spec_on {
                        let d = spec_engine.draft_k(next_token, want, pos, &recent_tokens, repeat_penalty, repeat_last_n);
                        draft_secs = cycle_start.elapsed().as_secs_f64();
                        if d.is_empty() { spec_on = false; } // drafter error -> disable spec
                        d
                    } else if head_on {
                        draft_secs = head_draft_secs;
                        head_draft.clone()
                    } else if native_on && want > 0 {
                        let d = state.model.native_draft_tokens(next_token, want);
                        draft_secs = cycle_start.elapsed().as_secs_f64();
                        native_round = !d.is_empty();
                        // A step the head has no guess for may still match the prompt.
                        if native_round || !pld_active { d } else { copies.draft(&pld_cache) }
                    } else if pld_active {
                        copies.draft(&pld_cache)
                    } else {
                        Vec::new()
                    };
                    // A drafter's single token is worth a verify; an n-gram match of one is not.
                    // The streamed path verifies the same drafts.
                    let worth_verifying = if spec_on || head_on || native_round {
                        !draft.is_empty()
                    } else {
                        draft.len() >= 2
                    };
                    if worth_verifying && generated.len() + 1 + draft.len() <= max_tokens {
                        let k = draft.len();
                        pld_stats_drafted += k as u64;

                        // Build [current_token, draft_0, ..., draft_{k-1}]
                        let mut input = Vec::with_capacity(k + 1);
                        input.push(next_token);
                        input.extend_from_slice(&draft);
                        let x = Tensor::new(input.as_slice(), device)?.unsqueeze(0)?;
                        // Multi-position forward: logits for every input pos
                        // (shape [1, k+1, vocab]). Required for speculative
                        // verification - the standard `forward` returns only
                        // the last position's logits.
                        // Position from the CACHE, not from `pos`. `pos` counts
                        // sampled tokens and lags the cache by one whenever the
                        // token just sampled is carried forward before being
                        // pushed - and by zero right after a verify has already
                        // resynchronised it, so no constant offset works. A
                        // single-position forward never noticed, because
                        // `make_mask(1, pos)` yields `pos + 1` and that happened
                        // to equal the cache; this forward covers k+1 positions
                        // and its mask came out one key short.
                        let verify_pos = state.model.kv_len().unwrap_or(pos);
                        // A draft the recorded windows serve replays its window; any other
                        // runs eagerly.
                        let windows_served = config.recorded_drafts
                            && graph_auto_on_cached
                            && kv_safe_cached
                            && use_graph_mode
                            && !graph_disabled_this_request;
                        #[cfg(feature = "gpu")]
                        let recorded = match (windows_served, &cuda_stream) {
                            (true, Some(Some(s))) => super::decode::verify_recorded(
                                &mut state.model,
                                s,
                                &mut verify_graphs,
                                verify_pos,
                                &input,
                            ),
                            _ => None,
                        };
                        #[cfg(not(feature = "gpu"))]
                        let recorded: Option<(Tensor, Option<f64>)> = None;
                        // A window dropped the step's buffers: the step's graph is recorded anew
                        // from here rather than replayed over them.
                        #[cfg(feature = "gpu")]
                        if std::mem::take(&mut verify_graphs.step_stale) {
                            cuda_graph = None;
                            graph_logits = None;
                            graph_warmed = false;
                            graph_capture_attempted = false;
                        }
                        #[cfg(feature = "gpu")]
                        if recorded.as_ref().is_some_and(|r| r.1.is_some()) {
                            graphs_at.note(state.model.graph_generation());
                        }
                        let recorded_window = recorded.is_some();
                        #[cfg(feature = "gpu")]
                        let windows_given_up = verify_graphs.disabled;
                        #[cfg(not(feature = "gpu"))]
                        let windows_given_up = false;
                        // The verify recorded or held its window, or gave the windows up.
                        #[cfg(feature = "gpu")]
                        let window_recorded = std::mem::take(&mut verify_graphs.recorded_last);
                        #[cfg(not(feature = "gpu"))]
                        let window_recorded = false;
                        // An eager verify costs the head more than the plain steps it stands
                        // for: once the windows are given up, the head stops guessing.
                        if head_on && windows_served && !recorded_window && windows_given_up {
                            head_on = false;
                            state.model.draft_head_capture(false);
                        }
                        // A cycle pays its way only when its window replayed: one recorded as it
                        // ran, or verified eagerly where windows serve, counts its acceptance alone.
                        let charged = !window_recorded && (recorded_window || !windows_served);
                        let mut draft = draft;
                        let logits = match recorded {
                            Some((l, _)) => l,
                            // A model whose eager rows are not its decode steps verifies through
                            // its recorded windows alone: the carried token is decoded plainly.
                            None if !state.model.eager_verify_exact() => {
                                draft.clear();
                                state.model.forward_all(&x.narrow(1, 0, 1)?, verify_pos)?
                            }
                            None => {
                                let l = state.model.forward_all(&x, verify_pos)?;
                                if super::decode::rows_finite(&l)? {
                                    l
                                } else {
                                    // The rows are taken back and the carried token is decoded
                                    // alone; the drafts stop for the rest of the request.
                                    warn!("the rows of a verify at {verify_pos} are not all finite; the token is decoded alone and the drafts stop");
                                    state.model.trim_kv(verify_pos);
                                    pld_cooldown = u32::MAX;
                                    draft.clear();
                                    state.model.forward_all(&x.narrow(1, 0, 1)?, verify_pos)?
                                }
                            }
                        };

                        // Commit-delayed verification loop (shared with the
                        // streaming path - see decode_step::pld_verify_commit
                        // for the position/commit semantics).
                        let outcome = pld_verify_commit(
                            &logits, &draft, &mut generated, &mut recent_tokens,
                            &mut pld_cache, pld_enabled,
                            &ends,
                            /* committed_base */ 0, max_tokens,
                            &mut |row, recent| {
                                let drawn = sample_row_sync(
                                    row, recent, repeat_penalty, repeat_last_n,
                                    &mut logits_processor,
                                )?;
                                // Each draw of the verify is a token written.
                                // Its log probability is kept with it.
                                record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                                Ok((drawn, None))
                            },
                        )?;
                        let accepted_drafts = outcome.accepted_drafts;

                        pld_stats_accepted += accepted_drafts as u64;
                        // Total committed this step = 1 (S_0) + accepted_drafts
                        let committed = 1 + accepted_drafts;
                        pos += committed;
                        tracing::debug!(
                            "verify round: {} rows, {} committed, {:.2} ms",
                            k + 1,
                            committed,
                            cycle_start.elapsed().as_secs_f64() * 1e3
                        );
                        let costed_round = !spec_on && !head_on && !native_round;
                        if head_on {
                            head_tokens.clear();
                            head_tokens.extend_from_slice(&draft[..accepted_drafts]);
                            head_tokens.push(outcome.next_token);
                            head_cycles += 1;
                            if recorded_window {
                                head_recorded += 1;
                            }
                            spec_drafted += k as u64;
                            spec_accepted += accepted_drafts as u64;
                            // A cycle whose window was recorded as it ran paid the recording:
                            // its acceptance counts, its cost does not.
                            let mut length = spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner());
                            if charged {
                                length.record(k, accepted_drafts, draft_secs, cycle_start.elapsed().as_secs_f64());
                            } else {
                                length.record_accepted(k, accepted_drafts);
                            }
                        }

                        // The verification forward wrote k+1 rows into the KV
                        // cache. Only `committed` of them correspond to
                        // accepted input tokens - trim the rest.
                        if recorded_window {
                            let settling = std::time::Instant::now();
                            state.model.verify_window_settle(committed)?;
                            settle_secs += settling.elapsed().as_secs_f64();
                            settles += 1;
                        } else if committed < k + 1 {
                            // The verify wrote k+1 rows from `verify_pos`; keep
                            // the `committed` that were accepted.
                            state.model.trim_kv(verify_pos + committed);
                        }
                        // The round's cost includes the rollback of its rejected rows.
                        if costed_round {
                            pld_cost.round(cycle_start.elapsed().as_secs_f64(), committed);
                        }

                        if native_round {
                            spec_drafted += k as u64;
                            spec_accepted += accepted_drafts as u64;
                            spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner()).record(
                                k, accepted_drafts, draft_secs, cycle_start.elapsed().as_secs_f64(),
                            );
                        }

                        // Spec-decode: drafter KV lockstep (shared:
                        // decode_step::spec_draft_lockstep).
                        if spec_on {
                            spec_drafted += k as u64;
                            spec_accepted += accepted_drafts as u64;
                            spec_draft_lockstep(&spec_engine, &draft, accepted_drafts, pos);
                            // A cycle that recorded its window or primed the drafter paid that
                            // once: its acceptance counts, its cost does not.
                            let primed = spec_engine.draft_primed_take();
                            let mut length = spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner());
                            if window_recorded || primed {
                                length.record_accepted(k, accepted_drafts);
                            } else {
                                length.record(k, accepted_drafts, draft_secs, cycle_start.elapsed().as_secs_f64());
                            }
                        }

                        // Set next_token to the last committed sample - the
                        // outer loop will push it at the start of the next
                        // iteration (completing the commit-delayed pattern).
                        next_token = outcome.next_token;
                    } else {
                        // No draft available (empty lookup) or not enough
                        // headroom in max_tokens - run the regular single-
                        // token forward.
                        let x = Tensor::new(&[next_token], device)?.unsqueeze(0)?;
                        // The draft head needs this step's hidden state, which the captured
                        // graph does not hand out: the step runs as a one-row verify.
                        let logits_1d = if head_on {
                            let at = state.model.kv_len().unwrap_or(pos);
                            state.model.forward_all(&x, at)?.squeeze(0)?.squeeze(0)?
                        } else {
                            // stepd: state.forward for moondream graph capture
                            // (device cloned earlier so this works).
                            state.forward(&x, pos)?.squeeze(0)?
                        };
                        pos += 1;
                        next_token = sample_row_sync(
                            &logits_1d, &recent_tokens, repeat_penalty, repeat_last_n,
                            &mut logits_processor,
                        )?;
                        record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_acc);
                        if head_on {
                            head_tokens.clear();
                            head_tokens.push(next_token);
                        } else {
                            pld_cost.plain_step(cycle_start.elapsed().as_secs_f64());
                        }
                        if time_plain {
                            spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner()).record(
                                0, 0, 0.0, cycle_start.elapsed().as_secs_f64(),
                            );
                        }
                        // next_token will be pushed to pld_cache at the start
                        // of the next outer-loop iteration (symmetric with
                        // generated / recent_tokens).
                    }
                }
            }

            // Taken here, where the last token exists, and not after the epilogue below.
            //
            // It used to be read forty lines further down, past the graph teardown and two
            // logging blocks, so eval_duration carried work that produced no token and the
            // rate we publish came out slower than the rate a client observes - which is
            // impossible, and is what made it visible: a client cannot receive tokens faster
            // than the server makes them.
            let decode_elapsed = gen_start.elapsed();
            // The decode's last step has run: the model reads what it took of the cards.
            state.model.finish_decode();

            // End-of-request graph teardown. The captured graph and the
            // transients it references must not outlive the request: the next
            // request captures anew. Order: graph first, then
            // transients/buffers.
            //
            // A step graph that every recording of the request shares the model's current graph
            // generation with is kept on the loaded model, the windows with it, for the next
            // request to replay; any other is dropped with the graph state.
            #[cfg(feature = "gpu")]
            {
                let now = state.model.graph_generation();
                let keep_at = graphs_at.keepable(now).filter(|_| !graph_disabled_this_request);
                match (cuda_graph.take(), graph_logits.take(), keep_at) {
                    (Some(g), Some(l), Some(at)) => {
                        let graphs = super::decode::DecodeGraphs { step: Some((g, l)), verify: verify_graphs };
                        state.kept_graphs.keep(graphs, Some(at));
                        state.model.note_graphs_kept(Some(at.1));
                    }
                    (g, l, _) => {
                        let captured = g.is_some() || !verify_graphs.is_empty();
                        drop(g);
                        drop(l);
                        verify_graphs.clear();
                        if captured {
                            state.model.invalidate_graph_state();
                        }
                    }
                }
            }

            #[cfg(feature = "opencl")]
            if total_drafted > 0 {
                tracing::info!(
                    "📊 Speculative stats: {}/{} accepted ({:.1}%), {} total tokens",
                    total_accepted, total_drafted,
                    total_accepted as f64 / total_drafted as f64 * 100.0,
                    generated.len()
                );
            }

            if let Some((routed, hits)) = state.model.expert_cache_counters() {
                if routed > 0 {
                    info!(
                        "📊 Expert cache: {:.1}% of {} routed experts were on the card since the load",
                        100.0 * hits as f64 / routed as f64,
                        routed
                    );
                }
            }
            *spec_engine
                .pld_cost
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = pld_cost.clone();
            // The answer drafts for the requests of this model that repeat it.
            if pld_enabled {
                crate::inference::serve::suffix_index::remember(
                    &spec_engine.suffix_index,
                    cache_scope.folded(),
                    &prompt_tokens,
                    &generated,
                );
            }
            // Prompt-lookup speculative decoding stats.
            if pld_stats_drafted > 0 {
                let accept_rate = pld_stats_accepted as f64 / pld_stats_drafted as f64;
                info!("📊 PLD stats: {}/{} drafts accepted ({:.1}%)",
                    pld_stats_accepted, pld_stats_drafted, accept_rate * 100.0);
            }

            let eval_duration = decode_elapsed.as_nanos() as u64;
            let eval_count = generated.len() as u64;

            // Mirror the resident KV (prompt + generated) under the GLOBAL key so
            // the next sessionless request can prefix-reuse it (in-memory only, never
            // persisted). Skip when disabled or for vision (image positions aren't in
            // the token stream -> can't be matched by a text request).
            if true
                && vision_prefix_len.is_none() && qwen35_pos.is_none() {
                let mut full = prompt_tokens.clone();
                full.extend_from_slice(&generated);
                let mut g = sessions.blocking_lock();
                g.insert(GLOBAL_PROMPT_CACHE_KEY.to_string(), SessionState {
                    tokens: full.clone(),
                    model_name: state.name.clone(),
                    image_hash: None,
                    image_prefix_len: 0,
                    kv_len: pos,
                    scope: cache_scope,
                });
                drop(g);
                state.model.set_cache_scope(cache_scope);
                // A copy off the cards is taken only for the peer that asked for the prompt.
                let copy = for_peer || !state.model.snapshot_leaves_the_cards();
                match if copy { state.model.snapshot_kv(full.clone(), pos) } else { Ok(()) } {
                    Err(e) => tracing::warn!("kv snapshot skipped: {e}"),
                    Ok(()) => {
                        if let Some(store) = kv_disk.clone() {
                            spawn_persist(model_state.clone(), store, full.clone(), cache_scope);
                        }
                    }
                }
            }
            // A routing ask reads what this request leaves in the caches.
            super::stream::refresh_held_view(
                &held_view,
                state,
                sessions.blocking_lock().get(GLOBAL_PROMPT_CACHE_KEY),
            );

            // Decode output tokens
            // Token ids decode straight back to the text, so they are content too.
            debug!("Generated {} tokens", generated.len());
            // A Harmony vocabulary keeps its channel tokens in the text, for the API to
            // split the analysis from the answer; any other drops its special tokens.
            // The markers the API parses are exempted when the vocabulary is loaded, so the
            // rest of the control tokens are always dropped here.
            let skip_special = true;
            let text = state.tokenizer.decode(&generated, skip_special)
                .map_err(|e| anyhow!("Decode error: {}", e))?;

            debug!("Decoded {} chars", text.len());
            {
                let (macs, calls) = crate::tensor::quant_cpu::take_cpu_mac_counters();
                if calls > 0 && eval_count > 0 {
                    let bytes = crate::tensor::quant_cpu::take_cpu_bytes();
                    info!("🧮 cpu work: {:.2} GMAC/token, {:.1} MB/token, {} calls/token",
                        macs as f64 / 1e9 / eval_count as f64,
                        bytes as f64 / 1e6 / eval_count as f64,
                        calls / eval_count.max(1));
                }
            }
            let decode_tok_s = if eval_duration > 0 {
                eval_count as f64 / (eval_duration as f64 / 1e9)
            } else {
                0.0
            };
            if head_capable {
                state.model.draft_head_capture(false);
            }
            info!("✅ Generated {} tokens ({:.1} tok/s, prefill {:.1}ms)",
                eval_count, decode_tok_s, prompt_eval_duration as f64 / 1e6,
            );
            // Recorded HERE because this is where the figures already exist: a meter fed from
            // a handler would miss whichever path did not go through it, and a node that
            // under-reports its own speed is one the cluster stops sending work to.
            // Prefill is recorded too: on short replies it is the dominating fixed cost,
            // and a router that only knows decode prices every hand-over as free to start.
            let prefill_tok_s = if prompt_eval_duration > 0 {
                prompt_tokens.len() as f64 / (prompt_eval_duration as f64 / 1e9)
            } else {
                0.0
            };
            crate::distributed::rate_meter::record_generation(
                &metered_model, prefill_tok_s, decode_tok_s, eval_count);
            crate::request_metrics::record_outcome(
                &metered_model,
                probe.as_deref(),
                crate::request_metrics::RequestOutcome {
                    figures: crate::request_metrics::RequestFigures {
                        queue_s,
                        prefill_s: prompt_eval_duration as f64 / 1e9,
                        decode_s: eval_duration as f64 / 1e9,
                        prompt_tokens: (prompt_tokens.len() + audio_positions + vision_positions)
                            as u64,
                        cached_prompt_tokens: cached_tokens as u64,
                        generated_tokens: eval_count,
                    },
                    drafted: spec_drafted + pld_stats_drafted,
                    accepted: spec_accepted + pld_stats_accepted,
                    kv: crate::request_metrics::KvPlace::of(
                        state.model.kv_len(),
                        state.model.kv_capacity(),
                    ),
                },
            );
            // The acceptance rate is the only number that says whether speculation is
            // paying for itself. This path was counting it and throwing it away, so a
            // drafter that had stopped helping would have looked exactly like one that
            // was - the streaming path has reported it all along.
            state.model.rerank_hot_experts();
            crate::inference::place::heap::release_retained();
            if let Some(path) = config.expert_profile_save.as_deref() {
                if let Some(profile) = state.model.expert_profile() {
                    if let Err(e) = profile.write(std::path::Path::new(path)) {
                        warn!("expert profile not saved: {e}");
                    }
                }
            }
            if let (Some(a), Some(b)) = (cache_at_start, state.model.expert_cache_counters()) {
                let routed = b.0.saturating_sub(a.0);
                info!(
                    "expert cache over the decode: {:.1}% of {routed} routed experts on the card",
                    100.0 * b.1.saturating_sub(a.1) as f64 / routed.max(1) as f64
                );
            }
            if spec_drafted > 0 || head_cycles > 0 || head_empty > 0 {
                let (next_length, summary) = {
                    let length = spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner());
                    (length.next(), length.summary())
                };
                info!(
                    "Spec decode done: drafted={spec_drafted} accepted={spec_accepted} ({}%), next draft length {next_length}; head: {head_cycles} verifies ({head_recorded} recorded, settled in {:.1} ms each), {head_empty} steps without a guess; {summary}",
                    (spec_accepted * 100) / spec_drafted.max(1),
                    settle_secs * 1e3 / settles.max(1) as f64,
                );
            }

            let finish_reason = if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                FinishReason::Disconnect
            } else if let Some(hit) = stop_tracker.matched() {
                FinishReason::StopSequence(hit.to_string())
            } else if ends.contains(&next_token) {
                FinishReason::Eos
            } else {
                FinishReason::MaxTokens
            };
            Ok(GenerationResult {
                text,
                tokens: {
                    let mut full = prompt_tokens.clone();
                    full.extend_from_slice(&generated);
                    full
                },
                prompt_eval_count: prompt_token_count,
                prompt_eval_duration,
                eval_count,
                eval_duration,
                cached_prompt_tokens: cached_tokens as u64,
                finish_reason,
                // One entry per token written.
                // The draw that ended the generation is not a token written.
                logprobs: {
                    let mut written = logprob_acc;
                    written.truncate(generated.len());
                    written
                },
            })
        }).await
            .map_err(|e| format!("spawn_blocking error: {e}").into());

        // Handle nested Result types
        match inner_result {
            Ok(Ok(text)) => Ok(text),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e),
        }
    }
}

/// Whether a prompt left the rotary position of its next token behind the cache length.
///
/// A spliced vision prefill returns `next_pos`, the position past every rotated one.
/// An image run of `h x w` tokens advances that position by `max(h, w)` only.
/// A cache length unknown to the model counts as behind.
pub(super) fn rope_runs_behind_cache(
    spliced: bool,
    next_pos: Option<usize>,
    cache_len: Option<usize>,
) -> bool {
    spliced && cache_len != next_pos
}

#[cfg(test)]
mod tests {
    use super::rope_runs_behind_cache;

    /// A spliced grid larger than one row leaves the position behind the cache.
    #[test]
    fn a_spliced_grid_leaves_the_position_behind_the_cache() {
        assert!(rope_runs_behind_cache(true, Some(60), Some(406)));
        assert!(rope_runs_behind_cache(true, Some(60), None));
    }

    /// A prompt without a spliced grid, or one whose position met the cache, steps as text.
    #[test]
    fn a_position_at_the_cache_length_steps_as_text() {
        assert!(!rope_runs_behind_cache(false, None, Some(406)));
        assert!(!rope_runs_behind_cache(false, Some(406), Some(406)));
        assert!(!rope_runs_behind_cache(true, Some(406), Some(406)));
    }
}
