//! Part of `impl LlmEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::params::{FinishReason, TokenLogprob};
use super::*;
use crate::inference::engine::decode_step::record_logprobs;
use crate::inference::place::ladder::is_out_of_memory;

impl LlmEngine {
    /// Generate stream - returns channel receiver for streaming tokens with real model inference
    /// True if the loaded model is served through the continuous-batch worker
    /// (so the HTTP layer can skip the single-request gate -> requests batch).
    pub async fn is_continuous(&self) -> bool {
        matches!(self.model_state.lock().await.as_ref(),
            Some(s) if s.model.batched_server().is_some())
    }

    /// Counts a request as running on this engine until the returned guard drops, and says
    /// whether it should move the model into its batch worker (see `batching`). That move is
    /// [`Self::serve_batched`], made by the request once it holds the serial gate: a serial
    /// generation takes the model lock a step at a time and holds the gate throughout, so only
    /// the gate keeps the move off a running answer.
    pub async fn admit_request(&self) -> super::ActiveRequest {
        // A request counts on the cards of the listed model, or on every card before one is.
        let mut request = match self.listed_cards() {
            Some(cards) => super::batching::ActiveRequest::enter_on(&self.active, cards),
            None => super::batching::ActiveRequest::enter(&self.active),
        };
        let batched = self.is_continuous().await;
        let switch = self
            .batching
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .arrive(request.others(), batched);
        match switch {
            super::batching::Switch::Stay => {}
            super::batching::Switch::ToBatched => request.want_batched(),
            super::batching::Switch::ToSerial => request.want_serial(),
        }
        request
    }

    /// Takes the model out of its batch worker for a lone request the serial path serves
    /// faster. Does nothing when the worker still streams to another request.
    pub async fn serve_alone_serially(&self) {
        // A request admitted since the choice keeps the model in its worker.
        if self.active.load(std::sync::atomic::Ordering::Acquire) > 1 {
            return;
        }
        let started = std::time::Instant::now();
        let mut guard = self.model_state.lock().await;
        if let Some(state) = guard.as_mut() {
            if state.model.batched_server().is_some() && super::load::demote_to_serial(state) {
                info!(
                    "{}: a lone request decodes faster serially, moved out in {:.0} ms",
                    state.name,
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }

    /// Takes the model out of its batch worker when no request runs on it.
    /// Says whether no model serves from the worker.
    ///
    /// The requests are counted under the model lock.
    /// A request admitted after the count finds the model on the serial path.
    pub async fn leave_idle_worker(&self) -> bool {
        let mut guard = self.model_state.lock().await;
        let Some(state) = guard.as_mut() else {
            return true;
        };
        if state.model.batched_server().is_none() {
            return true;
        }
        if self.active.load(std::sync::atomic::Ordering::Acquire) > 0 {
            return false;
        }
        let left = super::load::demote_to_serial(state);
        if left {
            info!(
                "{}: a request the worker cannot serve came: serving serially",
                state.name
            );
        }
        left
    }

    /// Returns once no admitted request runs on the batch worker.
    /// Returns at once when the model serves serially.
    pub async fn until_worker_idle(&self) {
        if !self.is_continuous().await
            || self.active.load(std::sync::atomic::Ordering::Acquire) == 0
        {
            return;
        }
        let active = std::sync::Arc::clone(&self.active);
        let _ =
            tokio::task::spawn_blocking(move || super::batching::wait_no_request(&active)).await;
    }

    /// Returns once the model serves from its batch worker.
    pub async fn until_continuous(&self) {
        self.batching.until(|| self.is_continuous()).await
    }

    /// Records `seconds` a request waited for a lone serial request to move into the worker.
    pub fn note_move_wait(&self, seconds: f64) {
        self.batching
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_move_wait(seconds);
    }

    /// Whether a lone request on the serial path may move into the batch worker when another
    /// request arrives: the model can batch and no request holds it serial.
    pub(super) async fn hands_over_to_worker(&self) -> bool {
        let signal_allows = {
            let s = self.batching.lock().unwrap_or_else(|e| e.into_inner());
            !s.cannot_batch() && !s.serial_needed()
        };
        signal_allows
            && self
                .model_state
                .lock()
                .await
                .as_ref()
                .is_some_and(|s| s.model.cb_eligible_gpu())
    }

    /// Takes the model out of its batch worker for a request that only the serial path
    /// serves, and keeps an idle arrival from moving it back. Does nothing when the worker
    /// still streams to another request.
    pub async fn serve_serially(&self) {
        self.batching
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mark_serial_needed();
        let mut guard = self.model_state.lock().await;
        if let Some(state) = guard.as_mut() {
            if super::load::demote_to_serial(state) {
                info!(
                    "{}: a request needs serial decode - serving serially",
                    state.name
                );
            }
        }
    }

    /// Keeps lone requests on one path: the batch worker when `batched`, the serial path
    /// otherwise.
    /// The other path is recorded as the slowest decode a rate can say.
    #[cfg(test)]
    pub(crate) fn hold_lone_requests_on(&self, batched: bool) {
        use super::batching::{LoneDecode, LonePath};
        let decode = |rate: f64| LoneDecode {
            tokens: 1,
            rate,
            drafted: 0.0,
            lookup: 1.0,
            prompt_tokens: 0,
            prompt_rate: None,
        };
        let (held, other) = match batched {
            true => (LonePath::Batched, LonePath::Serial),
            false => (LonePath::Serial, LonePath::Batched),
        };
        let mut signal = self.batching.lock().unwrap_or_else(|e| e.into_inner());
        signal.record(held, decode(f64::MAX));
        signal.record(other, decode(f64::MIN_POSITIVE));
    }

    /// Moves the model into its batch worker. Called by a request that holds the serial gate,
    /// so no serial generation is running. Says whether the model serves from its worker.
    pub async fn serve_batched(&self) -> bool {
        let started = std::time::Instant::now();
        let moved = {
            let mut guard = self.model_state.lock().await;
            let Some(state) = guard.as_mut() else {
                return false;
            };
            let moved = super::load::promote_to_batched(state);
            if moved {
                info!(
                    "{}: serving batched, moved in {:.0} ms",
                    state.name,
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
            moved
        };
        if moved {
            self.batching.note_moved();
        } else {
            self.batching
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .mark_cannot_batch();
        }
        moved
    }

    /// Stream a request through the continuous-batch worker: tokenize, submit
    /// with the resolved sampling controls, and pump the worker's token channel
    /// back as incrementally-detokenized text chunks (same NDJSON shape the
    /// serial path emits). Stops on any of the request's end tokens, a stop sequence, or
    /// max_tokens.
    pub(super) fn stream_via_cb(
        &self,
        server: std::sync::Arc<dyn crate::inference::serve::continuous_serve::BatchedServer>,
        tokenizer: std::sync::Arc<Tokenizer>,
        eos_set: Vec<u32>,
        ctx_len: usize,
        defaults: super::generation_defaults::GenerationDefaults,
        prompt: &str,
        params: GenerationParams,
    ) -> tokio::sync::mpsc::Receiver<Result<String, String>> {
        let tokens: Vec<u32> = match super::encode_prompt(&tokenizer, prompt) {
            Ok(e) => request_prompt_tokens(&params, e.get_ids()),
            Err(e) => {
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, String>>(1);
                let _ = tx.try_send(Err(format!("Tokenization: {e}")));
                return rx;
            }
        };
        self.stream_tokens_via_cb(
            server, tokenizer, eos_set, ctx_len, defaults, tokens, params, None,
        )
    }

    /// Writes in the batch worker the rest of a lone request that decoded serially until
    /// another request arrived: `prior` generated tokens follow `prompt`, and `remaining` more
    /// may come. The text goes to `tx`, after the text already sent for `prior`.
    /// `serial` holds the figures of the serial part, recorded with the worker's part.
    pub(super) fn continue_in_worker(
        &self,
        prompt: Vec<u32>,
        prior: Vec<u32>,
        remaining: usize,
        params: GenerationParams,
        serial: SerialPart,
        tx: &tokio::sync::mpsc::Sender<Result<String, String>>,
    ) {
        self.batching
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_handover();
        if remaining == 0 {
            if let Some(p) = params.probe.as_deref() {
                p.note_end(FinishReason::MaxTokens);
            }
            crate::request_metrics::record_outcome(
                &self.config.model_id,
                params.probe.as_deref(),
                serial.outcome,
            );
            return;
        }
        let parts = self.model_state.blocking_lock().as_ref().and_then(|state| {
            let server = state.model.batched_server()?;
            Some((
                server,
                std::sync::Arc::clone(&state.tokenizer),
                params
                    .rules
                    .end_tokens(state.eos_token_id, &state.eos_token_ids_extra),
                state.context_length,
                state.generation_defaults.clone(),
            ))
        });
        let Some((server, tokenizer, eos_set, ctx_len, defaults)) = parts else {
            let _ = tx.blocking_send(Err("the model left its batch worker".into()));
            return;
        };
        let mut tokens = prompt;
        tokens.extend_from_slice(&prior);
        let mut rx = self.stream_tokens_via_cb(
            server,
            tokenizer,
            eos_set,
            ctx_len,
            defaults,
            tokens,
            params,
            Some(Resume {
                prior,
                max_new: remaining,
                serial,
            }),
        );
        while let Some(message) = rx.blocking_recv() {
            if tx.blocking_send(message).is_err() {
                break;
            }
        }
    }

    /// Streams `tokens` through the continuous-batch worker. A `resume` continues an answer
    /// begun on the serial path: its tokens are part of `tokens`, its text was sent, and the
    /// figures of the request are those the serial path recorded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stream_tokens_via_cb(
        &self,
        server: std::sync::Arc<dyn crate::inference::serve::continuous_serve::BatchedServer>,
        tokenizer: std::sync::Arc<Tokenizer>,
        eos_set: Vec<u32>,
        ctx_len: usize,
        defaults: super::generation_defaults::GenerationDefaults,
        tokens: Vec<u32>,
        mut params: GenerationParams,
        resume: Option<Resume>,
    ) -> tokio::sync::mpsc::Receiver<Result<String, String>> {
        use crate::inference::serve::continuous_batch::SamplingParams;
        use crate::inference::serve::continuous_serve::CbToken;
        params = params.with_default_stops(&defaults.stop);
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, String>>(4096);
        let resolved = resolve_gen_params(&params, &defaults, ctx_len, tokens.len());
        // The window of the next placement takes the prompts the model is asked for.
        self.pace
            .note_context((tokens.len() + self.answer_tokens(params.max_tokens)) as u64);
        let max_new = resume
            .as_ref()
            .map_or(resolved.max_tokens, |r| r.max_new)
            .max(1);
        // Mirror build_sampling_from: top_k>0 gates TopK; top_p<1.0 gates TopP;
        // temperature==0 (penalty<=1) ⇒ exact argmax in the worker's sampler.
        let sampling = SamplingParams {
            temperature: resolved.temperature as f64,
            top_k: if resolved.top_k > 0 {
                Some(resolved.top_k)
            } else {
                None
            },
            top_p: if resolved.top_p < 1.0 {
                Some(resolved.top_p as f64)
            } else {
                None
            },
            repeat_penalty: resolved.repeat_penalty,
            repeat_last_n: resolved.repeat_last_n,
            seed: resolved.seed,
            // The worker's own end tokens unless the request changes them.
            ends: (params.rules.ignore_eos || !params.rules.stop_token_ids.is_empty())
                .then(|| eos_set.clone()),
        };
        let stops = params.stop_sequences.clone();
        let (model_id, prompt_len) = (self.config.model_id.clone(), tokens.len());
        let submitted = std::time::Instant::now();
        let probe = params.probe.clone();
        let (active, batching) = (self.active.clone(), self.batching.clone());
        let lone_at_submit = active.load(std::sync::atomic::Ordering::Acquire) == 1;
        let (prior, serial, prompt_tokens) = match resume {
            Some(r) => (Some(r.prior), Some(r.serial), Vec::new()),
            None => (None, None, tokens.clone()),
        };
        let cache_tokens = server.cache_tokens();
        // A resumed answer reported its prompt on the serial path.
        let watch = probe.clone().filter(|_| prior.is_none());
        let cb_rx = server.submit_cb(tokens, max_new, sampling, watch, params.cancel.clone());
        std::thread::spawn(move || {
            let resumed = prior.is_some();
            let mut gen: Vec<u32> = prior.unwrap_or_default();
            let mut emitted = if resumed {
                tokenizer.decode(&gen, true).unwrap_or_default()
            } else {
                String::new()
            };
            // A Harmony vocabulary keeps its channel tokens in the text, for the API to
            // split the analysis from the answer; any other drops its special tokens.
            // The markers the API parses are exempted when the vocabulary is loaded, so the
            // rest of the control tokens are always dropped here.
            let skip_special = true;
            // What is safe to send, given every token but the last.
            //
            // Detokenisation is not monotonic: the last token's rendering can change when
            // the next one arrives - a character whose bytes span two tokens, a merge
            // that reflows the space before it - so the text grown from a whole decode
            // can fail to extend what was already sent. Skipping the token then, which is
            // what this did, dropped it from the answer for good and left every later
            // comparison measured against a prefix that no longer existed: characters
            // vanished from the middle of words, and a resync repeated the ones around
            // them. Holding the last token back costs one token of latency and makes the
            // stream and the finished answer the same text.
            let settled = |gen: &[u32]| -> Option<String> {
                let keep = gen.len().checked_sub(1)?;
                tokenizer.decode(&gen[..keep], skip_special).ok()
            };
            let mut stopped_early = false;
            // Why the answer ends: every way out of the loop below sets it.
            let mut end: FinishReason;
            let (mut admitted, mut first_token) = (None, None);
            // When this request became the only one in the worker, and its token count then.
            let mut alone_since: Option<(std::time::Instant, usize)> = None;
            loop {
                let t = match cb_rx.recv() {
                    Ok(CbToken::Tok(t)) => t,
                    Ok(CbToken::Admitted {
                        at,
                        cached_prompt_tokens,
                    }) => {
                        admitted = Some((at, cached_prompt_tokens));
                        // The worker read the prompt beyond the cached share before it
                        // sent this marker.
                        if let Some(p) = probe.as_deref().filter(|_| !resumed) {
                            let read = super::handover_rate::tokens_read(
                                prompt_len,
                                cached_prompt_tokens,
                                false,
                            ) as u64;
                            p.note_prefill(read, read);
                        }
                        continue;
                    }
                    Ok(CbToken::Done(why)) => {
                        end = worker_end(why);
                        break;
                    }
                    // An answer the worker cannot finish ends with an error, not as a
                    // finished answer.
                    Ok(CbToken::Failed(why)) => {
                        let _ = tx.blocking_send(Err(why));
                        return;
                    }
                    Err(_) => {
                        let _ = tx.blocking_send(Err(
                            "the batch worker ended before the answer did".to_string(),
                        ));
                        return;
                    }
                };
                first_token.get_or_insert_with(std::time::Instant::now);
                if eos_set.contains(&t) {
                    end = FinishReason::Eos;
                    break;
                }
                gen.push(t);
                // A request that shares the worker again starts its alone stretch over.
                let alone = active.load(std::sync::atomic::Ordering::Acquire) == 1;
                match (alone, alone_since.is_some()) {
                    (true, false) => alone_since = Some((std::time::Instant::now(), gen.len())),
                    (false, true) => alone_since = None,
                    _ => {}
                }
                if let Some(p) = probe.as_deref() {
                    p.note_decoded(gen.len() as u64);
                }
                let Some(text) = settled(&gen) else { continue };
                if text.len() <= emitted.len() || !text.starts_with(&emitted) {
                    continue;
                }
                // Stop sequence: emit text up to it, then finish.
                if let Some((pos, stop)) = first_stop(&stops, &text) {
                    if pos > emitted.len() {
                        let _ = tx.blocking_send(Ok(text[emitted.len()..pos].to_string()));
                    }
                    end = FinishReason::StopSequence(stop);
                    stopped_early = true;
                    break;
                }
                let delta = text[emitted.len()..].to_string();
                emitted = text;
                if tx.blocking_send(Ok(delta)).is_err() {
                    end = FinishReason::Disconnect;
                    stopped_early = true;
                    break;
                }
            }
            // The token that was being held back, and anything the last decode reflowed.
            if !stopped_early {
                if let Ok(full) = tokenizer.decode(&gen, skip_special) {
                    let (cut, stop) = first_stop(&stops, &full).unzip();
                    let cut = cut.unwrap_or(full.len());
                    if full.starts_with(&emitted) && cut > emitted.len() {
                        let _ = tx.blocking_send(Ok(full[emitted.len()..cut].to_string()));
                    }
                    if let Some(stop) = stop {
                        end = FinishReason::StopSequence(stop);
                    }
                }
            }
            if let Some(p) = probe.as_deref() {
                p.note_end(end);
            }
            let done = std::time::Instant::now();
            // The last request of a burst decoded alone once the others ended: the worker's
            // rate alone.
            let alone_to_end = active.load(std::sync::atomic::Ordering::Acquire) == 1;
            if let Some((at, from)) = alone_since.filter(|_| alone_to_end && !lone_at_submit) {
                let tail = gen.len() - from;
                if let Some(rate) =
                    lone_rate(tail + 1, done.saturating_duration_since(at).as_secs_f64())
                {
                    batching
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record_worker_tail(super::batching::LoneDecode {
                            tokens: tail,
                            rate,
                            drafted: 0.0,
                            lookup: super::batching::lookup_share(&prompt_tokens, &gen),
                            prompt_tokens: 0,
                            prompt_rate: None,
                        });
                }
            }
            // A moved request reports its serial part and the worker's part together.
            if let Some(SerialPart { moved, mut outcome }) = serial {
                outcome.figures.decode_s += done.saturating_duration_since(moved).as_secs_f64();
                outcome.figures.generated_tokens = gen.len() as u64;
                crate::request_metrics::record_outcome(&model_id, probe.as_deref(), outcome);
                return;
            }
            // A request alone in the worker from its submission to its end decoded alone.
            if lone_at_submit && active.load(std::sync::atomic::Ordering::Acquire) == 1 {
                if let Some(rate) = first_token
                    .and_then(|at| lone_rate(gen.len(), done.duration_since(at).as_secs_f64()))
                {
                    let (prompt_read, prompt_s) = admitted.map_or((0, 0.0), |(at, cached)| {
                        (
                            super::handover_rate::tokens_read(prompt_len, cached, false),
                            first_token
                                .map_or(0.0, |t| t.saturating_duration_since(at).as_secs_f64()),
                        )
                    });
                    let decode = super::batching::LoneDecode {
                        tokens: gen.len(),
                        rate,
                        drafted: 0.0,
                        lookup: super::batching::lookup_share(&prompt_tokens, &gen),
                        prompt_tokens: prompt_read,
                        prompt_rate: super::batching::LoneDecode::prompt_rate(
                            prompt_read,
                            prompt_s,
                        ),
                    };
                    batching
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record(super::batching::LonePath::Batched, decode);
                }
            }
            if let Some((at, cached)) = admitted {
                // The same line the serial path logs for its prompt.
                info!(
                    "prompt: {} tokens, {} already read, {} read now in {} ms",
                    prompt_len,
                    cached,
                    prompt_len.saturating_sub(cached),
                    first_token
                        .unwrap_or(done)
                        .saturating_duration_since(at)
                        .as_millis()
                );
                // The worker does not speculate: no draft is reported.
                // The request's place is its sequence in the worker's shared pool.
                crate::request_metrics::record_outcome(
                    &model_id,
                    probe.as_deref(),
                    crate::request_metrics::RequestOutcome {
                        figures: crate::request_metrics::RequestFigures::batched(
                            &crate::request_metrics::BatchedTimeline {
                                submitted,
                                admitted: at,
                                first_token,
                                done,
                            },
                            prompt_len as u64,
                            cached as u64,
                            gen.len() as u64,
                        ),
                        kv: crate::request_metrics::KvPlace::of(
                            Some(prompt_len + gen.len()),
                            Some(cache_tokens),
                        ),
                        ..Default::default()
                    },
                );
            }
        });
        rx
    }

    /// Streams a generation through the out-of-memory recovery stages of
    /// [`crate::inference::place::recover::retry_on_oom`]. An attempt counts as out of
    /// memory when it fails to start or when its first message is an out-of-memory error;
    /// such an attempt is drained, so its producer has ended, before the next
    /// one starts. Once a message has been delivered, errors pass through.
    pub async fn generate_stream(
        &self,
        prompt: &str,
        params: GenerationParams,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<String, String>>, Box<dyn std::error::Error>>
    {
        let max_tokens = params.max_tokens.map(|n| n as u64);
        let params = GenerationParams {
            cache_scope: crate::inference::engine::cache_scope::CacheScope::current(),
            ..params
        };
        // The prompt's memory is declared to the other placements while the request starts.
        let _work = self.declare_request_work().await;
        let started = crate::inference::place::recover::retry_on_oom_for(
            &self.config.model_id,
            &self.config.model_id,
            || async {
                let mut rx = self.generate_stream_once(prompt, params.clone()).await?;
                let first = rx.recv().await;
                if opens_out_of_memory(&first) {
                    while rx.recv().await.is_some() {}
                }
                Ok::<_, Box<dyn std::error::Error>>((first, rx))
            },
            // An abandoned request is not run again.
            |outcome| match outcome {
                _ if params.cancelled() => None,
                Err(e) if is_out_of_memory(e) => Some(e.to_string()),
                Ok((first @ Some(Err(e)), _)) if opens_out_of_memory(first) => Some(e.clone()),
                _ => None,
            },
            release_cuda_pools,
            || crate::inference::place::vram_manager::evict_idle_llm(&self.config.model_id),
            |_, oom| async move { (!self.reload_further_off().await).then(|| Err(oom.into())) },
        )
        .await;
        let (first, rx) = started?;
        if let Some(Err(e)) = first.as_ref().filter(|_| !params.cancelled()) {
            if is_out_of_memory(e) {
                error!(
                    "{}: the out-of-memory ladder ended without room for the request: {e}",
                    self.config.model_id
                );
            }
        }
        // A step that runs out of card memory once the answer began places the model again,
        // and the answer goes on from the text it wrote: no out-of-memory error reaches the
        // client.
        let said = match &first {
            Some(Ok(text)) => text.clone(),
            _ => String::new(),
        };
        let engine = self.clone_for_spec();
        let prompt_owned = prompt.to_string();
        let resumed = params.clone();
        let cancel = params.cancel.clone();
        let rx = forward_through_oom(
            rx,
            said,
            move || {
                cancel
                    .as_ref()
                    .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
            },
            move |said, pieces, message| {
                let engine = engine.clone_for_spec();
                let prompt = format!("{prompt_owned}{said}");
                let params = GenerationParams {
                    max_tokens: resumed.max_tokens.map(|n| n.saturating_sub(pieces)),
                    ..resumed.clone()
                };
                async move { engine.resume_answer(&prompt, params, message).await }
            },
        );
        // The request runs beside another engine when the process runs more requests than
        // this engine does.
        let (_, running) = super::batching::requests_on(None);
        let beside = running > self.in_flight();
        let rx = self.pace.watch(rx, max_tokens, beside);
        Ok(match first {
            Some(first) => prepend_message(first, rx),
            None => rx,
        })
    }

    /// An answer that ran out of card memory with `message` after it began, read on from
    /// `prompt`, the request's prompt and the text written so far: the out-of-memory ladder
    /// starts at the step after the failed attempt, and the model is placed again as it lacks.
    async fn resume_answer(
        &self,
        prompt: &str,
        params: GenerationParams,
        message: String,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<String, String>>, String> {
        let _work = self.declare_request_work().await;
        let started = crate::inference::place::recover::retry_on_oom_after(
            &self.config.model_id,
            &self.config.model_id,
            message,
            || async {
                let mut rx = match self.generate_stream_once(prompt, params.clone()).await {
                    Ok(rx) => rx,
                    Err(e) => return Err(e.to_string()),
                };
                let first = rx.recv().await;
                if opens_out_of_memory(&first) {
                    while rx.recv().await.is_some() {}
                }
                Ok((first, rx))
            },
            |outcome| match outcome {
                _ if params.cancelled() => None,
                Err(e) if is_out_of_memory(e) => Some(e.clone()),
                Ok((first @ Some(Err(e)), _)) if opens_out_of_memory(first) => Some(e.clone()),
                _ => None,
            },
            release_cuda_pools,
            || crate::inference::place::vram_manager::evict_idle_llm(&self.config.model_id),
            |_, oom| async move { (!self.reload_further_off().await).then_some(Err(oom)) },
        )
        .await;
        let (first, rx) = started?;
        Ok(match first {
            Some(first) => prepend_message(first, rx),
            None => rx,
        })
    }

    /// One streamed generation, without out-of-memory recovery.
    pub(super) async fn generate_stream_once(
        &self,
        prompt: &str,
        params: GenerationParams,
    ) -> Result<tokio::sync::mpsc::Receiver<Result<String, String>>, Box<dyn std::error::Error>>
    {
        let arrived = std::time::Instant::now();
        if let Some(served) = self.text_to_text() {
            return Ok(self.stream_text_to_text(served, prompt, params));
        }
        // A grammar or token rules take the sequential path, one forward per token.
        if params.grammar.is_some() || params.rules.decodes_sequentially() {
            self.serve_serially().await;
            return self
                .generate_stream_sequential(prompt.to_string(), params)
                .await;
        }
        // A lone request that finds another admitted before it starts moves the model into its
        // worker and is served there.
        if self.active.load(std::sync::atomic::Ordering::Acquire) > 1
            && params.top_logprobs.is_none()
            && !self.is_continuous().await
            && self.hands_over_to_worker().await
        {
            self.serve_batched().await;
        }
        // Continuous-batch delegation: a CB-served model bypasses the serial
        // lock+forward decode entirely - submit to the background worker and
        // stream its tokens back. Greedy is bit-identical; sampling mirrors
        // build_sampling_from for parity with the serial path.
        {
            let guard = self.model_state.lock().await;
            match guard.as_ref() {
                None => return Err("Model not loaded.".into()),
                Some(state) => {
                    if let Some(server) = state.model.batched_server() {
                        let tokenizer = std::sync::Arc::clone(&state.tokenizer);
                        let eos_set = params
                            .rules
                            .end_tokens(state.eos_token_id, &state.eos_token_ids_extra);
                        let ctx_len = state.context_length;
                        let defaults = state.generation_defaults.clone();
                        drop(guard);
                        return Ok(self.stream_via_cb(
                            server, tokenizer, eos_set, ctx_len, defaults, prompt, params,
                        ));
                    }
                }
            }
        }

        let model_state = self.model_state.clone();
        let drawn_logprobs = params.drawn_logprobs.clone();
        let sessions = self.sessions.clone();
        let session_id = params.session_id.clone();
        let cache_scope = params.cache_scope;
        let config = self.config.clone();
        let kv_disk = self.kv_disk.clone();
        let prompt = prompt.to_string();
        // Buffer-size 4096 (vs prior 64): with the prior buffer, after
        // 64 chunks the engine's `blocking_send` blocks waiting for the
        // axum-side async_stream to drain. The wait adds ~50-80ms of
        // engine-side wall to streaming over long generations. With a
        // generous buffer the engine produces freely; the consumer
        // drains in parallel. Memory cost is tiny (a few KB of String
        // pointers per slot).
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, String>>(4096);

        // Bench-fairness fix: capture engine-pure compute time into
        // a shared slot the HTTP handler reads for the stream final
        // chunk. compute_ns measures forward+sample work only,
        // EXCLUDING stream_token's tokenizer decode and the blocking_send
        // back-pressure - matches Ollama's eval_duration semantics so
        // lokprof computes comparable tok/s in stream mode.
        let stream_stats_slot = self.stream_stats_slot();
        let answer_tokens = self.answer_tokens(params.max_tokens);
        let context_pace = self.pace.clone();
        // Spec-decode: capture the drafter engine + a runtime Handle. The stream
        // decode runs on a raw std::thread with NO tokio context, so the lazy drafter
        // load (async, !Send) needs an explicit Handle::block_on. Off unless
        // a drafter is configured; output correctness is structural (target verify
        // unchanged - the drafter only proposes).
        let spec_engine = self.clone_for_spec();
        let spec_rt = tokio::runtime::Handle::current();
        let probe = params.probe.clone();
        let cancel = params.cancel.clone();
        // A lone request moves into the batch worker when another request arrives.
        // A request that reads log-probabilities stays where they are drawn.
        let mut hand_over = params.top_logprobs.is_none() && self.hands_over_to_worker().await;
        let hand_over_params = params.clone();

        std::thread::spawn(move || {
            let _prefill = crate::request_metrics::bind_prefill(probe.clone(), cancel);
            let stream_start = std::time::Instant::now();
            let locked;
            #[allow(unused_assignments)]
            let mut prefill_end: Option<std::time::Instant> = None;
            // Accumulates compute (forward + sample) between stream_token
            // calls. iter_compute_start is reset after each stream_token
            // returns; before the NEXT stream_token call we add the
            // elapsed compute work.
            let mut compute_ns: u64 = 0;
            #[allow(unused_assignments)]
            let mut iter_compute_start: Option<std::time::Instant> = None;
            // Where a step's iteration goes besides its cycle: from the loop's top to the
            // head's draft, and from the cycle's commit to the next loop top.
            let mut loop_iters = 0u64;
            let mut loop_before_ns = 0u64;
            let mut loop_after_ns = 0u64;
            let mut cycle_end: Option<std::time::Instant> = None;
            let mut head_attempt_ns = 0u64;
            // The plain step's parts in the drafting loop: the launch, the wait, the sample.
            let (mut plain_launch_ns, mut plain_wait_ns, mut plain_sample_ns, mut plain_steps) =
                (0u64, 0u64, 0u64, 0u64);
            // A window's iteration besides its replay: before the verify (the draft's rows
            // staged), and from its commit to the cycle's end.
            let mut window_before_ns = 0u64;
            let mut window_tail_ns = 0u64;
            let mut window_iters = 0u64;
            // Phase 1: Setup + tokenize + batched prefill (with lock)
            #[cfg_attr(feature = "gpu", allow(unused_variables))]
            // The resolved sampling parameters travel as ONE value rather than as five
            // slots of this tuple. Spelled out here, spelled out again where the setup
            // block builds it and a third time where the block resolves it, the same list
            // said the same thing three times - and a knob added to it reached the decode
            // loop only if all three were remembered.
            // Log-probabilities gathered between two chunks, and the prompt tokens the
            // session cache already held: both outlive the prefill block.
            let mut logprob_buf: Vec<TokenLogprob> = Vec::new();
            // Entries moved to the request's queue.
            let mut logprobs_handed: usize = 0;
            let mut reused_prompt_tokens: usize;
            // A prompt a prefill peer handed over, recorded once the local read after it ends.
            let mut landed: Option<super::handover::Landed> = None;
            // The prompt tokens the request had to read when it arrived.
            let mut arrival_read = 0usize;
            // What the decode takes of a card beyond the request's start: the snapshots
            // leave that much room at the next request.
            let decode_free_start: Option<u64>;
            let audio_positions: usize;
            // The rows an image takes in the cache beyond the prompt's tokens.
            let mut vision_positions = 0usize;
            // A spliced vision prompt leaves the rotary position behind the cache length.
            // The recorded step and every draft verify place a token at the cache length.
            // Such a request decodes one eager step at a time, each step rotated at `pos`.
            let mut rope_behind_cache = false;
            // Whether the model's own draft head reads this request's prompt and decode steps.
            let head_capable: bool;
            let (
                mut next_token,
                mut pos,
                end_tokens,
                resolved,
                device_clone,
                mut logits_processor,
                prompt_tokens,
                _use_speculative,
                mut calibrator,
                default_stops,
            ) = {
                let mut guard = model_state.blocking_lock();
                // Requests to one model take it in turn: the wait for it is the request's queue.
                locked = std::time::Instant::now();
                let state = match guard.as_mut() {
                    Some(s) => s,
                    None => {
                        let _ = tx.blocking_send(Err("Model not loaded".to_string()));
                        return;
                    }
                };

                debug!("🎬 Starting streaming generation for model: {}", state.name);

                // Tokenize. The prompt text is user content; log its size only.
                debug!("Tokenizing prompt: {} chars", prompt.len());
                let encoding = match super::encode_prompt(&state.tokenizer, prompt.as_str()) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(format!("Tokenization: {e}")));
                        return;
                    }
                };
                // Vision requests splice image embeds into the prefill AFTER
                // tokenization - reserve their KV positions (see vision_extra_kv),
                // and reject outright when the image alone can't fit the window.
                let kv_window = effective_kv_window(
                    state.context_length,
                    config.context_length,
                    params.context_length,
                );
                let vision_extra = vision_extra_kv(state.image_embeds.as_ref())
                    + qwen35_vision_extra_kv(&state.qwen35_vision);
                if vision_extra >= kv_window {
                    let _ = tx.blocking_send(Err(format!(
                        "image occupies {vision_extra} KV positions but the context window is only \
                         {kv_window}; increase context_length / num_ctx or use a smaller image"
                    )));
                    return;
                }
                // qwen35-VL keeps its image as a single in-prompt sentinel token  -
                // clamp around it (the generic BOS+tail clamp would drop it).
                let qwen35_sentinel = if !state.qwen35_vision.is_empty() {
                    state.model.qwen35_image_token()
                } else {
                    None
                };
                // A clip's embeddings replace the placeholder inside the prompt; the prompt
                // is never clamped around them, a prompt that does not fit is refused.
                let audio_split = match audio_split_for(state, prompt.as_str(), &params, kv_window)
                {
                    Ok(a) => a,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        return;
                    }
                };
                let audio_extra = state
                    .audio
                    .as_ref()
                    .filter(|_| audio_split.is_some())
                    .and_then(|c| c.embeds.dim(1).ok())
                    .map_or(0, |n| n.saturating_sub(1));
                audio_positions = audio_extra;
                let windowed = match &audio_split {
                    Some(a) => Ok(a.tokens.clone()),
                    None => prompt_in_window(
                        request_prompt_tokens(&params, encoding.get_ids()),
                        kv_window - vision_extra,
                        params.max_tokens.unwrap_or(0),
                        qwen35_sentinel,
                    ),
                };
                let prompt_tokens: Vec<u32> = match windowed {
                    Ok(tokens) => tokens,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        return;
                    }
                };
                state.model.set_answer_tokens(answer_tokens);
                // The window of the next placement takes the prompts the model is asked for.
                context_pace.note_context((prompt_tokens.len() + answer_tokens) as u64);

                // Token ids decode back to the prompt, so only the count is logged.
                debug!("Prompt tokens: {}", prompt_tokens.len());

                // Where the prompt stops being the same in the conversation's next turn: a model
                // that cannot rewind its state keeps the state there.
                let boundary = if audio_split.is_none() && qwen35_sentinel.is_none() {
                    params.stable_prefix.and_then(|bytes| {
                        stable_prefix_tokens(
                            &state.tokenizer,
                            &encoding,
                            bytes,
                            prompt_tokens.len(),
                        )
                    })
                } else {
                    None
                };
                state.model.set_prefix_boundary(boundary);

                // Resolve generation parameters
                // Per-request num_ctx is clamped to the model's loaded context window.
                let effective_context = params
                    .context_length
                    .map(|c| c.min(state.context_length))
                    .unwrap_or(state.context_length);
                // Count the spliced image embeds toward the consumed KV so
                // max_tokens can't push decode past the allocated KV cap.
                let resolved = resolve_gen_params(
                    &params,
                    &state.generation_defaults,
                    effective_context,
                    prompt_tokens.len() + vision_extra + audio_extra,
                );
                let default_stops = state.generation_defaults.stop.clone();
                let device = state.device.clone();

                // Set inference modes before forward passes
                state
                    .model
                    .set_early_exit_threshold(params.early_exit_threshold);

                // -- Session-persistent KV cache -------------------------
                // If this request carries a session id whose cached tokens
                // are a strict prefix of the new prompt, skip re-prefilling
                // the common prefix: forward only the delta at offset = |prefix|.
                //
                // Vision case: cache positions [0, image_prefix_len) hold
                // the BOS + image-embed K/V from a prior request. Same
                // image (matching image_hash) + same image_prefix_len -> those
                // 730+ positions are automatically common. Then extend with
                // common text-tokens prefix from the post-image positions.
                let is_vision = state.model.is_vision_model() && state.image_embeds.is_some();
                let cur_image_hash: Option<u64> = if is_vision {
                    state.image_embed_cache.last()
                } else {
                    None
                };
                let cur_image_prefix_len: usize = if is_vision {
                    state
                        .image_embeds
                        .as_ref()
                        .and_then(|t| t.dim(1).ok())
                        .map(|n| 1 + n)
                        .unwrap_or(0)
                } else {
                    0
                };
                // Find the longest common prefix between any cached session
                // and the new prompt. Extends the
                // previous "same session_id only" matching to ALSO consider
                // OTHER sessions on the same model, so a fresh session that
                // happens to share a prompt prefix with a recently-finished
                // one can reuse that KV state. Single resident KV per
                // model means we can only match against ONE other session's
                // tokens (whichever the engine currently holds), but the
                // sessions table tells us which.
                let sessionless_text = audio_split.is_none()
                    && !is_vision
                    && qwen35_sentinel.is_none()
                    && session_id.is_none();
                let mut exact_logits = if sessionless_text {
                    exact_repeat(state, &sessions, &prompt_tokens, cache_scope)
                } else {
                    state.exact_prefill = None;
                    None
                };
                let session_start: usize = if exact_logits.is_some() {
                    // The prompt is the one the resident KV holds: nothing is left to prefill.
                    prompt_tokens.len()
                } else if audio_split.is_some() {
                    // The rows of a clip are in no token stream a prefix could match.
                    state.model.reset_kv_from(0);
                    0
                } else if is_vision && session_id.is_some() && cur_image_hash.is_some() {
                    // Vision prefix-KV reuse: match by image_hash + common text.
                    let sess_guard = sessions.blocking_lock();
                    let mut best: Option<(&str, usize, usize)> = None;
                    for (sid, sess) in sess_guard
                        .iter()
                        .filter(|(sid, _)| sid.as_str() == GLOBAL_PROMPT_CACHE_KEY)
                    {
                        if !sess.belongs_to(&state.name, cache_scope) {
                            continue;
                        }
                        if sess.image_hash != cur_image_hash {
                            continue;
                        }
                        if sess.image_prefix_len != cur_image_prefix_len {
                            continue;
                        }
                        // Image positions are common by hash match. Now extend
                        // with text tokens prefix.
                        // `kv_len` counts EVERY row written, image prefix included, so it
                        // is the cache length outright - and the ceiling on what any
                        // amount of text agreement can reuse. Deriving that length from
                        // the token list instead is the same defect the text path had:
                        // it names tokens the cache never received.
                        let total_in_cache = sess.kv_len;
                        let common_text = sess
                            .tokens
                            .iter()
                            .zip(prompt_tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        let total_common =
                            (sess.image_prefix_len + common_text).min(total_in_cache);
                        let request_match = session_id.as_deref() == Some(sid.as_str());
                        let take = match best {
                            None => true,
                            Some((_, prev_common, _)) => {
                                total_common > prev_common
                                    || (total_common == prev_common && request_match)
                            }
                        };
                        if take {
                            best = Some((sid.as_str(), total_common, total_in_cache));
                        }
                    }
                    match best {
                        None => 0,
                        Some((sid, total_common, total_in_cache)) => {
                            // If everything matches, leave the LAST token to
                            // prefill so we get fresh logits for decode start.
                            let new_full_len = cur_image_prefix_len + prompt_tokens.len();
                            let total_common = if total_common >= new_full_len {
                                new_full_len.saturating_sub(1)
                            } else {
                                total_common
                            };
                            if total_common < total_in_cache {
                                if state.model.capabilities().trim_kv {
                                    state.model.trim_kv(total_common);
                                    debug!(
                                        "♻️  Vision prefix reuse from session '{}': image+{} text tokens, trimmed to pos {}",
                                        sid, total_common - cur_image_prefix_len, total_common,
                                    );
                                    total_common
                                } else {
                                    debug!("VISION: no trim_kv support, falling back to cold");
                                    0
                                }
                            } else {
                                debug!("♻️  Vision prefix reuse from session '{}': strict extension at pos {}", sid, total_common);
                                total_common
                            }
                        }
                    }
                } else if is_vision {
                    0 // no session_id or no image_hash -> cold path
                } else if session_id.is_none() {
                    // ollama-parity GLOBAL prompt cache: a request without a session_id
                    // reuses the common prefix of the single RESIDENT KV (the last
                    // request's sequence, mirrored under GLOBAL_PROMPT_CACHE_KEY,
                    // in-memory only - never persisted). The SAME proven trim logic as
                    // the session path guarantees greedy-identical output (keep only the
                    // common prefix; re-prefill the divergent suffix + leave the last
                    // token on a full match).
                    // The resident KV serves only the caller that wrote it.
                    state.model.set_cache_scope(cache_scope);
                    let peer = config.prefill_peer.as_deref().filter(|_| {
                        super::handover::prompt_is_text_alone(state, audio_split.is_some())
                    });
                    if let Some(peer) = peer {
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
                        false,
                        kv_disk.as_deref(),
                        &|t| added.contains_key(&t),
                        config.fidelity.shifts_context(),
                        cache_scope,
                    )
                } else {
                    let sess_guard = sessions.blocking_lock();
                    // One KV is resident, and the entry under GLOBAL_PROMPT_CACHE_KEY
                    // is the sequence it holds. Every other session entry is token
                    // bookkeeping only: matching the prompt against it and trimming
                    // the resident KV to that length would serve another session's
                    // KV under this prompt's tokens. So the match is made against the
                    // resident entry alone, capped by what is actually in the cache.
                    let mut best: Option<(&str, usize, usize)> = None; // (sid, common, t_len)
                    for (sid, sess) in sess_guard
                        .iter()
                        .filter(|(sid, _)| sid.as_str() == GLOBAL_PROMPT_CACHE_KEY)
                    {
                        if !sess.belongs_to(&state.name, cache_scope) {
                            continue;
                        }
                        let t = &sess.tokens;
                        let common = t
                            .iter()
                            .zip(prompt_tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count()
                            .min(sess.kv_len);
                        if common == 0 {
                            continue;
                        }
                        let request_match = session_id.as_deref() == Some(sid.as_str());
                        let take = match best {
                            None => true,
                            Some((_, prev_common, _)) => {
                                common > prev_common || (common == prev_common && request_match)
                            }
                        };
                        if take {
                            best = Some((sid.as_str(), common, t.len()));
                        }
                    }
                    match best {
                        None => 0,
                        Some((sid, common, t_len)) => {
                            // Fix: when the new prompt is a strict
                            // prefix of the cached tokens (common >=
                            // prompt_tokens.len()), we MUST still trim the
                            // cache. Falling back to session_start=0 (the
                            // old "cold path") doesn't reset the cache:
                            // forward(prompt, index_pos=0) appends, so cache
                            // ends up with stale generated tokens from prior
                            // iters at positions [prompt_len, t_len) plus
                            // freshly-written prompt slots shifted by the
                            // cache offset. Attention then reads stale +
                            // misaligned K/V -> cyclic-3 non-determinism.
                            //
                            // Mirror the vision branch's "leave last token
                            // to prefill" policy: trim to prompt_len-1, then
                            // prefill 1 token so we get fresh decode-start
                            // logits. Cache slots [prompt_len-1, t_len) are
                            // now invalidated; only the 1 new token is
                            // appended on top of the trimmed cache.
                            let effective_common = common
                                .min(prompt_tokens.len())
                                .saturating_sub(if common >= prompt_tokens.len() { 1 } else { 0 });
                            if effective_common == 0 && common >= prompt_tokens.len() {
                                // prompt has 1 token (degenerate). Cold path.
                                if state.model.capabilities().trim_kv {
                                    state.model.trim_kv(0);
                                }
                                0
                            } else if common >= prompt_tokens.len() {
                                if state.model.capabilities().trim_kv {
                                    state.model.trim_kv(effective_common);
                                    debug!(
                                        "♻️  Prefix reuse from session '{}' (full match): stored={} prompt={} -> trim to {} + prefill last token",
                                        sid, t_len, prompt_tokens.len(), effective_common,
                                    );
                                    effective_common
                                } else {
                                    0
                                }
                            } else if common < t_len {
                                if state.model.capabilities().trim_kv {
                                    state.model.trim_kv(common);
                                    debug!(
                                        "♻️  Prefix reuse from session '{}': stored={} new={} common={} (trimmed to {})",
                                        sid, t_len, prompt_tokens.len(), common, common,
                                    );
                                    common
                                } else {
                                    debug!("Prefix reuse skipped: variant cannot trim KV");
                                    0
                                }
                            } else {
                                // common == t_len: new is a strict extension
                                debug!("♻️  Prefix reuse from session '{}': strict extension, skipping {} prefill tokens", sid, common);
                                common
                            }
                        }
                    }
                };
                let session_start =
                    honest_reuse_start(state.model.as_mut(), session_start, &prompt_tokens);
                reused_prompt_tokens = session_start;
                if session_start > 0 {
                    debug!(
                        "♻️  Session reuse: skipping prefill of {} tokens, \
                         prefilling only {} new tokens at offset {}",
                        session_start,
                        prompt_tokens.len() - session_start,
                        session_start,
                    );
                    // Same as the non-stream path: record the post-trim length NOW, so a
                    // request that never reaches its write-back cannot leave an entry
                    // claiming rows the trim removed. Understating is safe; the stale
                    // overstatement is what builds a mask for a KV that is not there.
                    // Vision sessions are keyed on their own entry and carry an image
                    // prefix that is not in `tokens`, so only the text cache is adjusted.
                    if !is_vision {
                        let mut g = sessions.blocking_lock();
                        if let Some(sess) = g.get_mut(GLOBAL_PROMPT_CACHE_KEY) {
                            sess.tokens.truncate(session_start);
                            sess.kv_len = session_start;
                        }
                    }
                }

                // Request-start graph hygiene (mirror of the non-stream path): the graphs
                // kept from the last request stay while the model's graph generation is the
                // one they were recorded at, the quantised caches' capture flags released for
                // the prefill; otherwise the stale per-layer graph buffers are dropped. Cheap;
                // does not touch KV contents.
                #[cfg(feature = "gpu")]
                if state.kept_graphs.current(state.model.graph_generation()) {
                    state.model.suspend_graph_captured();
                } else {
                    state.kept_graphs.clear();
                    state.model.note_graphs_kept(None);
                    state.model.invalidate_graph_state();
                }
                #[cfg(not(feature = "gpu"))]
                state.model.invalidate_graph_state();
                decode_free_start = state.model.free_device_memory();

                // Batched prefill - only the suffix beyond session_start.
                // For vision, session_start = image_prefix_len + text_common;
                // prompt_tokens is text-only, so subtract image_prefix_len.
                let text_start = if is_vision && session_start >= cur_image_prefix_len {
                    session_start - cur_image_prefix_len
                } else {
                    session_start
                };
                // A repeated prompt has nothing to prefill; the last token stands in for the
                // input the forward pass would have taken.
                let prefill_slice = &prompt_tokens[if exact_logits.is_some() {
                    text_start - 1
                } else {
                    text_start
                }..];
                // A model that came with a draft head reads the hidden state of every forward from
                // the prefill on: the head drafts from the state before the token it is given. A
                // prompt that starts after a cached prefix would leave the head without it.
                head_capable = text_start == 0
                    && config.recorded_drafts
                    && state.model.draft_head_capture(true);
                if head_capable {
                    state.model.draft_head_reset();
                    state.model.draft_head_vocab(&prompt_tokens);
                } else {
                    state.model.draft_head_capture(false);
                }
                let prefill_began = Instant::now();
                let mut prefill_skipped = false;
                let x = match Tensor::new(prefill_slice, &device).and_then(|t| t.unsqueeze(0)) {
                    Ok(t) => t,
                    Err(e) => {
                        let err_msg =
                            format!("❌ STREAMING PREFILL: Tensor creation failed: {}", e);
                        error!("{}", err_msg);
                        let _ = tx.blocking_send(Err(err_msg));
                        return;
                    }
                };
                debug!(
                    "🔄 STREAMING PREFILL: Processing {} prompt tokens at offset {}...",
                    prefill_slice.len(),
                    session_start
                );
                let mut qwen35_next_pos: Option<usize> = None;
                let mut logits = if let Some(a) = audio_split.as_ref() {
                    // The embeddings were encoded for this request; the sequence they make is
                    // as long as the prefill says, which is where decoding continues.
                    let embeds = match state.audio.as_ref().map(|c| c.embeds.clone()) {
                        Some(e) => e,
                        None => {
                            let _ = tx.blocking_send(Err(
                                "STREAMING PREFILL (audio): the clip was cleared".to_string(),
                            ));
                            return;
                        }
                    };
                    match state
                        .model
                        .forward_audio_spliced(&prompt_tokens, a.at, &embeds)
                    {
                        Ok((l, total)) => {
                            qwen35_next_pos = Some(total);
                            l
                        }
                        Err(e) => {
                            let err_msg = format!("STREAMING PREFILL (audio): Forward failed: {e}");
                            error!("{}", err_msg);
                            let _ = tx.blocking_send(Err(err_msg));
                            return;
                        }
                    }
                } else if !state.qwen35_vision.is_empty() {
                    let items = std::mem::take(&mut state.qwen35_vision);
                    // qwen35moe (Qwen3-VL) cold vision prefill: ViT + splice at
                    // the image_token sentinel + mRoPE-2D. Returns the continuing
                    // logical decode position (image compresses positions).
                    match state
                        .model
                        .forward_qwen35_vision(&prompt_tokens, &items, &device)
                    {
                        Ok((l, np)) => {
                            qwen35_next_pos = Some(np);
                            vision_positions = qwen35_vision_extra_kv(&items);
                            rope_behind_cache = super::generate::rope_runs_behind_cache(
                                true,
                                Some(np),
                                state.model.kv_len(),
                            );
                            // The spliced prefill writes every row from the first.
                            reused_prompt_tokens = 0;
                            l
                        }
                        Err(e) => {
                            let _ = tx.blocking_send(Err(format!(
                                "STREAMING PREFILL (qwen35 vision): {e}"
                            )));
                            return;
                        }
                    }
                } else if is_vision && state.model.is_pixtral_vision() {
                    // Pixtral cold vision prefill: embeds spliced INSIDE the prompt
                    // ([INST] img [IMG_END] text). Prefix-reuse is N/A (different
                    // region layout); the ViT embed cache still skips re-encoding.
                    let image_embeds = state.image_embeds.as_ref().unwrap().clone();
                    match state.model.forward_pixtral_spliced(
                        &prompt_tokens,
                        &image_embeds,
                        &device,
                    ) {
                        Ok((l, total)) => {
                            qwen35_next_pos = Some(total);
                            vision_positions = total.saturating_sub(prompt_tokens.len());
                            // The spliced prefill writes every row from the first.
                            reused_prompt_tokens = 0;
                            l
                        }
                        Err(e) => {
                            let err_msg =
                                format!("STREAMING PREFILL (pixtral): Forward failed: {e}");
                            error!("{}", err_msg);
                            let _ = tx.blocking_send(Err(err_msg));
                            return;
                        }
                    }
                } else if is_vision && session_start >= cur_image_prefix_len {
                    // Vision prefix reuse: cache positions [0, session_start)
                    // already hold BOS + image embeds + previously-prefilled
                    // text tokens. Just prefill the new text-token delta at
                    // index_pos = session_start. NO image-embed re-prefill.
                    debug!("Vision prefix reuse: forward text-only at pos {} (image prefix already in cache)", session_start);
                    vision_positions = cur_image_prefix_len;
                    match state.model.forward_prefill_chunked(&x, session_start) {
                        Ok(l) => l,
                        Err(e) => {
                            let err_msg =
                                format!("STREAMING PREFILL (vision reuse): Forward failed: {}", e);
                            error!("{}", err_msg);
                            let _ = tx.blocking_send(Err(err_msg));
                            return;
                        }
                    }
                } else if is_vision {
                    // Cold vision prefill: BOS + image embeddings + text tokens.
                    let image_embeds = state.image_embeds.as_ref().unwrap();
                    let bos_token = match Tensor::new(&[state.eos_token_id], &device)
                        .and_then(|t| t.unsqueeze(0))
                    {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = tx.blocking_send(Err(format!("Vision BOS tensor: {e}")));
                            return;
                        }
                    };
                    // PRIVACY-OK: tensor SHAPES, not the embeddings or the text.
                    debug!(
                        "Vision prefill: BOS + image_embeds {:?} + text {:?}",
                        image_embeds.shape(),
                        x.shape()
                    );
                    vision_positions = cur_image_prefix_len;
                    match state.model.forward_with_img(&bos_token, &x, image_embeds) {
                        Ok(l) => l,
                        Err(e) => {
                            let err_msg =
                                format!("STREAMING PREFILL (vision): Forward failed: {}", e);
                            error!("{}", err_msg);
                            let _ = tx.blocking_send(Err(err_msg));
                            return;
                        }
                    }
                } else {
                    // Exact-prompt snapshot reuse for recurrent hybrids, which the
                    // trim_kv prefix path above cannot serve (rolling state can be
                    // advanced, never rewound). A hit skips the prefill entirely;
                    // trim-capable variants take the default miss and prefill.
                    if let Some(l) = exact_logits.take() {
                        prefill_skipped = true;
                        l
                    } else {
                        match state.model.try_restore_prefix(&prompt_tokens) {
                            Ok(Some(l)) => {
                                prefill_skipped = true;
                                // A state restored from an earlier turn is prompt not read again,
                                // and it alone: the restore replaced the resident state.
                                reused_prompt_tokens = state.model.prefix_covered();
                                l
                            }
                            Ok(None) => {
                                match state.model.forward_prefill_chunked(&x, session_start) {
                                    Ok(l) => {
                                        // A prefill that began from a cached state read only the rest.
                                        reused_prompt_tokens =
                                            reused_prompt_tokens.max(state.model.prefix_covered());
                                        state.model.set_cache_scope(cache_scope);
                                        if let Err(e) =
                                            state.model.snapshot_prefix(&prompt_tokens, &l)
                                        {
                                            // A snapshot failure costs only the next reuse.
                                            debug!("prefix snapshot skipped: {e}");
                                        }
                                        l
                                    }
                                    Err(e) => {
                                        let err_msg =
                                            format!("STREAMING PREFILL: Forward failed: {}", e);
                                        log_prefill_failure(&err_msg);
                                        let _ = tx.blocking_send(Err(err_msg));
                                        return;
                                    }
                                }
                            }
                            Err(e) => {
                                let err_msg =
                                    format!("STREAMING PREFILL: prefix restore failed: {}", e);
                                log_prefill_failure(&err_msg);
                                let _ = tx.blocking_send(Err(err_msg));
                                return;
                            }
                        }
                    }
                };
                debug!("STREAMING PREFILL: Forward pass complete");
                if !is_vision {
                    let chunk = crate::inference::engine::model_backend::adaptive_prefill_chunk(
                        state.model.prefill_shape(),
                    );
                    let read = super::handover_rate::tokens_read(
                        prompt_tokens.len(),
                        reused_prompt_tokens,
                        prefill_skipped,
                    );
                    match (landed, config.prefill_peer.as_deref()) {
                        (Some(landed), Some(peer)) => {
                            landed.note(&spec_engine.handover_rates, peer, prompt_tokens.len())
                        }
                        _ => spec_engine.handover_rates.note_local_prefill(
                            read,
                            chunk,
                            prefill_began.elapsed().as_secs_f64(),
                            true,
                        ),
                    }
                    arrival_read =
                        landed.map_or(read, |l| prompt_tokens.len().saturating_sub(l.held));
                }
                // The first compute window is NOT opened here. Sampling the first token and
                // reaching the loop happen before that token reaches the client, so charging
                // them to decode made the published decode rate slower than the one a client
                // observes - impossible, and the reason it was found. That work belongs to
                // prefill, which closes at the top of the loop where its token exists.
                // Vision prefill writes BOS + image_embeds (typically
                // 729 patches for moondream) ahead of the text tokens
                // into the KV cache. Add the prefix length to `pos`
                // so subsequent decode RoPE positions and PLD verify
                // masks match the actual KV length.
                let vision_prefix_len: usize = if is_vision {
                    state
                        .image_embeds
                        .as_ref()
                        .and_then(|t| t.dim(1).ok())
                        .map(|n| 1 + n) // 1 BOS + N image patches
                        .unwrap_or(0)
                } else {
                    0
                };
                let pos = qwen35_next_pos.unwrap_or(prompt_tokens.len() + vision_prefix_len);
                // Explicit GPU->CPU transfer before sampling
                logits = match logits.device() {
                    Device::Cpu => logits,
                    _ => match logits.to_device(&Device::Cpu) {
                        Ok(l) => l,
                        Err(e) => {
                            let err_msg =
                                format!("❌ STREAMING PREFILL: Device transfer failed: {}", e);
                            error!("{}", err_msg);
                            let _ = tx.blocking_send(Err(err_msg));
                            return;
                        }
                    },
                };
                // The prompt and the logits its prefill ended on stay for an identical prompt.
                state.exact_prefill =
                    (audio_split.is_none() && !is_vision && qwen35_next_pos.is_none())
                        .then(|| (prompt_tokens.clone(), logits.clone()));
                let squeezed = match logits.squeeze(0) {
                    Ok(s) => s,
                    Err(e) => {
                        let err_msg = format!("❌ STREAMING PREFILL: Squeeze failed: {}", e);
                        error!("{}", err_msg);
                        let _ = tx.blocking_send(Err(err_msg));
                        return;
                    }
                };
                let mut logits_processor = resolved.make_logits_processor();
                logits_processor.set_logit_bias(params.logit_bias.clone());
                logits_processor.set_top_logprobs(params.top_logprobs);
                logprob_buf.clear();
                let penalized = match apply_repeat_penalty(
                    &squeezed,
                    &prompt_tokens,
                    resolved.repeat_penalty,
                    resolved.repeat_last_n,
                ) {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(format!("Repeat penalty failed: {}", e)));
                        return;
                    }
                };
                let mut next_token = match logits_processor.sample(&penalized) {
                    Ok(t) => t,
                    Err(e) => {
                        let err_msg = format!("❌ STREAMING PREFILL: Sampling failed: {}", e);
                        error!("{}", err_msg);
                        let _ = tx.blocking_send(Err(err_msg));
                        return;
                    }
                };
                // A request that asked for tokens must never return an empty answer. When the
                // greedy first token is an end-of-sequence token - which a base model does for a
                // prompt it reads as already complete, such as a raw document - that one draw is
                // taken again with every end-of-sequence token suppressed, so at least one token
                // is produced. Later tokens stop on them as before. On the architecture-neutral
                // sampling path, so it holds for every model.
                let ends = params
                    .rules
                    .end_tokens(state.eos_token_id, &state.eos_token_ids_extra);
                if resolved.max_tokens >= 1 && ends.contains(&next_token) {
                    if let Ok(alt) = logits_processor.sample_avoiding(&penalized, &ends) {
                        next_token = alt;
                    }
                }
                record_logprobs(&state.tokenizer, &mut logits_processor, &mut logprob_buf);
                // The id itself is content; that prefill produced one is not.
                debug!("STREAMING PREFILL: first token sampled");

                #[cfg(feature = "opencl")]
                let calibrator = state.model.create_calibrator();
                #[cfg(not(feature = "opencl"))]
                let calibrator: Option<
                    crate::inference::serve::speculative_config::SpeculativeCalibrator,
                > = None;

                #[cfg(feature = "opencl")]
                if calibrator.is_some() {
                    tracing::info!("🔬 Streaming: speculative auto-tune calibrating...");
                }

                let use_speculative = state.model.capabilities().speculative;

                (
                    next_token,
                    pos,
                    ends,
                    resolved,
                    // Moved, not cloned: nothing above reads it again, and a device handle
                    // carries the context and the stream along with it.
                    device,
                    logits_processor,
                    prompt_tokens,
                    use_speculative,
                    calibrator,
                    default_stops,
                )
            }; // <- lock released after setup
            let params = params.with_default_stops(&default_stops);
            let ResolvedGenParams {
                max_tokens,
                temperature,
                top_k: _,
                repeat_penalty,
                repeat_last_n,
                ..
            } = resolved;
            let mut token_count = 0usize;
            let mut generated_token_ids = Vec::new();
            let mut recent_tokens: Vec<u32> = prompt_tokens.clone();

            // -- CUDA graph decode (streaming) --------------------------
            // the graph capture/replay loop existed only in the
            // non-streaming `generate` path; fair_bench (--stream) and every
            // streaming client decoded eagerly - the whole per-token launch
            // overhead ollama's graph replay avoids. Wire the same
            // warmup -> capture (shared `capture_decode_graph`) -> replay +
            // probation sequence into this loop. Non-split (Q4/Q8 dev-pos)
            // models only - split-path models are gated off engine-wide.
            #[cfg(feature = "gpu")]
            let (graph_stream, graph_eligible) = {
                let guard = model_state.blocking_lock();
                match guard.as_ref() {
                    Some(s)
                        if (device_clone.is_cuda() || s.model.model_cuda_stream().is_some())
                            && s.model.capabilities().graph_mode =>
                    {
                        let eligible = s.model.graph_capture_auto_on()
                            && s.model.kv_state_graph_safe()
                            && !s.model.needs_split_graph_path();
                        // Capture MUST target the MODEL's compute stream
                        // (same rule as the non-stream path).
                        let stream = if eligible {
                            s.model
                                .model_cuda_stream()
                                .or_else(|| crate::tensor::cuda_ext::stream_of(&device_clone).ok())
                        } else {
                            None
                        };
                        (stream, eligible)
                    }
                    _ => (None, false),
                }
            };
            #[cfg(not(feature = "gpu"))]
            let graph_eligible = false;
            #[cfg(not(feature = "gpu"))]
            let graph_ok = false;
            #[cfg(not(feature = "gpu"))]
            let graph_disabled_this_request = false;
            let pld_capable = {
                let guard = model_state.blocking_lock();
                guard
                    .as_ref()
                    .map(|s| s.model.capabilities().pld)
                    .unwrap_or(false)
            };
            // Each step replays the captured graph, unless the n-gram cache has a draft to
            // verify: that step runs eagerly over the draft, and the next one replays again.
            #[cfg(feature = "gpu")]
            let graph_ok = graph_eligible && graph_stream.is_some() && !rope_behind_cache;
            // The request says once whether its decode replays a recorded graph, and why not.
            #[cfg(feature = "gpu")]
            if let Some(s) = model_state.blocking_lock().as_ref() {
                if device_clone.is_cuda() || s.model.model_cuda_stream().is_some() {
                    s.model.log_graph_capture_decision();
                    let why = match (graph_eligible, graph_stream.is_some(), rope_behind_cache) {
                        (true, false, _) => Some("no stream of the model's card to record on"),
                        (true, true, true) => {
                            Some("the image left the rotary position behind the cache")
                        }
                        _ => None,
                    };
                    if let Some(why) = why {
                        info!("🎞️  CUDA graph capture: OFF for this request - {why}");
                    }
                } else {
                    info!("🎞️  CUDA graph capture: OFF - the decode runs on no card");
                }
            }
            // The graphs kept from the last request are taken when the prefill moved none of
            // the buffers they read; stale ones are dropped with the graph state.
            #[cfg(feature = "gpu")]
            let kept = model_state.blocking_lock().as_mut().and_then(|s| {
                let had = !s.kept_graphs.is_empty();
                let current = s.kept_graphs.take_current(s.model.graph_generation());
                match current.filter(|_| !rope_behind_cache) {
                    Some((g, at)) => {
                        s.model.resume_graph_captured();
                        Some((g, at))
                    }
                    None => {
                        if had {
                            s.model.invalidate_graph_state();
                        }
                        None
                    }
                }
            });
            #[cfg(feature = "gpu")]
            let (kept_step, mut verify_graphs, mut graphs_at) = match kept {
                Some((g, at)) => {
                    let mut verify = g.verify;
                    verify.for_next_request();
                    (g.step, verify, super::decode::RecordedAt::kept(at))
                }
                None => (
                    None,
                    super::decode::VerifyGraphs::default(),
                    super::decode::RecordedAt::default(),
                ),
            };
            // A step kept from the last request is replayed from the first token: its first
            // replay is held against an eager step, as the last one of a fresh capture's is.
            #[cfg(feature = "gpu")]
            let mut graph_kept = kept_step.is_some();
            #[cfg(feature = "gpu")]
            let (mut cuda_graph, mut graph_logits): (
                Option<super::decode::DecodeGraph>,
                Option<Tensor>,
            ) = match kept_step {
                Some((g, l)) => (Some(g), Some(l)),
                None => (None, None),
            };
            #[cfg(feature = "gpu")]
            let mut graph_disabled_this_request: bool = false;
            // Probations of the step graph that disagreed with the eager step, this request.
            let mut graph_mismatches: usize = 0;
            #[cfg(feature = "gpu")]
            let mut graph_warmed: bool = graph_kept;
            #[cfg(feature = "gpu")]
            let mut graph_capture_attempted: bool = graph_kept;
            // Replays held against an eager step before a replay is trusted: three the first time
            // the model records its step, the capture's own once the step proved itself, one for
            // a step kept from the last request.
            let step_proven = model_state
                .blocking_lock()
                .as_ref()
                .is_some_and(|s| s.model.graph_proven(0));
            let graph_validations_needed: usize = if step_proven {
                1
            } else {
                super::decode::GRAPH_VALIDATIONS
            };
            #[cfg(feature = "gpu")]
            let mut graph_validations: usize = if graph_kept {
                graph_validations_needed.saturating_sub(1)
            } else {
                0
            };

            // -- PLD (Prompt-Lookup Decoding) ---------------------------
            let pld_enabled = pld_capable && !rope_behind_cache;
            // The buffer holds the prompt and the whole reply: a copy is found anywhere in them.
            let mut pld_cache =
                crate::inference::serve::prompt_lookup::NgramDraftCache::new_cascade(
                    2,
                    4,
                    crate::inference::engine::decode_step::DRAFT_MAX,
                    prompt_tokens.len() + max_tokens,
                );
            if pld_enabled {
                pld_cache.push_many(&prompt_tokens);
                pld_cache.push(next_token);
            }
            // Spec-decode: lazily load the drafter (block_on via the captured
            // runtime Handle - this is a raw thread) + prefill it with the prompt so its
            // KV is in lockstep with the target, ready to draft from `next_token`.
            // A drafter whose cycles lost to plain decoding is not prefilled; the plain steps
            // are then timed so the comparison stays current.
            let spec_drafter_on = spec_rt.block_on(spec_engine.ensure_draft_loaded());
            let drafting = spec_drafter_on && spec_engine.draft_length() > 0;
            let mut spec_on =
                drafting && !rope_behind_cache && spec_engine.draft_prefill(&prompt_tokens);
            let mut time_plain = spec_drafter_on && !drafting;
            // The model's own draft head drafts when no drafter model does and its cycles are
            // not known to lose to plain decoding; the tokens it reads next start as the one
            // the prefill sampled.
            let mut head_on = head_capable && !spec_on && !rope_behind_cache;
            if head_capable && !head_on {
                if let Some(s) = model_state.blocking_lock().as_mut() {
                    s.model.draft_head_capture(false);
                }
            }
            // A model that drafts from its own head without a recorded step drafts here, as long
            // as no drafter model or recorded head does.
            let native_cap = model_state
                .blocking_lock()
                .as_ref()
                .is_some_and(|s| s.model.capabilities().native_draft);
            let native_on = native_cap && !spec_on && !head_on && !rope_behind_cache;
            if let Some(s) = model_state.blocking_lock().as_ref() {
                s.model.settle_hot_experts();
            }
            // No model's hot pages are registered or released while this decode's card may
            // wait on a host tier.
            #[cfg(feature = "gpu")]
            let _tier_steps = model_state
                .blocking_lock()
                .as_ref()
                .and_then(|s| s.model.hold_tier_steps());
            let cache_at_start = model_state
                .blocking_lock()
                .as_ref()
                .and_then(|s| s.model.expert_cache_counters());
            let mut head_tokens: Vec<u32> = vec![next_token];
            // Windows drafted by a copy of a span seen before, their tokens and the kept ones.
            let (mut copy_windows, mut copy_drafted, mut copy_accepted) = (0u64, 0u64, 0u64);
            let mut window_cap = usize::MAX;
            // What the head's cycles came to: verifies, of them recorded, and steps it had no
            // guess for.
            let (mut head_cycles, mut head_recorded, mut head_empty): (u64, u64, u64) = (0, 0, 0);
            // What settling the recorded windows cost, summed, and how many settled; what the
            // replays and the commits of the verifies cost, summed.
            let (mut settle_secs, mut settles) = (0f64, 0u64);
            let (mut replay_sum, mut commit_sum) = (0f64, 0f64);
            let (mut spec_drafted, mut spec_accepted): (u64, u64) = (0, 0);
            let mut pld_stats_drafted: u64 = 0;
            let mut pld_stats_accepted: u64 = 0;
            // Adaptive PLD gating: if recent accept rate is too low, disable
            // PLD for a cooldown window to avoid wasting compute on rejected
            // multi-position forwards.
            let mut pld_window_drafted: u32 = 0;
            let mut pld_window_accepted: u32 = 0;
            let mut pld_cooldown: u32 = 0;
            let mut pld_cost = spec_engine
                .pld_cost
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .carried();

            // Prepare stop sequence suffix buffer (eliminates O(N) decode per token)
            let mut stop_tracker = StopTracker::new(&params.stop_sequences);

            // Snapshot the tokenizer once so the hot-path stream_token closure
            // can decode each emitted token WITHOUT acquiring model_state's
            // Mutex. The tokenizer is shared behind an Arc, so the handle is cheap.
            let stream_tokenizer: std::sync::Arc<Tokenizer> = {
                let guard = model_state.blocking_lock();
                match guard.as_ref() {
                    Some(s) => s.tokenizer.clone(),
                    None => {
                        let _ = tx.blocking_send(Err("Model unloaded".to_string()));
                        return;
                    }
                }
            };
            // A Harmony vocabulary keeps its channel tokens in the text, for the API to
            // split the analysis from the answer; any other drops its special tokens.
            // The markers the API parses are exempted when the vocabulary is loaded, so the
            // rest of the control tokens are always dropped here.
            let skip_special_tokens = true;

            // Helper: decode a token to text and send the DIFF to the streaming channel.
            // Returns false if client disconnected or stop sequence matched.
            //
            // Per-token decode loses leading spaces with Metaspace/SentencePiece
            // tokenizers - the decoder treats each token boundary as needing
            // explicit-space, but standalone token decode strips the prefix.
            // Result: joined chunks "Hello" "world" -> "Helloworld" instead of
            // "Hello world". Fix is the standard pattern (llama.cpp, vllm):
            // decode the FULL cumulative token sequence each time, emit only
            // the new suffix beyond what was previously sent. `sent_text_len`
            // tracks how many chars of the cumulative decoded text have been
            // forwarded to the client.
            // One detokenizer for the plain steps and the PLD commits alike.
            let detok = std::cell::RefCell::new(StreamDetokenizer::default());
            let stream_token = |token: u32,
                                token_count: &mut usize,
                                generated_token_ids: &mut Vec<u32>,
                                recent_tokens: &mut Vec<u32>,
                                stop_tracker: &mut StopTracker,
                                sent_text_len: &mut usize,
                                tx: &tokio::sync::mpsc::Sender<Result<String, String>>,
                                tokenizer: &Tokenizer,
                                stop_sequences: &[String]|
             -> bool {
                generated_token_ids.push(token);
                recent_tokens.push(token);

                let chunk_text =
                    detok
                        .borrow_mut()
                        .step(tokenizer, generated_token_ids, skip_special_tokens);
                *sent_text_len += chunk_text.len();

                if *token_count < 10 {
                    trace!(
                        "🎯 Token {}: ID={} chunk='{}'",
                        token_count,
                        token,
                        chunk_text
                    );
                }

                if stop_tracker.is_active() {
                    let is_stop = stop_tracker.push_and_check(&chunk_text, stop_sequences);
                    if tx.blocking_send(Ok(chunk_text)).is_err() {
                        debug!("🛑 Streaming stopped - client disconnected");
                        return false;
                    }
                    *token_count += 1;
                    if is_stop {
                        return false;
                    }
                } else {
                    if tx.blocking_send(Ok(chunk_text)).is_err() {
                        debug!("🛑 Streaming stopped - client disconnected");
                        return false;
                    }
                    *token_count += 1;
                }

                true
            };

            let stop_sequences = params.stop_sequences.clone();
            // Cumulative-decode bookkeeping: how many chars of the joined
            // decoded text have already been streamed to the client.
            let mut sent_text_len: usize = 0;

            // Phase 2: Stream tokens - unified loop with auto-tune
            #[cfg(feature = "opencl")]
            let mut spec_active: Option<(
                usize,
                crate::inference::serve::speculative_config::SpeculativeMonitor,
            )> = None;
            // Pre-allocate draft buffers for speculative decoding
            #[cfg(feature = "opencl")]
            let mut draft_tokens_buf: Vec<u32> = Vec::with_capacity(8);
            #[cfg(feature = "opencl")]
            let mut draft_hidden_buf: Vec<(Tensor, usize)> = Vec::with_capacity(8);

            // Path B step 3: when the previous greedy sample
            // produced a device-resident U32 [1,1] tensor (via
            // gpu_sample_returning_tensor), reuse it as the next forward
            // input - skips the host int -> Tensor::new H->D copy.
            // None on first iter (next_token comes from prefill via host)
            // and after any branch that doesn't update the dev tensor
            // (PLD verify/draft, temperature > 0 sampling).
            let mut next_token_dev: Option<Tensor> = None;

            // Every token the request ends on stops the stream, as it stops the whole answer:
            // the model's extra end tokens are control tokens a decode drops, so no text stop
            // sees them.
            let ends = |t: u32| end_tokens.contains(&t);
            // The stage profile's view of a token: the whole iteration, and its parts below.
            use crate::inference::stage_prof::prof_record;
            let mut last_top: Option<Instant> = None;
            // The request moved into the batch worker, which writes the rest of its answer.
            let mut handed_over: Option<Instant> = None;
            'stream_loop: while !ends(next_token) && token_count < max_tokens {
                crate::request_metrics::note_decoded(token_count);
                let step_start = Instant::now();
                if let Some(t) = last_top.replace(step_start) {
                    prof_record("token: iteration", t.elapsed().as_nanos() as u64);
                }
                loop_iters += 1;
                if let Some(t) = cycle_end.take() {
                    loop_after_ns += t.elapsed().as_nanos() as u64;
                }
                // The buffer holds the entries of the tokens streamed and of the one streamed next.
                logprobs_handed += logprob_buf.len();
                drawn_logprobs.append(&mut logprob_buf);
                // Prefill ends where its token exists, not where its forward pass returned.
                if prefill_end.is_none() {
                    prefill_end = Some(std::time::Instant::now());
                }
                // Close the compute window from the previous iter's forward+sample. There is
                // none to close on the first iteration: prefill produced that token.
                if let Some(t) = iter_compute_start.take() {
                    compute_ns += t.elapsed().as_nanos() as u64;
                }
                // Stream the current token (tokenizer decode + blocking_send)
                // - EXCLUDED from compute_ns.
                let t_stream = Instant::now();
                let streamed = stream_token(
                    next_token,
                    &mut token_count,
                    &mut generated_token_ids,
                    &mut recent_tokens,
                    &mut stop_tracker,
                    &mut sent_text_len,
                    &tx,
                    &stream_tokenizer,
                    &stop_sequences,
                );
                prof_record("token: stream", t_stream.elapsed().as_nanos() as u64);
                if !streamed {
                    break;
                }
                // Restart compute window for this iter's forward+sample.
                iter_compute_start = Some(std::time::Instant::now());
                // Keep PLD n-gram buffer in sync (stream_token already
                // pushed to recent_tokens; pld_cache needs its own push).
                if pld_enabled {
                    pld_cache.push(next_token);
                    pld_cost.plain_token(next_token, || pld_cache.lookup());
                }

                if token_count >= max_tokens {
                    break;
                }
                // Another request was admitted: this one moves into the batch worker with
                // the model, so both decode at once.
                if hand_over
                    && spec_engine
                        .active
                        .load(std::sync::atomic::Ordering::Acquire)
                        > 1
                {
                    let moved_at = Instant::now();
                    if spec_rt.block_on(spec_engine.serve_batched()) {
                        handed_over = Some(moved_at);
                        break;
                    }
                    hand_over = false;
                }

                // Determine mode
                #[cfg(feature = "opencl")]
                let use_spec_this_iter = {
                    use crate::inference::serve::speculative_config::CalibrationType;
                    if let Some(ref cal) = calibrator {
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
                        let spec_k = if let Some((k, _)) = &spec_active {
                            *k
                        } else {
                            2
                        };
                        let t_spec = Instant::now();

                        let mut guard = model_state.blocking_lock();
                        let state = match guard.as_mut() {
                            Some(s) => s,
                            None => {
                                let _ = tx.blocking_send(Err("Model unloaded".to_string()));
                                break;
                            }
                        };

                        // Draft (reuse pre-allocated vectors)
                        let t_draft = Instant::now();
                        draft_tokens_buf.clear();
                        draft_hidden_buf.clear();
                        let mut draft_token = next_token;
                        let cuda_kv_pos_before = pos;

                        let draft_ok = (|| -> std::result::Result<(), String> {
                            for k in 0..spec_k {
                                let x = Tensor::new(&[draft_token], &device_clone)
                                    .and_then(|t| t.unsqueeze(0))
                                    .map_err(|e| format!("Draft tensor: {e}"))?;
                                let (dl, ch) = state
                                    .model
                                    .forward_draft(&x, pos + k)
                                    .map_err(|e| format!("Draft forward: {e}"))?;
                                let dl = match dl.device() {
                                    Device::Cpu => dl,
                                    _ => dl
                                        .to_device(&Device::Cpu)
                                        .map_err(|e| format!("Draft xfer: {e}"))?,
                                };
                                let dl = apply_repeat_penalty(
                                    &dl.squeeze(0).map_err(|e| format!("{e}"))?,
                                    &recent_tokens,
                                    repeat_penalty,
                                    repeat_last_n,
                                )
                                .map_err(|e| format!("Draft penalty: {e}"))?;
                                draft_token = logits_processor
                                    .sample(&dl)
                                    .map_err(|e| format!("Draft sample: {e}"))?;
                                draft_hidden_buf.push((ch, pos + k));
                                draft_tokens_buf.push(draft_token);
                                recent_tokens.push(draft_token);
                            }
                            Ok(())
                        })();
                        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;

                        if let Err(e) = draft_ok {
                            let _ = tx.blocking_send(Err(format!("Spec draft failed: {e}")));
                            break;
                        }

                        // Verify
                        let t_verify = Instant::now();
                        let verify_logits_batch = match state
                            .model
                            .forward_verify_batch(&draft_hidden_buf, cuda_kv_pos_before)
                        {
                            Ok(v) => v,
                            Err(e) => {
                                let _ = tx.blocking_send(Err(format!("Spec verify failed: {e}")));
                                break;
                            }
                        };
                        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

                        // Accept/reject
                        let mut accepted = 0usize;
                        let mut accepted_tokens = Vec::new();
                        for k in 0..spec_k {
                            let vl = match &verify_logits_batch[k] {
                                vl if vl.device().is_cpu() => vl.clone(),
                                vl => match vl.to_device(&Device::Cpu) {
                                    Ok(l) => l,
                                    Err(e) => {
                                        let _ = tx.blocking_send(Err(format!("Verify xfer: {e}")));
                                        break 'stream_loop;
                                    }
                                },
                            };
                            let penalty_tokens =
                                &recent_tokens[..recent_tokens.len() - (spec_k - k)];
                            let vl = match apply_repeat_penalty(
                                &vl.squeeze(0).unwrap_or(vl.clone()),
                                penalty_tokens,
                                repeat_penalty,
                                repeat_last_n,
                            ) {
                                Ok(l) => l,
                                Err(e) => {
                                    let _ = tx.blocking_send(Err(format!("Verify penalty: {e}")));
                                    break 'stream_loop;
                                }
                            };
                            let verify_token = match logits_processor.sample(&vl) {
                                Ok(t) => t,
                                Err(e) => {
                                    let _ = tx.blocking_send(Err(format!("Verify sample: {e}")));
                                    break 'stream_loop;
                                }
                            };
                            // Each verify draw is a token written: its log probability is kept.
                            record_logprobs(
                                &stream_tokenizer,
                                &mut logits_processor,
                                &mut logprob_buf,
                            );

                            if verify_token == draft_tokens_buf[k] {
                                accepted += 1;
                                accepted_tokens.push(draft_tokens_buf[k]);
                            } else {
                                accepted_tokens.push(verify_token);
                                for _ in 0..(spec_k - k) {
                                    recent_tokens.pop();
                                }
                                recent_tokens.push(verify_token);
                                break;
                            }
                        }

                        let new_pos = cuda_kv_pos_before + accepted + 1;
                        pos = new_pos;
                        if accepted < spec_k {
                            state.model.trim_cuda_kv(new_pos);
                            state.model.trim_opencl_kv(new_pos);
                        }

                        // Full forward for next token
                        let next_result = (|| -> std::result::Result<u32, String> {
                            let last = *accepted_tokens.last().unwrap();
                            let x = Tensor::new(&[last], &device_clone)
                                .and_then(|t| t.unsqueeze(0))
                                .map_err(|e| format!("{e}"))?;
                            let mut logits =
                                state.model.forward(&x, pos).map_err(|e| format!("{e}"))?;
                            pos += 1;
                            logits = match logits.device() {
                                Device::Cpu => logits,
                                _ => logits.to_device(&Device::Cpu).map_err(|e| format!("{e}"))?,
                            };
                            let logits = apply_repeat_penalty(
                                &logits.squeeze(0).map_err(|e| format!("{e}"))?,
                                &recent_tokens,
                                repeat_penalty,
                                repeat_last_n,
                            )
                            .map_err(|e| format!("{e}"))?;
                            logits_processor.sample(&logits).map_err(|e| format!("{e}"))
                        })();

                        let next_from_verify = match next_result {
                            Ok(t) => t,
                            Err(e) => {
                                let _ = tx.blocking_send(Err(format!("Post-spec forward: {e}")));
                                break;
                            }
                        };
                        record_logprobs(&stream_tokenizer, &mut logits_processor, &mut logprob_buf);

                        let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
                        let tokens_produced = accepted + 1;

                        // Feed calibrator
                        if let Some(ref mut cal) = calibrator {
                            cal.record_draft(draft_ms / spec_k as f64);
                            cal.record_verify(verify_ms / spec_k as f64);
                            cal.record_transfer(2.0);
                            cal.record_acceptance(spec_k, accepted);

                            use crate::inference::serve::speculative_config::CalibrationType;
                            if cal.phase() == CalibrationType::Done && spec_active.is_none() {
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
                                    tracing::info!(
                                        "🎯 Auto-tune: speculative decoding DISABLED ({})",
                                        decision.reason
                                    );
                                }
                                calibrator = None;
                            }
                        }

                        // Feed runtime monitor
                        if let Some((_, ref mut monitor)) = spec_active {
                            monitor.record_cycle(spec_ms, tokens_produced);
                        }

                        drop(guard); // Release lock before streaming

                        // Close compute window before emitting accepted
                        // tokens (the loop below does tokenizer.decode +
                        // blocking_send - EXCLUDED from compute_ns).
                        if let Some(t) = iter_compute_start.take() {
                            compute_ns += t.elapsed().as_nanos() as u64;
                        }
                        // Stream accepted tokens with incremental
                        // 2-token sliding decode (matches stream_token  -
                        // avoids O(N²) cumulative decode for moondream's
                        // PLD-heavy vision path).
                        for &tok in &accepted_tokens {
                            if ends(tok) || token_count >= max_tokens {
                                break 'stream_loop;
                            }
                            generated_token_ids.push(tok);

                            let chunk_text = detok.borrow_mut().step(
                                &stream_tokenizer,
                                &generated_token_ids,
                                skip_special_tokens,
                            );
                            sent_text_len += chunk_text.len();

                            if stop_tracker.is_active() {
                                let is_stop =
                                    stop_tracker.push_and_check(&chunk_text, &stop_sequences);
                                if tx.blocking_send(Ok(chunk_text)).is_err() {
                                    break 'stream_loop;
                                }
                                token_count += 1;
                                if is_stop {
                                    break 'stream_loop;
                                }
                            } else {
                                if tx.blocking_send(Ok(chunk_text)).is_err() {
                                    break 'stream_loop;
                                }
                                token_count += 1;
                            }
                        }

                        next_token = next_from_verify;
                        // Restart compute window for the next iter.
                        iter_compute_start = Some(std::time::Instant::now());
                    }
                } else {
                    // --- CUDA graph decode step (streaming) ------------
                    // Mirrors the non-stream loop: token 1 warmup (primes
                    // stable buffers), token 2 capture (shared
                    // `capture_decode_graph`) + first probation, tokens 3+
                    // replay with probation for the first replays. Yields
                    // `Some((token, dev_token))` when it produced this
                    // token; `None` falls through to the PLD/eager path
                    // (any failure also disables graph mode for the rest
                    // of the request, so PLD resumes naturally).
                    // The head's guesses for this step, from the hidden state the last step left
                    // it: a step with guesses verifies them, one without replays the plain step.
                    let head_draft_started = std::time::Instant::now();
                    loop_before_ns += step_start.elapsed().as_nanos() as u64;
                    // A step proved by an eager run costs what the eager run costs, not a step.
                    let mut probation_step = false;
                    // The head guesses once the step is recorded: a window is held against the
                    // recorded step's kernels, which an eager step before the recording does not
                    // run (its indexed attention selects on the host).
                    // A copy of a span seen before drafts this window: the head is not asked.
                    // Copies draft while they are kept at least as often as the head's first
                    // guess, once both are measured.
                    let copies_pay = {
                        let head_rate = spec_engine
                            .draft_length
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .first_rate();
                        match head_rate {
                            Some(r) if copy_drafted >= copy_windows.max(1) * 2 => {
                                copy_accepted as f64 >= r * copy_drafted as f64
                            }
                            _ => true,
                        }
                    };
                    let copy_ready = pld_enabled
                        && copies_pay
                        && pld_cooldown == 0
                        && pld_cost.worth_trying()
                        && !super::decode::copy_draft(&pld_cache).is_empty();
                    #[cfg(feature = "gpu")]
                    let step_recorded = cuda_graph.is_some();
                    #[cfg(not(feature = "gpu"))]
                    let step_recorded = false;
                    let head_draft: Vec<u32> = if head_on && step_recorded && !copy_ready {
                        // The head drafts as far as the window carries, each guess while it is
                        // confident enough.
                        use crate::inference::engine::decode_step::{DRAFT_MAX, HEAD_MIN_ODDS};
                        match model_state.blocking_lock().as_mut() {
                            Some(s) => {
                                let want = match s.model.verify_window_rows() {
                                    0 => DRAFT_MAX,
                                    rows => {
                                        spec_engine
                                            .draft_length
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .cap_rows(rows);
                                        window_cap = rows - 1;
                                        DRAFT_MAX.min(rows - 1)
                                    }
                                };
                                spec_engine.learn_expert_cost(&s.model);
                                let want = spec_engine.head_draft_rows(want);
                                s.model.draft_head_tokens(&head_tokens, want, HEAD_MIN_ODDS)
                            }
                            None => Vec::new(),
                        }
                    } else {
                        // Before the step is recorded the head drafts nothing, but reads the
                        // step's pair so that its history follows the sequence.
                        if head_on
                            && !step_recorded
                            && !graph_disabled_this_request
                            && !head_tokens.is_empty()
                        {
                            if let Some(s) = model_state.blocking_lock().as_mut() {
                                let _ = s.model.draft_head_tokens(&head_tokens, 0, 0.0);
                            }
                            head_tokens.clear();
                        }
                        Vec::new()
                    };
                    let head_draft_secs = head_draft_started.elapsed().as_secs_f64();
                    head_attempt_ns += (head_draft_secs * 1e9) as u64;
                    if head_on && head_draft.is_empty() && !copy_ready {
                        head_empty += 1;
                    }
                    #[cfg(feature = "gpu")]
                    let graph_step: Option<(u32, Option<Tensor>)> = 'graph_blk: {
                        // A drafter's step, or a draft worth verifying, runs over its rows.
                        let verify_step = spec_on || !head_draft.is_empty() || copy_ready;
                        if !graph_ok || graph_disabled_this_request || verify_step {
                            break 'graph_blk None;
                        }
                        let Some(stream) = graph_stream.as_ref() else {
                            break 'graph_blk None;
                        };
                        let mut guard = model_state.blocking_lock();
                        let state = match guard.as_mut() {
                            Some(s) => s,
                            None => {
                                let _ = tx.blocking_send(Err("Model unloaded".to_string()));
                                return;
                            }
                        };

                        // Per-token graph state refresh (rope/mask/cur_pos_dev)
                        // + embedding into the stable hidden buffer. An error
                        // here (e.g. seq outgrew the captured Q8 ceiling)
                        // tears the graph down; the request continues eagerly.
                        let x = match next_token_dev.take() {
                            Some(t) => t,
                            None => match Tensor::new(&[next_token], &Device::Cpu)
                                .and_then(|t| t.unsqueeze(0))
                            {
                                Ok(t) => t,
                                Err(e) => {
                                    let _ = tx.blocking_send(Err(format!("Tensor creation: {e}")));
                                    return;
                                }
                            },
                        };
                        // A live graph that replays no further than this position (its
                        // recorded sequence ceiling) is dropped and a new one recorded from
                        // here: warmup at this token, capture at the next. When the state
                        // cannot be prepared even without a graph, the rest of the request
                        // runs eagerly.
                        let t_prepare = Instant::now();
                        prof_record(
                            "token: before prepare",
                            step_start.elapsed().as_nanos() as u64,
                        );
                        if let Err(e) = state.model.update_graph_state(pos) {
                            cuda_graph = None;
                            graph_logits = None;
                            state.model.invalidate_graph_state();
                            verify_graphs.clear();
                            if let Err(again) = state.model.update_graph_state(pos) {
                                warn!("update_graph_state failed at pos={pos}: {again}. Disabling graph for rest of request.");
                                graph_disabled_this_request = true;
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                break 'graph_blk None;
                            }
                            info!("graph replay ended at pos={pos} ({e}); recording a new graph from here");
                            graph_warmed = false;
                            graph_capture_attempted = false;
                        }
                        if let Err(e) = state.model.embed_for_graph(&x) {
                            warn!("embed_for_graph failed at pos={pos}: {e}. Disabling graph for rest of request.");
                            cuda_graph = None;
                            graph_logits = None;
                            graph_disabled_this_request = true;
                            state.model.invalidate_graph_state();
                            verify_graphs.clear();
                            break 'graph_blk None;
                        }
                        prof_record("token: prepare", t_prepare.elapsed().as_nanos() as u64);

                        // Streaming greedy/temperature sampling from a graph
                        // logits tensor (parity with the eager branch below).
                        macro_rules! sample_graph {
                            ($logits:expr) => {{
                                let t_sample = std::time::Instant::now();
                                let out = {
                                    let logits_1d = match $logits.squeeze(0) {
                                        Ok(s) => s,
                                        Err(e) => {
                                            let _ = tx.blocking_send(Err(format!("Squeeze: {e}")));
                                            return;
                                        }
                                    };
                                    if temperature == 0.0 && !logits_processor.needs_host() {
                                        match gpu_sample_returning_tensor(
                                            &logits_1d,
                                            &recent_tokens,
                                            repeat_penalty,
                                            repeat_last_n,
                                        ) {
                                            Ok((t, dev_t)) => (t, dev_t),
                                            Err(e) => {
                                                let _ =
                                                    tx.blocking_send(Err(format!("Sampling: {e}")));
                                                return;
                                            }
                                        }
                                    } else {
                                        let logits_cpu = match logits_1d.device() {
                                            Device::Cpu => logits_1d,
                                            _ => match logits_1d.to_device(&Device::Cpu) {
                                                Ok(l) => l,
                                                Err(e) => {
                                                    let _ = tx.blocking_send(Err(format!(
                                                        "Device transfer: {e}"
                                                    )));
                                                    return;
                                                }
                                            },
                                        };
                                        let penalized = match apply_repeat_penalty(
                                            &logits_cpu,
                                            &recent_tokens,
                                            repeat_penalty,
                                            repeat_last_n,
                                        ) {
                                            Ok(l) => l,
                                            Err(e) => {
                                                let _ = tx.blocking_send(Err(format!(
                                                    "Repeat penalty: {e}"
                                                )));
                                                return;
                                            }
                                        };
                                        match logits_processor.sample(&penalized) {
                                            Ok(t) => (t, None),
                                            Err(e) => {
                                                let _ =
                                                    tx.blocking_send(Err(format!("Sampling: {e}")));
                                                return;
                                            }
                                        }
                                    }
                                };
                                plain_sample_ns += t_sample.elapsed().as_nanos() as u64;
                                prof_record("token: sample", t_sample.elapsed().as_nanos() as u64);
                                out
                            }};
                        }

                        // -- Replay (tokens 3+) -------------------------
                        // A recurrent state advances with the replay, so the probation below,
                        // which runs the same step again, starts from a copy of it.
                        // Without that copy the step runs once, eagerly, and the request
                        // records no graph again.
                        let rerun = if cuda_graph.is_some()
                            && graph_logits.is_some()
                            && graph_validations < graph_validations_needed
                        {
                            let rerun = super::decode::Rerun::take(&*state.model, pos);
                            if !rerun.allows_rerun() {
                                cuda_graph = None;
                                graph_logits = None;
                                graph_kept = false;
                                graph_disabled_this_request = true;
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                break 'graph_blk None;
                            }
                            rerun
                        } else {
                            super::decode::Rerun::From(Vec::new())
                        };
                        if let (Some(graph), Some(logits_ref)) =
                            (cuda_graph.as_mut(), graph_logits.as_ref())
                        {
                            let _ = stream.synchronize();
                            probation_step = graph_validations < graph_validations_needed;
                            let t_launch = std::time::Instant::now();
                            match graph.launch(&mut state.model) {
                                Ok(()) => {
                                    plain_launch_ns += t_launch.elapsed().as_nanos() as u64;
                                    prof_record(
                                        "token: launch",
                                        t_launch.elapsed().as_nanos() as u64,
                                    );
                                    let t_wait = std::time::Instant::now();
                                    let _ = crate::tensor::cuda_ext::synchronize_yielding(stream);
                                    plain_wait_ns += t_wait.elapsed().as_nanos() as u64;
                                    prof_record("token: wait", t_wait.elapsed().as_nanos() as u64);
                                    plain_steps += 1;
                                    if graph_validations < graph_validations_needed {
                                        let rep_logits: Option<Vec<f32>> = logits_ref
                                            .flatten_all()
                                            .ok()
                                            .and_then(|t| t.to_vec1::<f32>().ok());
                                        let rep_argmax: Option<u32> = logits_ref
                                            .flatten_all()
                                            .ok()
                                            .and_then(|t| t.argmax(0).ok())
                                            .and_then(|t| t.to_scalar::<u32>().ok());
                                        // The states the replay left, kept to go on from the
                                        // replay when the eager step is not finite.
                                        let replay_states =
                                            super::decode::Rerun::take(&*state.model, pos);
                                        // A step whose states cannot go back ends the request:
                                        // no token comes from a state of unknown origin.
                                        if let Err(e) = rerun.restore(&mut *state.model) {
                                            let _ = tx.blocking_send(Err(format!(
                                                "recurrent state restore before probation failed: {e}"
                                            )));
                                            return;
                                        }
                                        match state.model.forward_from_hidden() {
                                            Ok(eag) => {
                                                let _ = stream.synchronize();
                                                let eag_argmax: Option<u32> = eag
                                                    .flatten_all()
                                                    .ok()
                                                    .and_then(|t| t.argmax(0).ok())
                                                    .and_then(|t| t.to_scalar::<u32>().ok());
                                                let agrees = rep_argmax.is_some() && rep_argmax == eag_argmax
                                                    || rep_logits.as_ref().is_some_and(|g| {
                                                        eag.flatten_all()
                                                            .and_then(|t| t.to_vec1::<f32>())
                                                            .is_ok_and(|e| {
                                                                crate::inference::engine::decode_step::replay_agrees(g, &e)
                                                            })
                                                    });
                                                // An eager step that is not finite says nothing of the
                                                // replay: a finite replay is kept and said.
                                                let eag_finite = eag
                                                    .flatten_all()
                                                    .and_then(|t| t.to_vec1::<f32>())
                                                    .is_ok_and(|v| v.iter().all(|x| x.is_finite()));
                                                let rep_finite =
                                                    rep_logits.as_ref().is_some_and(|g| {
                                                        g.iter().all(|x| x.is_finite())
                                                    });
                                                if agrees {
                                                    graph_validations += 1;
                                                    graph_kept = false;
                                                } else if !eag_finite && rep_finite {
                                                    warn!("the eager probation step at pos={pos} is not finite; the finite replay is kept (argmax {:?})", rep_argmax);
                                                    if let Err(e) =
                                                        replay_states.restore(&mut *state.model)
                                                    {
                                                        let _ = tx.blocking_send(Err(format!(
                                                            "recurrent state restore after probation failed: {e}"
                                                        )));
                                                        return;
                                                    }
                                                    graph_validations += 1;
                                                } else {
                                                    warn!("CUDA graph replay!=eager at pos={pos} (argmax {:?} vs {:?}); the step is recorded again, the request decodes eagerly after repeated disagreements",
                                                        rep_argmax, eag_argmax);
                                                    cuda_graph = None;
                                                    graph_logits = None;
                                                    // A step kept from the last request is
                                                    // recorded again, as a fresh request records it.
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
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    pos += 1;
                                                    // The eager logits are the trusted ones.
                                                    break 'graph_blk Some(sample_graph!(eag));
                                                }
                                            }
                                            Err(e) if graph_kept => {
                                                // The step runs eagerly below from the state the
                                                // replay started from, and is recorded anew.
                                                warn!("graph probation eager forward failed at pos={pos}: {e}; the kept graph is recorded again");
                                                if rerun.holds_states() {
                                                    if let Err(e) = rerun.restore(&mut *state.model)
                                                    {
                                                        let _ = tx.blocking_send(Err(format!(
                                                            "recurrent state restore after probation failed: {e}"
                                                        )));
                                                        return;
                                                    }
                                                }
                                                cuda_graph = None;
                                                graph_logits = None;
                                                if std::mem::take(&mut graph_kept) {
                                                    graph_warmed = false;
                                                    graph_capture_attempted = false;
                                                    graph_validations = 0;
                                                }
                                                state.model.invalidate_graph_state();
                                                verify_graphs.clear();
                                                break 'graph_blk None;
                                            }
                                            // The failed eager step left the recurrent states
                                            // neither before nor after the step.
                                            // They become the states the replay left, and the
                                            // replay is kept.
                                            // Without those, they go back to before the step,
                                            // which then runs eagerly.
                                            Err(e) if rerun.holds_states() => {
                                                let back = if replay_states.allows_rerun() {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; trusting replay");
                                                    replay_states.restore(&mut *state.model)
                                                } else {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; eager decode for rest of request");
                                                    rerun.restore(&mut *state.model)
                                                };
                                                if let Err(e) = back {
                                                    let _ = tx.blocking_send(Err(format!(
                                                        "recurrent state restore after probation failed: {e}"
                                                    )));
                                                    return;
                                                }
                                                if !replay_states.allows_rerun() {
                                                    cuda_graph = None;
                                                    graph_logits = None;
                                                    graph_kept = false;
                                                    graph_disabled_this_request = true;
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    break 'graph_blk None;
                                                }
                                                graph_validations += 1;
                                            }
                                            Err(e) => {
                                                warn!("graph probation eager forward failed at pos={pos}: {e}; trusting replay");
                                                graph_validations += 1;
                                            }
                                        }
                                    }
                                    pos += 1;
                                    // Host KV bookkeeping for the device-side append.
                                    state.model.sync_kv_len_for_graph(pos);
                                    break 'graph_blk Some(sample_graph!(logits_ref));
                                }
                                Err(e) => {
                                    warn!(
                                        "Graph replay failed: {e}, falling back to normal forward"
                                    );
                                    // A replay that failed part way goes back to the recurrent
                                    // states the step started from.
                                    if rerun.holds_states() {
                                        if let Err(e) = rerun.restore(&mut *state.model) {
                                            let _ = tx.blocking_send(Err(format!(
                                                "recurrent state restore after a failed replay: {e}"
                                            )));
                                            return;
                                        }
                                    }
                                    cuda_graph = None;
                                    graph_logits = None;
                                    graph_disabled_this_request = !graph_kept;
                                    if std::mem::take(&mut graph_kept) {
                                        graph_warmed = false;
                                        graph_capture_attempted = false;
                                        graph_validations = 0;
                                    }
                                    state.model.invalidate_graph_state();
                                    verify_graphs.clear();
                                    break 'graph_blk None;
                                }
                            }
                        }

                        // -- Warmup (first decode iteration) ------------
                        if !graph_warmed {
                            match state.model.forward_from_hidden() {
                                Ok(logits) => {
                                    graph_warmed = true;
                                    pos += 1;
                                    break 'graph_blk Some(sample_graph!(logits));
                                }
                                Err(e) => {
                                    warn!("graph warmup forward failed at pos={pos}: {e}; eager decode for rest of request");
                                    graph_disabled_this_request = true;
                                    state.model.invalidate_graph_state();
                                    verify_graphs.clear();
                                    break 'graph_blk None;
                                }
                            }
                        }

                        // -- Capture (iteration after warmup) -----------
                        if !graph_capture_attempted {
                            graph_capture_attempted = true;
                            // KV safety is DYNAMIC (a failed Q8 append drops
                            // the cache mid-request); re-check at capture.
                            if !state.model.kv_state_graph_safe() {
                                warn!("KV state no longer graph-safe at pos={pos}; skipping graph capture (eager decode for rest of request)");
                                graph_disabled_this_request = true;
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                break 'graph_blk None;
                            }
                            if let Err(e) = stream.synchronize() {
                                warn!(
                                    "sync before capture failed at pos={pos}: {e:?}; eager decode"
                                );
                                graph_disabled_this_request = true;
                                state.model.invalidate_graph_state();
                                verify_graphs.clear();
                                break 'graph_blk None;
                            }
                            match capture_decode_graph(
                                &mut state.model,
                                stream,
                                pos,
                                /*needs_split=*/ false,
                            ) {
                                Some((g, logits)) => {
                                    // A capture only RECORDS - launch once so
                                    // this token's forward actually executes,
                                    // then probation #1 vs an eager forward.
                                    // The probation runs the step a second time from the
                                    // recurrent states it started from.
                                    // Without a copy of them the graph is not run and the
                                    // step runs once, eagerly.
                                    let rerun = super::decode::Rerun::take(&*state.model, pos);
                                    let launched = if rerun.allows_rerun() {
                                        g.launch(&mut state.model)
                                    } else {
                                        Err(crate::tensor::Error::msg(
                                            "the recurrent states were not copied",
                                        ))
                                    };
                                    match launched {
                                        Ok(()) => {
                                            let _ = stream.synchronize();
                                            let rep_argmax: Option<u32> = logits
                                                .flatten_all()
                                                .ok()
                                                .and_then(|t| t.argmax(0).ok())
                                                .and_then(|t| t.to_scalar::<u32>().ok());
                                            let rep_logits: Option<Vec<f32>> = logits
                                                .flatten_all()
                                                .ok()
                                                .and_then(|t| t.to_vec1::<f32>().ok());
                                            // A step whose states cannot go back ends the
                                            // request: no token comes from a state of unknown
                                            // origin.
                                            if let Err(e) = rerun.restore(&mut *state.model) {
                                                let _ = tx.blocking_send(Err(format!(
                                                    "recurrent state restore before probation failed: {e}"
                                                )));
                                                return;
                                            }
                                            match state.model.forward_from_hidden() {
                                                Ok(eag) => {
                                                    let _ = stream.synchronize();
                                                    let eag_argmax: Option<u32> = eag
                                                        .flatten_all()
                                                        .ok()
                                                        .and_then(|t| t.argmax(0).ok())
                                                        .and_then(|t| t.to_scalar::<u32>().ok());
                                                    let agrees = (rep_argmax.is_some() && rep_argmax == eag_argmax)
                                                        || rep_logits.as_ref().is_some_and(|g| {
                                                            eag.flatten_all()
                                                                .and_then(|t| t.to_vec1::<f32>())
                                                                .is_ok_and(|e| crate::inference::engine::decode_step::replay_agrees(g, &e))
                                                        });
                                                    if agrees {
                                                        graph_validations += 1;
                                                        pos += 1;
                                                        state.model.sync_kv_len_for_graph(pos);
                                                        state.model.mark_graph_captured();
                                                        let out = sample_graph!(logits);
                                                        graph_logits = Some(logits);
                                                        graphs_at
                                                            .note(state.model.graph_generation());
                                                        cuda_graph = Some(g);
                                                        break 'graph_blk Some(out);
                                                    }
                                                    warn!("CUDA graph capture-launch!=eager at pos={pos} (argmax {:?} vs {:?}); the step is recorded again, the request decodes eagerly after repeated disagreements",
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
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    pos += 1;
                                                    break 'graph_blk Some(sample_graph!(eag));
                                                }
                                                // The failed eager step left the recurrent
                                                // states neither before nor after the step: they
                                                // go back to before it, and the step runs once
                                                // more, eagerly.
                                                Err(e) if rerun.holds_states() => {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; eager decode for rest of request");
                                                    if let Err(e) = rerun.restore(&mut *state.model)
                                                    {
                                                        let _ = tx.blocking_send(Err(format!(
                                                            "recurrent state restore after probation failed: {e}"
                                                        )));
                                                        return;
                                                    }
                                                    drop(g);
                                                    graph_disabled_this_request = true;
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    break 'graph_blk None;
                                                }
                                                Err(e) => {
                                                    warn!("graph probation eager forward failed at pos={pos}: {e}; trusting captured graph");
                                                    graph_validations += 1;
                                                    pos += 1;
                                                    state.model.sync_kv_len_for_graph(pos);
                                                    state.model.mark_graph_captured();
                                                    let out = sample_graph!(logits);
                                                    graph_logits = Some(logits);
                                                    graphs_at.note(state.model.graph_generation());
                                                    cuda_graph = Some(g);
                                                    break 'graph_blk Some(out);
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            warn!("Captured graph not run at pos={pos}: {e}; eager decode for rest of request");
                                            drop(g);
                                            graph_disabled_this_request = true;
                                            // A launch that failed part way goes back to the
                                            // recurrent states the step started from.
                                            if rerun.holds_states() {
                                                if let Err(e) = rerun.restore(&mut *state.model) {
                                                    let _ = tx.blocking_send(Err(format!(
                                                        "recurrent state restore after a failed launch: {e}"
                                                    )));
                                                    return;
                                                }
                                            }
                                            match state.model.forward_from_hidden() {
                                                Ok(l) => {
                                                    pos += 1;
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    break 'graph_blk Some(sample_graph!(l));
                                                }
                                                Err(e2) => {
                                                    warn!("eager forward after failed graph launch also failed: {e2}");
                                                    // The eager path below starts from the states
                                                    // the step started from.
                                                    if rerun.holds_states() {
                                                        if let Err(e) =
                                                            rerun.restore(&mut *state.model)
                                                        {
                                                            let _ = tx.blocking_send(Err(format!(
                                                                "recurrent state restore after a failed step: {e}"
                                                            )));
                                                            return;
                                                        }
                                                    }
                                                    state.model.invalidate_graph_state();
                                                    verify_graphs.clear();
                                                    break 'graph_blk None;
                                                }
                                            }
                                        }
                                    }
                                }
                                None => {
                                    // Capture failed - a capture only RECORDS,
                                    // so the forward never executed. Compute
                                    // this token eagerly on the primed buffers,
                                    // then decode the rest on the plain path.
                                    graph_disabled_this_request = true;
                                    match state.model.forward_from_hidden() {
                                        Ok(l) => {
                                            pos += 1;
                                            state.model.invalidate_graph_state();
                                            verify_graphs.clear();
                                            break 'graph_blk Some(sample_graph!(l));
                                        }
                                        Err(e) => {
                                            warn!("eager forward after failed capture also failed: {e}");
                                            state.model.invalidate_graph_state();
                                            verify_graphs.clear();
                                            break 'graph_blk None;
                                        }
                                    }
                                }
                            }
                        }

                        // Graph active but nothing produced (shouldn't be
                        // reachable) - fall through to the eager path.
                        break 'graph_blk None;
                    };
                    record_logprobs(&stream_tokenizer, &mut logits_processor, &mut logprob_buf);
                    #[cfg(feature = "gpu")]
                    if let Some((tok, dev_tok)) = graph_step {
                        next_token = tok;
                        next_token_dev = dev_tok;
                        let plain_secs = step_start.elapsed().as_secs_f64();
                        pld_cost.plain_step(plain_secs);
                        // What a plain step costs is what the head's cycles are weighed against:
                        // a replayed step, not the step that recorded the graph nor one held
                        // against an eager step, which cost what they cost once.
                        if head_capable && graph_validations >= graph_validations_needed {
                            spec_engine
                                .draft_length
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .record(0, 0, 0.0, plain_secs);
                        }
                        // The head reads the step's token with the row the step left: its next
                        // guess takes the pair in, so its history goes on.
                        if head_on {
                            if let Some(s) = model_state.blocking_lock().as_mut() {
                                s.model.step_feature();
                            }
                            head_tokens.clear();
                            head_tokens.push(tok);
                        }
                        continue 'stream_loop;
                    }
                    // The graph's forwards append to the cache on the card without advancing
                    // its host length; an eager step after them starts where they left it.
                    #[cfg(feature = "gpu")]
                    if graph_warmed {
                        if let Some(s) = model_state.blocking_lock().as_mut() {
                            s.model.sync_kv_len_for_graph(pos);
                        }
                    }

                    // --- PLD or normal streaming forward ---------------
                    // Adaptive PLD: skip if in cooldown or disabled, or if a
                    // prior forward_all error put PLD into a hard-disable
                    // state (e.g. standard_attention mask bug for some
                    // architectures with cached KV).
                    // PLD long-ctx gate (CPU AND GPU): see the non-stream path - past this
                    // ctx the n-gram accept rate collapses so the per-position verify GEMVs
                    // are a net loss on both devices (qwen3/deepcoder 2.5K loss->tie once
                    // gated). (Proper fix = cpu_q8_kv::attention_multi.)
                    let pld_active = pld_enabled && pld_cooldown == 0 && pld_cost.worth_trying();
                    pld_cooldown = pld_cooldown.saturating_sub(1);
                    // Spec-decode: draft K from the drafter model when active,
                    // else the n-gram PLD draft. Verify below re-samples every position.
                    // The draft length is learned across cycles (decode_step::DraftLength).
                    let cycle_start = head_draft_started;
                    let mut draft_secs = 0.0;
                    let want = if spec_on {
                        if let Some(s) = model_state.blocking_lock().as_ref() {
                            spec_engine.learn_expert_cost(&s.model);
                        }
                        spec_engine.draft_length()
                    } else if head_on {
                        crate::inference::engine::decode_step::DRAFT_MAX
                    } else if native_on {
                        if let Some(s) = model_state.blocking_lock().as_ref() {
                            spec_engine.learn_expert_cost(&s.model);
                        }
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
                    // A copy of a span already seen drafts before the head: it reaches
                    // farther and is right more often; the head drafts when there is none.
                    let copied: Vec<u32> = if head_on && pld_active && copies_pay {
                        let mut c = super::decode::copy_draft(&pld_cache);
                        c.truncate(window_cap);
                        c
                    } else {
                        Vec::new()
                    };
                    let draft_copied = !copied.is_empty();
                    let draft: Vec<u32> = if draft_copied {
                        draft_secs = head_draft_secs;
                        copied
                    } else if spec_on {
                        let d = spec_engine.draft_k(
                            next_token,
                            want,
                            pos,
                            &recent_tokens,
                            repeat_penalty,
                            repeat_last_n,
                        );
                        draft_secs = cycle_start.elapsed().as_secs_f64();
                        if d.is_empty() {
                            spec_on = false;
                        }
                        d
                    } else if head_on {
                        draft_secs = head_draft_secs;
                        head_draft.clone()
                    } else if native_on && want > 0 {
                        let d = match model_state.blocking_lock().as_mut() {
                            Some(s) => s.model.native_draft_tokens(next_token, want),
                            None => Vec::new(),
                        };
                        draft_secs = cycle_start.elapsed().as_secs_f64();
                        native_round = !d.is_empty();
                        // A step the head has no guess for may still match the prompt.
                        if native_round || !pld_active {
                            d
                        } else {
                            pld_cache.lookup()
                        }
                    } else if pld_active {
                        pld_cache.lookup()
                    } else {
                        Vec::new()
                    };

                    // A drafter's single token is worth a verify; an n-gram match of one is not.
                    let worth_verifying = if spec_on || head_on || native_round {
                        !draft.is_empty()
                    } else {
                        draft.len() >= 2
                    };
                    let pld_result: Option<(Vec<u32>, u32, usize, Option<Tensor>)> =
                        if worth_verifying && token_count + 1 + draft.len() <= max_tokens {
                            // --- PLD speculative verification ---------------
                            let k = draft.len();

                            let mut guard = model_state.blocking_lock();
                            let state = match guard.as_mut() {
                                Some(s) => s,
                                None => {
                                    let _ = tx.blocking_send(Err("Model unloaded".into()));
                                    break;
                                }
                            };

                            // Build [next_token, draft_0, ..., draft_{k-1}]
                            let mut input = Vec::with_capacity(k + 1);
                            input.push(next_token);
                            input.extend_from_slice(&draft);
                            let x = match Tensor::new(input.as_slice(), &device_clone)
                                .and_then(|t| t.unsqueeze(0))
                            {
                                Ok(t) => t,
                                Err(e) => {
                                    let _ = tx.blocking_send(Err(format!("PLD tensor: {e}")));
                                    return;
                                }
                            };
                            // A draft the recorded windows serve replays its window; any other
                            // runs eagerly.
                            let windows_served =
                                config.recorded_drafts && graph_ok && !graph_disabled_this_request;
                            let replaying = std::time::Instant::now();
                            if head_on {
                                window_iters += 1;
                                window_before_ns += (cycle_start.elapsed().as_secs_f64()
                                    - head_draft_secs)
                                    .max(0.0)
                                    .mul_add(1e9, 0.0)
                                    as u64;
                            }
                            #[cfg(feature = "gpu")]
                            let recorded = match (windows_served, graph_stream.as_ref()) {
                                (true, Some(s)) => super::decode::verify_recorded(
                                    &mut state.model,
                                    s,
                                    &mut verify_graphs,
                                    pos,
                                    &input,
                                ),
                                _ => None,
                            };
                            #[cfg(not(feature = "gpu"))]
                            let recorded: Option<(
                                Tensor,
                                Option<f64>,
                            )> = None;
                            // A window dropped the step's buffers: the step's graph is recorded
                            // anew from here rather than replayed over them.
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
                            if recorded_window {
                                replay_sum += replaying.elapsed().as_secs_f64();
                            }
                            // An eager verify costs the head more than the plain steps it stands
                            // for: once the windows are given up, the head stops guessing.
                            if head_on && windows_served && !recorded_window && windows_given_up {
                                head_on = false;
                                state.model.draft_head_capture(false);
                            }
                            // A cycle pays its way only when its window replayed: one recorded
                            // as it ran, or verified eagerly where windows serve, counts its
                            // acceptance alone.
                            let charged = !window_recorded && (recorded_window || !windows_served);
                            let logits_res = match recorded {
                                Some((l, _)) => Ok(l),
                                None => state.model.forward_all(&x, pos).and_then(|l| {
                                    if super::decode::rows_finite(&l)? {
                                        return Ok(l);
                                    }
                                    // The rows are taken back; the token is decoded alone below.
                                    state.model.trim_kv(pos);
                                    Err(crate::tensor::Error::msg(
                                        "the verify's rows are not all finite",
                                    ))
                                }),
                            };
                            if let Err(ref e) = logits_res {
                                // Some architectures hit a mask broadcast bug in multi-token
                                // attention with cached KV. Permanently disable PLD for this
                                // stream and fall through to single-token forward.
                                tracing::warn!("PLD forward_all failed, disabling PLD: {}", e);
                                pld_cooldown = u32::MAX;
                            }
                            if let Ok(logits) = logits_res {
                                pld_stats_drafted += k as u64;

                                // Commit-delayed verification loop (shared:
                                // decode_step::pld_verify_commit).
                                // Temperature=0: GPU argmax-with-penalty, also
                                // captures the device-resident U32 [1,1] tensor so
                                // the next-iter forward can skip the Tensor::new
                                // H->D round-trip (Path B step 3 - same bit-exact
                                // contract as the non-PLD greedy site).
                                // Temperature>0: host CPU sampler path.
                                let mut committed: Vec<u32> = Vec::new();
                                let committing = std::time::Instant::now();
                                let outcome = pld_verify_commit(
                                    &logits,
                                    &draft,
                                    &mut committed,
                                    &mut recent_tokens,
                                    &mut pld_cache,
                                    pld_enabled,
                                    &end_tokens,
                                    /* committed_base */ token_count,
                                    max_tokens,
                                    &mut |row, recent| {
                                        // The card's argmax draws no log probability and adds no bias.
                                        #[cfg(feature = "gpu")]
                                        if temperature == 0.0 && !logits_processor.needs_host() {
                                            return gpu_sample_returning_tensor(
                                                row,
                                                recent,
                                                repeat_penalty,
                                                repeat_last_n,
                                            );
                                        }
                                        let row_cpu = match row.device() {
                                            Device::Cpu => row.clone(),
                                            _ => row.to_device(&Device::Cpu)?,
                                        };
                                        let penalized = apply_repeat_penalty(
                                            &row_cpu,
                                            recent,
                                            repeat_penalty,
                                            repeat_last_n,
                                        )?;
                                        let drawn = logits_processor.sample(&penalized)?;
                                        // Each draw of the verify is a token written.
                                        // Its log probability is kept with it.
                                        record_logprobs(
                                            &stream_tokenizer,
                                            &mut logits_processor,
                                            &mut logprob_buf,
                                        );
                                        Ok((drawn, None))
                                    },
                                );
                                if recorded_window {
                                    commit_sum += committing.elapsed().as_secs_f64();
                                }
                                let outcome = match outcome {
                                    Ok(o) => o,
                                    Err(e) => {
                                        let _ = tx.blocking_send(Err(format!("PLD verify: {e}")));
                                        return;
                                    }
                                };
                                let accepted_drafts = outcome.accepted_drafts;

                                pld_stats_accepted += accepted_drafts as u64;
                                // Window-rate cooldown synced with /api/generate
                                // path (shared: decode_step::pld_window_update).
                                if !native_round {
                                    pld_window_update(
                                        &mut pld_window_drafted,
                                        &mut pld_window_accepted,
                                        &mut pld_cooldown,
                                        k,
                                        accepted_drafts,
                                    );
                                }
                                let n_committed = 1 + accepted_drafts;
                                let new_pos = pos + n_committed;
                                // A cycle whose window was recorded as it ran paid the recording:
                                // its acceptance counts, its cost does not.
                                let cycle_secs = cycle_start.elapsed().as_secs_f64();
                                let costed_round =
                                    !spec_on && !head_on && !native_round && !window_recorded;
                                if pld_enabled {
                                    pld_cache.push_many(&draft[..accepted_drafts]);
                                }
                                if draft_copied {
                                    copy_windows += 1;
                                    copy_drafted += k as u64;
                                    copy_accepted += accepted_drafts as u64;
                                }
                                if head_on {
                                    head_tokens.clear();
                                    head_tokens.extend_from_slice(&draft[..accepted_drafts]);
                                    head_tokens.push(outcome.next_token);
                                    head_cycles += 1;
                                    if recorded_window {
                                        head_recorded += 1;
                                    }
                                    if !draft_copied {
                                        spec_drafted += k as u64;
                                        spec_accepted += accepted_drafts as u64;
                                        let mut length = spec_engine
                                            .draft_length
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        if charged {
                                            length.record(
                                                k,
                                                accepted_drafts,
                                                draft_secs,
                                                cycle_secs,
                                            );
                                        } else {
                                            length.record_accepted(k, accepted_drafts);
                                        }
                                    }
                                }

                                if recorded_window {
                                    let settling = std::time::Instant::now();
                                    if let Err(e) = state.model.verify_window_settle(n_committed) {
                                        let _ =
                                            tx.blocking_send(Err(format!("verify settle: {e}")));
                                        return;
                                    }
                                    settle_secs += settling.elapsed().as_secs_f64();
                                    settles += 1;
                                } else if n_committed < k + 1 {
                                    state.model.trim_kv(new_pos);
                                }
                                // The round's cost includes the rollback of its rejected rows.
                                if costed_round {
                                    pld_cost
                                        .round(cycle_start.elapsed().as_secs_f64(), n_committed);
                                }
                                if native_round {
                                    spec_drafted += k as u64;
                                    spec_accepted += accepted_drafts as u64;
                                    spec_engine
                                        .draft_length
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .record(k, accepted_drafts, draft_secs, cycle_secs);
                                }
                                // Spec-decode: drafter KV lockstep (shared:
                                // decode_step::spec_draft_lockstep).
                                if spec_on {
                                    spec_draft_lockstep(
                                        &spec_engine,
                                        &draft,
                                        accepted_drafts,
                                        new_pos,
                                    );
                                    // A cycle that recorded its window or primed the drafter
                                    // paid that once: its acceptance counts, its cost does not.
                                    let primed = spec_engine.draft_primed_take();
                                    let mut length = spec_engine
                                        .draft_length
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if window_recorded || primed {
                                        length.record_accepted(k, accepted_drafts);
                                    } else {
                                        length.record(
                                            k,
                                            accepted_drafts,
                                            draft_secs,
                                            cycle_start.elapsed().as_secs_f64(),
                                        );
                                    }
                                }

                                // Path B3 carry-through: when the FINAL sampled
                                // token came from gpu_sample_returning_tensor
                                // (temperature=0 path), forward the device-
                                // resident U32 tensor so the next non-PLD iter
                                // can skip Tensor::new H->D round-trip.
                                cycle_end = Some(std::time::Instant::now());
                                if head_on {
                                    window_tail_ns += committing.elapsed().as_nanos() as u64;
                                }
                                drop(guard); // lock released
                                Some((
                                    committed,
                                    outcome.next_token,
                                    new_pos,
                                    outcome.next_token_dev,
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                    if let Some((committed_tokens, new_next, new_pos, new_next_dev)) = pld_result {
                        // Stream committed tokens (next_token streams at top of next iter),
                        // through the same detokenizer as the plain steps.
                        for &tok in &committed_tokens {
                            if ends(tok) || token_count >= max_tokens {
                                break 'stream_loop;
                            }
                            generated_token_ids.push(tok);
                            let chunk_text = detok.borrow_mut().step(
                                &stream_tokenizer,
                                &generated_token_ids,
                                skip_special_tokens,
                            );
                            sent_text_len += chunk_text.len();

                            if stop_tracker.is_active() {
                                let is_stop =
                                    stop_tracker.push_and_check(&chunk_text, &stop_sequences);
                                if tx.blocking_send(Ok(chunk_text)).is_err() {
                                    break 'stream_loop;
                                }
                                token_count += 1;
                                if is_stop {
                                    break 'stream_loop;
                                }
                            } else {
                                if tx.blocking_send(Ok(chunk_text)).is_err() {
                                    break 'stream_loop;
                                }
                                token_count += 1;
                            }
                        }

                        next_token = new_next;
                        pos = new_pos;
                        next_token_dev = new_next_dev;
                    } else {
                        // --- Normal single-token forward ---------------
                        let t_baseline = Instant::now();
                        let (new_next_token, new_pos, new_next_dev) = {
                            let mut guard = model_state.blocking_lock();
                            let state = match guard.as_mut() {
                                Some(s) => s,
                                None => {
                                    let _ = tx.blocking_send(Err("Model unloaded".to_string()));
                                    break;
                                }
                            };

                            // Path B step 3: prefer the prior-iter's
                            // device-resident U32 tensor when available
                            // (skips H->D round-trip of ~50µs/token).
                            // Falls back to host-build if not available
                            // (first iter, after PLD, temperature > 0).
                            let x = match next_token_dev.take() {
                                Some(t) => t,
                                None => match Tensor::new(&[next_token], &device_clone)
                                    .and_then(|t| t.unsqueeze(0))
                                {
                                    Ok(t) => t,
                                    Err(e) => {
                                        let _ =
                                            tx.blocking_send(Err(format!("Tensor creation: {e}")));
                                        return;
                                    }
                                },
                            };
                            // The draft head needs this step's hidden state, which the captured
                            // graph does not hand out: the step runs as a one-row verify.
                            let stepped = if head_on {
                                state.model.forward_all(&x, pos).and_then(|l| l.squeeze(0))
                            } else {
                                state.model.forward(&x, pos)
                            };
                            let logits = match stepped {
                                Ok(l) => l,
                                Err(e) => {
                                    let _ = tx.blocking_send(Err(format!(
                                        "Forward failed at pos={}: {e}",
                                        pos
                                    )));
                                    return;
                                }
                            };

                            // Greedy fast path: when temperature is 0 the
                            // sampler is just argmax-with-penalty.
                            // gpu_sample_returning_tensor also produces
                            // the U32 [1,1] device tensor for the next
                            // iter's forward (Path B step 3) - bit-exact
                            // equivalent to Tensor::new(&[tok], dev).
                            let (tok, dev_next) = if temperature == 0.0
                                && !logits_processor.needs_host()
                            {
                                let logits_1d = match logits.squeeze(0) {
                                    Ok(s) => s,
                                    Err(e) => {
                                        let _ = tx.blocking_send(Err(format!("Squeeze: {e}")));
                                        return;
                                    }
                                };
                                #[cfg(feature = "gpu")]
                                {
                                    match gpu_sample_returning_tensor(
                                        &logits_1d,
                                        &recent_tokens,
                                        repeat_penalty,
                                        repeat_last_n,
                                    ) {
                                        Ok((t, dev_t)) => (t, dev_t),
                                        Err(e) => {
                                            let _ = tx.blocking_send(Err(format!("Sampling: {e}")));
                                            return;
                                        }
                                    }
                                }
                                #[cfg(not(feature = "gpu"))]
                                {
                                    match gpu_sample(
                                        &logits_1d,
                                        &recent_tokens,
                                        repeat_penalty,
                                        repeat_last_n,
                                        &mut logits_processor,
                                    ) {
                                        Ok(t) => (t, None),
                                        Err(e) => {
                                            let _ = tx.blocking_send(Err(format!("Sampling: {e}")));
                                            return;
                                        }
                                    }
                                }
                            } else {
                                let logits_cpu = match logits.device() {
                                    Device::Cpu => logits,
                                    _ => match logits.to_device(&Device::Cpu) {
                                        Ok(l) => l,
                                        Err(e) => {
                                            let _ = tx.blocking_send(Err(format!(
                                                "Device transfer: {e}"
                                            )));
                                            return;
                                        }
                                    },
                                };
                                let squeezed = match logits_cpu.squeeze(0) {
                                    Ok(s) => s,
                                    Err(e) => {
                                        let _ = tx.blocking_send(Err(format!("Squeeze: {e}")));
                                        return;
                                    }
                                };
                                let penalized = match apply_repeat_penalty(
                                    &squeezed,
                                    &recent_tokens,
                                    repeat_penalty,
                                    repeat_last_n,
                                ) {
                                    Ok(l) => l,
                                    Err(e) => {
                                        let _ =
                                            tx.blocking_send(Err(format!("Repeat penalty: {e}")));
                                        return;
                                    }
                                };
                                match logits_processor.sample(&penalized) {
                                    Ok(t) => (t, None),
                                    Err(e) => {
                                        let _ = tx.blocking_send(Err(format!("Sampling: {e}")));
                                        return;
                                    }
                                }
                            };

                            if token_count < 3 {
                                trace!("✅ Token {}: id={} pos={}", token_count, tok, pos + 1);
                            }

                            (tok, pos + 1, dev_next)
                        };
                        let baseline_ms = t_baseline.elapsed().as_secs_f64() * 1000.0;
                        if head_on {
                            head_tokens.clear();
                            head_tokens.push(new_next_token);
                        } else {
                            pld_cost.plain_step(cycle_start.elapsed().as_secs_f64());
                        }
                        // An eager step of a request that decodes through its recorded step
                        // ran before the recording or instead of a replay: it is not what a
                        // plain step costs in the run.
                        #[cfg(feature = "gpu")]
                        let replays = graph_ok && !graph_disabled_this_request;
                        #[cfg(not(feature = "gpu"))]
                        let replays = false;
                        if time_plain && !probation_step && !replays {
                            spec_engine
                                .draft_length
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .record(0, 0, 0.0, cycle_start.elapsed().as_secs_f64());
                        }

                        // Feed calibrator during baseline phase
                        #[cfg(feature = "opencl")]
                        if let Some(ref mut cal) = calibrator {
                            cal.record_baseline(baseline_ms);
                        }

                        next_token = new_next_token;
                        // The log probability is kept with the draw it belongs to.
                        record_logprobs(&stream_tokenizer, &mut logits_processor, &mut logprob_buf);
                        pos = new_pos;
                        next_token_dev = new_next_dev;
                    }
                }
            }

            // The decode's last step has run here: the model reads what it took of the cards.
            // A decode the batch worker took over is not this request's alone.
            if handed_over.is_none() {
                if let Some(s) = model_state.blocking_lock().as_mut() {
                    s.model.finish_decode();
                }
            }

            if let Some((routed, hits)) = model_state
                .blocking_lock()
                .as_ref()
                .and_then(|s| s.model.expert_cache_counters())
            {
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
            let cache_at_end = model_state
                .blocking_lock()
                .as_ref()
                .and_then(|s| s.model.expert_cache_counters());
            if let (Some(a), Some(b)) = (cache_at_start, cache_at_end) {
                let routed = b.0.saturating_sub(a.0);
                info!(
                    "expert cache over the decode: {:.1}% of {routed} routed experts on the card",
                    100.0 * b.1.saturating_sub(a.1) as f64 / routed.max(1) as f64
                );
            }
            if let Some(s) = model_state.blocking_lock().as_ref() {
                s.model.rerank_hot_experts();
                crate::inference::place::heap::release_retained();
            }
            if let Some(path) = config.expert_profile_save.as_deref() {
                let profile = model_state
                    .blocking_lock()
                    .as_ref()
                    .and_then(|s| s.model.expert_profile());
                if let Some(profile) = profile {
                    if let Err(e) = profile.write(std::path::Path::new(path)) {
                        warn!("expert profile not saved: {e}");
                    }
                }
            }
            if head_capable {
                if let Some(s) = model_state.blocking_lock().as_mut() {
                    s.model.draft_head_capture(false);
                }
                if spec_drafted > 0 || head_cycles > 0 || head_empty > 0 {
                    #[cfg(feature = "gpu")]
                    let (verify_prepare_secs, verify_launch_secs) =
                        (verify_graphs.prepare_secs, verify_graphs.launch_secs);
                    #[cfg(not(feature = "gpu"))]
                    let (verify_prepare_secs, verify_launch_secs) = (0.0_f64, 0.0_f64);
                    info!(
                        "Spec decode done: drafted={} accepted={} ({}%), next draft length {}; copies: {copy_windows} windows, {copy_accepted} of {copy_drafted} kept; plain step: {} launch, {} wait, {} sample ms over {plain_steps}; head: {head_cycles} verifies ({head_recorded} recorded: replayed in {:.1} ms of which {:.1} preparing and {:.1} launching, committed in {:.1} ms, settled in {:.1} ms each), {head_empty} steps without a guess; {}; loop {:.1} ms an iteration ({} iterations), before the cycle {:.1} ms, after it {:.1} ms, the head's attempt {:.1} ms; a window's iteration before the verify {:.1} ms, from its commit to the cycle's end {:.1} ms",
                        spec_drafted,
                        spec_accepted,
                        spec_accepted * 100 / spec_drafted.max(1),
                        spec_engine.draft_length(),
                        plain_launch_ns as f64 / 1e6 / plain_steps.max(1) as f64,
                        plain_wait_ns as f64 / 1e6 / plain_steps.max(1) as f64,
                        plain_sample_ns as f64 / 1e6 / plain_steps.max(1) as f64,
                        replay_sum * 1e3 / head_recorded.max(1) as f64,
                        verify_prepare_secs * 1e3 / head_recorded.max(1) as f64,
                        verify_launch_secs * 1e3 / head_recorded.max(1) as f64,
                        commit_sum * 1e3 / head_recorded.max(1) as f64,
                        settle_secs * 1e3 / settles.max(1) as f64,
                        spec_engine.draft_length.lock().unwrap_or_else(|e| e.into_inner()).summary(),
                        compute_ns as f64 / 1e6 / loop_iters.max(1) as f64,
                        loop_iters,
                        loop_before_ns as f64 / 1e6 / loop_iters.max(1) as f64,
                        loop_after_ns as f64 / 1e6 / loop_iters.max(1) as f64,
                        head_attempt_ns as f64 / 1e6 / loop_iters.max(1) as f64,
                        window_before_ns as f64 / 1e6 / window_iters.max(1) as f64,
                        window_tail_ns as f64 / 1e6 / window_iters.max(1) as f64,
                    );
                }
            }
            // A step that went through every probation proved itself for this model.
            #[cfg(feature = "gpu")]
            if !step_proven
                && graph_validations >= graph_validations_needed
                && !graph_disabled_this_request
            {
                if let Some(s) = model_state.blocking_lock().as_mut() {
                    s.model.mark_graph_proven(0);
                }
            }
            // A step graph that every recording of the request shares the model's current graph
            // generation with is kept on the loaded model, the windows with it, for the next
            // request to replay; any other is dropped with the graph state.
            #[cfg(feature = "gpu")]
            if let Some(s) = model_state.blocking_lock().as_mut() {
                let keep_at = graphs_at
                    .keepable(s.model.graph_generation())
                    .filter(|_| !graph_disabled_this_request && handed_over.is_none());
                match (cuda_graph.take(), graph_logits.take(), keep_at) {
                    (Some(g), Some(l), Some(at)) => {
                        let graphs = super::decode::DecodeGraphs {
                            step: Some((g, l)),
                            verify: verify_graphs,
                        };
                        s.kept_graphs.keep(graphs, Some(at));
                        s.model.note_graphs_kept(Some(at.1));
                    }
                    (g, l, _) => {
                        let recorded = g.is_some() || !verify_graphs.is_empty();
                        drop(g);
                        drop(l);
                        verify_graphs.clear();
                        if recorded {
                            s.model.invalidate_graph_state();
                        }
                    }
                }
            }
            if pld_stats_drafted > 0 {
                let accept_rate = pld_stats_accepted as f64 / pld_stats_drafted as f64;
                info!(
                    "📊 PLD stats: {}/{} drafts accepted ({:.1}%)",
                    pld_stats_accepted,
                    pld_stats_drafted,
                    accept_rate * 100.0
                );
            }
            // A character still held back is sent now that no token will complete it; a
            // stream that stopped on a stop sequence sends nothing past it.
            if stop_tracker.matched().is_none() {
                let tail = detok.borrow().finish(
                    &stream_tokenizer,
                    &generated_token_ids,
                    skip_special_tokens,
                );
                if !tail.is_empty() {
                    let _ = tx.blocking_send(Ok(tail));
                }
            }
            info!("🏁 Streaming generation complete: {} tokens", token_count);
            if let Some(start) = decode_free_start {
                if let Some(s) = model_state.blocking_lock().as_mut() {
                    if let Some(end) = s.model.free_device_memory() {
                        s.model.note_decode_reserve(start.saturating_sub(end));
                    }
                }
            }
            if !generated_token_ids.is_empty() && generated_token_ids.len() <= 50 {
                debug!("Generated {} token IDs", generated_token_ids.len());
            }

            // Close any still-open compute window (last iter's work that
            // ended via break / EOS before reaching the next stream_token).
            if let Some(t) = iter_compute_start.take() {
                compute_ns += t.elapsed().as_nanos() as u64;
            }
            // Publish compute-only timing for the HTTP handler. The
            // stream final NDJSON chunk uses these so lokprof computes
            // tok/s symmetrically with Ollama's kernel-only eval_duration.
            let total_duration_ns = stream_start.elapsed().as_nanos() as u64;
            let prompt_eval_duration_ns = match prefill_end {
                Some(end) => end.duration_since(stream_start).as_nanos() as u64,
                None => 0u64,
            };
            info!(
                "prompt: {} tokens, {} already read, {} read now in {} ms",
                prompt_tokens.len(),
                reused_prompt_tokens,
                prompt_tokens.len().saturating_sub(reused_prompt_tokens),
                prompt_eval_duration_ns / 1_000_000
            );
            let kv = model_state.blocking_lock().as_ref().and_then(|s| {
                crate::request_metrics::KvPlace::of(s.model.kv_len(), s.model.kv_capacity())
            });
            // The figures of a request moved into the worker are recorded with the worker's
            // part.
            let mut serial_part: Option<crate::request_metrics::RequestOutcome> = None;
            let mut return_stats = true;
            if let Ok(mut slot) = stream_stats_slot.lock() {
                // The draws past the last token streamed are not tokens written.
                logprob_buf.truncate(token_count.saturating_sub(logprobs_handed));
                drawn_logprobs.append(&mut logprob_buf);
                let finish_reason = if let Some(hit) = stop_tracker.matched() {
                    FinishReason::StopSequence(hit.to_string())
                } else if ends(next_token) {
                    FinishReason::Eos
                } else if token_count >= max_tokens {
                    FinishReason::MaxTokens
                } else {
                    FinishReason::Disconnect
                };
                let outcome = crate::request_metrics::RequestOutcome {
                    figures: crate::request_metrics::RequestFigures {
                        queue_s: locked.saturating_duration_since(arrived).as_secs_f64(),
                        prefill_s: prefill_end.map_or(0.0, |end| {
                            end.saturating_duration_since(locked).as_secs_f64()
                        }),
                        decode_s: compute_ns as f64 / 1e9,
                        prompt_tokens: (prompt_tokens.len() + audio_positions + vision_positions)
                            as u64,
                        cached_prompt_tokens: reused_prompt_tokens as u64,
                        generated_tokens: token_count as u64,
                    },
                    drafted: spec_drafted + copy_drafted + pld_stats_drafted,
                    accepted: spec_accepted + copy_accepted + pld_stats_accepted,
                    kv,
                };
                if handed_over.is_some() {
                    serial_part = Some(outcome);
                } else {
                    crate::request_metrics::record_outcome(
                        &config.model_id,
                        probe.as_deref(),
                        outcome,
                    );
                }
                // A request served serially to its end decoded alone.
                if handed_over.is_none() {
                    if let Some(rate) = prefill_end
                        .and_then(|at| lone_rate(token_count, at.elapsed().as_secs_f64()))
                    {
                        let accepted = spec_accepted + copy_accepted + pld_stats_accepted;
                        // The prompt's time runs from the lock to the first token, a hand-over
                        // included.
                        let prompt_s = prefill_end.map_or(0.0, |end| {
                            end.saturating_duration_since(locked).as_secs_f64()
                        });
                        let decode = super::batching::LoneDecode {
                            tokens: token_count,
                            rate,
                            drafted: accepted as f64 / token_count as f64,
                            lookup: super::batching::lookup_share(
                                &prompt_tokens,
                                &generated_token_ids,
                            ),
                            prompt_tokens: arrival_read,
                            prompt_rate: super::batching::LoneDecode::prompt_rate(
                                arrival_read,
                                prompt_s,
                            ),
                        };
                        spec_engine
                            .batching
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .record(super::batching::LonePath::Serial, decode);
                    }
                }
                // A moved request's answer is counted from what it streamed, as the worker's
                // requests are.
                if handed_over.is_some() {
                    return_stats = false;
                } else if let Some(p) = probe.as_deref() {
                    p.note_end(finish_reason.clone());
                }
                let stats = StreamStats {
                    eval_count: token_count as u64,
                    eval_duration_ns: compute_ns,
                    prompt_eval_count: prompt_eval_positions(
                        prompt_tokens.len(),
                        reused_prompt_tokens,
                        audio_positions + vision_positions,
                    ),
                    prompt_eval_duration_ns,
                    total_duration_ns,
                    cached_prompt_tokens: reused_prompt_tokens as u64,
                    finish_reason,
                    context_tokens: {
                        let mut full = prompt_tokens.clone();
                        full.extend_from_slice(&generated_token_ids);
                        full
                    },
                };
                if return_stats {
                    *slot = Some(stats);
                }
            }

            // The rest of a request moved into the batch worker comes from there.
            if let Some(moved) = handed_over {
                spec_engine.continue_in_worker(
                    prompt_tokens,
                    generated_token_ids,
                    max_tokens.saturating_sub(token_count),
                    hand_over_params,
                    SerialPart {
                        moved,
                        outcome: serial_part.unwrap_or_default(),
                    },
                    &tx,
                );
                return;
            }
            // -- Session state update + global resident-KV snapshot ----------
            // Snapshot the cache-representative token sequence so the next request
            // can skip redundant prefill: under the explicit session_id when present,
            // AND under GLOBAL_PROMPT_CACHE_KEY (mirroring the single resident KV) so a
            // sessionless request can prefix-reuse it (ollama parity).
            // The entry carries the scope of the caller that wrote it.
            {
                let model_name = {
                    let g = model_state.blocking_lock();
                    g.as_ref().map(|s| s.name.clone())
                };
                if let Some(model_name) = model_name {
                    let mut full = prompt_tokens.clone();
                    full.extend_from_slice(&generated_token_ids);
                    // Capture image-prefix metadata for vision sessions so a
                    // future same-image request can skip the 730-position
                    // image-embed prefill.
                    let (image_hash, image_prefix_len) = {
                        let g = model_state.blocking_lock();
                        match g.as_ref() {
                            // A clip is keyed like an image: its rows are not in the tokens.
                            Some(s) if s.audio.is_some() => (s.audio.as_ref().map(|c| c.hash), 0),
                            Some(s) if s.model.is_vision_model() => {
                                let hash = s.image_embed_cache.last();
                                let prefix = s
                                    .image_embeds
                                    .as_ref()
                                    .and_then(|t| t.dim(1).ok())
                                    .map(|n| 1 + n) // 1 BOS + n image embeds
                                    .unwrap_or(0);
                                (hash, prefix)
                            }
                            _ => (None, 0),
                        }
                    };
                    let mut sess_guard = sessions.blocking_lock();
                    {
                        // Mirror the resident KV for sessionless prefix reuse.
                        sess_guard.insert(
                            GLOBAL_PROMPT_CACHE_KEY.to_string(),
                            SessionState {
                                tokens: full.clone(),
                                model_name,
                                kv_len: pos,
                                image_hash,
                                image_prefix_len,
                                scope: cache_scope,
                            },
                        );
                    }
                    // Never two locks at once: the sessions table is released before the
                    // model is taken.
                    drop(sess_guard);
                    if image_hash.is_none() {
                        let mut g = model_state.blocking_lock();
                        if let Some(s) = g.as_mut() {
                            s.model.set_cache_scope(cache_scope);
                            // A copy off the cards serves a peer, which asks without a stream.
                            let copy = !s.model.snapshot_leaves_the_cards();
                            match if copy {
                                s.model.snapshot_kv(full.clone(), pos)
                            } else {
                                Ok(())
                            } {
                                Err(e) => tracing::warn!("kv snapshot skipped: {e}"),
                                Ok(()) => {
                                    if let Some(store) = kv_disk.clone() {
                                        spawn_persist(
                                            model_state.clone(),
                                            store,
                                            full.clone(),
                                            cache_scope,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        Ok(rx)
    }

    /// Get reference to config
    pub fn config(&self) -> &InferenceConfig {
        &self.config
    }

    /// Stable fingerprint of the loaded tokenizer's serialized form.
    /// Two engines with the same fingerprint produce identical token IDs
    /// for any given input - required for speculative decoding to be
    /// correct. Returns `None` if the model isn't loaded.
    /// How much of this prompt this node already holds, in tokens.
    ///
    /// Answered HERE because this is the only place that can: the tokeniser belongs to the
    /// loaded model, and the cache is this process's. A peer asking the question gets a figure
    /// derived the same way the local reuse path derives it, so a routing decision and the
    /// prefill that follows it cannot disagree.
    ///
    /// `None` when the model is not resident - the caller must read that as "holds nothing",
    /// never as zero-because-measured.
    pub async fn cached_prompt_tokens(&self, model_name: &str, prompt: &str) -> Option<usize> {
        let guard = self.model_state.lock().await;
        let state = guard.as_ref()?;
        let encoding = super::encode_prompt(&state.tokenizer, prompt).ok()?;
        let tokens: Vec<u32> = encoding.get_ids().to_vec();
        let sessions = self.sessions.lock().await;
        let Some(s) = sessions.get(GLOBAL_PROMPT_CACHE_KEY) else {
            tracing::debug!("cluster prefix: no resident session to compare against");
            return Some(0);
        };
        // The resident prompt answers only the caller that wrote it.
        if s.scope != crate::inference::engine::cache_scope::CacheScope::current() {
            return Some(0);
        }
        // The session records the engine's own name for the model; a peer asks with the name
        // it was given. They are the same string today and a mismatch would silently answer
        // "nothing cached" forever, so it is logged rather than assumed.
        if s.model_name != model_name {
            tracing::debug!(
                "cluster prefix: resident session is for '{}', asked about '{model_name}'",
                s.model_name
            );
            return Some(0);
        }
        if s.image_hash.is_some() {
            return Some(0);
        }
        Some(reusable_prefix(&s.tokens, &tokens, s.kv_len))
    }

    /// What has to agree between a target and its drafter: the id of every ordinary piece.
    /// Nothing else. A drafter never tokenises text - it is fed the target's ids and answers
    /// with ids - so the merges, the pre-tokeniser and the BOS/EOS post-processing are the
    /// target's business alone, and the added tokens are where a distil renames its controls:
    /// deepseek-r1:70b and llama3.2:1b share 128000 of 128256 pieces, and the 256 they do not
    /// are `<|begin_of_text|>`, `<think>` and their kind, which no drafter proposes from prose.
    /// Hashing the whole file refused that pair as a different vocabulary. The caller still
    /// requires that every id the drafter answers is a row of the target's logits
    /// ([`super::can_draft`]).
    pub async fn tokenizer_fingerprint(&self) -> Option<u64> {
        let guard = self.model_state.lock().await;
        let state = guard.as_ref()?;
        let tok = &state.tokenizer;
        let added: std::collections::HashSet<u32> =
            tok.get_added_tokens_decoder().keys().copied().collect();
        let mut pieces: Vec<(u32, String)> = tok
            .get_vocab(false)
            .into_iter()
            .filter(|(_, id)| !added.contains(id))
            .map(|(piece, id)| (id, piece))
            .collect();
        pieces.sort_unstable();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&pieces, &mut h);
        Some(std::hash::Hasher::finish(&h))
    }
    /// Snapshot of the loaded model's vocab size - used by the spec
    /// decode caller to pre-size logits buffers and verify dim parity.
    pub async fn vocab_size(&self) -> Option<usize> {
        let guard = self.model_state.lock().await;
        guard.as_ref().map(|s| s.vocab_size)
    }
}

/// An answer begun on the serial path that the batch worker continues.
pub(super) struct Resume {
    /// The tokens generated on the serial path.
    pub(super) prior: Vec<u32>,
    /// The tokens the worker may still generate.
    pub(super) max_new: usize,
    pub(super) serial: SerialPart,
}

/// The serial part of a request moved into the batch worker.
pub(super) struct SerialPart {
    /// When the model left the serial path.
    pub(super) moved: std::time::Instant,
    /// The figures and drafts of the tokens decoded serially.
    pub(super) outcome: crate::request_metrics::RequestOutcome,
}

/// The engine's reason for an answer the batch worker ended.
/// The worker ends an answer at its token budget or at an end token.
fn worker_end(why: crate::inference::serve::scheduler::FinishReason) -> FinishReason {
    use crate::inference::serve::scheduler::FinishReason as Worker;
    match why {
        Worker::Length => FinishReason::MaxTokens,
        Worker::Eos | Worker::Stop => FinishReason::Eos,
    }
}

/// The earliest of the non-empty `stops` in `text`: its byte position and the stop itself.
fn first_stop(stops: &[String], text: &str) -> Option<(usize, String)> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()).map(|pos| (pos, s.clone())))
        .min_by_key(|(pos, _)| *pos)
}

/// Tokens per second after the first of `tokens` generated tokens, which took `seconds`.
fn lone_rate(tokens: usize, seconds: f64) -> Option<f64> {
    (tokens >= 2 && seconds > 0.0).then(|| (tokens - 1) as f64 / seconds)
}

/// True when a stream's first message is an out-of-memory error: the attempt
/// failed before it delivered anything, so it can be run again unseen.
/// Logs a failed prompt reading: at error level, or at info level for a request its client
/// abandoned.
fn log_prefill_failure(message: &str) {
    if crate::request_metrics::prefill_cancelled() {
        info!("{message}");
    } else if is_out_of_memory(message) {
        // The request's out-of-memory ladder places the model again and reads the prompt anew.
        warn!("{message}; the request goes to its out-of-memory ladder");
    } else {
        error!("{message}");
    }
}

fn opens_out_of_memory(first: &Option<Result<String, String>>) -> bool {
    matches!(first, Some(Err(e)) if is_out_of_memory(e))
}

/// Forwards the answer `rx` that began with `said`.
///
/// A message that is an out-of-memory error, unless `cancelled`, is not forwarded: `resume` gets
/// the text forwarded so far, the pieces forwarded and the error, and the answer goes on with
/// the stream it returns.
/// A resume that fails, or one that ends again without a piece written, forwards its error.
fn forward_through_oom<C, F, Fut>(
    mut rx: tokio::sync::mpsc::Receiver<Result<String, String>>,
    mut said: String,
    cancelled: C,
    mut resume: F,
) -> tokio::sync::mpsc::Receiver<Result<String, String>>
where
    C: Fn() -> bool + Send + 'static,
    F: FnMut(String, usize, String) -> Fut + Send + 'static,
    Fut: std::future::Future<
            Output = Result<tokio::sync::mpsc::Receiver<Result<String, String>>, String>,
        > + Send,
{
    let (tx, out) = tokio::sync::mpsc::channel(rx.max_capacity());
    tokio::spawn(async move {
        let mut pieces = usize::from(!said.is_empty());
        // Messages since the answer began or was resumed: a resume that writes none ends the
        // answer.
        // The answer began with a message, whatever its text.
        let mut since = 1;
        while let Some(message) = rx.recv().await {
            let error = match message {
                Ok(text) => {
                    said.push_str(&text);
                    pieces += 1;
                    since += 1;
                    if tx.send(Ok(text)).await.is_err() {
                        return;
                    }
                    continue;
                }
                Err(e) if is_out_of_memory(&e) && !cancelled() && since > 0 => e,
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            };
            tracing::warn!(
                "answer: out of memory after {pieces} pieces ({error}); the model is placed again \
                 and the answer goes on"
            );
            match resume(said.clone(), pieces, error).await {
                Ok(next) => {
                    rx = next;
                    since = 0;
                }
                Err(e) => {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
            }
        }
    });
    out
}

/// A receiver that yields `first`, then every message of `rest`, with the
/// capacity of `rest`. Dropping it closes `rest` on the next message.
fn prepend_message(
    first: Result<String, String>,
    mut rest: tokio::sync::mpsc::Receiver<Result<String, String>>,
) -> tokio::sync::mpsc::Receiver<Result<String, String>> {
    let (tx, rx) = tokio::sync::mpsc::channel(rest.max_capacity());
    tokio::spawn(async move {
        if tx.send(first).await.is_err() {
            return;
        }
        while let Some(message) = rest.recv().await {
            if tx.send(message).await.is_err() {
                return;
            }
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::{forward_through_oom, opens_out_of_memory, prepend_message};

    use super::super::generation_defaults::GenerationDefaults;
    use super::super::params::{FinishReason, GenerationParams};
    use super::super::LlmEngine;
    use crate::inference::engine::InferenceEngine;
    use crate::inference::serve::continuous_batch::SamplingParams;
    use crate::inference::serve::continuous_serve::{BatchedServer, CbToken};
    use crate::inference::serve::scheduler::FinishReason as Worker;
    use crate::request_metrics::RequestProbe;
    use std::sync::Arc;

    /// A batch worker that answers every request with `tokens`, then `end` when given.
    struct Scripted {
        tokens: Vec<u32>,
        end: Option<Worker>,
    }

    impl BatchedServer for Scripted {
        fn submit_cb(
            &self,
            _prompt: Vec<u32>,
            _max_new: usize,
            _sampling: SamplingParams,
            _probe: Option<Arc<RequestProbe>>,
            _cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
        ) -> std::sync::mpsc::Receiver<CbToken> {
            let (tx, rx) = std::sync::mpsc::channel();
            for &t in &self.tokens {
                tx.send(CbToken::Tok(t)).unwrap();
            }
            if let Some(end) = self.end {
                tx.send(CbToken::Done(end)).unwrap();
            }
            rx
        }

        fn cache_tokens(&self) -> usize {
            0
        }
    }

    /// A vocabulary of the words `t0` to `t7`.
    fn words() -> Arc<tokenizers::Tokenizer> {
        let vocab: ahash::AHashMap<String, u32> = (0..8u32).map(|i| (format!("t{i}"), i)).collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("t0".into())
            .build()
            .unwrap();
        Arc::new(tokenizers::Tokenizer::new(model))
    }

    /// The reason the worker's stream notes for a request that ends as `server` answers, with
    /// `t7` as its end token, a budget of `max_tokens` and the stop sequences `stops`.
    fn noted_end(server: Scripted, max_tokens: usize, stops: &[&str]) -> Option<FinishReason> {
        let engine = <LlmEngine as InferenceEngine>::new();
        let probe = Arc::new(RequestProbe::default());
        let params = GenerationParams {
            max_tokens: Some(max_tokens),
            stop_sequences: stops.iter().map(|s| s.to_string()).collect(),
            probe: Some(probe.clone()),
            ..GenerationParams::default()
        };
        let mut rx = engine.stream_tokens_via_cb(
            Arc::new(server),
            words(),
            vec![7],
            64,
            GenerationDefaults::default(),
            vec![1, 2],
            params,
            None,
        );
        while rx.blocking_recv().is_some() {}
        probe.end()
    }

    /// An answer the worker ends at its budget ends at the token cap.
    #[test]
    fn a_worker_answer_cut_by_its_budget_ends_at_the_token_cap() {
        let server = Scripted {
            tokens: vec![3, 4, 5],
            end: Some(Worker::Length),
        };
        assert_eq!(noted_end(server, 3, &[]), Some(FinishReason::MaxTokens));
    }

    /// An answer that reaches an end token ends on it.
    #[test]
    fn a_worker_answer_that_meets_its_end_token_ends_on_it() {
        let server = Scripted {
            tokens: vec![3, 7, 4],
            end: Some(Worker::Length),
        };
        assert_eq!(noted_end(server, 8, &[]), Some(FinishReason::Eos));
    }

    /// An answer whose text holds a stop sequence ends on that sequence.
    #[test]
    fn a_worker_answer_holding_a_stop_sequence_ends_on_it() {
        let server = Scripted {
            tokens: vec![3, 4, 5, 6],
            end: Some(Worker::Length),
        };
        assert_eq!(
            noted_end(server, 4, &["t9", "t5"]),
            Some(FinishReason::StopSequence("t5".into()))
        );
    }

    #[test]
    fn only_an_out_of_memory_first_message_is_retried() {
        let oom = "DriverError(CUDA_ERROR_OUT_OF_MEMORY)";
        assert!(opens_out_of_memory(&Some(Err(oom.into()))));
        assert!(!opens_out_of_memory(&Some(Err("shape mismatch".into()))));
        assert!(!opens_out_of_memory(&Some(Ok("out of memory".into()))));
        assert!(!opens_out_of_memory(&None));
    }

    #[tokio::test]
    async fn the_first_message_comes_before_the_rest() {
        let (tx, rest) = tokio::sync::mpsc::channel(4);
        tx.send(Ok("b".to_string())).await.unwrap();
        tx.send(Err("c".to_string())).await.unwrap();
        drop(tx);
        let mut rx = prepend_message(Ok("a".to_string()), rest);
        let mut seen = Vec::new();
        while let Some(message) = rx.recv().await {
            seen.push(message);
        }
        assert_eq!(seen, vec![Ok("a".into()), Ok("b".into()), Err("c".into())]);
    }

    type Messages = Vec<Result<String, String>>;

    /// A stream of `messages`, ended.
    async fn stream_of(messages: Messages) -> tokio::sync::mpsc::Receiver<Result<String, String>> {
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        for m in messages {
            tx.send(m).await.unwrap();
        }
        rx
    }

    /// The incident's decode failure: the cache growth at the first decode token.
    const GROWTH: &str = "Forward failed at pos=188436: quantised KV append: KV cache growth on \
         card 0: 195 MB more needed, 108 MB short (alloc_zeros: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \
         \"out of memory\")); the quantised history is kept";

    /// Reads `rx` to its end.
    async fn all(mut rx: tokio::sync::mpsc::Receiver<Result<String, String>>) -> Messages {
        let mut seen = Vec::new();
        while let Some(m) = rx.recv().await {
            seen.push(m);
        }
        seen
    }

    /// An answer whose decode runs out of card memory goes on from the text it wrote: the
    /// client sees the pieces of both streams and no error.
    #[tokio::test]
    async fn an_answer_that_runs_out_goes_on_from_its_text() {
        let first = stream_of(vec![Ok("b".into()), Err(GROWTH.into())]).await;
        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = asked.clone();
        let rx = forward_through_oom(
            first,
            "a".into(),
            || false,
            move |said, pieces, error| {
                seen.lock().unwrap().push((said, pieces, error));
                async { Ok(stream_of(vec![Ok("c".into())]).await) }
            },
        );
        assert_eq!(all(rx).await, vec![Ok("b".into()), Ok("c".into())]);
        let asked = asked.lock().unwrap();
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].0.as_str(), asked[0].1), ("ab", 2));
        assert!(asked[0].2.contains("KV cache growth"));
    }

    /// An answer whose first message held no text still goes on after it runs out.
    #[tokio::test]
    async fn an_answer_that_began_without_text_goes_on() {
        let first = stream_of(vec![Err(GROWTH.into())]).await;
        let rx = forward_through_oom(
            first,
            String::new(),
            || false,
            |said, pieces, _| {
                assert_eq!((said.as_str(), pieces), ("", 0));
                async { Ok(stream_of(vec![Ok("c".into())]).await) }
            },
        );
        assert_eq!(all(rx).await, vec![Ok("c".into())]);
    }

    /// Any other error, a cancelled answer, a resume that fails and a resume that runs out
    /// before writing a piece each end the answer with their error.
    #[tokio::test]
    async fn an_answer_ends_on_an_error_no_resume_answers() {
        let resumed = |messages: Messages| {
            move |_: String, _: usize, _: String| {
                let messages = messages.clone();
                async move { Ok(stream_of(messages).await) }
            }
        };
        let other = stream_of(vec![Err("shape mismatch".into())]).await;
        let rx = forward_through_oom(other, "a".into(), || false, resumed(Vec::new()));
        assert_eq!(all(rx).await, vec![Err("shape mismatch".into())]);

        let cancelled = stream_of(vec![Err(GROWTH.into())]).await;
        let rx = forward_through_oom(cancelled, "a".into(), || true, resumed(Vec::new()));
        assert_eq!(all(rx).await, vec![Err(GROWTH.into())]);

        let failed = stream_of(vec![Err(GROWTH.into())]).await;
        let rx = forward_through_oom(
            failed,
            "a".into(),
            || false,
            |_, _, _| async { Err("no placement".to_string()) },
        );
        assert_eq!(all(rx).await, vec![Err("no placement".into())]);

        let again = stream_of(vec![Err(GROWTH.into())]).await;
        let rx = forward_through_oom(
            again,
            "a".into(),
            || false,
            resumed(vec![Err(GROWTH.into())]),
        );
        assert_eq!(all(rx).await, vec![Err(GROWTH.into())]);
    }
}
