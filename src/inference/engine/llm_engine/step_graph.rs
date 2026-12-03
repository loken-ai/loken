//! The recorded decode step of one request, shared by the stream path and the sequential path.
//!
//! The step is warmed on the request's first decode token and recorded on the next.
//! Each replay is held against an eager run of the same step until the recording proved itself.
//! A recording that every graph of the request shares with the model's current graph generation
//! is kept on the loaded model, for the next request to replay.

#[cfg(feature = "gpu")]
use super::decode::{
    DecodeGraph, DecodeGraphs, RecordedAt, Rerun, VerifyGraphs, GRAPH_VALIDATIONS,
};
use super::*;

/// Readies the graphs kept from the last request for the prefill of a new one.
///
/// Kept graphs whose generation is the model's current one stay, with the buffers they read.
/// The quantised caches' capture flags are released so that the prefill may grow them.
/// A growth moves the generation, which drops the graphs before the decode.
/// Otherwise the kept graphs and the model's graph state go.
/// Returns whether kept graphs wait for the decode.
/// The KV contents stay as they are.
pub(super) fn hold_kept_graphs(state: &mut LoadedModelState) -> bool {
    #[cfg(feature = "gpu")]
    take_back_kept_graphs(state);
    #[cfg(feature = "gpu")]
    if state.kept_graphs.current(state.model.graph_generation()) {
        state.model.suspend_graph_captured();
        // The model holds them while the prompt is read: it may give their room to the reads.
        let record_secs = state
            .kept_graphs
            .graphs()
            .and_then(|g| g.step.as_ref())
            .map(|(g, _)| g.record_secs());
        if let Some(record_secs) = record_secs {
            let held: Box<dyn std::any::Any + Send> = Box::new(state.kept_graphs.take());
            if let Some(back) = state.model.hold_kept_graphs(held, record_secs) {
                put_back_kept_graphs(state, back);
            }
        }
        return true;
    }
    #[cfg(feature = "gpu")]
    state.kept_graphs.clear();
    state.model.note_graphs_kept(None);
    state.model.invalidate_graph_state();
    false
}

/// The kept graphs a model held while a prompt was read come back to `state`; none when the
/// model gave their room to the prompt.
#[cfg(feature = "gpu")]
pub(super) fn take_back_kept_graphs(state: &mut LoadedModelState) {
    if let Some(held) = state.model.take_kept_graphs() {
        put_back_kept_graphs(state, held);
    }
}

/// Keeps on `state` the graphs a model handed back.
#[cfg(feature = "gpu")]
fn put_back_kept_graphs(state: &mut LoadedModelState, held: Box<dyn std::any::Any + Send>) {
    type Held = Option<(super::decode::DecodeGraphs, (u64, u64))>;
    if let Ok(held) = held.downcast::<Held>() {
        state.kept_graphs.put_back(*held);
    }
}

/// The position whose replayed step the next replay there gives logits that are not finite.
#[cfg(all(test, feature = "gpu"))]
pub(super) static POISON_REPLAY_AT: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

/// `logits`, or logits that are not a number when the replayed step at `pos` was asked for
/// them by [`POISON_REPLAY_AT`].
#[cfg(all(test, feature = "gpu"))]
fn poisoned_if_asked(logits: Tensor, pos: usize) -> crate::tensor::Result<Tensor> {
    let asked = POISON_REPLAY_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_if(|at| *at == pos)
        .is_some();
    match asked {
        true => logits.affine(1.0, f32::NAN),
        false => Ok(logits),
    }
}

/// What a step through the recording gave.
#[cfg(feature = "gpu")]
pub(super) enum Stepped {
    /// The logits of the token, from the warm-up, a replay or the eager run that checked it.
    /// The position moved past the token.
    Logits(Tensor),
    /// The step did not run: the caller runs it eagerly at the same position.
    Eager,
}

/// The recorded step of one request and where its recording stands.
#[cfg(feature = "gpu")]
pub(super) struct StepGraph {
    /// The model's stream the step is recorded on.
    pub(super) stream: Option<std::sync::Arc<crate::tensor::cuda_ext::CudaStream>>,
    /// Whether the request may record and replay its step.
    pub(super) ok: bool,
    /// The step runs eagerly for the rest of the request.
    pub(super) disabled: bool,
    /// The recorded step.
    pub(super) graph: Option<DecodeGraph>,
    /// The logits buffer the recorded step writes.
    pub(super) logits: Option<Tensor>,
    /// The recorded draft verifies.
    pub(super) verify: VerifyGraphs,
    /// The generations the graphs of the request were recorded at.
    pub(super) at: RecordedAt,
    /// The step was kept from the last request and its first replay is not checked yet.
    kept: bool,
    /// Checks of the recording that disagreed with the eager step, this request.
    mismatches: usize,
    /// The step's buffers were made and run once eagerly.
    pub(super) warmed: bool,
    /// The caches outgrew the recorded step, and the step has not been recorded again since.
    regrown: bool,
    /// The step was recorded, or its recording failed, since the last warm-up.
    pub(super) capture_attempted: bool,
    /// Replays that matched the eager step.
    validations: usize,
    /// Replays held against an eager step before a replay is trusted.
    validations_needed: usize,
    /// The model's step passed every check in an earlier request.
    proven: bool,
    /// The last step was held against an eager step.
    pub(super) probation: bool,
    /// Nanoseconds in the launches of the replays, in the waits for them, and the replays.
    pub(super) launch_ns: u64,
    pub(super) wait_ns: u64,
    pub(super) replays: u64,
}

#[cfg(feature = "gpu")]
impl StepGraph {
    /// The recorded step of a request whose prefill has run on `state`, the engine's device being
    /// `device`.
    /// `refused` names why this request records no step, `None` when it may.
    /// The request says once whether its decode replays a recorded step, and why not.
    /// The graphs kept from the last request are taken when the prefill moved none of the
    /// buffers they read and the request replays its step.
    /// Other kept graphs are dropped with the graph state.
    pub(super) fn open(
        state: &mut LoadedModelState,
        device: &Device,
        refused: Option<&'static str>,
    ) -> Self {
        let model = &mut state.model;
        let on_card = device.is_cuda() || model.model_cuda_stream().is_some();
        // A step that never changes its shape is recorded once and replayed.
        let eligible = on_card
            && model.capabilities().graph_mode
            && model.graph_capture_auto_on()
            && model.kv_state_graph_safe()
            && !model.needs_split_graph_path();
        // The recording targets the stream the model's kernels run on.
        let stream = if eligible {
            model
                .model_cuda_stream()
                .or_else(|| crate::tensor::cuda_ext::stream_of(device).ok())
        } else {
            None
        };
        let ok = eligible && stream.is_some() && refused.is_none();
        if on_card {
            model.log_graph_capture_decision();
            let why = match (eligible, stream.is_some(), refused) {
                (true, false, _) => Some("no stream of the model's card to record on"),
                (true, true, Some(why)) => Some(why),
                _ => None,
            };
            if let Some(why) = why {
                info!("🎞️  CUDA graph capture: OFF for this request - {why}");
            }
        } else {
            info!("🎞️  CUDA graph capture: OFF - the decode runs on no card");
        }
        take_back_kept_graphs(state);
        let model = &mut state.model;
        let had = !state.kept_graphs.is_empty();
        let current = state.kept_graphs.take_current(model.graph_generation());
        let kept = match current.filter(|_| ok) {
            Some(kept) => {
                model.resume_graph_captured();
                Some(kept)
            }
            None => {
                if had {
                    model.invalidate_graph_state();
                }
                None
            }
        };
        let (step, verify, at) = match kept {
            Some((g, at)) => {
                let mut verify = g.verify;
                verify.for_next_request();
                (g.step, verify, RecordedAt::kept(at))
            }
            None => (None, VerifyGraphs::default(), RecordedAt::default()),
        };
        // A step kept from the last request is replayed from the first token: its first replay
        // is held against an eager step, as the last one of a fresh capture's is.
        let kept = step.is_some();
        let (graph, logits) = match step {
            Some((g, l)) => (Some(g), Some(l)),
            None => (None, None),
        };
        // 3 checks the first time the model records its step, the capture's own once the step
        // proved itself, 1 for a step kept from the last request.
        let proven = model.graph_proven(0);
        let validations_needed = if proven { 1 } else { GRAPH_VALIDATIONS };
        Self {
            stream,
            ok,
            disabled: false,
            graph,
            logits,
            verify,
            at,
            kept,
            mismatches: 0,
            warmed: kept,
            regrown: false,
            capture_attempted: kept,
            validations: if kept {
                validations_needed.saturating_sub(1)
            } else {
                0
            },
            validations_needed,
            proven,
            probation: false,
            launch_ns: 0,
            wait_ns: 0,
            replays: 0,
        }
    }

    /// Whether the next step may go through the recording.
    pub(super) fn replays(&self) -> bool {
        self.ok && !self.disabled
    }

    /// Whether a replay is trusted without an eager run beside it.
    pub(super) fn trusted(&self) -> bool {
        self.validations >= self.validations_needed
    }

    /// Readies the model for an eager step at `pos` after the recording's forwards.
    /// The recording's forwards append to the cache on the card without moving its host length.
    pub(super) fn before_eager(&self, model: &mut BoxedModelBackend, pos: usize) {
        if self.warmed {
            model.sync_kv_len_for_graph(pos);
        }
    }

    /// Forgets the recorded step, and replays none for the rest of the request: the step that
    /// follows runs eagerly from the state the model is read back to.
    pub(super) fn give_up(&mut self, model: &mut BoxedModelBackend) {
        self.drop_recording(model);
        self.kept = false;
        self.warmed = false;
        self.disabled = true;
    }

    /// Forgets the recorded step and its verifies, with the model's graph state.
    fn drop_recording(&mut self, model: &mut BoxedModelBackend) {
        self.graph = None;
        self.logits = None;
        model.invalidate_graph_state();
        self.verify.clear();
    }

    /// Steps the token `x` at `*pos` through the recording: warms the step's buffers, records the
    /// step or replays it, each check against an eager run included.
    /// An error is a recurrent state that could not go back: no token comes from a state of
    /// unknown origin.
    pub(super) fn step(
        &mut self,
        model: &mut BoxedModelBackend,
        x: &Tensor,
        pos: &mut usize,
    ) -> crate::tensor::Result<Stepped> {
        use crate::inference::stage_prof::prof_record;
        self.probation = false;
        let Some(stream) = self.stream.clone() else {
            return Ok(Stepped::Eager);
        };
        // The step's buffers take the position and the token's embedding.
        // A live graph that replays no further than this position (its recorded sequence
        // ceiling) is dropped and a new one recorded from here: warmup at this token, capture at
        // the next. When the state cannot be prepared even without a graph, the rest of the
        // request runs eagerly.
        // Caches that outgrow the step again before it is recorded anew grew by less than the
        // recording needs: the rest of the request runs eagerly.
        let t_prepare = std::time::Instant::now();
        if let Err(e) = model.update_graph_state(*pos) {
            self.drop_recording(model);
            if self.regrown {
                info!("the caches outgrew the step again at pos={pos} before it was recorded anew ({e}); eager decode for rest of request");
                self.disabled = true;
                return Ok(Stepped::Eager);
            }
            if let Err(again) = model.update_graph_state(*pos) {
                warn!("update_graph_state failed at pos={pos}: {again}. Disabling graph for rest of request.");
                self.disabled = true;
                model.invalidate_graph_state();
                self.verify.clear();
                return Ok(Stepped::Eager);
            }
            info!("graph replay ended at pos={pos} ({e}); recording a new graph from here");
            self.regrown = true;
            self.warmed = false;
            self.capture_attempted = false;
        }
        if let Err(e) = model.embed_for_graph(x) {
            warn!("embed_for_graph failed at pos={pos}: {e}. Disabling graph for rest of request.");
            self.disabled = true;
            self.drop_recording(model);
            return Ok(Stepped::Eager);
        }
        prof_record("token: prepare", t_prepare.elapsed().as_nanos() as u64);

        // -- Replay -------------------------------------------------------
        // A recurrent state advances with the replay, so the check below, which runs the same
        // step again, starts from a copy of it.
        // Without that copy the step runs once, eagerly, and the request records no graph again.
        let rerun = if self.graph.is_some()
            && self.logits.is_some()
            && self.validations < self.validations_needed
        {
            let rerun = Rerun::take(&**model, *pos);
            if !rerun.allows_rerun() {
                self.kept = false;
                self.disabled = true;
                self.drop_recording(model);
                return Ok(Stepped::Eager);
            }
            rerun
        } else {
            Rerun::From(Vec::new())
        };
        if let (Some(graph), Some(logits_ref)) = (self.graph.as_ref(), self.logits.clone()) {
            let _ = stream.synchronize();
            self.probation = self.validations < self.validations_needed;
            let t_launch = std::time::Instant::now();
            match graph.launch(model) {
                Ok(()) => {
                    self.launch_ns += t_launch.elapsed().as_nanos() as u64;
                    prof_record("token: launch", t_launch.elapsed().as_nanos() as u64);
                    let t_wait = std::time::Instant::now();
                    let _ = crate::tensor::cuda_ext::synchronize_yielding(&stream);
                    self.wait_ns += t_wait.elapsed().as_nanos() as u64;
                    prof_record("token: wait", t_wait.elapsed().as_nanos() as u64);
                    self.replays += 1;
                    if self.validations < self.validations_needed {
                        let rep_logits = host_row(&logits_ref);
                        let rep_argmax = argmax_of(&logits_ref);
                        // The states the replay left, kept to go on from the replay when the
                        // eager step is not finite.
                        let replay_states = Rerun::take(&**model, *pos);
                        rerun.restore(&mut **model).map_err(|e| {
                            crate::tensor::Error::msg(format!(
                                "recurrent state restore before probation failed: {e}"
                            ))
                        })?;
                        match model.forward_from_hidden() {
                            Ok(eag) => {
                                let _ = stream.synchronize();
                                let eag_argmax = argmax_of(&eag);
                                let agrees = rep_argmax.is_some() && rep_argmax == eag_argmax
                                    || rep_logits.as_ref().is_some_and(|g| {
                                        host_row(&eag).is_some_and(|e| {
                                            crate::inference::engine::decode_step::replay_agrees(
                                                g, &e,
                                            )
                                        })
                                    });
                                // An eager step that is not finite says nothing of the replay: a
                                // finite replay is kept and said.
                                let eag_finite =
                                    host_row(&eag).is_some_and(|v| v.iter().all(|x| x.is_finite()));
                                let rep_finite = rep_logits
                                    .as_ref()
                                    .is_some_and(|g| g.iter().all(|x| x.is_finite()));
                                if agrees {
                                    self.validations += 1;
                                    self.kept = false;
                                } else if !eag_finite && rep_finite {
                                    warn!("the eager probation step at pos={pos} is not finite; the finite replay is kept (argmax {:?})", rep_argmax);
                                    replay_states.restore(&mut **model).map_err(|e| {
                                        crate::tensor::Error::msg(format!(
                                            "recurrent state restore after probation failed: {e}"
                                        ))
                                    })?;
                                    self.validations += 1;
                                } else {
                                    warn!("CUDA graph replay!=eager at pos={pos} (argmax {:?} vs {:?}); the step is recorded again, the request decodes eagerly after repeated disagreements",
                                        rep_argmax, eag_argmax);
                                    // A step kept from the last request is recorded again, as a
                                    // fresh request records it.
                                    self.mismatches += usize::from(!self.kept);
                                    self.disabled = self.mismatches
                                        >= super::decode::REPLAY_MISMATCHES_TO_GIVE_UP;
                                    if !self.disabled {
                                        // A near tie flips on the last bits of an expert computed
                                        // on the host in one run and on the card in the other:
                                        // the step is recorded again before the request gives
                                        // it up.
                                        self.warmed = false;
                                        self.capture_attempted = false;
                                    }
                                    if std::mem::take(&mut self.kept) {
                                        self.warmed = false;
                                        self.capture_attempted = false;
                                        self.validations = 0;
                                    }
                                    self.drop_recording(model);
                                    *pos += 1;
                                    // The eager logits are the trusted ones.
                                    return Ok(Stepped::Logits(eag));
                                }
                            }
                            Err(e) if self.kept => {
                                // The step runs eagerly from the state the replay started from,
                                // and is recorded anew.
                                warn!("graph probation eager forward failed at pos={pos}: {e}; the kept graph is recorded again");
                                if rerun.holds_states() {
                                    rerun.restore(&mut **model).map_err(|e| {
                                        crate::tensor::Error::msg(format!(
                                            "recurrent state restore after probation failed: {e}"
                                        ))
                                    })?;
                                }
                                self.kept = false;
                                self.warmed = false;
                                self.capture_attempted = false;
                                self.validations = 0;
                                self.drop_recording(model);
                                return Ok(Stepped::Eager);
                            }
                            // The failed eager step left the recurrent states neither before nor
                            // after the step.
                            // They become the states the replay left, and the replay is kept.
                            // Without those, they go back to before the step, which then runs
                            // eagerly.
                            Err(e) if rerun.holds_states() => {
                                let back = if replay_states.allows_rerun() {
                                    warn!("graph probation eager forward failed at pos={pos}: {e}; trusting replay");
                                    replay_states.restore(&mut **model)
                                } else {
                                    warn!("graph probation eager forward failed at pos={pos}: {e}; eager decode for rest of request");
                                    rerun.restore(&mut **model)
                                };
                                back.map_err(|e| {
                                    crate::tensor::Error::msg(format!(
                                        "recurrent state restore after probation failed: {e}"
                                    ))
                                })?;
                                if !replay_states.allows_rerun() {
                                    self.kept = false;
                                    self.disabled = true;
                                    self.drop_recording(model);
                                    return Ok(Stepped::Eager);
                                }
                                self.validations += 1;
                            }
                            Err(e) => {
                                warn!("graph probation eager forward failed at pos={pos}: {e}; trusting replay");
                                self.validations += 1;
                            }
                        }
                    }
                    *pos += 1;
                    // Host KV bookkeeping for the device-side append.
                    model.sync_kv_len_for_graph(*pos);
                    #[cfg(test)]
                    let logits_ref = poisoned_if_asked(logits_ref, *pos - 1)?;
                    return Ok(Stepped::Logits(logits_ref));
                }
                Err(e) => {
                    warn!("Graph replay failed: {e}, falling back to normal forward");
                    // A replay that failed part way goes back to the recurrent states the step
                    // started from.
                    if rerun.holds_states() {
                        rerun.restore(&mut **model).map_err(|e| {
                            crate::tensor::Error::msg(format!(
                                "recurrent state restore after a failed replay: {e}"
                            ))
                        })?;
                    }
                    self.disabled = !self.kept;
                    if std::mem::take(&mut self.kept) {
                        self.warmed = false;
                        self.capture_attempted = false;
                        self.validations = 0;
                    }
                    self.drop_recording(model);
                    return Ok(Stepped::Eager);
                }
            }
        }

        // -- Warm-up (first decode step) ----------------------------------
        if !self.warmed {
            return match model.forward_from_hidden() {
                Ok(logits) => {
                    self.warmed = true;
                    *pos += 1;
                    Ok(Stepped::Logits(logits))
                }
                Err(e) => {
                    warn!("graph warmup forward failed at pos={pos}: {e}; eager decode for rest of request");
                    self.disabled = true;
                    model.invalidate_graph_state();
                    self.verify.clear();
                    Ok(Stepped::Eager)
                }
            };
        }

        // -- Capture (step after the warm-up) -----------------------------
        if !self.capture_attempted {
            self.capture_attempted = true;
            return self.capture(model, &stream, pos);
        }

        // Graph active but nothing produced: the step runs eagerly.
        Ok(Stepped::Eager)
    }

    /// Records the step at `*pos`, runs the recording once and holds it against an eager run.
    fn capture(
        &mut self,
        model: &mut BoxedModelBackend,
        stream: &std::sync::Arc<crate::tensor::cuda_ext::CudaStream>,
        pos: &mut usize,
    ) -> crate::tensor::Result<Stepped> {
        // KV safety is dynamic (a failed Q8 append drops the cache mid-request): it is checked
        // again at the capture.
        if !model.kv_state_graph_safe() {
            warn!("KV state no longer graph-safe at pos={pos}; skipping graph capture (eager decode for rest of request)");
            self.disabled = true;
            model.invalidate_graph_state();
            self.verify.clear();
            return Ok(Stepped::Eager);
        }
        if let Err(e) = stream.synchronize() {
            warn!("sync before capture failed at pos={pos}: {e:?}; eager decode");
            self.disabled = true;
            model.invalidate_graph_state();
            self.verify.clear();
            return Ok(Stepped::Eager);
        }
        let Some((g, logits)) = super::decode::capture_decode_graph(model, stream, *pos, false)
        else {
            // A capture only records, so the forward never ran: this token runs eagerly on the
            // primed buffers, and the rest of the request on the plain path.
            self.disabled = true;
            return match model.forward_from_hidden() {
                Ok(l) => {
                    *pos += 1;
                    model.invalidate_graph_state();
                    self.verify.clear();
                    Ok(Stepped::Logits(l))
                }
                Err(e) => {
                    warn!("eager forward after failed capture also failed: {e}");
                    model.invalidate_graph_state();
                    self.verify.clear();
                    Ok(Stepped::Eager)
                }
            };
        };
        // A capture only records: the recording runs once so that this token's forward runs,
        // then the first check against an eager forward.
        // The check runs the step a second time from the recurrent states it started from.
        // Without a copy of them the graph is not run and the step runs once, eagerly.
        let rerun = Rerun::take(&**model, *pos);
        let launched = if rerun.allows_rerun() {
            g.launch(model)
        } else {
            Err(crate::tensor::Error::msg(
                "the recurrent states were not copied",
            ))
        };
        match launched {
            Ok(()) => {
                let _ = stream.synchronize();
                let rep_argmax = argmax_of(&logits);
                let rep_logits = host_row(&logits);
                rerun.restore(&mut **model).map_err(|e| {
                    crate::tensor::Error::msg(format!(
                        "recurrent state restore before probation failed: {e}"
                    ))
                })?;
                match model.forward_from_hidden() {
                    Ok(eag) => {
                        let _ = stream.synchronize();
                        let eag_argmax = argmax_of(&eag);
                        let agrees = (rep_argmax.is_some() && rep_argmax == eag_argmax)
                            || rep_logits.as_ref().is_some_and(|g| {
                                host_row(&eag).is_some_and(|e| {
                                    crate::inference::engine::decode_step::replay_agrees(g, &e)
                                })
                            });
                        if agrees {
                            self.validations += 1;
                            *pos += 1;
                            model.sync_kv_len_for_graph(*pos);
                            model.mark_graph_captured();
                            self.logits = Some(logits.clone());
                            self.at.note(model.graph_generation());
                            self.regrown = false;
                            self.graph = Some(g);
                            return Ok(Stepped::Logits(logits));
                        }
                        warn!("CUDA graph capture-launch!=eager at pos={pos} (argmax {:?} vs {:?}); the step is recorded again, the request decodes eagerly after repeated disagreements",
                            rep_argmax, eag_argmax);
                        drop(g);
                        self.mismatches += 1;
                        self.disabled =
                            self.mismatches >= super::decode::REPLAY_MISMATCHES_TO_GIVE_UP;
                        if !self.disabled {
                            // A near tie flips on the last bits of an expert computed on the host
                            // in one run and on the card in the other: the step is recorded again
                            // before the request gives it up.
                            self.warmed = false;
                            self.capture_attempted = false;
                        }
                        model.invalidate_graph_state();
                        self.verify.clear();
                        *pos += 1;
                        Ok(Stepped::Logits(eag))
                    }
                    // The failed eager step left the recurrent states neither before nor after
                    // the step: they go back to before it, and the step runs once more, eagerly.
                    Err(e) if rerun.holds_states() => {
                        warn!("graph probation eager forward failed at pos={pos}: {e}; eager decode for rest of request");
                        rerun.restore(&mut **model).map_err(|e| {
                            crate::tensor::Error::msg(format!(
                                "recurrent state restore after probation failed: {e}"
                            ))
                        })?;
                        drop(g);
                        self.disabled = true;
                        model.invalidate_graph_state();
                        self.verify.clear();
                        Ok(Stepped::Eager)
                    }
                    Err(e) => {
                        warn!("graph probation eager forward failed at pos={pos}: {e}; trusting captured graph");
                        self.validations += 1;
                        *pos += 1;
                        model.sync_kv_len_for_graph(*pos);
                        model.mark_graph_captured();
                        self.logits = Some(logits.clone());
                        self.at.note(model.graph_generation());
                        self.regrown = false;
                        self.graph = Some(g);
                        Ok(Stepped::Logits(logits))
                    }
                }
            }
            Err(e) => {
                warn!("Captured graph not run at pos={pos}: {e}; eager decode for rest of request");
                drop(g);
                self.disabled = true;
                // A launch that failed part way goes back to the recurrent states the step
                // started from.
                if rerun.holds_states() {
                    rerun.restore(&mut **model).map_err(|e| {
                        crate::tensor::Error::msg(format!(
                            "recurrent state restore after a failed launch: {e}"
                        ))
                    })?;
                }
                match model.forward_from_hidden() {
                    Ok(l) => {
                        *pos += 1;
                        model.invalidate_graph_state();
                        self.verify.clear();
                        Ok(Stepped::Logits(l))
                    }
                    Err(e2) => {
                        warn!("eager forward after failed graph launch also failed: {e2}");
                        // The eager path starts from the states the step started from.
                        if rerun.holds_states() {
                            rerun.restore(&mut **model).map_err(|e| {
                                crate::tensor::Error::msg(format!(
                                    "recurrent state restore after a failed step: {e}"
                                ))
                            })?;
                        }
                        model.invalidate_graph_state();
                        self.verify.clear();
                        Ok(Stepped::Eager)
                    }
                }
            }
        }
    }

    /// Ends the request's recording on `state`.
    /// A step that went through every check proved itself for this model.
    /// The step and its verify windows are kept on the loaded model for the next request when
    /// `keep` holds and every recording of the request shares the model's current graph
    /// generation; otherwise they are dropped with the graph state.
    pub(super) fn finish(mut self, state: &mut LoadedModelState, keep: bool) {
        if !self.proven && self.trusted() && !self.disabled {
            state.model.mark_graph_proven(0);
        }
        let keep_at = self
            .at
            .keepable(state.model.graph_generation())
            .filter(|_| !self.disabled && keep);
        match (self.graph.take(), self.logits.take(), keep_at) {
            (Some(g), Some(l), Some(at)) => {
                let graphs = DecodeGraphs {
                    step: Some((g, l)),
                    verify: self.verify,
                };
                state.kept_graphs.keep(graphs, Some(at));
                state.model.note_graphs_kept(Some(at.1));
            }
            (g, l, _) => {
                let recorded = g.is_some() || !self.verify.is_empty();
                drop(g);
                drop(l);
                self.verify.clear();
                if recorded {
                    state.model.invalidate_graph_state();
                }
            }
        }
    }
}

/// The row of `logits` on the host, `None` when it cannot be read.
#[cfg(feature = "gpu")]
fn host_row(logits: &Tensor) -> Option<Vec<f32>> {
    // MEMORY: bounded by 1 row of logits.
    logits
        .flatten_all()
        .ok()
        .and_then(|t| t.to_vec1::<f32>().ok())
}

/// The index of the largest entry of `logits`, `None` when it cannot be read.
#[cfg(feature = "gpu")]
fn argmax_of(logits: &Tensor) -> Option<u32> {
    logits
        .flatten_all()
        .ok()
        .and_then(|t| t.argmax(0).ok())
        .and_then(|t| t.to_scalar::<u32>().ok())
}
