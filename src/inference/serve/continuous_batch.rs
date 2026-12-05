//! Continuous-batching engine - wires the [`scheduler`](crate::inference::serve::scheduler) +
//! [`paged_kv`](crate::inference::cache::paged_kv) store into one decode loop behind a model
//! interface. This is the integration layer of the throughput-vs-vLLM feature.
//!
//! Each `step()`: ask the scheduler for the per-step [`BatchPlan`], turn it into
//! [`StepItem`]s (the input tokens + their paged KV slots / block tables), run
//! ONE batched model forward, append the sampled tokens, and let the scheduler
//! free finished sequences. New requests join and finished ones leave between
//! every step - no head-of-line blocking, no idle slots.
//!
//! The model plugs in via [`BatchedModel`]: it runs the batched forward (batched
//! GEMMs + paged attention reading KV through the block tables), writes new KV to
//! the store at the given slots, and returns one sampled token per item. Keeping
//! the model behind a trait lets the whole control flow be validated now with a
//! mock (the test below), with the real CUDA batched-paged forward as a drop-in
//! impl - exactly the data-plane work that remains.

use crate::inference::cache::paged_kv::{PagedKvAllocator, SeqId};
use crate::inference::serve::scheduler::{BatchPlan, FinishReason, Scheduler, SchedulerConfig};
use crate::tensor::Result;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One unit of work for the model this step. `tokens` are the inputs to embed:
/// the whole prompt for a prefill, the single most-recent token for a decode.
/// `slots`/`block_table` come from the paged allocator (write KV at `slots`,
/// attend over `block_table`).
pub struct StepItem {
    pub seq: SeqId,
    pub is_prefill: bool,
    pub tokens: Vec<u32>,
    pub slots: Vec<usize>,
    pub block_table: Vec<u32>,
    pub context_len: usize,
    /// Per-request sampling controls applied by the model adapter to this item's
    /// logits (greedy by default -> bit-identical argmax).
    pub sampling: SamplingParams,
    /// Tail of (prompt+generated) for the repeat-penalty window - the adapter has
    /// no per-seq history of its own, so the engine supplies it each step.
    pub recent_tokens: Vec<u32>,
    /// Prefix cache (prefill only): tokens 0..cached_len are already resident, so
    /// the model computes only `tokens[cached_len..]`, gathering the prefix KV via
    /// `block_table`. 0 = full prefill (the default).
    pub cached_len: usize,
    /// Raised when the request is abandoned: a prefill read in chunks stops at its next chunk.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl StepItem {
    /// Whether the request of this item was abandoned.
    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }
}

/// Per-request sampling controls (mirrors the serial path's GenerationParams
/// subset). `temperature == 0` (the default) ⇒ greedy argmax - bit-identical to
/// the non-sampling path, so the greedy bench is unaffected.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    /// The tokens that end this request, when they are not the worker's own.
    pub ends: Option<Vec<u32>>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 0,
            ends: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self::default()
    }
    /// True when this reduces to plain argmax (no temperature, no penalty) - lets
    /// the adapter keep the exact argmax fast path for greedy requests.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.repeat_penalty <= 1.0
    }
}

/// The last `repeat_last_n` tokens of (prompt ++ generated): the repeat-penalty window
/// the model adapter applies to this step's logits.
///
/// Empty when the penalty is 1.0 or below: the batch samplers apply none then.
fn recent_window(prompt: &[u32], generated: &[u32], sampling: &SamplingParams) -> Vec<u32> {
    let last_n = sampling.repeat_last_n;
    if last_n == 0 || sampling.repeat_penalty <= 1.0 {
        return Vec::new();
    }
    let total = prompt.len() + generated.len();
    let start = total.saturating_sub(last_n);
    let mut out = Vec::with_capacity(total - start);
    out.extend(prompt.iter().chain(generated.iter()).skip(start).copied());
    out
}

/// The model side of the loop. One call = one batched forward over all items,
/// returning the sampled next token per item (same order). The MODEL owns its KV
/// (one paged store per layer - all layers share the allocator's block tables, so
/// the same `slots`/`block_table` in each [`StepItem`] address every layer); the
/// engine owns only block bookkeeping. This matches real transformers (L layers,
/// L KV caches) and keeps the engine model-agnostic.
pub trait BatchedModel {
    fn step(&mut self, items: &[StepItem]) -> Result<Vec<u32>>;

    /// The prompt tokens of `seq` its prefill read from a cache the model keeps beside the paged
    /// store.
    /// `None` leaves the count the paged prefix cache gave.
    fn cached_prompt(&self, _seq: SeqId) -> Option<usize> {
        None
    }

    /// Drops what the model keeps for `seq` beside the paged store: the sequence finished or
    /// was aborted.
    fn release(&mut self, _seq: SeqId) {}

    /// Gives the model the probe the prompt of `seq` reports its reading to.
    fn watch(&mut self, _seq: SeqId, _probe: std::sync::Arc<crate::request_metrics::RequestProbe>) {
    }
}

/// A generation request.
pub struct GenReq {
    pub id: SeqId,
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampling: SamplingParams,
}

/// A completed sequence's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenDone {
    pub id: SeqId,
    pub tokens: Vec<u32>,
    pub reason: FinishReason,
}

struct ReqState {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    last_was_prefill: bool,
    sampling: SamplingParams,
    /// Whether a step has started this request's prompt.
    admitted: bool,
    /// The tokens the request may generate.
    max_new: usize,
}

pub struct ContinuousBatchEngine<M: BatchedModel> {
    sched: Scheduler,
    model: M,
    /// The tokens that end a sequence: the model's end of text and its other end-of-turn
    /// tokens.
    eos: Vec<u32>,
    reqs: HashMap<SeqId, ReqState>,
    /// The requests whose prompt a step started since the last [`Self::take_admitted`]: when,
    /// and how many of its tokens the prefix cache served.
    admitted: Vec<(SeqId, std::time::Instant, usize)>,
    /// The flag each request raises when it is abandoned.
    cancels: HashMap<SeqId, Arc<AtomicBool>>,
    /// The requests dropped since the last [`Self::take_cancelled`] because they were abandoned.
    cancelled: Vec<SeqId>,
}

impl<M: BatchedModel> ContinuousBatchEngine<M> {
    pub fn new(
        model: M,
        eos: Vec<u32>,
        num_blocks: usize,
        block_size: usize,
        max_running: usize,
        max_prefill_tokens: usize,
    ) -> Result<Self> {
        // Automatic prefix caching (shared prompt prefixes reuse KV blocks across
        // requests - solves multi-turn chat re-prefill) is always enabled.
        let alloc = PagedKvAllocator::new_with_prefix(num_blocks, block_size);
        let sched = Scheduler::new(
            alloc,
            SchedulerConfig {
                max_running,
                max_prefill_tokens,
            },
        );
        Ok(Self {
            sched,
            model,
            eos,
            reqs: HashMap::new(),
            admitted: Vec::new(),
            cancels: HashMap::new(),
            cancelled: Vec::new(),
        })
    }

    /// Drops `seq` at the next step once `flag` is raised: queued, while its prompt is read, or
    /// while it decodes.
    pub fn cancel_on(&mut self, seq: SeqId, flag: Arc<AtomicBool>) {
        self.cancels.insert(seq, flag);
    }

    /// The requests dropped since the last call because they were abandoned.
    pub fn take_cancelled(&mut self) -> Vec<SeqId> {
        std::mem::take(&mut self.cancelled)
    }

    /// Drops the abandoned requests: their blocks, what the model keeps for them and their
    /// state.
    fn drop_cancelled(&mut self) {
        let raised: Vec<SeqId> = self
            .cancels
            .iter()
            .filter(|(_, f)| f.load(Ordering::Relaxed))
            .map(|(&id, _)| id)
            .collect();
        for id in raised {
            self.cancels.remove(&id);
            if self.reqs.remove(&id).is_none() {
                continue;
            }
            self.sched.abort(id);
            self.model.release(id);
            self.cancelled.push(id);
        }
    }

    pub fn submit(&mut self, req: GenReq) {
        self.submit_scoped(req, 0);
    }

    /// [`Self::submit`] for a caller of `scope`: its prompt reuses only the cached prompt
    /// blocks of the same scope. 0 is the common scope.
    pub fn submit_scoped(&mut self, req: GenReq, scope: u64) {
        self.sched
            .add_scoped_request(req.id, req.prompt.clone(), req.max_new, scope);
        self.reqs.insert(
            req.id,
            ReqState {
                prompt: req.prompt,
                generated: Vec::new(),
                last_was_prefill: false,
                sampling: req.sampling,
                admitted: false,
                max_new: req.max_new,
            },
        );
    }

    /// The requests whose prompt a step started since the last call: when, and how many of
    /// its tokens the prefix cache served.
    pub fn take_admitted(&mut self) -> Vec<(SeqId, std::time::Instant, usize)> {
        std::mem::take(&mut self.admitted)
    }

    /// Gives the model the probe the prompt of `seq` reports its reading to.
    pub fn watch(
        &mut self,
        seq: SeqId,
        probe: std::sync::Arc<crate::request_metrics::RequestProbe>,
    ) {
        self.model.watch(seq, probe);
    }

    pub fn is_idle(&self) -> bool {
        self.sched.is_idle()
    }

    /// The model the engine ran.
    pub fn into_model(self) -> M {
        self.model
    }

    /// Aborts the sequences a step has started, after a model step error: frees their KV and
    /// what the model keeps for them, and returns their ids for the caller to close their
    /// channels.
    ///
    /// A request no step has started stays queued, in the order of its submission.
    pub fn abort_started(&mut self) -> Vec<SeqId> {
        let mut started = Vec::new();
        let mut queued = Vec::new();
        for (id, r) in self.reqs.drain() {
            if r.admitted {
                started.push(id);
            } else {
                queued.push((id, r));
            }
        }
        self.sched.reset();
        self.admitted.clear();
        for &id in &started {
            self.model.release(id);
            self.cancels.remove(&id);
        }
        queued.sort_by_key(|(id, _)| *id);
        for (id, r) in queued {
            self.sched.add_request(id, r.prompt.clone(), r.max_new);
            self.reqs.insert(id, r);
        }
        started
    }

    /// Run one batched step. Returns sequences that finished this step.
    pub fn step(&mut self) -> Result<Vec<GenDone>> {
        Ok(self.step_stream()?.1)
    }

    /// Run one batched step, returning BOTH the per-sequence tokens emitted this
    /// step (for incremental streaming) AND the sequences that finished. Each
    /// active sequence emits exactly one new token per step (a prefill emits its
    /// first generated token); prompt tokens are never emitted here.
    pub fn step_stream(&mut self) -> Result<(Vec<(SeqId, u32)>, Vec<GenDone>)> {
        self.drop_cancelled();
        let plan: BatchPlan = self.sched.schedule();
        if plan.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        // Build model inputs from the plan + per-request token state.
        let started = std::time::Instant::now();
        let admitted_before = self.admitted.len();
        let mut items = Vec::with_capacity(plan.num_seqs());
        for p in &plan.prefills {
            let r = self.reqs.get_mut(&p.seq).expect("submitted");
            r.last_was_prefill = true;
            if !r.admitted {
                r.admitted = true;
                self.admitted.push((p.seq, started, p.cached_len));
            }
            let recent = recent_window(&r.prompt, &r.generated, &r.sampling);
            // A sequence preempted after generating prefills its generated tokens with its
            // prompt, and its next token continues the stream the client already holds.
            let mut tokens = r.prompt.clone();
            tokens.extend_from_slice(&r.generated);
            items.push(StepItem {
                seq: p.seq,
                is_prefill: true,
                tokens,
                slots: p.slots.clone(),
                // Full prefill: self-attends over its own slots (no block table).
                // Prefix-cached prefill (cached_len>0): the block table lets the
                // suffix gather the cached prefix KV; `slots` are the suffix slots.
                block_table: p.block_table.clone(),
                context_len: p.prompt_len,
                sampling: r.sampling.clone(),
                recent_tokens: recent,
                cached_len: p.cached_len,
                cancel: self.cancels.get(&p.seq).cloned(),
            });
        }
        for d in &plan.decodes {
            let r = self.reqs.get_mut(&d.seq).expect("running");
            // input is the most recently produced token
            let last = *r
                .generated
                .last()
                .unwrap_or_else(|| r.prompt.last().expect("non-empty prompt"));
            r.last_was_prefill = false;
            let recent = recent_window(&r.prompt, &r.generated, &r.sampling);
            items.push(StepItem {
                seq: d.seq,
                is_prefill: false,
                tokens: vec![last],
                slots: vec![d.slot],
                block_table: d.block_table.clone(),
                context_len: d.context_len,
                sampling: r.sampling.clone(),
                recent_tokens: recent,
                cached_len: 0,
                cancel: self.cancels.get(&d.seq).cloned(),
            });
        }

        let sampled = self.model.step(&items)?;
        debug_assert_eq!(sampled.len(), items.len());
        // A request abandoned during the step leaves before its token or its prompt blocks are
        // kept: a prefill it stopped part way wrote only some of its rows.
        self.drop_cancelled();
        for (seq, _, cached) in &mut self.admitted[admitted_before..] {
            if let Some(read) = self.model.cached_prompt(*seq) {
                *cached = read;
            }
        }

        // Publish freshly-prefilled prompts' full blocks to the prefix cache so
        // later requests with a shared prefix reuse them (no-op when disabled).
        if self.sched.prefix_enabled() {
            for p in &plan.prefills {
                let prompt = match self.reqs.get(&p.seq) {
                    Some(r) => r.prompt.clone(),
                    None => continue,
                };
                self.sched.commit_prefix(p.seq, &prompt);
            }
        }

        // Record tokens + tell the scheduler which sequences hit EOS.
        let mut results = Vec::with_capacity(items.len());
        let mut emits = Vec::with_capacity(items.len());
        for (it, &tok) in items.iter().zip(sampled.iter()) {
            let Some(r) = self.reqs.get_mut(&it.seq) else {
                continue;
            };
            r.generated.push(tok);
            emits.push((it.seq, tok));
            let ends = it.sampling.ends.as_deref().unwrap_or(&self.eos);
            results.push((it.seq, ends.contains(&tok)));
        }
        let finished = self.sched.on_step_done(&results);
        for (id, _) in &finished {
            self.model.release(*id);
            self.cancels.remove(id);
        }

        let done = finished
            .into_iter()
            .map(|(id, reason)| {
                let st = self.reqs.remove(&id).unwrap();
                GenDone {
                    id,
                    tokens: st.generated,
                    reason,
                }
            })
            .collect();
        Ok((emits, done))
    }

    /// Drive to completion (test/offline-batch convenience). Returns all outputs.
    pub fn run_to_idle(&mut self) -> Result<Vec<GenDone>> {
        let mut out = Vec::new();
        let mut guard = 0usize;
        while !self.sched.is_idle() {
            out.extend(self.step()?);
            guard += 1;
            assert!(guard < 1_000_000, "continuous-batch loop runaway");
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock model: deterministic, KV-free - validates the LOOP, not attention.
    /// Emits a per-seq counter; EOS after the seq's `stop_after` tokens. Verifies
    /// the engine feeds it the right items and tracks tokens/finish correctly.
    struct MockModel {
        eos: u32,
        stop_after: HashMap<SeqId, usize>, // seq -> emit EOS on this token index
        seen_prefill: std::cell::RefCell<Vec<SeqId>>,
    }
    impl BatchedModel for MockModel {
        fn step(&mut self, items: &[StepItem]) -> Result<Vec<u32>> {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                if it.is_prefill {
                    self.seen_prefill.borrow_mut().push(it.seq);
                }
                // token index this seq is about to produce = (its prior count).
                // We don't track count here; encode it via context_len for prefill
                // (=prompt_len -> token 0) and decode carries growing context.
                let idx = if it.is_prefill { 0 } else { it.context_len }; // monotone-ish
                let stop = *self.stop_after.get(&it.seq).unwrap_or(&usize::MAX);
                out.push(if idx >= stop {
                    self.eos
                } else {
                    1000 + it.seq as u32
                });
            }
            Ok(out)
        }
    }

    fn engine(num_blocks: usize, stop: HashMap<SeqId, usize>) -> ContinuousBatchEngine<MockModel> {
        let m = MockModel {
            eos: 0,
            stop_after: stop,
            seen_prefill: Default::default(),
        };
        ContinuousBatchEngine::new(m, vec![0], num_blocks, 16, 8, 4096).unwrap()
    }

    /// Model whose next token depends on every token of the sequence so far: a prefill
    /// gives it the whole history, a decode the token that extends it.
    #[derive(Default)]
    struct HistoryModel {
        history: HashMap<SeqId, Vec<u32>>,
        prefills: usize,
    }
    impl BatchedModel for HistoryModel {
        fn step(&mut self, items: &[StepItem]) -> Result<Vec<u32>> {
            Ok(items
                .iter()
                .map(|it| {
                    let h = self.history.entry(it.seq).or_default();
                    if it.is_prefill {
                        *h = it.tokens.clone();
                        self.prefills += 1;
                    } else {
                        h.push(it.tokens[0]);
                    }
                    let mix = h.iter().fold(h.len() as u64, |a, &t| {
                        a.wrapping_mul(31).wrapping_add(t as u64)
                    });
                    10 + (mix % 900) as u32
                })
                .collect())
        }
    }

    fn generations(num_blocks: usize) -> (HashMap<u64, Vec<u32>>, usize) {
        let mut e =
            ContinuousBatchEngine::new(HistoryModel::default(), vec![0], num_blocks, 16, 8, 4096)
                .unwrap();
        for id in 1..=4u64 {
            e.submit(GenReq {
                id,
                prompt: (0..20).map(|t| t + id as u32).collect(),
                max_new: 40,
                sampling: SamplingParams::greedy(),
            });
        }
        let done = e.run_to_idle().unwrap();
        (
            done.into_iter().map(|d| (d.id, d.tokens)).collect(),
            e.model.prefills,
        )
    }

    #[test]
    fn a_preempted_sequence_continues_the_tokens_it_had_generated() {
        let (roomy, roomy_prefills) = generations(64);
        let (tight, tight_prefills) = generations(8);
        assert_eq!((roomy.len(), roomy_prefills), (4, 4));
        assert!(tight_prefills > 4, "the tight cache preempts");
        assert_eq!(tight, roomy);
    }

    /// A penalty of 1.0 hands the sampler no window; a penalty above it hands the last tokens.
    #[test]
    fn the_penalty_window_is_built_only_for_a_penalty() {
        let (prompt, generated) = ([1, 2, 3], [4, 5]);
        let at = |repeat_penalty| SamplingParams {
            repeat_penalty,
            repeat_last_n: 4,
            ..SamplingParams::greedy()
        };
        assert!(recent_window(&prompt, &generated, &at(1.0)).is_empty());
        assert_eq!(
            recent_window(&prompt, &generated, &at(1.1)),
            vec![2, 3, 4, 5]
        );
    }

    #[test]
    fn single_request_generates_to_length() {
        let mut e = engine(64, HashMap::new());
        e.submit(GenReq {
            id: 1,
            prompt: vec![5, 6, 7],
            max_new: 4,
            sampling: SamplingParams::greedy(),
        });
        let done = e.run_to_idle().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, 1);
        assert_eq!(done[0].tokens.len(), 4); // exactly max_new
        assert_eq!(done[0].reason, FinishReason::Length);
        assert!(e.is_idle());
    }

    #[test]
    fn abort_started_clears_state_and_frees_blocks() {
        let mut e = engine(64, HashMap::new());
        let free0 = e.sched.free_blocks();
        for id in 1..=4 {
            e.submit(GenReq {
                id,
                prompt: vec![1, 2, 3],
                max_new: 10,
                sampling: SamplingParams::greedy(),
            });
        }
        let _ = e.step().unwrap(); // prefill: allocate blocks for the 4 seqs
        assert!(e.sched.free_blocks() < free0, "blocks in use after prefill");
        let aborted = e.abort_started();
        assert_eq!(aborted.len(), 4, "all in-flight seqs reported");
        assert!(e.is_idle(), "engine idle after abort");
        assert_eq!(
            e.sched.free_blocks(),
            free0,
            "all KV blocks reclaimed - no leak"
        );
    }

    #[test]
    fn concurrent_requests_all_complete() {
        let mut e = engine(64, HashMap::new());
        for id in 1..=5 {
            e.submit(GenReq {
                id,
                prompt: vec![1, 2],
                max_new: 3,
                sampling: SamplingParams::greedy(),
            });
        }
        let done = e.run_to_idle().unwrap();
        assert_eq!(done.len(), 5);
        for d in &done {
            assert_eq!(d.tokens.len(), 3);
        }
        // all five distinct ids returned
        let ids: std::collections::HashSet<_> = done.iter().map(|d| d.id).collect();
        assert_eq!(ids.len(), 5);
    }

    #[test]
    fn eos_stops_before_max_new() {
        // seq 1 emits EOS once context_len >= 5 (prompt 3 + a couple decodes).
        let mut stop = HashMap::new();
        stop.insert(1u64, 5usize);
        let mut e = engine(64, stop);
        e.submit(GenReq {
            id: 1,
            prompt: vec![9, 9, 9],
            max_new: 100,
            sampling: SamplingParams::greedy(),
        });
        let done = e.run_to_idle().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].reason, FinishReason::Eos);
        assert!(done[0].tokens.len() < 100); // stopped early on EOS
        assert_eq!(*done[0].tokens.last().unwrap(), 0); // last token is EOS
    }

    /// A request's own end tokens replace the worker's: with none, the EOS the model draws
    /// ends nothing and the request runs to `max_new`; with the request's token, that token
    /// ends it.
    #[test]
    fn a_requests_end_tokens_replace_the_workers() {
        let mut stop = HashMap::new();
        stop.insert(1u64, 5usize);
        let mut e = engine(64, stop);
        e.submit(GenReq {
            id: 1,
            prompt: vec![9, 9, 9],
            max_new: 12,
            sampling: SamplingParams {
                ends: Some(Vec::new()),
                ..SamplingParams::greedy()
            },
        });
        let done = e.run_to_idle().unwrap();
        assert_eq!(done[0].reason, FinishReason::Length);
        assert_eq!(done[0].tokens.len(), 12);
        let mut e = engine(64, HashMap::new());
        e.submit(GenReq {
            id: 2,
            prompt: vec![9],
            max_new: 12,
            sampling: SamplingParams {
                ends: Some(vec![1002]),
                ..SamplingParams::greedy()
            },
        });
        let done = e.run_to_idle().unwrap();
        assert_eq!(done[0].reason, FinishReason::Eos);
        assert_eq!(done[0].tokens, vec![1002]);
    }

    /// Model that logs the sequences the engine tells it to drop.
    #[derive(Default)]
    struct ReleaseLog {
        released: Vec<SeqId>,
    }
    impl BatchedModel for ReleaseLog {
        fn step(&mut self, items: &[StepItem]) -> Result<Vec<u32>> {
            Ok(items.iter().map(|_| 1).collect())
        }
        fn release(&mut self, seq: SeqId) {
            self.released.push(seq);
        }
    }

    /// A sequence is released once, when it finishes or when the engine aborts it.
    #[test]
    fn a_finished_or_aborted_sequence_is_released_once() {
        let mut e =
            ContinuousBatchEngine::new(ReleaseLog::default(), vec![0], 64, 16, 8, 4096).unwrap();
        let submit = |e: &mut ContinuousBatchEngine<ReleaseLog>, id: SeqId, max_new: usize| {
            e.submit(GenReq {
                id,
                prompt: vec![5, 6],
                max_new,
                sampling: SamplingParams::greedy(),
            })
        };
        for id in 1..=3 {
            submit(&mut e, id, 2 + id as usize);
        }
        e.run_to_idle().unwrap();
        let mut finished = e.model.released.clone();
        finished.sort();
        assert_eq!(finished, vec![1, 2, 3]);
        for id in 4..=5 {
            submit(&mut e, id, 10);
        }
        e.step().unwrap();
        e.abort_started();
        let mut aborted = e.model.released[3..].to_vec();
        aborted.sort();
        assert_eq!(aborted, vec![4, 5]);
    }

    /// An abort ends the requests a step started.
    /// The requests no step started stay queued and get their whole answers.
    #[test]
    fn a_request_no_step_started_outlives_an_abort() {
        let m = MockModel {
            eos: 0,
            stop_after: HashMap::new(),
            seen_prefill: Default::default(),
        };
        // A step admits the prompt rows of 1 request.
        let mut e = ContinuousBatchEngine::new(m, vec![0], 64, 16, 8, 4).unwrap();
        let free0 = e.sched.free_blocks();
        for id in 1..=3 {
            e.submit(GenReq {
                id,
                prompt: vec![5, 6, 7],
                max_new: 3,
                sampling: SamplingParams::greedy(),
            });
        }
        e.step().unwrap();
        assert_eq!(e.abort_started(), vec![1]);
        let done = e.run_to_idle().unwrap();
        let mut ids: Vec<SeqId> = done.iter().map(|d| d.id).collect();
        ids.sort();
        assert_eq!(ids, vec![2, 3]);
        assert!(done.iter().all(|d| d.tokens.len() == 3));
        assert!(e.is_idle());
        assert_eq!(e.sched.free_blocks(), free0, "every block came back");
    }

    /// Model that raises the flag of the requests whose prompt it reads, as a client that leaves
    /// during the read does.
    #[derive(Default)]
    struct LeftDuringRead {
        leave: HashMap<SeqId, Arc<AtomicBool>>,
        released: Vec<SeqId>,
    }
    impl BatchedModel for LeftDuringRead {
        fn step(&mut self, items: &[StepItem]) -> Result<Vec<u32>> {
            for it in items.iter().filter(|it| it.is_prefill) {
                if let Some(flag) = self.leave.get(&it.seq) {
                    assert!(it.cancel.is_some(), "the item carries the flag");
                    flag.store(true, Ordering::Relaxed);
                }
            }
            Ok(items.iter().map(|_| 1).collect())
        }
        fn release(&mut self, seq: SeqId) {
            self.released.push(seq);
        }
    }

    /// A request abandoned while queued or while its prompt is read is dropped: no token of it
    /// is emitted, its blocks come back and are not kept for a later prompt, and the requests
    /// beside it get their whole answers.
    #[test]
    fn an_abandoned_request_is_dropped_and_the_others_finish() {
        let read = Arc::new(AtomicBool::new(false));
        let queued = Arc::new(AtomicBool::new(false));
        let model = LeftDuringRead {
            leave: HashMap::from([(1, read.clone())]),
            ..Default::default()
        };
        let mut e = ContinuousBatchEngine::new(model, vec![0], 64, 16, 8, 4096).unwrap();
        let free0 = e.sched.free_blocks();
        // The abandoned read has a prompt of its own, longer than 1 block.
        let left: Vec<u32> = (100..140).collect();
        let kept: Vec<u32> = (0..40).collect();
        for (id, prompt) in [(1, &left), (2, &kept), (3, &kept)] {
            e.submit(GenReq {
                id,
                prompt: prompt.clone(),
                max_new: 3,
                sampling: SamplingParams::greedy(),
            });
        }
        e.cancel_on(1, read);
        e.cancel_on(3, queued.clone());
        queued.store(true, Ordering::Relaxed);
        let (emits, done) = e.step_stream().unwrap();
        assert!(emits.iter().all(|(id, _)| *id == 2), "{emits:?}");
        assert!(done.is_empty());
        let mut dropped = e.take_cancelled();
        dropped.sort();
        assert_eq!(dropped, vec![1, 3]);
        let mut released = e.model.released.clone();
        released.sort();
        assert_eq!(released, vec![1, 3]);
        let done = e.run_to_idle().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].id, done[0].tokens.len()), (2, 3));
        // The finished prompt keeps its full blocks for reuse, and no other block is held.
        assert_eq!(e.sched.free_blocks(), free0 - kept.len() / 16);
        e.take_admitted();
        // The prompt the abandoned read wrote part of is not kept for reuse.
        e.submit(GenReq {
            id: 4,
            prompt: left,
            max_new: 1,
            sampling: SamplingParams::greedy(),
        });
        e.step_stream().unwrap();
        let admitted = e.take_admitted();
        assert_eq!(admitted.len(), 1, "{admitted:?}");
        assert_eq!(admitted[0].2, 0, "{admitted:?}");
    }

    #[test]
    fn more_requests_than_kv_capacity_still_all_finish() {
        // tiny KV (2 blocks x 16 = 32 slots) but 6 short requests -> they must
        // queue/admit as capacity frees, and all complete (no deadlock).
        let mut e = engine(2, HashMap::new());
        for id in 1..=6 {
            e.submit(GenReq {
                id,
                prompt: vec![1],
                max_new: 2,
                sampling: SamplingParams::greedy(),
            });
        }
        let done = e.run_to_idle().unwrap();
        assert_eq!(done.len(), 6);
        assert!(e.is_idle());
    }
}
