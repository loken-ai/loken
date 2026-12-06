//! The backend of a node that runs the first layers of a generic transformer and hands the
//! rest to the node after it.
//!
//! The head keeps the KV cache of its own layers and sends the boundary of every forward, a
//! prefill chunk or a decode step alike, to the next segment, which answers with the logits.
//! A verify batch asks the last segment for the logits of every position; a cache shift is
//! refused, since it moves positions the later segments hold too.
//!
//! A Sinkhorn wide residual hands on a wide boundary, its mixer state with it.
//! Its cut reaches the later segments with what its band sources left for the rows kept.
//!
//! A prompt read in chunks streams them down the pipeline one behind the other.
//! The head runs a chunk and hands it on with no answer awaited, then runs the next.
//! Each segment does the same, so every node works on a chunk of its own at once.
//! Only the last chunk waits for the logits.
//!
//! Several sequences run through the pipeline at once.
//! The head assigns each its id, and every node keeps a KV cache per sequence.
//! [`PipelineHeadBackend::run_sequences`] runs 1 forward of each of several sequences.
//! It hands on every boundary before it reads the first answer.
//! So while a segment runs the step of one sequence, the segment before it runs the next one's.
//! A sequence ends on every node with [`PipelineHeadBackend::end_sequence`].
//! The serial calls of the engine run the sequence [`SERIAL`].
//!
//! A boundary crosses in the narrowest form the measured link needs.
//! A form that may change a value is kept only within the budget the quality harness gives
//! the level.
//! The pipeline serves at once with the forms that change no value.
//! The lossy forms are calibrated between requests, 1 run at a time, see
//! [`PipelineHeadBackend::calibration_step`].
//! A calibration finished in this process is kept by what it depends on, and a pipeline formed
//! again under the same key takes it without running it again.

use super::model_backend::{BoxedModelBackend, Capabilities, ModelBackend, PrefillShape};
use crate::inference::engine::llm_engine::quality::{chunk_sizes, Dump};
use crate::inference::engine::llm_engine::Fidelity;
use crate::inference::generic_transformer::routing_calibration::{self as calibration, Divergence};
use crate::inference::generic_transformer::{GenericHeteroTransformer, Refusal, Sequences};
use crate::inference::serve::pipeline_segment::{self as segment, Form, LinkSpeed};
use crate::inference::serve::pipeline_segment::{Logits, SegmentLink};
use crate::tensor::{Device, Tensor};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The sequence the serial calls of the engine run.
pub(crate) const SERIAL: u32 = 0;

/// What a run of a boundary calibration did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CalibrationStep {
    /// A run measured and kept, and more remain.
    Ran,
    /// The run gave way to a request and kept nothing.
    Yielded,
    /// The calibration ended and the head narrows as it decided.
    Done,
}

/// What a finished boundary calibration decided.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Kept {
    /// The forms a boundary may cross in, widest first.
    pub forms: Vec<Form>,
    /// The model's noise through the cut, nats.
    pub noise: f64,
    /// The divergence each lossy form measured.
    pub measured: Vec<(Form, Divergence)>,
}

/// The boundary calibrations finished in this process, by the key of what they depend on.
// MEMORY: bounded by the pipelines formed in the process.
static KEPT: std::sync::Mutex<Vec<(String, Kept)>> = std::sync::Mutex::new(Vec::new());

/// The ids the boundary calibrations of this process take.
static CALIBRATIONS: AtomicU64 = AtomicU64::new(0);

/// What the calibration kept under `key` in this process.
pub(crate) fn kept_forms(key: &str) -> Option<Kept> {
    let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

/// Keeps `value` under `key` for the life of the process, in place of what it held.
fn keep_forms(key: &str, value: Kept) {
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.retain(|(k, _)| k != key);
    kept.push((key.to_string(), value));
}

/// The key of a boundary calibration: the model, the nodes and layer ranges of its cut, and
/// the level.
pub(crate) fn calibration_key(model: &str, chain: &str, fidelity: Fidelity) -> String {
    format!("{model}|{chain}|{}", fidelity.name())
}

/// The names of `forms`, as the log reads them.
fn names(forms: &[Form]) -> String {
    let names: Vec<&str> = forms.iter().map(|f| f.name()).collect();
    names.join(", or ")
}

/// A calibration of the lossy forms, run between requests.
struct Calibration {
    id: u64,
    key: String,
    fidelity: Fidelity,
    speed: LinkSpeed,
    /// The text, as token ids.
    ids: Vec<u32>,
    /// The forms measured, in order.
    lossy: Vec<Form>,
    /// The exact run's top-20, once run.
    reference: Option<Dump>,
    /// The model's noise through the cut, once run.
    noise: Option<f64>,
    /// The divergence of each form of `lossy` run so far.
    measured: Vec<Divergence>,
    /// The time the runs kept took.
    spent: Duration,
}

pub(crate) struct PipelineHeadBackend {
    model: GenericHeteroTransformer,
    link: SegmentLink,
    /// Why the segments after this one can no longer be trusted to hold the head's sequences:
    /// the link failed, or a cut did not reach them. Nothing more is served once it is set.
    broken: Option<String>,
    /// The caches the head's layers keep for each sequence.
    sequences: Sequences,
    /// The id the next sequence opened takes.
    next_sequence: u32,
    /// The selection of adapters the segments after this head were last told to apply.
    sent_adapters: Vec<(String, f32)>,
    /// The calibration of the lossy boundary forms waiting to run, if any.
    calibration: Option<Calibration>,
}

/// 1 forward of a sequence among several.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct SequenceStep {
    pub seq: u32,
    /// The token ids, `[1, tokens]`.
    pub ids: Tensor,
    pub index_pos: usize,
    /// The logits of every token are asked for: the step is a verify.
    pub all_rows: bool,
    /// The rows of each chunk a prompt streams in.
    pub chunk_tokens: usize,
}

/// What a [`SequenceStep`] gave.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum StepAnswer {
    /// The logits of the last token, or of every token for a verify.
    Logits(Tensor),
    /// A node had no room for the sequence, for this reason.
    /// The sequence then holds nothing on any node.
    Wait(String),
    /// The step failed.
    /// The sequence is cut back on every node to the position the step started at.
    Failed(crate::tensor::Error),
}

impl PipelineHeadBackend {
    /// Make `model` the head of a pipeline: connect to the segment at `addr`, which runs layers
    /// `[cut, n)`. A model loaded whole keeps layers `[0, cut)` and gives up the rest; one
    /// loaded as the share `[0, cut)` is already the head. A model that cannot be cut, or a link
    /// that does not open, hands the model back untouched with the reason.
    pub(crate) fn connect(
        mut model: GenericHeteroTransformer,
        addr: std::net::SocketAddr,
        cut: usize,
    ) -> Result<Self, (Box<GenericHeteroTransformer>, crate::tensor::Error)> {
        let (first, held_to, n) = model.segment_range();
        let whole = first == 0 && held_to == n;
        let refused = if let Some(why) = model.segment_unsupported_reason() {
            Some(format!("this model cannot be a pipeline head: {why}"))
        } else if cut == 0 || cut >= n {
            Some(format!("pipeline head: cut {cut} must be in 1..{n}"))
        } else if !whole && (first, held_to) != (0, cut) {
            Some(format!(
                "pipeline head: holds layers [{first}, {held_to}), not [0, {cut})"
            ))
        } else {
            None
        };
        if let Some(msg) = refused {
            return Err((Box::new(model), crate::tensor::Error::msg(msg)));
        }
        let link = match SegmentLink::connect(addr) {
            Ok(link) => link,
            Err(e) => {
                let msg = format!("pipeline head: connect {addr}: {e}");
                return Err((Box::new(model), crate::tensor::Error::msg(msg)));
            }
        };
        if whole {
            if let Err(e) = model.narrow_to_layers(0, cut) {
                return Err((Box::new(model), e));
            }
            crate::inference::place::ladder::release_pools();
        }
        tracing::info!("pipeline head: layers [0, {cut}) of {n} here, the rest at {addr}");
        Ok(Self {
            model,
            link,
            broken: None,
            sequences: Sequences::default(),
            next_sequence: SERIAL + 1,
            sent_adapters: Vec::new(),
            calibration: None,
        })
    }

    fn check(&self) -> crate::tensor::Result<()> {
        match &self.broken {
            Some(why) => crate::tensor::bail!("pipeline: {why}"),
            None => Ok(()),
        }
    }

    /// Why the head cannot run several sequences, `None` when it can.
    /// A segment whose own model holds 1 sequence makes the others wait.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn sequences_unsupported_reason(&self) -> Option<&'static str> {
        self.model.sequences_unsupported_reason()
    }

    /// The id of a new sequence: one no open sequence and not [`SERIAL`] holds.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_sequence(&mut self) -> u32 {
        loop {
            let id = self.next_sequence;
            self.next_sequence = self.next_sequence.wrapping_add(1);
            if id != SERIAL && !self.sequences.holds(id) {
                return id;
            }
        }
    }

    /// Make the head's layers and the link run the sequence `seq`.
    fn select(&mut self, seq: u32) -> Result<(), Refusal> {
        self.sequences.select(&mut self.model, seq)?;
        self.link.set_sequence(seq);
        Ok(())
    }

    /// Make the head run the sequence of the serial calls.
    fn serial(&mut self) -> crate::tensor::Result<()> {
        self.select(SERIAL).map_err(|r| match r {
            Refusal::Wait(why) => crate::tensor::Error::msg(format!("pipeline head: {why}")),
            Refusal::Failed(e) => e,
        })
    }

    /// Cut the caches of the sequence the head runs, on every segment, back to `new_len`; a cut
    /// that does not reach the others ends the pipeline.
    ///
    /// A wide residual sends what its band sources left for the kept rows of a verify.
    fn cut(&mut self, new_len: usize) {
        let sent = if self.model.cuts_wide() {
            self.model
                .wide_trim(new_len)
                .and_then(|settle| self.link.cut_with(new_len, settle.as_ref()))
        } else {
            self.model.trim_kv(new_len);
            self.link.cut(new_len)
        };
        if let Err(e) = sent {
            self.broken = Some(format!(
                "a cut to {new_len} did not reach the next segment: {e}"
            ));
        }
    }

    /// Cut the caches of the sequence `seq` on every node back to `new_len`.
    /// A sequence the head holds nothing of is cut on the segments alone.
    pub(crate) fn cut_sequence(&mut self, seq: u32, new_len: usize) -> crate::tensor::Result<()> {
        self.check()?;
        if !self.sequences.holds(seq) {
            self.link.set_sequence(seq);
            if let Err(e) = self.link.cut(new_len) {
                self.broken = Some(format!("a cut of sequence {seq} did not reach: {e}"));
            }
            return self.check();
        }
        match self.select(seq) {
            Ok(()) => self.cut(new_len),
            Err(Refusal::Failed(e)) => return Err(e),
            Err(Refusal::Wait(why)) => crate::tensor::bail!("pipeline head: {why}"),
        }
        self.check()
    }

    /// Drop the caches of the sequence `seq` on every node.
    /// An end that does not reach the segments ends the pipeline.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn end_sequence(&mut self, seq: u32) -> crate::tensor::Result<()> {
        self.check()?;
        self.sequences.end(&mut self.model, seq);
        self.link.set_sequence(seq);
        if let Err(e) = self.link.end() {
            self.broken = Some(format!("the end of sequence {seq} did not reach: {e}"));
        }
        self.check()
    }

    /// The logits the last segment gives for the rows `x` from `index_pos`: every row's with
    /// `all_rows`, else the last row's.
    fn exchange(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<Tensor> {
        self.check()?;
        self.serial()?;
        let answer = self
            .post(x, index_pos, all_rows)
            .and_then(|_| self.link.receive_logits()?.ready());
        if answer.is_err() {
            // The segments hold the sequence up to the position this forward started at.
            self.cut(index_pos);
        }
        answer
    }

    /// The rows `x` from `index_pos` through the head, handed on with the answer read later.
    fn post(&mut self, x: &Tensor, index_pos: usize, all_rows: bool) -> crate::tensor::Result<()> {
        if self.model.cuts_wide() {
            let b = self.model.wide_head_forward(x, index_pos, all_rows)?;
            return self.link.post_wide_boundary(&b, all_rows);
        }
        let started = std::time::Instant::now();
        let (hidden, ple) = match all_rows {
            true => self.model.segment_head_forward_all(x, index_pos)?,
            false => self.model.segment_head_forward(x, index_pos)?,
        };
        let took = started.elapsed();
        match ple {
            Some(rest) => self
                .link
                .post_ple_boundary(&hidden, rest, index_pos, all_rows),
            None => self.link.post_boundary(&hidden, index_pos, all_rows, took),
        }
    }

    /// The rows `x` from `index_pos`, a chunk of a prompt that is not its last, through the
    /// head and handed on with no answer awaited.
    fn pass_more(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<()> {
        if self.model.cuts_wide() {
            let b = self.model.wide_head_forward(x, index_pos, false)?;
            return self.link.wide_boundary_more(&b);
        }
        let started = std::time::Instant::now();
        let (hidden, ple) = self.model.segment_head_forward(x, index_pos)?;
        let took = started.elapsed();
        match ple {
            Some(rest) => self.link.post_ple_boundary_more(&hidden, rest, index_pos),
            None => self.link.boundary_more(&hidden, index_pos, took),
        }
    }

    /// Time the link to the segments and narrow the boundaries from then on, within what
    /// `fidelity` allows.
    ///
    /// The probe is as large as the boundary of a prompt chunk in f32.
    /// The lossy forms cross once a calibration on `ids` keeps them, see [`Self::plan_forms`].
    /// `key` names what the calibration depends on, see [`calibration_key`].
    /// A pipeline with a segment that does not read narrowed boundaries keeps them as
    /// computed.
    /// A probe the link does not carry ends the pipeline.
    pub(crate) fn size_boundaries(
        &mut self,
        fidelity: Fidelity,
        ids: Option<Vec<u32>>,
        key: String,
    ) {
        if self.check().is_err() {
            return;
        }
        let bytes = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS
            * self.model.hidden_size()
            * std::mem::size_of::<f32>();
        let speed = match self.link.measure(bytes) {
            Ok(Some(speed)) => speed,
            Ok(None) => {
                tracing::info!(
                    "pipeline head: a segment reads boundaries only as computed; they cross so"
                );
                return;
            }
            Err(e) => {
                self.broken = Some(format!("the link probe did not come back: {e}"));
                return;
            }
        };
        tracing::info!(
            "pipeline head: {} cuts, {:.0} MB/s a cut, {:.2} ms latency",
            speed.cuts,
            1e-6 / speed.secs_per_byte.max(f64::MIN_POSITIVE),
            speed.latency_secs * 1e3,
        );
        self.plan_forms(fidelity, speed, ids, key, None);
    }

    /// Narrow the boundaries within `fidelity` over the link of `speed`.
    ///
    /// The forms the calibration of `key` kept in this process cross at once.
    /// Without it, the forms that change no value cross.
    /// A calibration of the lossy forms on `ids` then waits to run between requests.
    /// `noise` stands for the measure of the model's noise when given.
    /// Without a text the model reads, no lossy form crosses.
    fn plan_forms(
        &mut self,
        fidelity: Fidelity,
        speed: LinkSpeed,
        ids: Option<Vec<u32>>,
        key: String,
        noise: Option<f64>,
    ) {
        self.calibration = None;
        let (allowed, exact) = segment::allowed_forms(fidelity);
        if let Some(kept) = kept_forms(&key) {
            tracing::info!(
                "pipeline head: boundaries cross {} within {}, as calibrated before",
                names(&kept.forms),
                fidelity.name()
            );
            self.link.narrow_on(&kept.forms, exact, speed);
            return;
        }
        let (lossy, lossless): (Vec<Form>, Vec<Form>) =
            allowed.iter().partition(|f| f.lossy(exact));
        self.link.narrow_on(&lossless, exact, speed);
        // A wide or PLE boundary crosses as computed whatever the forms.
        if lossy.is_empty() || self.model.cuts_wide() || self.model.segment_ple_dim() > 0 {
            tracing::info!(
                "pipeline head: boundaries cross {} within {}",
                names(&lossless),
                fidelity.name()
            );
            return;
        }
        let vocab = self.model.vocab_size();
        let capacity = self.model.kv_capacity();
        let ids = ids
            .map(|mut ids| {
                ids.truncate(capacity);
                ids
            })
            .filter(|ids| ids.len() > 1 && ids.iter().all(|&t| (t as usize) < vocab));
        let Some(ids) = ids else {
            tracing::info!("pipeline head: no calibration text the model reads; no lossy form");
            return;
        };
        tracing::info!(
            "pipeline head: boundaries cross {} within {} until the calibration of {} ends \
             between requests",
            names(&lossless),
            fidelity.name(),
            names(&lossy)
        );
        self.calibration = Some(Calibration {
            id: CALIBRATIONS.fetch_add(1, Ordering::Relaxed),
            key,
            fidelity,
            speed,
            ids,
            lossy,
            reference: None,
            noise,
            measured: Vec::new(),
            spent: Duration::ZERO,
        });
    }

    /// The id of the boundary calibration waiting to run, if any.
    pub(crate) fn calibration_pending(&self) -> Option<u64> {
        self.calibration.as_ref().map(|c| c.id)
    }

    /// Runs the next run of the boundary calibration `id` through the cut.
    ///
    /// The runs are, in order: the exact prefill of the text, the run of the noise, then a
    /// prefill with every boundary in each lossy form.
    /// Each run starts from an empty cache on every node, and leaves the caches empty.
    /// A run gives way before its next forward once `yielded` says so, and keeps nothing.
    /// The last run sets the forms the calibration keeps.
    /// A run that fails ends the calibration, and no lossy form crosses.
    /// `None` when the head holds no calibration `id`.
    pub(crate) fn calibration_step(
        &mut self,
        id: u64,
        yielded: &dyn Fn() -> bool,
    ) -> Option<CalibrationStep> {
        if self.calibration.as_ref().map(|c| c.id) != Some(id) {
            return None;
        }
        let mut c = self.calibration.take()?;
        if self.check().is_err() {
            return None;
        }
        let started = Instant::now();
        // Once a request arrives, the step has given way, even when the request is gone by the
        // time the run's failure is read.
        let gave_way = std::cell::Cell::new(false);
        let latched = || {
            gave_way.set(gave_way.get() || yielded());
            gave_way.get()
        };
        let serving = self.link.as_computed();
        let ran = self.run_next(&mut c, &latched);
        self.link.narrow_as(serving);
        self.cut(0);
        c.spent += started.elapsed();
        match ran {
            Ok(true) => {
                self.calibration = Some(c);
                Some(CalibrationStep::Ran)
            }
            Ok(false) => {
                self.finish(c);
                Some(CalibrationStep::Done)
            }
            Err(_) if gave_way.get() => {
                self.calibration = Some(c);
                Some(CalibrationStep::Yielded)
            }
            Err(e) => {
                tracing::warn!("pipeline head: the calibration of the boundaries failed: {e}");
                Some(CalibrationStep::Done)
            }
        }
    }

    /// The next run of `c`, every boundary as computed but in the form a run measures.
    /// Whether more runs remain.
    fn run_next(
        &mut self,
        c: &mut Calibration,
        yielded: &dyn Fn() -> bool,
    ) -> crate::tensor::Result<bool> {
        self.serial()?;
        let (model, link) = (&mut self.model, &mut self.link);
        let Some(reference) = &c.reference else {
            let rows = cut_run(model, link, &c.ids, Shape::Prefill, 1, yielded)?;
            c.reference = Some(calibration::reference(&rows, &c.ids)?);
            return Ok(true);
        };
        if c.noise.is_none() {
            // A decode step per stage waits for its answer at once.
            let stages = c.speed.cuts + 1;
            let rows = cut_run(model, link, &c.ids, Shape::Decode, stages, yielded)?;
            let noise = calibration::divergence(&rows, &c.ids, reference)?.kl;
            c.noise = Some(noise);
            return Ok(true);
        }
        let Some(&form) = c.lossy.get(c.measured.len()) else {
            return Ok(false);
        };
        link.narrow_on(&[form], false, c.speed);
        let rows = cut_run(model, link, &c.ids, Shape::Prefill, 1, yielded);
        link.as_computed();
        let measured = calibration::divergence(&rows?, &c.ids, reference)?;
        c.measured.push(measured);
        Ok(c.measured.len() < c.lossy.len())
    }

    /// Narrow the boundaries as the finished calibration `c` decides, and keep the decision
    /// under its key.
    fn finish(&mut self, c: Calibration) {
        let noise = c.noise.unwrap_or(0.0);
        let forms = decide(c.fidelity, noise, &c.lossy, &c.measured);
        tracing::info!(
            "pipeline head: boundaries cross {} within {}, calibrated on {} tokens in {:.1}s",
            names(&forms),
            c.fidelity.name(),
            c.ids.len(),
            c.spent.as_secs_f64()
        );
        let exact = segment::allowed_forms(c.fidelity).1;
        self.link.narrow_on(&forms, exact, c.speed);
        let measured = c.lossy.iter().copied().zip(c.measured).collect();
        keep_forms(
            &c.key,
            Kept {
                forms,
                noise,
                measured,
            },
        );
    }

    /// The rows of `x` from `from` to `seq_len`, in chunks of `chunk_tokens`, streamed down the
    /// pipeline, the last one posted with its answer read later.
    /// `note` hears of the rows handed on.
    fn stream_rows(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        seq_len: usize,
        chunk_tokens: usize,
        from: usize,
        note: bool,
    ) -> crate::tensor::Result<()> {
        let mut off = from;
        loop {
            let n = chunk_tokens.min(seq_len - off);
            let rows = x.narrow(1, off, n)?;
            if off + n == seq_len {
                return self.post(&rows, index_pos + off, false);
            }
            self.pass_more(&rows, index_pos + off)?;
            off += n;
            if note {
                crate::request_metrics::note_prefill(off, seq_len)?;
            }
        }
    }

    /// 1 forward of each of `steps`, each over the caches of its own sequence, and what each
    /// gave, in the order of `steps`.
    ///
    /// Every step's boundaries are handed on before the first answer is read.
    /// A prompt streams its chunks as [`ModelBackend::forward_prefill_with_chunk`] does.
    /// A sequence a node has no room for ends on every node.
    /// A step that fails cuts its sequence back to where the step started.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn run_sequences(&mut self, steps: &[SequenceStep]) -> Vec<StepAnswer> {
        let mut answers: Vec<Option<StepAnswer>> = steps.iter().map(|_| None).collect();
        let mut posted = Vec::with_capacity(steps.len());
        for (i, st) in steps.iter().enumerate() {
            if let Err(e) = self.check() {
                answers[i] = Some(StepAnswer::Failed(e));
                continue;
            }
            let sent = match self.select(st.seq) {
                Ok(()) => {
                    let rows = st.ids.dim(1).unwrap_or(0);
                    let chunk = match st.all_rows {
                        true => rows,
                        false => st.chunk_tokens.max(1),
                    };
                    match st.all_rows || rows <= chunk {
                        true => self.post(&st.ids, st.index_pos, st.all_rows),
                        false => self.stream_rows(&st.ids, st.index_pos, rows, chunk, 0, false),
                    }
                    .map_err(StepAnswer::Failed)
                }
                Err(Refusal::Wait(why)) => Err(StepAnswer::Wait(why)),
                Err(Refusal::Failed(e)) => Err(StepAnswer::Failed(e)),
            };
            match sent {
                Ok(()) => posted.push(i),
                Err(a) => answers[i] = Some(a),
            }
        }
        for i in posted {
            let before = self.link.awaited();
            let answer = match self.link.receive_logits() {
                Ok(Logits::Ready(t)) => StepAnswer::Logits(t),
                Ok(Logits::Wait(why)) => StepAnswer::Wait(why),
                Err(e) => {
                    // An answer not read leaves the link out of step with the frames.
                    if self.link.awaited() == before && self.broken.is_none() {
                        self.broken = Some(format!("an answer did not come back: {e}"));
                    }
                    StepAnswer::Failed(e)
                }
            };
            answers[i] = Some(answer);
        }
        let answers: Vec<StepAnswer> = answers
            .into_iter()
            .map(|a| a.expect("every step has an answer"))
            .collect();
        for (st, a) in steps.iter().zip(&answers) {
            let undone = match a {
                StepAnswer::Logits(_) => continue,
                StepAnswer::Wait(_) => self.end_sequence(st.seq),
                StepAnswer::Failed(_) => self.cut_sequence(st.seq, st.index_pos),
            };
            if let Err(e) = undone {
                tracing::warn!("pipeline head: sequence {} not put back: {e}", st.seq);
            }
        }
        answers
    }
}

/// The forms `fidelity` allows that a boundary may cross in, widest first.
///
/// A lossy form of `lossy` is kept when its divergence of `measured` fits the budget the
/// quality harness gives the level for a model of `noise`, over the text and over each half.
/// A zero budget keeps no lossy form.
fn decide(fidelity: Fidelity, noise: f64, lossy: &[Form], measured: &[Divergence]) -> Vec<Form> {
    let (allowed, exact) = segment::allowed_forms(fidelity);
    let level = segment::boundary_quality(fidelity);
    let budget = calibration::budget_for(level, Some(noise)).filter(|b| *b > 0.0);
    tracing::info!(
        "pipeline head: noise {noise:.3e} nats through the cut, budget {} at {}",
        budget.map_or("none".to_string(), |b| format!("{b:.3e}")),
        fidelity.name()
    );
    // MEMORY: bounded by the forms of a boundary.
    let mut kept: Vec<Form> = allowed
        .iter()
        .copied()
        .filter(|f| !f.lossy(exact))
        .collect();
    for (form, d) in lossy.iter().zip(measured) {
        let fits = budget.is_some_and(|b| d.fits(b));
        tracing::info!(
            "pipeline head: boundaries in {} diverge by {:.3e} nats, {:.3e} on the worse half: \
             {}",
            form.name(),
            d.kl,
            d.worst_half,
            if fits { "kept" } else { "refused" }
        );
        if fits {
            kept.push(*form);
        }
    }
    allowed
        .iter()
        .copied()
        .filter(|f| kept.contains(f))
        .collect()
}

/// How a calibration run feeds its text through the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// In prompt chunks, with the logits of every row: the run the quality harness takes as
    /// exact.
    Prefill,
    /// The first token as a decode step, then the others in batches of a draft verify.
    /// A verified row computes as the decode step it stands for.
    /// So the run gives the logits of the tokens decoded 1 at a time.
    Decode,
}

impl Shape {
    /// The tokens of each forward of a text of `n` tokens, in order.
    fn forwards(self, n: usize) -> Vec<usize> {
        match self {
            Shape::Prefill => chunk_sizes(
                n,
                crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS,
            ),
            Shape::Decode => {
                let verify = crate::inference::engine::decode_step::VERIFY_ROWS;
                // MEMORY: bounded by the forwards of the calibration text.
                let mut sizes = vec![n.min(1)];
                sizes.extend((1..n).step_by(verify).map(|at| verify.min(n - at)));
                sizes
            }
        }
    }

    /// Whether the forward `k` of the run asks for the logits of every row.
    /// The first decode step asks for its own row, as a decode step does.
    fn all_rows(self, k: usize) -> bool {
        self == Shape::Prefill || k > 0
    }
}

/// The logits of every position of `ids` from position 0: the head's layers on `model`, the
/// later ones through `link`, every node from an empty cache.
///
/// `shape` says how the tokens go in.
/// Up to `window` forwards wait for their answer at once.
/// The run gives way before its next forward once `yielded` says so, by failing.
/// A failure reads the answers still awaited.
fn cut_run(
    model: &mut GenericHeteroTransformer,
    link: &mut SegmentLink,
    ids: &[u32],
    shape: Shape,
    window: usize,
    yielded: &dyn Fn() -> bool,
) -> crate::tensor::Result<Vec<Vec<f32>>> {
    model.trim_kv(0);
    link.cut(0)?;
    let ran = cut_rows(model, link, ids, shape, window.max(1), yielded);
    if ran.is_err() {
        while link.awaited() > 0 && link.receive_logits().is_ok() {}
    }
    ran
}

/// The body of [`cut_run`], every node from an empty cache.
fn cut_rows(
    model: &mut GenericHeteroTransformer,
    link: &mut SegmentLink,
    ids: &[u32],
    shape: Shape,
    window: usize,
    yielded: &dyn Fn() -> bool,
) -> crate::tensor::Result<Vec<Vec<f32>>> {
    // MEMORY: bounded by the logits of the calibration text, as the quality harness keeps them.
    let mut rows = Vec::with_capacity(ids.len());
    // MEMORY: bounded by `window` forwards.
    let mut posted = std::collections::VecDeque::with_capacity(window);
    let read =
        |link: &mut SegmentLink, n: usize, rows: &mut Vec<Vec<f32>>| -> crate::tensor::Result<()> {
            let logits = link.receive_logits()?.ready()?;
            rows.extend(calibration::host_rows(&logits, n)?);
            Ok(())
        };
    let mut at = 0;
    for (k, n) in shape.forwards(ids.len()).into_iter().enumerate() {
        if posted.len() >= window {
            let done = posted.pop_front().unwrap_or(0);
            read(link, done, &mut rows)?;
        }
        if yielded() {
            crate::tensor::bail!("the calibration gave way to a request");
        }
        // MEMORY: bounded by 1 forward's token ids.
        let x = Tensor::from_vec(ids[at..at + n].to_vec(), (1, n), &Device::Cpu)?;
        let all_rows = shape.all_rows(k);
        let started = Instant::now();
        let (hidden, _) = match all_rows {
            true => model.segment_head_forward_all(&x, at)?,
            false => model.segment_head_forward(&x, at)?,
        };
        link.post_boundary(&hidden, at, all_rows, started.elapsed())?;
        posted.push_back(n);
        at += n;
    }
    while let Some(done) = posted.pop_front() {
        read(link, done, &mut rows)?;
    }
    Ok(rows)
}

impl ModelBackend for PipelineHeadBackend {
    fn capabilities(&self) -> Capabilities {
        // A recurrent state is cut back only inside the verify just recorded, as on the whole
        // model.
        if self.model.is_recurrent() {
            return Capabilities {
                pld: true,
                ..Capabilities::default()
            };
        }
        Capabilities {
            trim_kv: true,
            pld: true,
            ..Capabilities::default()
        }
    }

    fn is_recurrent(&self) -> bool {
        self.model.is_recurrent()
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.model.kv_capacity())
    }

    fn unusable(&self) -> Option<String> {
        self.broken.clone()
    }

    fn calibration_step(&mut self, id: u64, yielded: &dyn Fn() -> bool) -> Option<CalibrationStep> {
        PipelineHeadBackend::calibration_step(self, id, yielded)
    }

    /// Select the adapters on this head's own layers, then tell the segments after it the
    /// selection when it is not the one they already hold: each applies it to its own layers.
    /// A selection the segments already hold crosses the link not at all.
    fn select_adapters(&mut self, wanted: &[(String, f32)]) -> crate::tensor::Result<()> {
        self.check()?;
        self.model.select_adapters(wanted)?;
        let held: Vec<(String, f32)> = wanted.to_vec();
        if held == self.sent_adapters {
            return Ok(());
        }
        self.link.adapters(wanted)?;
        self.sent_adapters = held;
        Ok(())
    }

    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.exchange(x, index_pos, false)
    }

    fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.exchange(x, index_pos, true)
    }

    fn reads_all_logits(&self) -> bool {
        true
    }

    /// The chunks stream down the pipeline one behind the other.
    /// The rows count as read once the last chunk's logits are back: a failure leaves `done`
    /// where it was, and every segment is cut back to it.
    fn forward_prefill_with_chunk(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        seq_len: usize,
        chunk_tokens: usize,
        done: &mut usize,
    ) -> crate::tensor::Result<Tensor> {
        self.check()?;
        self.serial()?;
        let from = *done;
        if from >= seq_len {
            crate::tensor::bail!("empty prefill");
        }
        crate::request_metrics::note_prefill(from, seq_len)?;
        let read = self
            .stream_rows(x, index_pos, seq_len, chunk_tokens.max(1), from, true)
            .and_then(|_| self.link.receive_logits()?.ready());
        match read {
            Ok(logits) => {
                *done = seq_len;
                crate::request_metrics::note_prefill(seq_len, seq_len)?;
                Ok(logits)
            }
            Err(e) => {
                self.cut(index_pos + from);
                Err(e)
            }
        }
    }

    fn widest_ffn(&self) -> usize {
        self.model.widest_ffn()
    }

    fn prefill_shape(&self) -> PrefillShape {
        self.model.prefill_shape()
    }

    fn trim_kv(&mut self, new_len: usize) {
        if let Err(e) = self.cut_sequence(SERIAL, new_len) {
            tracing::warn!("pipeline head: cut to {new_len}: {e}");
        }
    }

    fn reset_kv_from(&mut self, keep: usize) {
        self.trim_kv(keep);
    }

    /// The positions the caches of the serial sequence hold.
    fn kv_len(&self) -> Option<usize> {
        match self.sequences.parked(SERIAL) {
            Some(held) => held.len(),
            None if self.sequences.holds(SERIAL) || self.sequences.open() == 0 => {
                self.model.kv_len()
            }
            None => Some(0),
        }
    }

    fn placement(&self) -> Option<crate::inference::place::Placement> {
        Some(self.model.placement())
    }

    #[cfg(feature = "gpu")]
    fn cuda_device_ordinals(&self) -> std::collections::HashSet<usize> {
        self.model.cuda_device_ordinals()
    }

    fn device_layer_distribution(&self) -> Vec<(String, usize, u32, u32)> {
        self.model.device_layer_distribution()
    }

    fn expert_cost_shape(
        &self,
    ) -> Option<(
        usize,
        usize,
        crate::tensor::quantized::GgmlDType,
        crate::tensor::quantized::GgmlDType,
    )> {
        self.model.wide_expert_cost_shape()
    }

    fn placement_model_inputs(&self) -> Option<(Vec<u64>, u64, u64, u64)> {
        self.model.wide_placement_inputs()
    }

    fn placement_cut_allowed(&self) -> Vec<bool> {
        self.model.placement_cut_allowed()
    }

    fn card_residency(&self) -> Option<Vec<(usize, u64)>> {
        self.model.wide_card_residency()
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }

    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        Err(self)
    }

    fn is_vision_model(&self) -> bool {
        self.model.spliced_image_token().is_some()
    }

    fn is_qwen35_vision(&self) -> bool {
        self.model.spliced_image_token().is_some()
    }

    fn qwen35_image_token(&self) -> Option<u32> {
        self.model.spliced_image_token()
    }

    /// The tower runs here and the spliced rows stream down the pipeline in chunks, each a
    /// positioned boundary.
    /// A failure cuts every segment back to an empty cache.
    fn forward_qwen35_vision(
        &mut self,
        prompt_tokens: &[u32],
        items: &[(Tensor, (usize, usize))],
        _device: &Device,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        self.check()?;
        self.serial()?;
        let read = self.stream_spliced(prompt_tokens, items);
        if read.is_err() {
            self.cut(0);
        }
        read
    }
}

impl PipelineHeadBackend {
    /// The spliced prompt of `prompt_tokens` and `items` through the head's layers, each chunk
    /// handed on as a positioned boundary, and the last chunk's logits with the next position.
    fn stream_spliced(
        &mut self,
        prompt_tokens: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> crate::tensor::Result<(Tensor, usize)> {
        let (spliced, pos) = self.model.splice_prompt(prompt_tokens, items)?;
        if pos.is_empty() {
            crate::tensor::bail!("empty spliced prefill");
        }
        let chunk = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS;
        let mut off = 0;
        while off < pos.len() {
            let n = chunk.min(pos.len() - off);
            let rows = &pos[off..off + n];
            let hidden = spliced.narrow(1, off, n)?;
            let hidden = self
                .model
                .at_mrope_positions(rows, |m| m.segment_interior_forward(hidden, None, off))?;
            match off + n == pos.len() {
                true => self.link.post_positioned_boundary(&hidden, rows, off)?,
                false => self.link.positioned_boundary_more(&hidden, rows, off)?,
            }
            off += n;
        }
        let logits = self.link.receive_logits()?.ready()?;
        Ok((
            logits,
            crate::inference::generic_transformer::mrope_next(&pos),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::model_backend::GenericBackend;
    use super::*;
    use crate::distributed::wire::FrameHeader;
    use crate::inference::generic_transformer::tiny_model;
    use crate::inference::place::layer_executor::HeteroPlan;
    use crate::tensor::Device;

    const LAYERS: usize = 4;

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap()
    }

    fn row(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// A head over a tail on loopback serves a prompt, its chunked prefill and its decode
    /// steps as the whole model does, resumes from a cut cache, and refuses a verify batch.
    #[test]
    fn a_head_serves_as_the_whole_model_does() {
        let path = tiny_model::write("backend", LAYERS);
        let mut whole = GenericBackend(tiny_model::load(&path, LAYERS));
        let plan = HeteroPlan::calculate_with_kv(2, 1 << 20, &[], &[], 1.0, 0).shifted(2, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(&path).unwrap();
        let bytes = g.mmap.clone();
        let tail = GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap();
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            crate::inference::serve::pipeline_segment::serve_segment(tail, None, listener).unwrap();
        });

        let mut head = match PipelineHeadBackend::connect(tiny_model::load(&path, LAYERS), addr, 2)
        {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        assert!(head.capabilities().trim_kv && !head.capabilities().shift_kv);

        // A prompt prefilled in chunks of two, then decode steps.
        let prompt = ids(&[1, 4, 2, 9, 3, 5]);
        let want = row(&whole
            .forward_prefill_with_chunk(&prompt, 0, 6, 2, &mut 0)
            .unwrap());
        let got = row(&head
            .forward_prefill_with_chunk(&prompt, 0, 6, 2, &mut 0)
            .unwrap());
        assert_eq!(got, want, "prefill");
        for (i, t) in [8u32, 2, 7].into_iter().enumerate() {
            let want = row(&whole.forward(&ids(&[t]), 6 + i).unwrap());
            let got = row(&head.forward(&ids(&[t]), 6 + i).unwrap());
            assert_eq!(got, want, "decode step {i}");
        }
        assert_eq!(head.kv_len(), whole.kv_len());
        // A verify batch: the logits of every token of the batch, as the whole model gives them,
        // then the cache cut back over its rejected tail.
        let batch = ids(&[5, 1, 8]);
        let want = row(&whole.forward_all(&batch, 9).unwrap());
        let got = row(&head.forward_all(&batch, 9).unwrap());
        assert_eq!(got, want, "verify batch");
        whole.trim_kv(10);
        head.trim_kv(10);
        let want = row(&whole.forward(&ids(&[3]), 10).unwrap());
        let got = row(&head.forward(&ids(&[3]), 10).unwrap());
        assert_eq!(got, want, "after the rejected tail");
        // The cache cut back to the prompt's first four tokens, then resumed.
        whole.trim_kv(4);
        head.trim_kv(4);
        assert_eq!(head.kv_len(), Some(4));
        let want = row(&whole.forward(&ids(&[6, 10]), 4).unwrap());
        let got = row(&head.forward(&ids(&[6, 10]), 4).unwrap());
        assert_eq!(got, want, "resumed after a cut");
        assert!(head.broken.is_none());
        drop(head);
        server.join().unwrap();
        tiny_model::remove(&path);
    }

    /// What a segment runs before each boundary.
    type Pace = Box<dyn FnMut(&FrameHeader) -> crate::tensor::Result<()> + Send>;

    /// The position bits of a boundary's `layer_id`.
    fn position_of(h: &FrameHeader) -> usize {
        (h.layer_id & ((1 << 30) - 1)) as usize
    }

    /// The layers `[from, to)` of the model at `path`, read alone.
    fn share_of(path: &std::path::Path, from: usize, to: usize) -> GenericHeteroTransformer {
        let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
            .shifted(from, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
        let bytes = g.mmap.clone();
        GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap()
    }

    /// A segment's model once the head hung up, and the sequences it still held open.
    type Served = (GenericHeteroTransformer, usize);

    /// A segment of the layers `[from, to)` serving on a loopback port, relaying to `next` and
    /// running `pace` before each boundary. Its thread gives the model back once the head
    /// hangs up.
    fn stage(
        path: &std::path::Path,
        from: usize,
        to: usize,
        next: Option<std::net::SocketAddr>,
        mut pace: Pace,
    ) -> (std::net::SocketAddr, std::thread::JoinHandle<Served>) {
        let mut model = share_of(path, from, to);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            let open = crate::inference::serve::pipeline_segment::serve_paced(
                &mut model, next, listener, &mut pace,
            )
            .unwrap();
            (model, open)
        });
        (addr, thread)
    }

    /// A head over the segments `[1, 3)` and `[3, 4)`, the first paced by `interior` and the
    /// second by `tail`, and the threads of the segments, the tail's last.
    fn chain(
        path: &std::path::Path,
        interior: Pace,
        tail: Pace,
    ) -> (PipelineHeadBackend, Vec<std::thread::JoinHandle<Served>>) {
        let (tail_addr, tail_thread) = stage(path, 3, LAYERS, None, tail);
        let (addr, interior_thread) = stage(path, 1, 3, Some(tail_addr), interior);
        let head = match PipelineHeadBackend::connect(share_of(path, 0, 1), addr, 1) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        (head, vec![interior_thread, tail_thread])
    }

    fn unpaced() -> Pace {
        Box::new(|_| Ok(()))
    }

    /// A pace that sleeps `d` before each boundary.
    fn sleeping(d: std::time::Duration) -> Pace {
        Box::new(move |_| {
            std::thread::sleep(d);
            Ok(())
        })
    }

    /// The KV rows `model` holds for the sequence `tokens`.
    fn kv_rows(
        model: &mut GenericHeteroTransformer,
        tokens: &[u32],
    ) -> crate::inference::engine::model_backend::KvRows {
        model.snapshot_kv(tokens.to_vec(), tokens.len()).unwrap();
        let (index, held) = model.best_kv_snapshot(tokens).unwrap();
        assert_eq!(held, tokens.len());
        model.export_kv_rows(index, 0, held).unwrap()
    }

    /// The prompt's chunks one at a time, each waiting for the logits of the whole chain.
    fn sequential(head: &mut PipelineHeadBackend, prompt: &[u32], chunk: usize) -> Vec<f32> {
        let mut last = Vec::new();
        for (i, rows) in prompt.chunks(chunk).enumerate() {
            last = row(&head.forward(&ids(rows), i * chunk).unwrap());
        }
        last
    }

    /// The head, the chain's segments and their KV after a streamed prefill equal those after
    /// the same chunks read one at a time, and the decode steps after it agree bit for bit.
    #[test]
    fn a_streamed_prefill_gives_the_logits_and_kv_of_the_sequential_one() {
        let path = tiny_model::write("stream-kv", LAYERS);
        let prompt = [1u32, 4, 2, 9, 3, 5, 8];
        let (mut seq, seq_threads) = chain(&path, unpaced(), unpaced());
        let (mut streamed, streamed_threads) = chain(&path, unpaced(), unpaced());
        let want = sequential(&mut seq, &prompt, 2);
        let got = row(&streamed
            .forward_prefill_with_chunk(&ids(&prompt), 0, prompt.len(), 2, &mut 0)
            .unwrap());
        assert_eq!(got, want, "the prompt's logits");
        let mut tokens = prompt.to_vec();
        for t in [6u32, 10] {
            let pos = tokens.len();
            let want = row(&seq.forward(&ids(&[t]), pos).unwrap());
            let got = row(&streamed.forward(&ids(&[t]), pos).unwrap());
            assert_eq!(got, want, "decode at {pos}");
            tokens.push(t);
        }
        assert_eq!(streamed.kv_len(), Some(tokens.len()));
        assert!(
            kv_rows(&mut streamed.model, &tokens) == kv_rows(&mut seq.model, &tokens),
            "the head's KV"
        );
        drop(seq);
        drop(streamed);
        for (i, (s, p)) in seq_threads.into_iter().zip(streamed_threads).enumerate() {
            let (mut s, mut p) = (s.join().unwrap().0, p.join().unwrap().0);
            assert!(
                kv_rows(&mut p, &tokens) == kv_rows(&mut s, &tokens),
                "the KV of segment {}",
                i + 1
            );
        }
        tiny_model::remove(&path);
    }

    /// With every segment paced, a streamed prefill reaches its logits sooner than the same
    /// chunks read one at a time: its chunks wait for the paces of the segments at once.
    ///
    /// The 2 runs are measured in the test, under the same load, with the pace as the unit.
    /// The chunks read unpaced first give the time the work takes beside the paces.
    /// The pace makes the paces the overlap saves twice that time at least.
    /// The streamed run must save half of them: the margin is the unpaced time.
    #[test]
    fn a_streamed_prefill_reaches_its_logits_sooner() {
        let path = tiny_model::write("stream-time", LAYERS);
        let prompt = [1u32, 4, 2, 9, 3, 5, 8, 6, 10, 7, 2, 3];
        let chunk = 2;
        let chunks = prompt.len().div_ceil(chunk) as u32;
        let paced_segments = 2;
        // The paces a chunk read one at a time waits for that a streamed prefill overlaps.
        let overlapped = (chunks - 1) * (paced_segments - 1);
        let (mut bare, bare_threads) = chain(&path, unpaced(), unpaced());
        let t = std::time::Instant::now();
        sequential(&mut bare, &prompt, chunk);
        let unpaced_time = t.elapsed();
        drop(bare);
        for t in bare_threads {
            t.join().unwrap();
        }
        let pace = (unpaced_time * 2 / overlapped).max(std::time::Duration::from_millis(20));
        let (mut seq, seq_threads) = chain(&path, sleeping(pace), sleeping(pace));
        let (mut streamed, streamed_threads) = chain(&path, sleeping(pace), sleeping(pace));
        let t = std::time::Instant::now();
        let want = sequential(&mut seq, &prompt, chunk);
        let seq_time = t.elapsed();
        let t = std::time::Instant::now();
        let got = row(&streamed
            .forward_prefill_with_chunk(&ids(&prompt), 0, prompt.len(), chunk, &mut 0)
            .unwrap());
        let streamed_time = t.elapsed();
        assert_eq!(got, want, "the prompt's logits");
        let waited = pace * chunks * paced_segments;
        assert!(seq_time >= waited, "{seq_time:?} for {waited:?} of paces");
        let saved = pace * overlapped;
        assert!(
            streamed_time + saved / 2 < seq_time,
            "streamed {streamed_time:?}, one chunk at a time {seq_time:?}, pace {pace:?}, \
             overlap {saved:?}, unpaced {unpaced_time:?}"
        );
        drop(seq);
        drop(streamed);
        for t in seq_threads.into_iter().chain(streamed_threads) {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// A segment that fails a chunk in the middle of a streamed prompt fails the prefill with
    /// its reason. Every node is cut back to where the prompt started, and the same prompt read
    /// again gives the logits of the whole model reading the same chunks.
    #[test]
    fn a_chunk_failing_mid_prefill_fails_the_request_and_keeps_the_pipeline() {
        let path = tiny_model::write("stream-fail", LAYERS);
        let prompt = [1u32, 4, 2, 9, 3, 5, 8];
        let mut whole = GenericBackend(tiny_model::load(&path, LAYERS));
        let mut want = Vec::new();
        for (i, rows) in prompt.chunks(2).enumerate() {
            want = row(&whole.forward(&ids(rows), i * 2).unwrap());
        }
        let mut failed = false;
        let fail_once: Pace = Box::new(move |h| {
            if position_of(h) == 2 && !failed {
                failed = true;
                crate::tensor::bail!("injected failure");
            }
            Ok(())
        });
        let (mut head, threads) = chain(&path, fail_once, unpaced());
        let err = head
            .forward_prefill_with_chunk(&ids(&prompt), 0, prompt.len(), 2, &mut 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("injected failure"), "{err}");
        assert!(head.unusable().is_none(), "the pipeline still serves");
        assert_eq!(head.kv_len(), Some(0));
        let mut done = 0;
        let got = row(&head
            .forward_prefill_with_chunk(&ids(&prompt), 0, prompt.len(), 2, &mut done)
            .unwrap());
        assert_eq!(done, prompt.len());
        assert_eq!(got, want, "the prompt read again");
        let want = row(&whole.forward(&ids(&[6]), prompt.len()).unwrap());
        let got = row(&head.forward(&ids(&[6]), prompt.len()).unwrap());
        assert_eq!(got, want, "the decode step after it");
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// A segment that hangs up in the middle of a streamed prompt fails the prefill and leaves
    /// the head unusable, with the reason.
    #[test]
    fn a_segment_lost_mid_prefill_leaves_the_head_unusable() {
        let path = tiny_model::write("stream-lost", LAYERS);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let tail = std::thread::spawn(move || {
            // Take the first chunk, then hang up.
            let (stream, _) = listener.accept().unwrap();
            let mut reader = std::io::BufReader::new(stream);
            crate::distributed::wire::read_frame(&mut reader).unwrap();
        });
        let mut head = match PipelineHeadBackend::connect(share_of(&path, 0, 2), addr, 2) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let prompt = [1u32, 4, 2, 9, 3, 5, 8];
        assert!(head
            .forward_prefill_with_chunk(&ids(&prompt), 0, prompt.len(), 2, &mut 0)
            .is_err());
        tail.join().unwrap();
        let why = head.unusable().expect("the lost segment is named");
        assert!(why.contains("did not reach the next segment"), "{why}");
        tiny_model::remove(&path);
    }

    /// A tail that goes away leaves the head unusable, with the reason, so the model can be
    /// loaded again where the nodes still are.
    #[test]
    fn a_head_whose_tail_is_gone_says_it_is_unusable() {
        let path = tiny_model::write("gone", LAYERS);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let tail = std::thread::spawn(move || {
            // Accept the head, then hang up on it.
            drop(listener.accept().unwrap());
        });
        let mut head = match PipelineHeadBackend::connect(tiny_model::load(&path, LAYERS), addr, 2)
        {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        tail.join().unwrap();
        assert!(head.unusable().is_none());
        assert!(head.forward(&ids(&[1, 4]), 0).is_err());
        let why = head.unusable().expect("the lost tail is named");
        assert!(why.contains("did not reach the next segment"), "{why}");
        assert!(
            head.forward(&ids(&[1]), 0).is_err(),
            "nothing more is served"
        );
        tiny_model::remove(&path);
    }

    /// A model loaded as the share `[0, cut)` is the head as it stands; a share that is not
    /// the one the cut names is refused.
    #[test]
    fn a_share_is_a_head_only_for_its_own_cut() {
        let path = tiny_model::write("head-share", LAYERS);
        let share = |from: usize, to: usize| {
            let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
                .shifted(from, LAYERS);
            let g = crate::tensor::quantized::gguf_file::open_mapped(&path).unwrap();
            let bytes = g.mmap.clone();
            GenericHeteroTransformer::from_gguf(
                g.content,
                &bytes[..],
                &std::collections::HashMap::new(),
                &plan,
            )
            .unwrap()
        };
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let tail = share(2, 4);
        let server = std::thread::spawn(move || {
            crate::inference::serve::pipeline_segment::serve_segment(tail, None, listener).unwrap();
        });
        let Err((_, e)) = PipelineHeadBackend::connect(share(0, 2), addr, 3) else {
            panic!("a share of two layers was made the head of a cut at three");
        };
        assert!(e.to_string().contains("holds layers [0, 2)"), "{e}");
        let Err((_, e)) = PipelineHeadBackend::connect(share(1, 3), addr, 3) else {
            panic!("a share that does not start the stack was made the head");
        };
        assert!(e.to_string().contains("holds layers [1, 3)"), "{e}");
        let mut head = match PipelineHeadBackend::connect(share(0, 2), addr, 2) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let mut whole = GenericBackend(tiny_model::load(&path, LAYERS));
        let want = row(&whole.forward(&ids(&[1, 4, 2]), 0).unwrap());
        let got = row(&head.forward(&ids(&[1, 4, 2]), 0).unwrap());
        assert_eq!(got, want);
        drop(head);
        server.join().unwrap();
        tiny_model::remove(&path);
    }

    /// A model that is cut at its end, or at its start, stays whole and says why.
    #[test]
    fn a_cut_outside_the_stack_is_refused_and_the_model_comes_back() {
        let path = tiny_model::write("refuse", LAYERS);
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], 9));
        for cut in [0, LAYERS] {
            let Err((model, e)) =
                PipelineHeadBackend::connect(tiny_model::load(&path, LAYERS), addr, cut)
            else {
                panic!("a cut at {cut} was accepted");
            };
            assert!(e.to_string().contains("must be in"), "{e}");
            assert_eq!(model.segment_layers(), LAYERS);
        }
        tiny_model::remove(&path);
    }

    /// The logits a step gave, or the reason it gave none.
    fn logits(a: StepAnswer) -> Vec<f32> {
        match a {
            StepAnswer::Logits(t) => row(&t),
            StepAnswer::Wait(why) => panic!("the sequence waits: {why}"),
            StepAnswer::Failed(e) => panic!("the step failed: {e}"),
        }
    }

    /// A step of `seq` over `tokens` from `pos`, prompts streamed in chunks of 2.
    fn step(seq: u32, tokens: &[u32], pos: usize) -> SequenceStep {
        SequenceStep {
            seq,
            ids: ids(tokens),
            index_pos: pos,
            all_rows: false,
            chunk_tokens: 2,
        }
    }

    /// A sequence served through the pipeline beside the whole model serving it alone.
    struct Alone {
        seq: u32,
        whole: GenericBackend,
        tokens: Vec<u32>,
    }

    impl Alone {
        /// The whole model's logits for `tokens` after the ones fed, prompts in chunks of 2.
        fn feed(&mut self, tokens: &[u32]) -> Vec<f32> {
            let pos = self.tokens.len();
            let mut want = Vec::new();
            for (i, rows) in tokens.chunks(2).enumerate() {
                want = row(&self.whole.forward(&ids(rows), pos + i * 2).unwrap());
            }
            self.tokens.extend_from_slice(tokens);
            want
        }
    }

    /// `n` sequences prefilled together and decoded together, each step of every sequence in
    /// 1 call, give bit for bit the logits of each sequence served alone by the whole model.
    fn assert_sequences_give_the_logits_served_alone(n: usize) {
        let path = tiny_model::write(&format!("multiseq{n}"), LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        assert!(head.sequences_unsupported_reason().is_none());
        let prompts: [&[u32]; 3] = [&[1, 4, 2, 9, 3], &[7, 7, 1], &[5, 3, 8, 2, 6, 10, 4]];
        let mut alone: Vec<Alone> = (0..n)
            .map(|_| Alone {
                seq: head.open_sequence(),
                whole: GenericBackend(tiny_model::load(&path, LAYERS)),
                tokens: Vec::new(),
            })
            .collect();
        let steps: Vec<SequenceStep> = alone
            .iter()
            .zip(prompts)
            .map(|(a, p)| step(a.seq, p, 0))
            .collect();
        for ((a, p), got) in alone
            .iter_mut()
            .zip(prompts)
            .zip(head.run_sequences(&steps))
        {
            assert_eq!(logits(got), a.feed(p), "prompt of sequence {}", a.seq);
        }
        for round in 0..4u32 {
            let steps: Vec<SequenceStep> = alone
                .iter()
                .enumerate()
                .map(|(j, a)| step(a.seq, &[(round * 3 + j as u32) % 11], a.tokens.len()))
                .collect();
            let fed: Vec<u32> = steps.iter().map(|s| row_ids(&s.ids)[0]).collect();
            for ((a, t), got) in alone.iter_mut().zip(fed).zip(head.run_sequences(&steps)) {
                assert_eq!(logits(got), a.feed(&[t]), "round {round} of {}", a.seq);
            }
        }
        assert_eq!(head.sequences.open(), n);
        drop(head);
        for t in threads {
            assert_eq!(t.join().unwrap().1, n, "every stage holds every sequence");
        }
        tiny_model::remove(&path);
    }

    fn row_ids(t: &Tensor) -> Vec<u32> {
        t.flatten_all().unwrap().to_vec1::<u32>().unwrap()
    }

    #[test]
    fn two_sequences_at_once_give_the_logits_of_each_served_alone() {
        assert_sequences_give_the_logits_served_alone(2);
    }

    #[test]
    fn three_sequences_at_once_give_the_logits_of_each_served_alone() {
        assert_sequences_give_the_logits_served_alone(3);
    }

    /// Ending one sequence drops its caches on every node, the others go on as served alone,
    /// and a sequence opened after it starts from nothing.
    #[test]
    fn an_ended_sequence_frees_its_kv_on_every_stage_and_the_others_run_on() {
        let path = tiny_model::write("multiseq-end", LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        let mut alone: Vec<Alone> = (0..3)
            .map(|_| Alone {
                seq: head.open_sequence(),
                whole: GenericBackend(tiny_model::load(&path, LAYERS)),
                tokens: Vec::new(),
            })
            .collect();
        let prompts: [&[u32]; 3] = [&[1, 4, 2], &[9, 3, 5, 8], &[6, 2]];
        let steps: Vec<SequenceStep> = alone
            .iter()
            .zip(prompts)
            .map(|(a, p)| step(a.seq, p, 0))
            .collect();
        for ((a, p), got) in alone
            .iter_mut()
            .zip(prompts)
            .zip(head.run_sequences(&steps))
        {
            assert_eq!(logits(got), a.feed(p));
        }
        // The middle sequence ends, mid-answer.
        let ended = alone.remove(1);
        head.end_sequence(ended.seq).unwrap();
        assert!(!head.sequences.holds(ended.seq));
        assert_eq!(head.sequences.open(), 2);
        // A new sequence takes its place, from position 0.
        alone.push(Alone {
            seq: head.open_sequence(),
            whole: GenericBackend(tiny_model::load(&path, LAYERS)),
            tokens: Vec::new(),
        });
        for round in 0..3u32 {
            let steps: Vec<SequenceStep> = alone
                .iter()
                .map(|a| match a.tokens.is_empty() {
                    true => step(a.seq, &[3, 1, 4], 0),
                    false => step(a.seq, &[round + 2], a.tokens.len()),
                })
                .collect();
            let fed: Vec<Vec<u32>> = steps.iter().map(|s| row_ids(&s.ids)).collect();
            for ((a, t), got) in alone.iter_mut().zip(fed).zip(head.run_sequences(&steps)) {
                assert_eq!(logits(got), a.feed(&t), "round {round} of {}", a.seq);
            }
        }
        // The rest end too: nothing is left open anywhere.
        for a in &alone[..2] {
            head.end_sequence(a.seq).unwrap();
        }
        assert_eq!(head.sequences.open(), 1);
        drop(head);
        for t in threads {
            assert_eq!(
                t.join().unwrap().1,
                1,
                "only the last sequence is still open"
            );
        }
        tiny_model::remove(&path);
    }

    /// A verify of one sequence, run in the same call as a decode step of another, and the cut
    /// of its rejected rows, leave the other sequence's caches as they were: both go on as
    /// served alone.
    #[test]
    fn a_verify_of_one_sequence_does_not_touch_another() {
        let path = tiny_model::write("multiseq-verify", LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        let mut a = Alone {
            seq: head.open_sequence(),
            whole: GenericBackend(tiny_model::load(&path, LAYERS)),
            tokens: Vec::new(),
        };
        let mut b = Alone {
            seq: head.open_sequence(),
            whole: GenericBackend(tiny_model::load(&path, LAYERS)),
            tokens: Vec::new(),
        };
        let got = head.run_sequences(&[step(a.seq, &[1, 4, 2, 9], 0), step(b.seq, &[8, 6, 3], 0)]);
        let mut got = got.into_iter();
        assert_eq!(logits(got.next().unwrap()), a.feed(&[1, 4, 2, 9]));
        assert_eq!(logits(got.next().unwrap()), b.feed(&[8, 6, 3]));
        // The verify of 3 drafted rows of `a`, beside a decode step of `b`.
        let draft = [5u32, 1, 8];
        let pos = a.tokens.len();
        let verify = SequenceStep {
            all_rows: true,
            ..step(a.seq, &draft, pos)
        };
        let got = head.run_sequences(&[verify, step(b.seq, &[2], b.tokens.len())]);
        let mut got = got.into_iter();
        let want = row(&a.whole.forward_all(&ids(&draft), pos).unwrap());
        assert_eq!(logits(got.next().unwrap()), want, "the verify's logits");
        assert_eq!(
            logits(got.next().unwrap()),
            b.feed(&[2]),
            "the step beside it"
        );
        // 1 drafted row is kept: `a` is cut back over the 2 others on every node.
        head.cut_sequence(a.seq, pos + 1).unwrap();
        a.whole.trim_kv(pos + 1);
        a.tokens.push(draft[0]);
        for round in 0..3u32 {
            let steps = [
                step(a.seq, &[round + 3], a.tokens.len()),
                step(b.seq, &[round + 7], b.tokens.len()),
            ];
            let mut got = head.run_sequences(&steps).into_iter();
            assert_eq!(
                logits(got.next().unwrap()),
                a.feed(&[round + 3]),
                "a, round {round}"
            );
            assert_eq!(
                logits(got.next().unwrap()),
                b.feed(&[round + 7]),
                "b, round {round}"
            );
        }
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// When a boundary of each sequence ran on a stage, and on which stage.
    type Spans =
        std::sync::Arc<std::sync::Mutex<Vec<(usize, u32, std::time::Instant, std::time::Instant)>>>;

    /// A pace that sleeps `d` before each boundary and notes, in `spans`, when stage `stage`
    /// ran the boundary of which sequence.
    fn noted(stage: usize, d: std::time::Duration, spans: &Spans) -> Pace {
        let spans = std::sync::Arc::clone(spans);
        Box::new(move |h| {
            let start = std::time::Instant::now();
            std::thread::sleep(d);
            spans
                .lock()
                .unwrap()
                .push((stage, h.sequence, start, std::time::Instant::now()));
            Ok(())
        })
    }

    /// With every stage paced, 2 sequences served together finish sooner than one after the
    /// other: the first stage runs a step of the second sequence while the last stage runs the
    /// first sequence's.
    ///
    /// The time saved is read from the paces the stages record, not from the totals of 2 runs.
    /// An unpaced run first gives the time a step takes beside the paces, under the same load.
    /// The pace is twice that time at least, so a step's own work cannot hide the overlap.
    /// In every round the 2 paces overlap, and over the rounds they overlap by half the paces
    /// at least.
    #[test]
    fn two_sequences_together_finish_sooner_than_one_after_the_other() {
        let path = tiny_model::write("multiseq-time", LAYERS);
        let decodes = 3u32;
        let prompts: [&[u32]; 2] = [&[1, 4], &[9, 3]];
        let rounds = decodes + 1;

        // One sequence after the other, unpaced: the logits to serve and the time of a step.
        let (mut apart, apart_threads) = chain(&path, unpaced(), unpaced());
        let t = std::time::Instant::now();
        let mut want = Vec::new();
        for p in prompts {
            let seq = apart.open_sequence();
            let mut got = vec![logits(apart.run_sequences(&[step(seq, p, 0)]).remove(0))];
            for i in 0..decodes {
                let s = step(seq, &[i + 5], p.len() + i as usize);
                got.push(logits(apart.run_sequences(&[s]).remove(0)));
            }
            want.push(got);
        }
        let unpaced_time = t.elapsed();
        drop(apart);
        for t in apart_threads {
            t.join().unwrap();
        }
        let steps = prompts.len() as u32 * rounds;
        let pace = (unpaced_time * 2 / steps).max(std::time::Duration::from_millis(20));

        let spans: Spans = Default::default();
        let (mut together, together_threads) =
            chain(&path, noted(1, pace, &spans), noted(2, pace, &spans));
        let seqs = [together.open_sequence(), together.open_sequence()];
        let mut got = vec![Vec::new(), Vec::new()];
        let first: Vec<SequenceStep> = seqs
            .iter()
            .zip(prompts)
            .map(|(&s, p)| step(s, p, 0))
            .collect();
        for (g, a) in got.iter_mut().zip(together.run_sequences(&first)) {
            g.push(logits(a));
        }
        for i in 0..decodes {
            let steps: Vec<SequenceStep> = seqs
                .iter()
                .zip(prompts)
                .map(|(&s, p)| step(s, &[i + 5], p.len() + i as usize))
                .collect();
            for (g, a) in got.iter_mut().zip(together.run_sequences(&steps)) {
                g.push(logits(a));
            }
        }
        assert_eq!(got, want, "the logits served together and apart");
        // In every round the first stage paces the second sequence while the last stage paces
        // the first one's step.
        let spans = spans.lock().unwrap().clone();
        let of = |stage: usize, seq: u32| -> Vec<_> {
            spans
                .iter()
                .filter(|s| s.0 == stage && s.1 == seq)
                .map(|s| (s.2, s.3))
                .collect()
        };
        let (second_on_first, first_on_last) = (of(1, seqs[1]), of(2, seqs[0]));
        assert_eq!(second_on_first.len(), rounds as usize);
        assert_eq!(first_on_last.len(), rounds as usize);
        let mut saved = std::time::Duration::ZERO;
        for (round, (b, a)) in second_on_first.iter().zip(&first_on_last).enumerate() {
            let overlap = a.1.min(b.1).saturating_duration_since(a.0.max(b.0));
            assert!(
                !overlap.is_zero(),
                "round {round}: the stages did not overlap"
            );
            saved += overlap;
        }
        assert!(
            saved >= pace * rounds / 2,
            "the paces overlapped {saved:?} over {rounds} rounds of {pace:?}, \
             unpaced run {unpaced_time:?}"
        );
        drop(together);
        for t in together_threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// Token ids of the toy for a calibration, every id of its vocabulary among them.
    fn calibration_ids() -> Vec<u32> {
        let vocab = tiny_model::VOCAB as u32;
        (0..48u32).map(|i| (i * 7 + 3) % vocab).collect()
    }

    /// The larger of the divergences of `d` over the text and over each half.
    fn held(d: Divergence) -> f64 {
        d.kl.max(d.worst_half)
    }

    /// Every run of the calibration `head` holds, none giving way, until it ends.
    fn finish(head: &mut PipelineHeadBackend) {
        let id = head.calibration_pending().expect("a calibration waits");
        loop {
            match head.calibration_step(id, &|| false) {
                Some(CalibrationStep::Ran) => {}
                Some(CalibrationStep::Done) => break,
                other => panic!("the calibration stopped: {other:?}"),
            }
        }
        assert_eq!(head.calibration_pending(), None);
    }

    /// The forms `head` sends after the calibration `key` within `fidelity`, the model's
    /// noise taken as `noise` when given.
    fn calibrated(
        head: &mut PipelineHeadBackend,
        speed: LinkSpeed,
        fidelity: Fidelity,
        noise: Option<f64>,
        key: &str,
    ) -> Vec<Form> {
        head.plan_forms(fidelity, speed, Some(calibration_ids()), key.into(), noise);
        if head.calibration_pending().is_some() {
            finish(head);
        }
        let (forms, _) = head.link.narrowed_forms().expect("every segment narrows");
        forms.to_vec()
    }

    /// At `fast`, the 8-bit form crosses only when its divergence through the cut fits the
    /// budget of the noise given.
    /// At `balanced`, the 16-bit form crosses only when it fits, and the 8-bit form never.
    /// The runs leave every node's cache empty.
    #[test]
    fn a_lossy_form_crosses_only_within_the_harness_budget() {
        let path = tiny_model::write("calibrate-forms", LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        let speed = head
            .link
            .measure(1 << 12)
            .unwrap()
            .expect("every segment narrows");
        let (fast, balanced) = (Fidelity::Fast, Fidelity::Balanced);
        calibrated(&mut head, speed, fast, Some(0.0), "budget measure");
        let measured = kept_forms("budget measure").unwrap().measured;
        let (half, int8) = (measured[0], measured[1]);
        assert_eq!((half.0, int8.0), (Form::Half, Form::Int8));
        let (half, int8) = (half.1, int8.1);
        assert!(half.kl > 0.0 && int8.kl > 0.0, "{half:?} {int8:?}");
        let short = int8.kl / calibration::FAST_NOISE_MULTIPLE / 2.0;
        let forms = calibrated(&mut head, speed, fast, Some(short), "budget fast short");
        assert!(!forms.contains(&Form::Int8), "{forms:?}");
        let forms = calibrated(&mut head, speed, fast, Some(held(int8)), "budget fast held");
        assert!(forms.contains(&Form::Int8), "{forms:?}");
        let short = half.kl / 2.0;
        let forms = calibrated(
            &mut head,
            speed,
            balanced,
            Some(short),
            "budget balanced short",
        );
        assert_eq!(forms, [Form::AsComputed]);
        let forms = calibrated(
            &mut head,
            speed,
            balanced,
            Some(held(half)),
            "budget balanced",
        );
        assert_eq!(forms, [Form::AsComputed, Form::Half]);
        let forms = calibrated(
            &mut head,
            speed,
            Fidelity::Reference,
            None,
            "budget reference",
        );
        assert_eq!(forms, [Form::AsComputed, Form::Half]);
        // Every node's cache is empty: the prompt reads as on the whole model.
        assert_eq!(head.kv_len(), Some(0));
        let mut whole = GenericBackend(tiny_model::load(&path, LAYERS));
        let prompt = ids(&[1, 4, 2, 9, 3, 5]);
        let want = row(&whole.forward(&prompt, 0).unwrap());
        assert_eq!(row(&head.forward(&prompt, 0).unwrap()), want);
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// The toy's noise through the cut, measured on the host, gives `fast` a budget below what
    /// 8 bits change in its answers, and the pipeline then sends no boundary in 8 bits.
    /// Until the calibration ends, the boundaries cross as computed.
    #[test]
    fn fast_refuses_eight_bits_above_the_noise_it_measures() {
        let path = tiny_model::write("calibrate-noise", LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        let key = "eight bits over the noise";
        head.size_boundaries(Fidelity::Fast, Some(calibration_ids()), key.into());
        let (forms, _) = head.link.narrowed_forms().expect("every segment narrows");
        assert_eq!(forms, [Form::AsComputed]);
        finish(&mut head);
        let kept = kept_forms(key).unwrap();
        let level = crate::inference::engine::llm_engine::QualityLevel::Fast;
        let budget = calibration::budget_for(level, Some(kept.noise)).unwrap();
        let (_, int8) = kept
            .measured
            .iter()
            .find(|(f, _)| *f == Form::Int8)
            .unwrap();
        assert!(int8.kl > budget, "noise {}, 8 bits {int8:?}", kept.noise);
        assert!(!kept.forms.contains(&Form::Int8), "{:?}", kept.forms);
        let (forms, _) = head.link.narrowed_forms().unwrap();
        assert_eq!(forms, kept.forms);
        assert!(head.unusable().is_none());
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// A pace that counts the boundaries a stage runs in `count`.
    fn counting(count: &std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Pace {
        let count = std::sync::Arc::clone(count);
        Box::new(move |_| {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })
    }

    /// A pipeline formed again under the key of a finished calibration takes its forms at once
    /// and runs no boundary.
    /// A pipeline formed under another key calibrates.
    #[test]
    fn a_second_formation_with_the_same_key_does_not_calibrate_again() {
        let path = tiny_model::write("calibrate-again", LAYERS);
        let key = "formed again";
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        head.size_boundaries(Fidelity::Balanced, Some(calibration_ids()), key.into());
        finish(&mut head);
        let (first, _) = head.link.narrowed_forms().unwrap();
        let first = first.to_vec();
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        let ran = std::sync::Arc::default();
        let (mut again, threads) = chain(&path, unpaced(), counting(&ran));
        again.size_boundaries(Fidelity::Balanced, Some(calibration_ids()), key.into());
        assert_eq!(again.calibration_pending(), None);
        let (forms, _) = again.link.narrowed_forms().unwrap();
        assert_eq!(forms, first);
        assert_eq!(ran.load(std::sync::atomic::Ordering::Relaxed), 0);
        let other = "formed under another key";
        again.size_boundaries(Fidelity::Balanced, Some(calibration_ids()), other.into());
        assert!(again.calibration_pending().is_some());
        drop(again);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// The run of the noise gives the logits of the tokens decoded 1 at a time, in 1 forward
    /// and then 1 forward a verify batch.
    #[test]
    fn the_noise_run_gives_the_tokens_decoded_one_at_a_time() {
        let path = tiny_model::write("calibrate-decode", LAYERS);
        let (mut head, threads) = chain(&path, unpaced(), unpaced());
        let text = calibration_ids();
        head.serial().unwrap();
        let shaped = cut_run(
            &mut head.model,
            &mut head.link,
            &text,
            Shape::Decode,
            3,
            &|| false,
        )
        .unwrap();
        head.trim_kv(0);
        let decoded: Vec<Vec<f32>> = text
            .iter()
            .enumerate()
            .map(|(pos, &t)| row(&head.forward(&ids(&[t]), pos).unwrap()))
            .collect();
        assert_eq!(shaped, decoded);
        let verify = crate::inference::engine::decode_step::VERIFY_ROWS;
        let forwards = Shape::Decode.forwards(text.len());
        assert_eq!(forwards.len(), 1 + (text.len() - 1).div_ceil(verify));
        assert_eq!(forwards.iter().sum::<usize>(), text.len());
        drop(head);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }
}
