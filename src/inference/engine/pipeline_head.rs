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

use super::model_backend::{BoxedModelBackend, Capabilities, ModelBackend, PrefillShape};
use crate::inference::generic_transformer::GenericHeteroTransformer;
use crate::inference::serve::pipeline_segment::SegmentLink;
use crate::tensor::Tensor;

pub(crate) struct PipelineHeadBackend {
    model: GenericHeteroTransformer,
    link: SegmentLink,
    /// Why the segments after this one can no longer be trusted to hold the head's sequence:
    /// the link failed, or a cut did not reach them. Nothing more is served once it is set.
    broken: Option<String>,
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
        })
    }

    fn check(&self) -> crate::tensor::Result<()> {
        match &self.broken {
            Some(why) => crate::tensor::bail!("pipeline: {why}"),
            None => Ok(()),
        }
    }

    /// Cut the caches of every segment back to `new_len`; a cut that does not reach the
    /// others ends the pipeline.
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

    /// The logits the last segment gives for the rows `x` from `index_pos`: every row's with
    /// `all_rows`, else the last row's.
    fn exchange(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<Tensor> {
        self.check()?;
        let answer = self.pass(x, index_pos, all_rows);
        if answer.is_err() {
            // The segments hold the sequence up to the position this forward started at.
            self.cut(index_pos);
        }
        answer
    }

    /// The rows `x` from `index_pos` through the head, handed on, and the logits that come back.
    fn pass(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<Tensor> {
        if self.model.cuts_wide() {
            let b = self.model.wide_head_forward(x, index_pos, all_rows)?;
            return self.link.wide_boundary(&b, all_rows);
        }
        let hidden = match all_rows {
            true => self.model.segment_head_forward_all(x, index_pos)?,
            false => self.model.segment_head_forward(x, index_pos)?,
        };
        match all_rows {
            true => self.link.boundary_all(&hidden, index_pos),
            false => self.link.boundary(&hidden, index_pos),
        }
    }

    /// The rows `x` from `index_pos`, a chunk of a prompt that is not its last, through the
    /// head and handed on with no answer awaited.
    fn pass_more(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<()> {
        if self.model.cuts_wide() {
            let b = self.model.wide_head_forward(x, index_pos, false)?;
            return self.link.wide_boundary_more(&b);
        }
        let hidden = self.model.segment_head_forward(x, index_pos)?;
        self.link.boundary_more(&hidden, index_pos)
    }

    /// The rows of `x` from `from` to `seq_len`, in chunks of `chunk_tokens`, streamed down the
    /// pipeline, and the logits of the last row.
    fn stream_prefill(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        seq_len: usize,
        chunk_tokens: usize,
        from: usize,
    ) -> crate::tensor::Result<Tensor> {
        let mut off = from;
        loop {
            let n = chunk_tokens.min(seq_len - off);
            let rows = x.narrow(1, off, n)?;
            if off + n == seq_len {
                return self.pass(&rows, index_pos + off, false);
            }
            self.pass_more(&rows, index_pos + off)?;
            off += n;
            crate::request_metrics::note_prefill(off, seq_len)?;
        }
    }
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

    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.exchange(x, index_pos, false)
    }

    fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.exchange(x, index_pos, true)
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
        let from = *done;
        if from >= seq_len {
            crate::tensor::bail!("empty prefill");
        }
        crate::request_metrics::note_prefill(from, seq_len)?;
        match self.stream_prefill(x, index_pos, seq_len, chunk_tokens.max(1), from) {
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
        self.cut(new_len);
    }

    fn reset_kv_from(&mut self, keep: usize) {
        self.cut(keep);
    }

    fn kv_len(&self) -> Option<usize> {
        self.model.kv_len()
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

    fn card_residency(&self) -> Option<Vec<(usize, u64)>> {
        self.model.wide_card_residency()
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }

    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        Err(self)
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

    /// A segment of the layers `[from, to)` serving on a loopback port, relaying to `next` and
    /// running `pace` before each boundary. Its thread gives the model back once the head
    /// hangs up.
    fn stage(
        path: &std::path::Path,
        from: usize,
        to: usize,
        next: Option<std::net::SocketAddr>,
        mut pace: Pace,
    ) -> (
        std::net::SocketAddr,
        std::thread::JoinHandle<GenericHeteroTransformer>,
    ) {
        let mut model = share_of(path, from, to);
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            crate::inference::serve::pipeline_segment::serve_paced(
                &mut model, next, listener, &mut pace,
            )
            .unwrap();
            model
        });
        (addr, thread)
    }

    /// A head over the segments `[1, 3)` and `[3, 4)`, the first paced by `interior` and the
    /// second by `tail`, and the threads of the segments, the tail's last.
    fn chain(
        path: &std::path::Path,
        interior: Pace,
        tail: Pace,
    ) -> (
        PipelineHeadBackend,
        Vec<std::thread::JoinHandle<GenericHeteroTransformer>>,
    ) {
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
            let (mut s, mut p) = (s.join().unwrap(), p.join().unwrap());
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
}
