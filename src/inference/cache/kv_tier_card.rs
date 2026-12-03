//! The card side of the host tier: a layer's card cache read as page slots.
//!
//! Until a sequence passes the positions the card cache holds, the cache works as it always does.
//! The step that would pass them engages the tier.
//! The rows the cache holds go to host memory, and slot `i` of the cache keeps page `i`.
//!
//! An engaged step attends in pieces and merges their softmax by running maxima and sums.
//! The pieces are the runs of slots that hold pages, then the step's own rows under the causal
//! mask.
//! A decode step that selects pages attends the pages on the card once its selection is fetched.
//! Every other step attends every page: the pages missing from the card are fetched a card's
//! slots at a time.
//! The step's rows then go to host memory, and to the slot of their page when it is on the card.
//!
//! Keys carry their rotation, so the attention reads the pages in any order.
//! The arithmetic runs on the cache's device through tensor operations, the scores in F32.

use super::kv_host_tier::TierPlan;
use super::kv_host_tier::{select, CardSlots, Fetch, HostPages, PageShape, Pick, Selection};
use crate::inference::serve::spec_kv_cache::SpecKvCache;
use crate::tensor::{DType, Device, Result, Tensor};

/// The running softmax of a block of query rows over the keys read so far.
///
/// `max` and `sum` are `[1, n_kv, rows, 1]`, `acc` is `[1, n_kv, rows, head_dim]`, all F32.
struct Running {
    max: Tensor,
    sum: Tensor,
    acc: Tensor,
}

impl Running {
    /// Joins the softmax of one piece of keys.
    fn join(self, other: Running) -> Result<Running> {
        let max = self.max.maximum(&other.max)?;
        let a = self.max.broadcast_sub(&max)?.exp()?;
        let b = other.max.broadcast_sub(&max)?.exp()?;
        Ok(Running {
            sum: self
                .sum
                .broadcast_mul(&a)?
                .broadcast_add(&other.sum.broadcast_mul(&b)?)?,
            acc: self
                .acc
                .broadcast_mul(&a)?
                .broadcast_add(&other.acc.broadcast_mul(&b)?)?,
            max,
        })
    }

    /// The attention output of the rows, `[1, n_kv, rows, head_dim]` F32.
    fn output(&self) -> Result<Tensor> {
        self.acc.broadcast_div(&self.sum)
    }
}

/// The softmax of the query rows `qg` (`[1, n_kv, rows, head_dim]`) over keys `k` and values
/// `v` (`[1, n_kv, keys, head_dim]`), all in the cache dtype.
/// `mask` (`[rows, keys]` F32) adds minus infinity where a row does not read a key.
fn piece(
    qg: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    mask: Option<&Tensor>,
) -> Result<Running> {
    let kt = k.transpose(2, 3)?;
    let scores = match qg.matmul(&kt) {
        Ok(s) => s,
        Err(_) => qg.matmul(&kt.contiguous()?)?,
    };
    let scores = scores.to_dtype(DType::F32)?.affine(scale, 0.0)?;
    let scores = match mask {
        Some(m) => scores.broadcast_add(m)?,
        None => scores,
    };
    let max = scores.max_keepdim(3)?;
    let p = scores.broadcast_sub(&max)?.exp()?;
    let sum = p.sum_keepdim(3)?;
    let p = p.to_dtype(v.dtype())?;
    let acc = match p.matmul(v) {
        Ok(a) => a,
        Err(_) => p.matmul(&v.contiguous()?)?,
    };
    Ok(Running {
        max,
        sum,
        acc: acc.to_dtype(DType::F32)?,
    })
}

/// The host tier of one attending layer and the slots of its card cache.
#[derive(Debug)]
pub struct CardTier {
    plan: TierPlan,
    shape: PageShape,
    /// Query heads, a multiple of the key and value heads.
    n_head: usize,
    host: HostPages,
    slots: CardSlots,
    engaged: bool,
    /// The positions the load reaches, reserved in host memory once the tier engages.
    reach: usize,
    /// This layer says in the log when a sequence engages the tier.
    announce: bool,
}

impl CardTier {
    pub fn new(plan: TierPlan, shape: PageShape, n_head: usize, reach: usize) -> Self {
        assert!(
            shape.n_kv > 0 && n_head.is_multiple_of(shape.n_kv),
            "query heads share key heads"
        );
        Self {
            plan,
            shape,
            n_head,
            host: HostPages::new(shape),
            slots: CardSlots::new(plan.slots),
            engaged: false,
            reach,
            announce: false,
        }
    }

    /// This layer logs each sequence that engages the tier.
    pub fn announce(&mut self) {
        self.announce = true;
    }

    /// Positions the card cache holds: a page per slot.
    pub fn positions(&self) -> usize {
        self.plan.slots * self.shape.page
    }

    pub fn engaged(&self) -> bool {
        self.engaged
    }

    /// Positions in host memory: the whole sequence once engaged.
    pub fn len(&self) -> usize {
        self.host.len()
    }

    pub fn is_empty(&self) -> bool {
        self.host.is_empty()
    }

    /// The pages on the card, ascending.
    pub fn resident(&self) -> Vec<usize> {
        self.slots.resident()
    }

    /// Whether a step of `rows` rows at `pos` attends through the tier.
    pub fn takes(&self, pos: usize, rows: usize) -> bool {
        self.engaged || pos + rows > self.positions()
    }

    /// Forgets the sequence: the card cache starts again empty.
    pub fn reset(&mut self, cache: &mut SpecKvCache) {
        self.disengage();
        cache.reset();
    }

    fn disengage(&mut self) {
        self.engaged = false;
        self.host = HostPages::new(self.shape);
        self.slots.clear();
    }

    /// Moves the rows `cache` holds to host memory and reads its buffers as slots from now on.
    pub fn engage(&mut self, cache: &mut SpecKvCache) -> Result<()> {
        self.disengage();
        let held = cache.current_seq_len();
        self.host.reserve(self.reach);
        if let Some((k, v)) = cache.current_kv() {
            let (kh, vh) = (host_rows(&k)?, host_rows(&v)?);
            self.host.append(&kh, &vh);
        }
        for p in 0..self.host.pages().min(self.plan.slots) {
            self.slots.hold(p, p);
        }
        self.engaged = true;
        cache.stand_at(held);
        if self.announce {
            tracing::info!(
                "kv host tier: position {held} passes the {} the cards hold; pages come from host \
                 memory ({} slots of {} positions, {} copies a step, {})",
                self.positions(),
                self.plan.slots,
                self.shape.page,
                self.plan.fetch_per_step,
                match self.plan.selection {
                    Selection::Every => "every page attended".to_string(),
                    Selection::Top(t) => format!("{t} pages selected besides the first and newest"),
                }
            );
        }
        Ok(())
    }

    /// Cuts the sequence back to `len` positions.
    ///
    /// A sequence the card cache holds again leaves the tier: its rows are written back where
    /// the cache keeps them.
    pub fn trim(&mut self, cache: &mut SpecKvCache, len: usize) -> Result<()> {
        if !self.engaged {
            cache.trim_to(len);
            return Ok(());
        }
        self.host.truncate(len);
        if len > self.positions() {
            self.slots.drop_from(len.div_ceil(self.shape.page));
            cache.stand_at(len);
            return Ok(());
        }
        let (kb, vb) = buffers(cache)?;
        for p in 0..self.host.pages() {
            if self.slots.slot_of(p) != Some(p) {
                self.put(&kb, &vb, Fetch { page: p, slot: p })?;
            }
        }
        cache.stand_at(len);
        self.disengage();
        Ok(())
    }

    /// The attention of the step's rows over the sequence, and the rows written.
    ///
    /// `q` is `[1, n_head, rows, head_dim]`, `k` and `v` are `[1, n_kv, rows, head_dim]`, all
    /// rotated, the rows starting at the position after the last one held.
    /// Returns `[1, n_head, rows, head_dim]` in the dtype of `q`.
    pub fn attend(
        &mut self,
        cache: &mut SpecKvCache,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        if !self.engaged {
            crate::tensor::bail!("kv host tier: a step attends before the tier engaged");
        }
        let (kb, vb) = buffers(cache)?;
        let dt = kb.dtype();
        let (_, nh, rows, hd) = q.dims4()?;
        let nkv = self.shape.n_kv;
        let group = nh / nkv;
        if nh != self.n_head || hd != self.shape.head_dim || k.dim(1)? != nkv {
            crate::tensor::bail!("kv host tier: the step's heads are not the layer's");
        }
        // Rows ordered position first, then the query heads of one key head.
        let qg = q
            .to_dtype(dt)?
            .contiguous()?
            .reshape((1, nkv, group, rows, hd))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((1, nkv, rows * group, hd))?;
        let blocks = self.row_blocks(rows, group, dt);
        let mut runs: Vec<Option<Running>> = (0..blocks.len()).map(|_| None).collect();
        let attend_spans = |spans: &[(usize, usize)], runs: &mut Vec<Option<Running>>| {
            for &(start, len) in spans {
                let ks = kb.narrow(2, start, len)?;
                let vs = vb.narrow(2, start, len)?;
                for (b, &(from, to)) in blocks.iter().enumerate() {
                    let qb = qg.narrow(2, from * group, (to - from) * group)?;
                    let part = piece(&qb, &ks, &vs, scale, None)?;
                    runs[b] = Some(match runs[b].take() {
                        Some(r) => r.join(part)?,
                        None => part,
                    });
                }
            }
            Ok::<(), crate::tensor::Error>(())
        };
        let n = self.host.pages();
        match (rows, self.plan.selection) {
            (1, Selection::Top(top)) if n > 0 => {
                // MEMORY: bounded by 1 query row of the decode step.
                let qh = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let pick = select(&self.host, &qh, nh, Selection::Top(top));
                for f in self.slots.admit(&pick, self.plan.fetch_per_step) {
                    self.put(&kb, &vb, f)?;
                }
                let resident = self.slots.resident();
                attend_spans(&self.spans(&resident), &mut runs)?;
            }
            _ if n > 0 => {
                // The pages on the card first, then the others a card's slots at a time.
                let resident = self.slots.resident();
                attend_spans(&self.spans(&resident), &mut runs)?;
                let missing: Vec<usize> = (0..n).filter(|p| !resident.contains(p)).collect();
                for round in missing.chunks(self.plan.slots) {
                    let pick = Pick {
                        kept: Vec::new(),
                        ranked: round.to_vec(),
                    };
                    for f in self.slots.admit(&pick, round.len()) {
                        self.put(&kb, &vb, f)?;
                    }
                    attend_spans(&self.spans(round), &mut runs)?;
                }
            }
            _ => {}
        }
        // The step's own rows: row `t` reads the rows up to its own.
        let (kc, vc) = (k.to_dtype(dt)?, v.to_dtype(dt)?);
        let mut outs = Vec::with_capacity(blocks.len());
        for (b, &(from, to)) in blocks.iter().enumerate() {
            let qb = qg.narrow(2, from * group, (to - from) * group)?;
            let mask = causal_mask(from, to, group, &q.device())?;
            let part = piece(
                &qb,
                &kc.narrow(2, 0, to)?,
                &vc.narrow(2, 0, to)?,
                scale,
                Some(&mask),
            )?;
            let run = match runs[b].take() {
                Some(r) => r.join(part)?,
                None => part,
            };
            outs.push(run.output()?);
        }
        // MEMORY: bounded by the step's rows: the output is the size of the query it answers.
        let y = Tensor::cat(&outs.iter().collect::<Vec<_>>(), 2)?
            .reshape((1, nkv, rows, group, hd))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((1, nh, rows, hd))?
            .to_dtype(q.dtype())?;
        self.write(&kb, &vb, k, v)?;
        cache.stand_at(self.host.len());
        Ok(y)
    }

    /// The step's query positions cut in blocks: the F32 scores of a block over the card's
    /// slots take no more room than the keys and values of those slots.
    fn row_blocks(&self, rows: usize, group: usize, dt: DType) -> Vec<(usize, usize)> {
        let kv_bytes = 2 * self.shape.head_dim * dt.size_in_bytes();
        let per_block = (kv_bytes / DType::F32.size_in_bytes() / group).max(1);
        (0..rows)
            .step_by(per_block)
            .map(|from| (from, (from + per_block).min(rows)))
            .collect()
    }

    /// The runs of the card buffer that hold `pages`, as `(start, positions)`.
    /// Slots next to each other join when the first holds a whole page.
    fn spans(&self, pages: &[usize]) -> Vec<(usize, usize)> {
        let page = self.shape.page;
        let mut held: Vec<(usize, usize)> = pages
            .iter()
            .filter_map(|&p| Some((self.slots.slot_of(p)?, self.host.span(p).len())))
            .filter(|(_, len)| *len > 0)
            .collect();
        held.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(held.len());
        for (slot, len) in held {
            match spans.last_mut() {
                Some((start, run)) if *start + *run == slot * page => *run += len,
                _ => spans.push((slot * page, len)),
            }
        }
        spans
    }

    /// Copies a page from host memory to its slot.
    fn put(&self, kb: &Tensor, vb: &Tensor, f: Fetch) -> Result<()> {
        let rows = self.host.span(f.page).len();
        let (nkv, hd) = (self.shape.n_kv, self.shape.head_dim);
        let card = |rows_of: &[f32]| -> Result<Tensor> {
            Tensor::from_slice(rows_of, (1, rows, nkv, hd), &Device::Cpu)?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(kb.dtype())?
                .to_device(&kb.device())
        };
        let at = f.slot * self.shape.page;
        kb.slice_set(&card(self.host.page_keys(f.page))?, 2, at)?;
        vb.slice_set(&card(self.host.page_values(f.page))?, 2, at)
    }

    /// Writes the step's rows to host memory, and to the slots of their pages on the card.
    fn write(&mut self, kb: &Tensor, vb: &Tensor, k: &Tensor, v: &Tensor) -> Result<()> {
        let pos = self.host.len();
        let rows = k.dim(2)?;
        self.host.append(&host_rows(k)?, &host_rows(v)?);
        let page = self.shape.page;
        for p in pos / page..(pos + rows).div_ceil(page) {
            let Some(slot) = self.slots.slot_of(p) else {
                continue;
            };
            let from = pos.max(p * page);
            let to = (pos + rows).min((p + 1) * page);
            let at = slot * page + from - p * page;
            let dt = kb.dtype();
            kb.slice_set(&k.narrow(2, from - pos, to - from)?.to_dtype(dt)?, 2, at)?;
            vb.slice_set(&v.narrow(2, from - pos, to - from)?.to_dtype(dt)?, 2, at)?;
        }
        Ok(())
    }
}

/// The card cache's K and V buffers.
fn buffers(cache: &SpecKvCache) -> Result<(Tensor, Tensor)> {
    match (cache.k_buffer(), cache.v_buffer()) {
        (Some(k), Some(v)) if k.dims().len() == 4 => Ok((k, v)),
        _ => crate::tensor::bail!("kv host tier: the card cache has no head-major buffers"),
    }
}

/// Rows `[1, n_kv, rows, head_dim]` as host F32 rows `[rows, n_kv, head_dim]`.
fn host_rows(t: &Tensor) -> Result<Vec<f32>> {
    // MEMORY: bounded by the step's rows: the keys or values it appends.
    t.squeeze(0)?
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// The causal mask of the step's positions `[from, to)` over its rows `[0, to)`, a row for
/// each query head of a key head: `[(to - from) * group, to]`.
fn causal_mask(from: usize, to: usize, group: usize, device: &Device) -> Result<Tensor> {
    let mut m = Vec::with_capacity((to - from) * group * to);
    for t in from..to {
        for _ in 0..group {
            m.extend((0..to).map(|j| if j <= t { 0f32 } else { f32::NEG_INFINITY }));
        }
    }
    Tensor::from_slice(&m, ((to - from) * group, to), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::cache::kv_host_tier::KEPT_PAGES;
    use crate::inference::cache::paged_attention::{host_attn_rows, HostAttnShape};

    const NKV: usize = 2;
    const NH: usize = 4;
    const HD: usize = 8;
    const PAGE: usize = 4;
    const SLOTS: usize = 3;

    struct Lcg(u64);

    impl Lcg {
        fn fill(&mut self, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        }
    }

    fn shape() -> HostAttnShape<'static> {
        HostAttnShape {
            n_head: NH,
            n_kv_head: NKV,
            head_dim: HD,
            scale: 1.0 / (HD as f32).sqrt(),
            window: None,
            sinks: None,
        }
    }

    fn tier(selection: Selection) -> CardTier {
        let plan = TierPlan {
            slots: SLOTS,
            fetch_per_step: SLOTS,
            selection,
        };
        let shape = PageShape {
            n_kv: NKV,
            head_dim: HD,
            page: PAGE,
        };
        CardTier::new(plan, shape, NH, 1 << 10)
    }

    /// Token-major rows `[n, heads, HD]` as head-major `[1, heads, n, HD]`.
    fn head_major(rows: &[f32], n: usize, heads: usize) -> Tensor {
        Tensor::from_slice(rows, (1, n, heads, HD), &Device::Cpu)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
    }

    /// A sequence of `len` positions: queries, keys and values, token-major.
    struct Seq {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }

    fn seq(seed: u64, len: usize) -> Seq {
        let mut rng = Lcg(seed);
        Seq {
            q: rng.fill(len * NH * HD),
            k: rng.fill(len * NKV * HD),
            v: rng.fill(len * NKV * HD),
        }
    }

    /// The causal attention of positions `[from, to)` over keys `[0, to)`, `[rows, NH, HD]`.
    fn full(s: &Seq, keys: &[f32], values: &[f32], from: usize, to: usize) -> Vec<f32> {
        let q = &s.q[from * NH * HD..to * NH * HD];
        let ends: Vec<usize> = (from + 1..=to).collect();
        host_attn_rows(q, keys, values, &ends, &shape())
    }

    /// The step of positions `[from, to)` through the cache or the tier, `[rows, NH, HD]`.
    fn step(
        t: &mut CardTier,
        cache: &mut SpecKvCache,
        s: &Seq,
        from: usize,
        to: usize,
    ) -> Vec<f32> {
        let n = to - from;
        let q = head_major(&s.q[from * NH * HD..to * NH * HD], n, NH);
        let k = head_major(&s.k[from * NKV * HD..to * NKV * HD], n, NKV);
        let v = head_major(&s.v[from * NKV * HD..to * NKV * HD], n, NKV);
        if from == 0 {
            t.reset(cache);
        }
        let y = if t.takes(from, n) {
            if !t.engaged() {
                if cache.k_buffer().is_none() {
                    cache
                        .preallocate(NKV, HD, DType::F32, &Device::Cpu)
                        .unwrap();
                }
                t.engage(cache).unwrap();
            }
            t.attend(cache, &q, &k, &v, shape().scale).unwrap()
        } else {
            // The cache's own path: append, then the causal attention over what it holds.
            let (kf, vf) = cache.append(&k, &v).unwrap();
            let keys = host_rows(&kf).unwrap();
            let values = host_rows(&vf).unwrap();
            let y = full(s, &keys, &values, from, to);
            return y;
        };
        y.transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    fn close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "{what} [{i}]: {a} vs {b}"
            );
        }
    }

    fn cache() -> SpecKvCache {
        SpecKvCache::new(SLOTS * PAGE)
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn every_page_attended_equals_the_full_attention_past_the_card() {
        let s = seq(3, 40);
        let mut t = tier(Selection::Every);
        let mut c = cache();
        // A prompt in chunks that cross the card's positions, then decode steps.
        let cuts = [0, 5, 10, 17, 23, 24, 25, 29, 30, 31, 33, 40];
        for w in cuts.windows(2) {
            let got = step(&mut t, &mut c, &s, w[0], w[1]);
            let want = full(
                &s,
                &s.k[..w[1] * NKV * HD],
                &s.v[..w[1] * NKV * HD],
                w[0],
                w[1],
            );
            close(&got, &want, &format!("rows {}..{}", w[0], w[1]));
            assert_eq!(c.position(), w[1]);
        }
        assert!(t.engaged());
        assert_eq!(t.len(), 40);
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_prompt_longer_than_the_card_engages_at_once() {
        let s = seq(5, 20);
        let mut t = tier(Selection::Every);
        let mut c = cache();
        let got = step(&mut t, &mut c, &s, 0, 20);
        let want = full(&s, &s.k[..20 * NKV * HD], &s.v[..20 * NKV * HD], 0, 20);
        close(&got, &want, "one chunk");
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_selecting_decode_attends_the_pages_it_holds() {
        let s = seq(7, 36);
        let mut t = tier(Selection::Top(SLOTS - KEPT_PAGES));
        let mut c = cache();
        let _ = step(&mut t, &mut c, &s, 0, 30);
        for pos in 30..36 {
            let got = step(&mut t, &mut c, &s, pos, pos + 1);
            // The keys read: the pages on the card, then the step's own row.
            let row = NKV * HD;
            let resident = t.resident();
            assert!(resident.contains(&0), "the first page stays");
            assert!(resident.contains(&(pos / PAGE)) || pos.is_multiple_of(PAGE));
            let mut k = Vec::new();
            let mut v = Vec::new();
            for p in resident {
                let span = p * PAGE..((p + 1) * PAGE).min(pos);
                k.extend_from_slice(&s.k[span.start * row..span.end * row]);
                v.extend_from_slice(&s.v[span.start * row..span.end * row]);
            }
            k.extend_from_slice(&s.k[pos * row..(pos + 1) * row]);
            v.extend_from_slice(&s.v[pos * row..(pos + 1) * row]);
            let q = &s.q[pos * NH * HD..(pos + 1) * NH * HD];
            let want = host_attn_rows(q, &k, &v, &[k.len() / row], &shape());
            close(&got, &want, &format!("decode at {pos}"));
        }
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_cut_back_under_the_card_writes_the_rows_where_the_cache_keeps_them() {
        let s = seq(11, 40);
        let mut t = tier(Selection::Every);
        let mut c = cache();
        let _ = step(&mut t, &mut c, &s, 0, 30);
        let _ = step(&mut t, &mut c, &s, 30, 31);
        // A cut that stays past the card keeps the tier.
        t.trim(&mut c, 26).unwrap();
        assert!(t.engaged());
        assert_eq!(c.position(), 26);
        let got = step(&mut t, &mut c, &s, 26, 27);
        let want = full(&s, &s.k[..27 * NKV * HD], &s.v[..27 * NKV * HD], 26, 27);
        close(&got, &want, "after a cut past the card");
        // A cut under the card leaves it, and the cache holds the rows in order.
        t.trim(&mut c, 9).unwrap();
        assert!(!t.engaged());
        assert_eq!(c.current_seq_len(), 9);
        let (k, _) = c.current_kv().unwrap();
        close(
            &host_rows(&k).unwrap(),
            &s.k[..9 * NKV * HD],
            "rows back in place",
        );
        for w in [9usize, 12, 13, 20].windows(2) {
            let got = step(&mut t, &mut c, &s, w[0], w[1]);
            let want = full(
                &s,
                &s.k[..w[1] * NKV * HD],
                &s.v[..w[1] * NKV * HD],
                w[0],
                w[1],
            );
            close(
                &got,
                &want,
                &format!("rows {}..{} after leaving", w[0], w[1]),
            );
        }
        assert!(t.engaged());
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn query_blocks_bound_the_scores_by_the_slots_they_read() {
        let t = tier(Selection::Every);
        // 2 values of 8 channels in F32 per position: 16 F32 scores a position, 8 rows of 2 heads.
        assert_eq!(
            t.row_blocks(20, 2, DType::F32),
            vec![(0, 8), (8, 16), (16, 20)]
        );
        assert_eq!(
            t.row_blocks(3, 64, DType::F16),
            vec![(0, 1), (1, 2), (2, 3)]
        );
    }
}
