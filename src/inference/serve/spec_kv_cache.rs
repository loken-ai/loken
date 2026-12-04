//! Pre-allocated KV Cache
//!
//! A pre-allocated KV cache with O(1) append using slice_set.
//! Supports trim_to for KV cache management.

#[cfg(feature = "gpu")]
use crate::tensor::cuda_ext::CudaSlice;
use crate::tensor::{DType, Device, Result, Tensor};

/// A pre-allocated, trimmable KV cache.
///
/// Stores K and V tensors with shape [batch, n_kv_heads, seq_len, head_dim].
/// Pre-allocates for max_seq_len and uses in-place writes (slice_set) for O(1) append.
/// Trimming via `trim_to()` just updates the sequence length counter (O(1)).
#[derive(Debug)]
/// A sequence's K and V copied out of a `SpecKvCache`: a real copy, so the live
/// buffers can move on.
pub struct SpecKvSnapshot {
    k: Tensor,
    v: Tensor,
    len: usize,
    /// The device the rows were made for, when they wait on the host: a restore
    /// moves them there a tile at a time. `None` when the rows already sit on a device.
    rows_for: Option<Device>,
}

impl SpecKvSnapshot {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The element dtype of the stored K/V, so a disk manifest can record it and a cold
    /// import rebuild tensors the cache will accept.
    pub fn dtype(&self) -> DType {
        self.k.dtype()
    }
    /// Device memory the stored K and V occupy.
    pub fn device_bytes(&self) -> u64 {
        let per = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        per(&self.k) + per(&self.v)
    }
    /// The stored K and V, `[1, n_kv, len, head_dim]`, for re-appending into a cache.
    pub fn kv(&self) -> (&Tensor, &Tensor) {
        (&self.k, &self.v)
    }
    /// A snapshot holding already-built device tensors `[1, n_kv, len, head_dim]`, as a
    /// quantised cache hands back when dequantised.
    pub fn from_kv_tensors(k: Tensor, v: Tensor, len: usize) -> Self {
        Self {
            k,
            v,
            len,
            rows_for: None,
        }
    }

    /// Tokens `[from, to)` as host f32 rows, token-major `[n, n_kv, head_dim]`, K then V.
    ///
    /// Each head's rows are a contiguous range of the buffer, read to the host where they lie.
    /// The card takes no copy of them.
    pub fn host_rows(&self, from: usize, to: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = to - from;
        // MEMORY: budget `room_on_host` or `host_room_for`: the callers admit the host copy of
        // the rows before they read them.
        let on_host = |t: Tensor| -> Result<Vec<f32>> {
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let rows = |t: &Tensor| -> Result<Vec<f32>> {
            if t.dims().len() != 4 {
                return on_host(t.narrow(1, from, n)?);
            }
            let (n_kv, hd) = (t.dims()[1], t.dims()[3]);
            let mut out = vec![0f32; n * n_kv * hd];
            for h in 0..n_kv {
                let head = on_host(t.narrow(1, h, 1)?.narrow(2, from, n)?)?;
                for (i, row) in head.chunks_exact(hd).enumerate() {
                    let at = (i * n_kv + h) * hd;
                    out[at..at + hd].copy_from_slice(row);
                }
            }
            Ok(out)
        };
        Ok((rows(&self.k)?, rows(&self.v)?))
    }

    /// A snapshot whose rows wait on the host, shaped and typed like `like`'s buffers, made
    /// for the device `like` sits on.
    pub fn from_host_rows(
        like: &Tensor,
        k: &[f32],
        v: &[f32],
        n: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let build = |rows: &[f32]| -> Result<Tensor> {
            let t = Tensor::from_slice(rows, (1, n, n_kv, head_dim), &Device::Cpu)?;
            let t = if like.dims().len() == 4 {
                t.permute((0, 2, 1, 3))?.contiguous()?
            } else {
                t.reshape((1, n, n_kv * head_dim))?
            };
            t.to_dtype(like.dtype())
        };
        Ok(Self {
            k: build(k)?,
            v: build(v)?,
            len: n,
            rows_for: Some(like.device().clone()),
        })
    }
}

/// Takes the card buffers made while it lives from the pool of kept data of their card.
#[cfg(feature = "gpu")]
fn keeping() -> crate::tensor::cuda::Keeping {
    crate::tensor::cuda::Keeping::on()
}

/// Without cards, buffers have no pool to come from.
#[cfg(not(feature = "gpu"))]
struct Keeping;

#[cfg(not(feature = "gpu"))]
fn keeping() -> Keeping {
    Keeping
}

#[cfg(test)]
thread_local! {
    /// The bytes a cache growing on a card finds there, for a test standing for a card short of
    /// room: a growth whose buffers take more fails as out of memory.
    /// `None` leaves the card to answer.
    pub(crate) static CARD_GROWTH_ROOM: std::cell::RefCell<Option<Box<dyn Fn() -> u64>>> =
        const { std::cell::RefCell::new(None) };
}

pub struct SpecKvCache {
    k: Option<Tensor>,      // Pre-allocated [1, n_kv_heads, max_seq_len, head_dim]
    v: Option<Tensor>,      // Pre-allocated [1, n_kv_heads, max_seq_len, head_dim]
    current_seq_len: usize, // Number of valid entries
    max_seq_len: usize,     // Current allocation size
    dim: usize,             // Concatenation axis (2 for 4D, 1 for 3D)
    /// Bounded sliding-window KV (gemma4 SWA layers): when Some(w), the cache
    /// retains only the last `w` keys/values - it slides (keeps last `w`) before
    /// any append that would exceed the buffer, instead of growing. The buffer is
    /// sized `w + max_prefill_chunk` so a whole prefill chunk's queries still see
    /// their full window (`w >= chunk`). None = unbounded (default; all non-SWA
    /// layers and non-gemma models -> append is bit-identical to before).
    window: Option<usize>,
    /// Positions a slide moved out ahead of the first row held.
    /// The position after the last row is `dropped + current_seq_len`.
    dropped: usize,
    /// The buffers were made whole by [`Self::preallocate`] and stay when the sequence restarts.
    resident: bool,
    /// The buffers stay when the sequence restarts: rows past the restart wait in them.
    held: bool,
    /// Times the buffers were made, grown or dropped: a graph recorded against them is stale
    /// once this moves.
    moves: u64,
    /// Stable device-side `i32` holding `current_seq_len - 1`. Used by
    /// fused_attn_decode_f32_hd512 (and similar dev_pos kernels) so the
    /// captured graph reads the live position from device memory each
    /// replay instead of baking in a host int at capture time. Allocated
    /// lazily; updated via memcpy_htod once per token outside capture
    /// (sister of `Q8KvCache::cur_pos_dev`).
    #[cfg(feature = "gpu")]
    seq_kv_dev: Option<CudaSlice<i32>>,
    #[cfg(feature = "gpu")]
    seq_kv_dev_value: Option<usize>,
}

impl Clone for SpecKvCache {
    fn clone(&self) -> Self {
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            current_seq_len: self.current_seq_len,
            max_seq_len: self.max_seq_len,
            dim: self.dim,
            window: self.window,
            dropped: self.dropped,
            resident: self.resident,
            held: self.held,
            moves: self.moves,
            // seq_kv_dev is per-instance device state; clone resets it
            // since the new clone shouldn't share the same captured-graph
            // pointer dependency.
            #[cfg(feature = "gpu")]
            seq_kv_dev: None,
            #[cfg(feature = "gpu")]
            seq_kv_dev_value: None,
        }
    }
}

impl SpecKvCache {
    /// Create a new empty KV cache with initial allocation size.
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            k: None,
            v: None,
            current_seq_len: 0,
            max_seq_len,
            dim: 2, // Default: 4D tensors, seq at axis 2
            window: None,
            dropped: 0,
            resident: false,
            held: false,
            moves: 0,
            #[cfg(feature = "gpu")]
            seq_kv_dev: None,
            #[cfg(feature = "gpu")]
            seq_kv_dev_value: None,
        }
    }

    /// An empty cache of the same window and size, with no buffers yet.
    /// Its first append makes buffers of the size this cache was made with.
    pub fn empty_like(&self) -> Self {
        let mut c = Self::new(self.max_seq_len);
        c.window = self.window;
        c.dim = self.dim;
        c
    }

    /// Bound this cache to a sliding window of `w` keys (gemma4 SWA layers).
    /// Sizes the buffer to `w + chunk` so a prefill chunk still sees its full
    /// window; append then slides (keeps last `w`) instead of growing. Must be
    /// set before the first append (sizes the lazy allocation).
    pub fn set_window(&mut self, w: usize, max_chunk: usize) {
        self.window = Some(w);
        self.max_seq_len = w + max_chunk;
    }

    /// Make the buffers now, at their full size, `[1, n_kv, capacity, head_dim]` of `dtype` on
    /// `device`, and keep them when the sequence restarts: a cache whose room the placement has
    /// counted holds it from the load on, so the memory a prefill is planned against is the
    /// memory it finds, and the cache never grows into a hole.
    pub fn preallocate(
        &mut self,
        n_kv: usize,
        head_dim: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        let shape = [1, n_kv, self.max_seq_len, head_dim];
        let _kept = keeping();
        // MEMORY: budget the placement: it counted this cache at its size before the load.
        self.k = Some(Tensor::zeros_on(&shape[..], dtype, device)?);
        self.v = Some(Tensor::zeros_on(&shape[..], dtype, device)?);
        self.dim = 2;
        self.resident = true;
        self.moves += 1;
        Ok(())
    }

    /// Reset the KV cache (clears all entries).
    /// The buffers stay when they were made whole or are held.
    pub fn reset(&mut self) {
        if !self.resident && !self.held && self.k.is_some() {
            self.k = None;
            self.v = None;
            self.moves += 1;
        }
        self.current_seq_len = 0;
        self.dropped = 0;
        // Don't drop seq_kv_dev - its device address must stay stable
        // for any captured graph that references it. The next update
        // will overwrite the value via memcpy_htod.
        #[cfg(feature = "gpu")]
        {
            self.seq_kv_dev_value = None;
        }
    }

    /// Pre-allocate (lazily) the stable device i32 buffer holding the
    /// current seq_kv position (= current_seq_len - 1, matching the Q8
    /// dev_pos convention where the kernel adds 1). Updates the value
    /// to `pos` via memcpy_htod. Returns a reference to the stable
    /// device slice so the caller can pass it to the captured kernel.
    ///
    /// Fast path: if the stored value already equals `pos`, skip the
    /// memcpy. Per-layer in a homogeneous model, every layer in the
    /// same token calls with the same value - saves N-1 redundant
    /// 4-byte H2D copies per token.
    #[cfg(feature = "gpu")]
    pub fn update_seq_kv_dev(
        &mut self,
        pos: usize,
        dev: &crate::tensor::cuda_ext::RawCudaDevice,
    ) -> Result<&CudaSlice<i32>> {
        // Checked then unwrapped rather than matched: a borrow returned from a match arm
        // would still be live at the assignment below, which the borrow checker refuses.
        #[allow(clippy::unnecessary_unwrap)]
        if self.seq_kv_dev_value == Some(pos) && self.seq_kv_dev.is_some() {
            return Ok(self.seq_kv_dev.as_ref().unwrap());
        }
        let val: [i32; 1] = [pos as i32];
        let stream = dev.cuda_stream();
        match self.seq_kv_dev.as_mut() {
            Some(dst) => {
                stream.memcpy_htod(val.as_slice(), dst).map_err(|e| {
                    crate::tensor::Error::msg(format!("SpecKvCache::update_seq_kv_dev memcpy: {e}"))
                })?;
            }
            None => {
                let slice: CudaSlice<i32> = stream.clone_htod(val.as_slice()).map_err(|e| {
                    crate::tensor::Error::msg(format!("SpecKvCache::update_seq_kv_dev alloc: {e}"))
                })?;
                self.seq_kv_dev = Some(slice);
            }
        }
        self.seq_kv_dev_value = Some(pos);
        Ok(self.seq_kv_dev.as_ref().unwrap())
    }

    /// Returns the stable device i32 slice if it has been allocated.
    /// Engine-side gates check `is_some` to decide whether to use the
    /// device-pos-driven kernel path.
    #[cfg(feature = "gpu")]
    pub fn seq_kv_dev_ptr(&self) -> Option<&CudaSlice<i32>> {
        self.seq_kv_dev.as_ref()
    }

    /// Get the current sequence length.
    pub fn current_seq_len(&self) -> usize {
        self.current_seq_len
    }

    /// The position after the last row held.
    /// It equals [`Self::current_seq_len`] until a windowed cache slides.
    pub fn position(&self) -> usize {
        self.dropped + self.current_seq_len
    }

    /// Makes the rows held end at `position`, for rows restored without the positions a slide
    /// dropped ahead of them.
    /// A cache of more rows than `position` keeps no dropped positions.
    pub fn end_at(&mut self, position: usize) {
        self.dropped = position.saturating_sub(self.current_seq_len);
    }

    /// Names `position` as the position after the last row while another store holds the rows:
    /// the buffers count as full and the positions past them as dropped.
    pub fn stand_at(&mut self, position: usize) {
        self.current_seq_len = position.min(self.max_seq_len);
        self.dropped = position - self.current_seq_len;
    }

    /// True when this cache is bounded to a sliding window (gemma4 SWA layers via
    /// set_window). The prefill attention uses this to gate the bounded SWA mask.
    pub fn is_windowed(&self) -> bool {
        self.window.is_some()
    }

    /// The sliding window, if bounded (gemma4 SWA layers).
    pub fn window(&self) -> Option<usize> {
        self.window
    }

    /// The rows a slide keeps when `n_new` rows join `before` rows, or `None` when the append
    /// does not slide.
    ///
    /// A slide keeps the window and the rows a draft verify may take back.
    /// A cut back to the verify's start then still leaves the window of the next row.
    /// The kept rows and the new ones fit the buffer, the window at the least.
    fn slide_keeps(&self, before: usize, n_new: usize) -> Option<usize> {
        let w = self.window?;
        let verify = crate::inference::engine::decode_step::VERIFY_ROWS;
        let keep = (w + verify)
            .min(self.max_seq_len.saturating_sub(n_new))
            .max(w);
        (before + n_new > self.max_seq_len && before > keep).then_some(keep)
    }

    /// The rows held once `n_new` rows join `before` rows, as `append` writes them.
    pub fn rows_after_append(&self, before: usize, n_new: usize) -> usize {
        self.slide_keeps(before, n_new).unwrap_or(before) + n_new
    }

    /// The host length after graph replays, which wrote rows on the card without counting
    /// them here. `len` is a position. Clamped to the buffers.
    pub fn sync_len(&mut self, len: usize) {
        self.current_seq_len = len.saturating_sub(self.dropped).min(self.max_seq_len);
    }

    /// Advance the sequence length counter without writing data.
    /// Used when the KV write is done via scatter_set outside the cache.
    pub fn advance_seq_len(&mut self, n: usize) {
        self.current_seq_len += n;
    }

    /// Get the current full K and V tensors (narrowed to current_seq_len).
    /// Returns None if the cache is empty.
    pub fn current_kv(&self) -> Option<(Tensor, Tensor)> {
        if self.current_seq_len == 0 {
            return None;
        }
        let k = self.k.as_ref()?;
        let v = self.v.as_ref()?;
        let k = k.narrow(self.dim, 0, self.current_seq_len).ok()?;
        let v = v.narrow(self.dim, 0, self.current_seq_len).ok()?;
        Some((k, v))
    }

    /// Context shift: drops positions `[from - discard, from)` and pulls `[from, len)`
    /// down by `discard`, passing the moved keys through `rotate` so their phase matches
    /// the new positions. Refused on a windowed cache, where after a slide the buffer
    /// index is no longer the position. An empty cache is left alone: the layer keeps
    /// its KV in another store.
    pub fn shift_tail(
        &mut self,
        from: usize,
        discard: usize,
        rotate: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        let len = self.current_seq_len;
        if len == 0 {
            return Ok(());
        }
        if self.window.is_some() {
            return Err(crate::tensor::Error::msg(
                "KvCache.shift_tail: windowed cache".to_string(),
            ));
        }
        if discard == 0 || from > len || discard > from {
            return Err(crate::tensor::Error::msg(format!(
                "KvCache.shift_tail: from {from} discard {discard} len {len}"
            )));
        }
        let n = len - from;
        if n > 0 {
            let dim = self.dim;
            let kb = self.k.as_mut().unwrap();
            let vb = self.v.as_mut().unwrap();
            let k_tail = kb.narrow(dim, from, n)?.contiguous()?;
            let v_tail = vb.narrow(dim, from, n)?.contiguous()?;
            let k_tail = rotate(&k_tail)?;
            kb.slice_set(&k_tail, dim, from - discard)?;
            vb.slice_set(&v_tail, dim, from - discard)?;
        }
        self.current_seq_len = len - discard;
        Ok(())
    }

    /// Copies the `[0, len)` entries out. `None` on an empty cache: the layer keeps its
    /// KV in another store, and there is nothing to bring back.
    pub fn snapshot(&self) -> Result<Option<SpecKvSnapshot>> {
        let len = self.current_seq_len;
        let (Some(k), Some(v)) = (self.k.as_ref(), self.v.as_ref()) else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        let dim = self.dim;
        let k = k.narrow(dim, 0, len)?.contiguous()?.affine(1.0, 0.0)?;
        let v = v.narrow(dim, 0, len)?.contiguous()?.affine(1.0, 0.0)?;
        Ok(Some(SpecKvSnapshot {
            k,
            v,
            len,
            rows_for: None,
        }))
    }

    /// Device bytes `snapshot` would copy: K and V for the positions held.
    pub fn snapshot_bytes(&self) -> u64 {
        let len = self.current_seq_len;
        let per = |t: &Tensor| {
            let rows = t.dims()[self.dim].max(1);
            (t.elem_count() / rows * len * t.dtype().size_in_bytes()) as u64
        };
        match (self.k.as_ref(), self.v.as_ref()) {
            (Some(k), Some(v)) if len > 0 && k.device().is_cuda() => per(k) + per(v),
            _ => 0,
        }
    }

    /// Makes a snapshot the whole content of the cache, its rows starting at position 0.
    /// [`Self::end_at`] places rows that a slide had moved.
    /// Rows already on a device are written in place; rows waiting on the host come back
    /// a prefill chunk at a time, so the card holds 1 chunk beside the cache.
    pub fn restore(&mut self, snap: &SpecKvSnapshot) -> Result<()> {
        if snap.rows_for.is_some() {
            return self.restore_host_rows(snap);
        }
        self.current_seq_len = 0;
        self.dropped = 0;
        self.append_in_place(&snap.k, &snap.v)
    }

    /// Writes a snapshot whose rows wait on the host, a prefill chunk of positions at a
    /// time: each tile is narrowed on the host, moved to the cache's device and written.
    fn restore_host_rows(&mut self, snap: &SpecKvSnapshot) -> Result<()> {
        let n = snap.len;
        // The tiles are a prefill chunk's rows, the size a prefill writes the cache with.
        let chunk = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS;
        let tiles = crate::inference::generic_transformer::state_cache::position_tiles(n, chunk);
        // The tiles go where the cache lives; before its buffers, where the rows were made for.
        let dev = match (self.k.as_ref(), &snap.rows_for) {
            (Some(k), _) => k.device().clone(),
            (None, Some(made_for)) => made_for.clone(),
            (None, None) => Device::Cpu,
        };
        let part = |r: &std::ops::Range<usize>| -> Result<(Tensor, Tensor)> {
            let tile = |t: &Tensor| -> Result<Tensor> {
                // Rows sit where the cache keeps them: seq is axis 2 head-major, 1 flat.
                let dim = if t.dims().len() == 4 { 2 } else { 1 };
                t.narrow(dim, r.start, r.len())?
                    .contiguous()?
                    .to_device(&dev)
            };
            Ok((tile(&snap.k)?, tile(&snap.v)?))
        };
        self.restore_tiles(n, &tiles, part)
    }

    /// Makes rows given a tile of positions at a time the whole content of the cache, from
    /// position 0: `part` gives the K and V of each of `tiles`, which cover `n` positions in
    /// order, on the cache's device.
    /// The buffers grow to hold the `n` positions once the first tile is written.
    /// The card holds 1 tile beside the cache, not a copy of every row.
    pub fn restore_tiles(
        &mut self,
        n: usize,
        tiles: &[std::ops::Range<usize>],
        mut part: impl FnMut(&std::ops::Range<usize>) -> Result<(Tensor, Tensor)>,
    ) -> Result<()> {
        self.current_seq_len = 0;
        self.dropped = 0;
        for (i, r) in tiles.iter().enumerate() {
            let (k, v) = part(r)?;
            self.append_in_place(&k, &v)?;
            if i == 0 {
                self.grow_exact_for(0, n)?;
            }
        }
        Ok(())
    }

    /// Cuts the cache back to `position`: the rows of later positions are dropped.
    /// This is O(1): only the length moves.
    /// A cut before the first row held leaves the cache empty at `position`.
    pub fn trim_to(&mut self, position: usize) {
        let rows = position.saturating_sub(self.dropped);
        self.current_seq_len = rows.min(self.current_seq_len);
        self.dropped = self.dropped.min(position);
    }

    /// Keeps the buffers, or lets them go again, when the sequence restarts.
    /// A restart writes from the first row and the rows past what it writes stay.
    pub fn hold_buffers(&mut self, hold: bool) {
        self.held = hold;
    }

    /// Lengthens to `len` over the rows the buffers still hold past the length.
    /// False, with nothing changed, for a windowed cache, a cache without buffers, a `len`
    /// shorter than the length or one past the buffers.
    pub fn stretch_to(&mut self, len: usize) -> bool {
        if self.window.is_some()
            || self.k.is_none()
            || len < self.current_seq_len
            || len > self.max_seq_len
        {
            return false;
        }
        self.current_seq_len = len;
        true
    }

    /// Bytes the K and V buffers take per position, and whether they are on a card; `None`
    /// before they are made.
    pub fn position_bytes(&self) -> Option<(u64, bool)> {
        let (k, v) = (self.k.as_ref()?, self.v.as_ref()?);
        let per = |t: &Tensor| {
            let rows = t.dims()[self.dim].max(1);
            (t.elem_count() / rows * t.dtype().size_in_bytes()) as u64
        };
        Some((per(k) + per(v), k.device().is_cuda()))
    }

    /// EAGLE-2 tree-KV COMPACTION. After a tree verify writes M+1 tokens
    /// at scattered slots, keep the first `prefix_len` slots untouched, then
    /// GATHER the K/V at `source_slots` (the accepted root->leaf path nodes, which
    /// sit at non-contiguous BFS slots >= prefix_len) and write them CONTIGUOUSLY
    /// at `prefix_len..`. Sets `current_seq_len = prefix_len + source_slots.len()`.
    /// Replaces the re-decode forward (the accepted path's tree-RoPE is already
    /// path-contiguous, so the gathered K/V are valid as-is). O(path_len), not
    /// O(seq). `source_slots` are absolute slot indices into the current buffer.
    pub fn compact_tail(&mut self, prefix_len: usize, source_slots: &[u32]) -> Result<()> {
        if source_slots.is_empty() {
            self.current_seq_len = prefix_len.min(self.current_seq_len);
            return Ok(());
        }
        let dim = self.dim;
        let (kb, vb) = match (self.k.as_ref(), self.v.as_ref()) {
            (Some(k), Some(v)) => (k, v),
            _ => return Err(crate::tensor::Error::msg("compact_tail: empty cache")),
        };
        let idx = Tensor::from_vec(source_slots.to_vec(), (source_slots.len(),), &kb.device())?;
        // Gather first (into fresh tensors) so the subsequent in-place write can't
        // alias the source region.
        let gk = kb.index_select(&idx, dim)?.contiguous()?;
        let gv = vb.index_select(&idx, dim)?.contiguous()?;
        self.k.as_mut().unwrap().slice_set(&gk, dim, prefix_len)?;
        self.v.as_mut().unwrap().slice_set(&gv, dim, prefix_len)?;
        self.current_seq_len = prefix_len + source_slots.len();
        Ok(())
    }

    /// Append new K and V tensors and return the full accumulated K, V.
    ///
    /// Uses pre-allocated buffers with slice_set for O(1) append (no copy of existing data).
    ///
    /// # Returns
    /// (full_k, full_v) narrowed views of shape [batch, n_kv_heads, current_seq_len+n_new, head_dim]
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<(Tensor, Tensor)> {
        self.append_in_place(k_new, v_new)?;
        let dim = self.dim;
        let k_buf = self.k.as_ref().unwrap();
        let v_buf = self.v.as_ref().unwrap();
        // Narrowed views of the history (a copy where the narrowed dim is not outermost).
        let k_out = k_buf.narrow(dim, 0, self.current_seq_len)?;
        let v_out = v_buf.narrow(dim, 0, self.current_seq_len)?;
        Ok((k_out, v_out))
    }

    /// Writes `k_new`/`v_new` into the buffers at the current length and advances it,
    /// returning nothing: a caller that reads the whole buffers with the length apart
    /// copies no history.
    pub fn append_in_place(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        let dims = k_new.dims();
        let (dim, n_new) = if dims.len() == 4 {
            (2, dims[2]) // seq_len at index 2 for 4D
        } else if dims.len() == 3 {
            (1, dims[1]) // seq_len at index 1 for 3D
        } else {
            let msg = format!(
                "KvCache.append: k_new has unexpected shape {:?}, expected 3D or 4D",
                dims
            );
            return Err(crate::tensor::Error::msg(msg));
        };
        self.dim = dim;

        // Initialize pre-allocated buffer on first call
        if self.k.is_none() {
            let mut shape = dims.to_vec();
            shape[dim] = self.max_seq_len;
            let _kept = keeping();
            // MEMORY: bounded by the size the placement made the cache with.
            let k_buf = Tensor::zeros_on(&shape[..], k_new.dtype(), &k_new.device())?;
            let v_buf = Tensor::zeros_on(&shape[..], v_new.dtype(), &v_new.device())?;
            self.k = Some(k_buf);
            self.v = Some(v_buf);
            self.moves += 1;
        }

        // Bounded sliding-window (gemma4 SWA layers): instead of growing past the
        // buffer, SLIDE - keep the last `w` keys then append. Buffer is sized
        // `w + max_chunk`, so after sliding (current=w) a chunk of <=max_chunk fits
        // without growing, and every query in the appended chunk still sees its full
        // `w`-key window (w >= chunk). Overlap-safe: narrow->contiguous (a copy) before
        // the in-place write at offset 0. No-op when window is None (default).
        if let Some(keep) = self.slide_keeps(self.current_seq_len, n_new) {
            let kb = self.k.as_mut().unwrap();
            let vb = self.v.as_mut().unwrap();
            let start = self.current_seq_len - keep;
            let gk = kb.narrow(dim, start, keep)?.contiguous()?;
            let gv = vb.narrow(dim, start, keep)?.contiguous()?;
            kb.slice_set(&gk, dim, 0)?;
            vb.slice_set(&gv, dim, 0)?;
            self.current_seq_len = keep;
            self.dropped += start;
        }

        // Grow if needed (double the buffer)
        self.grow_to(self.current_seq_len + n_new, n_new)?;

        // In-place write: copy new tokens into pre-allocated buffer at current_seq_len offset
        let k_buf = self.k.as_mut().unwrap();
        let v_buf = self.v.as_mut().unwrap();
        k_buf.slice_set(k_new, dim, self.current_seq_len)?;
        v_buf.slice_set(v_new, dim, self.current_seq_len)?;

        self.current_seq_len += n_new;
        Ok(())
    }

    /// Grow the buffers by their own size, or by `step` when that is more, until they hold
    /// `total` positions.
    /// A growth the card cannot hold is made again to `total` positions exactly.
    /// A card that runs out of memory ends the growth with a KV cache growth error.
    fn grow_to(&mut self, total: usize, step: usize) -> Result<()> {
        let dim = self.dim;
        while total > self.max_seq_len {
            let grow = self.max_seq_len.max(step);
            let Err(e) = self.grow_by(grow, dim) else {
                continue;
            };
            // A doubling the card cannot hold falls back to the positions asked for.
            let least = total - self.max_seq_len;
            if grow <= least || !crate::inference::place::ladder::is_out_of_memory(&e) {
                return Err(self.growth_error(grow, e));
            }
            if let Err(e) = self.grow_by(least, dim) {
                return Err(self.growth_error(least, e));
            }
        }
        Ok(())
    }

    /// The error of a growth by `grow` positions that failed with `e`.
    /// An out-of-memory failure on a card becomes a KV cache growth error for that card.
    fn growth_error(&self, grow: usize, e: crate::tensor::Error) -> crate::tensor::Error {
        let Some(k) = self.k.as_ref() else {
            return e;
        };
        let crate::tensor::DeviceLocation::Cuda { gpu_id } = k.device().location() else {
            return e;
        };
        if !crate::inference::place::ladder::is_out_of_memory(&e) {
            return e;
        }
        // The grown buffers hold the old positions and the new ones, K and V.
        let positions = (self.max_seq_len + grow) as u64;
        let bytes = 2
            * positions
            * (k.elem_count() / self.max_seq_len.max(1)) as u64
            * k.dtype().size_in_bytes() as u64;
        crate::tensor::Error::msg(crate::inference::place::recover::cache_growth_failed(
            gpu_id, bytes, &e,
        ))
    }

    /// Extend both buffers by `grow` positions. The buffers and the capacity change together
    /// or not at all: an allocation that fails leaves the cache as it was.
    fn grow_by(&mut self, grow: usize, dim: usize) -> Result<()> {
        let (Some(k_old), Some(v_old)) = (self.k.as_ref(), self.v.as_ref()) else {
            return Err(crate::tensor::Error::msg("KvCache: no buffers to grow"));
        };
        #[cfg(test)]
        if k_old.device().is_cuda() {
            let per = (k_old.elem_count() / self.max_seq_len.max(1)) as u64
                * k_old.dtype().size_in_bytes() as u64;
            let bytes = 2 * per * (self.max_seq_len + grow) as u64;
            if CARD_GROWTH_ROOM.with(|r| r.borrow().as_ref().is_some_and(|room| room() < bytes)) {
                return Err(crate::tensor::Error::msg(
                    "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")",
                ));
            }
        }
        // The grown buffers are made at their size and take the old rows in place.
        let _kept = keeping();
        let mut shape = k_old.dims().to_vec();
        shape[dim] = self.max_seq_len + grow;
        // MEMORY: budget `grow_to`: a doubling the card cannot hold is made again to the
        // positions asked, and a growth still short goes to `recover::grow_with_room`.
        let k_new = Tensor::zeros_on(&shape[..], k_old.dtype(), &k_old.device())?;
        k_new.slice_set(k_old, dim, 0)?;
        let v_new = Tensor::zeros_on(&shape[..], v_old.dtype(), &v_old.device())?;
        v_new.slice_set(v_old, dim, 0)?;
        self.k = Some(k_new);
        self.v = Some(v_new);
        self.max_seq_len += grow;
        self.moves += 1;
        Ok(())
    }

    /// What the buffers take more than now as an exact growth makes them hold `total`
    /// positions, as `(held, peak)`: what they hold more once grown, and the most they hold more
    /// at once while the growth copies the old buffers into the new.
    /// A cache with no buffers yet, or a windowed one, grows as [`Self::growth_bytes`] says.
    pub fn exact_growth_bytes(&self, total: usize, per_position: u64) -> (u64, u64) {
        let (Some(k), Some(v)) = (self.k.as_ref(), self.v.as_ref()) else {
            return self.growth_bytes(total, per_position);
        };
        if self.window.is_some() {
            return self.growth_bytes(total, per_position);
        }
        let bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        let per = (bytes(k) + bytes(v)) / self.max_seq_len.max(1) as u64;
        let grow = total.saturating_sub(self.max_seq_len) as u64;
        if grow == 0 {
            return (0, 0);
        }
        // The grown buffers live beside the old ones.
        (per * grow, per * (self.max_seq_len as u64 + grow))
    }

    /// What a card's pool takes more than [`Self::growth_bytes`], or
    /// [`Self::exact_growth_bytes`] when `exact`, counts at the peak of a growth to `total`
    /// positions.
    /// The pool reserves each buffer the growth makes in whole units of `unit` bytes.
    /// The peak is the last growth step: the grown buffers of K and V.
    pub fn growth_rounding(&self, total: usize, exact: bool, unit: u64) -> u64 {
        let (Some(k), Some(v)) = (self.k.as_ref(), self.v.as_ref()) else {
            return 0;
        };
        let cap = self.max_seq_len;
        if unit <= 1 || self.window.is_some() || total <= cap || cap == 0 {
            return 0;
        }
        let (from, grow) = match exact {
            true => (cap, total - cap),
            false => {
                let mut from = cap;
                while 2 * from < total {
                    from *= 2;
                }
                (from, from)
            }
        };
        let over = |bytes: u64| bytes.div_ceil(unit) * unit - bytes;
        [k, v]
            .iter()
            .map(|t| (t.elem_count() * t.dtype().size_in_bytes() / cap) as u64)
            .map(|row| over(row * (from + grow) as u64))
            .sum()
    }

    /// What the buffers take more than now as appends make them hold `total` positions, as
    /// `(held, peak)`: what they hold more once grown, and the most they hold more at once while
    /// a growth copies the old buffers into the new.
    /// A cache with no buffers yet makes them at its allocation size first, at `per_position`
    /// bytes of K and V a position.
    /// A windowed cache slides in its first buffers and grows no further.
    pub fn growth_bytes(&self, total: usize, per_position: u64) -> (u64, u64) {
        let per = match (self.k.as_ref(), self.v.as_ref()) {
            (Some(k), Some(v)) => {
                let bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
                (bytes(k) + bytes(v)) / self.max_seq_len.max(1) as u64
            }
            _ => per_position,
        };
        let mut cap = self.max_seq_len as u64;
        let mut held = match self.k {
            Some(_) => 0,
            None => cap * per,
        };
        let mut peak = held;
        if self.window.is_some() {
            return (held, peak);
        }
        while (total as u64) > cap && cap > 0 {
            // The grown buffers live beside the old ones.
            peak = peak.max(held + per * 2 * cap);
            held += per * cap;
            cap *= 2;
        }
        (held, peak)
    }

    /// Make the buffers hold `total` positions, which moves them when they grow. A cache that
    /// has not been written has no buffers to grow.
    pub fn reserve(&mut self, total: usize) -> Result<()> {
        if self.k.is_none() {
            return Err(crate::tensor::Error::msg(
                "KvCache.reserve: the cache has no buffers yet",
            ));
        }
        self.grow_to(total, 0)
    }

    /// The rows the buffers hold once `rows` rows are written from position `pos`, when that
    /// write grows them; `None` when it does not.
    /// A cache without buffers makes them at its allocation size, and a windowed one slides:
    /// neither grows.
    pub fn growth_for(&self, pos: usize, rows: usize) -> Option<usize> {
        if self.k.is_none() || self.window.is_some() {
            return None;
        }
        let total = pos.saturating_sub(self.dropped).saturating_add(rows);
        (total > self.max_seq_len).then_some(total)
    }

    /// Grows the buffers as the write of `rows` rows from position `pos` grows them, before the
    /// write: the same sizes, so the write then finds its room.
    pub fn grow_for(&mut self, pos: usize, rows: usize) -> Result<()> {
        match self.growth_for(pos, rows) {
            Some(total) => self.grow_to(total, rows),
            None => Ok(()),
        }
    }

    /// Card bytes [`Self::shrink_to`] makes beside the old buffers before they go: the K and V
    /// buffers of `cap` positions, and the copy of V's kept rows with the zeros they extend by,
    /// each in whole units of `unit` bytes.
    /// 0 when the shrink keeps its buffers or lets them go first.
    pub fn shrink_bytes(&self, cap: usize, keep: usize, unit: u64) -> u64 {
        let (Some(k), Some(v)) = (self.k.as_ref(), self.v.as_ref()) else {
            return 0;
        };
        let held = keep.max(self.current_seq_len).min(self.max_seq_len);
        if self.window.is_some() || cap >= self.max_seq_len || cap <= held || held == 0 {
            return 0;
        }
        let round = |bytes: u64| match unit > 1 {
            true => bytes.div_ceil(unit) * unit,
            false => bytes,
        };
        let row =
            |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes() / self.max_seq_len) as u64;
        // K's copy and zeros go once its new buffer is made, before V's are.
        round(row(k) * cap as u64)
            + round(row(v) * cap as u64)
            + round(row(v) * held as u64)
            + round(row(v) * (cap - held) as u64)
    }

    /// Makes the buffers hold `cap` positions when they hold more, keeping their first `keep`
    /// rows and the rows held: the room past `cap` goes back to the card.
    /// A cache keeping no row lets its buffers go first, and makes them again at `cap` when they
    /// stay over a restart.
    /// A cache keeping rows copies them into new buffers, made before the old ones go: a card
    /// without room for both keeps the old ones.
    /// A windowed cache, a cache without buffers and one keeping `cap` rows or more keep their
    /// buffers.
    /// True when the buffers changed.
    pub fn shrink_to(&mut self, cap: usize, keep: usize) -> Result<bool> {
        let (Some(k), Some(v)) = (self.k.as_ref(), self.v.as_ref()) else {
            return Ok(false);
        };
        let held = keep.max(self.current_seq_len).min(self.max_seq_len);
        if self.window.is_some() || cap >= self.max_seq_len || cap <= held {
            return Ok(false);
        }
        let dim = self.dim;
        let mut shape = k.dims().to_vec();
        let (dtype, device) = (k.dtype(), k.device().clone());
        let _kept = keeping();
        if held == 0 {
            self.k = None;
            self.v = None;
            self.max_seq_len = cap;
            self.moves += 1;
            if self.resident {
                shape[dim] = cap;
                // MEMORY: bounded by the buffers it replaces: `cap` is below their size.
                let made = Tensor::zeros_on(&shape[..], dtype, &device)
                    .and_then(|k| Ok((k, Tensor::zeros_on(&shape[..], dtype, &device)?)));
                // Without room the first rows make the buffers.
                if let Ok((k, v)) = made {
                    self.k = Some(k);
                    self.v = Some(v);
                }
            }
            return Ok(true);
        }
        shape[dim] = cap - held;
        // MEMORY: budget the card's answer: a card short of room keeps the old buffers, and
        // `cap` is below their size.
        let made = |old: &Tensor| -> Result<Tensor> {
            let room = Tensor::zeros_on(&shape[..], dtype, &device)?;
            Tensor::cat(&[&old.narrow(dim, 0, held)?, &room], dim)
        };
        let (k_new, v_new) = match (made(k), made(v)) {
            (Ok(k), Ok(v)) => (k, v),
            (Err(e), _) | (_, Err(e)) if crate::inference::place::ladder::is_out_of_memory(&e) => {
                return Ok(false)
            }
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        self.k = Some(k_new);
        self.v = Some(v_new);
        self.max_seq_len = cap;
        self.moves += 1;
        Ok(true)
    }

    /// Grows the buffers to hold exactly the rows a write of `rows` rows from position `pos`
    /// needs, when that write grows them.
    /// A card that runs out of memory ends the growth with a KV cache growth error.
    pub fn grow_exact_for(&mut self, pos: usize, rows: usize) -> Result<()> {
        let Some(total) = self.growth_for(pos, rows) else {
            return Ok(());
        };
        let grow = total - self.max_seq_len;
        let dim = self.dim;
        self.grow_by(grow, dim)
            .map_err(|e| self.growth_error(grow, e))
    }

    /// Get the full K buffer (for graph mode - fixed pointer).
    pub fn k_buffer(&self) -> Option<Tensor> {
        self.k.clone()
    }

    /// Get the full V buffer (for graph mode - fixed pointer).
    pub fn v_buffer(&self) -> Option<Tensor> {
        self.v.clone()
    }

    /// Times the buffers were made, grown or dropped since the cache was built.
    pub fn buffer_moves(&self) -> u64 {
        self.moves
    }

    /// Get the current padded buffer size.
    pub fn max_seq_len_padded(&self) -> usize {
        self.max_seq_len
    }

    /// Append and return the FULL pre-allocated buffers (not narrowed).
    /// Used for CUDA graph capture - all operations have fixed dimensions.
    /// The caller must apply a causal mask to ignore positions >= current_seq_len.
    pub fn append_padded(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
    ) -> Result<(Tensor, Tensor, usize)> {
        let dims = k_new.dims();
        let (dim, n_new) = if dims.len() == 4 {
            (2, dims[2])
        } else if dims.len() == 3 {
            (1, dims[1])
        } else {
            return Err(crate::tensor::Error::msg(format!(
                "KvCache: unexpected shape {:?}",
                dims
            )));
        };
        self.dim = dim;

        // Initialize buffer on first call
        if self.k.is_none() {
            let mut shape = dims.to_vec();
            shape[dim] = self.max_seq_len;
            let _kept = keeping();
            // MEMORY: bounded by the size the placement made the cache with.
            self.k = Some(Tensor::zeros_on(
                &shape[..],
                k_new.dtype(),
                &k_new.device(),
            )?);
            self.v = Some(Tensor::zeros_on(
                &shape[..],
                v_new.dtype(),
                &v_new.device(),
            )?);
            self.moves += 1;
        }

        // Grow if needed: a doubling the card cannot hold falls back to the positions asked.
        self.grow_to(self.current_seq_len + n_new, n_new)?;

        let k_buf = self.k.as_mut().unwrap();
        let v_buf = self.v.as_mut().unwrap();
        k_buf.slice_set(k_new, dim, self.current_seq_len)?;
        v_buf.slice_set(v_new, dim, self.current_seq_len)?;
        self.current_seq_len += n_new;

        // Return FULL buffers (fixed dimensions for graph capture)
        Ok((k_buf.clone(), v_buf.clone(), self.current_seq_len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{DType, Device};

    fn make_4d(dev: &Device, n_new: usize) -> Tensor {
        // Shape: (batch=1, n_kv_heads=2, seq_len=n_new, head_dim=4)
        Tensor::zeros_on(&[1, 2, n_new, 4], DType::F32, dev).unwrap()
    }

    /// [1,2,n,4] where every element of token i (0-based within the chunk,
    /// offset by `base`) equals (base+i) - a position-identifiable value.
    fn make_4d_pos(dev: &Device, base: usize, n: usize) -> Tensor {
        let mut data = Vec::with_capacity(2 * n * 4);
        for _h in 0..2 {
            for i in 0..n {
                for _d in 0..4 {
                    data.push((base + i) as f32);
                }
            }
        }
        Tensor::from_vec(data, (1, 2, n, 4), dev).unwrap()
    }

    /// The growth a cache counts is what its appends then take: the buffers it makes, the
    /// doublings, and the old buffers beside the new ones while the last doubling copies them.
    #[test]
    fn a_cache_counts_the_growth_its_appends_take() {
        let dev = Device::Cpu;
        // K and V of 2 heads of 4 floats: 64 bytes a position.
        let per = 64u64;
        let mut c = SpecKvCache::new(4);
        assert_eq!(
            c.growth_bytes(3, per),
            (4 * per, 4 * per),
            "the first buffers"
        );
        assert_eq!(c.growth_bytes(13, per), (16 * per, 24 * per));
        c.append(&make_4d(&dev, 3), &make_4d(&dev, 3)).unwrap();
        // 4 -> 8 -> 16 positions: 12 more held.
        // The second doubling holds the 4 the first added, then 16 new at once.
        let (held, peak) = c.growth_bytes(13, per);
        assert_eq!(held, 12 * per);
        assert_eq!(peak, 4 * per + 2 * 8 * per);
        let before = c.max_seq_len_padded();
        for _ in 0..5 {
            c.append(&make_4d(&dev, 2), &make_4d(&dev, 2)).unwrap();
        }
        assert_eq!((c.max_seq_len_padded() - before) as u64 * per, held);
        assert_eq!(
            c.growth_bytes(13, per),
            (0, 0),
            "a cache that holds them grows no more"
        );
    }

    /// An exact growth holds the positions asked for more, and the grown buffers beside the
    /// old ones while it copies them.
    #[test]
    fn a_cache_counts_the_exact_growth_it_takes() {
        let dev = Device::Cpu;
        // K and V of 2 heads of 4 floats: 64 bytes a position.
        let per = 64u64;
        let mut c = SpecKvCache::new(4);
        c.append(&make_4d(&dev, 3), &make_4d(&dev, 3)).unwrap();
        // 4 -> 13 positions: 9 more held, then 13 new at once.
        assert_eq!(c.exact_growth_bytes(13, per), (9 * per, 13 * per));
        let before = c.max_seq_len_padded();
        c.grow_exact_for(0, 13).unwrap();
        assert_eq!((c.max_seq_len_padded() - before) as u64 * per, 9 * per);
        assert_eq!(c.exact_growth_bytes(13, per), (0, 0));
    }

    /// A growth counts what the pool's units add to each buffer it makes at its last step.
    #[test]
    fn a_growth_counts_the_units_its_buffers_take() {
        let dev = Device::Cpu;
        // K and V of 2 heads of 4 floats: 32 bytes a position each.
        let mut c = SpecKvCache::new(4);
        c.append(&make_4d(&dev, 3), &make_4d(&dev, 3)).unwrap();
        // 4 -> 13 at once: 13 rows (416 B) each, in units of 100 B.
        assert_eq!(c.growth_rounding(13, true, 100), 2 * 84);
        // 4 -> 8 -> 16, the last step from 8: 16 rows (512 B) each.
        assert_eq!(c.growth_rounding(13, false, 100), 2 * 88);
        assert_eq!(
            c.growth_rounding(13, false, 32),
            0,
            "whole units add nothing"
        );
        assert_eq!(
            c.growth_rounding(4, false, 100),
            0,
            "a cache that holds them grows no more"
        );
    }

    /// A shrink counts the buffers it makes beside the old ones, in the pool's units.
    #[test]
    fn a_shrink_counts_the_buffers_it_makes_beside_the_old() {
        let dev = Device::Cpu;
        // K and V of 2 heads of 4 floats: 32 bytes a position each.
        let mut c = SpecKvCache::new(4);
        c.append(&make_4d(&dev, 3), &make_4d(&dev, 3)).unwrap();
        c.grow_exact_for(0, 16).unwrap();
        // 16 -> 8 keeping 3 rows: K and V of 8 rows (256 B), V's 3 kept rows (96 B) and 5
        // zeros (160 B).
        assert_eq!(c.shrink_bytes(8, 0, 0), 256 + 256 + 96 + 160);
        assert_eq!(c.shrink_bytes(8, 0, 100), 300 + 300 + 100 + 200);
        assert_eq!(
            c.shrink_bytes(16, 0, 0),
            0,
            "a cache at the size asked keeps its buffers"
        );
        assert_eq!(
            c.shrink_bytes(3, 0, 0),
            0,
            "a cache keeping the size asked keeps its buffers"
        );
    }

    /// A restore writes the snapshot's rows and reads back as the cache that was saved.
    #[test]
    fn a_restored_cache_reads_back_as_the_saved_one() {
        let dev = Device::Cpu;
        let mut c = SpecKvCache::new(4);
        c.append(&make_4d_pos(&dev, 0, 6), &make_4d_pos(&dev, 0, 6))
            .unwrap();
        let snap = c.snapshot().unwrap().unwrap();
        let mut r = SpecKvCache::new(4);
        r.restore(&snap).unwrap();
        let (k, _) = r.current_kv().unwrap();
        let (saved, _) = c.current_kv().unwrap();
        assert_eq!(
            k.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            saved.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    /// Rows of `n` positions, `n_kv` heads of `hd` dims, token-major `[n, n_kv, head_dim]`:
    /// the element of token t, head h, dim d is `base + 100t + 10h + d`.
    fn token_major_rows(n: usize, n_kv: usize, hd: usize, base: f32) -> Vec<f32> {
        let row = n_kv * hd;
        (0..(n * row))
            .map(|i| {
                let (t, rem) = (i / row, i % row);
                base + (t * 100 + rem / hd * 10 + rem % hd) as f32
            })
            .collect()
    }

    /// The K and V of each of `n` positions, at head 0 and dim 0, of a 4D cache view.
    fn kv_rows(k: &Tensor, v: &Tensor, n: usize) -> Vec<f32> {
        let at = |x: &Tensor, t: usize| -> f32 {
            x.narrow(2, t, 1)
                .unwrap()
                .narrow(1, 0, 1)
                .unwrap()
                .narrow(3, 0, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[0]
        };
        (0..n).flat_map(|t| [at(k, t), at(v, t)]).collect()
    }

    /// A snapshot whose rows wait on the host restores the same cache content, read back row
    /// by row, as a snapshot whose rows are already on the device.
    #[test]
    fn a_snapshot_from_host_rows_restores_as_one_from_the_device() {
        let dev = Device::Cpu;
        let (n, n_kv, hd) = (5, 2, 4);
        let (k, v) = (
            token_major_rows(n, n_kv, hd, 0.0),
            token_major_rows(n, n_kv, hd, 1000.0),
        );
        let like = Tensor::zeros_on(&[1, n_kv, 1, hd], DType::F32, &dev).unwrap();
        let host = SpecKvSnapshot::from_host_rows(&like, &k, &v, n, n_kv, hd).unwrap();
        // The same rows built on the device, as a live cache's snapshot holds them.
        let on_device = |rows: &[f32]| -> Tensor {
            Tensor::from_slice(rows, (1, n, n_kv, hd), &dev)
                .unwrap()
                .permute((0, 2, 1, 3))
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let built = SpecKvSnapshot::from_kv_tensors(on_device(&k), on_device(&v), n);
        let mut from_rows = SpecKvCache::new(4);
        from_rows.restore(&host).unwrap();
        let mut whole = SpecKvCache::new(4);
        whole.restore(&built).unwrap();
        assert_eq!(from_rows.current_seq_len(), n);
        assert_eq!(whole.current_seq_len(), n);
        let (hk, hv) = from_rows.current_kv().unwrap();
        let (bk, bv) = whole.current_kv().unwrap();
        let want: Vec<f32> = (0..n)
            .flat_map(|t| [(t * 100) as f32, (1000 + t * 100) as f32])
            .collect();
        assert_eq!(
            kv_rows(&hk, &hv, n),
            want,
            "host rows: the cache holds them"
        );
        assert_eq!(
            kv_rows(&bk, &bv, n),
            want,
            "device rows: the same cache content"
        );
    }

    /// A restore by tiles of 1, 2 or the whole length writes the same rows into the cache.
    #[test]
    fn a_restore_by_tiles_of_1_2_or_the_whole_length_holds_the_same_rows() {
        let dev = Device::Cpu;
        let (n, n_kv, hd) = (6, 2, 4);
        let (k, v) = (
            token_major_rows(n, n_kv, hd, 0.0),
            token_major_rows(n, n_kv, hd, 1000.0),
        );
        let like = Tensor::zeros_on(&[1, n_kv, 1, hd], DType::F32, &dev).unwrap();
        let snap = SpecKvSnapshot::from_host_rows(&like, &k, &v, n, n_kv, hd).unwrap();
        let (sk, sv) = snap.kv();
        for tile in [1, 2, n] {
            let tiles: Vec<std::ops::Range<usize>> = (0..n.div_ceil(tile))
                .map(|i| {
                    let at = i * tile;
                    at..(at + tile).min(n)
                })
                .collect();
            let mut c = SpecKvCache::new(4);
            // Each tile comes from the host rows, narrowed and moved to the cache's device.
            let part = |r: &std::ops::Range<usize>| -> Result<(Tensor, Tensor)> {
                let of = |x: &Tensor| -> Result<Tensor> {
                    x.narrow(2, r.start, r.len())?.to_device(&dev)
                };
                Ok((of(sk)?, of(sv)?))
            };
            c.restore_tiles(n, &tiles, part).unwrap();
            assert_eq!(c.current_seq_len(), n);
            let (ck, cv) = c.current_kv().unwrap();
            let want: Vec<f32> = (0..n)
                .flat_map(|t| [(t * 100) as f32, (1000 + t * 100) as f32])
                .collect();
            assert_eq!(
                kv_rows(&ck, &cv, n),
                want,
                "{tile} rows a tile: the same content"
            );
        }
    }

    /// A cache grown ahead of a write takes the sizes the write alone would grow it to, and the
    /// write then finds its room.
    /// A cache without buffers and a windowed one do not grow ahead.
    #[test]
    fn a_cache_grown_ahead_of_a_write_takes_the_sizes_the_write_takes() {
        let dev = Device::Cpu;
        let fresh = SpecKvCache::new(4);
        assert_eq!(fresh.growth_for(0, 9), None, "a cache without buffers grew");
        let mut windowed = SpecKvCache::new(100);
        windowed.set_window(4, 2);
        windowed
            .append(&make_4d(&dev, 6), &make_4d(&dev, 6))
            .unwrap();
        assert_eq!(windowed.growth_for(6, 2), None, "a windowed cache grew");
        for rows in [1usize, 3, 9] {
            let mut ahead = SpecKvCache::new(4);
            let mut alone = SpecKvCache::new(4);
            for c in [&mut ahead, &mut alone] {
                c.append(&make_4d(&dev, 3), &make_4d(&dev, 3)).unwrap();
            }
            assert_eq!(ahead.growth_for(3, 1), None, "the buffers hold 1 more row");
            assert_eq!(
                ahead.growth_for(3, rows),
                (3 + rows > 4).then_some(3 + rows)
            );
            ahead.grow_for(3, rows).unwrap();
            let moves = ahead.buffer_moves();
            assert_eq!(ahead.growth_for(3, rows), None, "{rows} rows: still short");
            let new = make_4d_pos(&dev, 3, rows);
            ahead.append(&new, &new).unwrap();
            alone.append(&new, &new).unwrap();
            assert_eq!(
                ahead.buffer_moves(),
                moves,
                "{rows} rows: the write grew again"
            );
            assert_eq!(
                ahead.max_seq_len_padded(),
                alone.max_seq_len_padded(),
                "{rows} rows: the sizes differ"
            );
            let (k, _) = ahead.current_kv().unwrap();
            let (want, _) = alone.current_kv().unwrap();
            assert_eq!(
                k.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                "{rows} rows: the rows differ"
            );
        }
    }

    #[test]
    fn windowed_cache_slides_keeping_last_window() {
        let dev = Device::Cpu;
        let mut c = SpecKvCache::new(100);
        c.set_window(4, 2); // window=4, chunk=2 -> buffer 6
                            // Append positions 0..8 in chunks of 2.
        for chunk in 0..4 {
            let k = make_4d_pos(&dev, chunk * 2, 2);
            c.append(&k, &k).unwrap();
        }
        // After 8 tokens with window 4: buffer holds the last `current` tokens
        // time-ordered; the latest query's window = last 4 = positions [4,5,6,7].
        let (k, _) = c.current_kv().unwrap();
        let cur = c.current_seq_len();
        // last 4 entries along seq axis (dim 2)
        let last4 = k.narrow(2, cur - 4, 4).unwrap();
        // head 0, dim 0 of each of the 4 tokens
        let vals: Vec<f32> = last4
            .narrow(1, 0, 1)
            .unwrap()
            .narrow(3, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            vals,
            vec![4.0, 5.0, 6.0, 7.0],
            "windowed cache must retain the last `window` positions in order"
        );
    }

    #[test]
    fn unwindowed_cache_keeps_everything() {
        let dev = Device::Cpu;
        let mut c = SpecKvCache::new(4); // small, will grow
        for chunk in 0..4 {
            let k = make_4d_pos(&dev, chunk * 2, 2);
            c.append(&k, &k).unwrap();
        }
        // No window -> keeps all 8 positions (grows), bit-identical to old behavior.
        assert_eq!(c.current_seq_len(), 8);
        let (k, _) = c.current_kv().unwrap();
        let vals: Vec<f32> = k
            .narrow(1, 0, 1)
            .unwrap()
            .narrow(3, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(vals, (0..8).map(|x| x as f32).collect::<Vec<_>>());
    }

    #[test]
    fn a_preallocated_cache_keeps_its_buffers_when_the_sequence_restarts() {
        let dev = Device::Cpu;
        let mut c = SpecKvCache::new(16);
        c.preallocate(2, 4, DType::F32, &dev).unwrap();
        let held = c.k_buffer().unwrap();
        assert_eq!(held.dims(), &[1, 2, 16, 4]);
        let k = make_4d_pos(&dev, 0, 3);
        c.append(&k, &k).unwrap();
        assert_eq!(c.current_seq_len(), 3);
        c.reset();
        assert_eq!(c.current_seq_len(), 0);
        assert!(held.shares_storage(&c.k_buffer().unwrap()));
        // A cache made lazily gives its buffers back.
        let mut lazy = SpecKvCache::new(16);
        lazy.append(&k, &k).unwrap();
        lazy.reset();
        assert!(lazy.k_buffer().is_none());
    }

    #[test]
    fn only_a_new_buffer_counts_as_a_move() {
        let dev = Device::Cpu;
        let mut c = SpecKvCache::new(4);
        let k = make_4d_pos(&dev, 0, 3);
        c.append(&k, &k).unwrap();
        assert_eq!(c.buffer_moves(), 1);
        c.trim_to(1);
        c.append(&make_4d_pos(&dev, 1, 2), &make_4d_pos(&dev, 1, 2))
            .unwrap();
        assert_eq!(c.buffer_moves(), 1);
        c.append(&k, &k).unwrap();
        assert_eq!(c.buffer_moves(), 2);
        c.reset();
        assert_eq!(c.buffer_moves(), 3);
        c.reset();
        assert_eq!(c.buffer_moves(), 3);
    }

    #[test]
    fn new_cache_is_empty_with_no_buffers() {
        let c = SpecKvCache::new(128);
        assert_eq!(c.current_seq_len(), 0);
        assert!(c.current_kv().is_none(), "empty cache should yield no view");
        assert!(c.k_buffer().is_none(), "no buffer until first append");
        assert!(c.v_buffer().is_none());
        assert_eq!(c.max_seq_len_padded(), 128);
    }

    #[test]
    fn advance_seq_len_increments_counter_without_touching_buffers() {
        // advance_seq_len is used when the K/V write happens via an
        // out-of-band scatter_set (cuda_sampling path). The buffers
        // stay None until a real append, but the counter must still
        // tick - pin this so a refactor doesn't accidentally couple
        // the two paths.
        let mut c = SpecKvCache::new(128);
        c.advance_seq_len(5);
        assert_eq!(c.current_seq_len(), 5);
        c.advance_seq_len(3);
        assert_eq!(c.current_seq_len(), 8);
        // Buffers still uninitialised.
        assert!(c.k_buffer().is_none());
    }

    #[test]
    fn trim_to_saturates_at_current_seq_len_never_grows() {
        // trim_to is O(1) - it just lowers the counter. Critically,
        // passing a value LARGER than current_seq_len must NOT grow
        // the counter (which would expose uninitialised buffer slots
        // as valid KV - silent corruption).
        let mut c = SpecKvCache::new(128);
        c.advance_seq_len(10);
        c.trim_to(20);
        assert_eq!(c.current_seq_len(), 10, "trim_to must saturate, not grow");
        c.trim_to(7);
        assert_eq!(c.current_seq_len(), 7);
        c.trim_to(0);
        assert_eq!(c.current_seq_len(), 0);
    }

    #[test]
    fn reset_clears_buffers_and_counter() {
        let mut c = SpecKvCache::new(64);
        let k = make_4d(&Device::Cpu, 3);
        let v = make_4d(&Device::Cpu, 3);
        c.append(&k, &v).expect("append");
        assert_eq!(c.current_seq_len(), 3);
        assert!(c.k_buffer().is_some());

        c.reset();
        assert_eq!(c.current_seq_len(), 0);
        assert!(c.k_buffer().is_none(), "reset must drop buffers");
        assert!(c.v_buffer().is_none());
        assert!(c.current_kv().is_none(), "no view after reset");
        // Cap stays at the pre-reset size - reset doesn't shrink the
        // allocator's growth state. (max_seq_len_padded grows on
        // append; reset only clears the data, not the size hint.)
    }

    /// A held cache keeps its buffers across a restart: a write from the first row leaves the
    /// rows past it, and a stretch over them gives them back.
    #[test]
    fn a_held_cache_gives_back_the_rows_past_a_restart() {
        let mut c = SpecKvCache::new(64);
        c.append(
            &make_4d_pos(&Device::Cpu, 0, 10),
            &make_4d_pos(&Device::Cpu, 0, 10),
        )
        .unwrap();
        c.hold_buffers(true);
        let moves = c.buffer_moves();
        c.reset();
        c.append(
            &make_4d_pos(&Device::Cpu, 100, 3),
            &make_4d_pos(&Device::Cpu, 100, 3),
        )
        .unwrap();
        assert_eq!(c.buffer_moves(), moves, "the buffers stay");
        assert!(!c.stretch_to(2), "a stretch never shortens");
        assert!(!c.stretch_to(65), "nor passes the buffers");
        assert!(c.stretch_to(10));
        let (k, _) = c.current_kv().unwrap();
        let rows: Vec<f32> = k
            .narrow(1, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
            .chunks(4)
            .map(|r| r[0])
            .collect();
        assert_eq!(
            rows,
            [100.0, 101.0, 102.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        c.hold_buffers(false);
        c.reset();
        assert!(
            c.k_buffer().is_none(),
            "let go, the buffers go at a restart"
        );
    }

    #[test]
    fn append_accumulates_seq_len_across_calls() {
        let mut c = SpecKvCache::new(64);
        let _ = c
            .append(&make_4d(&Device::Cpu, 2), &make_4d(&Device::Cpu, 2))
            .unwrap();
        assert_eq!(c.current_seq_len(), 2);
        let _ = c
            .append(&make_4d(&Device::Cpu, 5), &make_4d(&Device::Cpu, 5))
            .unwrap();
        assert_eq!(c.current_seq_len(), 7, "second append accumulates");
        // current_kv returns a view of exactly current_seq_len slots.
        let (k, v) = c.current_kv().expect("nonempty");
        assert_eq!(k.dims(), &[1, 2, 7, 4]);
        assert_eq!(v.dims(), &[1, 2, 7, 4]);
    }

    #[test]
    fn append_grows_buffer_when_exceeded() {
        // Cap at 4, append 3 then another 3 -> must grow.
        let mut c = SpecKvCache::new(4);
        c.append(&make_4d(&Device::Cpu, 3), &make_4d(&Device::Cpu, 3))
            .unwrap();
        assert_eq!(c.max_seq_len_padded(), 4);
        // 3 + 3 = 6 > 4 -> triggers doubling. Doubling rule: grow by
        // max(max_seq_len, n_new) = max(4, 3) = 4 -> new cap = 8.
        c.append(&make_4d(&Device::Cpu, 3), &make_4d(&Device::Cpu, 3))
            .unwrap();
        assert_eq!(c.current_seq_len(), 6);
        assert!(c.max_seq_len_padded() >= 6, "buffer must grow to fit");
    }

    #[test]
    fn a_growth_that_cannot_happen_leaves_the_cache_as_it_was() {
        // No buffers yet: nothing to extend, and neither the capacity nor the buffers move.
        let mut c = SpecKvCache::new(4);
        assert!(c.grow_by(4, 2).is_err());
        assert_eq!(c.max_seq_len_padded(), 4);
        assert!(c.k_buffer().is_none() && c.v_buffer().is_none());
        // With buffers, a growth moves both and the capacity together.
        c.append(&make_4d(&Device::Cpu, 3), &make_4d(&Device::Cpu, 3))
            .unwrap();
        c.grow_by(4, 2).unwrap();
        assert_eq!(c.max_seq_len_padded(), 8);
        assert_eq!(c.k_buffer().unwrap().dims(), c.v_buffer().unwrap().dims());
    }

    #[test]
    fn append_rejects_non_3d_or_4d_shapes() {
        let mut c = SpecKvCache::new(8);
        // 2D tensor - neither 3D nor 4D, must error rather than alias
        // dim wrong (would silently corrupt cache shape).
        let bad = Tensor::zeros_on(&[2, 4], DType::F32, &Device::Cpu).unwrap();
        assert!(c.append(&bad, &bad).is_err());
        // 5D also rejected.
        let bad5 = Tensor::zeros_on(&[1, 1, 2, 4, 4], DType::F32, &Device::Cpu).unwrap();
        assert!(c.append(&bad5, &bad5).is_err());
    }

    #[test]
    fn current_kv_returns_narrowed_view_not_full_buffer() {
        // After 2 appends totalling 3 tokens with cap = 16, current_kv
        // must return a (..., 3, ...) view - not the full padded
        // (..., 16, ...) buffer.
        let mut c = SpecKvCache::new(16);
        c.append(&make_4d(&Device::Cpu, 1), &make_4d(&Device::Cpu, 1))
            .unwrap();
        c.append(&make_4d(&Device::Cpu, 2), &make_4d(&Device::Cpu, 2))
            .unwrap();
        let (k, _) = c.current_kv().unwrap();
        assert_eq!(k.dims()[2], 3, "view must narrow to current_seq_len");
        // The full buffer is still 16.
        assert_eq!(c.k_buffer().unwrap().dims()[2], 16);
    }

    /// The padded append grows its buffers as the plain append does: to the same sizes, with
    /// the same rows.
    #[test]
    fn a_padded_append_grows_as_a_plain_append() {
        let dev = Device::Cpu;
        let mut plain = SpecKvCache::new(4);
        let mut padded = SpecKvCache::new(4);
        let mut at = 0;
        for n in [3, 4, 9, 1] {
            let x = make_4d_pos(&dev, at, n);
            plain.append(&x, &x).unwrap();
            padded.append_padded(&x, &x).unwrap();
            assert_eq!(padded.max_seq_len_padded(), plain.max_seq_len_padded());
            at += n;
        }
        let rows = |c: &SpecKvCache| {
            c.k_buffer()
                .unwrap()
                .narrow(2, 0, at)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(rows(&padded), rows(&plain));
    }
}
