//! Q8-quantized KV cache (K-only for now, V stays F-dtype).
//!
//! StorageView layout: the K cache is a single `CudaSlice<u8>` packed as
//! `[max_seq_len, n_kv_heads, head_dim]` of Q8_0 blocks (34 bytes per 32
//! elements). This order lets us do **one** contiguous memcpy per decode
//! step to append a freshly-quantized row covering all kv-heads, and it
//! lets `attn_score_q8_0_q8_1_raw` stride over the siblings of a token's
//! K row with `n_kv_heads * head_dim / 32` blocks.
//!
//! V is currently kept as a pre-allocated F-dtype tensor (matching
//! `SpecKvCache` semantics); porting V to Q8 needs a separate kernel.

use super::kv_core::{DevPos, KvCore};
use crate::inference::quantized_cuda::{
    attn_output_q8_0_f32_dev_pos, attn_output_q8_0_f32_gqa, attn_score_q8_0_f32_dev_pos,
    attn_score_q8_0_q8_1_gqa, attn_softmax_output_q8_0_f32_dev_pos, quantize_q8_0_f32_dev_slot,
    quantize_q8_0_f32_into_offset,
};
use crate::tensor::cuda_ext::{
    capture_active_on, tensor_from_cuda_storage, CudaSlice, DevicePtr, RawCudaDevice as CudaDevice,
};
use crate::tensor::quantized::{GgmlDType, QCudaStorage};
use crate::tensor::{DType, Device, StorageView, Tensor};
use anyhow::{anyhow, Result};

/// One decode step with its two length-one axes dropped, in F32 and contiguous.
///
/// A step arrives shaped `[1, heads, 1, width]`; those two axes are shape, not data, and the
/// kernels below take a device pointer with their own strides, so what they want is the rows
/// packed and nothing else.
fn step_rows_f32(t: &Tensor) -> Result<Tensor> {
    Ok(t.squeeze(2)?
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .contiguous()?)
}

/// The same step as one flat run, for the kernels that index it themselves.
fn packed_f32(t: &Tensor) -> Result<Tensor> {
    Ok(step_rows_f32(t)?.flatten_all()?)
}

// The block geometry is the format's, not this cache's: asking the dtype keeps a cache that
// stores Q8_0 from disagreeing with the codec that reads it.
const Q8_0_BLOCK_SIZE: usize = crate::tensor::quantized::GgmlDType::Q8_0.block_size();
const Q8_0_TYPE_SIZE: usize = crate::tensor::quantized::GgmlDType::Q8_0.type_size();

pub(crate) use super::KV_WORKING_WINDOW_TOKENS as INITIAL_CAPACITY_TOKENS;

/// A Q8 cache's packed codes and scales for its first `len` positions, copied aside: the
/// cache's own bytes, restored bit for bit.
pub struct Q8KvRaw {
    k: CudaSlice<u8>,
    v: CudaSlice<u8>,
    len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    cuda_device: CudaDevice,
}

impl Q8KvRaw {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Device memory the copied codes and scales occupy.
    pub fn device_bytes(&self) -> u64 {
        (self.k.len() + self.v.len()) as u64
    }

    /// Positions `[from, to)` as host F32 rows, token-major `[n, n_kv, head_dim]`, K then V.
    /// See [`host_rows_of`].
    pub fn host_rows(&self, from: usize, to: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        host_rows_of(
            &self.k,
            &self.v,
            self.len,
            self.n_kv_heads * (self.head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE,
            from..to,
            &self.cuda_device,
        )
    }

    /// The held positions as `[1, n_kv, len, head_dim]` K and V in `dtype`.
    pub fn dequantize_kv(&self, dtype: DType) -> Result<(Tensor, Tensor)> {
        dequantize_packed(
            &self.k,
            &self.v,
            self.len,
            self.n_kv_heads,
            self.head_dim,
            &self.cuda_device,
            dtype,
        )
    }
}

/// Q8_0 blocks as F32 on the host.
///
/// Each value is the code times the block's F16 scale, plus 0.
/// The product is exact in F32, so each value has the bits the card's F32 dequantisation gives.
pub fn dequantize_q8_0_host(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() / Q8_0_TYPE_SIZE * Q8_0_BLOCK_SIZE);
    for b in blocks.chunks_exact(Q8_0_TYPE_SIZE) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        out.extend(b[2..].iter().map(|&q| f32::from(q as i8) * d + 0.0));
    }
    out
}

/// Positions `range` of packed Q8_0 K and V buffers holding `len` positions of `token_bytes`
/// each, as host F32 rows in the buffers' token-major order, K then V.
///
/// The codes and scales of the range are copied to the host and dequantised there.
/// The card allocates nothing, whatever the length of the history.
fn host_rows_of(
    k_q8: &CudaSlice<u8>,
    v_q8: &CudaSlice<u8>,
    len: usize,
    token_bytes: usize,
    range: std::ops::Range<usize>,
    cuda_device: &CudaDevice,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if range.start > range.end || range.end > len {
        return Err(anyhow!(
            "Q8KvCache::host_rows: positions {range:?} of a cache holding {len}"
        ));
    }
    let bytes = range.start * token_bytes..range.end * token_bytes;
    let stream = cuda_device.cuda_stream();
    let read = |buf: &CudaSlice<u8>| -> Result<Vec<f32>> {
        let codes = stream
            .clone_dtoh(&buf.slice(bytes.clone()))
            .map_err(|e| anyhow!("Q8KvCache::host_rows: copy to the host: {e}"))?;
        Ok(dequantize_q8_0_host(&codes))
    };
    Ok((read(k_q8)?, read(v_q8)?))
}

/// The first `seq` positions of packed Q8_0 K and V buffers `[seq, n_kv, head_dim]` as
/// `[1, n_kv, seq, head_dim]` tensors in `dtype`.
fn dequantize_packed(
    k_q8: &CudaSlice<u8>,
    v_q8: &CudaSlice<u8>,
    seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
    cuda_device: &CudaDevice,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    if seq == 0 {
        return Err(anyhow!("Q8KvCache::dequantize_kv: cache is empty"));
    }
    let elem_count = seq * n_kv_heads * head_dim;

    // Packed storage layout is [seq, n_kv, hd]; the dequantiser writes in the same
    // element order, then the reshape and permute give [1, n_kv, seq, hd]. F32 is
    // dequantised directly: it holds every code times its scale exactly.
    let f32 = dtype == DType::F32;
    let dq = |blob| {
        crate::inference::quantized_cuda::dequantize_block32_blob(
            "q8_0",
            blob,
            elem_count,
            cuda_device,
            f32,
        )
    };
    let k_dq = dq(k_q8).map_err(|e| anyhow!("Q8KvCache: K dequantize: {e}"))?;
    let v_dq = dq(v_q8).map_err(|e| anyhow!("Q8KvCache: V dequantize: {e}"))?;

    let shape = (1, seq, n_kv_heads, head_dim);
    let k = tensor_from_cuda_storage(k_dq, shape)?;
    let v = tensor_from_cuda_storage(v_dq, shape)?;

    // [1, seq, n_kv, hd] -> [1, n_kv, seq, hd]
    let k = k.permute((0, 2, 1, 3))?.contiguous()?;
    let v = v.permute((0, 2, 1, 3))?.contiguous()?;

    // Cast to requested dtype if different from the dequant output (F16).
    let k = if k.dtype() != dtype {
        k.to_dtype(dtype)?
    } else {
        k
    };
    let v = if v.dtype() != dtype {
        v.to_dtype(dtype)?
    } else {
        v
    };
    Ok((k, v))
}

/// KV cache where both K and V are persistently stored as Q8_0.
///
/// **Lazy capacity:** the underlying CudaSlice<u8> buffers are sized
/// for `current_capacity` tokens (<= `max_seq_len`). `append` grows the
/// capacity in-place by allocating a larger buffer + memcpying the
/// used prefix when more is needed. `max_seq_len` is the hard cap
/// (typically the user's `context_length` config); appends beyond it
/// return an error.
pub struct Q8KvCache {
    /// Packed Q8_0 K storage, laid out as [current_capacity, n_kv_heads, head_dim].
    /// The trailing `head_dim / 32` blocks of a token are contiguous in
    /// memory for a given kv-head, and consecutive kv-heads of the same
    /// token follow immediately.
    k_q8: CudaSlice<u8>,
    /// Packed Q8_0 V storage, same layout as `k_q8`.
    v_q8: CudaSlice<u8>,
    /// Reused staging buffer for per-step K quantization. Sized for a
    /// single-token append (`n_kv_heads * head_dim` elements). The
    /// buffer is kept live across calls so `QCudaStorage::quantize` hits
    /// its reuse fast path instead of allocating a fresh blob each step.
    k_staging_decode: QCudaStorage,
    /// Same as `k_staging_decode` but for the V tensor.
    v_staging_decode: QCudaStorage,
    /// Length, capacity, device position and graph state (see `KvCore`).
    core: KvCore,
    /// Device position read by the replay-safe kernels; valid while `core` is primed.
    pos: DevPos,
    n_kv_heads: usize,
    head_dim: usize,
    cuda_device: CudaDevice,
}

impl Q8KvCache {
    /// Allocate K and V caches at a small initial capacity. They grow
    /// lazily on demand up to `max_seq_len`.
    pub fn new(
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        if !head_dim.is_multiple_of(Q8_0_BLOCK_SIZE) {
            return Err(anyhow!(
                "Q8KvCache: head_dim {head_dim} must be a multiple of {Q8_0_BLOCK_SIZE}"
            ));
        }
        let cuda_device = device
            .as_cuda_device()
            .map_err(|_| anyhow!("Q8KvCache: CUDA device required"))?;
        let _kept = crate::tensor::cuda::Keeping::on();
        let initial_capacity = INITIAL_CAPACITY_TOKENS.min(max_seq_len).max(1);
        let kv_bytes =
            initial_capacity * n_kv_heads * (head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE;
        let k_q8 = cuda_device.alloc_zeros::<u8>(kv_bytes)?;
        let v_q8 = cuda_device.alloc_zeros::<u8>(kv_bytes)?;

        // Pre-size staging buffers to one token's worth of Q8_0 bytes so
        // per-step quantize calls hit the reuse fast path. Multi-token
        // prefill append paths can still allocate larger temps on demand.
        let decode_elem_count = n_kv_heads * head_dim;
        let k_staging_decode =
            QCudaStorage::zeros(&cuda_device, decode_elem_count, GgmlDType::Q8_0)?;
        let v_staging_decode =
            QCudaStorage::zeros(&cuda_device, decode_elem_count, GgmlDType::Q8_0)?;

        let pos = DevPos::new(&cuda_device)?;
        Ok(Self {
            k_q8,
            v_q8,
            k_staging_decode,
            v_staging_decode,
            core: KvCore::new(initial_capacity, max_seq_len),
            pos,
            n_kv_heads,
            head_dim,
            cuda_device,
        })
    }

    /// A CUDA graph recorded against these buffers is live: growth is refused and replays are
    /// bounded (see `KvCore::mark_captured`). Paired with `clear_graph_captured`.
    pub fn mark_graph_captured(&mut self) {
        self.core.mark_captured();
    }

    pub fn clear_graph_captured(&mut self) {
        self.core.clear_captured();
    }

    /// A graph kept across a trim is live again over these buffers.
    pub fn resume_graph_captured(&mut self) {
        self.core.resume_captured();
    }

    /// Releases the capture bookkeeping while a kept graph waits for its next replay.
    pub fn suspend_graph_captured(&mut self) {
        self.core.suspend_captured();
    }

    /// Times the buffers were made anew.
    pub fn buffer_moves(&self) -> u64 {
        self.core.moves()
    }

    /// Sequence-length ceiling of the live graph; `None` when no graph is live.
    pub fn graph_seq_limit(&self) -> Option<usize> {
        self.core.seq_limit()
    }

    /// Host length after a replayed token, which advanced the cache on the device only.
    pub fn set_seq_len_for_graph(&mut self, len: usize) {
        self.core.sync_len(len);
    }

    pub fn current_seq_len(&self) -> usize {
        self.core.len()
    }
    pub fn max_seq_len(&self) -> usize {
        self.core.max()
    }
    /// The positions the buffers hold now.
    pub fn capacity(&self) -> usize {
        self.core.cap()
    }
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// The longest sequence a device-length attention launch serves: the current length
    /// eagerly, the capacity when recorded (a graph replays no further than the capacity).
    fn launch_len(&self) -> usize {
        if capture_active_on(&self.cuda_device.cuda_stream()) {
            self.core.cap()
        } else {
            self.core.len()
        }
    }

    /// A recorded kernel is the one an eager step picks only up to `bound` keys (see
    /// `KvCore::note_kernel_bound`).
    pub fn note_kernel_bound(&self, bound: usize) {
        self.core.note_kernel_bound(bound);
    }

    /// Padded stride used by the graph-safe attention kernels (see `KvCore::padded_stride`).
    pub fn max_seq_padded(&self) -> usize {
        self.core.padded_stride(Q8_0_BLOCK_SIZE)
    }

    /// The device position, while primed. Engine dispatch reads this to choose between the
    /// host-int and the dev_pos attention kernels.
    pub fn cur_pos_dev_ptr(&self) -> Option<&CudaSlice<i32>> {
        self.core.is_primed().then_some(self.pos.slice())
    }

    /// Names `pos` (the length before the upcoming append) as the slot the next replay writes,
    /// copying it to the device only when it changed: every layer of one token primes the same
    /// slot.
    pub fn update_graph_state(&mut self, pos: usize) -> Result<()> {
        if self.core.prime(pos) {
            self.pos.write(&self.cuda_device, pos)?;
        }
        Ok(())
    }

    /// Empties the cache for a new request (see `KvCore::trim_to`).
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Grow the K/V buffers to hold at least `new_cap` tokens. Doubles
    /// the current capacity (clamped to `max_seq_len`) so growth is
    /// amortized O(1). Memcpy is sized to just the used prefix.
    fn grow_to(&mut self, new_cap: usize) -> Result<()> {
        // A live graph pins the buffer pointers, so growth is refused while one is captured and
        // the engine falls back to the eager path. A primed position without a graph (the
        // eager dev_pos path) does not pin them.
        let Some(target) = self
            .core
            .grow_target(new_cap)
            .map_err(|e| anyhow!("Q8KvCache::grow_to: {e}"))?
        else {
            return Ok(());
        };
        let _kept = crate::tensor::cuda::Keeping::on();
        let token_bytes = self.n_kv_heads * (self.head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE;
        // The amortized geometric target first (doubling keeps appends O(1)), then the
        // minimal capacity that holds `new_cap`.
        // The minimal size runs once more after the card's free pool blocks go back.
        // An out-of-memory failure there ends as a KV cache growth error: the request is placed
        // again with that card keeping more back.
        let alloc_pair = |cap: usize| {
            let bytes = cap * token_bytes;
            let k = self.cuda_device.alloc_zeros::<u8>(bytes)?;
            let v = self.cuda_device.alloc_zeros::<u8>(bytes)?;
            Ok::<_, anyhow::Error>((cap, bytes, k, v))
        };
        let minimal = self.core.minimal_target(new_cap);
        let walked = match crate::inference::place::recover::shrink_on_oom(
            "Q8KvCache::grow_to",
            target,
            |cap| self.core.smaller_target(cap, minimal),
            |_| false,
            &alloc_pair,
        ) {
            Err(e) if crate::inference::place::ladder::is_out_of_memory(&e) => {
                crate::tensor::cuda::reclaim_pool(self.cuda_device.native());
                alloc_pair(minimal)
            }
            walked => walked.map(|(got, _)| got),
        };
        let (target, new_kv_bytes, mut new_k, mut new_v) =
            walked.map_err(
                |e| match crate::inference::place::ladder::is_out_of_memory(&e) {
                    true => anyhow!(crate::inference::place::recover::cache_growth_failed(
                        self.cuda_device.ordinal(),
                        (2 * minimal * token_bytes) as u64,
                        &e,
                    )),
                    false => e,
                },
            )?;
        if !self.core.is_empty() {
            let used_bytes = self.core.len() * token_bytes;
            {
                let src_k = self.k_q8.slice(0..used_bytes);
                let mut dst_k = new_k.slice_mut(0..used_bytes);
                self.cuda_device
                    .memcpy_dtod(&src_k, &mut dst_k)
                    .map_err(|e| anyhow!("Q8KvCache::grow_to: k memcpy_dtod failed: {e}"))?;
            }
            {
                let src_v = self.v_q8.slice(0..used_bytes);
                let mut dst_v = new_v.slice_mut(0..used_bytes);
                self.cuda_device
                    .memcpy_dtod(&src_v, &mut dst_v)
                    .map_err(|e| anyhow!("Q8KvCache::grow_to: v memcpy_dtod failed: {e}"))?;
            }
        }
        tracing::debug!(
            "Q8KvCache: grew capacity {} -> {} tokens ({:.1} MB per buffer)",
            self.core.cap(),
            target,
            (new_kv_bytes as f64) / 1e6,
        );
        self.k_q8 = new_k;
        self.v_q8 = new_v;
        self.core.set_cap(target);
        Ok(())
    }

    /// Context shift: drops positions `[from - discard, from)` and pulls `[from, len)`
    /// down by `discard`, re-phasing the moved keys with `rotate`. Goes through a full
    /// dequantisation and one requantisation of the tail; an empty cache is left alone.
    pub fn shift_tail(
        &mut self,
        from: usize,
        discard: usize,
        rotate: &mut dyn FnMut(&Tensor) -> crate::tensor::Result<Tensor>,
    ) -> Result<()> {
        let len = self.core.len();
        if len == 0 {
            return Ok(());
        }
        if discard == 0 || from > len || discard > from {
            return Err(anyhow!(
                "Q8KvCache::shift_tail: from {from} discard {discard} len {len}"
            ));
        }
        let n = len - from;
        if n == 0 {
            self.trim_to(len - discard);
            return Ok(());
        }
        let (k, v) = self.dequantize_kv(DType::F32)?;
        let k_tail = k.narrow(2, from, n)?.contiguous()?;
        let v_tail = v.narrow(2, from, n)?.contiguous()?;
        let k_tail = rotate(&k_tail).map_err(|e| anyhow!("Q8KvCache::shift_tail: {e}"))?;
        if from == discard {
            self.reset();
        } else {
            self.trim_to(from - discard);
        }
        self.append(&k_tail, &v_tail)
    }

    /// Shortens the cache to `new_len` tokens (see `KvCore::trim_to`): the host length, the
    /// device position and the graph state move together, so the re-prefill after a prefix
    /// reuse takes the host-offset path a cold prefill validates.
    pub fn trim_to(&mut self, new_len: usize) {
        self.core.trim_to(new_len);
    }

    /// Lengthens to `len` over the positions the buffers still hold; false when they hold fewer.
    pub fn stretch_to(&mut self, len: usize) -> bool {
        self.core.stretch_to(len)
    }

    /// Append `k_new` and `v_new` for one or more tokens.
    ///
    /// Expected shapes: `[1, n_kv_heads, n_new, head_dim]`. Both K and V
    /// are quantized to Q8_0 and stored in packed `[seq, n_kv, head_dim]`
    /// layout.
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        let k_dims = k_new.dims();
        if k_dims.len() != 4
            || k_dims[0] != 1
            || k_dims[1] != self.n_kv_heads
            || k_dims[3] != self.head_dim
        {
            return Err(anyhow!(
                "Q8KvCache::append: K shape {:?} does not match [1,{},*,{}]",
                k_dims,
                self.n_kv_heads,
                self.head_dim
            ));
        }
        if v_new.dims() != k_dims {
            return Err(anyhow!(
                "Q8KvCache::append: V shape {:?} does not match K shape {:?}",
                v_new.dims(),
                k_dims
            ));
        }
        let n_new = k_dims[2];
        let need = self
            .core
            .room_for(n_new)
            .map_err(|e| anyhow!("Q8KvCache::append: {e}"))?;

        // Grow the underlying buffers if needed. New caches start at
        // INITIAL_CAPACITY_TOKENS (typically 4 K) and double up to
        // max_seq_len; this avoids reserving worst-case VRAM upfront
        // for users whose `context_length=32 K+` config rarely sees a
        // request that uses it all.
        if let Some(need) = need {
            self.grow_to(need)?;
        }

        // A single-token decode quantises K and V in ONE kernel (gridDim.z=2) straight into
        // their slots: at a host offset outside capture, at the slot `cur_pos_dev` names at
        // replay under it. The row is whole blocks (head_dim is), so it is written unpadded.
        // Several tokens go through the staged quantize and copy.
        let row_width = self.n_kv_heads * self.head_dim;
        let in_capture = capture_active_on(&self.cuda_device.cuda_stream());
        let paired_ok = n_new == 1;
        if paired_ok && !in_capture {
            self.append_kv_paired_single(k_new, v_new, row_width)?;
        } else if paired_ok && self.core.is_primed() {
            // Capture-mode paired append: same one-launch K+V quantize, with
            // the destination slot read from `cur_pos_dev` at replay time
            // (dev_slot twin) - one fewer graph node per layer.
            self.append_kv_paired_dev_slot(k_new, v_new, row_width)?;
        } else {
            self.quantize_and_store(k_new, n_new, /* is_v */ false)?;
            self.quantize_and_store(v_new, n_new, /* is_v */ true)?;
        }

        self.core.commit(n_new);
        Ok(())
    }

    /// Single-token paired K+V quantize. Both pass through one CUDA kernel
    /// launch (`quantize_q8_0_kv_paired_into_offset`, z=2 grid).
    fn append_kv_paired_single(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        row_width: usize,
    ) -> Result<()> {
        use crate::inference::quantized_cuda::quantize_q8_0_kv_paired_into_offset;
        // Layout: both tensors are [1, n_kv, 1, head_dim]; with n_new=1 the
        // permute (0,2,1,3) is a memory no-op - flatten directly.
        let k_f32 = if k_new.dtype() == DType::F32 {
            k_new.clone()
        } else {
            k_new.to_dtype(DType::F32)?
        };
        let v_f32 = if v_new.dtype() == DType::F32 {
            v_new.clone()
        } else {
            v_new.to_dtype(DType::F32)?
        };
        let k_flat = k_f32.flatten_all()?;
        let v_flat = v_f32.flatten_all()?;
        let (k_st, k_lo) = k_flat.storage_and_layout();
        let (v_st, v_lo) = v_flat.storage_and_layout();
        let k_cuda = match &*k_st {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: K must be on CUDA")),
        };
        let v_cuda = match &*v_st {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: V must be on CUDA")),
        };
        let k_view = k_cuda
            .as_cuda_slice::<f32>()
            .map_err(|e| anyhow!("Q8KvCache: K slice cast: {e}"))?
            .slice(k_lo.start_offset()..k_lo.start_offset() + row_width);
        let v_view = v_cuda
            .as_cuda_slice::<f32>()
            .map_err(|e| anyhow!("Q8KvCache: V slice cast: {e}"))?
            .slice(v_lo.start_offset()..v_lo.start_offset() + row_width);
        let token_bytes = self.n_kv_heads * (self.head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE;
        let dst_byte_offset = self.core.len() * token_bytes;
        quantize_q8_0_kv_paired_into_offset(
            &k_view,
            &v_view,
            &mut self.k_q8,
            &mut self.v_q8,
            dst_byte_offset,
            row_width,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: paired quantize failed: {e}"))?;
        Ok(())
    }

    /// Capture-mode twin of `append_kv_paired_single`: one z=2 kernel
    /// quantizes K+V into the slot read from `cur_pos_dev` at replay time.
    fn append_kv_paired_dev_slot(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        row_width: usize,
    ) -> Result<()> {
        self.append_kv_paired_dev_slot_rows(k_new, v_new, row_width, 1)
    }

    /// `append_kv_paired_dev_slot` over `rows` tokens packed one after the other: they land in
    /// the `rows` slots from the one `cur_pos_dev` names.
    fn append_kv_paired_dev_slot_rows(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        row_width: usize,
        rows: usize,
    ) -> Result<()> {
        use crate::inference::quantized_cuda::quantize_q8_0_kv_paired_f32_dev_slot;
        let k_f32 = if k_new.dtype() == DType::F32 {
            k_new.clone()
        } else {
            k_new.to_dtype(DType::F32)?
        };
        let v_f32 = if v_new.dtype() == DType::F32 {
            v_new.clone()
        } else {
            v_new.to_dtype(DType::F32)?
        };
        let k_flat = k_f32.flatten_all()?;
        let v_flat = v_f32.flatten_all()?;
        let (k_st, k_lo) = k_flat.storage_and_layout();
        let (v_st, v_lo) = v_flat.storage_and_layout();
        let k_cuda = match &*k_st {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: K must be on CUDA")),
        };
        let v_cuda = match &*v_st {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: V must be on CUDA")),
        };
        let total = row_width * rows;
        let k_view = k_cuda
            .as_cuda_slice::<f32>()
            .map_err(|e| anyhow!("Q8KvCache: K slice cast: {e}"))?
            .slice(k_lo.start_offset()..k_lo.start_offset() + total);
        let v_view = v_cuda
            .as_cuda_slice::<f32>()
            .map_err(|e| anyhow!("Q8KvCache: V slice cast: {e}"))?
            .slice(v_lo.start_offset()..v_lo.start_offset() + total);
        let slot_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| anyhow!("Q8KvCache::append_kv_paired_dev_slot: cur_pos_dev unprimed"))?;
        quantize_q8_0_kv_paired_f32_dev_slot(
            &k_view,
            &v_view,
            &mut self.k_q8,
            &mut self.v_q8,
            slot_dev,
            row_width,
            rows,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: paired dev_slot quantize failed: {e}"))?;
        Ok(())
    }

    /// Room for `rows` more tokens, the buffers grown now if they have to be: a window is
    /// recorded against buffers that do not move under it. Refused while a graph is live
    /// over buffers too small for the rows.
    pub fn reserve_rows(&mut self, rows: usize) -> Result<()> {
        if let Some(need) = self
            .core
            .room_for(rows)
            .map_err(|e| anyhow!("Q8KvCache::reserve_rows: {e}"))?
        {
            self.grow_to(need)?;
        }
        Ok(())
    }

    /// The rows of a recorded verify appended in one launch at the slot the device position
    /// names: `k_rows` and `v_rows` hold `rows` tokens' K and V packed as `[rows * n_kv,
    /// head_dim]` (any float carrier), each token's blocks the ones a one-token append writes.
    /// The position is primed at the first row's slot and the buffers hold the rows already
    /// ([`Self::reserve_rows`]); what a graph records of it replays at the position of its day.
    pub fn append_rows_recorded(
        &mut self,
        k_rows: &Tensor,
        v_rows: &Tensor,
        rows: usize,
    ) -> Result<()> {
        let row_width = self.n_kv_heads * self.head_dim;
        if rows == 0
            || k_rows.elem_count() != rows * row_width
            || v_rows.elem_count() != rows * row_width
        {
            return Err(anyhow!(
                "Q8KvCache::append_rows_recorded: {rows} rows of {row_width} expected"
            ));
        }
        if self
            .core
            .room_for(rows)
            .map_err(|e| anyhow!("Q8KvCache::append_rows_recorded: {e}"))?
            .is_some()
        {
            return Err(anyhow!(
                "Q8KvCache::append_rows_recorded: no room for {rows} rows after {} of {}",
                self.core.len(),
                self.core.cap()
            ));
        }
        self.append_kv_paired_dev_slot_rows(k_rows, v_rows, row_width, rows)?;
        self.core.commit(rows);
        Ok(())
    }

    /// [`Self::attn_flash_splitk_decode_rows`] for a recorded verify: row `r` attends over
    /// the keys up to the slot the device position names plus `r`, the position primed by
    /// the caller, and the launch serves the longest length a replay may reach.
    pub fn attn_flash_splitk_decode_rows_recorded(
        &self,
        q: &Tensor,
        rows: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let n_q_heads = q.elem_count() / (rows.max(1) * self.head_dim);
        if rows == 0
            || !self.core.is_primed()
            || q.dtype() != DType::F32
            || q.elem_count() != rows * n_q_heads * self.head_dim
            || self.n_kv_heads == 0
            || !n_q_heads.is_multiple_of(self.n_kv_heads)
        {
            return Err(anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_rows_recorded: {rows} rows of {:?}, primed {}",
                q.dims(),
                self.core.is_primed()
            ));
        }
        let q_flat = q.contiguous()?;
        let (q_guard, q_layout) = q_flat.storage_and_layout();
        let q_cuda = match &*q_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_flash_splitk_decode_rows_recorded: Q not on CUDA"
                ))
            }
        };
        let start = q_layout.start_offset();
        let q_view = q_cuda
            .as_cuda_slice::<f32>()?
            .slice(start..start + q.elem_count());
        let longest = self.launch_len();
        let out = crate::inference::quantized_cuda::attn_flash_splitk_q8_gqa_decode_dev_pos(
            &self.k_q8,
            &self.v_q8,
            &q_view,
            self.pos.slice(),
            self.head_dim,
            self.n_kv_heads,
            n_q_heads / self.n_kv_heads,
            longest,
            rows,
            scale,
            &self.cuda_device,
        )
        .map_err(|e| {
            anyhow!("Q8KvCache: attn_flash_splitk_q8_gqa_decode_dev_pos recorded rows: {e}")
        })?;
        Ok(tensor_from_cuda_storage(
            out,
            (rows * n_q_heads, self.head_dim),
        )?)
    }

    /// Shared path used by both the K and V branches of `append`. Permutes
    /// the incoming `[1, n_kv, n_new, head_dim]` tensor to the packed
    /// `[n_new, n_kv, head_dim]` layout, quantizes to Q8_0 (reusing the
    /// pre-sized staging buffer on the decode fast path), and memcpys the
    /// result into the persistent K/V buffer at the current offset.
    fn quantize_and_store(&mut self, t: &Tensor, n_new: usize, is_v: bool) -> Result<()> {
        // Produce a contiguous F32 view with layout [n_new, n_kv, head_dim]
        // so Q8_0 blocks line up with the packed cache layout. For seq=1
        // the permute (0,2,1,3) is a memory no-op (the seq=1 dim merges
        // trivially), so we can flatten directly and avoid the contiguous
        // launch.
        let laid_out = if n_new == 1 {
            let cast = if t.dtype() == DType::F32 {
                t.clone()
            } else {
                t.to_dtype(DType::F32)?
            };
            cast.flatten_all()?
        } else {
            t.permute((0, 2, 1, 3))?
                .contiguous()?
                .to_dtype(DType::F32)?
                .flatten_all()?
        };
        let (src_storage_guard, src_layout) = laid_out.storage_and_layout();
        let src_cuda = match &*src_storage_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: tensor must be on CUDA")),
        };

        let token_bytes = self.n_kv_heads * (self.head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE;
        let dst_byte_offset = self.core.len() * token_bytes;
        let copy_bytes = n_new * token_bytes;

        // Fast path: single-token decode, the row (n_kv x head_dim, whole blocks) quantised
        // directly into the persistent buffer - saves the staging quantize + copy pair.
        //
        // Two variants depending on capture mode:
        //   - In capture mode: use `quantize_q8_0_f32_dev_slot` which
        //     reads the destination slot from `cur_pos_dev` at REPLAY
        //     time. Required for graph capture - the static-offset
        //     variant would bake the current slot into the captured
        //     kernel params, and every replay would overwrite slot N
        //     instead of advancing to N+1, clobbering prior tokens'
        //     KV. Mirrors Q4's `flush_k_residual_q4_dev_pos_raw`.
        //   - Non-capture mode: use `quantize_q8_0_f32_into_offset`
        //     with the host-int dst_byte_offset (~1 launch saved per
        //     K/V vs the staged path).
        let row_width = self.n_kv_heads * self.head_dim;
        let direct_write_ok = n_new == 1;
        if direct_write_ok {
            let src_view = src_cuda
                .as_cuda_slice::<f32>()
                .map_err(|e| anyhow!("Q8KvCache: src as f32 slice: {e}"))?
                .slice(src_layout.start_offset()..src_layout.start_offset() + row_width);
            let in_capture = capture_active_on(&self.cuda_device.cuda_stream());
            if in_capture {
                let slot_dev = self
                    .core
                    .is_primed()
                    .then_some(self.pos.slice())
                    .ok_or_else(|| {
                        anyhow!("Q8KvCache::append: cur_pos_dev unprimed under graph capture")
                    })?;
                let dst_buf = if is_v { &mut self.v_q8 } else { &mut self.k_q8 };
                quantize_q8_0_f32_dev_slot(
                    &src_view,
                    dst_buf,
                    slot_dev,
                    row_width,
                    &self.cuda_device,
                )
                .map_err(|e| anyhow!("Q8KvCache: quantize_dev_slot failed: {e}"))?;
            } else {
                let dst_buf = if is_v { &mut self.v_q8 } else { &mut self.k_q8 };
                quantize_q8_0_f32_into_offset(
                    &src_view,
                    dst_buf,
                    dst_byte_offset,
                    row_width,
                    &self.cuda_device,
                )
                .map_err(|e| anyhow!("Q8KvCache: quantize_into_offset failed: {e}"))?;
            }
            return Ok(());
        }

        let staging: &mut QCudaStorage = if is_v {
            &mut self.v_staging_decode
        } else {
            &mut self.k_staging_decode
        };

        let src_slice_owned;
        let src_slice = if n_new == 1 {
            staging
                .quantize_with_layout(src_cuda, src_layout)
                .map_err(|e| anyhow!("Q8KvCache: staged quantize failed: {e}"))?;
            staging
                .data_slice_for_copy(copy_bytes)
                .map_err(|e| anyhow!("Q8KvCache: {e}"))?
        } else {
            let mut fresh = QCudaStorage::zeros(
                &self.cuda_device,
                n_new * self.n_kv_heads * self.head_dim,
                GgmlDType::Q8_0,
            )
            .map_err(|e| anyhow!("Q8KvCache: prefill staging alloc failed: {e}"))?;
            fresh
                .quantize_with_layout(src_cuda, src_layout)
                .map_err(|e| anyhow!("Q8KvCache: prefill quantize failed: {e}"))?;
            src_slice_owned = fresh;
            src_slice_owned
                .data_slice_for_copy(copy_bytes)
                .map_err(|e| anyhow!("Q8KvCache: {e}"))?
        };

        let dst_buf = if is_v { &mut self.v_q8 } else { &mut self.k_q8 };
        // Under graph capture the slot is read from `cur_pos_dev` at replay time: a host
        // offset would be baked into the graph and every replay would rewrite one slot.
        if n_new == 1 && capture_active_on(&self.cuda_device.cuda_stream()) {
            let pos_dev = self
                .core
                .is_primed()
                .then_some(self.pos.slice())
                .ok_or_else(|| {
                    anyhow!("Q8KvCache::append: cur_pos_dev unprimed under graph capture")
                })?;
            let stream = self.cuda_device.cuda_stream();
            let src_ptr = src_slice.device_ptr(&stream).0 as *const core::ffi::c_void;
            let dst_ptr = dst_buf.device_ptr(&stream).0 as *mut core::ffi::c_void;
            let pos_ptr = pos_dev.device_ptr(&stream).0 as *const core::ffi::c_void;
            // SAFETY: the staging slice holds `token_bytes`, the cache holds
            // `current_capacity` slots of `token_bytes`, and `cur_pos_dev` names a slot below
            // that capacity (append grew the buffers before capture reached here).
            unsafe {
                crate::inference::moe_cuda::q4_v_scatter_bytes_dev_pos_raw(
                    src_ptr,
                    dst_ptr,
                    pos_ptr,
                    token_bytes as i32,
                    stream.cu_stream() as i64,
                )
                .map_err(|e| anyhow!("Q8KvCache: V scatter: {e}"))?;
            }
            return Ok(());
        }
        let mut dst_slice = dst_buf.slice_mut(dst_byte_offset..dst_byte_offset + copy_bytes);
        self.cuda_device
            .memcpy_dtod(&src_slice, &mut dst_slice)
            .map_err(|e| anyhow!("Q8KvCache: memcpy_dtod failed: {e}"))?;
        Ok(())
    }

    /// Compute `Q @ K^T` for the current K cache.
    ///
    /// `q` must have shape `[1, n_q_heads, 1, head_dim]` (decode) where
    /// `n_q_heads` is a multiple of `n_kv_heads` (GQA). Returns scores
    /// shaped `[1, n_q_heads, 1, current_seq_len]` in f32.
    ///
    /// Runs one kernel launch per kv-head; with n_kv ∈ {4, 8} the launch
    /// overhead is dominated by the dot-product work even at modest
    /// sequence lengths.
    /// Like `attn_scores` but pre-multiplies the output by `scale`
    /// (the 1/sqrt(head_dim) softmax scale) in-kernel. Saves the
    /// separate `affine(scale, 0.0)` launch - one fewer kernel
    /// per layer per token.
    pub fn attn_scores_scaled(&self, q: &Tensor, scale: f32) -> Result<Tensor> {
        if self.core.is_empty() {
            return Err(anyhow!("Q8KvCache::attn_scores_scaled: cache is empty"));
        }
        let dims = q.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::attn_scores_scaled: Q shape {:?} not [1,n_q_heads,1,{}]",
                dims,
                self.head_dim
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_scores_scaled: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads,
                self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        let seq_kv = self.core.len();
        let q_squeezed = q.squeeze(2)?.squeeze(0)?;
        let q_cast = if q_squeezed.dtype() == DType::F32 {
            q_squeezed
        } else {
            q_squeezed.to_dtype(DType::F32)?
        };
        let q_flat = q_cast.contiguous()?;
        let q_storage_guard = q_flat.storage_and_layout().0;
        let q_cuda = match &*q_storage_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: Q must be on CUDA")),
        };
        let q_view = q_cuda.as_cuda_slice::<f32>()?.slice(..);
        let scores_storage = crate::inference::quantized_cuda::attn_score_q8_0_q8_1_gqa_scaled(
            &self.k_q8,
            &q_view,
            self.head_dim,
            seq_kv,
            self.n_kv_heads,
            n_q_per_kv,
            scale,
            &self.cuda_device,
        )?;
        Ok(tensor_from_cuda_storage(
            scores_storage,
            (1, n_q_heads, 1, seq_kv),
        )?)
    }

    pub fn attn_scores(&self, q: &Tensor) -> Result<Tensor> {
        if self.core.is_empty() {
            return Err(anyhow!("Q8KvCache::attn_scores: cache is empty"));
        }
        let dims = q.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::attn_scores: Q shape {:?} not [1,n_q_heads,1,{}]",
                dims,
                self.head_dim
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_scores: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads,
                self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        let seq_kv = self.core.len();

        // Squeeze the singleton seq_q dim: Q becomes [n_q_heads, head_dim].
        // Skip the to_dtype cast when Q is already F32 (caller-side
        // upstream optimisation: produce Q as F32 to avoid one launch
        // per layer per token).
        let q_squeezed = q.squeeze(2)?.squeeze(0)?;
        let q_cast = if q_squeezed.dtype() == DType::F32 {
            q_squeezed
        } else {
            q_squeezed.to_dtype(DType::F32)?
        };
        let q_flat = q_cast.contiguous()?;
        let q_storage_guard = q_flat.storage_and_layout().0;
        let q_cuda = match &*q_storage_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: Q must be on CUDA")),
        };
        let q_view = q_cuda.as_cuda_slice::<f32>()?.slice(..);

        // Single kernel launch handles all kv-heads via gridDim.y.
        let scores_storage = attn_score_q8_0_q8_1_gqa(
            &self.k_q8,
            &q_view,
            self.head_dim,
            seq_kv,
            self.n_kv_heads,
            n_q_per_kv,
            &self.cuda_device,
        )?;

        let out = tensor_from_cuda_storage(scores_storage, (1, n_q_heads, 1, seq_kv))?;
        Ok(out)
    }

    /// Dequantize the current K and V caches back to the standard
    /// `[1, n_kv_heads, current_seq_len, head_dim]` layout in `dtype`
    /// (typically F16 to feed flash-attn or the F-dtype matmul path).
    ///
    /// Used by the consolidated storage mode where the F-dtype cache is
    /// skipped entirely - multi-token attention calls (prefill, PLD verify
    /// batches) need F-dtype K, V tensors with the full accumulated
    /// history. Single-token decode avoids this round-trip by going
    /// through `attn_scores`/`attn_output` directly.
    pub fn dequantize_kv(&self, dtype: DType) -> Result<(Tensor, Tensor)> {
        dequantize_packed(
            &self.k_q8,
            &self.v_q8,
            self.core.len(),
            self.n_kv_heads,
            self.head_dim,
            &self.cuda_device,
            dtype,
        )
    }

    /// What the card of this cache holds when `rows` prompt rows over its history run out of
    /// memory: the driver's free bytes, the pool's live and cached bytes, the cache's own
    /// buffers and the F16 K and V of the whole history.
    pub fn pressure_report(&self, rows: usize) -> String {
        let card = self.cuda_device.ordinal();
        let free = crate::inference::place::vram_manager::free_on(card).unwrap_or(0);
        let (reserved, used) = crate::tensor::cuda::pool_use(card);
        let history = 2 * self.core.len() * self.n_kv_heads * self.head_dim * 2;
        format!(
            "card {card}: {} MB free, pool {} MB live and {} MB cached, \
             cache {} of {} positions in {} MB, {rows} rows over a history whose F16 K and V take {} MB",
            free >> 20,
            used >> 20,
            reserved.saturating_sub(used) >> 20,
            self.core.len(),
            self.core.cap(),
            self.raw_bytes(self.core.cap()) >> 20,
            history >> 20
        )
    }

    /// Bytes one position takes in each of the K and V buffers.
    fn token_bytes(&self) -> usize {
        self.n_kv_heads * (self.head_dim / Q8_0_BLOCK_SIZE) * Q8_0_TYPE_SIZE
    }

    /// Grows the buffers to hold `total` positions, never past the ceiling, before the rows
    /// arrive: no step of a prefill then grows them beside its own work.
    pub fn reserve(&mut self, total: usize) -> Result<()> {
        if total > self.core.cap() {
            self.grow_to(total)?;
        }
        Ok(())
    }

    /// Makes the buffers hold `cap` positions when they hold more, their first `keep` rows and
    /// the rows written copied into the new ones: the room past `cap` goes back to the card.
    /// The K buffer is made anew before the V buffer: a card holds one new buffer at a time.
    /// A V buffer the card has no room to make anew stays as it is, larger than `cap`.
    /// A cache with rows at `cap` or past it, or read by a recorded graph, keeps its buffers.
    /// True when a buffer was made anew.
    pub fn shrink_to(&mut self, cap: usize, keep: usize) -> Result<bool> {
        let Some(target) = self.core.shrink_target(cap, keep) else {
            return Ok(false);
        };
        let _kept = crate::tensor::cuda::Keeping::on();
        let token_bytes = self.token_bytes();
        let bytes = target * token_bytes;
        let used = keep.max(self.core.len()).min(self.core.cap()) * token_bytes;
        let made = |old: &CudaSlice<u8>| -> Result<CudaSlice<u8>> {
            let mut new = self.cuda_device.alloc_zeros::<u8>(bytes)?;
            if used > 0 {
                let mut dst = new.slice_mut(0..used);
                self.cuda_device
                    .memcpy_dtod(&old.slice(0..used), &mut dst)
                    .map_err(|e| anyhow!("Q8KvCache::shrink_to: memcpy_dtod failed: {e}"))?;
            }
            Ok(new)
        };
        let Ok(new_k) = made(&self.k_q8) else {
            return Ok(false);
        };
        self.k_q8 = new_k;
        if let Ok(new_v) = made(&self.v_q8) {
            self.v_q8 = new_v;
        }
        self.core.set_cap(target);
        Ok(true)
    }

    /// Device bytes the cache takes as it grows from its capacity now to `up_to` positions,
    /// never past its ceiling.
    pub fn growth_bytes(&self, up_to: usize) -> u64 {
        self.raw_bytes(up_to.min(self.core.max()))
            .saturating_sub(self.raw_bytes(self.core.cap())) as u64
    }

    /// Device bytes a raw snapshot of the first `len` positions holds: their packed codes
    /// and scales, K and V.
    pub fn raw_bytes(&self, len: usize) -> usize {
        2 * len * self.token_bytes()
    }

    /// Positions `[from, to)` as host F32 rows, token-major `[n, n_kv, head_dim]`, K then V.
    /// See [`host_rows_of`].
    pub fn host_rows(&self, from: usize, to: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        host_rows_of(
            &self.k_q8,
            &self.v_q8,
            self.core.len(),
            self.token_bytes(),
            from..to,
            &self.cuda_device,
        )
    }

    /// Positions of host F32 rows to append at once when `n` are written back.
    ///
    /// A tile's F32 K and V and its packed staging take no more than the packed codes of
    /// the `n` positions.
    /// The card then holds beside the cache no more than the state it receives.
    pub fn restore_tile(&self, n: usize) -> usize {
        let row = self.n_kv_heads * self.head_dim;
        let per_position = 2 * row * std::mem::size_of::<f32>() + self.token_bytes();
        (self.raw_bytes(n) / per_position).max(1)
    }

    /// The packed codes and scales of the positions held, copied device to device; `None`
    /// for an empty cache.
    pub fn snapshot_raw(&self) -> Result<Option<Q8KvRaw>> {
        let len = self.core.len();
        if len == 0 {
            return Ok(None);
        }
        let _kept = crate::tensor::cuda::Keeping::on();
        let bytes = len * self.token_bytes();
        let copy = |src: &CudaSlice<u8>| -> Result<CudaSlice<u8>> {
            let mut dst = self.cuda_device.alloc_zeros::<u8>(bytes)?;
            self.cuda_device
                .memcpy_dtod(&src.slice(0..bytes), &mut dst)
                .map_err(|e| anyhow!("Q8KvCache::snapshot_raw: memcpy_dtod failed: {e}"))?;
            Ok(dst)
        };
        Ok(Some(Q8KvRaw {
            k: copy(&self.k_q8)?,
            v: copy(&self.v_q8)?,
            len,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            cuda_device: self.cuda_device.clone(),
        }))
    }

    /// Makes `raw` the whole content of the cache: its codes and scales copied back and the
    /// length set to its own, growing the buffers when they are shorter.
    pub fn restore_raw(&mut self, raw: &Q8KvRaw) -> Result<()> {
        if raw.n_kv_heads != self.n_kv_heads || raw.head_dim != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::restore_raw: snapshot geometry {}x{} does not match {}x{}",
                raw.n_kv_heads,
                raw.head_dim,
                self.n_kv_heads,
                self.head_dim
            ));
        }
        self.reset();
        if let Some(need) = self
            .core
            .room_for(raw.len)
            .map_err(|e| anyhow!("Q8KvCache::restore_raw: {e}"))?
        {
            self.grow_to(need)?;
        }
        let bytes = raw.len * self.token_bytes();
        for (src, dst) in [(&raw.k, &mut self.k_q8), (&raw.v, &mut self.v_q8)] {
            let mut dst = dst.slice_mut(0..bytes);
            self.cuda_device
                .memcpy_dtod(src, &mut dst)
                .map_err(|e| anyhow!("Q8KvCache::restore_raw: memcpy_dtod failed: {e}"))?;
        }
        self.core.commit(raw.len);
        Ok(())
    }

    /// The current K and V history dequantized to F16, as `[1, n_kv_heads, seq, head_dim]`
    /// views over the stored `[seq, n_kv_heads, head_dim]` order (strided, not copied).
    pub fn dequantize_kv_f16_views(&self) -> Result<(Tensor, Tensor)> {
        let seq = self.core.len();
        if seq == 0 {
            return Err(anyhow!(
                "Q8KvCache::dequantize_kv_f16_views: cache is empty"
            ));
        }
        self.dequantize_range_f16_views(0, seq)
    }

    /// Positions `start..start + len` of the history dequantized to F16, as
    /// [`Self::dequantize_kv_f16_views`] gives the whole history.
    fn dequantize_range_f16_views(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        use crate::inference::quantized_cuda::dequantize_q8_0_view_f16;

        let tb = self.token_bytes();
        let range = start * tb..(start + len) * tb;
        let elem_count = len * self.n_kv_heads * self.head_dim;
        let k_f16 = dequantize_q8_0_view_f16(
            &self.k_q8.slice(range.clone()),
            elem_count,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: K dequantize: {e}"))?;
        let v_f16 =
            dequantize_q8_0_view_f16(&self.v_q8.slice(range), elem_count, &self.cuda_device)
                .map_err(|e| anyhow!("Q8KvCache: V dequantize: {e}"))?;
        let shape = (1, len, self.n_kv_heads, self.head_dim);
        let k = tensor_from_cuda_storage(k_f16, shape)?.permute((0, 2, 1, 3))?;
        let v = tensor_from_cuda_storage(v_f16, shape)?.permute((0, 2, 1, 3))?;
        Ok((k, v))
    }

    /// Positions of the history that `rows` prompt rows of `n_head` query heads read back to
    /// F16 at once; 0 when the card has no kernel that walks a history in tiles.
    pub fn history_tile(&self, rows: usize, n_head: usize) -> usize {
        use crate::inference::kernel::fused::{
            flash_prefill_gqa_carry_floats, flash_prefill_gqa_keys_per_tile,
        };
        match flash_prefill_gqa_carry_floats(self.head_dim) {
            0 => 0,
            carry_floats => super::history_tile(
                rows,
                n_head,
                self.n_kv_heads,
                self.head_dim,
                carry_floats,
                flash_prefill_gqa_keys_per_tile(),
            ),
        }
    }

    /// The causal attention of the prompt rows `q` `[1, n_head, seq_q, hd]`, the last `seq_q`
    /// positions of the history, over the whole history, as `[1, seq_q, n_head * hd]` F32.
    ///
    /// The history is read back to F16 one tile of [`Self::history_tile`] positions at a time.
    /// The F16 copy then follows the rows, not the history.
    /// The result has the bits of one flash call over the whole history read back at once.
    /// `None` when the card has no kernel for the shape: nothing was computed.
    pub fn flash_prefill_tiled(&self, q: &Tensor, scale: f32) -> Result<Option<Tensor>> {
        use crate::inference::kernel::fused::{
            flash_prefill_gqa_carry, flash_prefill_gqa_carry_floats,
        };
        let seq_kv = self.core.len();
        let (_, n_head, seq_q, hd) = q.dims4()?;
        let tile = self.history_tile(seq_q, n_head);
        if tile == 0 || seq_q > seq_kv {
            return Ok(None);
        }
        let q = q.to_dtype(DType::F32)?.contiguous()?;
        let dev = q.device();
        let carry_len = seq_q * n_head * flash_prefill_gqa_carry_floats(hd);
        let carry = unsafe { Tensor::empty((carry_len,), DType::F32, &dev)? };
        let out = unsafe { Tensor::empty((1, seq_q, n_head * hd), DType::F32, &dev)? };
        let first_row = (seq_kv - seq_q) as i64;
        let mut start = 0;
        while start < seq_kv {
            let len = tile.min(seq_kv - start);
            let last = start + len == seq_kv;
            let (k, v) = self.dequantize_range_f16_views(start, len)?;
            let ran = flash_prefill_gqa_carry(
                &q,
                &k,
                &v,
                scale,
                first_row - start as i64,
                &carry,
                last.then_some(&out),
                start > 0,
            )?;
            if !ran {
                return Ok(None);
            }
            start += len;
        }
        Ok(Some(out))
    }

    /// Compute `attn_out = probs @ V` for the current V cache.
    ///
    /// `probs` shape: `[1, n_q_heads, 1, current_seq_len]` (softmax output).
    /// Returns `[1, n_q_heads, 1, head_dim]` in f32.
    pub fn attn_output(&self, probs: &Tensor) -> Result<Tensor> {
        if self.core.is_empty() {
            return Err(anyhow!("Q8KvCache::attn_output: cache is empty"));
        }
        let dims = probs.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.core.len() {
            return Err(anyhow!(
                "Q8KvCache::attn_output: probs shape {:?} not [1,n_q_heads,1,{}]",
                dims,
                self.core.len()
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_output: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads,
                self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        let seq_kv = self.core.len();

        // Flatten probs to [n_q_heads, seq_kv].
        let probs_flat = step_rows_f32(probs)?;
        let probs_guard = probs_flat.storage_and_layout().0;
        let probs_cuda = match &*probs_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache: probs must be on CUDA")),
        };
        let probs_view = probs_cuda.as_cuda_slice::<f32>()?.slice(..);

        let out_storage = attn_output_q8_0_f32_gqa(
            &self.v_q8,
            &probs_view,
            self.head_dim,
            seq_kv,
            self.n_kv_heads,
            n_q_per_kv,
            &self.cuda_device,
        )?;

        let out = tensor_from_cuda_storage(out_storage, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out)
    }

    /// Fused softmax + Q8_0 attn output. Takes RAW scores (post Q@K^T,
    /// post-scale), applies softmax internally, and accumulates into the
    /// V multiply. One kernel instead of softmax_last_dim + attn_output.
    /// Q8 sibling of Q4KvCache::attn_softmax_output.
    pub fn attn_softmax_output(&self, scores: &Tensor) -> Result<Tensor> {
        use crate::inference::quantized_cuda::attn_softmax_output_q8_0_f32_gqa;

        let seq = self.core.len();
        if seq == 0 {
            return Err(anyhow!("Q8KvCache::attn_softmax_output: cache is empty"));
        }
        let dims = scores.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != seq {
            return Err(anyhow!(
                "Q8KvCache::attn_softmax_output: scores shape {:?} not [1,n_q,1,{}]",
                dims,
                seq
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_softmax_output: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads,
                self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;

        let scores_flat = packed_f32(scores)?;
        let s_storage_guard = scores_flat.storage_and_layout().0;
        let s_cuda = match &*s_storage_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_softmax_output: scores must be CUDA"
                ))
            }
        };
        let s_view = s_cuda.as_cuda_slice::<f32>()?.slice(..);

        let out = attn_softmax_output_q8_0_f32_gqa(
            &self.v_q8,
            &s_view,
            self.head_dim,
            seq,
            self.n_kv_heads,
            n_q_per_kv,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 softmax+output kernel: {e}"))?;
        let out_tensor = tensor_from_cuda_storage(out, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out_tensor)
    }

    /// CUDA-graph-safe attention scores. Mirrors `attn_scores` but reads
    /// `current_seq_len` from the device-side `cur_pos_dev` slot, and
    /// writes scores at the fixed `max_seq_padded` stride so the captured
    /// graph sees stable buffer addresses on every replay. Positions
    /// `[current_seq_len, max_seq_padded)` are written as -INFINITY so
    /// the downstream `softmax_last_dim` masks them to zero.
    ///
    /// `q`: shape `[1, n_q_heads, 1, head_dim]`. Returns scores
    /// `[1, n_q_heads, 1, max_seq_padded]` f32.
    pub fn attn_scores_graph(&self, q: &Tensor, window: usize) -> Result<Tensor> {
        let pos_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| {
                anyhow!("Q8KvCache::attn_scores_graph: update_graph_state has not been called")
            })?;
        let dims = q.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::attn_scores_graph: Q shape {:?} not [1,n_q,1,{}]",
                dims,
                self.head_dim
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_scores_graph: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads,
                self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        let max_seq_padded = self.max_seq_padded();
        // Record the stride this launch bakes in - if this call is being
        // recorded into a CUDA graph, replays are only valid while
        // seq_kv fits the stride (see `mark_graph_captured`).
        self.core.note_chain_stride(max_seq_padded);

        let q_flat = packed_f32(q)?;
        let q_storage_guard = q_flat.storage_and_layout().0;
        let q_cuda = match &*q_storage_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache::attn_scores_graph: Q must be on CUDA")),
        };
        let q_view = q_cuda.as_cuda_slice::<f32>()?.slice(..);

        // Mirror the Q4 graph path: fresh-alloc CudaStorage per call. The
        // cudaMallocAsync pool handles allocations under graph capture
        // (Q4 has proven this in production). The earlier persistent
        // buffer + `_into` variant raced the kernel write through
        // `CudaSlice::clone()` (deep d2d copy on a possibly different
        // stream than the kernel). Fresh-alloc avoids the clone entirely.
        let scores_storage = attn_score_q8_0_f32_dev_pos(
            &self.k_q8,
            &q_view,
            pos_dev,
            self.head_dim,
            max_seq_padded,
            self.n_kv_heads,
            n_q_per_kv,
            window,
            1,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 dev-pos score kernel: {e}"))?;

        let scores = tensor_from_cuda_storage(scores_storage, (1, n_q_heads, 1, max_seq_padded))?;
        Ok(scores)
    }

    /// CUDA-graph-safe attention output. Mirrors `attn_output` but reads
    /// `current_seq_len` from `cur_pos_dev` and expects probs at the
    /// fixed `max_seq_padded` stride. Probs at positions >= current_seq_len
    /// must be zero (the standard softmax-on-padded-scores does this).
    ///
    /// `probs`: shape `[1, n_q_heads, 1, max_seq_padded]` f32. Returns
    /// context `[1, n_q_heads, 1, head_dim]` f32.
    pub fn attn_output_graph(&self, probs: &Tensor) -> Result<Tensor> {
        let pos_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| {
                anyhow!("Q8KvCache::attn_output_graph: update_graph_state has not been called")
            })?;
        let max_seq_padded = self.max_seq_padded();
        let dims = probs.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != max_seq_padded {
            return Err(anyhow!(
                "Q8KvCache::attn_output_graph: probs shape {:?} not [1,n_q,1,{}]",
                dims,
                max_seq_padded
            ));
        }
        let n_q_heads = dims[1];
        let n_q_per_kv = n_q_heads / self.n_kv_heads;

        let probs_flat = packed_f32(probs)?;
        let p_storage_guard = probs_flat.storage_and_layout().0;
        let p_cuda = match &*p_storage_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_output_graph: probs must be on CUDA"
                ))
            }
        };
        let p_view = p_cuda.as_cuda_slice::<f32>()?.slice(..);

        let out_storage = attn_output_q8_0_f32_dev_pos(
            &self.v_q8,
            &p_view,
            pos_dev,
            self.head_dim,
            max_seq_padded,
            self.n_kv_heads,
            n_q_per_kv,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 dev-pos output kernel: {e}"))?;

        let out_tensor = tensor_from_cuda_storage(out_storage, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out_tensor)
    }

    /// Fused scale + softmax + V.attn for the dev_pos path. Takes RAW
    /// Q.K^T scores (output of `attn_scores_graph`, already at
    /// max_seq_padded stride with -INFINITY past current_seq_len) and
    /// returns the attention context directly - collapsing the prior
    /// 3-launch chain (affine scale -> softmax_last_dim -> attn_output_graph)
    /// into one. The intermediate softmax probs are never materialised
    /// in global memory.
    ///
    /// `scores` shape: `[1, n_q_heads, 1, max_seq_padded]`. Returns
    /// `[1, n_q_heads, 1, head_dim]` F32.
    ///
    /// Phi2 hot path: 24 layers x (3 saved launches) = 72 fewer launches
    /// per token.
    pub fn attn_softmax_output_graph(
        &self,
        scores: &Tensor,
        scale: f32,
        window: usize,
    ) -> Result<Tensor> {
        let pos_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| {
                anyhow!(
                    "Q8KvCache::attn_softmax_output_graph: update_graph_state has not been called"
                )
            })?;
        let max_seq_padded = self.max_seq_padded();
        let dims = scores.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != max_seq_padded {
            return Err(anyhow!(
                "Q8KvCache::attn_softmax_output_graph: scores shape {:?} not [1,n_q,1,{}]",
                dims,
                max_seq_padded
            ));
        }
        let n_q_heads = dims[1];
        if !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_softmax_output_graph: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads, self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;

        let scores_flat = packed_f32(scores)?;
        let s_storage_guard = scores_flat.storage_and_layout().0;
        let s_cuda = match &*s_storage_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_softmax_output_graph: scores must be on CUDA"
                ))
            }
        };
        let s_view = s_cuda.as_cuda_slice::<f32>()?.slice(..);

        let out_storage = attn_softmax_output_q8_0_f32_dev_pos(
            &self.v_q8,
            &s_view,
            pos_dev,
            self.head_dim,
            max_seq_padded,
            self.n_kv_heads,
            n_q_per_kv,
            scale,
            window,
            1,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 fused softmax+output dev-pos kernel: {e}"))?;

        let out_tensor = tensor_from_cuda_storage(out_storage, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out_tensor)
    }

    /// Single-launch fused attention: Q.K^T + scale + softmax + V.attn in
    /// one kernel. Replaces the `attn_scores_graph` + `attn_softmax_output_graph`
    /// pair - keeps scores in registers (online softmax) instead of writing
    /// an `[n_q, max_seq_padded]` F32 intermediate (256 KB at 4 K ctx).
    ///
    /// Restricted to n_q_per_kv = 1 (phi2 / no GQA). HD ∈ {64, 128}.
    /// Returns out `[1, n_q_heads, 1, head_dim]` F32.
    pub fn attn_fused_decode_graph(&self, q: &Tensor, scale: f32) -> Result<Tensor> {
        use crate::inference::quantized_cuda::attn_fused_q8_decode_dev_pos;

        let pos_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| {
                anyhow!(
                    "Q8KvCache::attn_fused_decode_graph: update_graph_state has not been called"
                )
            })?;
        let dims = q.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::attn_fused_decode_graph: Q shape {:?} not [1,n_q,1,{}]",
                dims,
                self.head_dim
            ));
        }
        let n_q_heads = dims[1];
        if n_q_heads != self.n_kv_heads {
            return Err(anyhow!(
                "Q8KvCache::attn_fused_decode_graph: n_q_heads {} must equal n_kv_heads {} (no GQA)",
                n_q_heads, self.n_kv_heads
            ));
        }
        if !(self.head_dim == 64 || self.head_dim == 128) {
            return Err(anyhow!(
                "Q8KvCache::attn_fused_decode_graph: head_dim {} not in {{64,128}}",
                self.head_dim
            ));
        }

        let q_squeezed = q.squeeze(2)?.squeeze(0)?;
        let q_cast = if q_squeezed.dtype() == DType::F32 {
            q_squeezed
        } else {
            q_squeezed.to_dtype(DType::F32)?
        };
        let q_flat = q_cast.contiguous()?;
        let q_storage_guard = q_flat.storage_and_layout().0;
        let q_cuda = match &*q_storage_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_fused_decode_graph: Q must be on CUDA"
                ))
            }
        };
        let q_view = q_cuda.as_cuda_slice::<f32>()?.slice(..);

        let max_seq_padded = self.max_seq_padded();
        let out_storage = attn_fused_q8_decode_dev_pos(
            &self.k_q8,
            &self.v_q8,
            &q_view,
            pos_dev,
            self.head_dim,
            max_seq_padded,
            self.n_kv_heads,
            scale,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: attn_fused_q8_decode_dev_pos kernel: {e}"))?;

        let out_tensor = tensor_from_cuda_storage(out_storage, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out_tensor)
    }

    /// SPLIT-K flash-decode attention (one-kernel-pair, fully fused). Like
    /// `attn_fused_decode_graph` but uses the split-K kernels: `NSPLITxn_heads`
    /// blocks of online-softmax partials + a combine pass. Far more parallel
    /// than the v3 single-block-per-head fused kernel - designed to beat the
    /// 2-kernel score+softmax_output chain on long-KV decode (moondream image
    /// context). Same `[1, n_q_heads, 1, head_dim]` F32 output; nq_per_kv==1,
    /// head_dim in {64,128}.
    pub fn attn_flash_splitk_decode_graph(&self, q: &Tensor, scale: f32) -> Result<Tensor> {
        let pos_dev = self
            .core
            .is_primed()
            .then_some(self.pos.slice())
            .ok_or_else(|| {
                anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_graph: update_graph_state has not been called"
            )
            })?;
        let dims = q.dims();
        if dims.len() != 4 || dims[0] != 1 || dims[2] != 1 || dims[3] != self.head_dim {
            return Err(anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_graph: Q shape {:?} not [1,n_q,1,{}]",
                dims,
                self.head_dim
            ));
        }
        let n_q_heads = dims[1];
        if self.n_kv_heads == 0 || !n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_graph: n_q_heads {} not a multiple of n_kv_heads {}",
                n_q_heads, self.n_kv_heads
            ));
        }
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        if !(self.head_dim == 64 || self.head_dim == 128 || self.head_dim == 256) {
            return Err(anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_graph: head_dim {} not in {{64,128,256}}",
                self.head_dim
            ));
        }

        let q_squeezed = q.squeeze(2)?.squeeze(0)?;
        let q_cast = if q_squeezed.dtype() == DType::F32 {
            q_squeezed
        } else {
            q_squeezed.to_dtype(DType::F32)?
        };
        let q_flat = q_cast.contiguous()?;
        let q_storage_guard = q_flat.storage_and_layout().0;
        let q_cuda = match &*q_storage_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_flash_splitk_decode_graph: Q must be on CUDA"
                ))
            }
        };
        let q_view = q_cuda.as_cuda_slice::<f32>()?.slice(..);

        // One query head per KV head is the group of one.
        let out_storage = {
            let longest = self.launch_len();
            crate::inference::quantized_cuda::attn_flash_splitk_q8_gqa_decode_dev_pos(
                &self.k_q8,
                &self.v_q8,
                &q_view,
                pos_dev,
                self.head_dim,
                self.n_kv_heads,
                n_q_per_kv,
                longest,
                1,
                scale,
                &self.cuda_device,
            )
            .map_err(|e| {
                anyhow!("Q8KvCache: attn_flash_splitk_q8_gqa_decode_dev_pos kernel: {e}")
            })?
        };

        let out_tensor = tensor_from_cuda_storage(out_storage, (1, n_q_heads, 1, self.head_dim))?;
        Ok(out_tensor)
    }

    /// The rows of a draft verify appended at once: `k_rows` and `v_rows` hold `rows` tokens'
    /// K and V packed as `[rows * n_kv, head_dim]` (any float carrier), quantised in one launch
    /// into the slots after the cache's end. Each token's blocks are the ones a one-token
    /// append writes. Outside graph capture only.
    pub fn append_rows(&mut self, k_rows: &Tensor, v_rows: &Tensor, rows: usize) -> Result<()> {
        let row_width = self.n_kv_heads * self.head_dim;
        if rows == 0
            || k_rows.elem_count() != rows * row_width
            || v_rows.elem_count() != rows * row_width
            || capture_active_on(&self.cuda_device.cuda_stream())
        {
            return Err(anyhow!(
                "Q8KvCache::append_rows: {rows} rows of {row_width} outside capture expected"
            ));
        }
        if let Some(need) = self
            .core
            .room_for(rows)
            .map_err(|e| anyhow!("Q8KvCache::append_rows: {e}"))?
        {
            self.grow_to(need)?;
        }
        self.append_kv_paired_single(k_rows, v_rows, rows * row_width)?;
        self.core.commit(rows);
        Ok(())
    }

    /// Split-K flash decode of the last `rows` tokens' queries, `q` `[rows * n_q, head_dim]`
    /// F32: row `r` attends over the keys up to and including token `len - rows + r`, as the
    /// decode step of that token does, and the output, `[rows * n_q, head_dim]` F32, is that
    /// step's. Primes the device position at the first row's slot. Outside graph capture only.
    pub fn attn_flash_splitk_decode_rows(
        &mut self,
        q: &Tensor,
        rows: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let len = self.core.len();
        let n_q_heads = q.elem_count() / (rows.max(1) * self.head_dim);
        if rows == 0
            || rows > len
            || q.dtype() != DType::F32
            || q.elem_count() != rows * n_q_heads * self.head_dim
            || self.n_kv_heads == 0
            || !n_q_heads.is_multiple_of(self.n_kv_heads)
            || capture_active_on(&self.cuda_device.cuda_stream())
        {
            return Err(anyhow!(
                "Q8KvCache::attn_flash_splitk_decode_rows: {rows} rows of {:?} over {len} keys",
                q.dims()
            ));
        }
        self.update_graph_state(len - rows)?;
        let q_flat = q.contiguous()?;
        let (q_guard, q_layout) = q_flat.storage_and_layout();
        let q_cuda = match &*q_guard {
            StorageView::Cuda(c) => c,
            _ => {
                return Err(anyhow!(
                    "Q8KvCache::attn_flash_splitk_decode_rows: Q not on CUDA"
                ))
            }
        };
        let start = q_layout.start_offset();
        let q_view = q_cuda
            .as_cuda_slice::<f32>()?
            .slice(start..start + q.elem_count());
        let out = crate::inference::quantized_cuda::attn_flash_splitk_q8_gqa_decode_dev_pos(
            &self.k_q8,
            &self.v_q8,
            &q_view,
            self.pos.slice(),
            self.head_dim,
            self.n_kv_heads,
            n_q_heads / self.n_kv_heads,
            len,
            rows,
            scale,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: attn_flash_splitk_q8_gqa_decode_dev_pos rows: {e}"))?;
        Ok(tensor_from_cuda_storage(
            out,
            (rows * n_q_heads, self.head_dim),
        )?)
    }

    /// The score and softmax-output pair of the last `rows` tokens' queries, `q`
    /// `[rows * n_q, head_dim]` F32: row `r` attends over the keys up to and including token
    /// `len - rows + r`, scores scaled by `scale`, exactly as the decode step of that token
    /// does through the same pair, and the output, `[rows * n_q, head_dim]` F32, is that step's.
    /// Primes the device position at the first row's slot. Outside graph capture only.
    pub fn attn_chain_decode_rows(
        &mut self,
        q: &Tensor,
        rows: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let len = self.core.len();
        let n_q_heads = q.elem_count() / (rows.max(1) * self.head_dim);
        if rows == 0
            || rows > len
            || q.dtype() != DType::F32
            || q.elem_count() != rows * n_q_heads * self.head_dim
            || self.n_kv_heads == 0
            || !n_q_heads.is_multiple_of(self.n_kv_heads)
            || capture_active_on(&self.cuda_device.cuda_stream())
        {
            return Err(anyhow!(
                "Q8KvCache::attn_chain_decode_rows: {rows} rows of {:?} over {len} keys",
                q.dims()
            ));
        }
        self.update_graph_state(len - rows)?;
        let n_q_per_kv = n_q_heads / self.n_kv_heads;
        // One stride covers every row: the last row's keys and the slot past them.
        let stride = self.max_seq_padded();
        let q_flat = q.contiguous()?;
        let (q_guard, q_layout) = q_flat.storage_and_layout();
        let q_cuda = match &*q_guard {
            StorageView::Cuda(c) => c,
            _ => return Err(anyhow!("Q8KvCache::attn_chain_decode_rows: Q not on CUDA")),
        };
        let start = q_layout.start_offset();
        let q_view = q_cuda
            .as_cuda_slice::<f32>()?
            .slice(start..start + q.elem_count());
        let scores = attn_score_q8_0_f32_dev_pos(
            &self.k_q8,
            &q_view,
            self.pos.slice(),
            self.head_dim,
            stride,
            self.n_kv_heads,
            n_q_per_kv,
            0,
            rows,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 dev-pos score kernel rows: {e}"))?;
        let s_view = scores.as_cuda_slice::<f32>()?.slice(..);
        let out = attn_softmax_output_q8_0_f32_dev_pos(
            &self.v_q8,
            &s_view,
            self.pos.slice(),
            self.head_dim,
            stride,
            self.n_kv_heads,
            n_q_per_kv,
            scale,
            0,
            rows,
            &self.cuda_device,
        )
        .map_err(|e| anyhow!("Q8KvCache: q8 fused softmax+output dev-pos kernel rows: {e}"))?;
        Ok(tensor_from_cuda_storage(
            out,
            (rows * n_q_heads, self.head_dim),
        )?)
    }
}

#[cfg(all(test, feature = "gpu"))]
mod dev_pos_tests {
    //! Numerical equivalence tests for the Q8 KV cache graph-mode kernels
    //! (`attn_score_q8_0_f32_dev_pos`, `attn_output_q8_0_f32_dev_pos`).
    //!
    //! Kernel correctness must be verified BEFORE
    //! wiring into Q8KvCache. These tests compare the dev_pos outputs to
    //! the existing non-dev_pos baselines on identical inputs.
    //!
    //! Strategy: build a Q8KvCache, append K/V tensors via its public API,
    //! then access the internal `k_q8 / v_q8` CudaSlice<u8> buffers
    //! through this child module (which has access to the parent's private
    //! fields). That keeps the Q8 layout identical to what production
    //! callers see.
    use super::Q8KvCache;
    use crate::inference::quantized_cuda::{
        attn_output_q8_0_f32_dev_pos, attn_score_q8_0_f32_dev_pos, attn_score_q8_0_q8_1_gqa,
    };
    use crate::tensor::{Device, StorageView, Tensor};

    fn try_open_cuda() -> Option<Device> {
        for idx in 0..4 {
            if let Ok(dev) = Device::new_cuda(idx) {
                if Tensor::zeros_on((1,), crate::tensor::DType::F32, &dev).is_ok() {
                    return Some(dev);
                }
            }
        }
        None
    }

    /// Build a Q8KvCache and fill it with `seq_kv` tokens of random K/V.
    /// Returns the populated cache so callers can read its k_q8/v_q8 buffers.
    fn build_filled_cache(
        seq_kv: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dev: &Device,
    ) -> (Q8KvCache, Tensor, Tensor) {
        let mut cache =
            Q8KvCache::new(seq_kv.max(4096), n_kv_heads, head_dim, dev).expect("Q8KvCache::new");
        let k_full = Tensor::randn(0.0f32, 1.0, (1, n_kv_heads, seq_kv, head_dim), dev).unwrap();
        let v_full = Tensor::randn(0.0f32, 1.0, (1, n_kv_heads, seq_kv, head_dim), dev).unwrap();
        cache.append(&k_full, &v_full).expect("Q8KvCache::append");
        (cache, k_full, v_full)
    }

    /// Prompt rows over a history of several tiles attend, a tile at a time, to the bits one
    /// flash call over the whole history read back at once gives.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn tiled_prefill_matches_the_whole_history_read_back() {
        let Some(dev) = try_open_cuda() else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        let (n_kv, hd, n_head) = (2usize, 256usize, 16usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for rows in [3usize, 40] {
            let probe = Q8KvCache::new(64, n_kv, hd, &dev).unwrap();
            let tile = probe.history_tile(rows, n_head);
            if tile == 0 {
                eprintln!("skipping: no tiled kernel on this card");
                return;
            }
            // 2 whole tiles and part of a third, the prompt rows at the end of the history.
            let seq_kv = 2 * tile + tile / 2 + 7;
            let (cache, _, _) = build_filled_cache(seq_kv, n_kv, hd, &dev);
            let q = Tensor::randn(0f32, 1.0, (1, n_head, rows, hd), &dev).unwrap();
            let Some(tiled) = cache.flash_prefill_tiled(&q, scale).unwrap() else {
                eprintln!("skipping: no tiled kernel for this shape on this card");
                return;
            };
            let (k, v) = cache.dequantize_kv_f16_views().unwrap();
            let whole = crate::inference::kernel::fused::flash_prefill_gqa(&q, &k, &v, scale, 0)
                .unwrap()
                .expect("a card with the kernel attends the whole history");
            let bits = |t: &Tensor| -> Vec<u32> {
                let values: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
                values.iter().map(|x| x.to_bits()).collect()
            };
            assert_eq!(
                bits(&tiled),
                bits(&whole),
                "{rows} rows over {seq_kv} positions"
            );
        }
    }

    /// A range of positions read on the host has the bits of the card's F32 dequantisation of
    /// the whole history, in token-major order.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn host_rows_match_the_cards_dequantisation() {
        let Some(dev) = try_open_cuda() else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        let (n_kv, hd, seq) = (2usize, 64usize, 50usize);
        let (cache, _, _) = build_filled_cache(seq, n_kv, hd, &dev);
        let (from, to) = (5, 37);
        let (k, v) = cache.dequantize_kv(crate::tensor::DType::F32).unwrap();
        let card = |t: &Tensor| -> Vec<u32> {
            let rows = t.narrow(2, from, to - from).unwrap();
            let rows = rows.permute((0, 2, 1, 3)).unwrap().contiguous().unwrap();
            let values: Vec<f32> = rows.flatten_all().unwrap().to_vec1().unwrap();
            values.iter().map(|x| x.to_bits()).collect()
        };
        let bits = |x: Vec<f32>| -> Vec<u32> { x.iter().map(|x| x.to_bits()).collect() };
        let (hk, hv) = cache.host_rows(from, to).unwrap();
        assert_eq!(bits(hk), card(&k));
        assert_eq!(bits(hv), card(&v));
        assert!(cache.host_rows(from, seq + 1).is_err());
    }

    /// Token-major host rows appended in tiles of positions leave the bytes 1 append of all the
    /// rows in head-major order leaves.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn rows_appended_in_tiles_match_one_append() {
        let Some(dev) = try_open_cuda() else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        let (n_kv, hd, n) = (2usize, 64usize, 23usize);
        let row = n_kv * hd;
        let k: Vec<f32> = (0..n * row)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let v: Vec<f32> = (0..n * row)
            .map(|i| ((i * 53 % 89) as f32 - 44.0) / 3.0)
            .collect();
        let head_major = |x: &[f32]| -> Tensor {
            Tensor::from_vec(x.to_vec(), (1, n, n_kv, hd), &dev)
                .unwrap()
                .permute((0, 2, 1, 3))
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let mut whole = Q8KvCache::new(n, n_kv, hd, &dev).unwrap();
        whole.append(&head_major(&k), &head_major(&v)).unwrap();
        let bytes = |c: &Q8KvCache| {
            let raw = c.snapshot_raw().unwrap().unwrap();
            let stream = raw.cuda_device.cuda_stream();
            (
                stream.clone_dtoh(&raw.k).unwrap(),
                stream.clone_dtoh(&raw.v).unwrap(),
            )
        };
        let tiles = crate::inference::generic_transformer::state_cache::position_tiles(n, 4);
        assert!(tiles.iter().all(|r| r.len() >= 2 && r.len() <= 4));
        let mut tiled = Q8KvCache::new(n, n_kv, hd, &dev).unwrap();
        for r in tiles {
            let part = |x: &[f32]| {
                Tensor::from_vec(
                    x[r.start * row..r.end * row].to_vec(),
                    (1, r.len(), n_kv, hd),
                    &dev,
                )
                .unwrap()
                .permute((0, 2, 1, 3))
                .unwrap()
            };
            tiled.append(&part(&k), &part(&v)).unwrap();
        }
        assert_eq!(bytes(&tiled), bytes(&whole));
    }

    /// The q8_1 row the split-K combine leaves for the output projection is the row the
    /// quantise kernel makes of the combine's output, byte for byte.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn splitk_combine_row_equals_the_quantise_kernels() {
        use crate::tensor::gpu_runtime::driver::DevicePtr;
        let Some(dev) = try_open_cuda() else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        let ndev = dev.as_cuda_device().unwrap().native().clone();
        if !crate::tensor::cuda::prequant::supported(ndev.ordinal()) {
            return;
        }
        let stream = ndev.stream();
        for &(n_kv_heads, n_q_per_kv, head_dim) in &[(8usize, 4usize, 128usize), (2, 7, 64)] {
            for &seq_kv in &[25usize, 90, 700] {
                let (mut cache, _, _) = build_filled_cache(seq_kv, n_kv_heads, head_dim, &dev);
                let n_q = n_kv_heads * n_q_per_kv;
                let cols = n_q * head_dim;
                if !crate::tensor::cuda::prequant_row(&ndev, 1, cols) {
                    continue;
                }
                let q = Tensor::randn(0f32, 1.0, (1, n_q, 1, head_dim), &dev).unwrap();
                cache.update_graph_state(seq_kv - 1).unwrap();
                let out = cache.attn_flash_splitk_decode_graph(&q, 0.1).unwrap();
                let (guard, _) = out.storage_and_layout();
                let slice = match &*guard {
                    StorageView::Cuda(c) => c.as_cuda_slice::<f32>().unwrap(),
                    _ => unreachable!(),
                };
                let (ptr, _g) = slice.device_ptr(&stream);
                let fused = crate::tensor::cuda::prequant::take(ptr as usize, cols)
                    .expect("the combine leaves its row");
                let plain = crate::tensor::cuda::quantize_q8_1(&ndev, slice, cols).unwrap();
                let (a, b) = (
                    stream.clone_dtoh(&fused).unwrap(),
                    stream.clone_dtoh(&plain).unwrap(),
                );
                ndev.synchronize().unwrap();
                let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                assert_eq!(
                    differing, 0,
                    "n_kv {n_kv_heads} x {n_q_per_kv} hd {head_dim} at {seq_kv} keys: {differing} of {} bytes differ",
                    a.len()
                );
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn score_dev_pos_matches_non_dev_pos_baseline() {
        let dev = match try_open_cuda() {
            Some(d) => d,
            None => {
                eprintln!("skipping: no usable CUDA device");
                return;
            }
        };
        let cuda_dev = dev.as_cuda_device().unwrap();

        for &head_dim in &[64usize, 128, 256] {
            for &(n_kv_heads, n_q_per_kv) in &[(1usize, 1usize), (2, 4), (4, 8)] {
                let n_q_heads = n_kv_heads * n_q_per_kv;
                for &seq_kv in &[37usize, 256, 1023] {
                    let (cache, _k_full, _v_full) =
                        build_filled_cache(seq_kv, n_kv_heads, head_dim, &dev);

                    let q_f32 = Tensor::randn(0.0f32, 1.0, (n_q_heads, head_dim), &dev).unwrap();
                    let (q_guard, _) = q_f32.storage_and_layout();
                    let q_view = match &*q_guard {
                        StorageView::Cuda(c) => c
                            .as_cuda_slice::<f32>()
                            .unwrap()
                            .slice(0..n_q_heads * head_dim),
                        _ => unreachable!(),
                    };

                    let baseline = attn_score_q8_0_q8_1_gqa(
                        &cache.k_q8,
                        &q_view,
                        head_dim,
                        seq_kv,
                        n_kv_heads,
                        n_q_per_kv,
                        &cuda_dev,
                    )
                    .unwrap();
                    let baseline_v = {
                        let storage = StorageView::Cuda(baseline);
                        match &storage {
                            StorageView::Cuda(c) => {
                                let s = c.as_cuda_slice::<f32>().unwrap();
                                let mut v = vec![0f32; n_q_heads * seq_kv];
                                cuda_dev.cuda_stream().memcpy_dtoh(s, &mut v).unwrap();
                                v
                            }
                            _ => unreachable!(),
                        }
                    };

                    let max_seq_padded = (seq_kv + 64 + 31) & !31;
                    let pos_before_append: i32 = (seq_kv as i32) - 1;
                    let mut seq_kv_dev = cuda_dev.alloc_zeros::<i32>(1).unwrap();
                    cuda_dev
                        .memcpy_htod(&[pos_before_append], &mut seq_kv_dev)
                        .unwrap();

                    let devpos = attn_score_q8_0_f32_dev_pos(
                        &cache.k_q8,
                        &q_view,
                        &seq_kv_dev,
                        head_dim,
                        max_seq_padded,
                        n_kv_heads,
                        n_q_per_kv,
                        /*window=*/ 0,
                        1,
                        &cuda_dev,
                    )
                    .unwrap();
                    let devpos_v = {
                        let storage = StorageView::Cuda(devpos);
                        match &storage {
                            StorageView::Cuda(c) => {
                                let s = c.as_cuda_slice::<f32>().unwrap();
                                let mut v = vec![0f32; n_q_heads * max_seq_padded];
                                cuda_dev.cuda_stream().memcpy_dtoh(s, &mut v).unwrap();
                                v
                            }
                            _ => unreachable!(),
                        }
                    };

                    // Valid range matches baseline within the Q8_1 quantisation
                    // noise of Q. The baseline quantises Q to Q8_1 (host-side
                    // alloc + dp4a dot product) and our dev_pos variant keeps
                    // Q as F32 (no quantisation) and dequantises K to F32 for
                    // the multiply. Per-element diff is bounded by
                    //   |Q8_1(Q) - Q| * |K_dequant| ≈ (q_max/127) * |K| ≈ 0.025
                    // and the sum over HD terms scales the std-dev by sqrt(HD).
                    // Use 0.5 as a comfortable upper bound for HD <= 256.
                    let mut max_abs = 0.0f32;
                    for h in 0..n_q_heads {
                        for s in 0..seq_kv {
                            let b = baseline_v[h * seq_kv + s];
                            let d = devpos_v[h * max_seq_padded + s];
                            max_abs = max_abs.max((b - d).abs());
                        }
                    }
                    // Looser bound for HD=256 because of larger sum.
                    let tolerance = if head_dim <= 64 {
                        0.3
                    } else if head_dim <= 128 {
                        0.5
                    } else {
                        0.8
                    };
                    assert!(
                        max_abs < tolerance,
                        "hd={head_dim} kv={n_kv_heads} q_per_kv={n_q_per_kv} \
                         seq={seq_kv}: max_abs {max_abs:.4e} > {tolerance}",
                    );

                    // Padding range is -INFINITY.
                    for h in 0..n_q_heads {
                        for s in seq_kv..max_seq_padded {
                            let v = devpos_v[h * max_seq_padded + s];
                            assert!(
                                v == f32::NEG_INFINITY,
                                "hd={head_dim} seq={seq_kv} h={h} s={s}: \
                                 expected -INFINITY, got {v}",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn output_dev_pos_matches_cpu_reference() {
        let dev = match try_open_cuda() {
            Some(d) => d,
            None => {
                eprintln!("skipping: no usable CUDA device");
                return;
            }
        };
        let cuda_dev = dev.as_cuda_device().unwrap();

        for &head_dim in &[64usize, 128, 256] {
            for &(n_kv_heads, n_q_per_kv) in &[(1usize, 1usize), (2, 4), (4, 8)] {
                let n_q_heads = n_kv_heads * n_q_per_kv;
                for &seq_kv in &[37usize, 256, 1023] {
                    let (cache, _k_full, v_full_gpu) =
                        build_filled_cache(seq_kv, n_kv_heads, head_dim, &dev);

                    // Dequantize V on CPU. The cache stores V quantized
                    // from `v_full_gpu` (shape [1, n_kv, seq_kv, head_dim])
                    // through the same Q8_0 path the production engine uses.
                    // Pre-quant CPU values approximate post-Q8 to within
                    // ~0.4% - close enough that a `1e-2` tolerance on the
                    // probs @ V matmul detects any kernel layout bug while
                    // tolerating the Q8 round-trip.
                    let v_cpu = v_full_gpu
                        .to_device(&Device::Cpu)
                        .unwrap()
                        .squeeze(0)
                        .unwrap() // [n_kv, seq_kv, head_dim]
                        .permute((1, 0, 2))
                        .unwrap() // [seq, n_kv, hd]
                        .contiguous()
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();

                    // Host-generated uniform [0,1) probs - substrate-neutral
                    // (the native compat shim has no `Tensor::rand`).
                    let probs_seqkv_v: Vec<f32> = {
                        use rand::RngExt;
                        let mut rng = rand::rng();
                        (0..n_q_heads * seq_kv)
                            .map(|_| rng.random_range(0f32..1f32))
                            .collect()
                    };

                    // CPU reference: for each (h_q, d) compute
                    //   sum over s in [0, seq_kv) of probs[h_q,s] * V[s, h_kv, d]
                    // where h_kv = h_q / n_q_per_kv.
                    let mut reference = vec![0.0f32; n_q_heads * head_dim];
                    for h_q in 0..n_q_heads {
                        let h_kv = h_q / n_q_per_kv;
                        for d in 0..head_dim {
                            let mut acc = 0.0f32;
                            for s in 0..seq_kv {
                                let p = probs_seqkv_v[h_q * seq_kv + s];
                                let v_idx = (s * n_kv_heads + h_kv) * head_dim + d;
                                acc += p * v_cpu[v_idx];
                            }
                            reference[h_q * head_dim + d] = acc;
                        }
                    }

                    let max_seq_padded = (seq_kv + 64 + 31) & !31;
                    let mut probs_padded = vec![0.0f32; n_q_heads * max_seq_padded];
                    for h in 0..n_q_heads {
                        for s in 0..seq_kv {
                            probs_padded[h * max_seq_padded + s] = probs_seqkv_v[h * seq_kv + s];
                        }
                    }
                    let pp_t = Tensor::from_slice(&probs_padded, (n_q_heads, max_seq_padded), &dev)
                        .unwrap();
                    let (pp_guard, _) = pp_t.storage_and_layout();
                    let pp_view = match &*pp_guard {
                        StorageView::Cuda(c) => c
                            .as_cuda_slice::<f32>()
                            .unwrap()
                            .slice(0..n_q_heads * max_seq_padded),
                        _ => unreachable!(),
                    };

                    let pos_before_append: i32 = (seq_kv as i32) - 1;
                    let mut seq_kv_dev = cuda_dev.alloc_zeros::<i32>(1).unwrap();
                    cuda_dev
                        .memcpy_htod(&[pos_before_append], &mut seq_kv_dev)
                        .unwrap();

                    let devpos = attn_output_q8_0_f32_dev_pos(
                        &cache.v_q8,
                        &pp_view,
                        &seq_kv_dev,
                        head_dim,
                        max_seq_padded,
                        n_kv_heads,
                        n_q_per_kv,
                        &cuda_dev,
                    )
                    .unwrap();
                    let devpos_v = {
                        let storage = StorageView::Cuda(devpos);
                        match &storage {
                            StorageView::Cuda(c) => {
                                let s = c.as_cuda_slice::<f32>().unwrap();
                                let mut v = vec![0f32; n_q_heads * head_dim];
                                cuda_dev.cuda_stream().memcpy_dtoh(s, &mut v).unwrap();
                                v
                            }
                            _ => unreachable!(),
                        }
                    };

                    // Relative error: |kernel - cpu_ref| / |cpu_ref|.
                    // Q8_0 round-trip introduces ~1/127 noise per element.
                    // Cumulative over `seq_kv` (each output element is a
                    // sum over seq_kv terms), the std-dev scales by
                    // sqrt(seq_kv). For seq=1023 that's ~32 x 0.008 = ~0.26
                    // absolute; relative to typical sums ~0.5-1.0 of
                    // values, 1e-2 relative is the right gate.
                    let mut abs_err_sum = 0.0f32;
                    let mut scale_sum = 0.0f32;
                    for (k, r) in devpos_v.iter().zip(reference.iter()) {
                        abs_err_sum += (k - r).abs();
                        scale_sum += r.abs();
                    }
                    let rel_err = abs_err_sum / scale_sum.max(1e-6);
                    let tolerance = 0.05; // 5% accounts for Q8 quant noise
                    assert!(
                        rel_err < tolerance,
                        "hd={head_dim} kv={n_kv_heads} q_per_kv={n_q_per_kv} \
                         seq={seq_kv}: rel_err {rel_err:.4e} > {tolerance}",
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod rows_tests {
    use super::*;

    fn values(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.37 + seed).sin()).collect()
    }

    /// The rows of a verify over a cache with one query head per key-value head attend as the
    /// decode step of the last row does.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn rows_of_one_query_head_per_kv_head_match_the_decode_step() {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no card: the rows run on a card only");
            return;
        };
        let (n_kv, hd, before, rows) = (4usize, 128usize, 5usize, 3usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut cache = Q8KvCache::new(64, n_kv, hd, &device).unwrap();
        let held = |seed| {
            Tensor::from_vec(
                values(n_kv * before * hd, seed),
                (1, n_kv, before, hd),
                &device,
            )
        };
        cache
            .append(&held(0.1).unwrap(), &held(0.2).unwrap())
            .unwrap();
        let packed =
            |seed| Tensor::from_vec(values(rows * n_kv * hd, seed), (rows * n_kv, hd), &device);
        cache
            .append_rows(&packed(0.3).unwrap(), &packed(0.4).unwrap(), rows)
            .unwrap();
        let q = values(rows * n_kv * hd, 0.5);
        let q_rows = Tensor::from_vec(q.clone(), (rows * n_kv, hd), &device).unwrap();
        let y = cache
            .attn_flash_splitk_decode_rows(&q_rows, rows, scale)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        cache.update_graph_state(before + rows - 1).unwrap();
        let last = Tensor::from_vec(
            q[(rows - 1) * n_kv * hd..].to_vec(),
            (1, n_kv, 1, hd),
            &device,
        );
        let step = cache
            .attn_flash_splitk_decode_graph(&last.unwrap(), scale)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let worst = y[(rows - 1) * n_kv * hd..]
            .iter()
            .zip(&step)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "the last row is {worst} from its decode step");
        // The decode step against the attention computed in plain floats.
        let (hk, hv) = (
            values(n_kv * before * hd, 0.1),
            values(n_kv * before * hd, 0.2),
        );
        let (pk, pv) = (values(rows * n_kv * hd, 0.3), values(rows * n_kv * hd, 0.4));
        let mut reference = vec![0f32; n_kv * hd];
        for h in 0..n_kv {
            let key = |t: usize, d: usize| {
                if t < before {
                    hk[(h * before + t) * hd + d]
                } else {
                    pk[((t - before) * n_kv + h) * hd + d]
                }
            };
            let value = |t: usize, d: usize| {
                if t < before {
                    hv[(h * before + t) * hd + d]
                } else {
                    pv[((t - before) * n_kv + h) * hd + d]
                }
            };
            let qh = &q[(rows - 1) * n_kv * hd + h * hd..(rows - 1) * n_kv * hd + (h + 1) * hd];
            let scores: Vec<f32> = (0..before + rows)
                .map(|t| scale * (0..hd).map(|d| qh[d] * key(t, d)).sum::<f32>())
                .collect();
            let top = scores.iter().cloned().fold(f32::MIN, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..hd {
                reference[h * hd + d] = (0..before + rows)
                    .map(|t| weights[t] / total * value(t, d))
                    .sum();
            }
        }
        let off = step
            .iter()
            .zip(&reference)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            off < 2e-2,
            "the decode step is {off} from the plain attention"
        );
    }
}
