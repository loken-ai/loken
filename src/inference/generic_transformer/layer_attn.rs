//! Split out of `inference/generic_transformer/` (move-only refactor).

#[allow(unused_imports)]
use super::*;

/// Q/K/V projections of an attention input, computed ahead of the block.
pub(super) enum Projected {
    /// The fused projection, before its bias.
    Qkv(Tensor),
    /// The separate projections, before their biases.
    Split(Tensor, Tensor, Tensor),
}

/// Attention layers probed at the prompt's start, in call order.
static ATTN_PROBE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl GenericTransformerLayer {
    /// The QK-norm spans the whole Q and K projections (OLMo2), not one head at a time
    /// (Gemma3, Qwen3): its weight is longer than a head.
    pub(super) fn qk_norm_is_full(&self) -> bool {
        self.flags.has_qk_norm
            && self
                .attn_q_norm
                .as_ref()
                .is_some_and(|n| n.weight().dims1().is_ok_and(|d| d != self.head_dim))
    }

    /// Whether this call is the graph's decode step, with the per-step buffers filled: the
    /// position comes from them rather than from the caller.
    pub(super) fn graph_step(&self) -> bool {
        self.graph_rope_cos.is_some() && super::graph::GraphStep::active()
    }

    /// Update pre-allocated RoPE buffers for a given position.
    /// Call before graph replay so the graph reads correct cos/sin values. The row comes from
    /// the same rotary table as the eager path, frequency factors (llama3 scaling) included.
    pub fn update_rope_buffers(&mut self, index_pos: usize) -> Result<()> {
        let (cos_row, sin_row) = self.rope_table().rows(index_pos, 1, &self.cos.device())?;

        // `force_contiguous()` always allocates fresh storage, unlike
        // `contiguous()` which returns a shared-storage handle when the
        // input is already contiguous. Without this copy, subsequent
        // `slice_set` calls would see buffer and source sharing storage
        // and error out.
        //
        // The cos+sin buffers are both initialised together - match
        // both Options once so neither side ever needs `unwrap()` after
        // an `is_none()` (clippy::unnecessary_unwrap).
        match (&self.graph_rope_cos, &self.graph_rope_sin) {
            (Some(cos_buf), Some(sin_buf)) => {
                cos_buf.slice_set(&cos_row, 0, 0)?;
                sin_buf.slice_set(&sin_row, 0, 0)?;
            }
            _ => {
                self.graph_rope_cos = Some(cos_row.force_contiguous()?);
                self.graph_rope_sin = Some(sin_row.force_contiguous()?);
            }
        }
        Ok(())
    }

    /// Apply RoPE using pre-allocated buffers (for graph mode).
    pub(super) fn apply_rotary_emb_from_buffer(&self, x: &Tensor) -> Result<Tensor> {
        if self.no_rope {
            return Ok(x.clone());
        } // SmolLM3 NoPE layer
        let cos = self.graph_rope_cos.as_ref().unwrap().clone();
        let sin = self.graph_rope_sin.as_ref().unwrap().clone();
        self.apply_rotary_with(x, &cos, &sin)
    }

    /// Apply RoPE with the given tables, one row per position of `x`.
    pub(super) fn apply_rotary_with(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        if self.no_rope {
            return Ok(x.clone());
        }
        let (mut cos, mut sin) = (cos.clone(), sin.clone());
        if !cos.device().same_device(&x.device()) {
            cos = cos.to_device(&x.device())?;
            sin = sin.to_device(&x.device())?;
        }

        let x = x.contiguous()?;
        let apply_rope = if self.flags.use_rope_i {
            crate::tensor::ops::rope_i
        } else {
            crate::tensor::ops::rope
        };
        if self.rope_dim > 0 && self.rope_dim < self.head_dim {
            let x_rot = x
                .narrow(crate::tensor::D::Minus1, 0, self.rope_dim)?
                .contiguous()?;
            let x_pass = x.narrow(
                crate::tensor::D::Minus1,
                self.rope_dim,
                self.head_dim - self.rope_dim,
            )?;
            let x_rot = apply_rope(&x_rot, &cos, &sin)?;
            // MEMORY: bounded by its input: the output has the shape of `x`.
            Tensor::cat(&[&x_rot, &x_pass], crate::tensor::D::Minus1)?.contiguous()
        } else {
            apply_rope(&x, &cos, &sin)
        }
    }

    /// This layer's rotary tables, for a rotation done outside the forward pass.
    pub(crate) fn rope_table(&self) -> crate::inference::model::rope::RopeTable {
        crate::inference::model::rope::RopeTable {
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            freq_factors: self.rope_freq_factors.clone(),
            factored_freqs: self.rope_factored_freqs.clone(),
            head_dim: self.head_dim,
            rope_dim: self.rope_dim,
            base: self.rope_base,
            no_rope: self.no_rope,
            interleaved: self.flags.use_rope_i,
        }
    }

    #[inline]
    pub(super) fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        if self.no_rope {
            return Ok(x.clone());
        } // SmolLM3 NoPE layer
        let (_b, _h, seq_len, _d) = x.dims4()?;
        if !self.cos.device().same_device(&x.device()) {
            tracing::warn!(
                "RoPE runtime device mismatch: x on {:?}, cos on {:?} - transferring",
                x.device(),
                self.cos.device()
            );
        }
        let (cos, sin) = match &self.rope_rows {
            Some((cos, sin)) => (cos.to_device(&x.device())?, sin.to_device(&x.device())?),
            None => self.rope_table().rows(index_pos, seq_len, &x.device())?,
        };
        let apply_rope = if self.flags.use_rope_i {
            crate::tensor::ops::rope_i
        } else {
            crate::tensor::ops::rope
        };
        if self.rope_dim > 0 && self.rope_dim < self.head_dim {
            let x_rot = x
                .narrow(crate::tensor::D::Minus1, 0, self.rope_dim)?
                .contiguous()?;
            let x_pass = x.narrow(
                crate::tensor::D::Minus1,
                self.rope_dim,
                self.head_dim - self.rope_dim,
            )?;
            let x_rot = apply_rope(&x_rot, &cos, &sin)?;
            // MEMORY: bounded by its input: the output has the shape of `x`.
            Tensor::cat(&[&x_rot, &x_pass], crate::tensor::D::Minus1)?.contiguous()
        } else {
            apply_rope(x, &cos, &sin)
        }
    }

    /// [`Self::try_qkv_shared_q8_1`] with each projection's bias added: in the mat-vec's store
    /// where it takes the row, by a broadcast add after the shared or the plain product where
    /// it does not. The same bits as the product followed by the add either way.
    #[cfg(feature = "gpu")]
    fn try_qkv_shared_q8_1_bias(
        &self,
        x: &Tensor,
        (bq, bk, bv): (&Tensor, &Tensor, &Tensor),
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let (Some(wq), Some(wk), Some(wv)) = (
            self.attn_q.as_ref(),
            self.attn_k.as_ref(),
            self.attn_v.as_ref(),
        ) else {
            return Ok(None);
        };
        if !x.device().is_cuda() {
            return Ok(None);
        }
        let Some(a) = wq.quantize_for_matvec(&x.contiguous()?)? else {
            return Ok(None);
        };
        let project = |w: &super::projection::QMatMul, b: &Tensor| -> Result<Tensor> {
            if let Some(y) = w.forward_quantized_bias(&a, b)? {
                return Ok(y);
            }
            match w.forward_quantized(&a)? {
                Some(y) => y.broadcast_add(b),
                None => w.forward(x)?.broadcast_add(b),
            }
        };
        Ok(Some((project(wq, bq)?, project(wk, bk)?, project(wv, bv)?)))
    }

    /// Separate Q/K/V projections over one quantisation of `x`: the three `forward`s
    /// would each quantise the same activation. Every output is bit-identical to the
    /// projection's own `forward`. `None` when a weight would not take the mat-vec kernels
    /// (the caller then runs the three `forward`s).
    #[cfg(feature = "gpu")]
    fn try_qkv_shared_q8_1(&self, x: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let (Some(wq), Some(wk), Some(wv)) = (
            self.attn_q.as_ref(),
            self.attn_k.as_ref(),
            self.attn_v.as_ref(),
        ) else {
            return Ok(None);
        };
        if !x.device().is_cuda() {
            return Ok(None);
        }
        let Some(a) = wq.quantize_for_matvec(&x.contiguous()?)? else {
            return Ok(None);
        };
        // Q and K of one format go in one launch.
        if let Some((q, k)) = wq.forward_quantized_pair(wk, &a)? {
            return Ok(wv.forward_quantized(&a)?.map(|v| (q, k, v)));
        }
        match (
            wq.forward_quantized(&a)?,
            wk.forward_quantized(&a)?,
            wv.forward_quantized(&a)?,
        ) {
            (Some(q), Some(k), Some(v)) => Ok(Some((q, k, v))),
            _ => Ok(None),
        }
    }

    /// Whether this layer's decode step takes [`Self::attend_split_fused`]: Q, K and V three
    /// weights of the heads' widths, heads normed per head and wholly rotated from the tables,
    /// no bias, no sinks, no V norm, over a quantised cache.
    #[cfg(feature = "gpu")]
    fn split_fused_serves(&self) -> bool {
        let (Some(wq), Some(wk), Some(wv)) = (
            self.attn_q.as_ref(),
            self.attn_k.as_ref(),
            self.attn_v.as_ref(),
        ) else {
            return false;
        };
        let width = |w: &super::projection::QMatMul| {
            w.qtensor().and_then(|t| t.shape().dims().first().copied())
        };
        self.attn_qkv.is_none()
            && self.attn_q_norm.is_some()
            && self.attn_k_norm.is_some()
            && !self.flags.has_qkv_bias
            && self.flags.has_qk_norm
            && !self.qk_norm_is_full()
            && self.attn_v_norm_ones.is_none()
            && self.attn_sinks.is_none()
            && !self.no_rope
            && self.rope_rows.is_none()
            && self.rope_freq_factors.is_none()
            && (self.rope_dim == 0 || self.rope_dim == self.head_dim)
            && (self.has_q8_cache() || self.has_q4_cache())
            && width(wq) == Some(self.n_head * self.head_dim)
            && width(wk) == Some(self.n_kv_head * self.head_dim)
            && width(wv) == Some(self.n_kv_head * self.head_dim)
    }

    /// Whether the rows of a verify take the fused post-projection launch the decode step
    /// takes, with the Q/K norms (`Some(true)`) or without: the packed projection's route, or
    /// the launch over the split projections packed as one row.
    #[cfg(feature = "gpu")]
    fn rows_fused_route(&self, x: &Tensor) -> Result<Option<bool>> {
        if self.attn_qkv.is_some() && (self.flags.fused_qkv || self.attn_q.is_none()) {
            return self.fused_decode_route(&x.narrow(1, 0, 1)?, true);
        }
        Ok(self.split_fused_serves().then_some(true))
    }

    /// The decode step of a layer whose Q, K and V are three weights and whose heads are
    /// normed then rotated: one launch does both norms, both rotations and the cast that the
    /// general path spends four on, reading the three projections where they were written.
    /// `None` where this layer or this step is not one it serves; nothing has run then.
    #[cfg(feature = "gpu")]
    fn attend_split_fused(
        &mut self,
        x: &Tensor,
        index_pos: usize,
    ) -> Result<Option<(Tensor, bool)>> {
        let (b, seq, _) = x.dims3()?;
        let served = seq == 1
            && b == 1
            && x.device().is_cuda()
            && x.dtype() == crate::tensor::DType::F32
            && self.split_fused_serves();
        if !served {
            return Ok(None);
        }
        let (Some(wq), Some(wk), Some(wv)) = (
            self.attn_q.as_ref(),
            self.attn_k.as_ref(),
            self.attn_v.as_ref(),
        ) else {
            return Ok(None);
        };
        let (Some(q_norm), Some(k_norm)) = (self.attn_q_norm.as_ref(), self.attn_k_norm.as_ref())
        else {
            return Ok(None);
        };
        let (q, k, v) = match self.try_qkv_shared_q8_1(x)? {
            Some(qkv) => qkv,
            None => (wq.forward(x)?, wk.forward(x)?, wv.forward(x)?),
        };
        if [&q, &k, &v]
            .iter()
            .any(|t| t.dtype() != crate::tensor::DType::F32)
        {
            crate::tensor::bail!("split QKV decode: the projections must come back F32");
        }
        let f32_weight = |w: &Tensor| -> Result<Tensor> {
            if w.dtype() == crate::tensor::DType::F32 {
                Ok(w.clone())
            } else {
                w.to_dtype(crate::tensor::DType::F32)
            }
        };
        let (q_norm_w, k_norm_w, rms_eps) = (
            f32_weight(q_norm.weight())?,
            f32_weight(k_norm.weight())?,
            q_norm.eps() as f32,
        );
        // In a captured step the position is frozen, so the rotation reads the per-step
        // buffer's single row; eagerly it reads the full table at the position.
        let (src_cos, src_sin, kernel_pos) = match (&self.graph_rope_cos, &self.graph_rope_sin) {
            (Some(gc), Some(gs)) if self.graph_step() => (gc.clone(), gs.clone(), 0usize),
            _ => (self.cos.clone(), self.sin.clone(), index_pos),
        };
        let model_dtype = self.cos.dtype();
        let table = |t: Tensor| -> Result<Tensor> {
            let t = if t.device().same_device(&x.device()) {
                t
            } else {
                t.to_device(&x.device())?
            };
            if t.dtype() == model_dtype {
                Ok(t)
            } else {
                t.to_dtype(model_dtype)
            }
        };
        let (cos, sin) = (table(src_cos)?, table(src_sin)?);
        let q_scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt()) as f32;
        let rope_style = if self.flags.use_rope_i { 1 } else { 0 };

        let (q_h, k_h, v_h) = crate::inference::moe_cuda::attn_post_qkv_decode_qf32_split(
            &q,
            &k,
            &v,
            &q_norm_w,
            &k_norm_w,
            &cos,
            &sin,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            kernel_pos,
            rms_eps,
            q_scale,
            model_dtype,
            rope_style,
        )?;
        let q = q_h.reshape((1, self.n_head, 1, self.head_dim))?;
        let k = k_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
        let v = v_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
        let cache = self.quant_kv.as_mut().unwrap();
        if index_pos == 0 {
            cache.reset();
            self.kv_cache.reset();
        }
        cache
            .append(&k, &v)
            .map_err(|e| crate::tensor::Error::msg(format!("quantised KV append: {e}")))?;
        // Q carries the attention scale already, so the softmax takes none.
        let y = if self.has_q8_cache() {
            self.q8_decode_attention(&q, 1.0f32)?
        } else {
            let graph = self.graph_step();
            self.q4_decode_attention(&q, 1.0f64, graph)?
        };
        let y = y.reshape(&[b, seq, self.n_head * self.head_dim])?;
        Ok(Some((y, false)))
    }

    /// Phi2 shared-Q8_1 prelude. Pre-quantizes x_norm to Q8_1 once, then
    /// computes attn_qkv via mvq_via_pre_quantized_q8_1 (skipping the
    /// redundant in-QMatMul quantize). Returns (qkv, q8_1_buf) so the
    /// caller can reuse the buffer for ffn_up. Returns (None, None) on
    /// any incompatibility (caller falls back to QMatMul.forward).
    ///
    /// Saves ~1 launch per layer (the second quantize_q8_1 that ffn_up
    /// would otherwise re-do).
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    pub(super) fn try_phi2_shared_q8_1_qkv(
        &self,
        x_norm: &Tensor,
    ) -> Result<(
        Option<Tensor>,
        Option<crate::tensor::cuda_ext::CudaSlice<u8>>,
    )> {
        use crate::tensor::cuda_ext;
        use crate::tensor::quantized::QStorage;
        // Use fast_mmvq's plain kernel via `mvq_plain_any_via_shared_q8_1`
        // - dispatches by qstor dtype so it works for Q4_0 (moondream),
        // Q4_K, Q5_K, Q6_K, Q8_0. quantize_q8_1_fast_mmvq_f32 produces
        // the EXACT layout that the plain mvq kernels read (verified by
        // test_ln_qmm_gguf binary, max_diff=0 on real moondream weights).
        use crate::inference::quantized_cuda::{
            mvq_plain_any_via_shared_q8_1 as mvq_via_pre_quantized_q8_1,
            quantize_q8_1_fast_mmvq_f32 as _quantize_q8_1_pub,
        };

        let (b, seq, hidden) = match x_norm.dims3() {
            Ok(d) => d,
            Err(_) => return Ok((None, None)),
        };
        if !(seq == 1 && b == 1 && x_norm.device().is_cuda()) {
            return Ok((None, None));
        }
        if !(self.flags.is_phi2_simple_ffn && self.flags.parallel_attn && self.ffn_norm.is_none()) {
            return Ok((None, None));
        }
        if !self.flags.fused_qkv {
            return Ok((None, None));
        }
        // The prelude and the feed-forward it starts read attn_qkv, ffn_up and ffn_down as bare
        // quantised weights.
        // A projection without one, as an adapted projection, sends the layer to the general path.
        let attn_qkv = match &self.attn_qkv {
            Some(qm) => qm,
            None => return Ok((None, None)),
        };
        let attn_qkv_arc = match attn_qkv.bare_qtensor() {
            Some(q) => q.clone(),
            None => return Ok((None, None)),
        };
        if self.ffn_up.bare_qtensor().is_none() || self.ffn_down.bare_qtensor().is_none() {
            return Ok((None, None));
        }
        // Q4_K mvq fast path requires ncols multiple of 256.
        if !hidden.is_multiple_of(256) {
            return Ok((None, None));
        }
        // Skip when QKV has separate bias add that needs raw x before
        // quantize (phi2 has no qkv_bias; check to be safe).
        if self.flags.has_qkv_bias {
            return Ok((None, None));
        }

        let dev = x_norm.device().as_cuda_device()?;
        let x_f32 = if x_norm.dtype() == crate::tensor::DType::F32 {
            x_norm.clone()
        } else {
            x_norm.to_dtype(crate::tensor::DType::F32)?
        };
        let x_c = x_f32.contiguous()?;

        use crate::tensor::quantized::MATRIX_ROW_PADDING;
        let kx_padded = hidden.div_ceil(MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
        let y_size_bytes = (kx_padded / 32) * 36;
        let mut y_q8_1 = dev.alloc_zeros::<u8>(y_size_bytes)?;

        // Quantize x_norm -> Q8_1 buffer using fast_mmvq's quantize kernel
        // (same layout as what QMatMul.forward / fast_mmvq::try_fwd uses).
        // x_norm is on CUDA (checked above) so the raw-slice borrow holds.
        {
            let xs = cuda_ext::f32_slice_of(&x_c)?;
            let x_view = xs.view()?;
            _quantize_q8_1_pub(&x_view, &mut y_q8_1, hidden, &dev)
                .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        }

        // mvq attn_qkv via fast_mmvq's plain kernel (bypasses buggy IMMA).
        let qkv_out_rows = attn_qkv_arc.shape().dims()[0];
        let qstor = match attn_qkv_arc.storage() {
            QStorage::Cuda(s) => s,
            _ => return Ok((None, None)),
        };
        let qkv_cuda_st = mvq_via_pre_quantized_q8_1(qstor, &y_q8_1, hidden, qkv_out_rows, &dev)
            .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        let _ = qstor;

        let qkv = cuda_ext::tensor_from_cuda_storage(qkv_cuda_st, (1, 1, qkv_out_rows))?;

        Ok((Some(qkv), Some(y_q8_1)))
    }

    /// Whether this layer holds a (CUDA-only) Q8 KV cache. Always false on
    /// non-CUDA builds, where the quantized KV caches don't exist.
    #[cfg(feature = "gpu")]
    #[inline]
    pub(super) fn has_q8_cache(&self) -> bool {
        self.q8_kv().is_some()
    }
    #[cfg(not(feature = "gpu"))]
    #[inline]
    pub(super) fn has_q8_cache(&self) -> bool {
        false
    }
    #[cfg(feature = "gpu")]
    #[inline]
    pub(super) fn has_q4_cache(&self) -> bool {
        self.q4_kv().is_some()
    }

    /// The factored rotation frequencies the fused decode kernels take their angles from, one
    /// F32 per rotated pair; `None` without factors or when the table does not hold one entry
    /// per pair.
    pub(super) fn rope_freqs_for_kernel(&self) -> Option<Tensor> {
        let pairs = match self.rope_dim {
            0 => self.head_dim,
            d => d,
        } / 2;
        self.rope_factored_freqs
            .as_ref()
            .filter(|f| f.dtype() == crate::tensor::DType::F32 && f.elem_count() == pairs)
            .and_then(|f| f.flatten_all().ok())
    }

    /// Moves this layer's history from the quantised cache to the F-dtype cache and drops the
    /// quantised one. Errs when the history cannot be read back: attending over a truncated
    /// history would decode from wrong logits.
    #[cfg(feature = "gpu")]
    fn demote_quant_kv(&mut self, dtype: crate::tensor::DType) -> Result<()> {
        let mirrored = self.populate_dual_kv;
        demote_history(
            &mut self.quant_kv,
            &mut self.kv_cache,
            mirrored,
            |q| q.current_seq_len(),
            |q| q.dequantize_kv(dtype),
        )
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(super) fn q8_kv(&self) -> Option<&crate::inference::cache::q8_kv::Q8KvCache> {
        self.quant_kv.as_ref().and_then(|c| c.q8())
    }
    #[cfg(feature = "gpu")]
    #[inline]
    pub(super) fn q8_kv_mut(&mut self) -> Option<&mut crate::inference::cache::q8_kv::Q8KvCache> {
        self.quant_kv.as_mut().and_then(|c| c.q8_mut())
    }
    #[cfg(feature = "gpu")]
    #[inline]
    pub(super) fn q4_kv(&self) -> Option<&crate::inference::cache::q4_kv::Q4KvCache> {
        self.quant_kv.as_ref().and_then(|c| c.q4())
    }

    #[cfg(not(feature = "gpu"))]
    #[inline]
    pub(super) fn has_q4_cache(&self) -> bool {
        false
    }

    /// Run attention. If `shared_kv` is Some, skip K/V computation and use the
    /// provided cached (K, V) tensors from a reference layer (shared KV layers in Gemma4).
    #[inline]
    pub(super) fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv: Option<(Tensor, Tensor)>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
        #[cfg(feature = "gpu")] shared_kv_q8: Option<&crate::inference::cache::q8_kv::Q8KvCache>,
    ) -> Result<Tensor> {
        // The shared-KV-Q8 fast path (try_forward_attn_shared_q8) is
        // numerically unverified against the standard path - keep the
        // safe legacy fallback. Re-enable when validated.
        #[cfg(feature = "gpu")]
        let _ = shared_kv_q8;
        let own = self.forward_attn_inner(x, mask, index_pos, shared_kv, None, donor_f16)?;
        if self.tp_shards.is_empty() {
            return Ok(own);
        }
        // A tensor-parallel layer: each share attends with its heads and its cache on its card
        // and projects its heads' slice of the output; the partial outputs sum here.
        let comms = self.tp_comms.clone();
        let inputs = super::tp_send_out(x, &self.tp_shards, comms.as_deref())?;
        let mut parts = Vec::with_capacity(self.tp_shards.len());
        for (shard, xs) in self.tp_shards.iter_mut().zip(inputs) {
            let m = mask.map(|m| m.to_device(&shard.cos.device())).transpose()?;
            parts.push(shard.forward_attn(
                &xs,
                m.as_ref(),
                index_pos,
                None,
                None,
                #[cfg(feature = "gpu")]
                None,
            )?);
        }
        super::tp_sum(own, parts, comms.as_deref())
    }

    /// Variant of forward_attn that takes a pre-computed QKV F32 tensor.
    /// When present, the inner path skips its own attn_qkv.forward call
    /// and uses the supplied qkv. Used by the phi2 shared-Q8_1 fast path
    /// where attn_qkv and ffn_up share a single pre-quantized x_norm.
    pub(super) fn forward_attn_with_qkv(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv: Option<(Tensor, Tensor)>,
        pre_computed_qkv: Option<&Tensor>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
    ) -> Result<Tensor> {
        self.forward_attn_inner(x, mask, index_pos, shared_kv, pre_computed_qkv, donor_f16)
    }

    pub(super) fn forward_attn_inner(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv: Option<(Tensor, Tensor)>,
        pre_computed_qkv: Option<&Tensor>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
    ) -> Result<Tensor> {
        if self.alibi_slopes.is_some() && !matches!(x.device(), Device::Cpu) {
            crate::tensor::bail!("ALiBi attention runs on the host only");
        }
        // A step past the card's positions attends through the host tier, row by row for a
        // verify.
        if shared_kv.is_none() && self.kv_tier_takes(index_pos, x.dim(1)?) {
            return self.forward_attn_tiered(x, mask, index_pos, pre_computed_qkv);
        }
        if self.attends_rows_as_decode(x, &shared_kv)? {
            return self.forward_attn_rows_as_decode(x, index_pos, pre_computed_qkv, donor_f16);
        }
        if let Some(y) = self.forward_shared_rows_as_decode(
            x,
            index_pos,
            &shared_kv,
            pre_computed_qkv,
            donor_f16,
        )? {
            return Ok(y);
        }
        let projected = pre_computed_qkv.map(|t| Projected::Qkv(t.clone()));
        let (y, via_graph_buffer) =
            self.attend(x, mask, index_pos, shared_kv, projected, donor_f16)?;
        if index_pos == 0 && x.dim(1)? > 1 {
            if let Some(dir) = super::draft_head::probe_dir() {
                let k0 = ATTN_PROBE_CALLS
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .saturating_sub(1);
                super::draft_head::dump_rows(dir, &format!("attn{k0}_y"), &y);
            }
        }
        let y = self.gate_attention(x, y)?;
        self.attn_output_projection(&y, via_graph_buffer)
    }

    /// The attention output gated by `sigmoid(attn_gate(x))` on a layer with an output
    /// gate, unchanged otherwise.
    pub(super) fn gate_attention(&self, x: &Tensor, y: Tensor) -> Result<Tensor> {
        match &self.attn_gate {
            Some(gate) => {
                let logit = gate.forward(x)?;
                #[cfg(feature = "gpu")]
                if let Some(gated) = crate::inference::kernel::fused::sigmoid_mul_f16(&logit, &y)? {
                    return Ok(gated);
                }
                let g = crate::tensor::ops::sigmoid(&logit.to_dtype(DType::F32)?)?;
                y.to_dtype(DType::F32)?.mul(&g)?.to_dtype(y.dtype())
            }
            None => Ok(y),
        }
    }

    /// Whether a multi-row call runs each row as the one-token decode step it stands for.
    /// A draft verify asks for it (`DecodeOrder`); the rows then see exactly the arithmetic
    /// of the steps they replace, on a card and on the host. Layers reading a donor's cache
    /// keep the batched path: the donor has already appended every row, so a row alone would
    /// see the rows after it.
    fn attends_rows_as_decode(
        &self,
        x: &Tensor,
        shared_kv: &Option<(Tensor, Tensor)>,
    ) -> Result<bool> {
        let (b, seq, _) = x.dims3()?;
        Ok(seq > 1
            && b == 1
            && shared_kv.is_none()
            && crate::tensor::quantized::DecodeOrder::active())
    }

    /// A verify's rows through a layer that reads a donor's cache, each row the decode step it
    /// stands for: it attends the donor's rows up to its own position, with no mask.
    /// The donor has already appended every row of the verify, the last `seq` of its rows.
    /// `None`, with nothing done, where the call is not such a verify.
    ///
    /// On the host, a donor's F16 store that serves this layer keeps its own row-wise verify
    /// (`cpu_shared_f16_attention`): a row alone would read the store whole.
    fn forward_shared_rows_as_decode(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        shared_kv: &Option<(Tensor, Tensor)>,
        pre_computed_qkv: Option<&Tensor>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
    ) -> Result<Option<Tensor>> {
        let (b, seq, _) = x.dims3()?;
        let Some((k, v)) = shared_kv else {
            return Ok(None);
        };
        let my_window = self.sliding_window.filter(|&w| w > 0);
        let store_serves = matches!(x.device(), Device::Cpu)
            && donor_f16.is_some_and(|c| !c.is_empty() && c.window() == my_window);
        if seq < 2
            || b != 1
            || pre_computed_qkv.is_some()
            || store_serves
            || !crate::tensor::quantized::DecodeOrder::active()
        {
            return Ok(None);
        }
        let total = k.dim(2)?;
        if total < seq {
            return Ok(None);
        }
        let base = total - seq;
        // On the host, the rows take one call: their queries are made together, each as its step
        // makes it under the decode order, and each row attends as its step over the donor's rows
        // up to its own, read in place.
        // Positional biases take the call of each row.
        if matches!(x.device(), Device::Cpu) && self.alibi_slopes.is_none() {
            self.donor_rows = Some(base);
            let attended =
                self.attend(x, None, index_pos, Some((k.clone(), v.clone())), None, None);
            self.donor_rows = None;
            let (y, via_graph_buffer) = attended?;
            let y = self.gate_attention(x, y)?;
            return Ok(Some(self.attn_output_projection(&y, via_graph_buffer)?));
        }
        let mut ys = Vec::with_capacity(seq);
        for r in 0..seq {
            let row = x.narrow(1, r, 1)?;
            let len = base + r + 1;
            let history = Some((k.narrow(2, 0, len)?, v.narrow(2, 0, len)?));
            let (y, via_graph_buffer) =
                self.attend(&row, None, index_pos + r, history, None, None)?;
            let y = self.gate_attention(&row, y)?;
            ys.push(self.attn_output_projection(&y, via_graph_buffer)?);
        }
        // MEMORY: bounded by 1 forward's rows: 1 attention row a position.
        Ok(Some(Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1)?))
    }

    /// The attention block over `x`'s rows, each row through the decode step at its own
    /// position: the projections run batched (row-exact under `DecodeOrder`), then the rows
    /// rotate, append and attend in one launch each where the Q8 decode attention serves them,
    /// or one by one as a one-token forward would.
    fn forward_attn_rows_as_decode(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        pre_computed_qkv: Option<&Tensor>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
    ) -> Result<Tensor> {
        let seq = x.dim(1)?;
        let row = |t: &Tensor, r: usize| t.narrow(1, r, 1);
        let packed = match pre_computed_qkv {
            Some(qkv) => Some(qkv.clone()),
            None if self.flags.fused_qkv || self.attn_q.is_none() => {
                Some(self.attn_qkv.as_ref().unwrap().forward(x)?)
            }
            None => None,
        };
        // The rows of a recorded verify: their positions and rotation rows come from the
        // verify's buffers, as the step's come from the graph's.
        #[cfg(feature = "gpu")]
        let recorded = self.graph_step() && self.verify_rope_cos.is_some();
        #[cfg(feature = "gpu")]
        if let Some(qkv) = packed.as_ref() {
            if recorded && self.rows_fused_route(x)?.is_some() {
                let y = self.attend_rows_packed_recorded(x, qkv)?;
                let y = self.gate_attention(x, y)?;
                return self.attn_output_projection(&y, false);
            }
            if let Some(y) = self.attend_rows_packed(x, index_pos, qkv)? {
                let y = self.gate_attention(x, y)?;
                return self.attn_output_projection(&y, false);
            }
            if let Some(y) = self.attend_rows_unfused_packed(x, index_pos, qkv, recorded)? {
                let y = self.gate_attention(x, y)?;
                return self.attn_output_projection(&y, false);
            }
            if recorded {
                crate::tensor::bail!("a recorded verify's rows take the decode step's launches");
            }
        }
        let projected: Vec<Projected> = if let Some(qkv) = packed {
            (0..seq)
                .map(|r| row(&qkv, r).map(Projected::Qkv))
                .collect::<Result<_>>()?
        } else {
            #[cfg(feature = "gpu")]
            let shared = self.try_qkv_shared_q8_1(x)?;
            #[cfg(not(feature = "gpu"))]
            let shared: Option<(Tensor, Tensor, Tensor)> = None;
            let (q, k, v) = match shared {
                Some(qkv) => qkv,
                None => {
                    let q = self.attn_q.as_ref().unwrap().forward(x)?;
                    let k = self.attn_k.as_ref().unwrap().forward(x)?;
                    let v = match self.attn_v.as_ref() {
                        Some(wv) => wv.forward(x)?,
                        None => k.clone(),
                    };
                    (q, k, v)
                }
            };
            // Heads the step norms and rotates in its fused launch over the three projections:
            // the rows' projections packed as one row each take the same launch over the rows.
            #[cfg(feature = "gpu")]
            if self.split_fused_serves() && q.dtype() == DType::F32 {
                // MEMORY: bounded by 1 forward's rows: the 3 projections side by side.
                let qkv = Tensor::cat(&[&q, &k, &v], crate::tensor::D::Minus1)?;
                if recorded {
                    let y = self.attend_rows_packed_recorded(x, &qkv)?;
                    let y = self.gate_attention(x, y)?;
                    return self.attn_output_projection(&y, false);
                }
                if let Some(y) = self.attend_rows_packed(x, index_pos, &qkv)? {
                    let y = self.gate_attention(x, y)?;
                    return self.attn_output_projection(&y, false);
                }
            }
            #[cfg(feature = "gpu")]
            if let Some(y) = self.attend_rows_split(index_pos, &q, &k, &v, false, recorded)? {
                let y = self.gate_attention(x, y)?;
                return self.attn_output_projection(&y, false);
            }
            #[cfg(feature = "gpu")]
            if recorded {
                crate::tensor::bail!("a recorded verify's rows take the decode step's launches");
            }
            (0..seq)
                .map(|r| Ok(Projected::Split(row(&q, r)?, row(&k, r)?, row(&v, r)?)))
                .collect::<Result<_>>()?
        };
        let mut ys = Vec::with_capacity(seq);
        for (r, p) in projected.into_iter().enumerate() {
            let (y, _) = self.attend(&row(x, r)?, None, index_pos + r, None, Some(p), donor_f16)?;
            ys.push(y);
        }
        // MEMORY: bounded by 1 forward's rows: 1 attention row a position.
        let y = Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1)?;
        let y = self.gate_attention(x, y)?;
        self.attn_output_projection(&y, false)
    }

    /// The attention of `x`'s rows, `[1, rows, hidden]` at `index_pos..`, from their packed
    /// projections `qkv` `[1, rows, total]`, each row exactly as its decode step attends: one
    /// fused norm and rotation launch, one append and one Q8 decode attention pair serve every
    /// row. `None`, with nothing done, where a decode step would take another kernel than these
    /// (a quantised cache other than Q8, a window, sinks, a V norm, partial rotation, the
    /// tensor-core decode, an unrotated or captured step); the caller then runs row by row.
    #[cfg(feature = "gpu")]
    fn attend_rows_packed(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        qkv: &Tensor,
    ) -> Result<Option<Tensor>> {
        let rows = x.dim(1)?;
        let route = self.rows_fused_route(x)?;
        let served = route.is_some()
            && self.rows_take_q8_decode(&x.device(), index_pos, rows)
            && !(self.rope_dim > 0 && self.rope_dim < self.head_dim);
        if !served {
            return Ok(None);
        }
        // The bias as the decode step adds it, before the rotation.
        let qkv = match self
            .attn_qkv_bias
            .as_ref()
            .filter(|_| self.flags.has_qkv_bias)
        {
            Some(b) => qkv.broadcast_add(b)?,
            None => qkv.clone(),
        };
        let total = self.n_head * self.head_dim + 2 * self.n_kv_head * self.head_dim;
        let qkv = qkv.reshape((rows, total))?.to_dtype(DType::F32)?;
        let norms = match route == Some(true) {
            true => {
                let (q_norm, k_norm) = (
                    self.attn_q_norm.as_ref().unwrap(),
                    self.attn_k_norm.as_ref().unwrap(),
                );
                Some((
                    q_norm.weight().to_dtype(DType::F32)?,
                    k_norm.weight().to_dtype(DType::F32)?,
                    q_norm.eps() as f32,
                ))
            }
            false => None,
        };
        // The split projections' launch reads the tables; the packed one takes the factored
        // frequencies where the layer has them.
        let rope_freqs = match self
            .rope_freqs_for_kernel()
            .filter(|_| self.attn_qkv.is_some())
        {
            Some(f) if !f.device().same_device(&x.device()) => Some(f.to_device(&x.device())?),
            f => f,
        };
        let model_dtype = self.cos.dtype();
        let table = |t: &Tensor| -> Result<Tensor> {
            let t = match t.device().same_device(&x.device()) {
                true => t.clone(),
                false => t.to_device(&x.device())?,
            };
            match t.dtype() == model_dtype {
                true => Ok(t),
                false => t.to_dtype(model_dtype),
            }
        };
        let (cos, sin) = (table(&self.cos)?, table(&self.sin)?);
        let q_scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt()) as f32;
        let (q, k, v) = crate::inference::moe_cuda::attn_post_qkv_decode_qf32_rows(
            &qkv,
            norms.as_ref().map(|(q, k, eps)| (q, k, *eps)),
            &cos,
            &sin,
            rope_freqs.as_ref(),
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            index_pos,
            rows,
            q_scale,
            model_dtype,
            if self.flags.use_rope_i { 1 } else { 0 },
        )?;
        // Q carries the attention scale, as the decode step's does.
        self.attend_rows_q8(&q, &k, &v, rows, 1.0, false).map(Some)
    }

    /// Why the rows of a recorded verify cannot go through this layer's attention, `None`
    /// when they can: the step's own launches over the rows (the fused norm and rotation over
    /// the projections packed as one row, or the unfused chain with the verify's rotation
    /// rows), every head rotated, the Q8 cache appended at the device position and attended by
    /// the split-K pair, with no window, sinks or V norm.
    #[cfg(feature = "gpu")]
    pub(super) fn recorded_rows_block(&self) -> Option<&'static str> {
        if !matches!(self.mixer, super::mixer::Mixer::Attention) {
            return Some("its token mixer is not attention");
        }
        let packed = self.attn_qkv.is_some() && (self.flags.fused_qkv || self.attn_q.is_none());
        if !packed && (self.attn_q.is_none() || self.attn_k.is_none() || self.attn_v.is_none()) {
            return Some("its projections are neither packed nor three weights");
        }
        if !self.has_q8_cache() {
            return Some("its cache is not Q8");
        }
        if self.no_rope || (self.rope_dim > 0 && self.rope_dim < self.head_dim) {
            return Some("its heads are not wholly rotated");
        }
        if self.rope_rows.is_some() {
            return Some("its rotation has rows of its own");
        }
        if self.flags.has_qk_norm && (self.attn_q_norm.is_none() || self.attn_k_norm.is_none()) {
            return Some("its Q/K norm has no weights");
        }
        let biased = match packed {
            true => self.attn_qkv_bias.is_some(),
            false => {
                self.attn_q_bias.is_some()
                    && self.attn_k_bias.is_some()
                    && self.attn_v_bias.is_some()
            }
        };
        if self.flags.has_qkv_bias && !biased {
            return Some("its bias is not where its projections are");
        }
        if self.rope_freq_factors.is_some() && self.rope_freqs_for_kernel().is_none() {
            return Some("its rotation's factors have no frequencies");
        }
        if self.attn_v_norm_ones.is_some() {
            return Some("its values are normed");
        }
        if self.attn_sinks.is_some() {
            return Some("its attention has sinks");
        }
        if self.sliding_window.is_some() {
            return Some("its attention slides a window");
        }
        if self.populate_dual_kv || self.context.is_some() {
            return Some("its cache is not its own");
        }
        if self.n_kv_head == 0
            || !self.n_head.is_multiple_of(self.n_kv_head)
            || !splitk_serves(self.n_head, self.n_kv_head, self.head_dim)
        {
            return Some("its heads do not take the split-K decode");
        }
        None
    }

    /// [`Self::attend_rows_packed`] for the rows of a recorded verify: each row's position is
    /// the cache's device position plus its index, and its rotation row is the verify's. The
    /// rows join the cache in one launch at that position and the split-K pair attends them;
    /// nothing in it reads the host, so a graph replays it at the position of its day.
    #[cfg(feature = "gpu")]
    fn attend_rows_packed_recorded(&mut self, x: &Tensor, qkv: &Tensor) -> Result<Tensor> {
        if let Some(why) = self.recorded_rows_block() {
            crate::tensor::bail!("a recorded verify's rows: {why}");
        }
        let rows = x.dim(1)?;
        let with_norm = self.rows_fused_route(x)?.ok_or_else(|| {
            crate::tensor::Error::msg("a recorded verify's rows take the fused decode launch")
        })?;
        let (cos_rows, sin_rows) = match (&self.verify_rope_cos, &self.verify_rope_sin) {
            (Some(c), Some(s)) => (c.narrow(0, 0, rows)?, s.narrow(0, 0, rows)?),
            _ => crate::tensor::bail!("the rotation tables of the verify's rows are not in place"),
        };
        // The bias as the decode step adds it, before the rotation.
        let qkv = match self
            .attn_qkv_bias
            .as_ref()
            .filter(|_| self.flags.has_qkv_bias)
        {
            Some(b) => qkv.broadcast_add(b)?,
            None => qkv.clone(),
        };
        let total = self.n_head * self.head_dim + 2 * self.n_kv_head * self.head_dim;
        let qkv = qkv.reshape((rows, total))?.to_dtype(DType::F32)?;
        let norms = match with_norm {
            true => {
                let (q_norm, k_norm) = (
                    self.attn_q_norm.as_ref().unwrap(),
                    self.attn_k_norm.as_ref().unwrap(),
                );
                Some((
                    q_norm.weight().to_dtype(DType::F32)?,
                    k_norm.weight().to_dtype(DType::F32)?,
                    q_norm.eps() as f32,
                ))
            }
            false => None,
        };
        // The verify's rows carry the rotation's factors already, as the step's row does.
        let model_dtype = self.cos.dtype();
        let table = |t: Tensor| -> Result<Tensor> {
            match t.dtype() == model_dtype {
                true => Ok(t),
                false => t.to_dtype(model_dtype),
            }
        };
        let (cos, sin) = (table(cos_rows)?, table(sin_rows)?);
        let q_scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt()) as f32;
        let (q, k, v) = crate::inference::moe_cuda::attn_post_qkv_decode_qf32_rows(
            &qkv,
            norms.as_ref().map(|(q, k, eps)| (q, k, *eps)),
            &cos,
            &sin,
            None,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            0,
            rows,
            q_scale,
            model_dtype,
            if self.flags.use_rope_i { 1 } else { 0 },
        )?;
        if !self.rows_take_q8_recorded() {
            crate::tensor::bail!("a recorded verify's rows: the Q8 cache is not primed");
        }
        // Q carries the attention scale, as the decode step's does.
        self.attend_rows_q8(&q, &k, &v, rows, 1.0, true)
    }

    /// Whether a decode step's Q8 attention takes the split-K kernel pair (GQA heads the kernel
    /// takes) rather than the score and softmax-output pair, as `q8_decode_attention` picks.
    #[cfg(feature = "gpu")]
    fn decode_takes_splitk(&self) -> bool {
        splitk_serves(self.n_head, self.n_kv_head, self.head_dim)
    }

    /// Whether the decode step of each of `rows` tokens at `index_pos..` on `device` appends to
    /// the Q8 cache and attends through the kernel pair [`Self::attend_rows_q8`] runs for it:
    /// an eager step over a layer of its own, heads a pair takes, and no window, sinks or V norm.
    #[cfg(feature = "gpu")]
    fn rows_take_q8_decode(&self, device: &Device, index_pos: usize, rows: usize) -> bool {
        let n_q_per_kv = self.n_head / self.n_kv_head.max(1);
        let heads_ok = match self.decode_takes_splitk() {
            true => (1..=16).contains(&n_q_per_kv),
            false => {
                crate::inference::cache::kv_core::kv_shape_supported(self.head_dim, n_q_per_kv)
            }
        };
        self.rows_take_q8_pair(heads_ok)
            && !self.graph_step()
            && !crate::tensor::cuda_ext::capture_active(device)
            && index_pos > 0
            && self.q8_kv().is_some_and(|c| {
                c.current_seq_len() == index_pos && index_pos + rows <= c.max_seq_padded()
            })
    }

    /// Whether the rows of a recorded verify append to the Q8 cache at its device position and
    /// attend through the split-K pair [`Self::attend_rows_q8`] records for them: a layer of its
    /// own, heads the pair takes, no window, sinks or V norm, the position primed.
    #[cfg(feature = "gpu")]
    fn rows_take_q8_recorded(&self) -> bool {
        self.rows_take_q8_pair(self.decode_takes_splitk())
            && self.q8_kv().is_some_and(|c| c.cur_pos_dev_ptr().is_some())
    }

    /// What [`Self::rows_take_q8_decode`] and [`Self::rows_take_q8_recorded`] both ask of the
    /// layer, `heads_ok` being the kernel pair's own word on the heads.
    #[cfg(feature = "gpu")]
    fn rows_take_q8_pair(&self, heads_ok: bool) -> bool {
        self.has_q8_cache()
            && self.context.is_none()
            && !self.populate_dual_kv
            && self.attn_v_norm_ones.is_none()
            && self.attn_sinks.is_none()
            && self.sliding_window.is_none()
            && self.n_kv_head > 0
            && self.n_head.is_multiple_of(self.n_kv_head)
            && heads_ok
    }

    /// Appends `rows` tokens' K and V (`[rows * n_kv, hd]`) to the Q8 cache and attends each
    /// token's query (`[rows * n_q, hd]`) over the keys up to its own, scores scaled by
    /// `scale`: `[1, rows, n_q * hd]`, each row the decode step's. The rows of a `recorded`
    /// verify go in at the cache's device position and are attended from there.
    #[cfg(feature = "gpu")]
    fn attend_rows_q8(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        rows: usize,
        scale: f32,
        recorded: bool,
    ) -> Result<Tensor> {
        let attn_out_dim = self.n_head * self.head_dim;
        let splitk = self.decode_takes_splitk();
        let cache = self
            .q8_kv_mut()
            .ok_or_else(|| crate::tensor::Error::msg("verify rows: no Q8 cache"))?;
        let q = q.to_dtype(DType::F32)?;
        let y = match (recorded, splitk) {
            (true, _) => cache
                .append_rows_recorded(k, v, rows)
                .and_then(|()| cache.attn_flash_splitk_decode_rows_recorded(&q, rows, scale)),
            (false, true) => cache
                .append_rows(k, v, rows)
                .and_then(|()| cache.attn_flash_splitk_decode_rows(&q, rows, scale)),
            (false, false) => cache
                .append_rows(k, v, rows)
                .and_then(|()| cache.attn_chain_decode_rows(&q, rows, scale)),
        }
        .map_err(|e| crate::tensor::Error::msg(format!("verify rows: {e}")))?;
        y.reshape((1, rows, attn_out_dim))
    }

    /// The attention of `x`'s rows at `index_pos..` from their packed projections `qkv`
    /// `[1, rows, total]` where the decode step takes the unfused chain over them: the packed
    /// bias where the layer has one, then the split rows through [`Self::attend_rows_split`].
    /// `None`, with nothing done, where the decode step takes the fused launch or that chain
    /// does not serve the rows.
    #[cfg(feature = "gpu")]
    fn attend_rows_unfused_packed(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        qkv: &Tensor,
        recorded: bool,
    ) -> Result<Option<Tensor>> {
        if self
            .fused_decode_route(&x.narrow(1, 0, 1)?, true)?
            .is_some()
        {
            return Ok(None);
        }
        let qkv = match self
            .attn_qkv_bias
            .as_ref()
            .filter(|_| self.flags.has_qkv_bias)
        {
            Some(b) => qkv.broadcast_add(b)?,
            None => qkv.clone(),
        };
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_kv_head * self.head_dim;
        let q = qkv.narrow(crate::tensor::D::Minus1, 0, q_dim)?;
        let k = qkv.narrow(crate::tensor::D::Minus1, q_dim, kv_dim)?;
        let v = qkv.narrow(crate::tensor::D::Minus1, q_dim + kv_dim, kv_dim)?;
        self.attend_rows_split(index_pos, &q, &k, &v, true, recorded)
    }

    /// The attention of a verify's rows at `index_pos..` from their projections `q`, `k`, `v`
    /// (`[1, rows, heads * hd]`, before their biases), each row exactly as its decode step
    /// attends through the unfused chain: biases, rotation, one append and one Q8 decode
    /// attention pair for every row. `packed` says they are slices of one packed projection,
    /// its packed bias already added where the layer has one. The rows of a `recorded` verify
    /// rotate by the verify's tables and join the cache at its device position. `None`, with
    /// nothing done, where a decode step would take another path (see
    /// [`Self::rows_take_q8_decode`]; rotation rows of its own, a V shared with K).
    #[cfg(feature = "gpu")]
    fn attend_rows_split(
        &mut self,
        index_pos: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        packed: bool,
        recorded: bool,
    ) -> Result<Option<Tensor>> {
        let (b, rows, _) = q.dims3()?;
        let norms_ok = !self.flags.has_qk_norm
            || (self.attn_q_norm.is_some() && self.attn_k_norm.is_some())
            || self.qk_norm_is_full();
        let component_bias = self.flags.has_qkv_bias && !(packed && self.attn_qkv_bias.is_some());
        let cache_ok = match recorded {
            true => self.rows_take_q8_recorded(),
            false => self.rows_take_q8_decode(&q.device(), index_pos, rows),
        };
        let served = b == 1
            && cache_ok
            && norms_ok
            && self.rope_rows.is_none()
            && (packed || self.attn_v.is_some())
            && (!component_bias
                || (self.attn_q_bias.is_some()
                    && self.attn_k_bias.is_some()
                    && self.attn_v_bias.is_some()));
        if !served {
            return Ok(None);
        }
        let tables = match recorded {
            true => match (&self.verify_rope_cos, &self.verify_rope_sin) {
                (Some(c), Some(s)) => Some((c.narrow(0, 0, rows)?, s.narrow(0, 0, rows)?)),
                _ => crate::tensor::bail!(
                    "the rotation tables of the verify's rows are not in place"
                ),
            },
            false => None,
        };
        let (mut q, mut k, mut v) = (q.clone(), k.clone(), v.clone());
        if component_bias {
            q = q.broadcast_add(self.attn_q_bias.as_ref().unwrap())?;
            k = k.broadcast_add(self.attn_k_bias.as_ref().unwrap())?;
            v = v.broadcast_add(self.attn_v_bias.as_ref().unwrap())?;
        }
        // The Q/K norms where the decode step takes them: over the whole projection before the
        // head split, or per head after it.
        let qk_norm_full = self.qk_norm_is_full();
        if qk_norm_full {
            if let (Some(q_norm), Some(k_norm)) = (&self.attn_q_norm, &self.attn_k_norm) {
                q = q_norm.forward(&q.contiguous()?)?;
                k = k_norm.forward(&k.contiguous()?)?;
            }
        }
        let (n_head, n_kv, hd) = (self.n_head, self.n_kv_head, self.head_dim);
        let mut q = q.reshape((1, rows, n_head, hd))?.transpose(1, 2)?;
        let mut k = k.reshape((1, rows, n_kv, hd))?.transpose(1, 2)?;
        if self.flags.has_qk_norm && !qk_norm_full {
            if let (Some(q_norm), Some(k_norm)) = (&self.attn_q_norm, &self.attn_k_norm) {
                q = q_norm.forward(&q.contiguous()?)?;
                k = k_norm.forward(&k.contiguous()?)?;
            }
        }
        let (q, k) = match tables.as_ref() {
            Some((cos, sin)) => (
                self.apply_rotary_with(&q, cos, sin)?,
                self.apply_rotary_with(&k, cos, sin)?,
            ),
            None => (
                self.apply_rotary_emb(&q, index_pos)?,
                self.apply_rotary_emb(&k, index_pos)?,
            ),
        };
        // Token-major, as the cache and the kernels hold them.
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.contiguous()?;
        let scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt()) as f32;
        self.attend_rows_q8(&q, &k, &v, rows, scale, recorded)
            .map(Some)
    }

    /// Whether the fused decode (projection, norms, rotation and cache write in one launch)
    /// serves this step of `x` `[b, seq, hidden]`: `Some(true)` with the Q/K norms, `Some(false)`
    /// without, `None` for the unfused chain. `own_kv` is false when the layer reads another
    /// layer's K/V.
    pub(super) fn fused_decode_route(&self, x: &Tensor, own_kv: bool) -> Result<Option<bool>> {
        let (b, seq, _) = x.dims3()?;
        let allow_partial_rope = true;
        let rope_ok = self.rope_dim == 0
            || self.rope_dim == self.head_dim
            || (allow_partial_rope
                && self.rope_dim > 0
                && self.rope_dim < self.head_dim
                && self.rope_dim.is_multiple_of(2));
        let want_apq_fast = seq == 1
            && b == 1
            && x.device().is_cuda()
            && self.attn_qkv.is_some()
            && rope_ok
            // The fused kernels rotate every head: a layer without RoPE takes the unfused path.
            && !self.no_rope
            && self.rope_rows.is_none()
            // Factored frequencies hold one entry per rotated pair; factors without them
            // take the unfused path.
            && (self.rope_freq_factors.is_none() || self.rope_freqs_for_kernel().is_some())
            // NOTE: graph mode is now ALLOWED here (was gated out by
            // graph_rope_cos.is_none()). In graph mode the fused kernel reads
            // RoPE from the per-step-updated graph_rope_cos/sin buffer (index 0)
            // instead of self.cos[index_pos] - see the cos/sin selection below.
            && own_kv
            && self.context.is_none();
        // The fused kernel normalises each head and rotates all of its lanes; a norm over the
        // whole projection, or a rotation of part of the head, takes the unfused path.
        let want_apq_with_norm = self.flags.has_qk_norm
            && self.attn_q_norm.is_some()
            && self.attn_k_norm.is_some()
            && !self.qk_norm_is_full()
            && (self.rope_dim == 0 || self.rope_dim == self.head_dim);
        let want_apq_no_norm = !self.flags.has_qk_norm
            // qwen2-family biases are added as one broadcast_add on the qkv
            // tensor before the fused norm+RoPE+cast kernel.
            && (!self.flags.has_qkv_bias || self.attn_qkv_bias.is_some());
        // A no-norm layer takes the fused path over a Q8 cache or an F-dtype one; over a Q4
        // cache it takes the unfused chain.
        // GH_APQ enable gate. Previously had a buggy-shape exclusion for
        // GQA hd=128 - that bug was actually a downstream DOUBLE-SCALING
        // issue in attn_softmax_output_graph (fixed at the call site:
        // GH_APQ pre-scales Q by q_scale, so the softmax kernel must
        // receive scale=1.0, not q_scale). The shape exclusion is no
        // longer needed.
        // GH_APQ fused QKV+norm+RoPE+cast - default-on for all supported
        // shapes after the fix (commit e23e7a6) corrected the
        // Q8 dev_pos cur_pos_dev off-by-one that previously hid attention
        // numerical issues for GQA hd=128. Re-enabled unconditionally.
        let disable_apq = false;
        // A captured decode takes the fused path wherever the eager decode does, so a
        // replayed step computes what an eager one would. gemma4 (a V RMS-norm,
        // attn_v_norm_ones = Some) is the exception: its graph mode keeps the unfused path.
        let graph_fused_ok = !self.graph_step() || self.attn_v_norm_ones.is_none();
        // The F-dtype body serves the no-norm layers that rotate the whole head, and the
        // sink layers (whose history is F-dtype), in an eager step.
        let f_dtype_body = !self.has_q8_cache() && !self.has_q4_cache();
        let f_dtype_ok = !self.graph_step()
            && (self.rope_dim == 0 || self.rope_dim == self.head_dim)
            && (!self.flags.has_qkv_bias || self.attn_qkv_bias.is_some());
        let served = want_apq_fast
            && !disable_apq
            && graph_fused_ok
            && if self.attn_sinks.is_some() {
                f_dtype_body && f_dtype_ok && (want_apq_with_norm || want_apq_no_norm)
            } else {
                want_apq_with_norm
                    || (want_apq_no_norm && (self.has_q8_cache() || (f_dtype_body && f_dtype_ok)))
            };
        Ok(served.then_some(want_apq_with_norm))
    }

    /// The output projection of the attention block. A decode step whose attention came
    /// through the general path lands in the graph's stable buffer when one is set.
    pub(super) fn attn_output_projection(
        &self,
        y: &Tensor,
        via_graph_buffer: bool,
    ) -> Result<Tensor> {
        let raw = self.attn_output.forward(y)?;
        if via_graph_buffer && y.dim(1)? == 1 {
            if let Some(buf) = self.graph_attn_proj_buffer.as_ref() {
                let buf_d = buf.dim(crate::tensor::D::Minus1).unwrap_or(0);
                let raw_d = raw.dim(crate::tensor::D::Minus1).unwrap_or(0);
                if buf_d == raw_d && buf_d > 0 {
                    buf.slice_set(&raw, 0, 0)?;
                    return Ok(buf.clone());
                }
            }
        }
        Ok(raw)
    }

    /// The attention block up to its output projection: `y` `[b, seq, n_head*head_dim]`,
    /// and whether the projection of it routes through the graph's stable buffer.
    /// `projected` carries the Q/K/V projections of `x` when they were computed ahead.
    pub(super) fn attend(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv: Option<(Tensor, Tensor)>,
        projected: Option<Projected>,
        donor_f16: Option<&crate::inference::cache::cpu_f16_kv::CpuF16Kv>,
    ) -> Result<(Tensor, bool)> {
        let (b, seq, _) = x.dims3()?;
        // A step through the host tier takes the unfused projections, then the tier's attention.
        let tiered = shared_kv.is_none() && self.kv_tier_takes(index_pos, seq);

        // The fused paths read the layer's own caches; a cache cut over cards is read below.
        #[cfg(feature = "gpu")]
        if projected.is_none() && shared_kv.is_none() && self.context.is_none() && !tiered {
            if let Some(done) = self.attend_split_fused(x, index_pos)? {
                return Ok(done);
            }
        }

        // --- Fused QKV+norm+RoPE fast path (Qwen3-style models) -----------
        // Single fused launch covers wqkv + q_norm + k_norm + RoPE + cast,
        // replacing ~6 ops with 1. Conditions: single-token decode, CUDA,
        // has fused QKV. Frequency factors divide each rotation's frequency
        // inside the kernel; a sink layer attends through the sink decode.
        // Routes through Q8 fast attn path if q8_kv_cache active, else
        // through the F-dtype kv_cache + standard_attention path.
        // Two variants: with-norm (qwen3, gemma3 - has_qk_norm) and
        // no-norm (qwen2, llama, mistral - no q_norm/k_norm).
        // Partial RoPE (rope_dim < head_dim, e.g. phi2 with rope_dim=32,
        // head_dim=64) routed through attn_post_qkv_decode_qf32_no_norm_partial_rope.
        // Combined with the dev_pos attn_scores/softmax_output and the Q8
        // KV auto-promote, this gives moondream decode +30 % (273 -> 355
        // tok/s) vs the dispatcher building Q/K/V separately then doing
        // partial RoPE via facade's standard chain.
        let route = match tiered {
            true => None,
            false => self.fused_decode_route(x, shared_kv.is_none())?,
        };
        let want_apq_fast = route.is_some();
        let want_apq_with_norm = route == Some(true);
        if want_apq_fast {
            use std::sync::atomic::{AtomicBool, Ordering};
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    "🟩 GH_APQ fast path active (n_head={} n_kv={} hd={} q8_cache={} norm={})",
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                    self.has_q8_cache(),
                    if want_apq_with_norm { "yes" } else { "no" }
                );
            }

            // Fused QKV -> F32 flat buffer, unless the caller projected it ahead (the
            // phi2 shared-Q8_1 path, or a verify row).
            // qwen2-family bias: folded into qkv before reshape/cast so the kernel sees Q/K/V
            // with it, by the projection's own store when it projects here.
            let bias = self
                .attn_qkv_bias
                .as_ref()
                .filter(|_| self.flags.has_qkv_bias);
            let qkv = match (&projected, bias) {
                (Some(Projected::Qkv(pre)), Some(b)) => pre.broadcast_add(b)?,
                (Some(Projected::Qkv(pre)), None) => pre.clone(),
                (_, Some(b)) => self.attn_qkv.as_ref().unwrap().forward_bias(x, b)?,
                (_, None) => self.attn_qkv.as_ref().unwrap().forward(x)?,
            };
            let total = self.n_head * self.head_dim + 2 * self.n_kv_head * self.head_dim;
            let qkv_flat = qkv.reshape((qkv.elem_count() / total, total))?;
            let qkv_flat = if qkv_flat.dtype() == crate::tensor::DType::F32 {
                qkv_flat
            } else {
                qkv_flat.to_dtype(crate::tensor::DType::F32)?
            };

            // q_norm/k_norm are only needed in the with-norm path; load them lazily.
            let (q_norm_w, k_norm_w, rms_eps) = if want_apq_with_norm {
                let q_norm = self.attn_q_norm.as_ref().unwrap();
                let k_norm = self.attn_k_norm.as_ref().unwrap();
                let qw = q_norm.weight();
                let kw = k_norm.weight();
                let qw = if qw.dtype() == crate::tensor::DType::F32 {
                    qw.clone()
                } else {
                    qw.to_dtype(crate::tensor::DType::F32)?
                };
                let kw = if kw.dtype() == crate::tensor::DType::F32 {
                    kw.clone()
                } else {
                    kw.to_dtype(crate::tensor::DType::F32)?
                };
                (Some(qw), Some(kw), q_norm.eps() as f32)
            } else {
                (None, None, 0.0f32)
            };

            // RoPE source: in graph mode the position is frozen at capture, so the
            // fused kernel must read the per-step-updated single-row graph_rope_cos/sin
            // buffer at index 0 (update_rope_buffers refreshes its contents each step).
            // Outside graph mode, use the full cos/sin table indexed by index_pos.
            let (src_cos, src_sin, kernel_pos) = match (&self.graph_rope_cos, &self.graph_rope_sin)
            {
                (Some(gc), Some(gs)) if self.graph_step() => (gc.clone(), gs.clone(), 0usize),
                _ => (self.cos.clone(), self.sin.clone(), index_pos),
            };
            // The per-step row of a captured step carries the factors already; an eager step
            // takes each angle from the factored frequencies at the position.
            let rope_freqs = match self.graph_step() {
                true => None,
                false => match self.rope_freqs_for_kernel() {
                    Some(f) if !f.device().same_device(&x.device()) => {
                        Some(f.to_device(&x.device())?)
                    }
                    f => f,
                },
            };
            let rope_freqs = rope_freqs.as_ref();
            let cos = if !src_cos.device().same_device(&x.device()) {
                src_cos.to_device(&x.device())?
            } else {
                src_cos
            };
            let sin = if !src_sin.device().same_device(&x.device()) {
                src_sin.to_device(&x.device())?
            } else {
                src_sin
            };
            let model_dtype = self.cos.dtype();
            let cos = if cos.dtype() == model_dtype {
                cos
            } else {
                cos.to_dtype(model_dtype)?
            };
            let sin = if sin.dtype() == model_dtype {
                sin
            } else {
                sin.to_dtype(model_dtype)?
            };

            let attn_scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            let q_scale = attn_scale as f32;
            // The sink decode scales the scores itself, the sink term unscaled: Q stays as
            // rotated.
            let kernel_q_scale = if self.attn_sinks.is_some() {
                1.0f32
            } else {
                q_scale
            };
            let rope_style = if self.flags.use_rope_i { 1 } else { 0 };

            // A quantised cache (Q8 or Q4) holds the history: the fused kernels emit F32
            // Q/K/V, the row is appended to it and attended over it. Quantised caches exist
            // only on CUDA builds.
            let use_quant = self.has_q8_cache() || self.has_q4_cache();
            if use_quant {
                #[cfg(feature = "gpu")]
                {
                    // Quantised path: emit Q & V as F32 (skip downstream casts).
                    //
                    // CRITICAL: the three branches below differ in whether Q gets
                    // pre-scaled by q_scale (1/sqrt(hd)) inside GH_APQ. The
                    // downstream `attn_softmax_output_graph` call multiplies
                    // scores by its `scale` arg - so we must pass q_scale=1.0
                    // when Q is pre-scaled (with_norm + no_norm full_rope) and
                    // pass q_scale when Q is NOT pre-scaled (partial_rope).
                    // Mismatch -> double-scale (with_norm/no_norm-full-rope  -
                    // softmax crushes flat, deepcoder/devstral hd=128 garbage,
                    // fixed by commit dc6f67b) or zero-scale (partial_rope  -
                    // softmax too sharp, moondream emits fragments).
                    let mut q_was_pre_scaled = true;
                    let (q_h, k_h, v_h) = if want_apq_with_norm {
                        crate::inference::moe_cuda::attn_post_qkv_decode_qf32(
                            &qkv_flat,
                            q_norm_w.as_ref().unwrap(),
                            k_norm_w.as_ref().unwrap(),
                            &cos,
                            &sin,
                            rope_freqs,
                            self.n_head,
                            self.n_kv_head,
                            self.head_dim,
                            kernel_pos,
                            rms_eps,
                            q_scale,
                            model_dtype,
                            rope_style,
                        )?
                    } else if self.rope_dim > 0 && self.rope_dim < self.head_dim {
                        // Partial RoPE (phi2/phi3: rope_dim=32, head_dim=64).
                        // Passes q_scale=1.0 so Q is NOT pre-scaled - downstream
                        // softmax applies the scale.
                        q_was_pre_scaled = false;
                        let (q, k, v) = crate::inference::moe_cuda::attn_post_qkv_decode_qf32_no_norm_partial_rope(
                        &qkv_flat, &cos, &sin, rope_freqs,
                        self.n_head, self.n_kv_head, self.head_dim,
                        self.rope_dim,
                        kernel_pos, 1.0f32, model_dtype, rope_style,
                    )?;
                        (q, k, v)
                    } else {
                        crate::inference::moe_cuda::attn_post_qkv_decode_qf32_no_norm(
                            &qkv_flat,
                            &cos,
                            &sin,
                            rope_freqs,
                            self.n_head,
                            self.n_kv_head,
                            self.head_dim,
                            kernel_pos,
                            q_scale,
                            model_dtype,
                            rope_style,
                        )?
                    };
                    let _ = (rms_eps, q_norm_w.as_ref(), k_norm_w.as_ref());
                    let q = q_h.reshape((1, self.n_head, 1, self.head_dim))?;
                    let k = k_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
                    let mut v = v_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
                    // gemma4: V also gets RMS-norm-no-weight (matches the
                    // standard_attention path). Use the reference fused single-launch
                    // rms_norm with a unit-weight tensor - replaces the manual
                    // sqr+mean+sqrt+div sequence (~5 launches) with 1.
                    if let Some(ones) = self.attn_v_norm_ones.as_ref() {
                        let v_f32 = if v.dtype() == crate::tensor::DType::F32 {
                            v.clone()
                        } else {
                            v.to_dtype(crate::tensor::DType::F32)?
                        };
                        let v_normed = crate::tensor::ops::rms_norm(&v_f32, ones, 1e-6f32)?;
                        v = if v_normed.dtype() == v.dtype() {
                            v_normed
                        } else {
                            v_normed.to_dtype(v.dtype())?
                        };
                    }

                    let cache = self.quant_kv.as_mut().unwrap();
                    if index_pos == 0 {
                        cache.reset();
                        self.kv_cache.reset();
                    }
                    cache.append(&k, &v).map_err(|e| {
                        crate::tensor::Error::msg(format!("quantised KV append: {e}"))
                    })?;

                    // BUG FIX: `cache.attn_output` uses the legacy
                    // 1024-thread Q8 kernel which hits CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
                    // at phi2's hd=64 register budget. Switch to
                    // the dev_pos kernel pair (16-warp x 512-thread) used by
                    // try_q8_graph_decode at line 1853. Requires cur_pos_dev to
                    // be primed (host current_seq_len is the slot count BEFORE
                    // append - after the append above, set it to current_seq_len-1).
                    // Softmax scale must complement upstream Q pre-scaling:
                    //   q_was_pre_scaled=true  (with_norm, no_norm full_rope) -> scale=1.0
                    //   q_was_pre_scaled=false (partial_rope, moondream)      -> scale=q_scale
                    // Wrong choice double-scales softmax (flat distribution -> garbage
                    // for hd=128 GQA) or zero-scales it (sharp -> fragments for
                    // moondream). See dc6f67b for the original double-scale fix.
                    let softmax_scale = if q_was_pre_scaled { 1.0f32 } else { q_scale };
                    let y_q8 = if self.has_q8_cache() {
                        self.q8_decode_attention(&q, softmax_scale)?
                    } else {
                        let graph = self.graph_step();
                        self.q4_decode_attention(&q, softmax_scale as f64, graph)?
                    };
                    let attn_out_dim = self.n_head * self.head_dim;
                    // At decode (seq==1) y_q8 is [b, n_head, 1, hd]; transpose(1,2)
                    // then reshape forces a contiguous copy whose order matches a
                    // direct reshape (a size-1 seq dim cannot reorder elements),
                    // so skip it - free view, bit-identical. seq>1 (prefill) still
                    // needs the real transpose.
                    let y = if seq == 1 {
                        y_q8.reshape(&[b, seq, attn_out_dim])?
                    } else {
                        y_q8.transpose(1, 2)?.reshape(&[b, seq, attn_out_dim])?
                    };
                    let _ = mask;
                    return Ok((y, false));
                }
            } else {
                // F-dtype path, with or without the Q/K norms. The fused kernels are
                // CUDA-only, so it is unreachable under --features cpu.
                #[cfg(not(feature = "gpu"))]
                #[allow(clippy::diverging_sub_expression)]
                let (q_h, k_h, v_h): (Tensor, Tensor, Tensor) =
                    unreachable!("fused F-dtype decode (attn_post_qkv_decode) is CUDA-only");
                #[cfg(feature = "gpu")]
                let (q_h, k_h, v_h) = if want_apq_with_norm {
                    crate::inference::moe_cuda::attn_post_qkv_decode(
                        &qkv_flat,
                        q_norm_w.as_ref().unwrap(),
                        k_norm_w.as_ref().unwrap(),
                        &cos,
                        &sin,
                        rope_freqs,
                        self.n_head,
                        self.n_kv_head,
                        self.head_dim,
                        kernel_pos,
                        rms_eps,
                        kernel_q_scale,
                        model_dtype,
                        rope_style,
                    )?
                } else {
                    crate::inference::moe_cuda::attn_post_qkv_decode_no_norm(
                        &qkv_flat,
                        &cos,
                        &sin,
                        rope_freqs,
                        self.n_head,
                        self.n_kv_head,
                        self.head_dim,
                        kernel_pos,
                        kernel_q_scale,
                        model_dtype,
                        rope_style,
                    )?
                };
                let q = q_h.reshape((1, self.n_head, 1, self.head_dim))?;
                let k_new = k_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
                let mut v_new = v_h.reshape((1, self.n_kv_head, 1, self.head_dim))?;
                // gemma4: V also gets RMS-norm-no-weight after extraction.
                if let Some(ones) = self.attn_v_norm_ones.as_ref() {
                    let v_f32 = if v_new.dtype() == crate::tensor::DType::F32 {
                        v_new.clone()
                    } else {
                        v_new.to_dtype(crate::tensor::DType::F32)?
                    };
                    let v_normed = crate::tensor::ops::rms_norm(&v_f32, ones, 1e-6f32)?;
                    v_new = if v_normed.dtype() == v_new.dtype() {
                        v_normed
                    } else {
                        v_normed.to_dtype(v_new.dtype())?
                    };
                }
                if index_pos == 0 {
                    self.kv_cache.reset();
                }
                // gemma4 F16 KV lever: store K/V at F16 so the growing-context
                // score/output matmuls read half the HBM bytes (the dominant
                // long-context decode cost) at ollama-parity precision. Q/norms/
                // RoPE stay F32; only the cached K/V and the two attention
                // matmuls below drop to F16. Keeps the prefill (standard path)
                // and decode (this GH_APQ path) cache dtype consistent.
                let (k_new, v_new) = if self.kv_f16 {
                    let k16 = if k_new.dtype() == crate::tensor::DType::F16 {
                        k_new
                    } else {
                        k_new.to_dtype(crate::tensor::DType::F16)?
                    };
                    let v16 = if v_new.dtype() == crate::tensor::DType::F16 {
                        v_new
                    } else {
                        v_new.to_dtype(crate::tensor::DType::F16)?
                    };
                    (k16, v16)
                } else {
                    (k_new, v_new)
                };
                // A sink layer appends as its unfused decode does and attends through the
                // sink decode, which adds each head's sink to the softmax denominator.
                if self.attn_sinks.is_some() {
                    let (k_all, v_all) = if self.kv_f16 && k_new.device().is_cuda() {
                        self.kv_cache.append_in_place(&k_new, &v_new)?;
                        match (self.kv_cache.k_buffer(), self.kv_cache.v_buffer()) {
                            (Some(kb), Some(vb)) => (kb, vb),
                            _ => crate::tensor::bail!("F16 cache: KV buffers missing after append"),
                        }
                    } else {
                        self.kv_cache.append(&k_new, &v_new)?
                    };
                    let kv_len = self.kv_cache.current_seq_len();
                    let y = self.sink_attention(&q, k_all, v_all, kv_len, None)?;
                    let y = y.reshape(&[b, seq, self.n_head * self.head_dim])?;
                    return Ok((y, false));
                }
                // An F16 cache is attended in place by the split-K decode; Q carries the
                // scale already.
                let in_place = self.kv_f16
                    && self.attn_softcap.is_none()
                    && self.alibi_slopes.is_none()
                    && k_new.dtype() == crate::tensor::DType::F16;
                let (k_full, v_full) = if in_place {
                    self.kv_cache.append_in_place(&k_new, &v_new)?;
                    #[cfg(feature = "gpu")]
                    if let (Some(kb), Some(vb)) =
                        (self.kv_cache.k_buffer(), self.kv_cache.v_buffer())
                    {
                        let kv_len = self.kv_cache.current_seq_len();
                        if let Some(y) = self.f16_decode_attention(&q, &kb, &vb, kv_len, 1.0)? {
                            let attn_out_dim = self.n_head * self.head_dim;
                            let y = y.reshape(&[b, seq, attn_out_dim])?;
                            return Ok((y, false));
                        }
                    }
                    self.kv_cache
                        .current_kv()
                        .ok_or_else(|| crate::tensor::Error::msg("F16 cache empty after append"))?
                } else {
                    self.kv_cache.append(&k_new, &v_new)?
                };

                // Pre-scaled attention (q_scale was already folded into Q
                // by attn_post_qkv_decode). For seq=1 GQA, this matches
                // standard_attention's single-token fast path but skips
                // the redundant `affine(scale as f32, 0.0)` call.
                let n_rep = self.n_head / self.n_kv_head;
                // A windowed layer attends to its last `sliding_window` keys.
                let (k_full, v_full) = match self.sliding_window {
                    Some(w) if w > 0 && k_full.dims()[2] > w => {
                        let start = k_full.dims()[2] - w;
                        (k_full.narrow(2, start, w)?, v_full.narrow(2, start, w)?)
                    }
                    _ => (k_full, v_full),
                };
                let kv_dt = k_full.dtype();
                // Cast Q down to the cache dtype so the matmuls read F16 K/V.
                let qd = if q.dtype() == kv_dt {
                    q.clone()
                } else {
                    q.to_dtype(kv_dt)?
                };
                // Softmax in F32 (ollama parity), back to kv dtype for p.v.
                let sm = |att: &Tensor| -> Result<Tensor> {
                    if kv_dt == crate::tensor::DType::F32 {
                        crate::tensor::ops::softmax_last_dim(att)
                    } else {
                        Ok(crate::tensor::ops::softmax_last_dim(
                            &att.to_dtype(crate::tensor::DType::F32)?,
                        )?
                        .to_dtype(kv_dt)?)
                    }
                };
                let y = if n_rep > 1 {
                    let (bb, _n_head, _one, d) = qd.dims4()?;
                    let q_grouped = qd.reshape((bb, self.n_kv_head, n_rep, d))?;
                    let att = self.softcap_scores(q_grouped.matmul_t(&k_full)?)?;
                    let att = self.alibi_scores(att, k_full.dims()[2] - 1)?;
                    let att = sm(&att)?;
                    let out = att.matmul(&v_full)?;
                    out.reshape((bb, self.n_head, 1, d))?
                } else {
                    let att = self.softcap_scores(qd.matmul_t(&k_full)?)?;
                    let att = self.alibi_scores(att, k_full.dims()[2] - 1)?;
                    let att = sm(&att)?;
                    att.matmul(&v_full.contiguous()?)?
                };
                let y = if y.dtype() == q.dtype() {
                    y
                } else {
                    y.to_dtype(q.dtype())?
                };
                let attn_out_dim = self.n_head * self.head_dim;
                let y = y.transpose(1, 2)?.reshape(&[b, seq, attn_out_dim])?;
                let _ = mask; // single-token decode: causal mask trivial
                return Ok((y, false));
            }
        }

        // -- Q / K / V projections ------------------------------------------
        // Shared-KV layers (Gemma4 last 18 layers) skip K and V projections
        // entirely - llama.cpp does the same via `has_kv(il) == false`. The
        // donor layer's already-RoPE'd K/V come in via `shared_kv` and are
        // used directly below. Our matmul-heavy K and V projections were
        // wasted work otherwise.
        let is_shared_layer = shared_kv.is_some();
        let kv_dim_dummy = self.n_kv_head * self.head_dim;
        let (mut q, mut k, v) = if self.flags.fused_qkv || self.attn_q.is_none() {
            // Fused QKV: single [b, seq, (n_head + 2*n_kv_head)*head_dim] projection
            let mut qkv = match &projected {
                Some(Projected::Qkv(pre)) => pre.clone(),
                _ => self.attn_qkv.as_ref().unwrap().forward(x)?,
            };
            let q_dim = self.n_head * self.head_dim;
            let kv_dim = self.n_kv_head * self.head_dim;
            // QKV biases (qwen2 family): when all three are present and the
            // shared layer doesn't need to skip K/V, one broadcast_add on the
            // full qkv tensor replaces three per-component broadcast_adds
            // (saves 2 launches/layer). Falls back to the per-component path
            // for shared layers (need to skip K/V bias) or when only Q has a
            // bias.
            if self.flags.has_qkv_bias && !is_shared_layer {
                if let Some(bqkv) = self.attn_qkv_bias.as_ref() {
                    qkv = qkv.broadcast_add(bqkv)?;
                }
            }
            let mut q = qkv.narrow(crate::tensor::D::Minus1, 0, q_dim)?;
            let mut k = qkv.narrow(crate::tensor::D::Minus1, q_dim, kv_dim)?;
            let mut v = qkv.narrow(crate::tensor::D::Minus1, q_dim + kv_dim, kv_dim)?;
            if self.flags.has_qkv_bias && (self.attn_qkv_bias.is_none() || is_shared_layer) {
                if let (Some(bq), Some(bk), Some(bv)) =
                    (&self.attn_q_bias, &self.attn_k_bias, &self.attn_v_bias)
                {
                    q = q.broadcast_add(bq)?;
                    if !is_shared_layer {
                        k = k.broadcast_add(bk)?;
                        v = v.broadcast_add(bv)?;
                    }
                }
            }
            (q, k, v)
        } else if is_shared_layer {
            // Skip K/V projections entirely - donor's K/V will replace the
            // dummies in the if-let-Some(shared_kv) branch below.
            let mut q = self.attn_q.as_ref().unwrap().forward(x)?;
            if self.flags.has_qkv_bias {
                if let Some(bq) = &self.attn_q_bias {
                    q = q.broadcast_add(bq)?;
                }
            }
            // Allocate tiny dummies that match dtype/device. These get
            // overwritten by `shared_k`/`shared_v` and never feed into a
            // matmul.
            // MEMORY: bounded by 1 forward's rows: `kv_dim_dummy` a row.
            let dummy =
                crate::tensor::Tensor::zeros_on((b, seq, kv_dim_dummy), q.dtype(), &q.device())?;
            (q, dummy.clone(), dummy)
        } else {
            // Phi2 shared-Q8_1 fast path: pre-quantize x once, share across
            // Q/K/V matmuls. Saves 2 launches/layer.
            let ahead = match &projected {
                Some(Projected::Split(q, k, v)) => Some((q.clone(), k.clone(), v.clone())),
                _ => None,
            };
            // A decode row projected here takes its biases in the projections' stores.
            #[cfg(feature = "gpu")]
            let biases = match (&self.attn_q_bias, &self.attn_k_bias, &self.attn_v_bias) {
                (Some(bq), Some(bk), Some(bv)) if self.flags.has_qkv_bias => Some((bq, bk, bv)),
                _ => None,
            };
            #[cfg(feature = "gpu")]
            let biased = match (&ahead, biases) {
                (None, Some(b)) => self.try_qkv_shared_q8_1_bias(x, b).ok().flatten(),
                _ => None,
            };
            #[cfg(not(feature = "gpu"))]
            let biased: Option<(Tensor, Tensor, Tensor)> = None;
            #[cfg(feature = "gpu")]
            let shared_qkv = match biased.is_some() {
                true => None,
                false => ahead.or_else(|| self.try_qkv_shared_q8_1(x).ok().flatten()),
            };
            #[cfg(not(feature = "gpu"))]
            let shared_qkv: Option<(Tensor, Tensor, Tensor)> = ahead;

            if let Some(qkv) = biased {
                qkv
            } else if let Some((mut q, mut k, mut v)) = shared_qkv {
                // Biases on top of the shared-path outputs (phi2/qwen2 family).
                if self.flags.has_qkv_bias {
                    if let (Some(bq), Some(bk), Some(bv)) =
                        (&self.attn_q_bias, &self.attn_k_bias, &self.attn_v_bias)
                    {
                        q = q.broadcast_add(bq)?;
                        k = k.broadcast_add(bk)?;
                        v = v.broadcast_add(bv)?;
                    }
                }
                (q, k, v)
            } else {
                // Standard split Q/K/V
                let mut q = self.attn_q.as_ref().unwrap().forward(x)?;
                let mut k = self.attn_k.as_ref().unwrap().forward(x)?;
                // Gemma4 26B Global layers: attn_v missing -> reuse k as v
                // (AttentionKEqV pattern, mirrors llama.cpp's `Vcur ?: Kcur`).
                let mut v = match self.attn_v.as_ref() {
                    Some(wv) => wv.forward(x)?,
                    None => k.clone(),
                };
                // Optional biases (Qwen2)
                if self.flags.has_qkv_bias {
                    if let (Some(bq), Some(bk), Some(bv)) =
                        (&self.attn_q_bias, &self.attn_k_bias, &self.attn_v_bias)
                    {
                        q = q.broadcast_add(bq)?;
                        k = k.broadcast_add(bk)?;
                        v = v.broadcast_add(bv)?;
                    }
                }
                (q, k, v)
            }
        };

        // -- Reshape to (b, heads, seq, head_dim) -------------------------
        let n_head = self.n_head;
        let n_kv_head = self.n_kv_head;
        let head_dim = self.head_dim;
        // OLMo2 QK-norm is FULL-DIM (weight length = n_head*head_dim, not head_dim):
        // RMS-norm the whole flat q/k projection BEFORE the head split, unlike the
        // per-head QK-norm of Gemma3/Qwen3 (applied after reshape below).
        let qk_norm_full = self.qk_norm_is_full();
        // A layer reading another's keys and values may carry a query norm alone.
        if qk_norm_full {
            if let Some(q_norm) = &self.attn_q_norm {
                q = q_norm.forward(&q.contiguous()?)?;
            }
            if let (Some(k_norm), false) = (&self.attn_k_norm, is_shared_layer) {
                k = k_norm.forward(&k.contiguous()?)?;
            }
        }
        q = q.reshape((b, seq, n_head, head_dim))?.transpose(1, 2)?;
        k = k.reshape((b, seq, n_kv_head, head_dim))?.transpose(1, 2)?;
        let mut v = v
            .reshape((b, seq, n_kv_head, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // -- Optional QK norms (Gemma3/4) - PER-HEAD (skip if full-dim done above) --
        if self.flags.has_qk_norm && !qk_norm_full {
            if let Some(q_norm) = &self.attn_q_norm {
                q = q_norm.forward(&q.contiguous()?)?;
            }
            if let (Some(k_norm), false) = (&self.attn_k_norm, is_shared_layer) {
                k = k_norm.forward(&k.contiguous()?)?;
            }
            // Gemma4: V also gets RMS norm (without learnable weight).
            // Use the reference fused single-launch rms_norm with a unit-weight
            // tensor.
            if !is_shared_layer {
                if let Some(ones) = self.attn_v_norm_ones.as_ref() {
                    let v_f32 = if v.dtype() == crate::tensor::DType::F32 {
                        v.clone()
                    } else {
                        v.to_dtype(crate::tensor::DType::F32)?
                    };
                    let v_normed = crate::tensor::ops::rms_norm(&v_f32, ones, 1e-6f32)?;
                    v = if v_normed.dtype() == v.dtype() {
                        v_normed
                    } else {
                        v_normed.to_dtype(v.dtype())?
                    };
                }
            }
        }

        // -- RoPE ----------------------------------------------------------
        // Graph-mode ops: only for single-token decode (seq_len == 1) when
        // buffers have been primed by update_graph_state. During prefill
        // (seq_len > 1), graph_rope_cos may still be set from a prior
        // generation, but we must NOT use the single-row buffers for it.
        let use_graph_ops = self.graph_step() && seq == 1;
        // A probe of the first chunk's attention, in call order over the layers.
        let probe = if index_pos == 0 && seq > 1 {
            super::draft_head::probe_dir().map(|dir| {
                (
                    dir,
                    ATTN_PROBE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                )
            })
        } else {
            None
        };
        if let Some((dir, k0)) = &probe {
            super::draft_head::dump_rows(dir, &format!("attn{k0}_q_normed"), &q);
            super::draft_head::dump_rows(dir, &format!("attn{k0}_k_normed"), &k);
            super::draft_head::dump_rows(dir, &format!("attn{k0}_v"), &v);
        }

        if use_graph_ops {
            q = self.apply_rotary_emb_from_buffer(&q)?;
        } else {
            q = self.apply_rotary_emb(&q, index_pos)?;
        }
        if let Some((dir, k0)) = &probe {
            super::draft_head::dump_rows(dir, &format!("attn{k0}_q_roped"), &q);
        }

        if tiered {
            if use_graph_ops {
                crate::tensor::bail!("kv host tier: a captured step reached the tier");
            }
            let k = self.apply_rotary_emb(&k, index_pos)?;
            let y = self.attend_tiered(&q, &k, &v, index_pos)?;
            return Ok((y, false));
        }

        // -- KV: compute or reuse from shared layer ----------------------
        // Multi-token attention over the Q8 history runs as one flash kernel reading
        // the history dequantized to F16 in its stored order (`flash_kv` below).
        #[cfg(feature = "gpu")]
        let flash_prefill_ok = seq > 1
            && b == 1
            && q.device().is_cuda()
            && mask.is_some()
            && crate::inference::kernel::fused::FLASH_PREFILL_GQA_HEAD_DIMS.contains(&head_dim)
            && n_kv_head > 0
            && n_head.is_multiple_of(n_kv_head);
        #[cfg(feature = "gpu")]
        let mut flash_kv = false;
        // The prompt's rows attend over the Q8 history one tile of positions at a time.
        #[cfg(feature = "gpu")]
        let mut flash_tiled = false;
        #[cfg(feature = "gpu")]
        // A cache cut over several cards holds the history: the rows go to the range they fall
        // in, and each range's part of the attention is combined on this card.
        if shared_kv.is_none() && self.context.is_some() {
            k = self.apply_rotary_emb(&k, index_pos)?;
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            if let Some(shards) = self.context.as_mut() {
                if index_pos == 0 {
                    shards.trim_to(0)?;
                }
                shards.append(&k, &v)?;
                let y = shards.attend(&q, scale, index_pos)?.to_dtype(q.dtype())?;
                let attn_out_dim = self.n_head * self.head_dim;
                let y = y.transpose(1, 2)?.reshape(&[b, seq, attn_out_dim])?;
                return Ok((y, false));
            }
        }
        #[cfg(feature = "gpu")]
        let (k, v) = if let Some((shared_k, shared_v)) = shared_kv {
            (shared_k, shared_v)
        } else {
            if use_graph_ops {
                k = self.apply_rotary_emb_from_buffer(&k)?;
            } else {
                k = self.apply_rotary_emb(&k, index_pos)?;
            }
            if let Some((dir, k0)) = &probe {
                super::draft_head::dump_rows(dir, &format!("attn{k0}_k_roped"), &k);
            }
            if index_pos == 0 {
                self.kv_cache.reset();
                #[cfg(feature = "gpu")]
                if let Some(c) = self.quant_kv.as_mut() {
                    c.reset();
                }
            }
            if use_graph_ops {
                // A primed quantised cache appends through its device-slot kernels, so the
                // launch sequence is the same on every replay; the attention dispatch below
                // reads everything from the cache, so `k, v` are not used downstream. Without
                // it the F-dtype padded path would allocate K/V for the whole context.
                if self
                    .quant_kv
                    .as_ref()
                    .is_some_and(|c| c.cur_pos_dev_ptr().is_some())
                {
                    self.quant_kv
                        .as_mut()
                        .unwrap()
                        .append(&k, &v)
                        .map_err(|e| crate::tensor::Error::msg(format!("KV graph append: {e}")))?;
                    (k, v)
                } else {
                    if self.kv_cache.k_buffer().is_none() {
                        // First graph-mode call: allocate padded buffers
                        let (_, _, _) = self.kv_cache.append_padded(&k, &v)?;
                    } else {
                        let pos_idx = self
                            .graph_kv_pos
                            .as_ref()
                            .ok_or_else(|| crate::tensor::Error::msg("graph_kv_pos not set"))?;
                        let k_buf = self.kv_cache.k_buffer().unwrap();
                        let v_buf = self.kv_cache.v_buffer().unwrap();
                        // The row lands in the buffers' own dtype (F16 for an F16 cache).
                        let kd = k_buf.dtype();
                        k_buf.scatter_set(pos_idx, &k.to_dtype(kd)?, 2)?;
                        v_buf.scatter_set(pos_idx, &v.to_dtype(kd)?, 2)?;
                        self.kv_cache.advance_seq_len(1);
                    }
                    (
                        self.kv_cache.k_buffer().unwrap(),
                        self.kv_cache.v_buffer().unwrap(),
                    )
                }
            } else if self.quant_kv.is_some() {
                // The quantised cache holds the history. Decode attends over it directly;
                // multi-token paths (prefill, verify) dequantise it for flash / standard
                // attention. A donor layer of a shared-KV model also keeps the F-dtype
                // cache, which the shared layers downstream read.
                let append_res = self.quant_kv.as_mut().unwrap().append(&k, &v);
                if self.populate_dual_kv {
                    self.kv_cache.append_in_place(&k, &v)?;
                }
                match append_res {
                    Ok(()) if self.populate_dual_kv => {
                        self.kv_cache.current_kv().ok_or_else(|| {
                            crate::tensor::Error::msg("dual-populate: kv_cache empty after append")
                        })?
                    }
                    // A history longer than one tile is read back a tile at a time by the
                    // attention below, so its F16 copy follows the prompt's rows.
                    Ok(())
                        if seq > 1
                            && flash_prefill_ok
                            && self.prefill_mask_window.is_none()
                            && self.q8_kv().is_some_and(|c| {
                                let tile = c.history_tile(seq, n_head);
                                tile > 0 && c.current_seq_len() > tile
                            }) =>
                    {
                        flash_tiled = true;
                        (k, v)
                    }
                    Ok(()) if seq > 1 && flash_prefill_ok && self.q8_kv().is_some() => {
                        match self.q8_kv().unwrap().dequantize_kv_f16_views() {
                            Ok(kv) => {
                                flash_kv = true;
                                kv
                            }
                            Err(e) => {
                                if let Some(oom) = kept_under_pressure("dequantize", &e) {
                                    if let Some(c) = self.q8_kv() {
                                        tracing::warn!(
                                            "prefill attention out of memory: {}",
                                            c.pressure_report(seq)
                                        );
                                    }
                                    return Err(oom);
                                }
                                tracing::warn!(
                                    "quantised KV dequantize failed, moving to F-dtype: {e}"
                                );
                                self.demote_quant_kv(k.dtype())?;
                                self.kv_cache.current_kv().ok_or_else(|| {
                                    crate::tensor::Error::msg("demoted kv_cache empty")
                                })?
                            }
                        }
                    }
                    Ok(()) if seq == 1 => (k, v),
                    Ok(()) => match self.quant_kv.as_ref().unwrap().dequantize_kv(k.dtype()) {
                        Ok(kv) => kv,
                        Err(e) => {
                            if let Some(oom) = kept_under_pressure("dequantize", &e) {
                                return Err(oom);
                            }
                            tracing::warn!(
                                "quantised KV dequantize failed, moving to F-dtype: {e}"
                            );
                            self.demote_quant_kv(k.dtype())?;
                            self.kv_cache.current_kv().ok_or_else(|| {
                                crate::tensor::Error::msg("demoted kv_cache empty")
                            })?
                        }
                    },
                    Err(e) => {
                        if let Some(oom) = kept_under_pressure("append", &e) {
                            return Err(oom);
                        }
                        tracing::warn!("quantised KV append failed, moving to F-dtype: {e}");
                        self.demote_quant_kv(k.dtype())?;
                        self.kv_cache.append(&k, &v)?
                    }
                }
            } else if self.kv_f16 {
                // gemma4 F16 KV lever: store K/V at F16 so the growing-context
                // score/output matmuls read half the HBM bytes (the dominant
                // long-context decode cost). Projections/norms/RoPE stay F32;
                // only the cached K/V (and the attention matmuls reading them,
                // via the dtype-agnostic standard_attention) drop to F16  -
                // exactly ollama's F16 KV, well above the Q8 K-norm noise floor.
                let k16 = if k.dtype() == crate::tensor::DType::F16 {
                    k
                } else {
                    k.to_dtype(crate::tensor::DType::F16)?
                };
                let v16 = if v.dtype() == crate::tensor::DType::F16 {
                    v
                } else {
                    v.to_dtype(crate::tensor::DType::F16)?
                };
                // A card decode reads the whole buffers with the length apart, so the history
                // is not copied out every step: a sink layer's, and any whose scores are not
                // capped.
                if seq == 1
                    && k16.device().is_cuda()
                    && (self.attn_sinks.is_some() || self.attn_softcap.is_none())
                    && self.alibi_slopes.is_none()
                {
                    self.kv_cache.append_in_place(&k16, &v16)?;
                    match (self.kv_cache.k_buffer(), self.kv_cache.v_buffer()) {
                        (Some(kb), Some(vb)) => (kb, vb),
                        _ => crate::tensor::bail!("F16 cache: KV buffers missing after append"),
                    }
                } else {
                    // A prompt's rows over the F16 history attend through the flash kernel,
                    // which reads the cache in place: no scores of the whole history are made.
                    flash_kv = flash_prefill_ok
                        && self.attn_sinks.is_none()
                        && self.attn_softcap.is_none()
                        && self.alibi_slopes.is_none();
                    self.kv_cache.append(&k16, &v16)?
                }
            } else {
                self.cpu_q8_append(&k, &v, seq, index_pos, is_shared_layer);
                self.kv_cache.append(&k, &v)?
            }
        };
        // CPU build: no quantized KV caches - rope, optional reset, then the
        // plain (or graph-buffer) F-dtype append.
        #[cfg(not(feature = "gpu"))]
        let (k, v) = if let Some((shared_k, shared_v)) = shared_kv {
            (shared_k, shared_v)
        } else {
            if use_graph_ops {
                k = self.apply_rotary_emb_from_buffer(&k)?;
            } else {
                k = self.apply_rotary_emb(&k, index_pos)?;
            }
            if index_pos == 0 {
                self.kv_cache.reset();
            }
            if use_graph_ops {
                if self.kv_cache.k_buffer().is_none() {
                    let (_, _, _) = self.kv_cache.append_padded(&k, &v)?;
                } else {
                    let pos_idx = self
                        .graph_kv_pos
                        .as_ref()
                        .ok_or_else(|| crate::tensor::Error::msg("graph_kv_pos not set"))?;
                    let k_buf = self.kv_cache.k_buffer().unwrap();
                    let v_buf = self.kv_cache.v_buffer().unwrap();
                    k_buf.scatter_set(pos_idx, &k, 2)?;
                    v_buf.scatter_set(pos_idx, &v, 2)?;
                    self.kv_cache.advance_seq_len(1);
                }
                (
                    self.kv_cache.k_buffer().unwrap(),
                    self.kv_cache.v_buffer().unwrap(),
                )
            } else {
                // Populate the CPU Q8 KV store from the NEW token(s)
                // (`k`/`v` are k_new/v_new here, before the F16 append merges
                // them). Cheap (only the new token, no full-cache read); the
                // F16 cache below stays the safe fallback.
                self.cpu_q8_append(&k, &v, seq, index_pos, is_shared_layer);
                self.kv_cache.append(&k, &v)?
            }
        };

        // -- Attention ----------------------------------------------------
        // A sink layer attends through `sink_attention`: none of the quantised, flash
        // prefill or captured-graph kernels below carries the sink term, and a sink layer
        // keeps its history in the F-dtype cache, so none of them was selected above.
        if self.attn_sinks.is_some() {
            let kv_len = self.kv_cache.current_seq_len();
            let y = self.sink_attention(&q, k, v, kv_len, mask)?;
            let y = y
                .transpose(1, 2)?
                .reshape(&[b, seq, self.n_head * self.head_dim])?;
            return Ok((y, false));
        }
        // One query row over an F16 cache: the split-K decode over the buffers in place.
        #[cfg(feature = "gpu")]
        if self.kv_f16
            && seq == 1
            && b == 1
            && mask.is_none()
            && !use_graph_ops
            && !is_shared_layer
            && self.attn_softcap.is_none()
            && q.device().is_cuda()
        {
            let kv_len = self.kv_cache.current_seq_len();
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            if let Some(y) = self.f16_decode_attention(&q, &k, &v, kv_len, scale as f32)? {
                let y = y.reshape(&[b, seq, self.n_head * self.head_dim])?;
                return Ok((y, true));
            }
        }
        // Buffers appended in place and not attended above hold more rows than the history. A
        // layer that reads another layer's cache holds none of its own and is handed the
        // donor's rows already cut to the history.
        let kv_len = self.kv_cache.current_seq_len();
        let (k, v) = match self.kv_f16 && !use_graph_ops && !is_shared_layer && k.dims()[2] > kv_len
        {
            true => (k.narrow(2, 0, kv_len)?, v.narrow(2, 0, kv_len)?),
            false => (k, v),
        };
        #[cfg(feature = "gpu")]
        let (k, v, flash_kv) = if flash_tiled {
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            let cache = self.q8_kv().unwrap();
            let tiled =
                cache.flash_prefill_tiled(&q, scale as f32).map_err(
                    |e| match kept_under_pressure("dequantize", &e) {
                        Some(oom) => {
                            tracing::warn!(
                                "prefill attention out of memory: {}",
                                cache.pressure_report(seq)
                            );
                            oom
                        }
                        None => crate::tensor::Error::msg(format!("Q8 tiled prefill: {e}")),
                    },
                )?;
            match tiled {
                Some(y) => {
                    let y = if y.dtype() == q.dtype() {
                        y
                    } else {
                        y.to_dtype(q.dtype())?
                    };
                    return Ok((y, false));
                }
                // No kernel for the shape: the whole history is read back at once.
                None => {
                    let (k, v) = cache
                        .dequantize_kv_f16_views()
                        .map_err(|e| crate::tensor::Error::msg(format!("{e}")))?;
                    (k, v, true)
                }
            }
        } else {
            (k, v, flash_kv)
        };
        #[cfg(feature = "gpu")]
        let (k, v) = if flash_kv {
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            let window = self.prefill_mask_window.unwrap_or(0);
            if let Some(y) = crate::inference::kernel::fused::flash_prefill_gqa(
                &q,
                &k,
                &v,
                scale as f32,
                window,
            )? {
                let y = if y.dtype() == q.dtype() {
                    y
                } else {
                    y.to_dtype(q.dtype())?
                };
                return Ok((y, false));
            }
            // No kernel for this device: the chain below reads K/V in the query dtype.
            (
                k.to_dtype(q.dtype())?.contiguous()?,
                v.to_dtype(q.dtype())?.contiguous()?,
            )
        } else {
            (k, v)
        };
        // One query row over the Q8 cache takes the decode attention every step takes,
        // eager or replayed from a captured graph (`q8_decode_attention`). Shared layers
        // read the donor's K/V, and donor layers of a shared cache (gemma4, whose tiny
        // K-norm weights amplify the Q8 noise) attend in F-dtype: both skip it.
        #[cfg(feature = "gpu")]
        let q8_decode = seq == 1
            && b == 1
            && q.device().is_cuda()
            && !is_shared_layer
            && !self.populate_dual_kv
            && self
                .q8_kv()
                .is_some_and(|c| c.current_seq_len() < c.max_seq_padded());
        #[cfg(feature = "gpu")]
        if q8_decode {
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            let y_q8 = self.q8_decode_attention(&q, scale as f32)?;
            let y = y_q8.reshape(&[b, seq, self.n_head * self.head_dim])?;
            return Ok((y, false));
        }

        #[cfg(feature = "gpu")]
        let try_q8_decode = self.q8_kv().is_some()
            && seq == 1
            && b == 1
            && !use_graph_ops
            && q.device().is_cuda()
            && !is_shared_layer
            && !self.populate_dual_kv;
        #[cfg(feature = "gpu")]
        if try_q8_decode {
            let cache = self.q8_kv().unwrap();
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());

            // Q8 decode: 2-launch chain (scores + softmax+output gemv).
            // The Q4-style fused softmax+output kernel was ported to Q8
            // (commit c1c6648) AND its softmax reduction parallelized
            // (this commit), but bench at deepcoder long still showed
            // -7.1 % vs the unfused baseline -6.0 %. Q8's wider block
            // (32 bytes vs Q4's 18) keeps the fused path memory-bound
            // even with the softmax reduction fixed.
            // Fold the 1/sqrt(head_dim) scale into the kernel write
            // (saves the separate affine launch). Bench: ~64 layers x
            // 10 µs/launch = ~0.64 ms/token = ~5% on deepcoder long.
            let scores = cache
                .attn_scores_scaled(&q, scale as f32)
                .map_err(|e| crate::tensor::Error::msg(format!("Q8 attn_scores_scaled: {e}")))?;
            let probs = crate::tensor::ops::softmax_last_dim(&scores)?;
            let y_q8 = cache
                .attn_output(&probs)
                .map_err(|e| crate::tensor::Error::msg(format!("Q8 attn_output: {e}")))?;

            let attn_out_dim = self.n_head * self.head_dim;
            // seq==1 here (try_q8_decode gate), so y_q8 is [1, n_head, 1, hd]
            // and is contiguous. transpose(1,2) then reshape forces a
            // contiguous copy (the ucopy_f32 seen in decode profiles) whose
            // element order is identical to a direct reshape, because a
            // size-1 seq dim cannot reorder elements. Skip the transpose:
            // the reshape is then a free view, bit-identical output.
            let y = y_q8.reshape(&[b, seq, attn_out_dim])?;
            return Ok((y, false));
        }

        // Q4 KIVI decode fast path - analogous to Q8 above.
        #[cfg(feature = "gpu")]
        let try_q4_decode = self.q4_kv().is_some()
            && seq == 1
            && b == 1
            && q.device().is_cuda()
            && !is_shared_layer;
        #[cfg(feature = "gpu")]
        if try_q4_decode {
            let scale = self
                .attention_scale
                .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());
            let y_q4 = self.q4_decode_attention(&q, scale, use_graph_ops)?;
            let attn_out_dim = self.n_head * self.head_dim;
            let y = y_q4.transpose(1, 2)?.reshape(&[b, seq, attn_out_dim])?;
            return Ok((y, false));
        }

        let y = if use_graph_ops && self.padded_mask.is_some() {
            let mask = self.padded_mask.as_ref().unwrap().clone();
            self.padded_standard_attention(&q, k, v, &mask)?
        } else {
            // FA-for-decode is automatically enabled when it's profitable:
            //   - head_dim >= 128: matmul+softmax+matmul triple's launch
            //     cost outweighs FA's F16 cast overhead.
            //   - parallel-attn (phi2) decode regardless of head_dim:
            //     those models have ~10 small ops/layer; the fused FA
            //     wins even with HD=64.
            //
            // The external flash-attn fast path was removed with the old
            // substrate: standard_attention is the verified-parity path
            // (the FA kernel was also non-deterministic at temp=0 outside
            // HD∈{128,256}, and a measured LOSS at HD=64).
            // SPLIT-K HD512 F32 flash-decode for gemma4 GLOBAL layers, gated
            // OFF by default (diagnostic LOKEN_HD512_SPLITK=1). grid=
            // (n_q_heads, nsplit); mask is None here so a zeros additive mask is
            // correct (kernel self-masks t>=seq_kv); falls back to
            // standard_attention on any error.
            //
            // VERDICT (measured clean, gate-on vs gate-off, same
            // prompt): the kernel is CORRECT - bit-identical to cuBLAS
            // standard_attention at 565 KV, coherent (fp-argmax-equivalent) at
            // 1453/1664 KV - but it LOSES on speed and the gap WIDENS with KV:
            //   1453 KV: 97.0 vs cuBLAS 104.5 (-7%)
            //   2409 KV: 80.7 vs cuBLAS 89.2 (-9.5%)
            // Two reasons it can't win: (1) this kernel reads K thread-per-
            // position (stride-HD), i.e. UNCOALESCED - worse the more K it
            // scans; (2) more fundamentally, at decode the ONLY thing flash
            // saves over cuBLAS is the tiny scores HBM roundtrip (N.8.4 B) + 2
            // launches (<1% at these tok/s), while the dominant cost is reading
            // K+V (~80 MB/token) which cuBLAS already does near-peak-bandwidth.
            // Unlike the gpt-oss HD64 flash win (attention-LAUNCH-bound on a
            // small model), gemma4 HD512 decode is bandwidth-bound, so attention
            // fusion is the wrong lever. gemma4 long's real lever is the global
            // layers' UN-quantized F-dtype KV cache (Q8 would halve KV
            // bandwidth) - not the attention math; the real lever (Q8 KV for
            // gemma4's global layers) has landed. The F32 hd512 split-K
            // experiment was a confirmed dead-end (reverted twice) and its
            // env-gated call site is removed (no-env-vars rule). The kernel
            // fused_attn_decode_f32_hd512_splitk stays in inference/kernel/fused/mod.rs as
            // uncalled latent infra should the F32-global path ever resurface.
            //
            // CPU dense single-token decode reads the Q8 KV store (half
            // the KV bytes) when eligible; otherwise the F16 path below. The
            // Q8 store is populated above and falls back transparently.
            match self.cpu_q8_attention(&q, seq, b, mask)? {
                Some(y) => y,
                None => match self.cpu_shared_f16_attention(
                    &q,
                    donor_f16,
                    is_shared_layer,
                    seq,
                    b,
                    mask,
                )? {
                    Some(y) => y,
                    None => self.standard_attention(&q, k, v, mask)?,
                },
            }
        };

        // -- Output projection ---------------------------------------------
        let attn_out_dim = self.n_head * self.head_dim;
        let y = y.transpose(1, 2)?.reshape(&[b, seq, attn_out_dim])?;
        // The projection of this path routes through the graph's stable buffer (decode).
        Ok((y, true))
    }

    /// One query row `q` `[1, n_head, 1, hd]` over an F16 cache whose buffers `k`/`v`
    /// `[1, n_kv, cap, hd]` hold the history in their first `kv_len` positions, `scale`
    /// multiplying the scores; a windowed layer reads its last `sliding_window` keys. The
    /// split-K decode reads the buffers in place. Returns `[1, n_head, 1, hd]` in `q`'s
    /// dtype, or `None` for a head size the kernel does not serve.
    #[cfg(feature = "gpu")]
    fn f16_decode_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        kv_len: usize,
        scale: f32,
    ) -> Result<Option<Tensor>> {
        use super::layer_cpu_attn::{
            F16_DECODE_KEYS_PER_SPLIT, F16_DECODE_MAX_SPLITS, F16_DECODE_MIN_SPLITS,
        };
        let (b, n_head, _, hd) = q.dims4()?;
        let nsplit = (self.kv_cache.max_seq_len_padded() / F16_DECODE_KEYS_PER_SPLIT)
            .clamp(F16_DECODE_MIN_SPLITS, F16_DECODE_MAX_SPLITS);
        let window = self.sliding_window.filter(|&w| w > 0).unwrap_or(0);
        let q16 = q
            .to_dtype(crate::tensor::DType::F16)?
            .reshape((b, n_head, hd))?;
        match crate::inference::kernel::fused::flash_decode_split_devkvlen(
            &q16,
            k,
            v,
            None,
            kv_len,
            None,
            window,
            scale,
            nsplit,
            n_head,
            self.n_kv_head,
            hd,
        )? {
            Some(o) => Ok(Some(o.reshape((b, n_head, 1, hd))?.to_dtype(q.dtype())?)),
            None => Ok(None),
        }
    }

    /// One query row `q` `[1, n_head, 1, hd]` against the Q4 history, `scale` applied to
    /// the scores. Returns `[1, n_head, 1, hd]` F32. A primed cache (captured decode) takes
    /// the device-position kernels, which read the length from the device.
    #[cfg(feature = "gpu")]
    fn q4_decode_attention(&self, q: &Tensor, scale: f64, use_graph_ops: bool) -> Result<Tensor> {
        let cache = self.q4_kv().unwrap();
        // Graph mode: use the device-pos variants that read seq_kv
        // from cur_pos_dev[0] and write/read at the fixed
        // max_seq_padded stride. Falls back to the host-int path
        // when graph capture isn't active OR when current_seq_len
        // would exceed the graph-mode seq cap (positions beyond it
        // would be invisibly masked by the score kernel).
        let q4_graph = use_graph_ops
            && cache.cur_pos_dev_ptr().is_some()
            && cache.current_seq_len() < cache.max_seq_padded();
        // Fused flash split-K decode (one pass, no HBM scores round-trip).
        // OPT-IN (LOKEN_Q4_FUSED=1), default OFF. Measured vs the
        // GRAPH 2-kernel chain that the Q4 decode actually uses (which already
        // parallelises over seq AND kv_head): isolated kernel 21.7 µs vs the
        // graph chain's 30 µs at seq_kv=2700 (≈8 µs/layer), but this is only
        // ~3 % of the qwen3 decode token and shows NO measurable end-to-end
        // gain at <=2.5K - attention is NOT the long-context decode bottleneck
        // there (the graph chain is already efficient). Kept as infrastructure:
        // the chain materializes the [n_q,seq_kv] scores buffer in HBM each
        // token, so the fused path's advantage widens at long context (>=8K),
        // where it should start to pay. Same online-softmax math as the chain
        // (the Q8 GQA path already ships this kernel). GQA hd∈{64,128} only;
        // any kernel Err / shape mismatch falls back to the chain.
        // Expected to pay only at long context (>=8K), where the fused form's per-token
        // advantage widens; not yet measured to win, so nothing selects it.
        let q4_fused_ok = false;
        let scale_f32 = scale as f32;
        let fused = if !q4_fused_ok {
            None
        } else if q4_graph {
            match cache.attn_flash_splitk_decode_graph(q, scale_f32) {
                Ok(y) => Some(y),
                Err(e) => {
                    tracing::warn!("Q4 fused graph decode fallback to chain: {e}");
                    None
                }
            }
        } else {
            match cache.attn_flash_splitk_decode(q, scale_f32) {
                Ok(y) => Some(y),
                Err(e) => {
                    tracing::warn!("Q4 fused decode fallback to chain: {e}");
                    None
                }
            }
        };
        let y_q4 = if let Some(y) = fused {
            y
        } else if q4_graph {
            let scores = cache
                .attn_scores_graph(q)
                .map_err(|e| crate::tensor::Error::msg(format!("Q4 attn_scores_graph: {e}")))?;
            let scores = scores.affine(scale as f32, 0.0)?;
            let probs = crate::tensor::ops::softmax_last_dim(&scores)?;
            cache
                .attn_output_graph(&probs)
                .map_err(|e| crate::tensor::Error::msg(format!("Q4 attn_output_graph: {e}")))?
        } else {
            // Non-graph fallback chain (fused softmax + V-matmul kernel).
            let scores = cache
                .attn_scores(q)
                .map_err(|e| crate::tensor::Error::msg(format!("Q4 attn_scores: {e}")))?;
            let scores = scores.affine(scale as f32, 0.0)?;
            cache
                .attn_softmax_output(&scores)
                .map_err(|e| crate::tensor::Error::msg(format!("Q4 attn_softmax_output: {e}")))?
        };
        Ok(y_q4)
    }

    /// Decode attention of one query row over the Q8 cache, the row's K/V already appended.
    /// Every decode step takes it, eager or replayed from a captured graph: its kernels read
    /// the position from the device, so both compute the same thing. `q` is
    /// `[1, n_head, 1, head_dim]`; `scale` multiplies the scores (1.0 for a pre-scaled Q).
    #[cfg(feature = "gpu")]
    fn q8_decode_attention(&mut self, q: &Tensor, scale: f32) -> Result<Tensor> {
        let in_capture = crate::tensor::cuda_ext::capture_active(&q.device());
        if !in_capture {
            // Fix: the kernel comment in
            // `attn_score_q8_inner_dev_pos` at quantized.cu:4279 says
            // "Host stores current_seq_len BEFORE the append" and
            // the kernel adds 1. Passing the POST-append value
            // results in seq_kv being one too large; the score
            // kernel then reads K[cur_seq] which is uninitialized
            // cudaMallocAsync memory -> non-deterministic garbage.
            // The downstream softmax+output kernel reads V[cur_seq]
            // (also uninitialized) -> cyclic-3 non-determinism in
            // generated tokens at temperature=0. The prior comment
            // claimed "off-by-one but benign"; verified NOT benign
            // via scripts/repro_task26_determinism.py (passes after
            // this fix).
            let cache = self
                .quant_kv
                .as_mut()
                .and_then(|c| c.q8_mut())
                .ok_or_else(|| crate::tensor::Error::msg("Q8 decode attention: no Q8 cache"))?;
            let cur_seq = cache.current_seq_len();
            cache
                .update_graph_state(cur_seq.saturating_sub(1))
                .map_err(|e| crate::tensor::Error::msg(format!("Q8 prime cur_pos_dev: {e}")))?;
        }
        let cache = self
            .q8_kv()
            .ok_or_else(|| crate::tensor::Error::msg("Q8 decode attention: no Q8 cache"))?;
        // Fully-fused 1-kernel path (Q.K + online-softmax + V.attn)
        // via v3 kernel (16-warp chunk-by-warp design). Numerically
        // correct but DOES NOT WIN over the 2-kernel chain in
        // production:
        //   2-kernel chain: 340.6 tok/s ± 13.3 (FUSED_ATTN=0)
        //   v3 fused      : 333.9 tok/s ±  5.9 (FUSED_ATTN=1)
        //   ->  -2 % (within noise)
        //
        // The 2-kernel chain has ~4x more warps active concurrently
        // (attn_scores_graph parallelises over both seq and kv_head)
        // which compensates for the launch overhead + scores buffer
        // alloc. v3 fused path is permanently OFF in production  -
        // 2-kernel chain wins by 2 % on moondream.
        let try_fused = false;
        // SPLIT-K flash-decode (diagnostic A/B, gated OFF by default).
        // MHA (moondream, n_q_per_kv=1): NSPLITxn_q_heads blocks -> good
        // occupancy, ~+4% (still gated: length-confounded, doesn't flip
        // the -27% loss alone).
        // GQA (deepcoder/devstral/qwen3): attn_flash_splitk_decode_graph
        // now also handles GQA via a KV-bandwidth-sharing kernel (each
        // (split,h_kv) warp reads its KV head ONCE for all n_q_per_kv
        // query heads). VALIDATED CORRECT (coherent long-ctx recall) but
        // MEASURED -9% at long ctx: the grid is NSPLITxn_KV_heads, and
        // n_kv_heads (8) « n_q_heads (32-40), so only 16x8=128 single-
        // warp blocks -> underfills ~70 SMs (occupancy-limited), losing
        // to the 2-kernel chain's wider parallelism. The KV-read saving
        // doesn't compensate. Untried fix = NSPLIT=64 (->512 blocks) or
        // multi-warp/shared-mem-KV blocks. NOTE: long context on these GQA
        // cells is not where this path is losing time.
        // with RUNTIME-ADAPTIVE nsplit (launcher targets
        // ~384 blocks regardless of n_kv_heads, vs the old fixed 16x8=128
        // that underfilled the GPU) the GQA split-K now WINS: deepcoder
        // long 60.8->68.3 (+12%), short neutral (78 vs 80), coherent.
        // So AUTO-ENABLE it for GQA (n_q_per_kv>1, hd∈{64,128}). MHA
        // (moondream, n_q_per_kv=1) stays OFF: re-measured on
        // the real vision-caption workload (short KV) it is pure noise
        // (short -0.4%, medium +1%, long +1.8%, all within ±9 stddev)  -
        // the old "+4%" only appeared at long KV, which captioning never
        // reaches, so there is nothing for the KV-chunk split to divide.
        // On any kernel error the match below falls back to the chain.
        let try_splitk =
            cache.n_kv_heads() > 0 && splitk_serves(self.n_head, cache.n_kv_heads(), self.head_dim);
        let softmax_scale = scale;
        // -- gemma4 windowed-SWA decode ------------------------------
        // SWA layers (self.sliding_window set) attend only to the last `w`
        // keys. Same dev_pos 2-kernel chain, but window>0 makes the score +
        // softmax-output kernels scan ONLY [seq_kv-w, seq_kv) (out-of-window
        // tokens -INF'd + skipped) - bounds the scan at 512 instead of the
        // full growing KV (the 2.5K collapse) AND matches gemma4's trained
        // windowed attention. window=0 everywhere else = bit-identical.
        let swa_window = self
            .sliding_window
            .filter(|&w| w > 0 && cache.current_seq_len() > w);
        let y_q8 = if let Some(window) = swa_window {
            let scores = cache
                .attn_scores_graph(q, window)
                .map_err(|e| crate::tensor::Error::msg(format!("Q8 SWA attn_scores_graph: {e}")))?;
            cache
                .attn_softmax_output_graph(&scores, softmax_scale, window)
                .map_err(|e| {
                    crate::tensor::Error::msg(format!("Q8 SWA attn_softmax_output_graph: {e}"))
                })?
        } else if try_splitk {
            match cache.attn_flash_splitk_decode_graph(q, softmax_scale) {
                Ok(y) => y,
                Err(e) => {
                    tracing::warn!(
                        "attn_flash_splitk_decode_graph fallback to 2-kernel chain: {e}"
                    );
                    let scores = cache.attn_scores_graph(q, 0).map_err(|e| {
                        crate::tensor::Error::msg(format!("Q8 attn_scores_graph: {e}"))
                    })?;
                    cache
                        .attn_softmax_output_graph(&scores, softmax_scale, 0)
                        .map_err(|e| {
                            crate::tensor::Error::msg(format!("Q8 attn_softmax_output_graph: {e}"))
                        })?
                }
            }
        } else if try_fused {
            match cache.attn_fused_decode_graph(q, softmax_scale) {
                Ok(y) => y,
                Err(e) => {
                    tracing::warn!("attn_fused_decode_graph fallback to 2-kernel chain: {e}");
                    let scores = cache.attn_scores_graph(q, 0).map_err(|e| {
                        crate::tensor::Error::msg(format!("Q8 attn_scores_graph: {e}"))
                    })?;
                    cache
                        .attn_softmax_output_graph(&scores, softmax_scale, 0)
                        .map_err(|e| {
                            crate::tensor::Error::msg(format!("Q8 attn_softmax_output_graph: {e}"))
                        })?
                }
            }
        } else {
            let scores = cache
                .attn_scores_graph(q, 0)
                .map_err(|e| crate::tensor::Error::msg(format!("Q8 attn_scores_graph: {e}")))?;
            cache
                .attn_softmax_output_graph(&scores, softmax_scale, 0)
                .map_err(|e| {
                    crate::tensor::Error::msg(format!("Q8 attn_softmax_output_graph: {e}"))
                })?
        };
        Ok(y_q8)
    }

    /// Graph-compatible attention block for decode (seq_len == 1).
    ///
    /// Currently delegates to `forward_attn` for correctness validation while
    /// the graph-compatible body (buffer-based RoPE, padded KV cache,
    /// fixed-shape attention) is being developed. Once validated, the body
    /// will be replaced with an implementation whose tensor shapes and device
    /// pointers are invariant across CUDA graph replays.
    /// The positions this layer's cache holds, read from the store its attention writes.
    pub(super) fn cached_len(&self) -> usize {
        if let Some(c) = self.context.as_ref() {
            return c.len();
        }
        #[cfg(feature = "gpu")]
        if let Some(c) = self.q4_kv() {
            return c.current_seq_len();
        } else if let Some(c) = self.q8_kv() {
            return c.current_seq_len();
        }
        self.kv_cache.position()
    }

    pub(super) fn forward_attn_graph(&mut self, x: &Tensor) -> Result<Tensor> {
        // For Q4/Q8-only paths the F-dtype kv_cache is never populated,
        // so its `current_seq_len()` is 0. Passing 0 here would re-enter
        // the `index_pos == 0` reset branch inside `forward_attn` and
        // wipe the populated quantized cache - read seq_len from the
        // actual storage path instead.
        let pos = self.cached_len();
        self.forward_attn(
            x,
            None,
            pos,
            None,
            None,
            #[cfg(feature = "gpu")]
            None,
        )
    }

    /// Padded attention for CUDA graph mode.
    /// K/V are the FULL pre-allocated buffers (fixed dimensions).
    /// mask zeros out positions >= valid_seq_len via -inf.
    ///
    /// GQA fast path (n_rep>1, single-token Q): reshape Q to group heads
    /// per KV head instead of expanding K/V via `repeat_kv`. Saves the
    /// per-replay alloc of two `n_rep*` tensors and the cublas-matmul-
    /// with-strided-output overhead - both of which were hot per nsys
    /// on gemma4:latest's 42-layer 8-head/2-kv attention path.
    pub(super) fn padded_standard_attention(
        &mut self,
        q: &Tensor,
        k: Tensor,
        v: Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let n_rep = self.n_head / self.n_kv_head;
        let scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt());

        if n_rep > 1 && q.dims()[2] == 1 {
            // GQA fast path: Q [b, n_head, 1, hd] -> [b, n_kv_head, n_rep, hd]
            //                K [b, n_kv_head, max_kv, hd] (unchanged)
            //                V [b, n_kv_head, max_kv, hd] (unchanged)
            //   att = Q . K^T  -> [b, n_kv_head, n_rep, max_kv]
            //   att += mask    (mask [1,1,1,MAX] broadcasts to [b, n_kv_head, n_rep, MAX])
            //   probs = softmax(att)
            //   out = probs . V -> [b, n_kv_head, n_rep, hd]
            //   reshape -> [b, n_head, 1, hd]
            let (b, _n_head, _one, hd) = q.dims4()?;

            //  HD=512 graph-mode fast path. Replaces
            // the matmul/softmax/matmul chain (which crashes in captured
            // graph due to cuBLAS GEMM workspace state not being tracked
            // - see project_gemma4_graph_ROOT_CAUSE_2026_05_28 - and is
            // unfixable via flash_attn fallback because that kernel
            // HD=512 is broken on sm_120 - see
            // project_fa_hd512_broken_sm120_2026_05_28) with a single
            // custom kernel call. Kernel validated bit-exact to F32
            // reference at 1e-7 precision (see
            // project_fused_attn_decode_f32_hd512_2026_05_28).
            //
            // Conditions:
            //  - HD=512 (only shape the kernel supports)
            //  - b=1 (single batch)
            //  - F32 Q/K/V/mask (kernel is F32-only)
            //  - kv_cache.seq_kv_dev_ptr() is_some (= graph mode is
            //    being prepared and the engine has called update_seq_kv_dev)
            #[cfg(feature = "gpu")]
            let used_fused_hd512: Option<Tensor> = {
                let seq_kv_dev_opt = self.kv_cache.seq_kv_dev_ptr().cloned();
                if hd == 512
                    && b == 1
                    && q.device().is_cuda()
                    && q.dtype() == crate::tensor::DType::F32
                    && k.dtype() == crate::tensor::DType::F32
                    && v.dtype() == crate::tensor::DType::F32
                    && mask.dtype() == crate::tensor::DType::F32
                    && seq_kv_dev_opt.is_some()
                {
                    // Flatten the 4D mask [1,1,1,max_kv] -> 1D [max_kv]
                    // expected by the kernel.
                    let mask_1d = mask.flatten_all()?;
                    let seq_kv_dev = seq_kv_dev_opt.as_ref().unwrap();
                    match crate::inference::kernel::fused::fused_attn_decode_f32_hd512(
                        q,
                        &k,
                        &v,
                        &mask_1d,
                        seq_kv_dev,
                        n_rep,
                        scale as f32,
                    ) {
                        Ok(out) => Some(out),
                        Err(e) => {
                            tracing::warn!(
                                "fused_attn_decode_f32_hd512 fallback: {e}; using matmul chain"
                            );
                            None
                        }
                    }
                } else {
                    None
                }
            };
            #[cfg(not(feature = "gpu"))]
            let used_fused_hd512: Option<Tensor> = None;
            if let Some(out) = used_fused_hd512 {
                // Kernel output is [1, n_q_heads, 1, HD] - already final shape.
                // Push to alive_tensors so the kernel's fresh-alloc output
                // pointer stays valid across graph replays.
                self.graph_alive_tensors.push(out.clone());
                return Ok(out);
            }

            let q_grouped = q.reshape((b, self.n_kv_head, n_rep, hd))?;
            // Fix: split matmul().affine() so the
            // cuBLAS matmul output stays alive across graph replays.
            // The .affine() consumes the matmul output, then drops it;
            // captured affine kernel references the freed address on
            // replay -> ILLEGAL_ADDRESS.
            let raw_matmul = q_grouped.matmul_t(&k)?;
            let raw_att = raw_matmul.affine(scale as f32, 0.0)?;
            self.graph_alive_tensors.push(raw_matmul);
            let att = if let Some(qk_buf) = self.graph_attn_qk_buffer.as_ref() {
                qk_buf.slice_set(&raw_att, 0, 0)?;
                self.graph_alive_tensors.push(raw_att);
                qk_buf.clone()
            } else {
                raw_att
            };
            // route broadcast_add output through stable buffer.
            let raw_mask_added = att.broadcast_add(mask)?;
            let att = if let Some(buf) = self.graph_attn_mask_added_buffer.as_ref() {
                buf.slice_set(&raw_mask_added, 0, 0)?;
                // ROOT CAUSE FIX: keep raw_mask_added alive across
                // captured graph replays (sync cuMemAlloc + Rust drop would
                // otherwise free the captured kernel's output address).
                self.graph_alive_tensors.push(raw_mask_added);
                buf.clone()
            } else {
                raw_mask_added
            };
            // route softmax output through stable buffer.
            let raw_softmax = crate::tensor::ops::softmax_last_dim(&att)?;
            let att = if let Some(buf) = self.graph_attn_softmax_buffer.as_ref() {
                buf.slice_set(&raw_softmax, 0, 0)?;
                self.graph_alive_tensors.push(raw_softmax);
                buf.clone()
            } else {
                raw_softmax
            };
            // NOTE: do NOT `.contiguous()` V - it's a padded buffer at a
            // fixed device pointer; the reference matmul handles the stride
            // directly. Forcing contiguous would alloc+copy every replay.
            // Verified: contiguous() doesn't fix the HD=512
            // graph crash either, so we keep the cheap strided path.
            let raw_out = att.matmul(&v)?;
            let out = if let Some(out_buf) = self.graph_attn_out_buffer.as_ref() {
                out_buf.slice_set(&raw_out, 0, 0)?;
                self.graph_alive_tensors.push(raw_out);
                out_buf.clone()
            } else {
                raw_out
            };
            return out.reshape((b, self.n_head, 1, hd));
        }

        // Multi-token (prefill) or non-GQA fallback: keep repeat_kv path.
        // For single-token decode (q.dims[2] == 1) under graph capture
        // we ALSO route through the persistent QK/out buffers when
        // available - fresh-alloc matmul outputs baked into the
        // captured graph cause CUDA_ERROR_ILLEGAL_ADDRESS at first
        // replay. The GQA fast path above already does
        // this; this branch was the silent gap that left non-GQA
        // F-dtype models (moondream) un-graph-safe.
        let k = crate::tensor::ops::repeat_kv(k, n_rep)?;
        let v = crate::tensor::ops::repeat_kv(v, n_rep)?;
        // Prefill (multi-token): fuse scale+mask+softmax in ONE pass over the
        // scores. F16 models (the CPU fleet) never hit `softmax_last_dim_masked`'s
        // fast path - it requires F32, so an F16 score tensor falls back to the
        // unfused broadcast-add-mask + widen + softmax (several full-tensor passes,
        // the ~20% the F32 fusion note describes but which F16 never received).
        // `softmax_scaled_masked` has an F16 fast path and folds the scale in too,
        // dropping the separate affine pass. It falls back to the same F32 fused
        // form when its shape/dtype guards don't hold, so it is never worse.
        if q.dims()[2] > 1 {
            let raw_att = q.matmul_t(&k)?;
            let att = if self.attn_softcap.is_some() || self.alibi_slopes.is_some() {
                let capped = self.softcap_scores(raw_att.affine(scale as f32, 0.0)?)?;
                let capped = self.alibi_scores(capped, k.dims()[2] - q.dims()[2])?;
                crate::tensor::ops::softmax_last_dim_masked(&capped, mask)?
            } else {
                crate::tensor::ops::softmax_scaled_masked(&raw_att, scale, mask)?
            }
            .to_dtype(v.dtype())?;
            return att.matmul(&v.contiguous()?);
        }
        let raw_att = self.softcap_scores(q.matmul_t(&k)?.affine(scale as f32, 0.0)?)?;
        let raw_att = self.alibi_scores(raw_att, k.dims()[2] - 1)?;
        let att = if q.dims()[2] == 1 {
            if let Some(qk_buf) = self.graph_attn_qk_buffer.as_ref() {
                qk_buf.slice_set(&raw_att, 0, 0)?;
                qk_buf.clone()
            } else {
                raw_att
            }
        } else {
            raw_att
        };
        // Fused mask+softmax (CPU-F32): avoids materializing the [B,H,Pq,Pk]
        // att+mask tensor per layer - ~20% of CPU prefill at long prompts. GPU
        // path is bit-identical (fused op falls back to broadcast_add+softmax).
        let att = crate::tensor::ops::softmax_last_dim_masked(&att, mask)?;
        let raw_out = att.matmul(&v.contiguous()?)?;
        let out = if q.dims()[2] == 1 {
            if let Some(out_buf) = self.graph_attn_out_buffer.as_ref() {
                out_buf.slice_set(&raw_out, 0, 0)?;
                out_buf.clone()
            } else {
                raw_out
            }
        } else {
            raw_out
        };
        Ok(out)
    }
}

/// The fused decode against the unfused chain on synthetic weights.
#[cfg(all(test, feature = "gpu"))]
#[path = "fused_decode_tests.rs"]
mod fused_decode_parity;

/// Whether the split-K decode kernels serve a layer's heads: a head dimension they are built
/// for, and a query group of one to sixteen heads per KV head (eight at 256 wide).
#[cfg(feature = "gpu")]
fn splitk_serves(n_head: usize, n_kv_head: usize, head_dim: usize) -> bool {
    if n_kv_head == 0 || n_head < n_kv_head || !n_head.is_multiple_of(n_kv_head) {
        return false;
    }
    let group = n_head / n_kv_head;
    match head_dim {
        64 | 128 => group <= 16,
        256 => group <= 8,
        _ => false,
    }
}

/// The error a failed `what` of the quantised history ends the pass with, when the card ran out
/// of memory; `None` for any other failure, which moves the history to the F-dtype cache.
///
/// The F-dtype cache takes more bytes than the quantised one.
/// Under memory pressure the quantised history stays, and the out-of-memory error goes to the
/// prefill ladder and to the request's re-plan.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn kept_under_pressure(what: &str, e: &dyn std::fmt::Display) -> Option<crate::tensor::Error> {
    crate::inference::place::ladder::is_out_of_memory(e).then(|| {
        crate::tensor::Error::msg(format!(
            "quantised KV {what}: {e}; the quantised history is kept"
        ))
    })
}

/// Moves a layer's history from its quantised store `held` to the F-dtype `cache`.
///
/// `rows` counts the positions the store holds and `read` gives them back as K and V.
/// A store whose rows the F-dtype cache already mirrors is dropped without a read.
/// The store leaves the layer only once the cache holds its rows.
/// A read or an append that fails leaves the store in place and the error as it was:
/// the history is never lost, and an out-of-memory error stays one.
fn demote_history<Q, E: std::fmt::Display>(
    held: &mut Option<Q>,
    cache: &mut crate::inference::serve::spec_kv_cache::SpecKvCache,
    mirrored: bool,
    rows: impl Fn(&Q) -> usize,
    read: impl FnOnce(&Q) -> std::result::Result<(Tensor, Tensor), E>,
) -> Result<()> {
    let Some(q) = held.as_ref() else {
        return Ok(());
    };
    if !mirrored {
        let history = match rows(q) {
            0 => None,
            _ => Some(read(q).map_err(|e| {
                crate::tensor::Error::msg(format!("quantised KV history unreadable: {e}"))
            })?),
        };
        cache.reset();
        if let Some((k, v)) = history {
            if let Err(e) = cache.append(&k, &v) {
                cache.reset();
                return Err(e);
            }
        }
    }
    *held = None;
    Ok(())
}

#[cfg(test)]
mod demote_history_tests {
    use super::demote_history;
    use crate::inference::place::ladder::is_out_of_memory;
    use crate::inference::serve::spec_kv_cache::SpecKvCache;
    use crate::tensor::{DType, Device, Tensor};

    /// A store of `n` positions, `[1, 2, n, 4]` K and V on the host.
    fn store(n: usize) -> (Tensor, Tensor) {
        let k = Tensor::ones(&[1, 2, n, 4][..], DType::F32, &Device::Cpu).unwrap();
        (k.clone(), k)
    }

    /// A read that cannot allocate keeps the store in the layer and stays an out-of-memory
    /// error, so the prefill ladder and the request's re-plan go on with the history whole.
    #[test]
    fn a_demotion_that_cannot_allocate_keeps_the_history() {
        let mut held = Some(store(8224));
        let mut cache = SpecKvCache::new(64);
        let failed = demote_history(
            &mut held,
            &mut cache,
            false,
            |s| s.0.dims()[2],
            |_| Err::<(Tensor, Tensor), _>("[oom] cuda permute: out of memory"),
        );
        let err = failed.expect_err("the read failed");
        assert!(
            is_out_of_memory(&err),
            "{err} is not an out-of-memory error"
        );
        assert_eq!(held.as_ref().map(|s| s.0.dims()[2]), Some(8224));
        assert_eq!(cache.current_seq_len(), 0);
    }

    /// A dequantise or an append of the quantised history that runs out of memory ends the pass
    /// with an out-of-memory error and moves nothing to the wider F-dtype cache.
    /// Any other failure moves the history.
    #[test]
    fn the_history_stays_quantised_under_memory_pressure() {
        let oom = "Q8KvCache: V dequantize: alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")";
        let err = super::kept_under_pressure("dequantize", &oom).expect("kept");
        assert!(is_out_of_memory(&err), "{err}");
        assert!(
            super::kept_under_pressure("append", &"a shape the kernel does not take").is_none()
        );
    }

    /// A read that succeeds moves every row to the F-dtype cache and drops the store.
    #[test]
    fn a_demotion_moves_the_history() {
        let mut held = Some(store(6));
        let mut cache = SpecKvCache::new(4);
        demote_history(
            &mut held,
            &mut cache,
            false,
            |s| s.0.dims()[2],
            |s| Ok::<_, String>((s.0.clone(), s.1.clone())),
        )
        .unwrap();
        assert!(held.is_none());
        assert_eq!(cache.current_seq_len(), 6);
    }

    /// The prefill ladder over a layer whose demotion fails until room is made: every rung keeps
    /// the history, and the rung that runs once room is made attends the whole of it.
    #[test]
    fn the_prefill_ladder_ends_with_the_history_whole() {
        let mut held = Some(store(8224));
        let mut cache = SpecKvCache::new(64);
        let room = std::cell::Cell::new(false);
        let (seen, chunk) = crate::inference::place::recover::shrink_on_oom(
            "prefill",
            1024,
            |c| (c > 32).then_some(c / 2),
            |_| {
                room.set(true);
                true
            },
            |_| {
                let free = room.get();
                demote_history(
                    &mut held,
                    &mut cache,
                    false,
                    |s| s.0.dims()[2],
                    |s| match free {
                        true => Ok((s.0.clone(), s.1.clone())),
                        false => Err("[oom] cuda permute: out of memory".to_string()),
                    },
                )
                .map(|()| cache.current_seq_len())
            },
        )
        .expect("the rung after the room was made runs");
        assert_eq!(chunk, 32);
        assert_eq!(seen, 8224, "the history reached the F-dtype cache whole");
    }
}
