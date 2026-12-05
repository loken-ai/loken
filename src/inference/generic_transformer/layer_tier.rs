//! The host tier of the attending layers of the generic transformer.
//!
//! A load whose cards hold less context than the model reaches gives each attending layer a
//! [`CardTier`]: the layer's card cache holds the tier's page slots, and host memory holds the
//! sequence once it passes them.
//! A model with a layer the tier does not page keeps its context where the cards hold it.

use super::layer_attn::Projected;
use super::mixer::Mixer;
use super::{GenericHeteroTransformer, GenericTransformerLayer, SpecKvCache};
use crate::inference::cache::kv_host_tier::{PageShape, TierLoad};
use crate::inference::cache::kv_tier_card::CardTier;
use crate::tensor::{DType, Result, Tensor};
use tracing::info;

impl GenericTransformerLayer {
    /// Whether a step of `rows` rows at `pos` attends through the host tier.
    pub(super) fn kv_tier_takes(&self, pos: usize, rows: usize) -> bool {
        self.kv_tier.as_ref().is_some_and(|t| t.takes(pos, rows))
    }

    /// Whether the tier holds this layer's sequence now.
    pub(super) fn kv_tier_engaged(&self) -> bool {
        self.kv_tier.as_ref().is_some_and(|t| t.engaged())
    }

    /// Why this layer's cache cannot be paged by the host tier, `None` when it can.
    fn kv_tier_block(&self) -> Option<&'static str> {
        match &self.mixer {
            Mixer::Attention => {}
            Mixer::Mla(_) | Mixer::LatentMqa(_) | Mixer::CompressedBand(_) => {
                return Some("it attends over latent rows of its own")
            }
            Mixer::DiffAttention(_) | Mixer::Dragon(_) => {
                return Some("it attends over key and value rows of its own")
            }
            _ => return None,
        }
        #[cfg(feature = "gpu")]
        if self.quant_kv.is_some() {
            return Some("its cache is quantised");
        }
        if self.context.is_some() {
            return Some("its cache is cut over several cards");
        }
        if !self.tp_shards.is_empty() {
            return Some("it is split across cards");
        }
        if self.sliding_window.is_some()
            || self.prefill_mask_window.is_some()
            || self.kv_cache.is_windowed()
        {
            return Some("it attends over a window");
        }
        if self.attn_sinks.is_some() {
            return Some("its softmax has sink logits");
        }
        if self.sparse.is_some() {
            return Some("it selects the tokens it attends");
        }
        if self.hyper.is_some() {
            return Some("its residual is wide");
        }
        if self.attn_softcap.is_some() || self.alibi_slopes.is_some() {
            return Some("its scores are capped or biased by distance");
        }
        if self.populate_dual_kv || self.cpu_q8_kv.is_some() || self.cpu_f16_kv.is_some() {
            return Some("it keeps a second store of its rows");
        }
        None
    }

    /// Gives this layer the host tier of `load`.
    fn attach_kv_tier(&mut self, load: &TierLoad) {
        let shape = PageShape {
            n_kv: self.n_kv_head,
            head_dim: self.head_dim,
            page: load.page,
        };
        self.kv_cache = SpecKvCache::new(load.held());
        self.kv_tier = Some(Box::new(CardTier::new(
            load.plan,
            shape,
            self.n_head,
            load.reach as usize,
        )));
    }

    /// The attention of a step through the host tier.
    ///
    /// `q` is `[1, n_head, rows, head_dim]` and `k`, `v` are `[1, n_kv, rows, head_dim]`, all
    /// rotated, the rows at `index_pos..`.
    /// Returns `[1, rows, n_head * head_dim]`.
    pub(super) fn attend_tiered(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        let (b, rows) = (q.dim(0)?, q.dim(2)?);
        if b != 1 {
            crate::tensor::bail!("kv host tier: a step of {b} sequences");
        }
        let scale = self
            .attention_scale
            .unwrap_or_else(|| 1.0 / (self.head_dim as f64).sqrt()) as f32;
        let dtype = if self.kv_f16 { DType::F16 } else { k.dtype() };
        let device = k.device();
        let (n_kv, head_dim) = (self.n_kv_head, self.head_dim);
        let Some(tier) = self.kv_tier.as_mut() else {
            crate::tensor::bail!("kv host tier: the layer has none");
        };
        if index_pos == 0 {
            tier.reset(&mut self.kv_cache);
        }
        if !tier.engaged() {
            if self.kv_cache.position() != index_pos {
                crate::tensor::bail!(
                    "kv host tier: the cache ends at {}, the step starts at {index_pos}",
                    self.kv_cache.position()
                );
            }
            if self.kv_cache.k_buffer().is_none() {
                self.kv_cache.preallocate(n_kv, head_dim, dtype, &device)?;
            }
            tier.engage(&mut self.kv_cache)?;
        }
        if tier.len() != index_pos {
            crate::tensor::bail!(
                "kv host tier: host memory holds {} positions, the step starts at {index_pos}",
                tier.len()
            );
        }
        let y = tier.attend(&mut self.kv_cache, q, k, v, scale)?;
        y.transpose(1, 2)?
            .contiguous()?
            .reshape((1, rows, self.n_head * self.head_dim))
    }

    /// The attention of `x`'s rows and its output projection, through the host tier.
    /// A draft verify's rows each run as the decode step they stand for.
    pub(super) fn forward_attn_tiered(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        pre_computed_qkv: Option<&Tensor>,
    ) -> Result<Tensor> {
        let rows = x.dim(1)?;
        let y = if rows > 1 && crate::tensor::quantized::DecodeOrder::active() {
            let mut ys = Vec::with_capacity(rows);
            for r in 0..rows {
                let projected = pre_computed_qkv
                    .map(|t| t.narrow(1, r, 1))
                    .transpose()?
                    .map(Projected::Qkv);
                let (y, _) = self.attend(
                    &x.narrow(1, r, 1)?,
                    None,
                    index_pos + r,
                    None,
                    projected,
                    None,
                )?;
                ys.push(y);
            }
            // MEMORY: bounded by the verify window: the decode order holds at most `VERIFY_ROWS` rows.
            Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1)?
        } else {
            let projected = pre_computed_qkv.map(|t| Projected::Qkv(t.clone()));
            self.attend(x, mask, index_pos, None, projected, None)?.0
        };
        let y = self.gate_attention(x, y)?;
        self.attn_output_projection(&y, false)
    }

    /// Cuts the layer's cache to `len` positions through the tier.
    /// False, with nothing done, when the tier does not hold the sequence.
    pub(super) fn kv_tier_trim(&mut self, len: usize) -> bool {
        let Some(tier) = self.kv_tier.as_mut().filter(|t| t.engaged()) else {
            return false;
        };
        if let Err(e) = tier.trim(&mut self.kv_cache, len) {
            tracing::warn!("kv host tier: not cut to {len}: {e}");
            tier.reset(&mut self.kv_cache);
        }
        true
    }
}

impl GenericHeteroTransformer {
    /// Why the host tier cannot page this model's caches, `None` when it can.
    pub fn kv_tier_block(&self) -> Option<String> {
        if self.config.shared_kv_layers > 0 {
            return Some("layers read the caches of other layers".into());
        }
        if self.config.hyper.is_some() || self.output_hyper.is_some() || self.wide_sparse.is_some()
        {
            return Some("the residual is wide".into());
        }
        if !self.vulkan.is_empty() || !self.opencl.is_empty() {
            return Some("layers run on an accelerator".into());
        }
        let draft = self.draft.as_ref().map(|d| &d.layer);
        self.layers
            .iter()
            .chain(draft)
            .enumerate()
            .find_map(|(i, l)| l.kv_tier_block().map(|why| format!("layer {i}: {why}")))
    }

    /// Gives every attending layer the host tier of `load`, the draft head's included.
    ///
    /// A model the tier cannot page keeps the context `without`, the one its cards hold, and
    /// false comes back.
    pub fn attach_kv_tier(&mut self, load: &TierLoad, without: usize) -> bool {
        if let Some(why) = self.kv_tier_block() {
            info!("kv host tier: not engaged, {why}; the context stays at {without} positions");
            std::sync::Arc::make_mut(&mut self.config).max_q8_seq_len = without;
            return false;
        }
        let mut first = true;
        let draft = self.draft.as_mut().map(|d| &mut d.layer);
        for l in self.layers.iter_mut().chain(draft) {
            if !l.attends() {
                continue;
            }
            l.attach_kv_tier(load);
            if std::mem::take(&mut first) {
                if let Some(t) = l.kv_tier.as_mut() {
                    t.announce();
                }
            }
        }
        info!(
            "kv host tier: each attending layer keeps {} positions on its card, {} pages of {}; \
             host memory holds a sequence up to {} positions",
            load.held(),
            load.plan.slots,
            load.page,
            load.reach
        );
        true
    }

    /// Whether some layer has a host tier.
    pub fn has_kv_tier(&self) -> bool {
        self.layers.iter().any(|l| l.kv_tier.is_some())
    }

    /// Whether a step of `rows` rows at `pos` attends through the host tier on some layer.
    pub fn kv_tier_takes(&self, pos: usize, rows: usize) -> bool {
        self.layers.iter().any(|l| l.kv_tier_takes(pos, rows))
    }
}
