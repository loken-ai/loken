//! Text adapters a request selects on a loaded base model.
//!
//! The base weights are loaded once.
//! Each adapter a request names is read once, on its first request, and kept resident.
//! Its pairs sit on the device of the projection they correct, as the plan placed that layer.
//! A request selects its adapters before its forwards and clears them after.
//! Each projection then adds the fused pair of the selected adapters to the weight's answer.
//! A request that selects none runs on the base weights alone.
//!
//! A layer a Vulkan or OpenCL stack runs takes its pairs on the stack's device.
//! The stack holds each adapter's pairs from the first request that selects it.

use super::mixer::{DeltaProj, Mixer};
use super::projection::QMatMul;
use super::*;
use crate::inference::load::lora::{
    transformer_keys, LoraFile, ADAPTER_SITES, DELTA_ADAPTER_SITES, DELTA_OUT,
};
use crate::tensor::lora::{fuse_loras, LoraDelta};
use crate::tensor::Error;

/// The slot of a layer's fused QKV projection, after the slots of [`ADAPTER_SITES`].
const FUSED_QKV: usize = ADAPTER_SITES.len();

/// The slot of a layer's attention output gate, which the load split from its q projection.
const ATTN_GATE: usize = FUSED_QKV + 1;

/// The first of the slots of a delta-rule input projection held in parts.
/// The parts follow the order of [`DELTA_ADAPTER_SITES`].
const DELTA_PARTS: usize = ATTN_GATE + 1;

/// The slot of a delta-rule input projection held fused.
const DELTA_FUSED: usize = DELTA_PARTS + DELTA_OUT;

/// The last slot of [`site_mut`].
const LAST_SLOT: usize = DELTA_FUSED;

/// The slots of a layer's gate and up projections in [`ADAPTER_SITES`].
const GATE: usize = 4;
const UP: usize = 5;

/// One projection an adapter corrects, and its pair at strength 1.
pub(crate) struct AdapterPair {
    /// Index of the layer in the model's stack.
    layer: usize,
    /// The projection: a slot of [`site_mut`].
    slot: usize,
    /// The tensor-parallel share of the layer: 0 for the layer itself.
    share: usize,
    /// `[1, in, r]`.
    down: Tensor,
    /// `[1, r, out]`, the file's `alpha / r` folded in.
    up: Tensor,
}

impl AdapterPair {
    /// Bytes the pair holds on its device.
    fn bytes(&self) -> u64 {
        [&self.down, &self.up]
            .iter()
            .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
            .sum()
    }
}

/// The adapters a model holds for its requests, and the ones the running request selected.
#[derive(Default)]
pub(crate) struct AdapterLibrary {
    /// Each resident adapter by name, with the pairs of every projection it corrects.
    resident: Vec<(String, Vec<AdapterPair>)>,
    /// The adapters the running request selected, by name.
    selected: Vec<String>,
    /// The adapter the checkpoint carries, by name, attached whatever else is.
    checkpoint: Option<(String, LoraFile)>,
}

impl AdapterLibrary {
    fn pairs(&self, name: &str) -> Option<&[AdapterPair]> {
        self.resident
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p.as_slice())
    }
}

/// The projection of `part` in `slot`: a site of [`ADAPTER_SITES`], [`FUSED_QKV`],
/// [`ATTN_GATE`], a part of a delta-rule input projection, or [`DELTA_FUSED`].
/// `None` where the layer has no such projection.
pub(crate) fn site_mut(part: &mut GenericTransformerLayer, slot: usize) -> Option<&mut QMatMul> {
    match slot {
        0 => part.attn_q.as_mut(),
        1 => part.attn_k.as_mut(),
        2 => part.attn_v.as_mut(),
        3 => Some(&mut part.attn_output),
        GATE => part.ffn_gate.as_mut(),
        UP => Some(&mut part.ffn_up),
        6 => Some(&mut part.ffn_down),
        FUSED_QKV => part.attn_qkv.as_mut(),
        ATTN_GATE => part.attn_gate.as_mut(),
        _ if (DELTA_PARTS..=DELTA_FUSED).contains(&slot) => {
            let Mixer::DeltaNet(net) = &mut part.mixer else {
                return None;
            };
            match (&mut net.proj, slot - DELTA_PARTS) {
                (DeltaProj::Fused(w), DELTA_OUT) => Some(w),
                (
                    DeltaProj::Split {
                        qkv,
                        z,
                        alpha,
                        beta,
                    },
                    k,
                ) => [qkv, z, alpha, beta].into_iter().nth(k),
                (DeltaProj::Ba { qkv, z, .. }, k) => [qkv, z].into_iter().nth(k),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The projection of `part` in `slot`, as [`site_mut`] names it.
#[cfg(any(feature = "vulkan", feature = "opencl"))]
fn site(part: &GenericTransformerLayer, slot: usize) -> Option<&QMatMul> {
    match slot {
        0 => part.attn_q.as_ref(),
        1 => part.attn_k.as_ref(),
        2 => part.attn_v.as_ref(),
        3 => Some(&part.attn_output),
        GATE => part.ffn_gate.as_ref(),
        UP => Some(&part.ffn_up),
        6 => Some(&part.ffn_down),
        FUSED_QKV => part.attn_qkv.as_ref(),
        ATTN_GATE => part.attn_gate.as_ref(),
        _ if (DELTA_PARTS..=DELTA_FUSED).contains(&slot) => {
            let Mixer::DeltaNet(net) = &part.mixer else {
                return None;
            };
            match (&net.proj, slot - DELTA_PARTS) {
                (DeltaProj::Fused(w), DELTA_OUT) => Some(w),
                (
                    DeltaProj::Split {
                        qkv,
                        z,
                        alpha,
                        beta,
                    },
                    k,
                ) => [qkv, z, alpha, beta].into_iter().nth(k),
                (DeltaProj::Ba { qkv, z, .. }, k) => [qkv, z].into_iter().nth(k),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Where a pair of a file lands in a layer.
#[derive(Clone, Copy)]
enum Landing {
    /// A site of [`ADAPTER_SITES`]: its own projection, or a fused one that holds it.
    Site(usize),
    /// The output gate the load split from the q projection.
    Gate,
    /// A part of a delta-rule input projection, by its index in [`DELTA_ADAPTER_SITES`].
    DeltaIn(usize),
}

/// The q and gate halves of `up` `[r, 2 * heads * width]`, whose columns hold per head its q
/// then its gate.
fn split_q_gate_columns(up: &Tensor, heads: usize) -> Result<(Tensor, Tensor)> {
    let (r, out) = up.dims2()?;
    let width = out / (2 * heads.max(1));
    // MEMORY: bounded by 1 adapter weight.
    let grouped = up.reshape((r, heads, 2, width))?;
    let half = |at: usize| -> Result<Tensor> {
        grouped
            .narrow(2, at, 1)?
            .contiguous()?
            .reshape((r, heads * width))
    };
    Ok((half(0)?, half(1)?))
}

/// One delta of an adapter file placed on one projection.
pub(crate) struct SiteDelta {
    pub layer: usize,
    /// The projection the file names: a site of [`ADAPTER_SITES`], or past them a site of
    /// [`DELTA_ADAPTER_SITES`].
    pub site: usize,
    /// The projection that takes the delta: `site`, or [`FUSED_QKV`] for q, k and v of a layer
    /// that fuses them.
    pub slot: usize,
    pub share: usize,
    /// On the device of the projection it corrects.
    pub delta: LoraDelta,
}

/// `up` `[r, w]` placed at column `offset` of `[r, total]` zeros.
fn place_columns(up: &Tensor, offset: usize, total: usize) -> Result<Tensor> {
    let (r, w) = up.dims2()?;
    let device = up.device();
    // MEMORY: bounded by 1 adapter weight: `r` rows of the projection's width.
    let mut parts = Vec::with_capacity(3);
    if offset > 0 {
        parts.push(Tensor::zeros_on((r, offset), up.dtype(), &device)?);
    }
    parts.push(up.clone());
    if total > offset + w {
        parts.push(Tensor::zeros_on(
            (r, total - offset - w),
            up.dtype(),
            &device,
        )?);
    }
    // MEMORY: bounded by 1 adapter weight, as above.
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 1)?.contiguous()
}

impl GenericHeteroTransformer {
    /// Calls `f` on every projection an adapter may reach, in every layer and every share.
    pub(crate) fn each_adapted_projection(&mut self, mut f: impl FnMut(&mut QMatMul)) {
        for layer in self.layers.iter_mut() {
            let mut shards = std::mem::take(&mut layer.tp_shards);
            for part in std::iter::once(&mut *layer).chain(shards.iter_mut()) {
                for slot in 0..=LAST_SLOT {
                    if let Some(p) = site_mut(part, slot) {
                        f(p);
                    }
                }
            }
            layer.tp_shards = shards;
        }
    }

    /// The deltas of `file` at `strength` for the projections of this model.
    ///
    /// Each delta is moved to the device of the projection it corrects.
    /// A projection cut by rows across a layer's shares takes its slice of the delta's outputs.
    /// A projection cut by columns takes its slice of the delta's inputs.
    /// A fused QKV projection takes the q, k and v deltas, each `up` placed at the columns of its
    /// part of the fused outputs and zero elsewhere.
    /// A gate and up the load fused into `ffn_up` take the gate and up deltas the same way, the
    /// gate's columns first.
    /// A q projection the load split from its output gate takes the q columns of the q delta, and
    /// the gate takes the gate columns.
    /// A delta-rule input projection takes the deltas of its parts, each `up` placed at the
    /// columns of its part when the projection is fused.
    /// A delta-rule output projection takes its delta as an attention output does.
    pub(crate) fn adapter_deltas(
        &mut self,
        file: &LoraFile,
        strength: f32,
    ) -> Result<Vec<SiteDelta>> {
        let first = self.first_layer;
        let heads = self.config.n_head;
        let mut out = Vec::new();
        let find = |layer: usize, projection: &str| -> Result<Option<LoraDelta>> {
            for key in transformer_keys(layer, projection) {
                if let Some(d) = file.delta_for_key(&key, strength)? {
                    return Ok(Some(d));
                }
            }
            Ok(None)
        };
        for i in 0..self.layers.len() {
            for (site, (projection, by_rows)) in ADAPTER_SITES.iter().enumerate() {
                let Some(delta) = find(first + i, projection)? else {
                    continue;
                };
                let layer = &self.layers[i];
                // A q the load fused with k and v is as wide as the heads.
                let q_width = match layer.attn_q.as_ref().map_or(0, QMatMul::out_dim) {
                    0 => heads * self.config.head_dim,
                    n => n,
                };
                let gated = site == 0
                    && layer.attn_gate.is_some()
                    && q_width != 0
                    && delta.up.dim(1)? == 2 * q_width;
                if !gated {
                    self.place_delta(
                        i,
                        Landing::Site(site),
                        projection,
                        *by_rows,
                        delta,
                        &mut out,
                    )?;
                    continue;
                }
                let (q, gate) = split_q_gate_columns(&delta.up, heads)?;
                for (landing, up) in [(Landing::Site(0), q), (Landing::Gate, gate)] {
                    let half = LoraDelta {
                        down: delta.down.clone(),
                        up,
                        scale: delta.scale,
                    };
                    self.place_delta(i, landing, projection, *by_rows, half, &mut out)?;
                }
            }
            for (k, projection) in DELTA_ADAPTER_SITES.iter().enumerate() {
                let Some(delta) = find(first + i, projection)? else {
                    continue;
                };
                if !self.layers[i].tp_shards.is_empty() {
                    return Err(Error(format!(
                        "adapter: layer {} {projection}: a delta-rule layer cut across shares takes no adapter",
                        first + i
                    )));
                }
                let (landing, by_rows) = match k {
                    DELTA_OUT => (Landing::Site(3), ADAPTER_SITES[3].1),
                    _ => (Landing::DeltaIn(k), true),
                };
                self.place_delta(i, landing, projection, by_rows, delta, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Appends to `out` the deltas `delta` gives layer `i` and each of its shares at `landing`.
    ///
    /// `by_rows` says how a share cuts the projection, as [`ADAPTER_SITES`] says it.
    /// `projection` names the file's projection in an error.
    fn place_delta(
        &mut self,
        i: usize,
        landing: Landing,
        projection: &str,
        by_rows: bool,
        delta: LoraDelta,
        out: &mut Vec<SiteDelta>,
    ) -> Result<()> {
        let first = self.first_layer;
        let q_out = self.config.n_head * self.config.head_dim;
        let kv_out = self.config.n_kv_head * self.config.head_dim;
        let layer = &mut self.layers[i];
        let ranks = 1 + layer.tp_shards.len();
        let mut shards = std::mem::take(&mut layer.tp_shards);
        let parts = std::iter::once(&mut *layer).chain(shards.iter_mut());
        let mut result = Ok(());
        for (share, part) in parts.enumerate() {
            let placed = (|| -> Result<Option<SiteDelta>> {
                let (down, up) = match (ranks, by_rows) {
                    (1, _) => (delta.down.clone(), delta.up.clone()),
                    (_, true) => {
                        let per = delta.up.dim(1)? / ranks;
                        (
                            delta.down.clone(),
                            delta.up.narrow(1, share * per, per)?.contiguous()?,
                        )
                    }
                    (_, false) => {
                        let per = delta.down.dim(0)? / ranks;
                        (
                            delta.down.narrow(0, share * per, per)?.contiguous()?,
                            delta.up.clone(),
                        )
                    }
                };
                let width = up.dim(1)?;
                let (site, slot, up) = match landing {
                    Landing::Site(site) => {
                        // A share of a fused QKV projection holds its q, then its k, then its v.
                        let fused = site < 3 && site_mut(part, site).is_none();
                        // A share whose gate and up the load fused holds its gate, then its up,
                        // in `ffn_up`, twice as wide as either.
                        let fused_ffn = (site == GATE || site == UP)
                            && part.ffn_gate.is_none()
                            && part.ffn_up.out_dim() == 2 * width;
                        if fused {
                            let q = q_out / ranks;
                            // The fused projection's own width gives its k and v: a layer may
                            // hold fewer key heads than the model's header counts.
                            let kv = match site_mut(part, FUSED_QKV).map_or(0, |w| w.out_dim()) {
                                n if n > q => (n - q) / 2,
                                _ => kv_out / ranks,
                            };
                            let offset = [0, q, q + kv][site];
                            (site, FUSED_QKV, place_columns(&up, offset, q + 2 * kv)?)
                        } else if fused_ffn {
                            let offset = (site - GATE) * width;
                            (site, UP, place_columns(&up, offset, 2 * width)?)
                        } else {
                            (site, site, up)
                        }
                    }
                    Landing::Gate => (0, ATTN_GATE, up),
                    Landing::DeltaIn(k) => {
                        let Mixer::DeltaNet(net) = &part.mixer else {
                            return Ok(None);
                        };
                        let d = net.dims;
                        let (conv, z, heads) = (d.conv_dim(), d.v_heads * d.v_dim, d.v_heads);
                        // The file's sites of a delta-rule layer follow those of ADAPTER_SITES.
                        let site = ADAPTER_SITES.len() + k;
                        match &net.proj {
                            DeltaProj::Fused(w) => {
                                let offset = [0, conv, conv + z, conv + z + heads][k];
                                let total = match w.out_dim() {
                                    0 => conv + z + 2 * heads,
                                    n => n,
                                };
                                (site, DELTA_FUSED, place_columns(&up, offset, total)?)
                            }
                            DeltaProj::Ba { .. } if k >= 2 => {
                                return Err(Error(format!(
                                    "adapter: layer {} {projection}: a delta-rule layer that packs its gates takes no adapter on them",
                                    first + i
                                )));
                            }
                            _ => (site, DELTA_PARTS + k, up),
                        }
                    }
                };
                let Some(weight) = site_mut(part, slot) else {
                    return Ok(None);
                };
                let n = weight.out_dim();
                if n != 0 && up.dim(1)? != n {
                    return Err(Error(format!(
                        "adapter: layer {} {projection} projects to {} on a weight producing {n}",
                        first + i,
                        up.dim(1)?
                    )));
                }
                let device = weight.device();
                Ok(Some(SiteDelta {
                    layer: i,
                    site,
                    slot,
                    share,
                    delta: LoraDelta {
                        down: down.to_device(&device)?,
                        up: up.to_device(&device)?,
                        scale: delta.scale,
                    },
                }))
            })();
            match placed {
                Ok(Some(d)) => out.push(d),
                Ok(None) => {}
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        layer.tp_shards = shards;
        result
    }

    /// Attaches `file`, the adapter the checkpoint carries, under `name`.
    ///
    /// It stays attached when the attached set changes: [`Self::set_adapters`] attaches it first.
    /// The other attached adapters are detached.
    /// Returns the projections it corrects.
    /// The whole model refuses a file that corrects none of its projections.
    pub fn attach_checkpoint_adapter(&mut self, name: &str, file: LoraFile) -> Result<usize> {
        self.adapter_library.checkpoint = Some((name.to_string(), file));
        let (first, held_to, n) = self.segment_range();
        let whole = first == 0 && held_to == n;
        let attached = self.set_adapters(&[]).map(|r| r.projections);
        match attached {
            Ok(0) if whole => {
                self.adapter_library.checkpoint = None;
                self.set_adapters(&[])?;
                Err(Error(format!(
                    "adapter {name} matched no projection on this checkpoint"
                )))
            }
            Ok(n) => Ok(n),
            Err(e) => {
                self.adapter_library.checkpoint = None;
                self.set_adapters(&[])?;
                Err(e)
            }
        }
    }

    /// Attaches the checkpoint's own adapter on projections the caller just cleared.
    ///
    /// Returns the name of the adapter and the projections it corrects, `None` without one.
    pub(crate) fn reattach_checkpoint_adapter(&mut self) -> Result<Option<(String, usize)>> {
        let Some((name, file)) = self.adapter_library.checkpoint.take() else {
            return Ok(None);
        };
        let applied = (|| -> Result<usize> {
            let mut sites = std::collections::BTreeSet::new();
            for d in self.adapter_deltas(&file, 1.0)? {
                let mut part = &mut self.layers[d.layer];
                if d.share > 0 {
                    part = &mut part.tp_shards[d.share - 1];
                }
                if let Some(weight) = site_mut(part, d.slot) {
                    weight.add_lora(d.delta)?;
                    sites.insert((d.layer, d.site));
                }
            }
            Ok(sites.len())
        })();
        let out = applied.map(|n| Some((name.clone(), n)));
        self.adapter_library.checkpoint = Some((name, file));
        out
    }

    /// Reads the adapter file at `path` and keeps it resident under `name`.
    ///
    /// Returns the bytes its pairs hold on their devices.
    /// A file already resident under `name` is not read again.
    /// The whole model refuses a file that corrects none of its projections.
    /// A segment of a cut model keeps such a file with no pair.
    pub fn load_adapter(&mut self, name: &str, path: &std::path::Path) -> Result<u64> {
        if let Some(pairs) = self.adapter_library.pairs(name) {
            return Ok(pairs.iter().map(AdapterPair::bytes).sum());
        }
        let file = LoraFile::load(&path.to_string_lossy(), &Device::Cpu)?;
        // The deltas of one projection fuse into one pair.
        let mut by_slot: std::collections::BTreeMap<(usize, usize, usize), Vec<LoraDelta>> =
            std::collections::BTreeMap::new();
        for d in self.adapter_deltas(&file, 1.0)? {
            by_slot
                .entry((d.layer, d.slot, d.share))
                .or_default()
                .push(d.delta);
        }
        let mut pairs = Vec::with_capacity(by_slot.len());
        for ((layer, slot, share), deltas) in by_slot {
            let din = deltas[0].down.dim(0)?;
            let dout = deltas[0].up.dim(1)?;
            let Some((down, up)) = fuse_loras(&deltas, din, dout) else {
                continue;
            };
            pairs.push(AdapterPair {
                layer,
                slot,
                share,
                down,
                up,
            });
        }
        // A segment that holds none of the layers the adapter corrects keeps its name with no pair.
        // Selecting the adapter there applies it to nothing.
        if pairs.is_empty() {
            let (first, held_to, n) = self.segment_range();
            if first == 0 && held_to == n {
                return Err(Error(format!(
                    "adapter {name} matched no projection on this checkpoint"
                )));
            }
        }
        let bytes = pairs.iter().map(AdapterPair::bytes).sum();
        self.adapter_library
            .resident
            .push((name.to_string(), pairs));
        Ok(bytes)
    }

    /// Names of the adapters resident for requests, in the order they were read.
    pub fn resident_adapters(&self) -> Vec<String> {
        self.adapter_library
            .resident
            .iter()
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// Bytes the resident adapters hold, by device.
    pub fn resident_adapter_bytes(&self) -> Vec<(crate::tensor::DeviceLocation, u64)> {
        let mut by_device: Vec<(crate::tensor::DeviceLocation, u64)> = Vec::new();
        for (_, pairs) in &self.adapter_library.resident {
            for p in pairs {
                let at = p.down.device().location();
                match by_device.iter_mut().find(|(d, _)| *d == at) {
                    Some((_, b)) => *b += p.bytes(),
                    None => by_device.push((at, p.bytes())),
                }
            }
        }
        by_device
    }

    /// Selects the adapters the next forwards add to the base, each at its strength.
    ///
    /// An empty list returns every projection to the base and the attached adapters.
    /// An adapter not yet resident is resolved by name in the adapter directory and read.
    /// Several adapters on one projection fuse into one pair.
    ///
    /// A change of the selection moves the graph generation.
    pub fn select_adapters(&mut self, wanted: &[(String, f32)]) -> Result<()> {
        if !wanted.is_empty() || !self.adapter_library.selected.is_empty() {
            self.note_adapters_changed();
        }
        self.each_adapted_projection(|p| p.select_lora(None));
        self.adapter_library.selected.clear();
        for (name, strength) in wanted {
            if !strength.is_finite() {
                return Err(Error(format!("adapter {name}: strength {strength}")));
            }
            if self.adapter_library.pairs(name).is_none() {
                let path = crate::inference::load::lora::resolve(name).map_err(Error)?;
                self.load_adapter(name, &path)?;
            }
        }
        let mut by_slot: std::collections::BTreeMap<
            (usize, usize, usize),
            Vec<(&AdapterPair, f32)>,
        > = std::collections::BTreeMap::new();
        for (name, strength) in wanted {
            for p in self.adapter_library.pairs(name).unwrap_or_default() {
                by_slot
                    .entry((p.layer, p.slot, p.share))
                    .or_default()
                    .push((p, *strength));
            }
        }
        let mut chosen = Vec::with_capacity(by_slot.len());
        for (key, pairs) in by_slot {
            let pair = match pairs.as_slice() {
                [(p, s)] if *s == 1.0 => Some((p.down.clone(), p.up.clone())),
                _ => {
                    let (din, dout) = (pairs[0].0.down.dim(1)?, pairs[0].0.up.dim(2)?);
                    let deltas = pairs
                        .iter()
                        .map(|(p, s)| {
                            Ok(LoraDelta {
                                down: p.down.squeeze(0)?,
                                up: p.up.squeeze(0)?,
                                scale: *s,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    fuse_loras(&deltas, din, dout)
                }
            };
            chosen.push((key, pair));
        }
        for ((layer, slot, share), pair) in chosen {
            let mut part = &mut self.layers[layer];
            if share > 0 {
                part = &mut part.tp_shards[share - 1];
            }
            if let Some(weight) = site_mut(part, slot) {
                weight.select_lora(pair);
            }
        }
        if let Err(e) = self.select_on_accelerators(wanted) {
            self.select_adapters(&[])?;
            return Err(e);
        }
        self.adapter_library.selected = wanted.iter().map(|(n, _)| n.clone()).collect();
        Ok(())
    }

    /// Names of the adapters the running request selected.
    pub fn selected_adapters(&self) -> &[String] {
        &self.adapter_library.selected
    }

    /// Puts the pairs of each adapter of `wanted` on the devices of the Vulkan and OpenCL
    /// stacks that lack them, then selects `wanted` on every stack.
    fn select_on_accelerators(&mut self, wanted: &[(String, f32)]) -> Result<()> {
        #[cfg(any(feature = "vulkan", feature = "opencl"))]
        {
            if self.vulkan.is_empty() && self.opencl.is_empty() {
                return Ok(());
            }
            for (name, _) in wanted {
                if self.vulkan.holds_adapter(name) && self.opencl.holds_adapter(name) {
                    continue;
                }
                let mut pairs = Vec::new();
                for p in self.adapter_library.pairs(name).unwrap_or_default() {
                    if p.share == 0 && self.on_accelerator(p.layer) {
                        self.low_rank_pairs(p.layer, p.slot, &p.down, &p.up, &mut pairs)?;
                    }
                }
                let bytes = self.vulkan.hold_adapter(name, &pairs)?
                    + self.opencl.hold_adapter(name, &pairs)?;
                tracing::info!(
                    "adapter {name}: {:.1} MB on the Vulkan and OpenCL devices",
                    bytes as f64 / 1e6
                );
            }
            self.vulkan.select_adapters(wanted)?;
            self.opencl.select_adapters(wanted)
        }
        #[cfg(not(any(feature = "vulkan", feature = "opencl")))]
        {
            let _ = wanted;
            Ok(())
        }
    }

    /// Gives the Vulkan and OpenCL stacks the pairs of the attached adapters, read from the
    /// projections of their layers.
    pub(crate) fn attach_on_accelerators(&mut self) -> Result<()> {
        #[cfg(any(feature = "vulkan", feature = "opencl"))]
        {
            if self.vulkan.is_empty() && self.opencl.is_empty() {
                return Ok(());
            }
            let mut pairs = Vec::new();
            for layer in 0..self.layers.len() {
                if !self.on_accelerator(layer) {
                    continue;
                }
                for slot in 0..=LAST_SLOT {
                    let attached = site(&self.layers[layer], slot)
                        .and_then(|p| p.attached_pair())
                        .cloned();
                    if let Some((down, up)) = attached {
                        self.low_rank_pairs(layer, slot, &down, &up, &mut pairs)?;
                    }
                }
            }
            self.vulkan.set_attached(&pairs)?;
            self.opencl.set_attached(&pairs)
        }
        #[cfg(not(any(feature = "vulkan", feature = "opencl")))]
        Ok(())
    }

    /// Whether a Vulkan or OpenCL stack runs layer `layer`.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    fn on_accelerator(&self, layer: usize) -> bool {
        self.vulkan.device_of(layer).is_some() || self.opencl.device_of(layer).is_some()
    }

    /// Appends to `out` the pairs a stack adds for the pair `(down, up)` on projection `slot` of
    /// layer `layer`, `([1, in, r], [1, r, out])`.
    ///
    /// A stack holds q, k and v apart, and the gate and the up apart.
    /// The `up` of a fused QKV pair splits at the columns of q, k and v, as [`Self::adapter_deltas`]
    /// placed them.
    /// The `up` of a fused gate and up pair splits at the middle, the gate's columns first.
    /// A part whose columns are all zero corrects nothing and is left out.
    /// A layer with routed experts runs no dense FFN, so its FFN pairs are left out.
    /// A pair on an output gate or a delta-rule projection is refused: a stack holds none.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    fn low_rank_pairs(
        &self,
        layer: usize,
        slot: usize,
        down: &Tensor,
        up: &Tensor,
        out: &mut Vec<crate::inference::kernel::low_rank::LowRank>,
    ) -> Result<()> {
        use crate::inference::kernel::low_rank::{self, LowRank};
        if slot > FUSED_QKV {
            return Err(Error(format!(
                "adapter: layer {layer} runs on a Vulkan or OpenCL stack, which takes no adapter on an output gate or a delta-rule projection"
            )));
        }
        let part = &self.layers[layer];
        let (_, cols, rank) = down.dims3()?;
        let width = up.dim(2)?;
        let parts: Vec<(usize, usize, usize)> = match slot {
            FUSED_QKV => {
                let q = self.config.n_head * self.config.head_dim;
                let kv = self.config.n_kv_head * self.config.head_dim;
                vec![
                    (low_rank::Q, 0, q),
                    (low_rank::K, q, kv),
                    (low_rank::V, q + kv, kv),
                ]
            }
            UP if part.ffn_gate.is_none() => {
                vec![
                    (low_rank::GATE, 0, width / 2),
                    (low_rank::UP, width / 2, width / 2),
                ]
            }
            _ => vec![(slot, 0, width)],
        };
        // MEMORY: bounded by 1 adapter weight.
        let host = |t: &Tensor| -> Result<Vec<f32>> {
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let down = host(&down.squeeze(0)?.t()?.contiguous()?)?;
        let up = up.squeeze(0)?;
        for (site, offset, rows) in parts {
            let ffn = matches!(site, low_rank::GATE | low_rank::UP | low_rank::DOWN);
            if ffn && part.moe.is_some() {
                continue;
            }
            let up = host(&up.narrow(1, offset, rows)?.t()?.contiguous()?)?;
            if up.iter().all(|v| *v == 0.0) {
                continue;
            }
            out.push(LowRank {
                layer,
                site,
                rank,
                cols,
                rows,
                down: down.clone(),
                up,
            });
        }
        Ok(())
    }

    /// Moves the graph generation.
    ///
    /// A graph recorded before the change of the adapters is not replayed after it.
    pub(crate) fn note_adapters_changed(&mut self) {
        self.graph_generation = self.graph_generation.wrapping_add(1);
    }
}
