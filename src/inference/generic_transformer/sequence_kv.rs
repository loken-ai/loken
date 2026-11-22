//! The caches of one sequence, held apart from the model while another sequence runs.
//!
//! A model runs over the caches its layers hold.
//! Several sequences share the model by exchanging those caches: the sequence about to run puts
//! its own in the layers and takes back the ones they held.
//! An exchange moves the caches: no row is copied.

#[allow(unused_imports)]
use super::*;
use crate::inference::cache::cpu_f16_kv::CpuF16Kv;
use crate::inference::cache::cpu_q8_kv::CpuQ8Kv;

/// What one layer keeps for one sequence: its cache and the host stores its decode reads.
struct LayerKv {
    kv: SpecKvCache,
    cpu_q8: Option<CpuQ8Kv>,
    cpu_f16: Option<CpuF16Kv>,
    /// The same for each share of a layer split over cards.
    shards: Vec<LayerKv>,
}

/// The caches every layer of a model keeps for one sequence.
pub struct SequenceKv {
    layers: Vec<LayerKv>,
}

impl SequenceKv {
    /// Positions the caches hold, as the model counts the ones its layers hold.
    /// `None` when no layer keeps a cache.
    pub fn len(&self) -> Option<usize> {
        let l = self.layers.first()?;
        let host = l.cpu_q8.as_ref().map_or(0, |c| c.len());
        Some(l.kv.position().max(host))
    }

    /// True when the caches hold no position.
    pub fn is_empty(&self) -> bool {
        self.len().unwrap_or(0) == 0
    }
}

impl GenericTransformerLayer {
    /// Why this layer keeps state for its sequence outside the caches an exchange moves.
    fn sequences_unsupported_reason(&self) -> Option<&'static str> {
        if !self.attends() {
            return Some("a layer keeps a token mixer state");
        }
        if self.context.is_some() {
            return Some("a layer's cache is cut over cards");
        }
        if self.kv_tier.is_some() {
            return Some("a layer's cache has a host tier");
        }
        if self.sparse.is_some() {
            return Some("a layer keeps an indexer cache");
        }
        #[cfg(feature = "gpu")]
        if self.quant_kv.is_some() {
            return Some("a layer keeps a quantised cache on a card");
        }
        self.tp_shards
            .iter()
            .find_map(|s| s.sequences_unsupported_reason())
    }

    /// The caches of a sequence that has not started, shaped as this layer's.
    fn empty_kv(&self) -> LayerKv {
        LayerKv {
            kv: self.kv_cache.empty_like(),
            cpu_q8: None,
            cpu_f16: None,
            shards: self.tp_shards.iter().map(|s| s.empty_kv()).collect(),
        }
    }

    /// Exchanges the caches this layer and its shares hold with `held`.
    fn exchange_kv(&mut self, held: &mut LayerKv) {
        std::mem::swap(&mut self.kv_cache, &mut held.kv);
        std::mem::swap(&mut self.cpu_q8_kv, &mut held.cpu_q8);
        std::mem::swap(&mut self.cpu_f16_kv, &mut held.cpu_f16);
        for (shard, h) in self.tp_shards.iter_mut().zip(held.shards.iter_mut()) {
            shard.exchange_kv(h);
        }
    }

    /// The bytes of the cache buffers this layer and its shares hold, by device.
    fn cache_bytes(&self, out: &mut Vec<(Device, u64)>) {
        if let (Some(k), Some(v)) = (self.kv_cache.k_buffer(), self.kv_cache.v_buffer()) {
            let bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
            out.push((k.device().clone(), bytes(&k) + bytes(&v)));
        }
        for s in &self.tp_shards {
            s.cache_bytes(out);
        }
    }
}

impl GenericHeteroTransformer {
    /// Why this model cannot hold several sequences, or `None` when it can.
    /// A model holds several when every state its layers keep for a sequence is in the caches an
    /// exchange moves.
    pub fn sequences_unsupported_reason(&self) -> Option<&'static str> {
        if let Some(why) = self.segment_unsupported_reason() {
            return Some(why);
        }
        if self.cuts_wide() {
            return Some("its wide residual keeps a mixer state per layer");
        }
        self.layers
            .iter()
            .find_map(|l| l.sequences_unsupported_reason())
    }

    /// The caches of a sequence that has not started.
    /// Refused for a model that cannot hold several sequences.
    pub fn empty_sequence_kv(&self) -> Result<SequenceKv> {
        if let Some(why) = self.sequences_unsupported_reason() {
            crate::tensor::bail!("this model holds 1 sequence: {why}");
        }
        Ok(SequenceKv {
            layers: self.layers.iter().map(|l| l.empty_kv()).collect(),
        })
    }

    /// Exchanges the caches the layers hold with the ones `seq` holds.
    /// The layers then run over `seq`'s caches, and `seq` keeps the ones they held.
    ///
    /// A recorded decode step reads the caches it was recorded over: it is dropped.
    pub fn exchange_sequence_kv(&mut self, seq: &mut SequenceKv) -> Result<()> {
        if seq.layers.len() != self.layers.len() {
            crate::tensor::bail!(
                "a sequence keeps caches for {} layers, the model holds {}",
                seq.layers.len(),
                self.layers.len()
            );
        }
        if self.spec_window.is_some() {
            crate::tensor::bail!("a verify is recorded over the caches the model holds");
        }
        for (layer, held) in self.layers.iter_mut().zip(seq.layers.iter_mut()) {
            layer.exchange_kv(held);
        }
        self.invalidate_graph_state();
        Ok(())
    }

    /// Whether this node has the room for one more sequence: as much memory free on each
    /// device as the caches the model holds now take there.
    /// A model whose caches hold no buffer yet has nothing to compare with, and has the room.
    pub fn room_for_a_sequence(&self) -> std::result::Result<(), String> {
        let mut held = Vec::new();
        for l in &self.layers {
            l.cache_bytes(&mut held);
        }
        let mut host = 0u64;
        let mut cards: Vec<(Device, u64)> = Vec::new();
        for (dev, bytes) in held {
            if dev.is_cpu() {
                host += bytes;
                continue;
            }
            match cards.iter_mut().find(|(d, _)| d.same_device(&dev)) {
                Some((_, b)) => *b += bytes,
                None => cards.push((dev, bytes)),
            }
        }
        if host > 0 {
            let free = crate::inference::place::layer_executor::available_host_ram_bytes();
            if free < host {
                return Err(format!(
                    "a sequence takes {host} bytes of host memory, {free} are free"
                ));
            }
        }
        for (dev, need) in cards {
            if let Some(free) = crate::inference::place::room::free_now(&dev) {
                if free < need {
                    return Err(format!(
                        "a sequence takes {need} bytes of {dev:?}, {free} are free"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Why a sequence cannot run on a model now.
pub enum Refusal {
    /// The model has no room for one more sequence, for this reason.
    Wait(String),
    Failed(crate::tensor::Error),
}

/// The sequences a model runs by turns: the one whose caches its layers hold, and the caches of
/// the others.
#[derive(Default)]
pub struct Sequences {
    /// The sequence whose caches the layers hold, `None` when they hold none.
    resident: Option<u32>,
    /// The caches of the other sequences open on the model.
    parked: HashMap<u32, SequenceKv>,
}

impl Sequences {
    /// Whether the sequence `seq` holds caches on the model.
    pub fn holds(&self, seq: u32) -> bool {
        self.resident == Some(seq) || self.parked.contains_key(&seq)
    }

    /// The caches of `seq` when they wait beside the model.
    pub fn parked(&self, seq: u32) -> Option<&SequenceKv> {
        self.parked.get(&seq)
    }

    /// The sequences open on the model.
    pub fn open(&self) -> usize {
        self.parked.len() + usize::from(self.resident.is_some())
    }

    /// Make the layers of `model` hold the caches of `seq`.
    /// A sequence not seen yet starts with empty caches.
    /// It waits when the model holds 1 sequence or has no room for another.
    pub fn select(
        &mut self,
        model: &mut GenericHeteroTransformer,
        seq: u32,
    ) -> std::result::Result<(), Refusal> {
        if self.resident == Some(seq) {
            return Ok(());
        }
        let mut held = match (self.parked.remove(&seq), self.resident) {
            (Some(held), _) => held,
            // The layers hold no sequence: their caches are empty.
            (None, None) => {
                self.resident = Some(seq);
                return Ok(());
            }
            (None, Some(_)) => {
                let empty = model
                    .empty_sequence_kv()
                    .map_err(|e| Refusal::Wait(e.to_string()))?;
                model.room_for_a_sequence().map_err(Refusal::Wait)?;
                empty
            }
        };
        if let Err(e) = model.exchange_sequence_kv(&mut held) {
            self.parked.insert(seq, held);
            return Err(Refusal::Failed(e));
        }
        if let Some(r) = self.resident {
            self.parked.insert(r, held);
        }
        self.resident = Some(seq);
        Ok(())
    }

    /// Drop the caches of `seq`.
    /// The layers that held them are cut back to no position.
    pub fn end(&mut self, model: &mut GenericHeteroTransformer, seq: u32) {
        if self.parked.remove(&seq).is_some() || self.resident != Some(seq) {
            return;
        }
        self.resident = None;
        model.trim_kv(0);
    }
}
