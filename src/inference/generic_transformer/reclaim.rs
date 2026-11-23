//! What a model keeps on its cards for later requests and can give back, card by card, for
//! another component: see `place::reclaim`.

use super::{GenericHeteroTransformer, LayerDevice};
use crate::inference::engine::model_backend::CardRoom;

impl GenericHeteroTransformer {
    /// The ordinals of the cards the model runs on.
    pub fn card_ordinals(&self) -> Vec<usize> {
        let layers = self.layer_devs.iter().filter_map(|d| match d {
            LayerDevice::Cuda(card) => Some(*card),
            LayerDevice::Cpu => None,
        });
        #[cfg(feature = "gpu")]
        let layers = layers.chain(
            self.cuda_devices
                .values()
                .filter_map(|d| d.as_cuda_device().ok().map(|c| c.0.ordinal())),
        );
        let mut cards: Vec<usize> = layers.collect();
        cards.sort_unstable();
        cards.dedup();
        cards
    }

    /// The card memory each card of the model takes as its quantised caches grow to `planned`
    /// positions, the context the load planned: what the plan counted and the cards do not
    /// hold yet.
    #[cfg(feature = "gpu")]
    pub fn kv_growth_by_card(&self, planned: usize) -> Vec<(usize, u64)> {
        let mut out: Vec<(usize, u64)> = Vec::new();
        for (layer, dev) in self.layers.iter().zip(&self.layer_devs) {
            let (LayerDevice::Cuda(card), Some(cache)) = (dev, layer.quant_kv.as_ref()) else {
                continue;
            };
            let bytes = cache.growth_bytes(planned);
            match out.iter_mut().find(|(c, _)| c == card) {
                Some(entry) => entry.1 += bytes,
                None => out.push((*card, bytes)),
            }
        }
        out
    }

    /// The card memory each card of the model takes as its quantised caches grow: none without a
    /// card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn kv_growth_by_card(&self, _planned: usize) -> Vec<(usize, u64)> {
        Vec::new()
    }

    /// The room of each card that keeps a quantised cache, for a prefill that reaches position
    /// `upto`: what the driver has free, what the caches there still grow by to hold `upto`
    /// positions and the answer's tokens, and the history a layer there reads back at `upto`.
    pub(crate) fn prompt_card_rooms(&self, upto: usize) -> Vec<CardRoom> {
        let read_back = self.prefill_history_bytes(upto);
        self.kv_growth_by_card(upto.saturating_add(self.answer_tokens))
            .into_iter()
            .map(|(card, growth)| CardRoom {
                free: crate::inference::place::vram_manager::free_on(card).unwrap_or(0),
                growth,
                read_back,
            })
            .collect()
    }

    /// Grows every quantised cache to hold `upto` positions and the answer's tokens, before a
    /// prefill reads them.
    /// A card that runs out of memory ends it with a KV cache growth error.
    /// Any other refusal leaves the cache to grow as rows arrive.
    #[cfg(feature = "gpu")]
    pub fn reserve_quant_caches(&mut self, upto: usize) -> crate::tensor::Result<()> {
        let total = upto.saturating_add(self.answer_tokens);
        for layer in &mut self.layers {
            let Some(cache) = layer.quant_kv.as_mut() else {
                continue;
            };
            if let Err(e) = cache.reserve(total) {
                if crate::inference::place::ladder::is_out_of_memory(&e) {
                    return Err(crate::tensor::Error::msg(e.to_string()));
                }
                tracing::debug!("quantised cache not grown ahead of the prefill: {e}");
            }
        }
        Ok(())
    }

    /// Grows every quantised cache ahead of a prefill: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn reserve_quant_caches(&mut self, _upto: usize) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Gives back the extra expert slots of the layers on card `card`, the coldest first, until
    /// `bytes` of them are freed or none is left. True when a layer gave its slots back.
    /// The next request's prefill decides again what they hold.
    #[cfg(feature = "gpu")]
    pub fn lend_extra_slots_on(&self, card: usize, bytes: u64) -> bool {
        let mut held: Vec<_> = self
            .layers
            .iter()
            .zip(&self.layer_devs)
            .filter(|(_, d)| **d == LayerDevice::Cuda(card))
            .filter_map(|(l, _)| l.moe.as_ref().and_then(|m| m.tier.as_ref()))
            .filter(|t| t.has_extra())
            .map(|t| (t.extra_heat(), t))
            .collect();
        held.sort_by(|a, b| a.0.total_cmp(&b.0));
        let before = crate::inference::place::reclaim::free_on_card(card);
        let mut lent = false;
        for (_, tier) in held {
            if lent
                && crate::inference::place::reclaim::free_on_card(card).saturating_sub(before)
                    >= bytes
            {
                break;
            }
            lent |= tier.lend_extra();
        }
        if lent {
            self.hand_back_pools();
        }
        lent
    }

    /// Without a card no layer keeps expert slots on one.
    #[cfg(not(feature = "gpu"))]
    pub fn lend_extra_slots_on(&self, _card: usize, _bytes: u64) -> bool {
        false
    }

    /// Lends the extra expert slots of each of the model's cards that has less than `need` bytes
    /// free, the coldest first, until the card has `need` or none is left. True when a layer
    /// lent its slots.
    /// The slots come back as the prefill ends.
    pub fn lend_extra_slots_for(&self, need: u64) -> bool {
        let mut lent = false;
        for card in self.card_ordinals() {
            let free = crate::inference::place::reclaim::free_on_card(card);
            if free >= need || !self.lend_extra_slots_on(card, need - free) {
                continue;
            }
            lent = true;
            tracing::info!(
                "expert tier on card {card}: extra slots lent to a prefill, {} MB free of the {} \
                 MB it needs, {} MB now",
                free >> 20,
                need >> 20,
                crate::inference::place::reclaim::free_on_card(card) >> 20
            );
        }
        lent
    }
}
