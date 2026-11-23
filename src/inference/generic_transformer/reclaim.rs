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

    /// The card memory each card of the model takes as its caches grow to hold `total`
    /// positions: the quantised caches, and the F-dtype caches of the attention layers that keep
    /// their history there.
    /// A growth copies the old buffers into new ones: a card also holds, once, the most one of
    /// its caches holds more while it grows.
    #[cfg(feature = "gpu")]
    pub fn history_growth_by_card(&self, total: usize) -> Vec<(usize, u64)> {
        let mut out = self.kv_growth_by_card(total);
        let mut transient: Vec<(usize, u64)> = Vec::new();
        for (layer, dev) in self.layers.iter().zip(&self.layer_devs) {
            let LayerDevice::Cuda(card) = *dev else {
                continue;
            };
            let keeps_history = matches!(layer.mixer, super::mixer::Mixer::Attention)
                && (layer.quant_kv.is_none() || layer.populate_dual_kv)
                && layer.context.is_none()
                && layer.kv_tier.is_none();
            if !keeps_history {
                continue;
            }
            let dtype = match layer.kv_f16 {
                true => crate::tensor::DType::F16,
                false => crate::tensor::DType::F32,
            };
            let per_position =
                (2 * layer.n_kv_head * layer.head_dim * dtype.size_in_bytes()) as u64;
            let (held, peak) = layer.kv_cache.growth_bytes(total, per_position);
            match out.iter_mut().find(|(c, _)| *c == card) {
                Some(entry) => entry.1 += held,
                None => out.push((card, held)),
            }
            let extra = peak.saturating_sub(held);
            match transient.iter_mut().find(|(c, _)| *c == card) {
                Some(entry) => entry.1 = entry.1.max(extra),
                None => transient.push((card, extra)),
            }
        }
        for (card, extra) in transient {
            if let Some(entry) = out.iter_mut().find(|(c, _)| *c == card) {
                entry.1 += extra;
            }
        }
        out
    }

    /// The card memory each card of the model takes as its caches grow: none without a card
    /// runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn history_growth_by_card(&self, _total: usize) -> Vec<(usize, u64)> {
        Vec::new()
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
    /// A card short for a growth first gives back the copies of host experts its expert tier
    /// holds, the coldest first (see [`Self::give_expert_copies_on`]).
    /// A card whose copies cover less than the growth lacks ends it with a KV cache growth error.
    /// Any other refusal leaves the cache to grow as rows arrive.
    #[cfg(feature = "gpu")]
    pub fn reserve_quant_caches(&mut self, upto: usize) -> crate::tensor::Result<()> {
        let total = upto.saturating_add(self.answer_tokens);
        for i in 0..self.layers.len() {
            if self.layers[i].quant_kv.is_none() {
                continue;
            }
            let mut gave = false;
            let grown = crate::inference::place::recover::grow_with_room(
                self,
                |m| {
                    m.layers[i]
                        .quant_kv
                        .as_mut()
                        .map_or(Ok(()), |c| c.reserve(total))
                },
                |card| crate::inference::place::vram_manager::card_shortfall(card).unwrap_or(0),
                |m, card, lack| {
                    let given = m.give_expert_copies_on(card, lack);
                    gave |= given;
                    given
                },
            );
            // A growth the copies answered leaves no shortage for a re-plan to read.
            if gave && grown.is_ok() {
                crate::inference::place::vram_manager::forget_oom_notes();
            }
            if let Err(e) = grown {
                if crate::inference::place::ladder::is_out_of_memory(&e) {
                    return Err(crate::tensor::Error::msg(e.to_string()));
                }
                tracing::debug!("quantised cache not grown ahead of the prefill: {e}");
            }
        }
        Ok(())
    }

    /// Gives back copies of host experts the expert tier holds on card `card` until they cover
    /// `bytes`: the extra slots of the layers there, the coldest first, then the rooms of a wide
    /// batch made there.
    /// Gives back nothing when all of them hold less than `bytes`.
    /// True when copies were given back.
    ///
    /// A prefill without the rooms reads each chunk's missing experts through the transit room.
    /// The extra slots come back as the prefill ends, within the room the card has then.
    #[cfg(feature = "gpu")]
    pub fn give_expert_copies_on(&mut self, card: usize, bytes: u64) -> bool {
        let tiers: Vec<_> = self
            .layers
            .iter()
            .zip(&self.layer_devs)
            .filter(|(_, d)| **d == LayerDevice::Cuda(card))
            .filter_map(|(l, _)| l.moe.as_ref().and_then(|m| m.tier.clone()))
            .collect();
        let mut slots: Vec<_> = tiers
            .iter()
            .filter(|t| t.extra_bytes() > 0)
            .map(|t| (t.extra_heat(), t.extra_bytes(), t))
            .collect();
        slots.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rooms: Vec<_> = Vec::new();
        for s in tiers.iter().filter_map(|t| t.stager()) {
            if s.full_bytes_held() > 0 && !rooms.iter().any(|r| std::sync::Arc::ptr_eq(r, &s)) {
                rooms.push(s);
            }
        }
        let held: Vec<u64> = slots
            .iter()
            .map(|s| s.1)
            .chain(rooms.iter().map(|r| r.full_bytes_held()))
            .collect();
        let Some(n) = crate::inference::place::recover::copies_covering(&held, bytes) else {
            tracing::info!(
                "expert tier on card {card}: its copies of host experts hold {} MB, less than the \
                 {} MB a cache growth lacks",
                held.iter().sum::<u64>() >> 20,
                bytes >> 20
            );
            return false;
        };
        let lent = n.min(slots.len());
        for (_, _, tier) in &slots[..lent] {
            tier.lend_extra();
        }
        let dropped = n - lent;
        // Every layer that reads a room lets go of its view before the room is freed.
        for room in &rooms[..dropped] {
            for tier in self
                .layers
                .iter()
                .filter_map(|l| l.moe.as_ref().and_then(|m| m.tier.as_ref()))
                .filter(|t| t.stager().is_some_and(|s| std::sync::Arc::ptr_eq(&s, room)))
            {
                tier.detach_full();
            }
            room.drop_full();
        }
        self.hand_back_pools();
        crate::inference::place::vram_manager::residency_changed();
        tracing::info!(
            "expert tier on card {card}: {lent} layers gave back their extra slots and {dropped} \
             rooms of a wide batch went, {} MB for the {} MB a cache growth lacks",
            held[..n].iter().sum::<u64>() >> 20,
            bytes >> 20
        );
        true
    }

    /// Grows every quantised cache ahead of a prefill: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn reserve_quant_caches(&mut self, _upto: usize) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Card bytes the extra expert slots of the layers on card `card` hold now: what they can
    /// lend.
    #[cfg(feature = "gpu")]
    pub fn extra_slot_bytes_on(&self, card: usize) -> u64 {
        self.layers
            .iter()
            .zip(&self.layer_devs)
            .filter(|(_, d)| **d == LayerDevice::Cuda(card))
            .filter_map(|(l, _)| l.moe.as_ref().and_then(|m| m.tier.as_ref()))
            .map(|t| t.extra_bytes())
            .sum()
    }

    /// Without a card no layer keeps expert slots on one.
    #[cfg(not(feature = "gpu"))]
    pub fn extra_slot_bytes_on(&self, _card: usize) -> u64 {
        0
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
