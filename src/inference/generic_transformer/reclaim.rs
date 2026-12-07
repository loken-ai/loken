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
            if !keeps_history(layer) {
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

    /// Grows every cache on a card to hold `upto` positions and the answer's tokens, before a
    /// prefill reads them: the quantised caches, and the caches of the attention layers that keep
    /// their history there (see [`Self::grow_layer_with_room`]).
    /// A history cache grows to exactly the positions it needs, not by doubling.
    /// The rest of the card stays free for the prefill's work.
    /// A card short for a growth makes room from what it keeps only for later requests, this
    /// model's extra expert slots among them, and the cache grows again.
    /// A growth that still lacks room ends with its KV cache growth error.
    /// Any other refusal leaves the cache to grow as rows arrive.
    #[cfg(feature = "gpu")]
    pub fn reserve_prompt_caches(&mut self, upto: usize) -> crate::tensor::Result<()> {
        self.context_need = self
            .context_need
            .max(upto.saturating_add(self.answer_tokens));
        let pos = self.kv_len().unwrap_or(0).min(upto);
        let rows = upto - pos;
        for i in 0..self.layers.len() {
            if self.layer_cache_grows(i, pos, rows.saturating_add(self.answer_tokens)) {
                self.grow_layer_sized(i, pos, rows, GrowthSize::Exact)?;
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
        // What the card holds from here to the next return is not a decode's to measure.
        for stager in tiers.iter().filter_map(|t| t.stager()) {
            stager.note_lend();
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

    /// Grows the caches of the layers on the cards to hold the `rows` rows a step writes from
    /// position `pos`, before the step runs (see [`Self::grow_layer_with_room`]).
    #[cfg(feature = "gpu")]
    pub fn grow_caches_with_room(&mut self, pos: usize, rows: usize) -> crate::tensor::Result<()> {
        self.context_need = self
            .context_need
            .max(pos.saturating_add(rows).saturating_add(self.answer_tokens));
        for i in 0..self.layers.len() {
            if self.layer_cache_grows(i, pos, rows) {
                self.grow_layer_with_room(i, pos, rows)?;
            }
        }
        Ok(())
    }

    /// Grows the caches of the layers on the cards to hold the tokens the running request's
    /// answer is expected to write after position `pos`, from the room the card has and the
    /// memory the pools and the expert tier's copies give back.
    /// They grow to those positions exactly: room past the answer serves no request.
    /// A cache that cannot take them stays as it is: the steps grow it as they write.
    #[cfg(feature = "gpu")]
    pub fn grow_caches_ahead(&mut self, pos: usize) {
        let ahead = self.answer_tokens;
        if ahead == 0 || self.capturing() || pos.saturating_add(ahead) >= self.ahead_refused {
            return;
        }
        let mut short = false;
        for i in 0..self.layers.len() {
            if self.layer_cache_grows(i, pos, ahead) {
                short |= self
                    .grow_layer_within(i, pos, ahead, GrowthRoom::Kept, GrowthSize::Exact)
                    .is_err_and(|e| crate::inference::place::ladder::is_out_of_memory(&e));
            }
        }
        if short {
            self.ahead_refused = pos.saturating_add(ahead);
        }
        // No row needed the room yet: the shortage is no card's.
        if short {
            crate::inference::place::vram_manager::forget_oom_notes();
        }
    }

    /// Grows the caches of layer `i` to hold the `rows` rows a step writes from position `pos`.
    ///
    /// The caches first grow to hold the tokens the running request's answer is expected to
    /// write after the step too, from the room the card has and the memory the pools and the
    /// expert tier's copies give back.
    /// A cache then grows once for those tokens, not at every step.
    ///
    /// A cache that cannot take them grows to the sizes the step's own writes grow it to.
    /// A card short for that growth makes room from what is kept there only for later requests
    /// (see [`Self::room_for_growth`]), and the cache grows again.
    /// A growth that still lacks room ends with its KV cache growth error.
    /// Any other refusal leaves the cache to grow as the step writes its rows.
    #[cfg(feature = "gpu")]
    pub(super) fn grow_layer_with_room(
        &mut self,
        i: usize,
        pos: usize,
        rows: usize,
    ) -> crate::tensor::Result<()> {
        self.grow_layer_sized(i, pos, rows, GrowthSize::Doubling)
    }

    /// Grows the caches of layer `i` as [`Self::grow_layer_with_room`] does, a history cache
    /// growing as `size` names.
    #[cfg(feature = "gpu")]
    fn grow_layer_sized(
        &mut self,
        i: usize,
        pos: usize,
        rows: usize,
        size: GrowthSize,
    ) -> crate::tensor::Result<()> {
        if self.capturing() {
            return Ok(());
        }
        let ahead = rows.saturating_add(self.answer_tokens);
        // A growth ahead is not asked again past what the card refused in this request.
        // Below that, it asks for the most of the answer's room the card holds now, halving it,
        // so the steps that write past it grow the caches once for many steps.
        let mut want = ahead.min(self.ahead_refused.saturating_sub(pos.saturating_add(1)));
        if self.ahead_refused != usize::MAX {
            if let LayerDevice::Cuda(card) = self.layer_devs[i] {
                let (reserved, used) = crate::tensor::cuda::pool_use(card);
                let room = crate::inference::place::vram_manager::free_on(card)
                    .unwrap_or(0)
                    .saturating_add(reserved.saturating_sub(used));
                // Every cache of the card grows past the step in turn: the room holds them all.
                let grows = |want: usize| {
                    self.history_growth_by_card(pos.saturating_add(want))
                        .iter()
                        .find(|g| g.0 == card)
                        .map_or(0, |g| g.1)
                };
                while want > rows && grows(want) > room {
                    want /= 2;
                }
            }
        }
        // The growth ahead takes the answer's positions exactly.
        let short_ahead = match want > rows {
            true => match self.grow_layer_within(i, pos, want, GrowthRoom::Kept, GrowthSize::Exact)
            {
                Ok(()) => return Ok(()),
                Err(e) => {
                    let short = crate::inference::place::ladder::is_out_of_memory(&e);
                    if short {
                        self.ahead_refused = pos.saturating_add(want);
                    }
                    short
                }
            },
            false => false,
        };
        match self.grow_layer_within(i, pos, rows, GrowthRoom::All, size) {
            Err(e) if crate::inference::place::ladder::is_out_of_memory(&e) => Err(e),
            Err(e) => {
                tracing::debug!("cache of layer {i} not grown ahead of the step: {e}");
                Ok(())
            }
            Ok(()) => {
                // The step's rows fit: the shortage of the larger growth is no card's.
                if short_ahead {
                    crate::inference::place::vram_manager::forget_oom_notes();
                }
                Ok(())
            }
        }
    }

    /// Whether a recording is in progress on a card of the model: it takes no new buffer.
    #[cfg(feature = "gpu")]
    fn capturing(&self) -> bool {
        self.cuda_devices
            .values()
            .any(crate::tensor::cuda_ext::capture_active)
    }

    /// Grows the caches of layer `i` to hold `rows` rows from position `pos`, the card making
    /// the room `room` names when it is short (see [`Self::room_for_growth`]).
    /// A history cache grows as `size` names.
    #[cfg(feature = "gpu")]
    fn grow_layer_within(
        &mut self,
        i: usize,
        pos: usize,
        rows: usize,
        room: GrowthRoom,
        size: GrowthSize,
    ) -> crate::tensor::Result<()> {
        let total = pos.saturating_add(rows);
        let mut gave = false;
        let mut pools_given = false;
        // A growth the driver's free memory does not hold, and the pools' free blocks would,
        // fails its allocation: the blocks go back to the card before the growth, not after a
        // failure.
        //
        // A growth the driver's free memory still does not hold then takes its room before it
        // allocates, as `room` names.
        // A pool may keep blocks it cannot give back, so the free memory is read again.
        // A card that still lacks the room ends the growth with its KV cache growth error, and
        // nothing is allocated.
        let free_on = crate::inference::place::vram_manager::free_on;
        let mut size = size;
        let card = match self.layer_devs[i] {
            LayerDevice::Cuda(card) => Some(card),
            _ => None,
        };
        if let Some((card, free)) = card.and_then(|c| Some((c, free_on(c)?))) {
            // A doubling the card cannot hold falls back to the rows asked for.
            let (_, least) = self.layer_growth_bytes(i, total, GrowthSize::Exact);
            let (_, need) = self.layer_growth_bytes(i, total, size);
            tracing::debug!(
                "a cache of layer {i} on card {card} grows to {total} positions: {} MB at most \
                 beside the old buffers, {} MB grown to the positions alone, {} MB free",
                need >> 20,
                least >> 20,
                free >> 20
            );
            let (reserved, used) = crate::tensor::cuda::pool_use(card);
            let pooled = free.saturating_add(reserved.saturating_sub(used));
            if need > free && need <= pooled {
                self.hand_back_pools();
                pools_given = true;
            }
            let free = free_on(card).unwrap_or(0);
            if need > free {
                gave = self.room_for_growth(card, need - free, !pools_given, room);
                pools_given = true;
                let free = free_on(card).unwrap_or(0);
                if least > free {
                    let short = "[oom] the card's free memory does not hold the growth";
                    return Err(crate::tensor::Error::msg(
                        crate::inference::place::recover::cache_growth_failed(card, least, &short),
                    ));
                }
                // A doubling the room does not hold grows to the rows asked for at once.
                if need > free {
                    size = GrowthSize::Exact;
                }
            }
        }
        let grown = crate::inference::place::recover::grow_with_room(
            self,
            |m| {
                let layer = &mut m.layers[i];
                if let Some(cache) = layer.quant_kv.as_mut() {
                    cache
                        .reserve(total)
                        .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
                }
                if keeps_history(layer) {
                    match size {
                        GrowthSize::Doubling => layer.kv_cache.grow_for(pos, rows)?,
                        GrowthSize::Exact => layer.kv_cache.grow_exact_for(pos, rows)?,
                    }
                }
                Ok::<(), crate::tensor::Error>(())
            },
            |card| crate::inference::place::vram_manager::card_shortfall(card).unwrap_or(0),
            |m, card, lack| {
                let given = m.room_for_growth(card, lack, !pools_given, room);
                pools_given = true;
                gave |= given;
                given
            },
        );
        // A growth the room answered leaves no shortage for a re-plan to read.
        if gave && grown.is_ok() {
            crate::inference::place::vram_manager::forget_oom_notes();
        }
        grown
    }

    /// Card bytes the caches of layer `i` take more while they grow to hold `total` positions,
    /// a history cache growing as `size` names, as `(held, peak)`: what they hold more once
    /// grown, and the most they hold more at once, the new buffers beside the old ones.
    #[cfg(feature = "gpu")]
    fn layer_growth_bytes(&self, i: usize, total: usize, size: GrowthSize) -> (u64, u64) {
        let layer = &self.layers[i];
        let quant = layer.quant_kv.as_ref().map_or(0, |c| c.growth_bytes(total));
        let (held, peak) = match keeps_history(layer) {
            true => {
                let dtype = match layer.kv_f16 {
                    true => crate::tensor::DType::F16,
                    false => crate::tensor::DType::F32,
                };
                let per_position =
                    (2 * layer.n_kv_head * layer.head_dim * dtype.size_in_bytes()) as u64;
                let exact = matches!(size, GrowthSize::Exact);
                let (held, peak) = match exact {
                    false => layer.kv_cache.growth_bytes(total, per_position),
                    true => layer.kv_cache.exact_growth_bytes(total, per_position),
                };
                // The card's pool reserves each buffer the growth makes in whole units.
                let unit = match self.layer_devs[i] {
                    LayerDevice::Cuda(card) => self.pool_unit(card),
                    LayerDevice::Cpu => 0,
                };
                (
                    held,
                    peak + layer.kv_cache.growth_rounding(total, exact, unit),
                )
            }
            false => (0, 0),
        };
        (quant + held, quant + peak)
    }

    /// Whether a cache of layer `i`, on a card, grows as a step writes `rows` rows from
    /// position `pos`.
    #[cfg(feature = "gpu")]
    pub(super) fn layer_cache_grows(&self, i: usize, pos: usize, rows: usize) -> bool {
        if !matches!(self.layer_devs[i], LayerDevice::Cuda(_)) {
            return false;
        }
        let layer = &self.layers[i];
        let quant = layer
            .quant_kv
            .as_ref()
            .is_some_and(|c| c.growth_bytes(pos.saturating_add(rows)) > 0);
        quant || keeps_history(layer) && layer.kv_cache.growth_for(pos, rows).is_some()
    }

    /// Makes room on card `card` for a cache growth that lacked `lack` bytes there, from what
    /// is kept on the card only for later requests, in this order:
    /// - the free blocks the memory pools hold, when `pools` is set;
    /// - the copies of host experts this model's expert tier holds there, the coldest first;
    /// - what the other models on the card keep, the cheapest kind first;
    /// - the conversation states this model keeps on its cards, which go to host memory or are
    ///   dropped.
    ///
    /// [`GrowthRoom::Free`] stops after the pools.
    /// [`GrowthRoom::Kept`] stops after the copies.
    /// True when the copies cover `lack`, or when what was given back leaves the card `lack`
    /// bytes more free.
    #[cfg(feature = "gpu")]
    fn room_for_growth(&mut self, card: usize, lack: u64, pools: bool, room: GrowthRoom) -> bool {
        use crate::inference::place::reclaim;
        let free = || reclaim::free_on_card(card);
        if pools {
            let before = free();
            self.hand_back_pools();
            if free() >= before.saturating_add(lack.max(1)) {
                return true;
            }
        }
        if room == GrowthRoom::Free {
            return false;
        }
        if self.give_expert_copies_on(card, lack) {
            return true;
        }
        if room == GrowthRoom::Kept {
            return false;
        }
        let need = free().saturating_add(lack.max(1));
        // This model holds its state while the step runs: its own entry gives nothing.
        let mut given = reclaim::make_room(card, need, "", free);
        if given && free() >= need {
            return true;
        }
        let kept = self.kv_snapshot_bytes();
        if kept > 0 {
            self.drop_kv_snapshots_for(need.saturating_sub(free()));
            crate::inference::place::vram_manager::residency_changed();
            given |= self.kv_snapshot_bytes() < kept;
            if given && free() >= need {
                return true;
            }
        }
        // The copies cover what the rest left short.
        self.give_expert_copies_on(card, need.saturating_sub(free()))
    }

    /// The positions the last request asked the caches to hold: its prompt and its answer.
    /// 0 before any request.
    pub fn context_need(&self) -> usize {
        self.context_need
    }

    /// Starts the context a request asks the caches to hold: its prompt of `prompt` positions
    /// and its answer.
    /// The spans of its prompt and the steps of its answer only raise it.
    pub fn begin_context_need(&mut self, prompt: usize) {
        self.context_need = prompt.saturating_add(self.answer_tokens);
    }

    /// Grows every cache on a card to hold `total` positions, the context a conversation needs,
    /// before any of its rows are written.
    /// A history cache grows to exactly `total`.
    /// The caches take the card's free memory alone: the extra expert slots, the states and the
    /// other models' room stay, and with them the room a prefill and a decode work in.
    /// A growth the free memory does not hold ends with its KV cache growth error.
    #[cfg(feature = "gpu")]
    pub fn hold_context(&mut self, total: usize) -> crate::tensor::Result<()> {
        self.context_need = self.context_need.max(total);
        let pos = self.kv_len().unwrap_or(0).min(total);
        let rows = total - pos;
        for i in 0..self.layers.len() {
            if self.layer_cache_grows(i, pos, rows) {
                self.grow_layer_within(i, pos, rows, GrowthRoom::Free, GrowthSize::Exact)?;
            }
        }
        Ok(())
    }

    /// What the caches of each card take once they hold `total` positions, as `(card, bytes,
    /// largest)`: the quantised caches and the caches of the attention layers that keep their
    /// history there, and the most one of them takes.
    /// A windowed cache keeps its own size and is not counted.
    #[cfg(feature = "gpu")]
    pub fn cache_bytes_by_card(&self, total: usize) -> Vec<(usize, u64, u64)> {
        let mut out: Vec<(usize, u64, u64)> = Vec::new();
        for (layer, dev) in self.layers.iter().zip(&self.layer_devs) {
            let LayerDevice::Cuda(card) = *dev else {
                continue;
            };
            let mut bytes = layer
                .quant_kv
                .as_ref()
                .map_or(0, |q| q.raw_bytes(total) as u64);
            if keeps_history(layer) && !layer.kv_cache.is_windowed() {
                let dtype = match layer.kv_f16 {
                    true => crate::tensor::DType::F16,
                    false => crate::tensor::DType::F32,
                };
                let per_position =
                    (2 * layer.n_kv_head * layer.head_dim * dtype.size_in_bytes()) as u64;
                bytes += per_position * total as u64;
            }
            if bytes == 0 {
                continue;
            }
            match out.iter_mut().find(|(c, _, _)| *c == card) {
                Some(entry) => {
                    entry.1 += bytes;
                    entry.2 = entry.2.max(bytes);
                }
                None => out.push((card, bytes, bytes)),
            }
        }
        out
    }

    /// Gives back the room the caches on the cards hold past what the request about to be read
    /// uses, when that lets each card hold `need` bytes, the work of the chunk the prefill wants.
    /// The request uses `total` positions, its prompt and its answer, and the answer's tokens
    /// again ahead of each step of the answer.
    /// Each cache's buffers are made anew, the rows the sequence and the kept conversation states
    /// hold in them copied in.
    ///
    /// A request that uses what the caches hold, or more, leaves them and the states alone.
    /// The caches first keep the rows of the states beside the request.
    /// When that does not let the cards hold `need`, the states go to host memory and the caches
    /// give back their rows too, when that does.
    /// A state the host does not take is dropped then, as the last resort.
    /// A state whose first rows a read set aside before writing any row holds its rows whole in
    /// the cache: it goes to host memory from there first.
    /// A state whose rows past those it set aside sit in the buffers, under rows a read wrote,
    /// keeps the buffers where they are: the caches then give back nothing.
    /// A buffer made anew moves: the graphs and the step buffers recorded against the old ones
    /// are made again.
    /// Returns the card bytes given back.
    #[cfg(feature = "gpu")]
    pub fn fit_caches_to(&mut self, total: usize, need: u64) -> u64 {
        let len = self.kv_len().unwrap_or(0);
        let uses = total
            .saturating_add(self.answer_tokens)
            .max(len.saturating_add(1));
        if self.largest_card_cache() <= uses || self.capturing() {
            tracing::info!(
                "the caches keep their size: they hold {} positions for the {uses} the request \
                 uses, capturing {}",
                self.largest_card_cache(),
                self.capturing()
            );
            return 0;
        }
        let (mut keep, mut pinned) = self.rows_kept_in_caches(len);
        // A state whose rows the read has not written over yet holds them whole in the cache:
        // it goes to host memory from there.
        if pinned && self.carry_untouched_asides(len) > 0 {
            (keep, pinned) = self.rows_kept_in_caches(len);
        }
        if pinned {
            tracing::info!(
                "the caches keep their size: a conversation state needs its rows past those it set \
                 aside where they are"
            );
            return 0;
        }
        let beside = uses.max(keep.saturating_add(1));
        let freed = if self.shrink_holds(beside, need) {
            self.shrink_caches(beside, keep)
        } else if keep > len && self.shrink_holds(uses, need) {
            self.carry_resident_states();
            let (mut keep, _) = self.rows_kept_in_caches(len);
            // A read in the cards' room costs less than a state its client may not come back to.
            if keep > len && !self.shrink_holds(uses.max(keep.saturating_add(1)), need) {
                self.drop_states_in_caches(len);
                keep = self.rows_kept_in_caches(len).0;
            }
            self.shrink_caches(uses.max(keep.saturating_add(1)), keep)
        } else {
            tracing::info!(
                "the caches keep their size: {} positions, {keep} kept, would not leave the {} MB \
                 the request needs",
                beside,
                need >> 20
            );
            0
        };
        if freed > 0 {
            self.invalidate_graph_state();
            self.hand_back_pools();
            crate::inference::place::vram_manager::residency_changed();
            tracing::info!(
                "the caches gave back {} MB they held past the {uses} positions the request uses",
                freed >> 20
            );
        }
        freed
    }

    /// Whether every card of the caches holds `need` bytes once its caches hold `cap`
    /// positions, what it has free and what its caches give back, and a card gains room.
    #[cfg(feature = "gpu")]
    fn shrink_holds(&self, cap: usize, need: u64) -> bool {
        let mut gain: Vec<(usize, u64)> = Vec::new();
        for (l, dev) in self.layers.iter().zip(&self.layer_devs) {
            let LayerDevice::Cuda(card) = *dev else {
                continue;
            };
            let quant = l.quant_kv.as_ref().map_or(0, |q| {
                (q.raw_bytes(q.capacity()) as u64).saturating_sub(q.raw_bytes(cap) as u64)
            });
            let history = match keeps_history(l) && !l.kv_cache.is_windowed() {
                true => {
                    let dtype = match l.kv_f16 {
                        true => crate::tensor::DType::F16,
                        false => crate::tensor::DType::F32,
                    };
                    let per_position =
                        (2 * l.n_kv_head * l.head_dim * dtype.size_in_bytes()) as u64;
                    per_position * l.kv_cache.max_seq_len_padded().saturating_sub(cap) as u64
                }
                false => 0,
            };
            match gain.iter_mut().find(|(c, _)| *c == card) {
                Some(entry) => entry.1 += quant + history,
                None => gain.push((card, quant + history)),
            }
        }
        gain.iter().any(|&(_, bytes)| bytes > 0)
            && gain.iter().all(|&(card, bytes)| {
                crate::inference::place::vram_manager::free_on(card)
                    .unwrap_or(0)
                    .saturating_add(bytes)
                    >= need
            })
    }

    /// The most positions a cache on a card holds now.
    #[cfg(feature = "gpu")]
    fn largest_card_cache(&self) -> usize {
        self.layers
            .iter()
            .zip(&self.layer_devs)
            .filter(|(_, d)| matches!(d, LayerDevice::Cuda(_)))
            .map(|(l, _)| {
                let quant = l.quant_kv.as_ref().map_or(0, |q| q.capacity());
                let history = match keeps_history(l) && !l.kv_cache.is_windowed() {
                    true => l.kv_cache.max_seq_len_padded(),
                    false => 0,
                };
                quant.max(history)
            })
            .max()
            .unwrap_or(0)
    }

    /// Makes the buffers of every cache on a card hold `cap` positions when they hold more,
    /// keeping their first `keep` rows; returns the card bytes given back.
    /// A history cache whose card does not hold its new buffers beside the old ones keeps them.
    #[cfg(feature = "gpu")]
    fn shrink_caches(&mut self, cap: usize, keep: usize) -> u64 {
        let mut freed = 0u64;
        let units: std::collections::HashMap<usize, u64> = self
            .cuda_devices
            .keys()
            .map(|&card| (card, self.pool_unit(card)))
            .collect();
        for (layer, dev) in self.layers.iter_mut().zip(&self.layer_devs) {
            let LayerDevice::Cuda(card) = *dev else {
                continue;
            };
            if let Some(q) = layer.quant_kv.as_mut() {
                // What the cache still grows by to its ceiling rises by what it gave back.
                let before = q.growth_bytes(usize::MAX);
                match q.shrink_to(cap, keep) {
                    Ok(_) => freed += q.growth_bytes(usize::MAX).saturating_sub(before),
                    Err(e) => tracing::debug!("a quantised cache kept its buffers: {e}"),
                }
            }
            let made =
                layer
                    .kv_cache
                    .shrink_bytes(cap, keep, units.get(&card).copied().unwrap_or(0));
            if made > 0 && made > card_room(card) {
                tracing::debug!("a history cache on card {card} kept its buffers: no room beside");
                continue;
            }
            if keeps_history(layer) {
                let before = layer.kv_cache.max_seq_len_padded();
                match layer.kv_cache.shrink_to(cap, keep) {
                    Ok(true) => {
                        let dtype = match layer.kv_f16 {
                            true => crate::tensor::DType::F16,
                            false => crate::tensor::DType::F32,
                        };
                        let per_position =
                            (2 * layer.n_kv_head * layer.head_dim * dtype.size_in_bytes()) as u64;
                        freed += per_position * before.saturating_sub(cap) as u64;
                    }
                    Ok(false) => {}
                    Err(e) => tracing::debug!("a history cache kept its buffers: {e}"),
                }
            }
        }
        freed
    }

    /// The unit the pool of card `card` reserves in; 0 when it is not known.
    #[cfg(feature = "gpu")]
    fn pool_unit(&self, card: usize) -> u64 {
        self.cuda_devices
            .get(&card)
            .and_then(|d| d.as_cuda_device().ok())
            .and_then(|d| d.0.pool_chunk())
            .unwrap_or(0)
    }

    /// Gives back the room the caches hold past a request: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn fit_caches_to(&mut self, _total: usize, _need: u64) -> u64 {
        0
    }

    /// What the caches of each card take: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn cache_bytes_by_card(&self, _total: usize) -> Vec<(usize, u64, u64)> {
        Vec::new()
    }

    /// Holds a context on the cards: nothing to hold without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn hold_context(&mut self, total: usize) -> crate::tensor::Result<()> {
        self.context_need = self.context_need.max(total);
        Ok(())
    }

    /// Grows the caches ahead of a step: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn grow_caches_with_room(
        &mut self,
        _pos: usize,
        _rows: usize,
    ) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Grows the caches ahead of an answer: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn grow_caches_ahead(&mut self, _pos: usize) {}

    /// Grows every cache ahead of a prefill: none without a card runtime.
    #[cfg(not(feature = "gpu"))]
    pub fn reserve_prompt_caches(&mut self, upto: usize) -> crate::tensor::Result<()> {
        self.context_need = self
            .context_need
            .max(upto.saturating_add(self.answer_tokens));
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
            // A chunk sized before the slots were lent is sized again from the room they left.
            crate::inference::place::vram_manager::residency_changed();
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

/// Whether `layer` keeps its attention history in its own cache, which grows as rows arrive:
/// an attention layer without a quantised cache, or one that fills both, whose rows no context
/// shards or host tier hold.
#[cfg(feature = "gpu")]
fn keeps_history(layer: &super::GenericTransformerLayer) -> bool {
    matches!(layer.mixer, super::mixer::Mixer::Attention)
        && (layer.quant_kv.is_none() || layer.populate_dual_kv)
        && layer.context.is_none()
        && layer.kv_tier.is_none()
}

/// What a card short for a cache growth gives back.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrowthRoom {
    /// The free blocks of the pools alone: the card's free memory, its work room left whole.
    Free,
    /// The free blocks of the pools and the expert tier's copies: what the next return of the
    /// expert slots measures again.
    Kept,
    /// Everything kept on the card for later requests, the conversation states included.
    All,
}

/// How a history cache grows to hold the rows asked for.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrowthSize {
    /// By its own size, down to the rows asked for on a card that cannot hold that.
    Doubling,
    /// To the rows asked for.
    Exact,
}

/// What card `card` gives an allocation: the driver's free memory.
/// A pool's free blocks are not counted: they may be pieces of blocks still in use.
#[cfg(feature = "gpu")]
fn card_room(card: usize) -> u64 {
    crate::inference::place::vram_manager::free_on(card).unwrap_or(0)
}
