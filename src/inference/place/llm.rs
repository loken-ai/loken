//! Where a language model runs: the cards it is offered, the context its plan can hold, and
//! whether it runs tensor-parallel. The loader asks here and builds what it is told; it does
//! not read the cards itself.

use super::ladder::{on_one_card, Demand};

/// The owner the language models' expert tiers read the other owners' demands as.
/// A language model's placement reads the cards as its model id instead, see [`offer`].
pub(crate) const OWNER: &str = "llm";

/// The cards a language model is offered.
#[derive(Debug, Clone, Default)]
pub struct Offer {
    /// Cards fastest first, a pinned card first, each with the bytes it offers once the
    /// loader's staging is kept free on it.
    pub cards: Vec<(usize, u64)>,
    /// The card that holds the model alone: the pinned card when it does, else the first
    /// card that does. `None` when the model spreads.
    pub whole_on: Option<usize>,
}

impl Offer {
    /// The card the model's work is anchored on: the one holding it whole, else the first
    /// card offered.
    pub fn primary(&self) -> Option<usize> {
        self.whole_on
            .or_else(|| self.cards.first().map(|(idx, _)| *idx))
    }
}

/// The cards the language model `owner` is offered, read under its own pressure and less what
/// other owners declared they are about to take. `whole` is what one card must hold for the
/// model to live on it alone, beside the loader's `staging`.
///
/// Every card an offer lists had its context made before it was measured, so a card reads
/// the same on every load: the fastest card first, and the others only once the model does
/// not sit whole on one card and the spread needs their budgets.
pub fn offer(owner: &str, pin: Option<usize>, whole: u64, staging: u64) -> Offer {
    offer_reading(owner, pin, whole, staging, true)
}

/// [`offer`], with `reclaim` saying whether the other models on the cards are asked for what
/// they keep for later requests when no card holds the model whole.
/// A placement preview reads the cards without asking: it changes nothing a loaded model holds.
pub fn offer_reading(
    owner: &str,
    pin: Option<usize>,
    whole: u64,
    staging: u64,
    reclaim: bool,
) -> Offer {
    let fastest = pin.or_else(|| super::room::fastest_card(owner));
    if let Some(card) = fastest {
        warm(card);
    }
    let mut cards = read(owner, staging);
    // No card holds the model whole: the other models on the cards give back what they keep
    // for later requests first.
    if reclaim && holder(&cards, pin, whole).is_none() {
        let wanted = whole.saturating_add(staging);
        let mut given = false;
        for g in super::device_probe::probe_cuda_gpus() {
            if pin.is_none_or(|p| p == g.index) {
                given |= super::reclaim::make_room_for(g.index, wanted, owner);
            }
        }
        if given {
            cards = read(owner, staging);
        }
    }
    let whole_on = holder(&cards, pin, whole);
    if whole_on.is_some() || cards.len() < 2 {
        return Offer {
            cards: super::ladder::prefer(&cards, pin),
            whole_on,
        };
    }
    for (idx, _) in &cards {
        warm(*idx);
    }
    let cards = read(owner, staging);
    Offer {
        whole_on: holder(&cards, pin, whole),
        cards: super::ladder::prefer(&cards, pin),
    }
}

/// The card among `cards` that holds `whole`: the pinned card or none when one is pinned,
/// else the first that does.
fn holder(cards: &[(usize, u64)], pin: Option<usize>, whole: u64) -> Option<usize> {
    let fits = |&&(_, free): &&(usize, u64)| free >= whole && whole > 0;
    match pin {
        Some(p) => cards
            .iter()
            .filter(|(idx, _)| *idx == p)
            .find(fits)
            .map(|(idx, _)| *idx),
        None => cards.iter().find(fits).map(|(idx, _)| *idx),
    }
}

/// Free bytes each card offers `owner` after the pools are handed back, under its pressure,
/// less `staging`; cards offering nothing are left out.
fn read(owner: &str, staging: u64) -> Vec<(usize, u64)> {
    crate::inference::engine::llm_engine::release_cuda_pools();
    let boost = super::vram_manager::reserve_boost_for(owner);
    super::device_probe::probe_cuda_gpus_for(owner)
        .into_iter()
        .map(|g| {
            (
                g.index,
                g.stable_free
                    .saturating_sub(boost)
                    .saturating_sub(staging)
                    .saturating_sub(super::vram_manager::card_pressure_for(owner, g.index)),
            )
        })
        .filter(|(_, free)| *free > 0)
        .collect()
}

/// Makes the card's context and cuBLAS workspace, once per process.
fn warm(card: usize) {
    #[cfg(feature = "gpu")]
    crate::inference::engine::llm_engine::warm_card(card);
    #[cfg(not(feature = "gpu"))]
    let _ = card;
}

/// Blocks of `demand`'s first plan over `cards` that land on the host.
fn host_blocks(demand: &Demand, cards: &[(usize, u64)]) -> usize {
    demand
        .plan(cards)
        .segments
        .iter()
        .filter(|s| !matches!(s.kind, super::layer_executor::DeviceKind::Cuda(_)))
        .map(super::layer_executor::HeteroSegment::num_layers)
        .sum()
}

/// Cards the first plan of `demand` runs on.
fn cards_used(demand: &Demand, cards: &[(usize, u64)]) -> usize {
    super::ladder::cards_of(&demand.plan(cards)).len()
}

/// The context a model's cache is sized for: `full`, halved down to `floor` while the first
/// plan of `demand_at` that context would send blocks to the host, or, for a context nobody
/// asked for (`asked` false), spread the model over more cards than the plan at `floor` needs or
/// leave the weights a token reads on slower cards than that plan does (by the cards'
/// `bandwidth`, within a few percent).
///
/// A block on the host and a hop between two cards cost every token.
/// An asked context is the request's to keep.
/// The cards and the speed never cut it below `wanted`, the most positions the model's requests
/// asked for: only a block on the host does.
///
/// A cache that `grows` past its window, up to `full`, reaches `wanted` positions whatever the
/// window: its window is not cut below `wanted`, by a block on the host either.
/// A plan at a smaller window would promise the cards room that such a prompt takes back.
///
/// A model whose cards keep weights in the room the plan leaves lends that room back from its
/// cache until a sequence needs it, so a wide window costs it no weights until a prompt fills it.
#[allow(clippy::too_many_arguments)]
pub fn context_the_cards_hold(
    full: u64,
    floor: u64,
    wanted: u64,
    grows: bool,
    cards: &[(usize, u64)],
    bandwidth: impl Fn(usize) -> Option<f64>,
    asked: bool,
    demand_at: impl Fn(u64) -> Demand,
) -> u64 {
    if cards.is_empty() {
        return full;
    }
    let floor = floor.min(full);
    let wanted = wanted.clamp(floor, full);
    let floor = if grows { wanted } else { floor };
    let fewest = cards_used(&demand_at(floor), cards);
    // Seconds per token (bytes over GB/s) of the plan a token takes at `ctx`.
    let token = |ctx: u64| -> Option<f64> {
        let demand = demand_at(ctx);
        let plan = demand.plan_for_one_stream_by(cards, &bandwidth);
        demand.token_cost(&plan, &bandwidth)
    };
    let best = token(floor);
    // The context past what the prompts asked for is traded for any speed.
    let slower = |ctx: u64| token_slower(best, token(ctx));
    let mut chosen = full;
    while chosen > floor {
        if host_blocks(&demand_at(chosen), cards) > 0 {
            chosen = (chosen / 2).max(floor);
        } else if !asked
            && chosen > wanted
            && (cards_used(&demand_at(chosen), cards) > fewest || slower(chosen))
        {
            chosen = (chosen / 2).max(wanted);
        } else {
            break;
        }
    }
    if chosen < full {
        let demand = demand_at(full);
        tracing::info!(
            "KV context {full} -> {chosen}: at {full}, {} of {} blocks would have gone to the host, the model would have spread over {} cards instead of {fewest}, or a token would have read its weights more slowly",
            host_blocks(&demand, cards),
            demand.layers,
            cards_used(&demand, cards)
        );
    }
    chosen
}

/// Whether a token that costs `now` is slower than one that costs `best`.
fn token_slower(best: Option<f64>, now: Option<f64>) -> bool {
    match (best, now) {
        (Some(best), Some(now)) => now > best,
        _ => false,
    }
}

/// The window, halved from `chosen`, at which a mixture with its routed experts in host memory
/// keeps the speed of its decode.
///
/// `token_at` prices a decoded token at a window: the cache's room is taken from the experts'
/// cache on the cards, and a missing expert costs its copy.
/// The window is halved while a token costs more than at `floor`, down to `floor`.
/// `keeps` says whether every card keeps, at a window, the expert slots a token routes to in
/// each layer: a window where one does not is halved below `floor`, down to `least`.
pub fn window_beside_the_slots(
    chosen: u64,
    floor: u64,
    least: u64,
    token_at: impl Fn(u64) -> Option<f64>,
    keeps: impl Fn(u64) -> bool,
) -> u64 {
    let floor = floor.min(chosen);
    let best = token_at(floor);
    let mut window = chosen;
    while window > floor && (!keeps(window) || token_slower(best, token_at(window))) {
        window = (window / 2).max(floor);
    }
    while window > least && !keeps(window) {
        window = (window / 2).max(least);
    }
    window
}

/// The cards that hold `demand` with every block split over the first `ranks` of `cards` in
/// proportion to `weight` of each card: chosen when the first plan does not hold it on one card
/// and each of them holds its share of the weights and of the cache with the runtime reserve
/// beside it. `resident` lifts the first condition for a mixture, whose experts gain from the
/// cards reading their shares together; the caller then weighs the split against 1 card.
pub fn tensor_parallel(
    demand: &Demand,
    cards: &[(usize, u64)],
    ranks: usize,
    resident: bool,
    weight: impl Fn(usize) -> f64,
) -> Option<Vec<usize>> {
    if ranks < 2 || cards.len() < ranks || (!resident && on_one_card(&demand.plan(cards))) {
        return None;
    }
    let ranked = &cards[..ranks];
    let total: f64 = ranked.iter().map(|(idx, _)| weight(*idx)).sum();
    if total <= 0.0 {
        return None;
    }
    let held = demand
        .block_bytes
        .saturating_add(demand.head_bytes)
        .saturating_add(
            demand
                .kv_bytes_per_layer
                .saturating_mul(demand.layers as u64),
        );
    ranked
        .iter()
        .all(|(idx, free)| {
            let share = (held as f64 * weight(*idx) / total) as u64;
            share <= free.saturating_sub(demand.runtime_reserve)
        })
        .then(|| ranked.iter().map(|(idx, _)| *idx).collect())
}

/// What a Sinkhorn wide-residual model with latent attention asks of the cards at `tokens` of
/// context: its blocks, its head, the cache of its largest layer for each block, and
/// `runtime_reserve` beside them.
pub fn wide_sparse_demand(
    meta: &crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta,
    block_bytes: u64,
    head_bytes: u64,
    tokens: usize,
    runtime_reserve: u64,
) -> Demand {
    Demand {
        layers: meta.n_layers,
        block_bytes,
        head_bytes,
        kv_bytes_per_layer: meta.kv_bytes_per_layer(tokens),
        runtime_reserve,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn demand(layers: usize, weights_gb: u64) -> Demand {
        Demand {
            layers,
            block_bytes: weights_gb * GB,
            runtime_reserve: GB,
            ..Demand::default()
        }
    }

    #[test]
    fn a_pinned_card_holds_the_model_only_when_it_has_the_room() {
        let cards = [(0, 10 * GB), (1, 20 * GB)];
        assert_eq!(holder(&cards, None, 12 * GB), Some(1));
        assert_eq!(holder(&cards, Some(0), 12 * GB), None);
        assert_eq!(holder(&cards, Some(1), 12 * GB), Some(1));
        assert_eq!(holder(&cards, None, 30 * GB), None);
    }

    #[test]
    fn the_context_halves_until_no_block_leaves_the_cards() {
        let cards = [(0, 11 * GB)];
        let at = |ctx: u64| Demand {
            kv_bytes_per_layer: ctx * (GB / 32768),
            ..demand(8, 8)
        };
        assert_eq!(
            context_the_cards_hold(32768, 4096, 0, false, &cards, |_| None, false, at),
            8192
        );
        assert_eq!(
            context_the_cards_hold(32768, 4096, 0, false, &[], |_| None, false, at),
            32768
        );
        assert_eq!(
            context_the_cards_hold(32768, 32768, 0, false, &cards, |_| None, false, at),
            32768
        );
    }

    /// Cards that keep weights in the room the plan leaves give a context nobody asked for no more
    /// than the floor, and keep an asked context as before.
    #[test]
    fn a_floor_above_the_full_context_is_the_full_context() {
        let cards = [(0, 64 * GB)];
        let at = |ctx: u64| Demand {
            kv_bytes_per_layer: ctx * (GB / 32768),
            ..demand(8, 8)
        };
        assert_eq!(
            context_the_cards_hold(2048, 4096, 0, false, &cards, |_| None, false, at),
            2048
        );
    }

    /// A model one card holds at a smaller context is not spread over two cards for a context
    /// nobody asked for: a hop between cards costs every token.
    #[test]
    fn the_context_halves_until_one_card_holds_the_model() {
        let cards = [(0, 12 * GB), (1, 12 * GB)];
        let at = |ctx: u64| Demand {
            kv_bytes_per_layer: ctx * (GB / 32768),
            ..demand(8, 8)
        };
        // At 131072 the cache is 32 GB over the 8 blocks: two cards hold it, one does not.
        assert_eq!(cards_used(&at(131072), &cards), 2);
        let held = context_the_cards_hold(131072, 4096, 0, false, &cards, |_| None, false, at);
        assert_eq!(cards_used(&at(held), &cards), 1);
        assert!(held >= 4096 && held < 131072);
        // A model that needs two cards at the floor keeps its context.
        let big = |ctx: u64| Demand {
            kv_bytes_per_layer: ctx * (GB / 32768),
            ..demand(8, 20)
        };
        assert_eq!(
            context_the_cards_hold(8192, 4096, 0, false, &cards, |_| None, false, big),
            8192
        );
    }

    /// A model with a head that 1 card holds at a smaller context is not spread over 2 cards
    /// when the head's holder alternates between them at a larger one.
    #[test]
    fn the_context_halves_until_one_card_holds_the_model_and_its_head() {
        const MB: u64 = 1_000_000;
        let cards = [(0, 15_270 * MB), (1, 15_340 * MB)];
        // 24 blocks, a head, a cache of 2048 bytes a key in each block.
        let at = |ctx: u64| Demand {
            layers: 24,
            block_bytes: 11_463 * MB,
            head_bytes: 1_158 * MB,
            kv_bytes_per_layer: ctx * 2048,
            runtime_reserve: 549 * MB,
        };
        assert_eq!(cards_used(&at(65536), &cards), 2);
        let held = context_the_cards_hold(131072, 4096, 0, false, &cards, |_| None, false, at);
        assert_eq!(held, 32768);
        assert_eq!(cards_used(&at(held), &cards), 1);
    }

    /// Two cards hold the model at any context, but the larger one leaves fewer blocks on the
    /// faster card: the context gives way until the fast card holds as many as it can.
    #[test]
    fn the_context_gives_way_until_the_fast_card_holds_the_most() {
        let cards = [(0, 16 * GB), (1, 16 * GB)];
        let bandwidth = |idx: usize| Some(if idx == 0 { 900.0 } else { 450.0 });
        // 64 blocks of 0.375 GB; the cache of a block is 0.25 GB at 32768 keys.
        let at = |ctx: u64| Demand {
            layers: 64,
            block_bytes: 24 * GB,
            kv_bytes_per_layer: ctx * (GB / 4) / 32768,
            runtime_reserve: GB,
            ..Demand::default()
        };
        let on_fast = |ctx: u64| {
            at(ctx)
                .plan_for_one_stream_by(&cards, bandwidth)
                .segments
                .iter()
                .filter(|s| s.kind == super::super::layer_executor::DeviceKind::Cuda(0))
                .map(|s| s.num_layers())
                .sum::<usize>()
        };
        assert!(on_fast(131072) < on_fast(4096));
        let held = context_the_cards_hold(131072, 4096, 0, false, &cards, bandwidth, false, at);
        assert!(held < 131072);
        let cost = |ctx: u64| {
            let d = at(ctx);
            d.token_cost(&d.plan_for_one_stream_by(&cards, bandwidth), &bandwidth)
                .unwrap()
        };
        assert!(cost(held) <= cost(4096) * 1.03);
        // Without bandwidths the speeds are unknown: only the host and the card count give way.
        assert!(
            context_the_cards_hold(131072, 4096, 0, false, &cards, |_| None, false, at) >= held
        );
        // An asked context is kept while every block stays on a card.
        let asked = context_the_cards_hold(131072, 4096, 0, false, &cards, bandwidth, true, at);
        assert!(asked >= held);
        assert_eq!(host_blocks(&at(asked), &cards), 0);
    }

    /// The qwen3-coder load: 48 blocks of 17 GB over a fast and a slow 16 GB card, a Q8 cache
    /// of 1088 bytes a position per layer.
    /// The speed rule cuts a window nobody asked for, but not below the 68549 positions the
    /// model's prompts asked for: only a block on the host does.
    #[test]
    fn the_window_keeps_the_positions_the_prompts_asked_for() {
        let cards = [(0, 15 * GB), (1, 15 * GB)];
        let bandwidth = |idx: usize| Some(if idx == 0 { 900.0 } else { 450.0 });
        let at = |ctx: u64| Demand {
            layers: 48,
            block_bytes: 17 * GB,
            kv_bytes_per_layer: ctx * 1088,
            runtime_reserve: GB / 2,
            ..Demand::default()
        };
        let asked_for = 68_549;
        let cut = context_the_cards_hold(262_144, 4096, 0, false, &cards, bandwidth, false, at);
        assert!(cut < asked_for, "the speed rule alone cuts it to {cut}");
        let kept = context_the_cards_hold(
            262_144, 4096, asked_for, false, &cards, bandwidth, false, at,
        );
        assert!(kept >= asked_for, "{kept}");
        assert_eq!(host_blocks(&at(kept), &cards), 0);
        // Cards too small for the asked-for positions halve a cache allocated in full until no
        // block is on the host.
        let small = [(0, 10 * GB), (1, 10 * GB)];
        let held = context_the_cards_hold(
            262_144, 4096, asked_for, false, &small, bandwidth, false, at,
        );
        assert_eq!(host_blocks(&at(held), &small), 0);
        assert!(held < asked_for);
    }

    /// The qwen4exp load: 48 blocks of 30 GB over 2 cards of 15 GB, its routed experts kept in
    /// host memory, a Q8 cache that grows past its window.
    /// Blocks go to the host at every window, so the host rule alone cuts the window to the
    /// floor.
    /// A cache that grows to the 66651 positions the prompts asked for keeps them in the plan.
    #[test]
    fn a_growing_cache_keeps_the_positions_the_prompts_asked_for() {
        let cards = [(0, 15 * GB), (1, 15 * GB)];
        let at = |ctx: u64| Demand {
            layers: 48,
            block_bytes: 30 * GB,
            kv_bytes_per_layer: ctx * 272,
            runtime_reserve: 2 * GB,
            ..Demand::default()
        };
        let asked_for = 66_651;
        assert!(host_blocks(&at(4096), &cards) > 0);
        let full =
            context_the_cards_hold(262_144, 4096, asked_for, false, &cards, |_| None, false, at);
        assert_eq!(full, 4096, "a cache allocated in full");
        let grows =
            context_the_cards_hold(262_144, 4096, asked_for, true, &cards, |_| None, false, at);
        assert!(grows >= asked_for, "{grows}");
        assert!(grows < 262_144, "{grows}");
        // Before any prompt, the floor stands.
        let fresh = context_the_cards_hold(262_144, 4096, 0, true, &cards, |_| None, false, at);
        assert_eq!(fresh, 4096);
    }

    #[test]
    fn a_model_one_card_holds_is_not_split_by_rank() {
        let cards = [(0, 20 * GB), (1, 20 * GB)];
        assert_eq!(
            tensor_parallel(&demand(10, 8), &cards, 2, false, |_| 1.0),
            None
        );
    }

    /// A mixture one card holds may still be split: the planner then weighs it against 1 card.
    #[test]
    fn a_mixture_one_card_holds_may_be_split_by_rank() {
        let cards = [(0, 20 * GB), (1, 20 * GB)];
        assert_eq!(
            tensor_parallel(&demand(10, 8), &cards, 2, true, |_| 1.0),
            Some(vec![0, 1])
        );
    }

    #[test]
    fn two_cards_split_a_model_each_holds_half_of() {
        let cards = [(0, 16 * GB), (1, 16 * GB)];
        assert_eq!(
            tensor_parallel(&demand(10, 20), &cards, 2, false, |_| 1.0),
            Some(vec![0, 1])
        );
    }

    #[test]
    fn a_split_each_card_cannot_hold_its_half_of_is_refused() {
        let cards = [(0, 16 * GB), (1, 8 * GB)];
        assert_eq!(
            tensor_parallel(&demand(10, 20), &cards, 2, false, |_| 1.0),
            None
        );
        assert_eq!(
            tensor_parallel(&demand(10, 20), &cards[..1], 2, false, |_| 1.0),
            None
        );
        // Weighted to the larger card, the smaller one's share fits.
        assert_eq!(
            tensor_parallel(&demand(10, 20), &cards, 2, false, |i| if i == 0 {
                2.0
            } else {
                1.0
            }),
            Some(vec![0, 1])
        );
    }

    /// A token whose experts lose slots to the cache costs more at a wider window: the window
    /// is halved until the token costs what it costs at the floor.
    #[test]
    fn the_window_keeps_the_speed_of_a_token() {
        // 1 us a token up to 32768 positions, 2% more each time the window doubles past it.
        let token = |w: u64| Some(1.0 + 0.02 * (w.max(32_768) / 32_768).ilog2() as f64);
        let window = window_beside_the_slots(262_144, 8192, 4096, token, |_| true);
        assert!(token_slower(token(8192), token(window * 2)));
        assert!(!token_slower(token(8192), token(window)));
        assert_eq!(window, 32_768);
    }

    /// The speed never cuts the window below the floor; slots a token routes to do.
    #[test]
    fn the_slots_a_token_routes_to_cut_the_window_below_the_floor() {
        let flat = |_: u64| Some(1.0);
        assert_eq!(
            window_beside_the_slots(262_144, 65_536, 4096, flat, |_| true),
            262_144
        );
        let slow = |w: u64| Some(w as f64);
        assert_eq!(
            window_beside_the_slots(262_144, 65_536, 4096, slow, |_| true),
            65_536
        );
        let keeps = |w: u64| w <= 16_384;
        assert_eq!(
            window_beside_the_slots(262_144, 65_536, 4096, flat, keeps),
            16_384
        );
        assert_eq!(
            window_beside_the_slots(262_144, 65_536, 4096, flat, |_| false),
            4096
        );
    }
}
