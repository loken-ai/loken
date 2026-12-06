//! The one recovery ladder: every component the server loads is placed by the planner and,
//! when a placement runs out of card memory, placed again on the next rung.
//!
//! The rungs, in order:
//!  1. the plan the demand asks for: whole on the fastest card that holds it, else the blocks
//!     spread over the cards with the head on the last one, the rest on the host;
//!  2. an even split over every card, when the first plan left one out or packed one too full;
//!  3. the cards offering less each rung, the host taking the rest: the card that ran out, or
//!     every card when none is known, gives up one block more than it lacked, then twice the
//!     step of the rung before;
//!  4. the host alone.
//!
//! An out-of-memory failure moves to the next rung. Any other failure goes straight to the
//! host rung, and if that fails too the first error is returned. A cancelled load stops.
//! A rung that plans what an earlier rung already tried is skipped.
//!
//! Host-side accelerators, when a caller offers them, take the blocks a rung leaves on the
//! host before the host does.

use super::layer_executor::{DeviceKind, HeteroPlan, HeteroSegment};
use crate::tensor::Device;

/// The offers of the host-assisted rungs: each card of `cards` that `shrinks` offers its free
/// bytes less a step that starts at `step` and doubles at every rung, the others unchanged.
/// Doubling reaches a shortfall of any size in a count of rungs logarithmic in it.
/// The offers end once every shrinking card offers nothing.
fn shrinking_offers(
    cards: &[(usize, u64)],
    shrinks: impl Fn(usize) -> bool,
    step: u64,
) -> Vec<Vec<(usize, u64)>> {
    let mut offers = Vec::new();
    let mut taken = 0u64;
    let mut step = step.max(1);
    loop {
        taken = taken.saturating_add(step);
        let offer: Vec<(usize, u64)> = cards
            .iter()
            .map(|&(idx, free)| match shrinks(idx) {
                true => (idx, free.saturating_sub(taken)),
                false => (idx, free),
            })
            .collect();
        let spent = offer
            .iter()
            .filter(|(idx, _)| shrinks(*idx))
            .all(|(_, free)| *free == 0);
        offers.push(offer.into_iter().filter(|(_, free)| *free > 0).collect());
        if spent || taken == u64::MAX {
            return offers;
        }
        step = step.saturating_mul(2);
    }
}

/// The card that ran out of memory among `cards`, and the first step its offer shrinks by: what
/// it lacked when that was noted, one block of `block` bytes more.
/// `None` for the card when the failure named none of them: every card then shrinks.
fn short_card_step(cards: &[(usize, u64)], block: u64) -> (Option<usize>, u64) {
    let short = super::vram_manager::last_oom_card().filter(|c| cards.iter().any(|(i, _)| i == c));
    let lacked = short
        .and_then(super::vram_manager::card_shortfall)
        .unwrap_or(0);
    tracing::info!(
        "derived: ladder first step = {} MB on {} (from {} MB lacked and a block of {} MB)",
        lacked.saturating_add(block) >> 20,
        short.map_or("every card".to_string(), |c| format!("card {c}")),
        lacked >> 20,
        block >> 20
    );
    (short, lacked.saturating_add(block))
}

/// What a component asks of the cards.
#[derive(Debug, Clone, Copy, Default)]
pub struct Demand {
    /// Repeating blocks the plan divides.
    pub layers: usize,
    /// Bytes of all the blocks together.
    pub block_bytes: u64,
    /// Bytes of the output head, which sits on the card of the last block.
    pub head_bytes: u64,
    /// Cache bytes each block adds on its device.
    pub kv_bytes_per_layer: u64,
    /// Bytes each card keeps free for the work a request does.
    pub runtime_reserve: u64,
}

impl Demand {
    /// Bytes one card needs to hold the whole component.
    pub fn whole(&self) -> u64 {
        self.block_bytes
            .saturating_add(self.head_bytes)
            .saturating_add(self.kv_bytes_per_layer.saturating_mul(self.layers as u64))
            .saturating_add(self.runtime_reserve)
    }

    /// The first rung: whole on the first card that holds it, else spread with the head.
    pub fn plan(&self, cards: &[(usize, u64)]) -> HeteroPlan {
        match cards.iter().find(|(_, free)| *free >= self.whole()) {
            Some(&(idx, _)) => HeteroPlan::forced_gpu(self.layers, self.layers, idx),
            None => HeteroPlan::calculate_holding_head(
                self.layers,
                self.block_bytes,
                self.head_bytes,
                cards,
                self.kv_bytes_per_layer,
                self.runtime_reserve,
            ),
        }
    }

    /// The first rung for a component whose stem, the embedders and the way back out, is
    /// built on the card its first block runs on, and whose work runs comfortably with
    /// `runtime_reserve` free and still runs with `floor` free: whole on the first card that
    /// holds it and the stem at the floor, else the blocks spread at the full reserve with
    /// the stem held on the card the spread starts on.
    pub fn plan_with_stem(
        &self,
        cards: &[(usize, u64)],
        stem_bytes: u64,
        floor: u64,
    ) -> HeteroPlan {
        let at_floor = Demand {
            runtime_reserve: floor.min(self.runtime_reserve),
            ..*self
        };
        let whole = at_floor.whole().saturating_add(stem_bytes);
        if let Some(&(idx, _)) = cards.iter().find(|(_, free)| *free >= whole) {
            return HeteroPlan::forced_gpu(self.layers, self.layers, idx);
        }
        let spread = |holder: Option<usize>| {
            let offered: Vec<(usize, u64)> = cards
                .iter()
                .map(|&(idx, free)| {
                    if Some(idx) == holder {
                        (idx, free.saturating_sub(stem_bytes))
                    } else {
                        (idx, free)
                    }
                })
                .collect();
            HeteroPlan::calculate_holding_head(
                self.layers,
                self.block_bytes,
                self.head_bytes,
                &offered,
                self.kv_bytes_per_layer,
                self.runtime_reserve,
            )
        };
        let mut holder = cards.first().map(|(idx, _)| *idx);
        let mut plan = spread(holder);
        for _ in 0..cards.len() {
            let starts_on = first_card(&plan);
            if starts_on.is_none() || starts_on == holder {
                break;
            }
            holder = starts_on;
            plan = spread(holder);
        }
        plan
    }
}

impl Demand {
    /// For a mixture of experts whose first plan sends whole blocks to the host: the plan
    /// that keeps every block's dense part on a card and sends only the routed experts of
    /// the last blocks to the host. `layers` is each block's `(dense bytes, expert bytes)`.
    /// `None` when `first` spills nothing or the dense parts alone do not fit.
    pub fn plan_host_experts(
        &self,
        first: &HeteroPlan,
        cards: &[(usize, u64)],
        layers: &[(u64, u64)],
        cached: bool,
    ) -> Option<HeteroPlan> {
        // A cache of the experts is wanted when the model does not sit on the cards with the
        // whole reserve free beside it, which the plan above may have relaxed to avoid the host.
        let spills = first.segments.iter().any(|s| s.kind == DeviceKind::Cpu);
        if !spills && !cached {
            return None;
        }
        HeteroPlan::calculate_host_experts_linked(
            layers,
            self.head_bytes,
            cards,
            self.kv_bytes_per_layer,
            self.runtime_reserve,
            cached,
            &card_link,
        )
        .filter(|plan| spills || plan.host_experts_from.is_some())
    }

    /// The plan for a component that runs one token through its blocks in order, so the cards
    /// take turns and a token costs the time each card needs for its own bytes, added up: the
    /// fastest card holds as many blocks, and the output head, as it can beside its reserve, and
    /// the block sequence starts on the card that holds the rest.
    /// `plan` comes back unchanged for anything but two cards of different speed, or when this
    /// arrangement is not faster by its own estimate.
    pub fn for_one_stream(&self, plan: HeteroPlan, cards: &[(usize, u64)]) -> HeteroPlan {
        self.for_one_stream_by(plan, cards, card_bandwidth)
    }

    /// Seconds a decoded token spends reading the weights of `plan`, in units of bytes over
    /// GB/s, each block on the card that holds it and the head on the card of the last block.
    /// `None` when a block is on the host or a card's bandwidth is not known.
    pub fn token_cost(
        &self,
        plan: &HeteroPlan,
        bandwidth: &impl Fn(usize) -> Option<f64>,
    ) -> Option<f64> {
        let per_layer = (self.block_bytes / self.layers.max(1) as u64) as f64;
        let mut total = 0.0;
        for segment in &plan.segments {
            match segment.kind {
                DeviceKind::Cuda(idx) => {
                    total += segment.num_layers() as f64 * per_layer / bandwidth(idx)?;
                }
                _ => return None,
            }
        }
        if let Some(DeviceKind::Cuda(idx)) = plan.segments.last().map(|s| s.kind) {
            total += self.head_bytes as f64 / bandwidth(idx)?;
        }
        Some(total)
    }

    /// The first rung as a token running through the blocks in turn prefers it, for the
    /// bandwidths given: [`Self::plan`], rearranged by [`Self::for_one_stream`] where that is
    /// faster.
    pub fn plan_for_one_stream_by(
        &self,
        cards: &[(usize, u64)],
        bandwidth: impl Fn(usize) -> Option<f64>,
    ) -> HeteroPlan {
        self.for_one_stream_by(self.plan(cards), cards, bandwidth)
    }

    /// [`Self::for_one_stream`] with the cards' bandwidths given.
    fn for_one_stream_by(
        &self,
        plan: HeteroPlan,
        cards: &[(usize, u64)],
        bandwidth: impl Fn(usize) -> Option<f64>,
    ) -> HeteroPlan {
        let used = cards_of(&plan);
        // The arrangement below places whole layers: experts left on the host stay where they are.
        if used.len() != 2
            || plan.host_experts_from.is_some()
            || plan.segments.iter().any(|s| s.kind == DeviceKind::Cpu)
        {
            return plan;
        }
        let (Some(bw_a), Some(bw_b)) = (bandwidth(used[0]), bandwidth(used[1])) else {
            return plan;
        };
        let (fast, slow, bw_fast, bw_slow) = if bw_a >= bw_b {
            (used[0], used[1], bw_a, bw_b)
        } else {
            (used[1], used[0], bw_b, bw_a)
        };
        if self.layers == 0 {
            return plan;
        }
        let free_of = |idx: usize| cards.iter().find(|c| c.0 == idx).map(|c| c.1);
        let (Some(free_fast), Some(free_slow)) = (free_of(fast), free_of(slow)) else {
            return plan;
        };
        let per_layer = self.block_bytes / self.layers as u64;
        let cost = per_layer.saturating_add(self.kv_bytes_per_layer).max(1);
        // The fast card keeps the runtime reserve free beside its blocks and the head.
        // The reserve prices a forward's work and each block's cost prices its cache.
        let headroom = self.runtime_reserve;
        let fits_fast = free_fast
            .saturating_sub(headroom)
            .saturating_sub(self.head_bytes)
            / cost;
        let n_fast = (fits_fast as usize).min(self.layers);
        let n_slow = self.layers - n_fast;
        if n_fast == 0 || n_slow == 0 {
            return plan;
        }
        if (n_slow as u64).saturating_mul(cost) > free_slow.saturating_sub(headroom) {
            return plan;
        }
        // Seconds per token, in units of bytes over GB/s: the head is read on the card of the
        // last block.
        let time = |slow_blocks: usize, fast_blocks: usize, head_on: usize| {
            let bytes = |n: usize| (n as u64).saturating_mul(per_layer) as f64;
            let head = |card: usize| {
                if head_on == card {
                    self.head_bytes as f64
                } else {
                    0.0
                }
            };
            (bytes(slow_blocks) + head(slow)) / bw_slow
                + (bytes(fast_blocks) + head(fast)) / bw_fast
        };
        let now = {
            let on = |card: usize| -> usize {
                plan.segments
                    .iter()
                    .filter(|s| s.kind == DeviceKind::Cuda(card))
                    .map(HeteroSegment::num_layers)
                    .sum()
            };
            let last = plan.segments.last().and_then(|s| match s.kind {
                DeviceKind::Cuda(idx) => Some(idx),
                _ => None,
            });
            time(on(slow), on(fast), last.unwrap_or(fast))
        };
        // Both arrangements use the same two cards and cross between them once: what the cost
        // model leaves out is common to both, and any gain it finds stands.
        if time(n_slow, n_fast, fast) >= now {
            return plan;
        }
        tracing::info!(
            "derived: single-stream fast card = {n_fast} blocks of {} MB (from its free memory less the runtime reserve {} MB and the head)",
            cost >> 20,
            headroom >> 20
        );
        HeteroPlan {
            tp_cards: None,
            segments: vec![
                HeteroSegment {
                    kind: DeviceKind::Cuda(slow),
                    layer_start: 0,
                    layer_end: n_slow,
                    free_memory_bytes: free_slow,
                },
                HeteroSegment {
                    kind: DeviceKind::Cuda(fast),
                    layer_start: n_slow,
                    layer_end: self.layers,
                    free_memory_bytes: free_fast,
                },
            ],
            total_layers: plan.total_layers,
            host_experts_from: None,
            level: plan.level,
        }
    }

    /// The first rung for a component whose stem of `stem_bytes` may sit on the card its
    /// first block runs on: planned with the stem there when that costs the blocks nothing,
    /// every block on the device it takes without the stem, else planned without it.
    /// Returns the plan and whether it holds the stem.
    pub fn plan_stem_if_free(&self, cards: &[(usize, u64)], stem_bytes: u64) -> (HeteroPlan, bool) {
        let without = self.plan(cards);
        let with = self.plan_with_stem(cards, stem_bytes, self.runtime_reserve);
        // A block the stem pushes to another card, a slower one or the host, costs every
        // step; the stem off the card costs a row lookup per token.
        let free = first_card(&with).is_some()
            && crate::inference::place::dry_plan::same_plan(&with, &without);
        if free {
            (with, true)
        } else {
            (without, false)
        }
    }
}

impl Demand {
    /// [`Demand::plan_with_stem`] for a component whose one-shot companion of `companion`
    /// bytes sits on a card the blocks leave alone, or on the host. Whole on one card
    /// when a card holds it; else the blocks are spread with each card in turn keeping
    /// the companion's room, and with none keeping it, and the spread with the fewest
    /// blocks on the host, then the fewest cards, then the most blocks on the fastest
    /// card wins.
    pub fn plan_with_stem_beside(
        &self,
        cards: &[(usize, u64)],
        stem_bytes: u64,
        floor: u64,
        companion: u64,
    ) -> HeteroPlan {
        let plain = self.plan_with_stem(cards, stem_bytes, floor);
        if plain.segments.len() == 1 && first_card(&plain).is_some() {
            return plain;
        }
        let fastest = cards.first().map(|(idx, _)| *idx);
        let rank = |plan: &HeteroPlan| {
            let host: usize = plan
                .segments
                .iter()
                .filter(|s| !matches!(s.kind, DeviceKind::Cuda(_)))
                .map(HeteroSegment::num_layers)
                .sum();
            let on_fastest: usize = plan
                .segments
                .iter()
                .filter(|s| Some(s.kind) == fastest.map(DeviceKind::Cuda))
                .map(HeteroSegment::num_layers)
                .sum();
            (host, cards_of(plan).len(), std::cmp::Reverse(on_fastest))
        };
        let mut best = plain;
        for &(keeper, _) in cards {
            let offered: Vec<(usize, u64)> = cards
                .iter()
                .map(|&(idx, free)| {
                    if idx == keeper {
                        (idx, free.saturating_sub(companion))
                    } else {
                        (idx, free)
                    }
                })
                .collect();
            let plan = self.plan_with_stem(&offered, stem_bytes, floor);
            if rank(&plan) < rank(&best) {
                best = plan;
            }
        }
        best
    }
}

/// A card's memory bandwidth in GB/s, read once: what a decode step of a bandwidth-bound
/// model is paced by. `None` where the driver does not say.
pub fn card_bandwidth(idx: usize) -> Option<f64> {
    #[cfg(feature = "gpu")]
    {
        static BW: std::sync::OnceLock<Vec<(usize, f64)>> = std::sync::OnceLock::new();
        BW.get_or_init(|| {
            super::device_probe::probe_cuda_gpus()
                .iter()
                .map(|g| (g.index, g.mem_bw_gbs))
                .collect()
        })
        .iter()
        .find(|(i, _)| *i == idx)
        .map(|(_, b)| *b)
        .filter(|b| *b > 0.0)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = idx;
        None
    }
}

/// A card's link to the host in GB/s, read once: what the copies of experts to it are paced by.
/// `None` where the driver does not say.
pub fn card_link(idx: usize) -> Option<f64> {
    #[cfg(feature = "gpu")]
    {
        static LINK: std::sync::OnceLock<Vec<(usize, f64)>> = std::sync::OnceLock::new();
        LINK.get_or_init(|| {
            super::device_probe::probe_cuda_gpus()
                .iter()
                .map(|g| (g.index, g.host_link_gbs))
                .collect()
        })
        .iter()
        .find(|(i, _)| *i == idx)
        .map(|(_, b)| *b)
        .filter(|b| *b > 0.0)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = idx;
        None
    }
}

/// A card's matrix product rate in GFLOP/s, read once: what the probe timed, or two operations
/// per core per cycle where it could not time one.
/// `None` where the probe has no figure.
pub fn card_product_rate(idx: usize) -> Option<f64> {
    #[cfg(feature = "gpu")]
    {
        static RATE: std::sync::OnceLock<Vec<(usize, u64)>> = std::sync::OnceLock::new();
        RATE.get_or_init(|| {
            super::device_probe::probe_cuda_gpus()
                .iter()
                .map(|g| (g.index, g.perf_score))
                .collect()
        })
        .iter()
        .find(|(i, _)| *i == idx)
        .map(|(_, r)| *r as f64)
        .filter(|r| *r > 0.0)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = idx;
        None
    }
}

/// A card's speeds as the cut of layers by speed reads them: its memory read rate, its product
/// rate and its link to the host.
/// `None` when one of them is not known.
pub fn card_speed(idx: usize) -> Option<super::speed_cut::CardSpeed> {
    // GB/s and GFLOP/s are thousands of bytes and operations a microsecond.
    Some(super::speed_cut::CardSpeed {
        read_bytes_per_us: card_bandwidth(idx)? * 1e3,
        flops_per_us: card_product_rate(idx)? * 1e3,
        link_bytes_per_us: card_link(idx)? * 1e3,
    })
}

/// The card a plan's first block runs on, when it runs on a card.
fn first_card(plan: &HeteroPlan) -> Option<usize> {
    plan.segments.first().and_then(|s| match s.kind {
        DeviceKind::Cuda(idx) => Some(idx),
        _ => None,
    })
}

/// The cards a component may be placed on now, fastest first, with the bytes each offers
/// once `reserve` is kept free on it and the pressure the fleet is under is taken off.
/// Empty when there is no card, or when the pressure has sent every load to the host.
pub fn cards(reserve: u64) -> Vec<(usize, u64)> {
    super::vram_manager::probe_under_pressure(reserve)
        .into_iter()
        .map(|(idx, free, _)| (idx, free))
        .collect()
}

/// `cards` with `first` kept free on the card a component starts on and `rest` on each of the
/// others: the work of a request is paid in full where the component runs most, and a card that
/// holds a few blocks of it keeps what those blocks use.
pub fn keeping(cards: &[(usize, u64)], first: u64, rest: u64) -> Vec<(usize, u64)> {
    cards
        .iter()
        .enumerate()
        .map(|(rank, &(idx, free))| {
            (
                idx,
                free.saturating_sub(if rank == 0 { first } else { rest }),
            )
        })
        .filter(|(_, free)| *free > 0)
        .collect()
}

/// [`cards`] with a reserve of `first` on the fastest card and `rest` on the others.
pub fn cards_keeping(first: u64, rest: u64) -> Vec<(usize, u64)> {
    keeping(&cards(0), first, rest)
}

/// [`cards`] as `owner` sees them while it runs: net of what other owners declared they
/// are about to allocate, and read without handing the pools back, so it may be asked
/// between the steps of a render.
pub fn cards_for(owner: &str, reserve: u64) -> Vec<(usize, u64)> {
    super::device_probe::probe_cuda_gpus_for(owner)
        .into_iter()
        .map(|g| (g.index, g.stable_free.saturating_sub(reserve)))
        .filter(|(_, free)| *free > 0)
        .collect()
}

/// The host-side accelerators, with the bytes each offers once `reserve` is kept free on
/// it. Empty in a build without them, and when the allowed backends leave OpenCL out.
pub fn accelerators(reserve: u64) -> Vec<(DeviceKind, u64)> {
    #[cfg(feature = "opencl")]
    {
        if !crate::gpu::backends::allows(crate::gpu::backends::Backend::OpenCl) {
            return Vec::new();
        }
        crate::inference::kernel::opencl::layer_devices()
            .into_iter()
            .enumerate()
            .filter(|(_, id)| {
                crate::inference::kernel::opencl_probe::offered(&opencl3::device::Device::new(*id))
                    && crate::inference::kernel::opencl_stack::runs_layers(*id)
            })
            .map(|(i, id)| {
                let mem = crate::inference::kernel::opencl::offered_memory(id);
                (DeviceKind::OpenCL(i), mem.saturating_sub(reserve))
            })
            .filter(|(_, free)| *free > 0)
            .collect()
    }
    #[cfg(not(feature = "opencl"))]
    {
        let _ = reserve;
        Vec::new()
    }
}

/// The Vulkan devices placement may use, with the bytes each offers once `reserve` is kept
/// free on it: those no other runtime of the build drives, fastest first by their timed
/// product.
/// Empty in a build without Vulkan.
pub fn vulkan_devices(reserve: u64) -> Vec<(DeviceKind, u64)> {
    #[cfg(feature = "vulkan")]
    {
        use crate::inference::kernel::vulkan;
        let offered: Vec<(DeviceKind, u64)> = vulkan::offered()
            .into_iter()
            .map(|d| {
                let free = vulkan::free_bytes(d.index);
                (DeviceKind::Vulkan(d.index), free.saturating_sub(reserve))
            })
            .filter(|(_, free)| *free > 0)
            .collect();
        fastest_accelerators_first(offered, |kind| match kind {
            DeviceKind::Vulkan(index) => vulkan::measured_gflops(index),
            _ => None,
        })
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = reserve;
        Vec::new()
    }
}

/// `devices` ranked by `gflops`, the fastest first.
/// A device without a timing follows the timed ones, in the order given.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn fastest_accelerators_first(
    devices: Vec<(DeviceKind, u64)>,
    gflops: impl Fn(DeviceKind) -> Option<u64>,
) -> Vec<(DeviceKind, u64)> {
    let mut ranked: Vec<(Option<u64>, (DeviceKind, u64))> =
        devices.into_iter().map(|d| (gflops(d.0), d)).collect();
    // A stable sort keeps the given order among equal timings and among the untimed.
    ranked.sort_by_key(|d| std::cmp::Reverse(d.0));
    ranked.into_iter().map(|(_, d)| d).collect()
}

/// The Vulkan and OpenCL devices a plan may give layers to, with the bytes each offers once
/// `reserve` is kept free on it: the Vulkan devices first, then the OpenCL ones.
/// A backend the allowed backends leave out offers none.
pub fn layer_accelerators(reserve: u64) -> Vec<(DeviceKind, u64)> {
    use crate::gpu::backends::{allows, Backend};
    offered_by(allows, || vulkan_devices(reserve), || accelerators(reserve))
}

/// The devices of `vulkan` then `opencl`, each when `allows` keeps its backend.
fn offered_by(
    allows: impl Fn(crate::gpu::backends::Backend) -> bool,
    vulkan: impl FnOnce() -> Vec<(DeviceKind, u64)>,
    opencl: impl FnOnce() -> Vec<(DeviceKind, u64)>,
) -> Vec<(DeviceKind, u64)> {
    use crate::gpu::backends::Backend;
    let mut offered = Vec::new();
    if allows(Backend::Vulkan) {
        offered.extend(vulkan());
    }
    if allows(Backend::OpenCl) {
        offered.extend(opencl());
    }
    offered
}

/// What a Vulkan or OpenCL device of a plan is: its name as its runtime gives it, and the
/// bytes of its memory.
/// `None` for another kind, or a device its runtime no longer lists.
pub fn accelerator_facts(kind: DeviceKind) -> Option<(String, u64)> {
    match kind {
        #[cfg(feature = "vulkan")]
        DeviceKind::Vulkan(index) => crate::inference::kernel::vulkan::devices()
            .into_iter()
            .find(|d| d.index == index)
            // The driver's own suffix, as in "(RADV GFX1201)", is not part of the card's name.
            .map(|d| {
                (
                    d.name.split(" (").next().unwrap_or(&d.name).to_string(),
                    d.total,
                )
            }),
        #[cfg(feature = "opencl")]
        DeviceKind::OpenCL(i) => {
            let id = *crate::inference::kernel::opencl::layer_devices().get(i)?;
            let name = opencl3::device::Device::new(id).name().unwrap_or_default();
            Some((
                name,
                crate::inference::kernel::opencl::get_opencl_device_memory(id),
            ))
        }
        _ => None,
    }
}

/// Free bytes on the card `device` runs on, with the pools handed back first; `None` for
/// the host or a card that does not report.
pub fn free_on_card(device: &Device) -> Option<u64> {
    let idx = super::plan::ordinal(device)?;
    super::vram_manager::probe(0)
        .into_iter()
        .find(|(i, _, _)| *i == idx)
        .map(|(_, free, _)| free)
}

/// The fastest card as a device, for a caller that only names where it runs.
pub fn fastest() -> Option<Device> {
    // PLACEMENT-EXEMPT: nothing is loaded onto this device by being named here; the
    // components a caller builds are placed through the ladder.
    super::vram_manager::probe(0)
        .into_iter()
        .next()
        .map(|(_, _, device)| device)
}

/// The cards for a one-shot component that must not compete with a hot one: the cards
/// `hot` does not use first, then the hot cards offering what is left once `keep` stays
/// free on them. A hot card with nothing left to offer is not listed.
pub fn aside(cards: &[(usize, u64)], hot: &[usize], keep: u64) -> Vec<(usize, u64)> {
    let cold = cards.iter().filter(|(idx, _)| !hot.contains(idx)).copied();
    let shared = cards
        .iter()
        .filter(|(idx, _)| hot.contains(idx))
        .map(|&(idx, free)| (idx, free.saturating_sub(keep)))
        .filter(|(_, free)| *free > 0);
    cold.chain(shared).collect()
}

/// `cards` ranked by `speed`, the fastest first, and by the room they offer among cards of the
/// same speed. A one-shot component that is heavy on compute runs where the compute is.
pub fn ranked_by_speed(cards: &[(usize, u64)], speed: impl Fn(usize) -> u64) -> Vec<(usize, u64)> {
    let mut ranked = cards.to_vec();
    ranked.sort_by(|a, b| speed(b.0).cmp(&speed(a.0)).then(b.1.cmp(&a.1)));
    ranked
}

/// [`ranked_by_speed`] by the measured throughput of each card.
pub fn fastest_first(cards: &[(usize, u64)]) -> Vec<(usize, u64)> {
    let probed = super::device_probe::probe_cuda_gpus();
    ranked_by_speed(cards, |idx| {
        probed
            .iter()
            .find(|g| g.index == idx)
            .map_or(0, |g| g.perf_score)
    })
}

/// `cards` with `card` offered first, when it is one of them.
pub fn prefer(cards: &[(usize, u64)], card: Option<usize>) -> Vec<(usize, u64)> {
    let mut ranked = cards.to_vec();
    if let Some(at) = card.and_then(|c| ranked.iter().position(|(idx, _)| *idx == c)) {
        let first = ranked.remove(at);
        ranked.insert(0, first);
    }
    ranked
}

/// The CUDA cards a plan runs on, in the plan's order.
pub fn cards_of(plan: &HeteroPlan) -> Vec<usize> {
    let mut out = Vec::new();
    let segments = plan.segments.iter().filter_map(|s| match s.kind {
        DeviceKind::Cuda(idx) => Some(idx),
        _ => None,
    });
    for idx in segments.chain(plan.tp_cards.iter().flatten().map(|c| c.index)) {
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    out
}

/// A tensor device for a plan's device: the card's shared stream-bound handle, or the host.
pub fn open(kind: DeviceKind) -> anyhow::Result<Device> {
    match kind {
        DeviceKind::Cpu => Ok(Device::Cpu),
        DeviceKind::Cuda(idx) => crate::tensor::cuda_ext::new_device_with_stream(idx)
            .map(|d| d.native_device())
            .map_err(|e| anyhow::anyhow!("CUDA:{idx}: {e}")),
        DeviceKind::OpenCL(_) | DeviceKind::Vulkan(_) => {
            Err(anyhow::anyhow!("{kind} has no tensor device"))
        }
    }
}

/// Whether an error is the card running out of memory, whatever layer raised it. The one
/// classifier: every caller that branches on memory pressure asks this.
pub fn is_out_of_memory<E: std::fmt::Display + ?Sized>(err: &E) -> bool {
    let s = err.to_string().to_ascii_lowercase();
    s.contains("out of memory")
        || s.contains("out_of_memory")
        // The substrate's `[oom]` marker, and the word on its own.
        || s.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "oom")
        // cuBLAS and cuDNN report their workspace and handle allocations with a status of
        // their own.
        || s.contains("alloc_failed")
        || s.contains("alloc failed")
}

fn cards_used(plan: &HeteroPlan) -> usize {
    plan.segments
        .iter()
        .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
        .count()
}

/// The bytes one block of `demand` takes on a card: its weights and its cache.
fn demand_block(demand: &Demand) -> u64 {
    match demand.layers {
        0 => demand.block_bytes,
        n => demand.block_bytes / n as u64,
    }
    .saturating_add(demand.kv_bytes_per_layer)
}

/// Every rung after the first, in the order they are tried.
fn later_rungs(
    demand: &Demand,
    cards: &[(usize, u64)],
    accelerators: &[(DeviceKind, u64)],
) -> Vec<(String, HeteroPlan)> {
    let mut rungs = Vec::new();
    if cards.len() > 1 {
        rungs.push((
            format!("an even split over {} cards", cards.len()),
            HeteroPlan::split_across_cuda(demand.layers, cards),
        ));
    }
    let (short, step) = short_card_step(cards, demand_block(demand));
    for offered in shrinking_offers(cards, |idx| short.is_none_or(|s| s == idx), step) {
        if offered.is_empty() {
            break;
        }
        let plan = HeteroPlan::calculate_with_kv_reserve(
            demand.layers,
            demand.block_bytes,
            &offered,
            &[],
            1.0,
            demand.kv_bytes_per_layer,
            demand.runtime_reserve,
        );
        let on_host = plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::Cpu));
        // A rung that moves the short card's blocks to the other cards counts as much as one
        // that sends them to the host.
        if cards_used(&plan) > 0 {
            let offers = offered
                .iter()
                .map(|(idx, free)| format!("{idx}: {:.2} GB", *free as f64 / 1e9))
                .collect::<Vec<_>>()
                .join(", ");
            let with = if on_host { " with the host" } else { "" };
            rungs.push((format!("the cards offering {offers}{with}"), plan));
        }
    }
    let host = HeteroPlan::calculate(demand.layers, demand.block_bytes, &[], &[], 1.0);
    rungs.push((HOST_RUNG.to_string(), host.clone()));
    let mut rungs: Vec<(String, HeteroPlan)> = rungs
        .into_iter()
        .map(|(name, plan)| (name, beside_host(plan, demand, accelerators)))
        .collect();
    // The host without the accelerators, for a model an accelerator refuses.
    rungs.push((HOST_ALONE_RUNG.to_string(), host));
    rungs
}

/// The rung that leaves the cards: the host, with the accelerators taking its blocks first.
const HOST_RUNG: &str = "the host";

/// The last rung: the host alone.
const HOST_ALONE_RUNG: &str = "the host alone";

/// Whether rung `name` leaves the cards, and so is tried after a failure that is not memory.
fn leaves_the_cards(name: &str) -> bool {
    name == HOST_RUNG || name == HOST_ALONE_RUNG
}

/// The plan [`load_planned`] builds first: `first_plan` with the blocks it leaves on the host
/// offered to `accelerators` first.
pub fn first_rung(
    first_plan: HeteroPlan,
    demand: &Demand,
    accelerators: &[(DeviceKind, u64)],
) -> HeteroPlan {
    beside_host(first_plan, demand, accelerators)
}

/// The plan [`load_planned`] builds when no build runs out of memory: the first rung, else the
/// first later rung the allowed backends do not refuse.
/// `None` when the allowed backends refuse every rung.
pub fn planned_rung(
    first_plan: HeteroPlan,
    demand: &Demand,
    cards: &[(usize, u64)],
    accelerators: &[(DeviceKind, u64)],
) -> Option<HeteroPlan> {
    let first = first_rung(first_plan, demand, accelerators);
    if !host_refused(&first) {
        return Some(first);
    }
    later_rungs(demand, cards, accelerators)
        .into_iter()
        .map(|(_, plan)| plan)
        .find(|plan| !host_refused(plan))
}

/// The plan [`load_placed`] builds on `cards` when no build runs out of memory.
/// `None` when the allowed backends refuse every rung.
pub fn planned_on(demand: &Demand, cards: &[(usize, u64)]) -> Option<HeteroPlan> {
    planned_rung(demand.plan(cards), demand, cards, &[])
}

/// `plan` with the blocks it leaves on the host offered to `accelerators` first, in their
/// order, each block costing its weights and its cache there.
fn beside_host(
    plan: HeteroPlan,
    demand: &Demand,
    accelerators: &[(DeviceKind, u64)],
) -> HeteroPlan {
    if accelerators.is_empty() || demand.layers == 0 {
        return plan;
    }
    let per_block = demand.block_bytes / demand.layers as u64;
    let mut segments = Vec::with_capacity(plan.segments.len());
    for seg in plan.segments {
        if !matches!(seg.kind, DeviceKind::Cpu) {
            segments.push(seg);
            continue;
        }
        let blocks = seg.num_layers();
        let host = HeteroPlan::calculate_with_kv(
            blocks,
            per_block.saturating_mul(blocks as u64),
            &[],
            accelerators,
            1.0,
            demand.kv_bytes_per_layer,
        );
        segments.extend(host.segments.into_iter().map(|s| HeteroSegment {
            layer_start: s.layer_start + seg.layer_start,
            layer_end: s.layer_end + seg.layer_start,
            ..s
        }));
    }
    HeteroPlan {
        tp_cards: None,
        segments,
        total_layers: plan.total_layers,
        host_experts_from: plan.host_experts_from,
        level: plan.level,
    }
}

/// Whether a plan leaves layers or experts on the host.
pub fn uses_host(plan: &HeteroPlan) -> bool {
    plan.host_experts_from.is_some()
        || plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::Cpu))
}

/// Whether the allowed backends forbid `plan`: it keeps work on the host and the host is not
/// one of them.
fn host_refused(plan: &HeteroPlan) -> bool {
    refuses(
        crate::gpu::backends::allows(crate::gpu::backends::Backend::Cpu),
        plan,
    )
}

fn refuses(host_allowed: bool, plan: &HeteroPlan) -> bool {
    !host_allowed && uses_host(plan)
}

/// An error a placement can raise itself, when no plan is allowed to be built.
pub trait Refusal {
    fn refusal(message: String) -> Self;
}

impl Refusal for String {
    fn refusal(message: String) -> Self {
        message
    }
}

impl Refusal for crate::tensor::Error {
    fn refusal(message: String) -> Self {
        crate::tensor::Error::msg(message)
    }
}

impl Refusal for anyhow::Error {
    fn refusal(message: String) -> Self {
        anyhow::anyhow!(message)
    }
}

/// What a refused plan reports. It reads as a memory shortage, so the ladder goes on to the
/// next rung, which may fit the cards alone.
const HOST_REFUSED: &str =
    "out of memory: the model does not fit the allowed backends, and the host is not one of them";

/// Build `what` on the plan its demand asks for, and on the next rung each time a build
/// runs out of card memory. `cards` are ranked fastest first with the bytes each offers.
pub fn load_placed<T, E: std::fmt::Display + Refusal>(
    what: &str,
    demand: &Demand,
    cards: &[(usize, u64)],
    cancelled: impl Fn() -> bool,
    build: impl FnMut(&HeteroPlan) -> Result<T, E>,
) -> Result<T, E> {
    load_planned(
        what,
        demand.plan(cards),
        demand,
        cards,
        &[],
        cancelled,
        build,
    )
}

/// [`load_placed`] from a first plan the planner made for this component, with
/// `accelerators` taking the blocks each rung leaves on the host before the host does.
pub fn load_planned<T, E: std::fmt::Display + Refusal>(
    what: &str,
    first_plan: HeteroPlan,
    demand: &Demand,
    cards: &[(usize, u64)],
    accelerators: &[(DeviceKind, u64)],
    cancelled: impl Fn() -> bool,
    mut build: impl FnMut(&HeteroPlan) -> Result<T, E>,
) -> Result<T, E> {
    // Each rung builds afresh: the formats a failed build noted are dropped.
    let start = crate::tensor::layer::held::mark();
    let block = demand_block(demand);
    let mut build = |plan: &HeteroPlan| {
        crate::tensor::layer::held::rewind(start);
        for card in cards_of(plan) {
            super::vram_manager::note_card_block(card, block);
        }
        build(plan)
    };
    let first_plan = first_rung(first_plan, demand, accelerators);
    let first = if host_refused(&first_plan) {
        E::refusal(HOST_REFUSED.to_string())
    } else {
        match build(&first_plan) {
            Ok(m) => return Ok(m),
            Err(e) => e,
        }
    };
    if cancelled() {
        return Err(first);
    }
    let mut rungs = later_rungs(demand, cards, accelerators);
    if !is_out_of_memory(&first) {
        tracing::warn!("{what}: placement failed ({first}); trying the host");
        rungs.retain(|(name, _)| leaves_the_cards(name));
    }
    let mut tried = vec![first_plan];
    let mut last_oom = is_out_of_memory(&first);
    for (name, plan) in rungs {
        if !last_oom && !leaves_the_cards(&name) {
            continue;
        }
        if tried.iter().any(|t| super::dry_plan::same_plan(t, &plan)) || host_refused(&plan) {
            continue;
        }
        tried.push(plan.clone());
        release_pools();
        tracing::warn!("{what}: retrying on {name}");
        match build(&plan) {
            Ok(m) => {
                tracing::info!("{what}: placed on {name}");
                return Ok(m);
            }
            Err(e) => {
                if cancelled() {
                    return Err(e);
                }
                tracing::warn!("{what}: {name} failed ({e})");
                last_oom = is_out_of_memory(&e);
            }
        }
    }
    Err(first)
}

/// Build a component of `layers` blocks and `bytes` resident bytes, with nothing beside the
/// blocks, through the ladder. A cancelled load stops.
pub fn load_blocks<T>(
    layers: usize,
    bytes: u64,
    cards: &[(usize, u64)],
    what: &str,
    cancel: Option<&crate::inference::serve::cancel::CancelToken>,
    build: impl Fn(&HeteroPlan) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let demand = Demand {
        layers,
        block_bytes: bytes,
        ..Demand::default()
    };
    load_placed(
        what,
        &demand,
        cards,
        || cancel.is_some_and(crate::inference::serve::cancel::CancelToken::is_cancelled),
        |plan| build(plan).map_err(|e| anyhow::anyhow!("{e:#}")),
    )
}

/// [`load_blocks`] on the cards as they are now, each keeping `reserve` free for the work a
/// request runs beside the blocks. The pressure the fleet is under is taken off.
pub fn load_blocks_reserving<T>(
    layers: usize,
    bytes: u64,
    reserve: u64,
    what: &str,
    cancel: Option<&crate::inference::serve::cancel::CancelToken>,
    build: impl Fn(&HeteroPlan) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    load_blocks(layers, bytes, &cards(reserve), what, cancel, build)
}

/// The cards a whole component is offered, in the order it takes them: those offering
/// `want`, then those offering only `need`. A card offering less is not listed.
pub fn whole_order(cards: &[(usize, u64)], need: u64, want: u64) -> Vec<(usize, u64)> {
    let want = want.max(need);
    cards
        .iter()
        .filter(|(_, free)| *free >= want)
        .chain(
            cards
                .iter()
                .filter(|(_, free)| *free >= need && *free < want),
        )
        .copied()
        .collect()
}

/// Build a component that runs whole on one device, among `cards`: on the first offering
/// `want`, else on the first offering `need`, else on the host. A card that runs out of memory
/// hands the component to the next rung. Returns the component and the device it was
/// built on.
pub fn load_whole_on<T>(
    what: &str,
    need: u64,
    want: u64,
    cards: &[(usize, u64)],
    cancel: Option<&crate::inference::serve::cancel::CancelToken>,
    mut build: impl FnMut(&Device) -> anyhow::Result<T>,
) -> anyhow::Result<(T, Device)> {
    let mut built_on = Device::Cpu;
    let built = Whole::among(need, want, cards).load(
        what,
        || cancel.is_some_and(crate::inference::serve::cancel::CancelToken::is_cancelled),
        |plan| {
            let kind = plan.segments.first().map_or(DeviceKind::Cpu, |s| s.kind);
            let device = open(kind)?;
            let built = build(&device).map_err(|e| anyhow::anyhow!("{e:#}"))?;
            built_on = device;
            Ok::<T, anyhow::Error>(built)
        },
    )?;
    Ok((built, built_on))
}

/// Run work that sits whole on one device and takes `need` bytes of card memory there: on
/// each card of `cards` offering `need`, in their order, the next one when a card runs out of
/// memory, then on the host when `host` is set. Any other failure skips the remaining cards.
/// `None` when no card offered `need` and the host was not allowed.
pub fn run_whole_on<T, E: std::fmt::Display>(
    what: &str,
    need: u64,
    cards: &[(usize, u64)],
    host: bool,
    mut work: impl FnMut(&Device) -> Result<T, E>,
) -> Option<Result<T, E>> {
    let mut last = None;
    for &(idx, _) in cards.iter().filter(|(_, free)| *free >= need) {
        let device = device_of(DeviceKind::Cuda(idx));
        if device.is_cpu() {
            continue;
        }
        match work(&device) {
            Ok(v) => return Some(Ok(v)),
            Err(e) => {
                let oom = is_out_of_memory(&e);
                tracing::warn!("{what}: CUDA:{idx} failed ({e})");
                last = Some(Err(e));
                if !oom {
                    break;
                }
                release_pools();
            }
        }
    }
    if host {
        return Some(work(&Device::Cpu));
    }
    last
}

/// Build a component of uneven stages, `weights` bytes each in forward order, packed onto the
/// cards as they are now with `reserve` kept free on each for the work a request does there.
/// `build` receives the device of every stage. A build that runs out of card memory is packed
/// again on each shrinking offer of the host-assisted rungs, the host taking what no card
/// holds, and last on the host alone. Any other failure goes straight to the host, and if that
/// fails too the first error is returned. A cancelled load stops.
pub fn load_stages<T, E: std::fmt::Display + Refusal>(
    what: &str,
    weights: &[u64],
    reserve: u64,
    mut build: impl FnMut(&[Device]) -> Result<T, E>,
) -> Result<T, E> {
    // Each rung builds afresh: the formats a failed build noted are dropped.
    let start = crate::tensor::layer::held::mark();
    let mut build = |devices: &[Device]| {
        crate::tensor::layer::held::rewind(start);
        // Each card moves off the largest stage it holds at a time.
        let mut largest: Vec<(usize, u64)> = Vec::new();
        for (device, w) in devices.iter().zip(weights) {
            if let crate::tensor::DeviceLocation::Cuda { gpu_id: card } = device.location() {
                match largest.iter_mut().find(|(c, _)| *c == card) {
                    Some(entry) => entry.1 = entry.1.max(*w),
                    None => largest.push((card, *w)),
                }
            }
        }
        for (card, w) in largest {
            super::vram_manager::note_card_block(card, w);
        }
        build(devices)
    };
    let cards = cards(reserve);
    let devices: Vec<Device> = cards
        .iter()
        .map(|(idx, _)| device_of(DeviceKind::Cuda(*idx)))
        .collect();
    let pack = |offer: &[(usize, u64)]| -> Vec<Device> {
        let budgets: Vec<u64> = cards
            .iter()
            .map(|(idx, _)| offer.iter().find(|(i, _)| i == idx).map_or(0, |(_, f)| *f))
            .collect();
        super::plan::place(weights, &budgets)
            .into_iter()
            .map(|slot| {
                slot.and_then(|d| devices.get(d).cloned())
                    .unwrap_or(Device::Cpu)
            })
            .collect()
    };
    let host = vec![Device::Cpu; weights.len()];
    let locations = |d: &[Device]| d.iter().map(Device::location).collect::<Vec<_>>();
    let first_plan = pack(&cards);
    let first = match build(&first_plan) {
        Ok(m) => return Ok(m),
        Err(e) => e,
    };
    if scoped_cancelled() {
        return Err(first);
    }
    // The cards shrink from the largest stage placed on them: a smaller step moves no stage.
    let largest = first_plan
        .iter()
        .zip(weights)
        .filter(|(d, _)| !d.is_cpu())
        .map(|(_, w)| *w)
        .max()
        .unwrap_or(0);
    let (short, step) = short_card_step(&cards, largest);
    let mut rungs: Vec<(String, Vec<Device>)> =
        shrinking_offers(&cards, |idx| short.is_none_or(|s| s == idx), step)
            .iter()
            .map(|offer| {
                let offers = offer
                    .iter()
                    .map(|(idx, free)| format!("{idx}: {:.2} GB", *free as f64 / 1e9))
                    .collect::<Vec<_>>()
                    .join(", ");
                (
                    format!("the cards offering {offers} with the host"),
                    pack(offer),
                )
            })
            .collect();
    rungs.push(("the host".to_string(), host));
    if !is_out_of_memory(&first) {
        tracing::warn!("{what}: placement failed ({first}); trying the host");
        rungs.retain(|(name, _)| name == "the host");
    }
    let mut tried = vec![locations(&first_plan)];
    let mut last_oom = is_out_of_memory(&first);
    for (name, plan) in rungs {
        if (!last_oom && name != "the host") || tried.contains(&locations(&plan)) {
            continue;
        }
        tried.push(locations(&plan));
        release_pools();
        tracing::warn!("{what}: retrying on {name}");
        match build(&plan) {
            Ok(m) => {
                tracing::info!("{what}: placed on {name}");
                return Ok(m);
            }
            Err(e) => {
                if scoped_cancelled() {
                    return Err(e);
                }
                tracing::warn!("{what}: {name} failed ({e})");
                last_oom = is_out_of_memory(&e);
            }
        }
    }
    Err(first)
}

/// Whether the load running on this thread was cancelled.
fn scoped_cancelled() -> bool {
    crate::inference::serve::cancel::scoped::bail().is_err()
}

/// The device a plan's segment runs on; a card that does not open is the host.
pub fn device_of(kind: DeviceKind) -> Device {
    match kind {
        DeviceKind::Cuda(idx) => Device::new_cuda(idx).unwrap_or(Device::Cpu),
        _ => Device::Cpu,
    }
}

/// The device each of `layers` blocks runs on under `plan`.
pub fn layer_devices(plan: &HeteroPlan, layers: usize) -> Vec<Device> {
    (0..layers)
        .map(|l| {
            plan.segments
                .iter()
                .find(|s| l >= s.layer_start && l < s.layer_end)
                .map(|s| device_of(s.kind))
                .unwrap_or(Device::Cpu)
        })
        .collect()
}

/// The device for what sits beside the blocks: the first card the plan uses, else the host.
pub fn primary_device(plan: &HeteroPlan) -> Device {
    plan.segments
        .iter()
        .find(|s| matches!(s.kind, DeviceKind::Cuda(_)))
        .map(|s| device_of(s.kind))
        .unwrap_or(Device::Cpu)
}

/// Whether a plan runs on one card with nothing on the host.
pub fn on_one_card(plan: &HeteroPlan) -> bool {
    let on_host = plan
        .segments
        .iter()
        .any(|s| matches!(s.kind, DeviceKind::Cpu));
    cards_used(plan) == 1 && !on_host
}

/// Build `what` through the ladder on the cards as they are now. A cancelled load stops.
pub fn load<T, E: std::fmt::Display + Refusal>(
    what: &str,
    demand: &Demand,
    build: impl FnMut(&HeteroPlan) -> Result<T, E>,
) -> Result<T, E> {
    load_on(what, demand, &cards(0), build)
}

/// [`load`] for a component whose stem is built on the card its first block runs on.
///
/// The stem is `stem_bytes` outside `demand.block_bytes`.
/// The first plan holds it beside the blocks on that card, with the reserve kept free.
pub fn load_with_stem<T, E: std::fmt::Display + Refusal>(
    what: &str,
    demand: &Demand,
    stem_bytes: u64,
    build: impl FnMut(&HeteroPlan) -> Result<T, E>,
) -> Result<T, E> {
    let cards = cards(0);
    let first_plan = demand.plan_with_stem(&cards, stem_bytes, demand.runtime_reserve);
    load_planned(
        what,
        first_plan,
        demand,
        &cards,
        &[],
        scoped_cancelled,
        build,
    )
}

/// Build `what` through the ladder on `cards`, as [`cards`] read them for its demand.
/// A cancelled load stops.
pub fn load_on<T, E: std::fmt::Display + Refusal>(
    what: &str,
    demand: &Demand,
    cards: &[(usize, u64)],
    build: impl FnMut(&HeteroPlan) -> Result<T, E>,
) -> Result<T, E> {
    load_placed(what, demand, cards, scoped_cancelled, build)
}

/// The demand of a component that runs whole on one device: `bytes` resident and
/// `reserve` kept free beside them for its work.
fn whole_demand(bytes: u64, reserve: u64) -> Demand {
    Demand {
        layers: 1,
        block_bytes: bytes,
        runtime_reserve: reserve,
        ..Demand::default()
    }
}

/// A component placed whole on one device: what it asks and the cards it is offered, in the
/// order it takes them.
#[derive(Debug, Clone, Default)]
pub struct Whole {
    /// One block of the component's bytes, with its reserve beside it.
    pub demand: Demand,
    /// The cards offered, each with the bytes it offers.
    pub cards: Vec<(usize, u64)>,
}

impl Whole {
    /// The component [`load_whole`] builds: `bytes` resident and `reserve` kept free beside
    /// them, on the cards as they are now.
    pub fn now(bytes: u64, reserve: u64) -> Self {
        Self {
            demand: whole_demand(bytes, reserve),
            cards: cards(0),
        }
    }

    /// The component [`load_whole_on`] builds among `cards`: `need` bytes, the cards offering
    /// `want` first.
    pub fn among(need: u64, want: u64, cards: &[(usize, u64)]) -> Self {
        Self {
            demand: Demand {
                layers: 1,
                block_bytes: need,
                ..Demand::default()
            },
            cards: whole_order(cards, need, want),
        }
    }

    /// The plan the ladder builds when no build runs out of memory.
    /// `None` when the allowed backends refuse every rung.
    pub fn planned(&self) -> Option<HeteroPlan> {
        planned_on(&self.demand, &self.cards)
    }

    /// Builds the component on the plan of its demand, through the ladder.
    pub fn load<T, E: std::fmt::Display + Refusal>(
        &self,
        what: &str,
        cancelled: impl Fn() -> bool,
        build: impl FnMut(&HeteroPlan) -> Result<T, E>,
    ) -> Result<T, E> {
        load_placed(what, &self.demand, &self.cards, cancelled, build)
    }
}

/// Build a component that runs whole on one device through the ladder: the fastest card
/// that holds it, else the host.
pub fn load_whole<T, E: std::fmt::Display + Refusal>(
    what: &str,
    bytes: u64,
    reserve: u64,
    mut build: impl FnMut(&Device) -> Result<T, E>,
) -> Result<T, E> {
    Whole::now(bytes, reserve).load(what, scoped_cancelled, |plan| build(&primary_device(plan)))
}

/// [`load_whole`] for a component that runs once per request: with more than one card it
/// takes the slowest card that holds it, leaving the fastest to what runs every step.
pub fn load_aside<T, E: std::fmt::Display + Refusal>(
    what: &str,
    bytes: u64,
    reserve: u64,
    mut build: impl FnMut(&Device) -> Result<T, E>,
) -> Result<T, E> {
    let mut cards = cards(0);
    cards.reverse();
    load_placed(
        what,
        &whole_demand(bytes, reserve),
        &cards,
        scoped_cancelled,
        |plan| build(&primary_device(plan)),
    )
}

/// Run one unit of a render; when it runs out of card memory, raise the pressure level so
/// its next placement leaves each card more room, and run it again. The unit reloads what
/// it places so the new level takes effect. Stops once the level that places on the host
/// has been tried, and at the first failure that is not out of memory.
pub fn rerun_under_pressure<T, E: std::fmt::Display>(
    what: &str,
    mut unit: impl FnMut() -> Result<T, E>,
) -> Result<T, String> {
    loop {
        match unit() {
            Ok(v) => return Ok(v),
            Err(e) if is_out_of_memory(&e) && !super::vram_manager::vram_force_cpu() => {
                release_pools();
                let level = super::vram_manager::vram_degrade();
                tracing::warn!("{what}: out of card memory; retrying at pressure level {level}");
            }
            Err(e) => return Err(format!("{what}: {e}")),
        }
    }
}

/// Run `work` at `size`, halving the size each time a card runs out of memory while it
/// stays above `floor`. For work whose transient memory follows a size it chooses, such
/// as a decode chunk or a capture arena.
pub fn halve_until_fits<T, E: std::fmt::Display>(
    what: &str,
    size: usize,
    floor: usize,
    mut work: impl FnMut(usize) -> Result<T, E>,
) -> Result<T, E> {
    let mut size = size.max(floor);
    loop {
        match work(size) {
            Err(e) if is_out_of_memory(&e) && size / 2 >= floor && size > floor => {
                size /= 2;
                release_pools();
                tracing::warn!("{what}: out of card memory; retrying at {size}");
            }
            done => return done,
        }
    }
}

/// Hands the pools' cached blocks back before the next rung measures the cards.
pub(crate) fn release_pools() {
    #[cfg(feature = "gpu")]
    crate::inference::engine::llm_engine::trim_cuda_pools();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_on(kinds: &[DeviceKind], host_experts_from: Option<usize>) -> HeteroPlan {
        let segments = kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| HeteroSegment {
                kind: *kind,
                layer_start: i,
                layer_end: i + 1,
                free_memory_bytes: 0,
            })
            .collect();
        HeteroPlan {
            segments,
            tp_cards: None,
            total_layers: kinds.len(),
            host_experts_from,
            level: Default::default(),
        }
    }

    /// A plan on the host is refused when the host is not an allowed backend.
    /// A plan on cards, or any plan when the host is allowed, is not.
    #[test]
    fn a_plan_on_the_host_is_refused_without_the_host() {
        let cards = plan_on(&[DeviceKind::Cuda(0), DeviceKind::Vulkan(0)], None);
        let host = plan_on(&[DeviceKind::Cuda(0), DeviceKind::Cpu], None);
        let experts = plan_on(&[DeviceKind::Cuda(0)], Some(0));
        assert!(!refuses(false, &cards));
        assert!(refuses(false, &host));
        assert!(refuses(false, &experts));
        assert!(!refuses(true, &host));
    }

    /// A demand offered no card is planned on the host whole, as a host plan of its layers is.
    #[test]
    fn a_demand_offered_no_card_is_planned_on_the_host() {
        for layers in [1, 2, 7] {
            let demand = Demand {
                layers,
                block_bytes: (layers as u64) << 20,
                head_bytes: 0,
                kv_bytes_per_layer: GB / 8,
                runtime_reserve: GB,
            };
            let host = HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0);
            let planned = demand.plan(&[]);
            assert!(
                super::super::dry_plan::same_plan(&planned, &host),
                "{layers}"
            );
            assert_eq!(
                kinds(&planned),
                vec![DeviceKind::Cpu.to_string()],
                "{layers}"
            );
        }
    }

    const GB: u64 = 1 << 30;

    fn demand(layers: usize, block_gb: u64) -> Demand {
        Demand {
            layers,
            block_bytes: block_gb * GB,
            ..Demand::default()
        }
    }

    fn kinds(plan: &HeteroPlan) -> Vec<String> {
        plan.segments
            .iter()
            .map(|s| format!("{}", s.kind))
            .collect()
    }

    #[test]
    fn the_first_card_keeps_more_free_than_the_others() {
        let cards = [(0, 16 * GB), (1, 4 * GB), (2, GB)];
        assert_eq!(
            keeping(&cards, 5 * GB, 2 * GB),
            vec![(0, 11 * GB), (1, 2 * GB)]
        );
        assert_eq!(keeping(&[], GB, GB), vec![]);
    }

    /// A component heavy on compute is offered the fastest card first, then the roomiest among
    /// cards of the same speed.
    #[test]
    fn the_fastest_card_is_offered_first_and_equal_cards_by_room() {
        let cards = [(0, 4 * GB), (1, 9 * GB), (2, 12 * GB), (3, 6 * GB)];
        let speed = |idx: usize| if idx == 1 { 40_000 } else { 3_000 };
        let order: Vec<usize> = ranked_by_speed(&cards, speed).iter().map(|c| c.0).collect();
        assert_eq!(order, [1, 2, 3, 0]);
        assert!(ranked_by_speed(&[], speed).is_empty());
    }

    /// A token passes through the cards in turn, so the fastest card takes as many blocks and
    /// the head as it can beside its reserve, and the sequence starts on the slower one.
    #[test]
    fn a_single_stream_fills_the_faster_card_and_starts_on_the_slower() {
        const GB: u64 = 1_000_000_000;
        let demand = Demand {
            layers: 64,
            block_bytes: 64 * 250_000_000,
            head_bytes: GB,
            kv_bytes_per_layer: 8_000_000,
            runtime_reserve: GB / 2,
        };
        let cards = [(0usize, 16 * GB), (1usize, 14 * GB)];
        let even = HeteroPlan {
            tp_cards: None,
            segments: vec![
                HeteroSegment {
                    kind: DeviceKind::Cuda(0),
                    layer_start: 0,
                    layer_end: 34,
                    free_memory_bytes: 16 * GB,
                },
                HeteroSegment {
                    kind: DeviceKind::Cuda(1),
                    layer_start: 34,
                    layer_end: 64,
                    free_memory_bytes: 14 * GB,
                },
            ],
            total_layers: 64,
            host_experts_from: None,
            level: Default::default(),
        };
        let bandwidth = |idx: usize| Some(if idx == 0 { 896.0 } else { 448.0 });
        let plan = demand.for_one_stream_by(even.clone(), &cards, bandwidth);
        assert_eq!(
            cards_of(&plan),
            vec![1, 0],
            "the sequence starts on the slower card"
        );
        let on_fast: usize = plan
            .segments
            .iter()
            .filter(|s| s.kind == DeviceKind::Cuda(0))
            .map(HeteroSegment::num_layers)
            .sum();
        assert!(
            on_fast > 34,
            "the faster card holds more than an even share: {on_fast}"
        );
        let held = on_fast as u64 * (250_000_000 + 8_000_000) + GB;
        assert!(held < 16 * GB - GB / 2, "and keeps its reserve");
        // Two cards of one speed, or no bandwidth figure: nothing to gain, nothing changed.
        let same = demand.for_one_stream_by(even.clone(), &cards, |_| Some(500.0));
        assert!(crate::inference::place::dry_plan::same_plan(&same, &even));
        let unknown = demand.for_one_stream_by(even.clone(), &cards, |_| None);
        assert!(crate::inference::place::dry_plan::same_plan(
            &unknown, &even
        ));
    }

    #[test]
    fn a_component_that_fits_one_card_is_built_once_on_it() {
        let mut tries = 0;
        let got: Result<Vec<String>, String> = load_placed(
            "t",
            &demand(10, 4),
            &[(3, 8 * GB), (5, 8 * GB)],
            || false,
            |plan| {
                tries += 1;
                Ok(kinds(plan))
            },
        );
        assert_eq!(tries, 1);
        assert_eq!(got.unwrap(), vec!["CUDA(3)".to_string()]);
    }

    #[test]
    fn out_of_memory_walks_down_to_the_host() {
        let mut seen = Vec::new();
        let got: Result<(), String> = load_placed(
            "t",
            &demand(10, 4),
            &[(0, 8 * GB), (1, 8 * GB)],
            || false,
            |plan| {
                seen.push(kinds(plan));
                if plan
                    .segments
                    .iter()
                    .all(|s| matches!(s.kind, DeviceKind::Cpu))
                {
                    Ok(())
                } else {
                    Err("cuda upload: CUDA_ERROR_OUT_OF_MEMORY".to_string())
                }
            },
        );
        assert!(got.is_ok());
        assert!(seen.len() > 2, "{seen:?}");
        assert!(seen.last().unwrap().iter().all(|k| k == "CPU"), "{seen:?}");
    }

    #[test]
    fn another_failure_goes_straight_to_the_host() {
        let mut seen = 0;
        let got: Result<(), String> = load_placed(
            "t",
            &demand(10, 4),
            &[(0, 8 * GB), (1, 8 * GB)],
            || false,
            |plan| {
                seen += 1;
                if plan
                    .segments
                    .iter()
                    .all(|s| matches!(s.kind, DeviceKind::Cpu))
                {
                    Err("missing tensor".to_string())
                } else {
                    Err("unsupported kernel".to_string())
                }
            },
        );
        assert_eq!(seen, 2);
        assert_eq!(got.unwrap_err(), "unsupported kernel");
    }

    #[test]
    fn a_cancelled_load_stops_at_once() {
        let mut seen = 0;
        let got: Result<(), String> = load_placed(
            "t",
            &demand(10, 4),
            &[(0, 8 * GB)],
            || true,
            |_| {
                seen += 1;
                Err("out of memory".to_string())
            },
        );
        assert_eq!(seen, 1);
        assert!(got.is_err());
    }

    #[test]
    fn every_spelling_of_out_of_memory_is_recognised() {
        for e in [
            "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")",
            "boom: Cuda_Error_OUT_OF_MEMORY at line 17",
            "alloc failed: out of memory",
            "[oom] kernel out on card 1",
            "cuda OOM in QCudaStorage upload",
            "CUBLAS_STATUS_ALLOC_FAILED",
            "cudnn: CUDNN_STATUS_ALLOC_FAILED",
            "workspace alloc failed",
        ] {
            assert!(is_out_of_memory(e), "{e}");
        }
    }

    #[test]
    fn other_failures_are_not_out_of_memory() {
        for e in [
            "DriverError(CUDA_ERROR_ILLEGAL_ADDRESS)",
            "shape mismatch: expected (4, 64), got (4, 32)",
            "zoom and cool hold the letters, not the word",
            "missing tensor blk.0.attn_q.weight",
        ] {
            assert!(!is_out_of_memory(e), "{e}");
        }
    }

    #[test]
    fn the_head_counts_toward_fitting_one_card() {
        let d = Demand {
            layers: 4,
            block_bytes: 6 * GB,
            head_bytes: 3 * GB,
            ..Demand::default()
        };
        assert_eq!(d.whole(), 9 * GB);
        assert_eq!(kinds(&d.plan(&[(0, 10 * GB)])), vec!["CUDA(0)".to_string()]);
        // Blocks that fit a card alone do not make it the home of the whole component.
        assert!(d.whole() > 8 * GB && d.block_bytes < 8 * GB);
    }

    #[test]
    fn a_whole_component_prefers_the_card_that_runs_it_best() {
        let cards = [(0, 3 * GB), (1, 5 * GB), (2, 9 * GB)];
        let order: Vec<usize> = whole_order(&cards, 4 * GB, 8 * GB)
            .iter()
            .map(|c| c.0)
            .collect();
        assert_eq!(order, vec![2, 1]);
        assert!(whole_order(&cards, 10 * GB, 10 * GB).is_empty());
        let order: Vec<usize> = prefer(&cards, Some(1)).iter().map(|c| c.0).collect();
        assert_eq!(order, vec![1, 0, 2]);
    }

    #[test]
    fn a_one_shot_component_is_offered_the_hot_cards_last() {
        let cards = [(0, 10 * GB), (1, 6 * GB)];
        assert_eq!(aside(&cards, &[0], 4 * GB), vec![(1, 6 * GB), (0, 6 * GB)]);
        assert_eq!(aside(&cards, &[0], u64::MAX), vec![(1, 6 * GB)]);
    }

    #[test]
    fn the_stem_is_held_on_the_card_the_spread_starts_on() {
        let d = demand(10, 10);
        // Whole when the blocks, the stem and the floor fit one card.
        assert_eq!(
            kinds(&d.plan_with_stem(&[(4, 13 * GB)], 2 * GB, 0)),
            vec!["CUDA(4)".to_string()]
        );
        // Spread otherwise, with fewer blocks on the card carrying the stem.
        let plan = d.plan_with_stem(&[(0, 8 * GB), (1, 8 * GB)], 2 * GB, 0);
        let on = |k: DeviceKind| -> usize {
            plan.segments
                .iter()
                .filter(|s| s.kind == k)
                .map(HeteroSegment::num_layers)
                .sum()
        };
        assert_eq!(on(DeviceKind::Cuda(0)) + on(DeviceKind::Cuda(1)), 10);
        assert!(
            on(DeviceKind::Cuda(0)) < on(DeviceKind::Cuda(1)),
            "{:?}",
            kinds(&plan)
        );
    }

    #[test]
    fn a_stem_goes_on_the_card_only_when_it_costs_the_blocks_nothing() {
        let d = Demand {
            runtime_reserve: GB,
            ..demand(10, 8)
        };
        let (plan, stem) = d.plan_stem_if_free(&[(0, 12 * GB)], 2 * GB);
        assert!(stem);
        assert_eq!(kinds(&plan), vec!["CUDA(0)".to_string()]);
        let (plan, stem) = d.plan_stem_if_free(&[(0, 10 * GB)], 6 * GB);
        assert!(!stem);
        assert_eq!(kinds(&plan), vec!["CUDA(0)".to_string()]);
    }

    #[test]
    fn host_blocks_go_to_an_accelerator_first() {
        let d = demand(10, 10);
        let plan = beside_host(
            HeteroPlan::forced_gpu(10, 4, 0),
            &d,
            &[(DeviceKind::OpenCL(0), 100 * GB)],
        );
        assert_eq!(
            kinds(&plan),
            vec!["CUDA(0)".to_string(), "opencl(0)".to_string()]
        );
        assert_eq!(plan.segments[1].layer_start, 4);
        assert_eq!(plan.segments[1].layer_end, 10);
    }

    /// A timed device comes before an untimed one, the faster first.
    #[test]
    fn accelerators_are_filled_fastest_first() {
        let devices = vec![
            (DeviceKind::Vulkan(0), GB),
            (DeviceKind::Vulkan(1), GB),
            (DeviceKind::Vulkan(2), GB),
        ];
        let gflops = |k: DeviceKind| match k {
            DeviceKind::Vulkan(0) => Some(40_000),
            DeviceKind::Vulkan(1) => Some(70_000),
            _ => None,
        };
        let kinds: Vec<DeviceKind> = fastest_accelerators_first(devices, gflops)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            kinds,
            [
                DeviceKind::Vulkan(1),
                DeviceKind::Vulkan(0),
                DeviceKind::Vulkan(2)
            ]
        );
    }

    /// A host block given to an accelerator is planned on that device by its own name.
    #[test]
    fn host_blocks_are_planned_on_the_accelerator_by_its_kind() {
        let plan = beside_host(
            HeteroPlan::calculate(4, 4 * GB, &[], &[], 1.0),
            &demand(4, 4),
            &[
                (DeviceKind::Vulkan(1), 100 * GB),
                (DeviceKind::Vulkan(0), 100 * GB),
            ],
        );
        assert!(plan
            .segments
            .iter()
            .all(|s| s.kind == DeviceKind::Vulkan(1)));
    }

    #[test]
    fn an_accelerator_is_offered_only_through_an_allowed_backend() {
        use crate::gpu::backends::Backend;
        let vulkan = || vec![(DeviceKind::Vulkan(0), GB), (DeviceKind::Vulkan(1), GB)];
        let opencl = || vec![(DeviceKind::OpenCL(0), GB)];
        let kinds = |allowed: &[Backend]| -> Vec<DeviceKind> {
            offered_by(|b| allowed.contains(&b), vulkan, opencl)
                .into_iter()
                .map(|(k, _)| k)
                .collect()
        };
        assert_eq!(
            kinds(&[Backend::Vulkan, Backend::Cpu]),
            [DeviceKind::Vulkan(0), DeviceKind::Vulkan(1)]
        );
        assert_eq!(
            kinds(&[Backend::OpenCl, Backend::Cpu]),
            [DeviceKind::OpenCL(0)]
        );
        assert_eq!(
            kinds(&[Backend::Vulkan, Backend::OpenCl]),
            [
                DeviceKind::Vulkan(0),
                DeviceKind::Vulkan(1),
                DeviceKind::OpenCL(0)
            ]
        );
        assert!(kinds(&[Backend::Cuda, Backend::Cpu]).is_empty());
    }

    #[test]
    fn host_blocks_go_to_the_vulkan_device_that_holds_them() {
        let d = Demand {
            kv_bytes_per_layer: GB / 2,
            ..demand(10, 10)
        };
        // Each block costs 1.5 GB there: the first device holds 2 of the 6, the second the rest.
        let plan = beside_host(
            HeteroPlan::forced_gpu(10, 4, 0),
            &d,
            &[
                (DeviceKind::Vulkan(2), 3 * GB),
                (DeviceKind::Vulkan(0), 100 * GB),
            ],
        );
        assert_eq!(
            kinds(&plan),
            vec![
                "CUDA(0)".to_string(),
                "vulkan(2)".to_string(),
                "vulkan(0)".to_string()
            ]
        );
        assert_eq!(
            (plan.segments[1].layer_start, plan.segments[1].layer_end),
            (4, 6)
        );
        assert_eq!(
            (plan.segments[2].layer_start, plan.segments[2].layer_end),
            (6, 10)
        );
    }

    /// A model the accelerator refuses is placed on the host alone.
    #[test]
    fn a_model_an_accelerator_refuses_runs_on_the_host_alone() {
        let d = demand(4, 1);
        let mut seen = Vec::new();
        let got: Result<Vec<String>, String> = load_planned(
            "t",
            HeteroPlan::forced_gpu(4, 0, 0),
            &d,
            &[],
            &[(DeviceKind::Vulkan(0), 100 * GB)],
            || false,
            |plan| {
                seen.push(kinds(plan));
                if plan
                    .segments
                    .iter()
                    .any(|s| matches!(s.kind, DeviceKind::Vulkan(_)))
                {
                    Err("the Vulkan layers do not run a recurrent mixer".to_string())
                } else {
                    Ok(kinds(plan))
                }
            },
        );
        assert_eq!(got, Ok(vec!["CPU".to_string()]));
        assert_eq!(
            seen,
            vec![vec!["vulkan(0)".to_string()], vec!["CPU".to_string()]]
        );
    }

    #[test]
    fn a_rung_that_repeats_a_tried_plan_is_skipped() {
        let mut seen = Vec::new();
        let _: Result<(), String> = load_placed(
            "t",
            &demand(1, 1),
            &[(0, 8 * GB)],
            || false,
            |plan| {
                seen.push(kinds(plan));
                Err("out of memory".to_string())
            },
        );
        assert_eq!(
            seen,
            vec![vec!["CUDA(0)".to_string()], vec!["CPU".to_string()]]
        );
    }

    #[test]
    fn a_size_halves_after_each_exhaustion_down_to_its_floor() {
        let mut tried = Vec::new();
        let got: Result<usize, String> = halve_until_fits("t", 64, 16, |size| {
            tried.push(size);
            if size > 16 {
                Err("[oom] alloc".to_string())
            } else {
                Ok(size)
            }
        });
        assert_eq!(got.unwrap(), 16);
        assert_eq!(tried, vec![64, 32, 16]);
        let mut n = 0;
        let got: Result<(), String> = halve_until_fits("t", 64, 16, |_| {
            n += 1;
            Err("bad shape".to_string())
        });
        assert!(got.is_err());
        assert_eq!(n, 1);
    }

    #[test]
    fn whole_work_no_card_offers_room_for_runs_on_the_host_only_when_allowed() {
        let cards = [(0, GB)];
        let ran: Option<Result<bool, String>> =
            run_whole_on("t", 2 * GB, &cards, true, |d| Ok(d.is_cpu()));
        assert_eq!(ran, Some(Ok(true)));
        let ran: Option<Result<bool, String>> =
            run_whole_on("t", 2 * GB, &cards, false, |d| Ok(d.is_cpu()));
        assert_eq!(ran, None);
    }

    #[test]
    fn a_component_asking_for_more_than_any_card_runs_on_the_host() {
        let d = whole_demand(8 * GB, GB);
        let plan = d.plan(&[(0, 4 * GB)]);
        assert!(matches!(primary_device(&plan), Device::Cpu));
        assert!(!on_one_card(&plan));
        assert!(layer_devices(&plan, 1)
            .iter()
            .all(|d| matches!(d, Device::Cpu)));
        assert_eq!(
            kinds(&d.plan(&[(0, 4 * GB), (1, 10 * GB)])),
            vec!["CUDA(1)".to_string()]
        );
    }

    /// The plan a whole component reports is the plan its load builds on, card or host.
    #[test]
    fn a_whole_component_reports_the_plan_its_load_builds_on() {
        let whole = Whole::among(2 * GB, 3 * GB, &[(0, GB), (1, 4 * GB)]);
        assert_eq!(
            whole.cards,
            vec![(1, 4 * GB)],
            "a card short of the need is left out"
        );
        let mut built: Option<HeteroPlan> = None;
        let got: Result<(), String> = whole.load(
            "t",
            || false,
            |plan| {
                built = Some(plan.clone());
                Ok(())
            },
        );
        assert!(got.is_ok());
        let planned = whole.planned().expect("the host is allowed");
        assert_eq!(kinds(&planned), vec!["CUDA(1)".to_string()]);
        assert!(super::super::dry_plan::same_plan(
            &planned,
            &built.expect("the load built")
        ));
        let none = Whole::among(2 * GB, 2 * GB, &[]);
        assert!(matches!(
            primary_device(&none.planned().unwrap()),
            Device::Cpu
        ));
    }
}
