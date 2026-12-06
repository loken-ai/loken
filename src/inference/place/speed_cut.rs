//! The cut of a mixture's layers across cards when its routed experts live in host memory and each
//! card keeps a cache of the experts of its own layers.
//!
//! A token crosses the cards in turn, and so does a prompt read layer by layer.
//! A step costs the time each card spends on its own layers, added up.
//! A layer on a card costs the longer of its reads over the card's memory rate and its products
//! over the card's product rate.
//! A routed expert missing from a card's cache costs its copy over the card's link to the host.
//! A card caches as many experts of each of its layers as its room beside the layers holds.
//! The routing profile gives the share of a layer's routes its most routed experts take.
//! The host holds every routed expert in locked pages, so a missed expert costs its copy alone.
//! A host that cannot lock them all reads missed experts from the file, at a rate not measured:
//! the layers then keep the memory cut.
//!
//! The cut minimises the time of a decoded token plus the time of a prompt, each over its time on
//! the memory cut.
//! It is taken only when neither is predicted slower.

use super::layer_executor::{DeviceKind, HeteroPlan, HeteroSegment};

/// What a card does in a microsecond.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardSpeed {
    /// Bytes of its own memory it reads.
    pub read_bytes_per_us: f64,
    /// Floating point operations of a matrix product.
    pub flops_per_us: f64,
    /// Bytes its link to the host carries.
    pub link_bytes_per_us: f64,
}

impl CardSpeed {
    /// Whether every rate is a positive number.
    fn known(&self) -> bool {
        [
            self.read_bytes_per_us,
            self.flops_per_us,
            self.link_bytes_per_us,
        ]
        .iter()
        .all(|r| r.is_finite() && *r > 0.0)
    }
}

/// A card as the cut sees it.
#[derive(Debug, Clone, Copy)]
pub struct CutCard {
    pub index: usize,
    /// Bytes the card offers.
    pub free: u64,
    /// Bytes the layers and the cache of experts may take: `free` less the runtime reserve.
    pub budget: u64,
    pub speed: CardSpeed,
}

/// A mixture's stack as the cut sees it.
#[derive(Debug, Clone, Copy)]
pub struct CutStack<'a> {
    /// Each layer's dense bytes and the bytes of all its routed experts.
    pub layers: &'a [(u64, u64)],
    /// Cache bytes each layer adds on its card.
    pub kv_bytes_per_layer: u64,
    /// Bytes of the output head, on the card of the last layer.
    pub head_bytes: u64,
    /// Routed experts of a layer.
    pub experts: usize,
    /// Experts a row routes to.
    pub used: usize,
    /// Floating point operations one row costs through one layer.
    pub row_flops: f64,
    /// Rows of a prompt read layer by layer.
    pub prompt_rows: usize,
    /// For each layer, the share of its routes its `s` most routed experts take, `s` from 0 to
    /// `experts`.
    pub hits: &'a [Vec<f64>],
    /// Bytes the expert tier holds on each card beside its cache.
    pub staged_bytes: u64,
    /// Whether the host holds every routed expert in locked pages.
    pub host_locks_experts: bool,
}

/// Microseconds of a decoded token and of a prompt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepUs {
    pub token: f64,
    pub prompt: f64,
}

impl std::ops::Add for StepUs {
    type Output = StepUs;
    fn add(self, o: StepUs) -> StepUs {
        StepUs {
            token: self.token + o.token,
            prompt: self.prompt + o.prompt,
        }
    }
}

/// Bytes the expert tier holds on a card for the experts of a wide batch to pass through, the
/// widest layer's experts taking `widest_layer` bytes: 2 layers at once.
pub fn staged_bytes(widest_layer: u64) -> u64 {
    2 * widest_layer
}

/// The share of a layer's routes its `s` most routed experts take, for `s` from 0 to the
/// experts `counts` holds.
/// A layer without a count shares its routes evenly.
pub fn hits_from_counts(counts: &[u32]) -> Vec<f64> {
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let n = counts.len();
    if total == 0 {
        return (0..=n).map(|s| s as f64 / n.max(1) as f64).collect();
    }
    let mut sorted = counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut out = Vec::with_capacity(n + 1);
    let mut sum = 0u64;
    out.push(0.0);
    for c in sorted {
        sum += u64::from(c);
        out.push(sum as f64 / total as f64);
    }
    out
}

impl CutStack<'_> {
    /// Bytes of one routed expert of layer `l`.
    fn expert_bytes(&self, l: usize) -> f64 {
        self.layers[l].1 as f64 / self.experts.max(1) as f64
    }

    /// Distinct experts `rows` rows route to in a layer, each row choosing `used` of them evenly.
    fn touched(&self, rows: usize) -> f64 {
        let n = self.experts.max(1) as f64;
        let rows = rows.min(i32::MAX as usize) as i32;
        n * (1.0 - (1.0 - (self.used as f64 / n).min(1.0)).powi(rows))
    }

    /// Experts of each of the layers `[from, to)` a card caches in `room` bytes: one slot in every
    /// layer at a time, as the tier gives them.
    fn slots(&self, room: u64, from: usize, to: usize) -> usize {
        let one: f64 = (from..to).map(|l| self.expert_bytes(l)).sum();
        if one <= 0.0 {
            return self.experts;
        }
        ((room as f64 / one) as usize).min(self.experts)
    }

    /// The share of layer `l`'s routes its `s` most routed experts take.
    fn hit(&self, l: usize, s: usize) -> f64 {
        self.hits
            .get(l)
            .and_then(|h| h.get(s))
            .copied()
            .unwrap_or(s as f64 / self.experts.max(1) as f64)
    }

    /// Microseconds `card` spends on the layers `[from, to)`, `last` when it holds the head too.
    /// `None` when the layers, the head and the tier's rooms do not fit its budget.
    pub fn on_card(&self, card: &CutCard, from: usize, to: usize, last: bool) -> Option<StepUs> {
        let held: u64 = (from..to)
            .map(|l| self.layers[l].0.saturating_add(self.kv_bytes_per_layer))
            .fold(0u64, u64::saturating_add)
            .saturating_add(if last { self.head_bytes } else { 0 });
        if held.saturating_add(self.staged_bytes) > card.budget {
            return None;
        }
        // A decode takes the slots a prompt lends back: the cache then reaches past the budget.
        let token_slots = self.slots(card.free.saturating_sub(held), from, to);
        let prompt_slots = self.slots(card.budget - held - self.staged_bytes, from, to);
        let sp = card.speed;
        let n = self.experts.max(1) as f64;
        let used = self.used as f64;
        let rows = self.prompt_rows.max(1) as f64;
        let touched = self.touched(self.prompt_rows.max(1));
        let mut out = StepUs {
            token: 0.0,
            prompt: 0.0,
        };
        for l in from..to {
            let dense = self.layers[l].0 as f64;
            let e = self.expert_bytes(l);
            out.token += (dense + used * e) / sp.read_bytes_per_us
                + (1.0 - self.hit(l, token_slots)) * used * e / sp.link_bytes_per_us;
            let read = (dense + touched * e) / sp.read_bytes_per_us;
            let product = rows * self.row_flops / sp.flops_per_us;
            // A prompt read layer by layer copies each missing expert it routes to once.
            let missing = touched * (1.0 - prompt_slots as f64 / n);
            out.prompt += read.max(product) + missing * e / sp.link_bytes_per_us;
        }
        Some(out)
    }

    /// Experts of each of the layers `[from, to)` `card` caches while a prompt is read: beside
    /// the layers, their cache, the head when `last`, the tier's rooms and `beside` bytes.
    /// `None` when those do not fit its budget.
    pub fn slots_beside(
        &self,
        card: &CutCard,
        from: usize,
        to: usize,
        last: bool,
        beside: u64,
    ) -> Option<usize> {
        let held: u64 = (from..to)
            .map(|l| self.layers[l].0.saturating_add(self.kv_bytes_per_layer))
            .fold(0u64, u64::saturating_add)
            .saturating_add(if last { self.head_bytes } else { 0 })
            .saturating_add(self.staged_bytes)
            .saturating_add(beside);
        let room = card.budget.checked_sub(held)?;
        Some(self.slots(room, from, to))
    }

    /// Microseconds of the layers cut `counts` over `cards`, in order.
    /// `None` when a card's layers do not fit it.
    pub fn time_of(&self, cards: &[CutCard], counts: &[usize]) -> Option<StepUs> {
        let last = counts.iter().rposition(|&c| c > 0)?;
        let mut from = 0;
        let mut total = StepUs {
            token: 0.0,
            prompt: 0.0,
        };
        for (k, (card, &c)) in cards.iter().zip(counts).enumerate() {
            if c == 0 {
                continue;
            }
            total = total + self.on_card(card, from, from + c, k == last)?;
            from += c;
        }
        Some(total)
    }
}

/// A cut of the first cards up to a layer: its time and where it came from.
#[derive(Debug, Clone, Copy)]
struct Partial {
    time: StepUs,
    /// Layer the last card's layers start at.
    from: usize,
    /// Index of the partial cut of the cards before it, in their front at `from`.
    parent: usize,
}

/// Partial cuts no other is faster than for both a token and a prompt.
fn pareto(mut v: Vec<Partial>) -> Vec<Partial> {
    v.sort_by(|a, b| {
        a.time
            .token
            .total_cmp(&b.time.token)
            .then(a.time.prompt.total_cmp(&b.time.prompt))
    });
    let mut out: Vec<Partial> = Vec::with_capacity(v.len());
    for p in v {
        if out.last().is_none_or(|q| p.time.prompt < q.time.prompt) {
            out.push(p);
        }
    }
    out
}

/// The layer counts per card, in `cards` order, that minimise the time of a token plus the time
/// of a prompt, each over its time on `today`, with neither slower than on `today`, and the
/// times on `today` and on the cut.
/// Every card `today` uses keeps at least one layer, and no other card takes one.
/// `None` when `today` does not fit the cards as the stack prices them, or no cut is faster.
pub fn cut(
    stack: &CutStack,
    cards: &[CutCard],
    today: &[usize],
) -> Option<(Vec<usize>, StepUs, StepUs)> {
    let n = stack.layers.len();
    if cards.len() != today.len()
        || today.iter().sum::<usize>() != n
        || !cards.iter().all(|c| c.speed.known())
    {
        return None;
    }
    let base = stack.time_of(cards, today)?;
    if base.token <= 0.0 || base.prompt <= 0.0 {
        return None;
    }
    let active: Vec<usize> = (0..cards.len()).filter(|&k| today[k] > 0).collect();
    let m = active.len();
    if m < 2 {
        return None;
    }
    // fronts[k][j]: cuts of the first k + 1 active cards over the layers [0, j).
    let mut fronts: Vec<Vec<Vec<Partial>>> = vec![vec![Vec::new(); n + 1]; m];
    for (k, &card) in active.iter().enumerate() {
        let last = k + 1 == m;
        // Each later card keeps one layer at least.
        let ends = (k + 1)..=(n - (m - 1 - k));
        for j in ends {
            if last && j != n {
                continue;
            }
            let mut found = Vec::new();
            if k == 0 {
                if let Some(t) = stack.on_card(&cards[card], 0, j, last) {
                    found.push(Partial {
                        time: t,
                        from: 0,
                        parent: 0,
                    });
                }
            } else {
                for i in k..j {
                    if fronts[k - 1][i].is_empty() {
                        continue;
                    }
                    let Some(t) = stack.on_card(&cards[card], i, j, last) else {
                        continue;
                    };
                    for (p, prev) in fronts[k - 1][i].iter().enumerate() {
                        found.push(Partial {
                            time: prev.time + t,
                            from: i,
                            parent: p,
                        });
                    }
                }
            }
            fronts[k][j] = pareto(found);
        }
    }
    let score = |t: StepUs| t.token / base.token + t.prompt / base.prompt;
    let (best, chosen) = fronts[m - 1][n]
        .iter()
        .enumerate()
        .filter(|(_, p)| p.time.token <= base.token && p.time.prompt <= base.prompt)
        .min_by(|a, b| score(a.1.time).total_cmp(&score(b.1.time)))?;
    if score(chosen.time) >= 2.0 {
        return None;
    }
    // Back from the last card to the first.
    let mut counts = vec![0usize; cards.len()];
    let (mut j, mut idx) = (n, best);
    for k in (0..m).rev() {
        let p = fronts[k][j][idx];
        counts[active[k]] = j - p.from;
        j = p.from;
        idx = p.parent;
    }
    (counts != today).then_some((counts, base, chosen.time))
}

/// `plan`, which cuts every layer over cards and keeps every routed expert in host memory,
/// cut again by the cards' speeds with [`cut`].
/// `cards` gives each card's offered bytes, `reserve` what each keeps for a request's work, and
/// `speed` each card's speeds.
/// `plan` comes back unchanged for any other plan, when a card's speed is not known, or when no
/// cut is predicted faster.
pub fn by_speed(
    plan: &HeteroPlan,
    stack: &CutStack,
    cards: &[(usize, u64)],
    reserve: u64,
    speed: impl Fn(usize) -> Option<CardSpeed>,
) -> HeteroPlan {
    let whole_on_cards = plan.tp_cards.is_none()
        && plan.host_experts_from == Some(0)
        && plan.total_layers == stack.layers.len()
        && plan
            .segments
            .iter()
            .all(|s| matches!(s.kind, DeviceKind::Cuda(_)));
    if !whole_on_cards || plan.segments.len() < 2 {
        return plan.clone();
    }
    if !stack.host_locks_experts {
        tracing::info!(
            "layers stay cut by memory: the host cannot lock every routed expert, and a missed expert read from the file has no measured rate"
        );
        return plan.clone();
    }
    let mut cut_cards = Vec::with_capacity(plan.segments.len());
    for s in &plan.segments {
        let DeviceKind::Cuda(index) = s.kind else {
            return plan.clone();
        };
        if cut_cards.iter().any(|c: &CutCard| c.index == index) {
            return plan.clone();
        }
        let Some(free) = cards.iter().find(|c| c.0 == index).map(|c| c.1) else {
            return plan.clone();
        };
        let Some(sp) = speed(index) else {
            tracing::info!("layers stay cut by memory: card {index} has no measured speed");
            return plan.clone();
        };
        cut_cards.push(CutCard {
            index,
            free,
            budget: free.saturating_sub(reserve),
            speed: sp,
        });
    }
    let today: Vec<usize> = plan.segments.iter().map(|s| s.num_layers()).collect();
    let Some((counts, before, after)) = cut(stack, &cut_cards, &today) else {
        return plan.clone();
    };
    let mut segments = Vec::with_capacity(counts.len());
    let mut from = 0;
    for (s, c) in plan.segments.iter().zip(&counts) {
        segments.push(HeteroSegment {
            layer_start: from,
            layer_end: from + c,
            ..s.clone()
        });
        from += c;
    }
    let out = HeteroPlan {
        segments,
        ..plan.clone()
    };
    tracing::info!(
        "layers cut by the cards' speeds: {} instead of {}; predicted {:.0} us a token instead of {:.0}, {:.1} ms a prompt of {} rows instead of {:.1}",
        layout(&out),
        layout(plan),
        after.token,
        before.token,
        after.prompt / 1e3,
        stack.prompt_rows,
        before.prompt / 1e3,
    );
    out
}

/// The plan's segments as `device:start-end`.
fn layout(plan: &HeteroPlan) -> String {
    plan.segments
        .iter()
        .map(|s| format!("{}:{}-{}", s.kind, s.layer_start, s.layer_end))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    /// A card of 16 GB with a 2 GB reserve, `x` times the read, product and link rates of the
    /// slowest card.
    fn card(index: usize, x: f64) -> CutCard {
        CutCard {
            index,
            free: 16 * GB,
            budget: 14 * GB,
            speed: CardSpeed {
                read_bytes_per_us: 400e3 * x,
                flops_per_us: 40e6 * x,
                link_bytes_per_us: 30e3,
            },
        }
    }

    /// 48 layers of 0.1 GB dense and 0.5 GB of 64 experts, of which a row routes to 4, with a
    /// routing where the first experts take most routes.
    fn toy(layers: &[(u64, u64)], hits: &[Vec<f64>]) -> CutStack<'static> {
        let layers: &'static [(u64, u64)] = Box::leak(layers.to_vec().into_boxed_slice());
        let hits: &'static [Vec<f64>] = Box::leak(hits.to_vec().into_boxed_slice());
        CutStack {
            layers,
            kv_bytes_per_layer: GB / 100,
            head_bytes: GB / 2,
            experts: 64,
            used: 4,
            row_flops: 2e8,
            prompt_rows: 4096,
            hits,
            staged_bytes: staged_bytes(GB / 2),
            host_locks_experts: true,
        }
    }

    fn skewed() -> Vec<f64> {
        let counts: Vec<u32> = (0..64u32).map(|i| 1000 / (i + 1)).collect();
        hits_from_counts(&counts)
    }

    fn plan_of(counts: &[usize]) -> HeteroPlan {
        let mut from = 0;
        let segments = counts
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let s = HeteroSegment {
                    kind: DeviceKind::Cuda(i),
                    layer_start: from,
                    layer_end: from + c,
                    free_memory_bytes: 14 * GB,
                };
                from += c;
                s
            })
            .collect();
        HeteroPlan {
            tp_cards: None,
            segments,
            total_layers: from,
            host_experts_from: Some(0),
            level: Default::default(),
        }
    }

    /// A card twice as fast as the other takes more layers, as far as its memory allows, and the
    /// cut is predicted faster for a token and for a prompt.
    #[test]
    fn the_faster_card_takes_more_layers() {
        let stack = toy(&[(GB / 10, GB / 2); 48], &vec![skewed(); 48]);
        let cards = [card(0, 2.0), card(1, 1.0)];
        let (counts, before, after) = cut(&stack, &cards, &[24, 24]).expect("a faster cut");
        assert!(counts[0] > 24, "{counts:?}");
        assert_eq!(counts.iter().sum::<usize>(), 48);
        assert!(after.token <= before.token && after.prompt <= before.prompt);
        assert!(after.token + after.prompt < before.token + before.prompt);
        // Every card keeps the tier's rooms beside its layers.
        assert!(stack.time_of(&cards, &counts).is_some());
        // The plan carries the cut, each card keeping its budget.
        let cuts = [(0, 16 * GB), (1, 16 * GB)];
        let speeds = |i: usize| Some(cards[i].speed);
        let replanned = by_speed(&plan_of(&[24, 24]), &stack, &cuts, 2 * GB, speeds);
        assert_eq!(replanned.segments[0].num_layers(), counts[0]);
        assert_eq!(replanned.segments[1].layer_end, 48);
        assert_eq!(replanned.segments[0].free_memory_bytes, 14 * GB);
        assert_eq!(replanned.host_experts_from, Some(0));
    }

    /// Cards of the same speed keep the even cut.
    #[test]
    fn cards_of_one_speed_keep_the_even_cut() {
        let stack = toy(&[(GB / 10, GB / 2); 48], &vec![skewed(); 48]);
        let cards = [card(0, 1.0), card(1, 1.0)];
        assert!(cut(&stack, &cards, &[24, 24]).is_none());
        let speeds = |i: usize| Some(cards[i].speed);
        let cuts = [(0, 16 * GB), (1, 16 * GB)];
        let plan = plan_of(&[24, 24]);
        let same = by_speed(&plan, &stack, &cuts, 2 * GB, speeds);
        assert_eq!(layout(&same), layout(&plan));
    }

    /// A card whose speed is not known keeps the memory cut.
    #[test]
    fn an_unknown_speed_keeps_the_memory_cut() {
        let stack = toy(&[(GB / 10, GB / 2); 48], &vec![skewed(); 48]);
        let cards = [card(0, 2.0), card(1, 1.0)];
        let cuts = [(0, 16 * GB), (1, 16 * GB)];
        let plan = plan_of(&[24, 24]);
        let speeds = |i: usize| (i == 0).then_some(cards[0].speed);
        assert_eq!(
            layout(&by_speed(&plan, &stack, &cuts, 2 * GB, speeds)),
            layout(&plan)
        );
    }

    /// A stack whose experts the cards cannot cache well loses more routes on the fast card than
    /// its speed wins: the fast card takes fewer extra layers than when the cache holds most.
    #[test]
    fn a_thin_cache_holds_the_cut_back() {
        let roomy = toy(&[(GB / 10, GB / 4); 48], &vec![skewed(); 48]);
        let thin = toy(&[(GB / 10, GB); 48], &vec![skewed(); 48]);
        let cards = [card(0, 2.0), card(1, 1.0)];
        let roomy_fast = cut(&roomy, &cards, &[24, 24]).map_or(24, |c| c.0[0]);
        let thin_fast = cut(&thin, &cards, &[24, 24]).map_or(24, |c| c.0[0]);
        assert!(roomy_fast > 24);
        assert!(thin_fast <= roomy_fast, "{thin_fast} > {roomy_fast}");
    }

    /// A host that cannot lock every routed expert keeps the memory cut.
    #[test]
    fn experts_read_from_the_file_keep_the_memory_cut() {
        let stack = CutStack {
            host_locks_experts: false,
            ..toy(&[(GB / 10, GB / 2); 48], &vec![skewed(); 48])
        };
        let cards = [card(0, 2.0), card(1, 1.0)];
        let cuts = [(0, 16 * GB), (1, 16 * GB)];
        let plan = plan_of(&[24, 24]);
        let speeds = |i: usize| Some(cards[i].speed);
        assert_eq!(
            layout(&by_speed(&plan, &stack, &cuts, 2 * GB, speeds)),
            layout(&plan)
        );
    }

    /// The most routed experts come first in the shares, and a layer without counts shares evenly.
    #[test]
    fn the_shares_follow_the_counts() {
        let h = hits_from_counts(&[1, 3, 0, 4]);
        assert_eq!(h, vec![0.0, 0.5, 0.875, 1.0, 1.0]);
        assert_eq!(hits_from_counts(&[0, 0]), vec![0.0, 0.5, 1.0]);
    }

    /// Three cards of unequal speeds are cut too, each keeping a layer.
    #[test]
    fn three_cards_are_cut_by_speed() {
        let stack = toy(&[(GB / 10, GB / 2); 48], &vec![skewed(); 48]);
        let cards = [card(0, 1.0), card(1, 3.0), card(2, 1.0)];
        let (counts, _, _) = cut(&stack, &cards, &[16, 16, 16]).expect("a faster cut");
        assert!(
            counts[1] > 16 && counts.iter().all(|&c| c > 0),
            "{counts:?}"
        );
    }
}
