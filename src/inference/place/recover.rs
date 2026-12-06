//! Recovery after a component has been placed: a size that shrinks until it fits, and a
//! request that ran out of card memory freeing what can be freed before it runs again.
//!
//! A request walks the same pressure rungs as the load ladder: each re-plan moves the
//! component further off the cards, the last one onto the host. Every bound here comes from
//! those rungs or from the sizes the caller offers.

use super::ladder::is_out_of_memory;

/// The words the error of a KV cache that could not grow on a card carries, whatever wraps it.
pub const CACHE_GROWTH: &str = "KV cache growth";

/// Whether `err` is a KV cache that ran out of card memory while it grew.
/// A smaller work size frees no room for it: the cache needs room of its own, or fewer layers
/// on its card.
pub fn is_cache_growth<E: std::fmt::Display + ?Sized>(err: &E) -> bool {
    is_out_of_memory(err) && err.to_string().contains(CACHE_GROWTH)
}

/// The words the error of a card that ran out of memory carries when another card of the model
/// has the room that card would keep back at its next placement.
pub const CARD_SHORT: &str = "another card has room";

/// Whether `err` is a failure that a new placement answers, not a smaller size: a KV cache that
/// could not grow, or a card that ran out while another card of the model has room.
pub fn needs_placement<E: std::fmt::Display + ?Sized>(err: &E) -> bool {
    let s = err.to_string();
    is_out_of_memory(err) && (s.contains(CACHE_GROWTH) || s.contains(CARD_SHORT))
}

/// Whether card `card` that lacked `lacked` gives its layers to a card with `other_free` bytes
/// free.
/// That card holds what the short card keeps back at its next placement, beside `work`, the work
/// it runs itself when its own layers take the same forward.
pub fn moves_off(card: usize, lacked: Option<u64>, other_free: u64, work: u64) -> bool {
    other_free >= super::vram_manager::card_pressure_step(card, lacked).saturating_add(work)
}

/// What a card that ran out of memory lacks for work that needed `need` bytes there, once
/// `reclaim` has handed the card's pool back and `free` reads the card; `None` when the card
/// then holds the need.
pub fn lacks_after_reclaim(
    need: u64,
    reclaim: impl FnOnce(),
    free: impl FnOnce() -> u64,
) -> Option<u64> {
    reclaim();
    let free = free();
    (free < need).then(|| need - free)
}

/// The card among `others`, each with its free bytes, that takes the layers of card `short`,
/// which ran out of memory, and its free bytes; `None` when a smaller size answers the failure.
///
/// Work that noted its `need` on the short card is judged with the card's pool handed back by
/// `reclaim`, the card then read by `free`.
/// A card that then holds the need had the room the work asked for: the work runs smaller.
/// A card that lacks part of it notes that part through `note_lacked`.
/// The layers move to the first other card that holds the step the short card keeps back at its
/// next placement, sized from what it lacked, `lacked` without a need.
/// That card also holds the need for its own layers: a card with less runs short in its turn.
#[allow(clippy::too_many_arguments)]
pub fn placement_for_short_card(
    short: usize,
    need: Option<u64>,
    lacked: Option<u64>,
    others: &[(usize, u64)],
    reclaim: impl FnOnce(),
    free: impl FnOnce() -> u64,
    note_lacked: impl FnOnce(u64),
) -> Option<(usize, u64)> {
    let work = need.unwrap_or(0);
    let lacked = match need {
        Some(need) => {
            let Some(lacked) = lacks_after_reclaim(need, reclaim, free) else {
                tracing::info!(
                    "card {short} holds the {} MB the work needed once its pool is handed back: \
                     the work runs at a smaller size",
                    need >> 20
                );
                return None;
            };
            note_lacked(lacked);
            Some(lacked)
        }
        None => lacked,
    };
    others
        .iter()
        .copied()
        .find(|&(card, free)| card != short && moves_off(short, lacked, free, work))
}

/// The error of `err`, an out-of-memory failure of a model on `cards` (one bit per ordinal),
/// marked for a new placement when the card that ran out is one of them, lacks room with its
/// pool handed back, and another card holds what it keeps back at its next placement; `None`
/// otherwise.
pub fn card_short_elsewhere(cards: u64, err: &dyn std::fmt::Display) -> Option<String> {
    if !is_out_of_memory(err) || needs_placement(err) {
        return None;
    }
    let short = super::vram_manager::last_oom_card()?;
    let on = |card: usize| card < u64::BITS as usize && cards >> card & 1 == 1;
    if !on(short) {
        return None;
    }
    let gpus = super::device_probe::probe_cuda_gpus();
    let others: Vec<(usize, u64)> = gpus
        .iter()
        .filter(|g| g.index != short && on(g.index))
        .filter_map(|g| super::vram_manager::free_on(g.index).map(|free| (g.index, free)))
        .collect();
    let (other, free) = placement_for_short_card(
        short,
        super::vram_manager::card_need(short),
        super::vram_manager::card_shortfall(short),
        &others,
        || super::vram_manager::reclaim_card(short),
        || super::vram_manager::free_on(short).unwrap_or(0),
        |lacked| super::vram_manager::note_card_shortfall(short, lacked),
    )?;
    Some(format!(
        "{err}; card {short} is short while card {other} has {} MB free: {CARD_SHORT}",
        free >> 20
    ))
}

/// Whether `err` is a forward's work that ran out of card memory: an out-of-memory error other
/// than a KV cache growth.
pub fn is_work_out_of_memory<E: std::fmt::Display + ?Sized>(err: &E) -> bool {
    is_out_of_memory(err) && !is_cache_growth(err)
}

/// The error of a KV cache that could not grow by `bytes` on card `card`, from the allocation
/// error `err`.
///
/// The card is noted as the one that ran out, with what the growth lacked there.
/// The request's re-plan then makes that card keep that much more back.
pub fn cache_growth_failed(card: usize, bytes: u64, err: &dyn std::fmt::Display) -> String {
    let free = super::vram_manager::free_on(card).unwrap_or(0);
    let lacked = bytes.saturating_sub(free);
    super::vram_manager::note_card_oom(card);
    super::vram_manager::note_card_shortfall(card, lacked);
    format!(
        "{CACHE_GROWTH} on card {card}: {} MB more needed, {} MB short ({err})",
        bytes >> 20,
        lacked >> 20
    )
}

/// The card a KV cache could not grow on, read from the error [`cache_growth_failed`] made.
pub fn growth_card<E: std::fmt::Display + ?Sized>(err: &E) -> Option<usize> {
    if !is_cache_growth(err) {
        return None;
    }
    let s = err.to_string();
    let at = s.find(CACHE_GROWTH)? + CACHE_GROWTH.len();
    let rest = s[at..].strip_prefix(" on card ")?;
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..digits].parse().ok()
}

/// How many of the copies `held`, each its bytes in the order they are given back, cover
/// `lack`: the fewest from the first, at least one.
/// `None` when they all hold less than `lack`: none is given back.
pub fn copies_covering(held: &[u64], lack: u64) -> Option<usize> {
    let mut given = 0u64;
    for (n, bytes) in held.iter().enumerate() {
        given = given.saturating_add(*bytes);
        if given >= lack.max(1) {
            return Some(n + 1);
        }
    }
    None
}

/// Runs `grow`, a KV cache growth of `state`, and each time the cache cannot grow on a card has
/// `give_room` free card memory there that holds copies of host data, then runs it again.
///
/// `lacked(card)` is what the failed growth lacked on that card.
/// `give_room(state, card, lacked)` frees at least `lacked` bytes there and answers true.
/// It frees nothing and answers false when it holds less than that.
/// Every true answer frees memory it held: the walk ends once it holds too little.
/// The growth error then goes to the caller, whose model is placed again.
pub fn grow_with_room<S: ?Sized, T, E: std::fmt::Display>(
    state: &mut S,
    mut grow: impl FnMut(&mut S) -> Result<T, E>,
    mut lacked: impl FnMut(usize) -> u64,
    mut give_room: impl FnMut(&mut S, usize, u64) -> bool,
) -> Result<T, E> {
    loop {
        let err = match grow(state) {
            Err(e) if is_cache_growth(&e) => e,
            done => return done,
        };
        let Some(card) = growth_card(&err) else {
            return Err(err);
        };
        let lack = lacked(card);
        if !give_room(state, card, lack) {
            return Err(err);
        }
        tracing::info!(
            "{err}; card {card} gave back {} MB of its copies of host data, the cache grows again",
            lack >> 20
        );
    }
}

/// Runs `attempt` at `first`, and each time it runs out of card memory at the next size
/// `smaller` offers, until it offers none. Once the sizes are spent, `make_room` may free
/// memory held elsewhere, once, and the last size runs again when it did. Returns the
/// outcome with the size it ran at; any other failure ends the walk at once.
///
/// A failure that a new placement answers skips the smaller sizes and goes to the caller: a
/// KV cache that could not grow, or a card short while another card of the model has room.
pub fn shrink_on_oom<T, E: std::fmt::Display>(
    what: &str,
    first: usize,
    mut smaller: impl FnMut(usize) -> Option<usize>,
    mut make_room: impl FnMut(usize) -> bool,
    mut attempt: impl FnMut(usize) -> Result<T, E>,
) -> Result<(T, usize), E> {
    let mut size = first;
    let mut asked_for_room = false;
    loop {
        match attempt(size) {
            Ok(v) => return Ok((v, size)),
            Err(e) if !is_out_of_memory(&e) => return Err(e),
            Err(e) if needs_placement(&e) => {
                tracing::warn!(
                    "{what}: out of memory at {size} ({e}); the model is placed again rather than \
                     run at a smaller size; {}",
                    super::device_probe::card_memory_report()
                );
                return Err(e);
            }
            Err(e) => match smaller(size) {
                Some(next) if next < size => {
                    tracing::warn!(
                        "{what}: out of memory at {size} ({e}); retrying at {next}; {}",
                        super::device_probe::card_memory_report()
                    );
                    size = next;
                }
                _ if !asked_for_room && make_room(size) => {
                    asked_for_room = true;
                    tracing::warn!("{what}: out of memory at {size} ({e}); freed room, retrying");
                }
                _ => return Err(e),
            },
        }
    }
}

/// Makes the `bytes` a request is about to allocate beside its resident weights visible to
/// every other owner's placement for as long as the returned lease lives.
pub fn hold_scratch(owner: &str, bytes: u64) -> super::vram_manager::DemandLease {
    super::vram_manager::declare_demand(owner, bytes)
}

/// One request's escalation of the placement pressure of its owner, until its placement leaves
/// every card. Dropping it takes back the rungs it raised.
#[derive(Debug, Default)]
pub struct Pressure {
    /// Whose placements the rungs move: the media engines' shared owner by default.
    owner: String,
    raised: u64,
    /// The bytes each card was made to keep back, taken back when the request ends.
    cards: Vec<(usize, u64)>,
}

impl Pressure {
    /// An escalation of the media engines' shared pressure.
    pub fn new() -> Self {
        Self::of(super::vram_manager::SHARED)
    }

    /// An escalation of the pressure of `owner`, which moves `owner`'s placements alone.
    pub fn of(owner: &str) -> Self {
        Self {
            owner: owner.to_string(),
            raised: 0,
            cards: Vec::new(),
        }
    }

    /// Raises the pressure one rung for `what`, which ran out of memory with `err`, and
    /// returns the level now in force; `None` once this request has reached the host rung.
    pub fn raise(&mut self, what: &str, err: &dyn std::fmt::Display) -> Option<u64> {
        if self.spent() {
            return None;
        }
        self.raised += 1;
        let level = super::vram_manager::degrade_for(&self.owner);
        tracing::warn!(
            "{what}: out of memory ({err}); re-planning further off the cards at pressure {level}"
        );
        Some(level)
    }

    /// Makes card `card`, which ran out of memory, keep more back, and returns whether it may:
    /// the raises end once one would leave the card without the model's layers.
    pub fn raise_card(&mut self, what: &str, card: usize, err: &dyn std::fmt::Display) -> bool {
        let added = super::vram_manager::raise_card_pressure_for(&self.owner, card);
        if added == 0 {
            tracing::warn!(
                "{what}: card {card} out of memory ({err}); keeping more free there would leave it \
                 without the model's layers"
            );
            return false;
        }
        self.cards.push((card, added));
        tracing::warn!(
            "{what}: card {card} out of memory ({err}); re-planning with {:.2} GB more kept free there and the other cards unchanged",
            added as f64 / 1e9
        );
        true
    }

    /// Keeps what the cards were made to keep back past the end of the request: the placement
    /// they gave served it, and the next placement of the owner starts from it.
    pub fn keep_cards(&mut self) {
        if !self.cards.is_empty() {
            tracing::info!(
                "{}: the cards that ran out keep what they were made to keep back for later loads",
                self.owner
            );
        }
        self.cards.clear();
    }

    /// Whether this request has walked every rung: the pressure of its owner leaves every card.
    pub fn spent(&self) -> bool {
        self.raised > 0 && super::vram_manager::force_cpu_for(&self.owner)
    }
}

impl Drop for Pressure {
    fn drop(&mut self) {
        for &(card, bytes) in &self.cards {
            super::vram_manager::lower_card_pressure_for(&self.owner, card, bytes);
        }
        super::vram_manager::degrade_lower_for(&self.owner, self.raised);
    }
}

/// Runs a request, and each time it runs out of card memory frees what can be freed and
/// runs it again: the pools first, then what other models keep for their later requests,
/// then idle residents one at a time, then the request's own component re-placed one
/// pressure rung further off the cards, down to the host.
///
/// `oom` names the out-of-memory message of an outcome, `release` hands the pools back,
/// `evict_idle` unloads one idle resident and returns the bytes it freed, and `replan`
/// re-places the component at the given level, returning the outcome to stop with when it
/// cannot. The outcome of the last rung is returned whatever it is.
///
/// A flagged outcome is dropped before the next await: one that carries a `Box<dyn Error>`
/// is not `Send`, and holding it across the await would make the caller's future non-`Send`.
///
/// The pressure it raises is the media engines' shared pressure; [`retry_on_oom_for`] raises
/// a model's own.
pub async fn retry_on_oom<T, A, AF, O, R, E, EF, P, PF>(
    what: &str,
    attempt: A,
    oom: O,
    release: R,
    evict_idle: E,
    replan: P,
) -> T
where
    A: FnMut() -> AF,
    AF: std::future::Future<Output = T>,
    O: Fn(&T) -> Option<String>,
    R: Fn(),
    E: FnMut() -> EF,
    EF: std::future::Future<Output = u64>,
    P: FnMut(u64, String) -> PF,
    PF: std::future::Future<Output = Option<T>>,
{
    retry_on_oom_for(
        super::vram_manager::SHARED,
        what,
        attempt,
        oom,
        release,
        evict_idle,
        replan,
    )
    .await
}

/// [`retry_on_oom`] for a model that owns its pressure: the rungs it raises move the
/// placements of `owner` alone, and the other models' room is asked for in its name.
#[allow(clippy::too_many_arguments)]
pub async fn retry_on_oom_for<T, A, AF, O, R, E, EF, P, PF>(
    owner: &str,
    what: &str,
    mut attempt: A,
    oom: O,
    release: R,
    evict_idle: E,
    replan: P,
) -> T
where
    A: FnMut() -> AF,
    AF: std::future::Future<Output = T>,
    O: Fn(&T) -> Option<String>,
    R: Fn(),
    E: FnMut() -> EF,
    EF: std::future::Future<Output = u64>,
    P: FnMut(u64, String) -> PF,
    PF: std::future::Future<Output = Option<T>>,
{
    let message = {
        let outcome = attempt().await;
        match oom(&outcome) {
            None => return outcome,
            Some(message) => message,
        }
    };
    retry_on_oom_after(
        owner, what, message, attempt, oom, release, evict_idle, replan,
    )
    .await
}

/// [`retry_on_oom_for`] for a request that already ran out of card memory with `message`: the
/// walk starts at the step after the first attempt.
#[allow(clippy::too_many_arguments)]
pub async fn retry_on_oom_after<T, A, AF, O, R, E, EF, P, PF>(
    owner: &str,
    what: &str,
    message: String,
    attempt: A,
    oom: O,
    release: R,
    evict_idle: E,
    replan: P,
) -> T
where
    A: FnMut() -> AF,
    AF: std::future::Future<Output = T>,
    O: Fn(&T) -> Option<String>,
    R: Fn(),
    E: FnMut() -> EF,
    EF: std::future::Future<Output = u64>,
    P: FnMut(u64, String) -> PF,
    PF: std::future::Future<Output = Option<T>>,
{
    walk_after(
        super::reclaim::give_back_all,
        || super::vram_manager::take_oom_card_for(owner),
        owner,
        what,
        message,
        attempt,
        oom,
        release,
        evict_idle,
        replan,
    )
    .await
}

/// The walk of [`retry_on_oom_after`], with `give_back` asking the other holders for what
/// they keep: true when anything was given back.
/// `take_oom_card` takes the card `owner` ran out of memory on since it was last read.
#[allow(clippy::too_many_arguments)]
async fn walk_after<T, G, C, A, AF, O, R, E, EF, P, PF>(
    give_back: G,
    take_oom_card: C,
    owner: &str,
    what: &str,
    mut message: String,
    mut attempt: A,
    oom: O,
    release: R,
    mut evict_idle: E,
    mut replan: P,
) -> T
where
    G: Fn(&str) -> bool,
    C: Fn() -> Option<usize>,
    A: FnMut() -> AF,
    AF: std::future::Future<Output = T>,
    O: Fn(&T) -> Option<String>,
    R: Fn(),
    E: FnMut() -> EF,
    EF: std::future::Future<Output = u64>,
    P: FnMut(u64, String) -> PF,
    PF: std::future::Future<Output = Option<T>>,
{
    // A failure that a new placement answers is not retried with the pools alone: a retry
    // would read the whole prompt again into the same placement.
    if !needs_placement(&message) {
        tracing::warn!("{what}: out of memory ({message}); returning the pools and retrying");
        release();
        message = {
            let outcome = attempt().await;
            match oom(&outcome) {
                None => return outcome,
                Some(message) => message,
            }
        };
    }
    // What other models keep for their later requests goes before any of them is unloaded.
    if give_back(owner) {
        release();
        message = {
            let outcome = attempt().await;
            match oom(&outcome) {
                None => return outcome,
                Some(message) => message,
            }
        };
        tracing::warn!("{what}: still out of memory after the other models gave back their room");
    }
    while evict_idle().await > 0 {
        release();
        message = {
            let outcome = attempt().await;
            match oom(&outcome) {
                None => return outcome,
                Some(message) => message,
            }
        };
        tracing::warn!("{what}: still out of memory after unloading an idle resident");
    }
    let mut pressure = Pressure::of(owner);
    // The card that ran out keeps more back first, the others unchanged: the blocks that leave
    // it go to a card with room, or to the host only for what no card holds.
    // A request raises one card once.
    // A request that runs out again after that placement walks the rungs that move it further
    // off every card, each offering the cards less than the one before.
    if let Some(card) = take_oom_card() {
        // The card's free bytes are read with the pools handed back.
        release();
        if pressure.raise_card(what, card, &message) {
            if let Some(stop) = replan(
                super::vram_manager::degrade_level_for(owner),
                message.clone(),
            )
            .await
            {
                return stop;
            }
            message = {
                let outcome = attempt().await;
                match oom(&outcome) {
                    Some(message) => message,
                    None => {
                        pressure.keep_cards();
                        return outcome;
                    }
                }
            };
            // The rungs that follow raise every card: the note of the card that ran out is spent.
            take_oom_card();
        }
    }
    while let Some(level) = pressure.raise(what, &message) {
        release();
        if let Some(stop) = replan(level, message.clone()).await {
            return stop;
        }
        message = {
            let outcome = attempt().await;
            match oom(&outcome) {
                // The cards keep their margins whatever rung let the request finish.
                None => {
                    pressure.keep_cards();
                    return outcome;
                }
                Some(message) if !pressure.spent() => message,
                Some(_) => return outcome,
            }
        };
    }
    release();
    let outcome = attempt().await;
    if oom(&outcome).is_none() {
        pressure.keep_cards();
    }
    outcome
}

/// [`retry_on_oom`] for a request whose outcome is a `Result`: its error is the message.
pub fn oom_message<T, E: std::fmt::Display>(outcome: &Result<T, E>) -> Option<String> {
    match outcome {
        Err(e) if is_out_of_memory(e) => Some(e.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_size_halves_until_it_fits() {
        let mut tried = Vec::new();
        let got: Result<(usize, usize), String> = shrink_on_oom(
            "t",
            512,
            |s| (s > 32).then(|| (s / 2).max(32)),
            |_| false,
            |s| {
                tried.push(s);
                if s <= 128 {
                    Ok(s)
                } else {
                    Err("[oom] cuda alloc".to_string())
                }
            },
        );
        assert_eq!(got.unwrap(), (128, 128));
        assert_eq!(tried, vec![512, 256, 128]);
    }

    #[test]
    fn room_is_asked_for_once_at_the_floor() {
        let asked = Cell::new(0);
        let mut tries = 0;
        let got: Result<((), usize), String> = shrink_on_oom(
            "t",
            64,
            |s| (s > 32).then_some(32),
            |_| {
                asked.set(asked.get() + 1);
                true
            },
            |_| {
                tries += 1;
                Err("out of memory".to_string())
            },
        );
        assert!(got.is_err());
        assert_eq!(asked.get(), 1);
        assert_eq!(tries, 3);
    }

    /// A size that cannot shrink runs once more after room is made, and the second out of
    /// memory ends the walk.
    #[test]
    fn a_size_that_cannot_shrink_runs_once_more_after_room_is_made() {
        for fails in [1, 2] {
            let asked = Cell::new(0);
            let mut tries = 0;
            let got: Result<(usize, usize), String> = shrink_on_oom(
                "t",
                64,
                |_| None,
                |_| {
                    asked.set(asked.get() + 1);
                    true
                },
                |s| {
                    tries += 1;
                    if tries > fails {
                        Ok(s)
                    } else {
                        Err("out of memory".to_string())
                    }
                },
            );
            assert_eq!(asked.get(), 1, "{fails}");
            assert_eq!(tries, 2, "{fails}");
            assert_eq!(got.is_ok(), fails == 1, "{fails}");
        }
    }

    #[test]
    fn another_failure_does_not_shrink() {
        let mut tries = 0;
        let got: Result<((), usize), String> = shrink_on_oom(
            "t",
            64,
            |s| Some(s / 2),
            |_| true,
            |_| {
                tries += 1;
                Err("shape mismatch".to_string())
            },
        );
        assert_eq!(got.unwrap_err(), "shape mismatch");
        assert_eq!(tries, 1);
    }

    /// Replays `outcomes` in order, `true` standing for an out-of-memory attempt, with `idle`
    /// residents to evict and re-plans that succeed while `replans_ok` lasts; returns the
    /// attempt that ended the walk, the evictions asked for and the re-plans run.
    fn run(outcomes: &[bool], idle: u64, replans_ok: u64) -> (usize, u64, u64) {
        run_with("out of memory", outcomes, idle, replans_ok)
    }

    /// Re-plans that run while a walk raises the pressure to the host from any first notch.
    /// A pressure of `u64::BITS` rungs keeps back all a card can hold.
    const EVERY_RUNG: u64 = u64::BITS as u64;

    /// A pressure owner that no other walk of the process uses.
    fn walk_owner() -> String {
        static WALKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = WALKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        format!("recover-walk-{n}")
    }

    /// [`run`] with every out-of-memory attempt failing with `message`.
    fn run_with(message: &str, outcomes: &[bool], idle: u64, replans_ok: u64) -> (usize, u64, u64) {
        let attempts = Cell::new(0usize);
        let evictions = Cell::new(0u64);
        let replans = Cell::new(0u64);
        let attempt = || {
            let n = attempts.get();
            attempts.set(n + 1);
            std::future::ready((n, outcomes.get(n).copied().unwrap_or(true)))
        };
        let oom = |&(_, is_oom): &(usize, bool)| is_oom.then(|| message.to_string());
        let first = futures::executor::block_on(attempt());
        let Some(first_message) = oom(&first) else {
            return (first.0, 0, 0);
        };
        // No holder gives anything back: the cards of the machine are not read.
        // No card ran out: the card noted by another test of the process is left to it.
        // The walk raises the pressure of an owner of its own: no other walk moves its rungs.
        let ended = futures::executor::block_on(walk_after(
            |_| false,
            || None,
            &walk_owner(),
            "t",
            first_message,
            attempt,
            oom,
            || {},
            || {
                let n = evictions.get();
                evictions.set(n + 1);
                std::future::ready(u64::from(n < idle))
            },
            |_, _| {
                replans.set(replans.get() + 1);
                std::future::ready((replans.get() > replans_ok).then_some((usize::MAX, true)))
            },
        ));
        (ended.0, evictions.get(), replans.get())
    }

    #[test]
    fn a_request_that_fits_runs_once() {
        assert_eq!(run(&[false], 3, 9), (0, 0, 0));
    }

    #[test]
    fn the_pools_come_back_before_anything_is_evicted() {
        assert_eq!(run(&[true, false], 3, 9), (1, 0, 0));
    }

    #[test]
    fn idle_residents_go_before_the_request_is_replanned() {
        assert_eq!(run(&[true, true, false], 3, 9), (2, 1, 0));
        assert_eq!(run(&[true, true, true, false], 3, 9), (3, 2, 0));
    }

    #[test]
    fn the_replan_walks_every_rung_and_stops_at_the_host() {
        let (ended, evictions, replans) = run(&[], 0, EVERY_RUNG);
        assert_eq!(evictions, 1);
        assert!(replans >= 1);
        assert_eq!(ended, 1 + replans as usize);
    }

    #[test]
    fn a_replan_that_fails_ends_the_walk() {
        assert_eq!(run(&[], 0, 0).0, usize::MAX);
    }

    /// The error of a KV cache that could not grow on a card.
    fn growth_error() -> String {
        format!(
            "quantised KV append: {CACHE_GROWTH} on card 0: 143 MB more needed, 89 MB short \
             (alloc_zeros: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\"))"
        )
    }

    /// Only an out-of-memory error that names a cache growth is one.
    #[test]
    fn a_cache_growth_is_told_from_the_work_of_a_forward() {
        assert!(is_cache_growth(&growth_error()));
        assert!(!is_work_out_of_memory(&growth_error()));
        let work = "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")";
        assert!(!is_cache_growth(work));
        assert!(is_work_out_of_memory(work));
        assert!(!is_cache_growth(&format!("{CACHE_GROWTH}: shape mismatch")));
    }

    /// The error of a card short while another card of the model has room.
    fn short_error() -> String {
        format!(
            "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\"); card 0 is short \
             while card 1 has 4642 MB free: {CARD_SHORT}"
        )
    }

    /// A failure that a new placement answers runs once: no smaller size, no room asked for.
    #[test]
    fn a_failure_for_a_new_placement_runs_once() {
        for error in [growth_error(), short_error()] {
            let asked = Cell::new(0);
            let mut tried = Vec::new();
            let got: Result<(usize, usize), String> = shrink_on_oom(
                "t",
                2048,
                |s| (s > 32).then(|| (s / 2).max(32)),
                |_| {
                    asked.set(asked.get() + 1);
                    true
                },
                |s| {
                    tried.push(s);
                    Err(error.clone())
                },
            );
            assert_eq!(got.unwrap_err(), error);
            assert_eq!(tried, vec![2048]);
            assert_eq!(asked.get(), 0);
        }
    }

    /// The first shortage of the qwen4exp conversation: a forward of 512 rows needed 546 MB of
    /// card 0, which read 50 MB free while its pool cached 2170 MB, and card 1 had 1696 MB free.
    /// The pool is handed back before the card is judged: the card then holds the need, and the
    /// forward runs smaller rather than the model being placed again.
    /// A card that lacks the need with its pool handed back gives its layers away, and notes what
    /// it lacked then.
    #[test]
    fn a_shortage_the_pool_covers_is_reclaimed_rather_than_placed_again() {
        const MB: u64 = 1 << 20;
        const SHORT: usize = 7_500;
        super::super::vram_manager::note_card_block(SHORT, 628 * MB);
        let others = [(1, 1696 * MB)];
        for (cached, moves) in [(2170 * MB, false), (100 * MB, true)] {
            let free = Cell::new(50 * MB);
            let reclaimed = Cell::new(false);
            let noted = Cell::new(None);
            let got = placement_for_short_card(
                SHORT,
                Some(546 * MB),
                Some(496 * MB),
                &others,
                || {
                    reclaimed.set(true);
                    free.set(free.get() + cached);
                },
                || free.get(),
                |lacked| noted.set(Some(lacked)),
            );
            assert!(reclaimed.get(), "the pool is handed back first");
            assert_eq!(got.is_some(), moves, "{} MB cached", cached >> 20);
            match moves {
                true => {
                    assert_eq!(got, Some((1, 1696 * MB)));
                    assert_eq!(noted.get(), Some(396 * MB));
                }
                false => assert_eq!(noted.get(), None),
            }
        }
        // Without a noted need, the card is judged by what it lacked.
        let got = placement_for_short_card(
            SHORT,
            None,
            Some(496 * MB),
            &others,
            || panic!("nothing to judge the reclaim by"),
            || 0,
            |_| panic!("nothing to note"),
        );
        assert_eq!(got, Some((1, 1696 * MB)));
    }

    /// A short card gives its layers away when another card holds the step its next placement
    /// keeps back: what it lacked and one block of the component placed there.
    #[test]
    fn a_short_card_moves_off_when_another_holds_its_step() {
        const GB: u64 = 1 << 30;
        const SHORT: usize = 7_400;
        super::super::vram_manager::note_card_block(SHORT, GB);
        assert!(moves_off(SHORT, Some(300 << 20), 4 * GB, 0));
        assert!(moves_off(SHORT, None, GB, 0));
        assert!(!moves_off(SHORT, None, GB - 1, 0));
        assert!(!moves_off(SHORT, Some(5 * GB), 4 * GB, 0));
        // The card that takes the layers also runs the work of its own layers.
        assert!(moves_off(SHORT, None, 2 * GB, GB));
        assert!(!moves_off(SHORT, None, 2 * GB - 1, GB));
    }

    /// A forward needs 1134 MB of card 0, and card 1 has 1448 MB free.
    /// Card 1 holds the step card 0 keeps back, but not that step and its own forward of the
    /// same rows: the forward runs smaller rather than the model being placed again.
    /// A card with room for both takes the layers.
    #[test]
    fn a_card_takes_the_layers_only_beside_its_own_work() {
        const MB: u64 = 1 << 20;
        const SHORT: usize = 7_501;
        super::super::vram_manager::note_card_block(SHORT, 302 * MB);
        let need = 1134 * MB;
        for (other, moves) in [(1448 * MB, false), (1024 * MB + need, true)] {
            let noted = Cell::new(None);
            let got = placement_for_short_card(
                SHORT,
                Some(need),
                None,
                &[(1, other)],
                || {},
                || 412 * MB,
                |lacked| noted.set(Some(lacked)),
            );
            assert_eq!(noted.get(), Some(need - 412 * MB));
            assert_eq!(got.is_some(), moves, "card 1 with {} MB free", other >> 20);
        }
    }

    /// Only an out-of-memory error marked for a new placement is one.
    #[test]
    fn a_new_placement_is_told_from_a_smaller_size() {
        assert!(needs_placement(&growth_error()));
        assert!(needs_placement(&short_error()));
        assert!(!needs_placement(
            "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
        ));
        assert!(!needs_placement(&format!("shape mismatch: {CARD_SHORT}")));
    }

    /// An error marked already, or no out-of-memory error, is not marked again.
    #[test]
    fn a_marked_error_is_not_marked_again() {
        assert_eq!(card_short_elsewhere(u64::MAX, &short_error()), None);
        assert_eq!(card_short_elsewhere(u64::MAX, &growth_error()), None);
        assert_eq!(card_short_elsewhere(u64::MAX, &"shape mismatch"), None);
    }

    /// A request whose failure a new placement answers skips the retry with the pools alone:
    /// the next attempt follows a step that frees room or moves layers.
    #[test]
    fn a_failure_for_a_new_placement_skips_the_retry_with_the_pools_alone() {
        let marked = short_error();
        assert_eq!(run_with(&marked, &[true, false], 3, 9), (1, 1, 0));
        assert_eq!(run_with(&marked, &[true, false], 0, 9), (1, 1, 1));
        let (ended, evictions, replans) = run_with(&marked, &[], 0, EVERY_RUNG);
        assert_eq!(evictions, 1);
        assert!(replans >= 1);
        assert_eq!(ended, replans as usize);
    }

    /// A card whose KV cache grows by `need` bytes beside `free` bytes, and the copies of host
    /// experts its cache holds, each its bytes, the coldest first.
    struct CardWithCopies {
        free: u64,
        need: u64,
        copies: Vec<u64>,
        grown: bool,
    }

    const MB: u64 = 1 << 20;

    impl CardWithCopies {
        fn grow(&mut self) -> Result<(), String> {
            if self.free < self.need {
                return Err(format!(
                    "quantised KV append: {CACHE_GROWTH} on card 1: {} MB more needed, {} MB \
                     short (alloc_zeros: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\"))",
                    self.need / MB,
                    (self.need - self.free) / MB
                ));
            }
            self.free -= self.need;
            self.grown = true;
            Ok(())
        }

        fn give_room(&mut self, card: usize, lack: u64) -> bool {
            assert_eq!(
                card, 1,
                "the card the cache could not grow on gives the room"
            );
            let Some(n) = copies_covering(&self.copies, lack) else {
                return false;
            };
            self.free += self.copies.drain(..n).sum::<u64>();
            true
        }

        fn grow_with_room(&mut self) -> Result<(), String> {
            let lack = self.need.saturating_sub(self.free);
            grow_with_room(self, Self::grow, |_| lack, Self::give_room)
        }
    }

    /// The card a growth error names is read back from it.
    #[test]
    fn a_growth_error_names_its_card() {
        assert_eq!(growth_card(&growth_error()), Some(0));
        assert_eq!(
            growth_card(&format!("{CACHE_GROWTH}: shape mismatch")),
            None
        );
        assert_eq!(growth_card(&short_error()), None);
    }

    /// The fewest copies from the coldest that cover the lack are given back, and none when all
    /// of them cover less.
    #[test]
    fn the_coldest_copies_that_cover_the_lack_are_given_back() {
        assert_eq!(copies_covering(&[64, 64, 64], 100), Some(2));
        assert_eq!(copies_covering(&[64, 64, 64], 128), Some(2));
        assert_eq!(copies_covering(&[64, 64, 64], 0), Some(1));
        assert_eq!(copies_covering(&[64, 64, 64], 193), None);
        assert_eq!(copies_covering(&[], 0), None);
    }

    /// A cache short by less than the expert copies on its card hold grows once the coldest of
    /// them are given back, with no error a new placement answers.
    #[test]
    fn a_growth_short_by_less_than_the_copies_grows_after_they_are_given_back() {
        let mut card = CardWithCopies {
            free: 100 * MB,
            need: 256 * MB,
            copies: vec![64 * MB; 4],
            grown: false,
        };
        assert_eq!(card.grow_with_room(), Ok(()));
        assert!(card.grown);
        assert_eq!(card.copies, vec![64 * MB], "the 3 coldest copies went");
        assert_eq!(card.free, 100 * MB + 3 * 64 * MB - 256 * MB);
    }

    /// A cache short by more than the expert copies on its card hold keeps the growth error,
    /// which a new placement answers, and the copies stay.
    #[test]
    fn a_growth_short_by_more_than_the_copies_still_needs_a_placement() {
        let mut card = CardWithCopies {
            free: 100 * MB,
            need: 256 * MB,
            copies: vec![64 * MB; 2],
            grown: false,
        };
        let err = card.grow_with_room().unwrap_err();
        assert!(needs_placement(&err));
        assert!(!card.grown);
        assert_eq!(
            card.copies,
            vec![64 * MB; 2],
            "no copy was given for nothing"
        );
    }

    /// A growth that still fails after the room was given asks for more, and ends with its
    /// error once the copies cover too little.
    #[test]
    fn a_growth_asks_again_until_the_copies_cover_too_little() {
        let mut card = CardWithCopies {
            free: 100 * MB,
            need: 256 * MB,
            copies: vec![200 * MB, 64 * MB],
            grown: false,
        };
        let mut lacks = vec![156 * MB, 100 * MB];
        let err = grow_with_room(
            &mut card,
            |c| {
                // The room given never reaches the allocation, as in a fragmented pool.
                c.free = 100 * MB;
                c.grow()
            },
            |_| lacks.remove(0),
            CardWithCopies::give_room,
        )
        .unwrap_err();
        assert!(needs_placement(&err));
        assert_eq!(
            card.copies,
            vec![64 * MB],
            "the second lack found too little"
        );
    }
}

#[cfg(test)]
mod card_pressure_tests {
    use super::Pressure;
    use crate::inference::place::vram_manager as vm;
    use std::cell::Cell;

    /// A card's own pressure is raised for it alone and taken back when the request ends.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_card_that_ran_out_keeps_more_back_until_the_request_ends() {
        const CARD: usize = 7_000;
        let before = vm::card_pressure(CARD);
        {
            let mut pressure = Pressure::new();
            assert!(pressure.raise_card("test", CARD, &"oom"));
            assert!(vm::card_pressure(CARD) > before);
            assert_eq!(vm::card_pressure(CARD + 1), 0);
            for _ in 0..3 {
                assert!(pressure.raise_card("test", CARD, &"oom"));
            }
        }
        assert_eq!(vm::card_pressure(CARD), before);
    }

    /// Each raise of a card adds what the failed prefill lacked there and one block of the
    /// component placed there: 4 raises keep back 4 steps, never a doubling of what the card kept
    /// back.
    #[test]
    fn raises_add_what_each_failure_lacked() {
        const GB: u64 = 1 << 30;
        const CARD: usize = 7_600;
        vm::note_card_block(CARD, GB);
        let mut kept = 0;
        for _ in 0..4 {
            kept += vm::card_pressure_step(CARD, Some(2 * GB));
        }
        assert_eq!(kept, 12 * GB);
        assert_eq!(
            vm::card_pressure_step(CARD, Some(300 << 20)),
            GB + (300 << 20)
        );
        assert_eq!(vm::card_pressure_step(CARD, None), GB);
    }

    /// A raise that would make a card keep back all the model holds on it is refused: the card
    /// keeps some of the model's layers.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_raise_never_empties_the_card() {
        const GB: u64 = 1 << 30;
        assert!(vm::raise_leaves_the_card_used(4 * GB, GB, 14 * GB));
        assert!(!vm::raise_leaves_the_card_used(8 * GB, 9 * GB, 14 * GB));
        assert!(
            !vm::raise_leaves_the_card_used(0, GB, 0),
            "a card the model does not use"
        );
    }

    /// The shortfall noted for a card is what its next raise adds, once.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_noted_shortfall_is_taken_once() {
        const CARD: usize = 7_300;
        vm::note_card_shortfall(CARD, 123);
        vm::note_card_shortfall(CARD, 456);
        assert_eq!(vm::take_card_shortfall(CARD), Some(456));
        assert_eq!(vm::take_card_shortfall(CARD), None);
    }

    /// A request that a card's raise let finish leaves the raise in force for the owner's later
    /// placements; one that ends without that keeps nothing.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_raise_that_served_its_request_stays_for_the_next_load() {
        const CARD: usize = 7_100;
        let owner = "card-pressure-kept";
        {
            let mut pressure = Pressure::of(owner);
            assert!(pressure.raise_card("test", CARD, &"oom"));
        }
        assert_eq!(
            vm::card_pressure_for(owner, CARD),
            0,
            "a request that gave up"
        );
        let kept = {
            let mut pressure = Pressure::of(owner);
            assert!(pressure.raise_card("test", CARD, &"oom"));
            let raised = vm::card_pressure_for(owner, CARD);
            pressure.keep_cards();
            raised
        };
        assert!(kept > 0);
        assert_eq!(vm::card_pressure_for(owner, CARD), kept);
        vm::lower_card_pressure_for(owner, CARD, kept);
    }

    /// The qwen4exp conversation ran short on card 0, and on card 1 after card 0 was made to
    /// keep more back: card 0 is raised once, and the shortage after that placement walks the
    /// rungs that move the model further off every card, until one lets the request finish.
    /// No placement raises a card again for the same request.
    /// Card 0 keeps its margin for the owner's later loads.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_request_raises_one_card_once_then_walks_the_rungs() {
        const FIRST: usize = 7_200;
        const OTHER: usize = 7_201;
        let owner = "card-margins-on-two-cards";
        let marked = "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\"); card \
                      7200 is short while card 7201 has 4642 MB free: another card has room";
        // The card each attempt runs out on, `None` for the attempt that finishes: the first
        // attempt, the one after the card's raise, then the one after a rung.
        let script = [Some(FIRST), Some(OTHER), None];
        let attempts = Cell::new(0usize);
        // The levels the placements were made at.
        let replans = std::cell::RefCell::new(Vec::new());
        let ended = futures::executor::block_on(super::retry_on_oom_for(
            owner,
            "test",
            || {
                let n = attempts.get();
                attempts.set(n + 1);
                let card = script.get(n).copied().flatten();
                if let Some(card) = card {
                    vm::note_card_oom(card);
                }
                std::future::ready(card)
            },
            |card| card.map(|_| marked.to_string()),
            || {},
            || std::future::ready(0),
            |level, _| {
                replans.borrow_mut().push(level);
                std::future::ready(None)
            },
        ));
        assert_eq!(ended, None, "the request finished");
        assert_eq!(attempts.get(), script.len());
        let replans = replans.into_inner();
        assert_eq!(
            replans.len(),
            script.len() - 1,
            "a placement for each failed attempt: {replans:?}"
        );
        assert!(
            replans.windows(2).skip(1).all(|w| w[1] > w[0]),
            "a placement after the card's raise is not a rung further off: {replans:?}"
        );
        let first = vm::card_pressure_for(owner, FIRST);
        let other = vm::card_pressure_for(owner, OTHER);
        assert!(first > 0, "the first card keeps its margin");
        assert_eq!(other, 0, "the other card was raised for the same request");
        vm::lower_card_pressure_for(owner, FIRST, first);
    }

    /// The card that ran out is read once.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn the_card_that_ran_out_is_read_once() {
        vm::note_card_oom(3);
        assert_eq!(vm::take_oom_card(), Some(3));
        assert_eq!(vm::take_oom_card(), None);
    }
}
