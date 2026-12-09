//! `ModelBackend`: the per-architecture dispatch trait for the LLM engine.
//!
//! Replaces the old `enum ModelVariant` + ~27 separate `match self { ... }`
//! methods in `inference/engine/llm_engine/mod.rs`. Each supported architecture wraps its concrete
//! model type in a small backend struct implementing this trait; the engine
//! stores a `Box<dyn ModelBackend>` and calls trait methods directly. Adding a
//! model = one new struct + one `impl ModelBackend` (only overriding what the
//! arch actually supports) instead of touching 27 match statements.
//!
//! The trait carries default implementations for every optional capability
//! (graph mode, vision, KV trim, PLD, ...) so most backends only implement
//! `forward` + `take_generic`.

use std::collections::HashSet;

use crate::inference::generic_transformer::GenericHeteroTransformer;
use crate::inference::model::moondream::quantized as moondream;
use crate::tensor::{Device, Tensor};

use crate::inference::engine::llm_engine::{
    VisionTower, ADAPTIVE_PREFILL_CHUNK, ADAPTIVE_PREFILL_FREE,
};

/// Boxed backend as stored in `LoadedModelState`.
pub(crate) type BoxedModelBackend = Box<dyn ModelBackend>;

/// Enum-free dispatch surface over supported quantized model architectures.
///
/// Safety contract carried over from the old `unsafe impl Send for
/// ModelVariant`: the engine's `Mutex` provides exclusive access, preventing
/// concurrent `RefCell` mutation inside the model types - each backend struct
/// declares `unsafe impl Send` on that basis.
/// The starting prefill chunk: the rows the free memory affords at the bytes a row keeps live.
/// The chunk size never changes the logits.
/// The OOM ladder halves from it.
/// Memoised against the residency epoch: two requests that load nothing find the same free
/// memory, and a sizing probes the cards and trims the pools.
static CHUNK_MEMO: std::sync::Mutex<Option<(u64, PrefillShape, PrefillSizing)>> =
    std::sync::Mutex::new(None);

/// A prefill's starting chunk and the free memory of the tightest card it was sized from, when
/// a card was measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillSizing {
    pub chunk: usize,
    pub tightest_free: Option<u64>,
}

/// What a model's prefill asks of a card per token, and the rows its plan keeps room for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillShape {
    /// Card bytes one token of a chunk keeps live: what the model's forwards were measured to
    /// keep, or [`row_bytes_before_a_forward`] before one ran.
    pub bytes_per_token: usize,
    /// Card bytes a chunk keeps live whatever its length.
    pub fixed_bytes: usize,
    /// Rows of the chunk the plan keeps room for at load, see [`reserved_chunk_rows`].
    /// A prefill takes the rows the free memory affords then, more or fewer.
    pub reserve_rows: usize,
    /// The cards the model runs on, one bit per ordinal: the chunk is sized from the least free of
    /// them, since each holds its own layers' activations. Zero for every card, as one total.
    pub cards: u64,
}

/// What one row of a prompt makes in a layer, in values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerRow {
    /// The width of the hidden state.
    pub hidden: usize,
    /// The streams of the residual: 1 for a plain residual.
    pub streams: usize,
    /// The widths of the attention's queries, keys and values together.
    pub attention: usize,
    /// The width of the dense or shared feed-forward, 0 without one.
    pub ffn: usize,
    /// The routed experts: their count, the experts a row takes and an expert's width.
    pub experts: Option<(usize, usize, usize)>,
    /// The width of the n-gram rows a layer gathers, 0 without an n-gram block.
    pub ngram: usize,
}

/// Card bytes a row of a prompt keeps live in a layer before a forward has measured it: in F32,
/// the residual it enters and leaves with, its norm, the attention's queries, keys, values and
/// output, the feed-forward's gate, up and output rows, and the rows of its routed experts.
/// A layer with an n-gram block also keeps its gathered rows and 3 rows of the residual's width:
/// the convolution's window, its sum and one tap's product.
pub fn row_bytes_before_a_forward(row: &LayerRow) -> usize {
    let f = std::mem::size_of::<f32>();
    let residual = 2 * row.streams.max(1) * row.hidden;
    let ngram = match row.ngram {
        0 => 0,
        gathered => 3 * row.streams.max(1) * row.hidden + gathered,
    };
    let dense = match row.ffn {
        0 => 0,
        ffn => 2 * ffn + row.hidden,
    };
    let routed = row.experts.map_or(0, |(_, used, width)| {
        crate::inference::generic_transformer::expert_tier::prefill_bytes_per_token(
            used, row.hidden, width,
        )
    });
    f * (residual + row.hidden + row.attention + row.hidden + dense + ngram) + routed
}

/// Rows one tile of the prefill's products takes.
/// Without cards, the rows the host kernels take in one call.
pub fn prefill_tile_rows() -> usize {
    #[cfg(feature = "gpu")]
    return crate::inference::moe_cuda::MMQ_X_MAX;
    #[cfg(not(feature = "gpu"))]
    return crate::tensor::quant_cpu::repack_q4k::PLAIN_ROWS_MAX;
}

/// Rows of the chunk a plan keeps room for at load: one tile of the products, and for routed
/// experts (`experts` is their count and the experts a row takes) the rows that give each
/// expert a full tile on average.
pub fn reserved_chunk_rows(experts: Option<(usize, usize)>) -> usize {
    let tile = prefill_tile_rows();
    match experts {
        Some((count, used)) if used > 0 => tile * count.div_ceil(used),
        _ => tile,
    }
}

/// The rows of the chunk each placed model's plan kept room for, by the hidden width, the
/// residual streams and the routed experts of its rows.
type RowKey = (usize, usize, Option<(usize, usize, usize)>);
static RESERVE_ROWS: std::sync::Mutex<Vec<(RowKey, usize)>> = std::sync::Mutex::new(Vec::new());

fn row_key(row: &LayerRow) -> RowKey {
    (row.hidden, row.streams.max(1), row.experts)
}

/// Takes in that the plan of a model whose rows make `row` kept room for chunks of `rows` rows.
pub(crate) fn note_reserve_rows(row: &LayerRow, rows: usize) {
    let key = row_key(row);
    let mut kept = RESERVE_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    kept.retain(|(k, _)| *k != key);
    kept.push((key, rows));
}

impl PrefillShape {
    /// The shape of a model before a forward measured it, from what a row makes in its widest
    /// layer: the rows its plan kept room for, else [`reserved_chunk_rows`].
    pub(crate) fn before_a_forward(row: &LayerRow) -> Self {
        let planned = RESERVE_ROWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(k, _)| *k == row_key(row))
            .map(|&(_, rows)| rows);
        Self {
            bytes_per_token: row_bytes_before_a_forward(row),
            fixed_bytes: 0,
            reserve_rows: planned.unwrap_or_else(|| {
                reserved_chunk_rows(row.experts.map(|(count, used, _)| (count, used)))
            }),
            cards: 0,
        }
    }
}

/// The chunk an earlier prefill shrank to, held between one row and `chunk`.
fn remembered_chunk(remembered: usize, chunk: usize) -> usize {
    remembered.clamp(1, chunk.max(1))
}

/// What a card has for a prefill's chunks once the prompt is read, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CardRoom {
    /// What the driver has free on the card before the prefill.
    pub free: u64,
    /// What the caches on the card grow by to hold the prompt.
    pub growth: u64,
    /// The history a layer on the card reads back at the prompt's end.
    pub read_back: u64,
}

/// Rows of a chunk that every card of `rooms` affords at the prompt's end: its free bytes less
/// the prompt's cache growth, the history read back and the chunk's `fixed` bytes, over the
/// `per_token` bytes a row keeps live; `None` when no card is listed.
pub(crate) fn rows_beside_the_prompt(
    rooms: &[CardRoom],
    per_token: usize,
    fixed: usize,
) -> Option<usize> {
    rooms
        .iter()
        .map(|r| {
            let left = r
                .free
                .saturating_sub(r.growth)
                .saturating_sub(r.read_back)
                .saturating_sub(fixed as u64);
            (left / per_token.max(1) as u64) as usize
        })
        .min()
}

/// The chunk a prefill starts at: `first`, halved while the `rows` afforded beside the prompt
/// hold fewer, as a refused chunk would be.
pub(crate) fn chunk_beside_the_prompt(first: usize, rows: Option<usize>) -> usize {
    let Some(rows) = rows else {
        return first;
    };
    let mut chunk = first;
    while chunk > rows {
        match halved_chunk(chunk) {
            Some(half) => chunk = half,
            None => break,
        }
    }
    chunk
}

/// `e`, the failure of a prefill pass of a model on `cards` (one bit per ordinal), marked for a
/// new placement when the card that ran out is short while another card of the model has room.
fn placed_elsewhere(cards: u64, e: crate::tensor::Error) -> crate::tensor::Error {
    match crate::inference::place::recover::card_short_elsewhere(cards, &e) {
        Some(marked) => crate::tensor::Error::msg(marked),
        None => e,
    }
}

/// The chunk a prefill takes after `chunk` ran out of card memory: half of it, down to one row,
/// and none once it is there.
fn halved_chunk(chunk: usize) -> Option<usize> {
    (chunk > 1).then_some(chunk / 2)
}

/// The smallest chunk a prefill of `rows` rows is read in after a card ran out of memory: the
/// chunk that reads the rows in as many passes as a tile of the products has rows, and at most
/// one tile.
/// A pass of fewer rows than a tile takes as long as a pass of a tile.
pub fn least_chunk_rows(rows: usize) -> usize {
    let tile = prefill_tile_rows();
    rows.div_ceil(tile).clamp(1, tile)
}

/// The chunk a prefill of `rows` rows takes after `chunk` ran out of card memory: half of it,
/// down to [`least_chunk_rows`], and none once it is there.
fn halved_chunk_within(rows: usize) -> impl Fn(usize) -> Option<usize> {
    let least = least_chunk_rows(rows);
    move |chunk| (chunk > least).then(|| (chunk / 2).max(least))
}

/// Card bytes a prefill chunk of `rows` rows of a model of `shape` takes, beside the `history`
/// its layers read back.
pub(crate) fn chunk_bytes(shape: &PrefillShape, rows: usize, history: u64) -> u64 {
    ((rows * shape.bytes_per_token + shape.fixed_bytes) as u64).saturating_add(history)
}

/// What a prefill takes card memory from, in the order it is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillRoom {
    /// What the other models on the cards keep and make again at no cost to a conversation:
    /// their pools, their recorded graphs and their extra expert slots.
    OthersSpare,
    /// This model's extra expert slots.
    /// They come back as the prefill ends.
    ExpertSlots,
    /// The conversation states the other models keep.
    OthersStates,
    /// This model's conversation states.
    KeptStates,
}

/// The kinds of [`PrefillRoom`], the cheapest to lose first.
pub(crate) const PREFILL_ROOM_ORDER: [PrefillRoom; 4] = [
    PrefillRoom::OthersSpare,
    PrefillRoom::ExpertSlots,
    PrefillRoom::OthersStates,
    PrefillRoom::KeptStates,
];

/// Card memory a prefill can be given, read and given back by kind.
pub(crate) trait PrefillRoomSource {
    /// What the tightest card of the model has free.
    fn free(&self) -> u64;
    /// Gives back memory of `kind` for `bytes` more free bytes; true when anything was given.
    fn give(&mut self, kind: PrefillRoom, bytes: u64) -> bool;
    /// Whether this model's conversation states go to host memory when they give their card
    /// room, rather than being dropped.
    fn states_move_to_host(&self) -> bool {
        false
    }
}

/// Asks `room` for card memory for a prefill, one kind of [`PREFILL_ROOM_ORDER`] at a time,
/// until it reads what that kind is asked for; the kinds that gave anything, in order.
///
/// A kind that costs no conversation is asked for `need`, what the chunk the model wants needs.
/// So are this model's conversation states when they go to host memory: they come back with a
/// copy.
/// Another conversation state is asked only for `least`, what the smallest chunk needs.
/// A smaller chunk costs this prompt more passes.
/// A dropped state costs its conversation a read of all its tokens.
pub(crate) fn take_prefill_room(
    need: u64,
    least: u64,
    room: &mut impl PrefillRoomSource,
) -> Vec<PrefillRoom> {
    let mut gave = Vec::new();
    for kind in PREFILL_ROOM_ORDER {
        let want = match kind {
            PrefillRoom::OthersSpare | PrefillRoom::ExpertSlots => need,
            PrefillRoom::KeptStates if room.states_move_to_host() => need,
            PrefillRoom::OthersStates | PrefillRoom::KeptStates => least.min(need),
        };
        let have = room.free();
        if have >= want {
            continue;
        }
        if room.give(kind, want - have) {
            gave.push(kind);
        }
    }
    gave
}

/// What a conversation state is given card room from, in the order it is asked, before it goes
/// to host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateRoom {
    /// The memory a prefill holds until it ends beside the expert slots: a wide batch's room
    /// and the pools' cached blocks.
    PrefillMemory,
    /// This model's extra expert slots.
    /// They come back as the prefill ends, within what a decode leaves free.
    ExpertSlots,
}

/// The kinds of [`StateRoom`], in the order a conversation state asks them.
pub(crate) const STATE_ROOM_ORDER: [StateRoom; 2] =
    [StateRoom::PrefillMemory, StateRoom::ExpertSlots];

/// Where a conversation state was kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateKept {
    Cards,
    Host,
    /// Neither the cards nor the host hold it: the next turn reads its prompt whole.
    Dropped,
}

/// Keeps a conversation state, as [`keep_state`] asks.
pub(crate) trait StateKeeper {
    /// Keeps the state on the cards; true when kept.
    fn on_cards(&mut self) -> bool;
    /// Gives card memory of `kind` for the state; true when anything was given.
    fn give(&mut self, kind: StateRoom) -> bool;
    /// Keeps the state in host memory; true when kept.
    fn on_host(&mut self) -> bool;
}

/// Keeps a conversation state where it costs the next turn least.
///
/// The cards come first.
/// Without room there, the kinds of [`STATE_ROOM_ORDER`] are given in turn, the state tried
/// again after each.
/// The extra expert slots give way to the state: a dropped state costs its conversation a read
/// of all its tokens, a lent slot comes back after the prefill.
/// A state the cards still have no room for goes to host memory.
/// It is dropped only when the host has no room for it either.
pub(crate) fn keep_state(k: &mut impl StateKeeper) -> StateKept {
    if k.on_cards() {
        return StateKept::Cards;
    }
    for kind in STATE_ROOM_ORDER {
        if k.give(kind) && k.on_cards() {
            return StateKept::Cards;
        }
    }
    match k.on_host() {
        true => StateKept::Host,
        false => StateKept::Dropped,
    }
}

/// The state a backend stands at after `prefix`, as [`keep_state`] keeps it.
struct BoundaryKeeper<'a> {
    backend: &'a mut GenericBackend,
    prefix: &'a [u32],
    /// Why the host did not take the state.
    refused: Option<&'static str>,
}

impl StateKeeper for BoundaryKeeper<'_> {
    fn on_cards(&mut self) -> bool {
        self.backend.keep_boundary(self.prefix)
    }

    fn give(&mut self, kind: StateRoom) -> bool {
        match kind {
            StateRoom::PrefillMemory => {
                #[cfg(test)]
                PREFILL_HOLDS_MEMORY.with(|c| c.set(false));
                self.backend.0.drop_wide_room();
                true
            }
            StateRoom::ExpertSlots => {
                let mut lent = false;
                for (card, bytes) in self.backend.0.state_cards_short() {
                    lent |= self.backend.0.lend_extra_slots_on(card, bytes);
                }
                if lent {
                    crate::inference::place::vram_manager::residency_changed();
                }
                lent
            }
        }
    }

    fn on_host(&mut self) -> bool {
        match self.backend.0.snapshot_boundary_on_host(self.prefix) {
            Ok(None) => true,
            Ok(Some(why)) => {
                self.refused = Some(why);
                false
            }
            Err(e) => {
                tracing::warn!("conversation state not kept in host memory: {e}");
                self.refused = Some("its copy to the host failed");
                false
            }
        }
    }
}

/// The memory of a backend's cards, as [`take_prefill_room`] asks it.
struct BackendRoom<'a>(&'a mut GenericBackend);

impl PrefillRoomSource for BackendRoom<'_> {
    fn free(&self) -> u64 {
        self.0 .0.free_device_memory().unwrap_or(0)
    }

    fn states_move_to_host(&self) -> bool {
        self.0 .0.snapshots_move_to_host()
    }

    fn give(&mut self, kind: PrefillRoom, bytes: u64) -> bool {
        let want = self.free().saturating_add(bytes);
        match kind {
            PrefillRoom::OthersSpare => self.0.others_make_room(want, false),
            PrefillRoom::ExpertSlots => self.0 .0.lend_extra_slots_for(want),
            PrefillRoom::OthersStates => self.0.others_make_room(want, true),
            PrefillRoom::KeptStates => {
                let held = self.0 .0.kv_snapshot_bytes();
                if held == 0 {
                    return false;
                }
                self.0 .0.drop_kv_snapshots_for(bytes);
                crate::inference::place::vram_manager::residency_changed();
                self.0 .0.kv_snapshot_bytes() < held
            }
        }
    }
}

/// The chunk a prefill starts at: `chunk` unless an earlier prefill had to shrink to a smaller
/// one, which stands until the cards hold more than when it shrank by what the larger chunk
/// needs on top of it, at `per_token` bytes a row.
fn start_chunk(chunk: usize, per_token: usize, free_now: usize) -> usize {
    use std::sync::atomic::Ordering;
    match ADAPTIVE_PREFILL_CHUNK.load(Ordering::Relaxed) {
        0 => chunk,
        remembered => {
            let remembered = remembered_chunk(remembered, chunk);
            let gain = free_now.saturating_sub(ADAPTIVE_PREFILL_FREE.load(Ordering::Relaxed));
            if gain >= (chunk - remembered) * per_token.max(1) {
                ADAPTIVE_PREFILL_CHUNK.store(0, Ordering::Relaxed);
                chunk
            } else {
                remembered
            }
        }
    }
}

/// Remember a chunk `used` that had to shrink below `chunk` for a prompt longer than it, with
/// the cards' free memory `free_now` when it did.
fn remember_shrunk_chunk(used: usize, chunk: usize, rows: usize, free_now: usize) {
    use std::sync::atomic::Ordering;
    if used < chunk && used < rows && ADAPTIVE_PREFILL_CHUNK.swap(used, Ordering::Relaxed) == 0 {
        ADAPTIVE_PREFILL_FREE.store(free_now, Ordering::Relaxed);
    }
}

pub(crate) fn adaptive_prefill_chunk(shape: PrefillShape) -> usize {
    prefill_sizing(shape).chunk
}

/// [`adaptive_prefill_chunk`] with the free memory it was sized from, memoised against the
/// residency epoch.
pub(crate) fn prefill_sizing(shape: PrefillShape) -> PrefillSizing {
    let epoch = crate::inference::place::vram_manager::residency_epoch();
    if let Ok(memo) = CHUNK_MEMO.lock() {
        if let Some((e, sh, sizing)) = *memo {
            if e == epoch && sh == shape {
                return sizing;
            }
        }
    }
    let sizing = prefill_sizing_uncached(shape);
    if let Ok(mut memo) = CHUNK_MEMO.lock() {
        *memo = Some((epoch, shape, sizing));
    }
    sizing
}

fn prefill_sizing_uncached(shape: PrefillShape) -> PrefillSizing {
    let per_token = shape.bytes_per_token;
    if per_token == 0 {
        return PrefillSizing {
            chunk: prefill_tile_rows(),
            tightest_free: None,
        };
    }
    // What the pools still hold from the last request is free for this one: it is handed back
    // before the cards are measured, so a request is sized from what the cards have and not
    // from what the one before left cached.
    crate::inference::place::ladder::release_pools();
    let host = || {
        usize::try_from(crate::inference::place::layer_executor::host_spill_budget_bytes())
            .unwrap_or(usize::MAX)
    };
    let mut free =
        crate::inference::place::vram_manager::tightest_free_on_cards(shape.cards) as usize;
    // A model with layers on the host keeps their activations in host memory too.
    if shape.cards == 0 && free > 0 {
        free = free.min(host());
    }
    // Without a card the host's memory holds the chunk.
    let card = free > 0;
    if !card {
        free = host();
    }
    let raw = affordable_rows(free, &shape);
    // The chunk the plan kept room for, halved while the memory holds fewer rows: a prompt is
    // then read in the same chunks whatever the free memory beyond it, and gives the same bits
    // run after run.
    let chunk = chunk_beside_the_prompt(shape.reserve_rows.max(1), Some(raw.max(1)));
    tracing::info!(
        "prefill chunk of {chunk} rows: {:.2} GB free, {} B per token + {:.0} MB fixed, {raw} rows afforded, {} planned",
        free as f64 / 1e9,
        per_token,
        shape.fixed_bytes as f64 / 1e6,
        shape.reserve_rows
    );
    PrefillSizing {
        chunk,
        tightest_free: card.then_some(free as u64),
    }
}

#[cfg(test)]
thread_local! {
    /// The most rows a chunk may have before the card runs out of memory, for a test.
    pub(crate) static FORCED_CHUNK_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// `(rows, chunk)`: a pass in chunks wider than `chunk` runs out of memory once it has read
    /// `rows` rows of its span, for a test.
    pub(crate) static FORCED_LATE_OOM: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((usize::MAX, usize::MAX)) };
    /// Rows the chunked prefill passes have read, for a test.
    pub(crate) static PREFILL_ROWS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Passes a state-cache prefill ran again from the state it started at, for a test.
    pub(crate) static PREFILL_REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The most rows a chunk of the chunked prefill passes read, for a test.
    pub(crate) static PREFILL_WIDEST_CHUNK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Whether every prefill fits the caches to its request, whatever the cards have free, for a
    /// test.
    pub(crate) static FIT_CACHES_EVERY_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the cards have no room for a kept state while a prefill holds its memory, for a
    /// test.
    pub(crate) static SNAPSHOT_ROOM_HELD_BY_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a prefill holds its memory, from its preparation to its end, for a test.
    pub(crate) static PREFILL_HOLDS_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the cards have room for a kept state's recurrent states but not for a copy of its
    /// attention rows, for a test.
    pub(crate) static SNAPSHOT_ROOM_FOR_STATES_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the cards have no room for the rows a kept state sets aside before another prompt
    /// is read over them, for a test.
    pub(crate) static NO_ROOM_FOR_ROWS_ASIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the cards have no room for a conversation state, for a test.
    pub(crate) static NO_CARD_ROOM_FOR_STATES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the host has no room for a conversation state, for a test.
    pub(crate) static NO_HOST_ROOM_FOR_STATES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a prefill takes the card memory of every kept state as it starts, for a test.
    pub(crate) static PREFILL_TAKES_KEPT_STATES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Rows of a chunk that `free` card bytes afford a model of `shape`: the free memory less what a
/// chunk keeps live whatever its length, over what each row keeps live.
pub(crate) fn affordable_rows(free: usize, shape: &PrefillShape) -> usize {
    free.saturating_sub(shape.fixed_bytes) / shape.bytes_per_token.max(1)
}

/// One layer of exported KV rows per entry: `(k, v)` as f32, or `None` where the
/// layer keeps no cache.
pub(crate) type KvRows = Vec<Option<(Vec<f32>, Vec<f32>)>>;

/// What a backend can do beyond a plain forward. `Default` claims nothing, so a
/// backend reports only the capabilities it sets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Capabilities {
    /// `trim_kv` cuts the KV cache to an arbitrary length, not only back to
    /// position 0. Session-persistent KV reuse activates only when set.
    pub trim_kv: bool,
    /// `shift_kv_tail` drops a span of positions and re-phases the tail, so a
    /// full context can shift instead of resetting.
    pub shift_kv: bool,
    /// Prompt-lookup speculative decoding is offered: `forward_all` verifies a
    /// draft and `trim_kv` discards its rejected tail.
    pub pld: bool,
    /// The engine's CUDA-graph decode dispatch applies to this backend.
    pub graph_mode: bool,
    /// The backend drives a draft/verify split of its own.
    pub speculative: bool,
    /// `native_draft_tokens` guesses tokens from the model's own draft head, to be verified
    /// through `forward_all` and kept through `trim_kv`.
    pub native_draft: bool,
}

/// What a node measured about running a model's layers, for deciding whether to cut the stack
/// across nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SegmentProfile {
    /// What one layer costs on a card and on the host.
    pub rates: crate::inference::generic_transformer::LayerRates,
    /// How the layers' caches are stored, and the elements one layer's holds per token.
    pub kv_quant: crate::inference::engine::llm_engine::KvQuant,
    pub kv_elems_per_token: u64,
    /// The window the model serves, in tokens.
    pub window: usize,
}

pub(crate) trait ModelBackend: Send {
    /// The capabilities this backend reports. The default claims none.
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    /// Tokens the KV cache accepts, when the backend allocates one up front.
    fn kv_capacity(&self) -> Option<usize> {
        None
    }

    /// The formats the per-layer projections run in, by their GGUF names joined with `+`, when
    /// the backend knows them.
    fn running_format(&self) -> Option<String> {
        None
    }

    /// Why this backend can serve nothing more, when it cannot: the nodes it depended on are
    /// gone. A caller that finds a reason unloads the model so the next request loads it afresh.
    fn unusable(&self) -> Option<String> {
        None
    }

    /// Runs the next run of the calibration `id`, giving way once `yielded` says so.
    /// `None` when the backend holds no calibration `id`.
    fn calibration_step(
        &mut self,
        _id: u64,
        _yielded: &dyn Fn() -> bool,
    ) -> Option<crate::inference::engine::pipeline_head::CalibrationStep> {
        None
    }

    // --- Core forwards --------------------------------------------------
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor>;

    /// The shape a node measures its cost of computing one missed routed expert against:
    /// `(dim, inter, gate_up_dtype, down_dtype)`. `None` (default) for a model with no streamed
    /// experts to miss; a MoE whose experts stream overrides it so the cluster can price it.
    fn expert_cost_shape(
        &self,
    ) -> Option<(
        usize,
        usize,
        crate::tensor::quantized::GgmlDType,
        crate::tensor::quantized::GgmlDType,
    )> {
        None
    }

    /// The model-side inputs the cluster's cut planner needs to place this model across nodes:
    /// `(attn_bytes_per_layer, expert_bytes, working_set, activated)`. `None` (default) for a model
    /// that does not stream experts, or when a piece is not measurable; a streamed MoE overrides it.
    fn placement_model_inputs(&self) -> Option<(Vec<u64>, u64, u64, u64)> {
        None
    }

    /// Whether a cut at each position in the stack is allowed, indexed by cut position.
    /// An empty list allows every cut.
    fn placement_cut_allowed(&self) -> Vec<bool> {
        Vec::new()
    }

    /// What this model's layers cost to run on this node, measured now with the cache left
    /// empty, when the model can be cut into segments. `None` (default) for one that cannot.
    fn segment_profile(&mut self) -> Option<SegmentProfile> {
        None
    }

    /// Widest FFN intermediate dim across the model's layers (the activation-peak
    /// driver used to size the prefill chunk). `0` (default) when the model does not say.
    fn widest_ffn(&self) -> usize {
        0
    }

    /// What this model's prefill asks of a card per token; by default what a row makes in its
    /// widest feed-forward.
    fn prefill_shape(&self) -> PrefillShape {
        PrefillShape::before_a_forward(&LayerRow {
            streams: 1,
            ffn: self.widest_ffn(),
            ..LayerRow::default()
        })
    }

    /// Chunked prefill: forward `x` (shape `[1, seq]`) in
    /// chunks at increasing `index_pos`,
    /// returning only the LAST chunk's logits - the next-token prediction,
    /// which is the only thing prefill needs. Each chunk appends its full
    /// K/V to the cache and is masked causally against all prior positions;
    /// the model already supports a multi-token forward at arbitrary
    /// `index_pos` (the same path speculative-decode verify uses), so this is
    /// numerically a faithful prefill, just split.
    ///
    /// The point is to BOUND the per-forward activation peak to
    /// `chunk x ffn` regardless of prompt length - the same role
    /// llama.cpp/ollama's `num_batch` plays - so GPU placement no longer has
    /// to reserve for a worst-case full-context prefill. A prompt of `seq <=
    /// chunk` (the common case) takes a single `forward`, byte-identical to
    /// the unchunked path; only long prompts are split, and only their final
    /// chunk's logits are kept.
    fn forward_prefill_chunked(
        &mut self,
        x: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        let (_, seq_len) = x.dims2()?;
        self.prepare_prefill(index_pos, seq_len);
        let logits = self.forward_prefill_chunks(x, index_pos);
        self.finish_prefill();
        logits
    }

    /// Gives back card memory that only serves later requests, until `need` bytes are free or
    /// none is left; true when anything was given back.
    fn reclaim_prefill_room(&mut self, _need: u64) -> bool {
        false
    }

    /// Card bytes a layer of a prefill reaching position `upto` reads its cache history into:
    /// the K and V rows of every position before it, in F16.
    /// The demand of a prefill chunk grows with it.
    fn prefill_history_bytes(&self, _upto: usize) -> u64 {
        0
    }

    /// Card bytes each row of a prefill forward reaching position `upto` makes against the
    /// positions before it, beside what a row keeps live whatever the position.
    fn prefill_row_bytes_at(&self, _upto: usize) -> u64 {
        0
    }

    /// The room of each card for a prefill that reaches position `upto`; empty for a model that
    /// does not measure it.
    fn prompt_rooms(&self, _upto: usize) -> Vec<CardRoom> {
        Vec::new()
    }

    /// Grows the caches to hold `upto` positions, and the answer's tokens, before a prefill
    /// reads them.
    fn reserve_prompt_cache(&mut self, _upto: usize) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Sets the tokens the running request's answer is expected to write: the caches take them
    /// beside the prompt's positions before the prefill.
    fn set_answer_tokens(&mut self, _tokens: usize) {}

    /// The chunk a prefill reaching `upto` starts at, from `first`: smaller when a card's room
    /// beside the prompt's cache and history does not hold `first` rows.
    ///
    /// A model that has not measured a forward keeps `first`: its first chunk measures what a
    /// row keeps live, and the rest is sized after it (see [`Self::measures_rows_first`]).
    fn chunk_for_prompt(&self, first: usize, upto: usize) -> usize {
        if self.measured_prefill_row_bytes() == 0 {
            tracing::debug!(
                "prefill to position {upto}: chunks of {first} rows until a forward measures \
                 what a row keeps live"
            );
            return first;
        }
        let rooms = self.prompt_rooms(upto);
        let shape = self.prefill_shape();
        // PLACEMENT-EXEMPT: the tightest card only names the room the chunk is sized by; no card is chosen.
        let Some(tightest) = rooms
            .iter()
            .min_by_key(|r| r.free.saturating_sub(r.growth).saturating_sub(r.read_back))
        else {
            tracing::debug!(
                "prefill to position {upto}: chunks of {first} rows: no card of the model keeps \
                 a quantised cache to size them by"
            );
            return first;
        };
        let rows = rows_beside_the_prompt(&rooms, shape.bytes_per_token, shape.fixed_bytes);
        let chunk = chunk_beside_the_prompt(first, rows);
        let line = format!(
            "prefill to position {upto}: chunks of {chunk} rows (from {first}): the tightest card \
             has {} MB free, the prompt's cache takes {} MB more and its history {} MB, a row \
             keeps {} B live, {} rows left",
            tightest.free >> 20,
            tightest.growth >> 20,
            tightest.read_back >> 20,
            shape.bytes_per_token,
            rows.unwrap_or(0)
        );
        match chunk < first {
            true => tracing::info!("{line}"),
            false => tracing::debug!("{line}"),
        }
        chunk
    }

    /// Whether a prefill of `rows` more rows at `chunk` reads one chunk first, to measure what a
    /// row keeps live before the rest is sized: a model on cards that has not measured a forward.
    fn measures_rows_first(&self, rows: usize, chunk: usize) -> bool {
        rows > chunk && self.measured_prefill_row_bytes() == 0 && self.prefill_shape().cards != 0
    }

    /// The most card bytes a prefill forward of this model was measured to keep live per row;
    /// 0 before one ran on a card, or for a model that does not measure.
    fn measured_prefill_row_bytes(&self) -> u64 {
        0
    }

    /// Takes `bytes` per row as measured when it is more than this model measured: what an
    /// earlier load of the same model measured.
    fn seed_prefill_row_bytes(&self, _bytes: u64) {}

    /// Called before a prefill of `tokens` rows from position `from` is planned: a backend that
    /// lends card memory to something else while it is idle takes it back here.
    fn prepare_prefill(&mut self, _from: usize, _tokens: usize) {}

    /// Holds `graphs`, the decode graphs an earlier request kept, while the prompt is read: the
    /// prefill may give their room to its reads when that pays.
    /// Recording them took `record_secs`.
    /// A model that does not hold them hands them back.
    #[cfg(feature = "gpu")]
    fn hold_kept_graphs(
        &mut self,
        graphs: Box<dyn std::any::Any + Send>,
        record_secs: f64,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        let _ = record_secs;
        Some(graphs)
    }

    /// The kept decode graphs the model holds, `None` when it holds none.
    #[cfg(feature = "gpu")]
    fn take_kept_graphs(&mut self) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }

    /// Called after a prefill, whether it succeeded: what [`Self::prepare_prefill`] took is given
    /// back.
    fn finish_prefill(&mut self) {}

    /// Called once a request's decode has run its last step, before the request's end moves the
    /// card's memory: a backend that measures what a decode takes of its cards reads it here.
    fn finish_decode(&mut self) {}

    /// The most rows a forward of a serial prefill of `rows` rows takes, before a card runs out
    /// of memory, from the prefill's `sizing`.
    fn serial_prefill_rows(&self, _rows: usize, sizing: PrefillSizing) -> usize {
        sizing.chunk
    }

    fn forward_prefill_chunks(
        &mut self,
        x: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        let (_, seq_len) = x.dims2()?;
        let sizing = prefill_sizing(self.prefill_shape());
        let chunk_start = self.serial_prefill_rows(seq_len, sizing);
        // A prompt that fits one chunk runs as one forward; a longer one starts from the last
        // chunk that fit this model, clamped into [MIN, default]. Each out-of-memory failure of
        // the forward's work halves the chunk down to the floor, which shrinks the activation
        // peak and the attention scores without changing the final chunk's logits, and goes on
        // from the first chunk that did not complete: the rows read before it keep their cache.
        // A recurrent state cannot be cut back to that row, so such a model, or one whose cache
        // cannot be cut, reads again from `index_pos`. At the floor the card is full of
        // something else, so room is asked for once before the failure surfaces.
        // A failure that a new placement answers takes no smaller chunk: a KV cache that could
        // not grow, or a card short while another card of the model has room.
        // A row far into the prompt makes more against the positions before it.
        let (per_token, fixed) = {
            let sh = self.prefill_shape();
            let at_end = self.prefill_row_bytes_at(index_pos + seq_len) as usize;
            (sh.bytes_per_token + at_end, sh.fixed_bytes)
        };
        // The cards are measured only for a prompt longer than one chunk: one that fits starts
        // at its own length whatever they hold.
        let cards = self.prefill_shape().cards;
        let free_at_start = || crate::inference::place::vram_manager::free_on_cards(cards) as usize;
        let free_now = (seq_len > chunk_start).then(free_at_start);
        // A longer one takes no more rows than the cards hold beside the prompt's cache and
        // history at its end.
        let first = match free_now {
            None => seq_len,
            Some(free) => self.chunk_for_prompt(
                start_chunk(chunk_start, per_token, free),
                index_pos + seq_len,
            ),
        };
        let resumes = self.capabilities().trim_kv && !self.is_recurrent();
        let history = self.prefill_history_bytes(index_pos + seq_len);
        let mut done = 0usize;
        let mut replay = false;
        let mut replay_measures = false;
        let (logits, chunk_tokens) = crate::inference::place::recover::shrink_on_oom(
            "prefill",
            first,
            halved_chunk_within(seq_len),
            |chunk| {
                // One chunk's activation peak, from what the model keeps live per token, beside
                // the history a layer reads back at the prompt's end.
                let want = (chunk * per_token.max(1) + fixed) as u64 + history;
                crate::inference::place::vram_manager::ensure_gpu_headroom_blocking("llm", want)
            },
            |chunk| {
                crate::inference::place::vram_manager::forget_oom_notes();
                // A failed pass leaves partial KV behind; the session prefix [0, index_pos)
                // and the chunks the pass completed stay.
                if replay {
                    // A failed pass is answered first by the memory only later requests use.
                    self.reclaim_prefill_room((chunk * per_token.max(1) + fixed) as u64 + history);
                    if !resumes {
                        done = 0;
                    }
                    self.reset_kv_from(index_pos + done);
                }
                replay = true;
                // A card with room for the pass three times over is not drained behind each stage
                // of a layer.
                let pass = ((chunk * per_token.max(1) + fixed) as u64).saturating_mul(3);
                // The reading the chunk was sized from stands while the residency does; a
                // replay after a failure measures again.
                let room = match sizing.tightest_free.filter(|_| !replay_measures) {
                    Some(free) => free,
                    None => crate::inference::place::vram_manager::tightest_free_on_cards(cards),
                };
                replay_measures = true;
                crate::inference::generic_transformer::set_prefill_settle(room < pass);
                // A model that has not measured a forward reads one chunk first.
                // The caches then take the prompt's positions, before the chunks that follow.
                // The rest takes the chunk the cards hold beside the prompt once a row's bytes
                // are known.
                let mut chunk = chunk;
                let mut r = Ok(None);
                let head = self.measures_rows_first(seq_len - done, chunk);
                if head {
                    r = self
                        .forward_prefill_with_chunk(x, index_pos, done + chunk, chunk, &mut done)
                        .map(Some);
                }
                let r = r
                    .and_then(|_| self.reserve_prompt_cache(index_pos + seq_len))
                    .and_then(|()| {
                        if head {
                            chunk = self.chunk_for_prompt(chunk, index_pos + seq_len);
                        }
                        self.forward_prefill_with_chunk(x, index_pos, seq_len, chunk, &mut done)
                    });
                crate::inference::generic_transformer::set_prefill_settle(false);
                r.map_err(|e| placed_elsewhere(cards, e))
            },
        )?;
        // Remember a chunk that had to shrink, so later requests start at it.
        // A prompt that fit one chunk measured nothing at its start: its cards are read once it
        // had to shrink.
        if chunk_tokens < chunk_start && chunk_tokens < seq_len {
            remember_shrunk_chunk(
                chunk_tokens,
                chunk_start,
                seq_len,
                free_now.unwrap_or_else(free_at_start),
            );
        }
        Ok(logits)
    }

    /// One chunked-prefill pass over `x` (shape `[1, seq_len]`) using a fixed
    /// `chunk_tokens` compute batch, from row `done` of `x`, which it moves past each chunk it
    /// completes. Factored out of `forward_prefill_chunked` so the OOM-adaptive wrapper can go
    /// on with a smaller chunk.
    fn forward_prefill_with_chunk(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        seq_len: usize,
        chunk_tokens: usize,
        done: &mut usize,
    ) -> crate::tensor::Result<Tensor> {
        let chunk_tokens = chunk_tokens.max(1);
        let mut off = *done;
        let mut last: Option<Tensor> = None;
        crate::request_metrics::note_prefill(off, seq_len)?;
        while off < seq_len {
            let n = chunk_tokens.min(seq_len - off);
            let chunk = x.narrow(1, off, n)?;
            last = Some(self.forward(&chunk, index_pos + off)?);
            off += n;
            *done = off;
            crate::request_metrics::note_prefill(off, seq_len)?;
        }
        last.ok_or_else(|| crate::tensor::Error::msg("empty prefill".to_string()))
    }

    /// Multi-position forward: returns logits for every input position
    /// (shape `[batch, seq_len, vocab]`). Used by prompt-lookup speculative
    /// decoding. Implemented by GenericHetero.
    fn forward_all(&mut self, _x: &Tensor, _index_pos: usize) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!("forward_all not supported for this variant")
    }

    /// Embedding: last-token final-hidden of a prompt `[1, seq]` -> `[hidden]` (caller
    /// L2-normalizes). Routes through the loaded generic model (like rerank), so any
    /// llama-arch GGUF works - no separate encoder.
    fn embed_last_hidden(&mut self, _x: &Tensor) -> crate::tensor::Result<Vec<f32>> {
        crate::tensor::bail!("embeddings require a dense llama-arch (GenericHetero) model")
    }

    /// Embedding: all-positions final-hidden of a prompt `[1, seq]` -> `[seq, hidden]`
    /// (caller L2-normalizes each vector). Routes through the loaded generic model
    /// (like rerank), so any llama-arch GGUF works. Returns one vector per token,
    /// in order.
    fn embed_all_hidden(&mut self, _x: &Tensor) -> crate::tensor::Result<Vec<Vec<f32>>> {
        crate::tensor::bail!("embeddings require a dense llama-arch (GenericHetero) model")
    }

    /// [`Self::embed_all_hidden`] with token `i` read in segment `segments[i]`.
    ///
    /// A model without a segment table reads every token alike.
    fn embed_all_hidden_segments(
        &mut self,
        x: &Tensor,
        _segments: &[u32],
    ) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.embed_all_hidden(x)
    }

    /// Reads `x` `[1, seq]` at `index_pos` after the rows the cache holds, and returns the hidden
    /// state of its last row after the final norm, `[hidden]`.
    /// The cache keeps the rows read.
    fn last_hidden_at(
        &mut self,
        _x: &Tensor,
        _index_pos: usize,
    ) -> crate::tensor::Result<Vec<f32>> {
        crate::tensor::bail!("this model gives no hidden state")
    }

    /// Whether `embed_last_hidden` and `embed_all_hidden` read the final hidden states.
    fn reads_hidden_states(&self) -> bool {
        false
    }

    /// Whether `forward_all` answers the logits of every position.
    fn reads_all_logits(&self) -> bool {
        false
    }

    // --- KV-cache management --------------------------------------------

    /// Trim every layer's KV cache to `new_len` valid positions. Used by
    /// speculative decoding to discard rejected draft K/V on partial
    /// acceptance. Variants without trim support no-op (session reuse no-ops).
    /// Adapters attached to this model right now, in the order they were applied.
    fn adapters(&self) -> Vec<String> {
        Vec::new()
    }

    /// Replace the attached adapter set without reloading the checkpoint. An empty list
    /// detaches everything.
    ///
    /// The default refuses rather than succeeding silently: a family that cannot carry an
    /// adapter and answers "done" would leave a caller believing its fine-tune was live.
    fn set_adapters(
        &mut self,
        _wanted: &[(String, f32)],
    ) -> crate::tensor::Result<crate::inference::load::lora::AdapterReport> {
        Err(crate::tensor::Error(
            "this model family cannot carry adapters".into(),
        ))
    }

    /// Select the adapters the next forwards of one request add to the base, each at its
    /// strength. An empty list returns the model to the base and its attached adapters.
    ///
    /// The default refuses a non-empty list, as [`Self::set_adapters`] does.
    fn select_adapters(&mut self, wanted: &[(String, f32)]) -> crate::tensor::Result<()> {
        if wanted.is_empty() {
            return Ok(());
        }
        Err(crate::tensor::Error(
            "this model family cannot carry adapters".into(),
        ))
    }

    fn trim_kv(&mut self, _new_len: usize) {}

    /// Whether the model came with a draft head, and the head is now reading the hidden state
    /// of every forward (`on`) or not.
    fn draft_head_capture(&mut self, _on: bool) -> bool {
        false
    }

    /// Up to `k` tokens the model's draft head guesses follow the sequence; see
    /// `GenericHeteroTransformer::draft_tokens`.
    fn draft_head_tokens(&mut self, _tokens: &[u32], _k: usize, _min_odds: f32) -> Vec<u32> {
        Vec::new()
    }

    /// The draft head's history starts over.
    fn draft_head_reset(&mut self) {}

    /// Up to `k` tokens the model's own draft head guesses after `next`, the token just chosen
    /// and not yet in the cache. Empty when the head has no guess.
    fn native_draft_tokens(&mut self, _next: u32, _k: usize) -> Vec<u32> {
        Vec::new()
    }

    /// The draft head's vocabulary chosen for a request whose prompt is `prompt`.
    fn draft_head_vocab(&mut self, _prompt: &[u32]) {}

    /// The expert caches' mailboxes as they stand, for a wait on the card that lasts.
    fn tier_mailboxes(&self) -> Vec<String> {
        Vec::new()
    }

    /// Before a recorded step: an error while an expert cache's worker stands stalled or failed.
    fn tier_check(&self) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// After a recorded step: why an expert cache's worker released the card's waits, if it
    /// did, which makes the step's output untrustworthy.
    fn tier_failure(&self) -> Option<String> {
        None
    }

    /// Hand the draft head the hidden state of the recorded step that just replayed.
    fn step_feature(&mut self) {}

    /// Rows a recorded draft verify can carry through this model at once, `0` when it runs
    /// none (see `GenericHeteroTransformer::verify_window_rows`).
    fn verify_window_rows(&self) -> usize {
        0
    }

    /// Whether a draft verify run eagerly gives each row the bits of the decode step it stands
    /// for. A model whose eager verify does not is verified through its recorded windows only.
    fn eager_verify_exact(&self) -> bool {
        true
    }

    /// Whether the recording `what` (0 the decode step, `r` the verify of `r` rows) passed
    /// every check once with this model; `false` for a model that keeps no such record.
    fn graph_proven(&self, _what: usize) -> bool {
        false
    }

    /// The recording `what` passed every check.
    fn mark_graph_proven(&mut self, _what: usize) {}

    /// Ready the buffers of a recorded verify of `ids` at `pos`.
    fn verify_window_prepare(&mut self, _pos: usize, _ids: &[u32]) -> crate::tensor::Result<()> {
        crate::tensor::bail!("recorded verifies are not supported for this variant")
    }

    /// The prepared verify's `rows` rows through the model as the kernels of the recorded
    /// step: logits `[1, rows, vocab]` in a stable buffer.
    fn forward_verify_window(&mut self, _rows: usize) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!("recorded verifies are not supported for this variant")
    }

    /// A recorded window was replayed: its keep holds the state before it.
    fn verify_window_replayed(&mut self) {}

    /// The layers whose state is not finite, for a report.
    fn verify_states_report(&self) -> String {
        String::new()
    }

    /// The verify's hops, what each card sent and the next received, finite or not.
    fn verify_hops_report(&self, _rows: usize) -> String {
        String::new()
    }

    /// For each op of a recorded verify: whether it is recorded in a graph, and the stream of
    /// the card it runs on. Empty when the verify is not cut in ops.
    #[cfg(feature = "gpu")]
    fn verify_step_ops(&self) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        Vec::new()
    }

    /// Op `op` of the prepared verify over `rows` rows; the head's op returns the logits.
    #[cfg(feature = "gpu")]
    fn run_verify_op(&mut self, _op: usize, _rows: usize) -> crate::tensor::Result<Option<Tensor>> {
        crate::tensor::bail!("recorded verifies are not supported for this variant")
    }

    /// The prepared verify has run and its first `kept` rows stay: the caches are cut back
    /// and every layer returns to the rows kept.
    fn verify_window_settle(&mut self, _kept: usize) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// The logits of the plain step of `token` at `pos`, the model returned to the state
    /// before it: what a recorded window's first row is held against.
    fn plain_step_held(&mut self, _token: u32, _pos: usize) -> crate::tensor::Result<Vec<f32>> {
        crate::tensor::bail!("plain steps are not held for this variant")
    }

    /// Roll every per-layer KV cache back to `keep` valid positions, discarding
    /// any K/V appended beyond it. Used by the OOM-adaptive prefill to drop the
    /// partial KV a failed pass appended before replaying from `keep` with a
    /// smaller chunk - `keep` is the prefill's `index_pos`, so session-reuse
    /// prefixes ([0, session_start)) are preserved. For trim-capable variants
    /// this is `trim_kv(keep)`, which on a recurrent model drops the recurrent state only
    /// at `keep == 0`; for TP, which only ever prefills at pos 0 and resets there, it is a
    /// no-op.
    fn reset_kv_from(&mut self, _keep: usize) {}

    /// Starts the cache cold before `prompt` is read, as `reset_kv_from(0)` does.
    /// A backend that keeps a conversation's state with its attention rows left in the cache
    /// leaves the rows that state shares with `prompt`.
    fn reset_kv_for(&mut self, _prompt: &[u32]) {
        self.reset_kv_from(0);
    }

    /// Whether [`Self::reset_kv_from`] leaves exactly the decode state of the shorter sequence:
    /// the KV cache is the whole state and keeps every position written to it. False unless the
    /// backend says so.
    fn kv_rolls_back(&self) -> bool {
        false
    }

    /// Context shift: drop positions `[from - discard, from)` and pull the tail down by
    /// `discard`, keys re-phased (`GenericHeteroTransformer::shift_kv_tail`). On `Err`
    /// the caches are in no defined state and the caller must `trim_kv(0)`.
    fn shift_kv_tail(&mut self, _from: usize, _discard: usize) -> crate::tensor::Result<()> {
        Err(crate::tensor::Error::msg(
            "context shift: unsupported backend".to_string(),
        ))
    }

    /// Snapshots of the resident KV (`GenericHeteroTransformer::snapshot_kv`): copy the
    /// resident sequence aside, find the snapshot sharing the most of a prompt, make one
    /// resident again. Defaults: none kept, none found.
    fn snapshot_kv(&mut self, _tokens: Vec<u32>, _kv_len: usize) -> crate::tensor::Result<()> {
        Ok(())
    }
    /// Whether a snapshot of the resident KV is a copy off the cards.
    /// Such a snapshot is taken only for a peer that asked for the prompt: the resident KV
    /// serves the next turn of the conversation in place.
    fn snapshot_leaves_the_cards(&self) -> bool {
        false
    }
    fn kv_snapshot_dtype(&self, _index: usize) -> Option<u8> {
        None
    }
    /// Makes `scope` the caller whose snapshots this model takes and looks up from now on.
    fn set_cache_scope(&mut self, _scope: crate::inference::engine::cache_scope::CacheScope) {}
    fn best_kv_snapshot(&self, _prompt: &[u32]) -> Option<(usize, usize)> {
        None
    }
    /// The states kept for this model's conversations that a prompt can resume, read without
    /// their rows; `resident` is the sequence whose rows the resident cache holds.
    /// Default: none kept.
    fn kept_prefixes(
        &self,
        _resident: &[u32],
    ) -> Vec<crate::inference::generic_transformer::KeptPrefix> {
        Vec::new()
    }
    fn restore_kv_snapshot(&mut self, _index: usize) -> crate::tensor::Result<(Vec<u32>, usize)> {
        Err(crate::tensor::Error::msg(
            "kv snapshots: unsupported backend".to_string(),
        ))
    }

    /// The disk tier's view of the snapshots: geometry, a snapshot's tokens, its rows out
    /// as host f32, and a snapshot rebuilt from such rows.
    fn kv_layout(&self) -> Option<(usize, usize, usize)> {
        None
    }
    fn kv_snapshot_ref(&self, _index: usize) -> Option<(&[u32], usize)> {
        None
    }
    fn export_kv_rows(
        &self,
        _index: usize,
        _from: usize,
        _to: usize,
    ) -> crate::tensor::Result<KvRows> {
        Err(crate::tensor::Error::msg(
            "kv snapshots: unsupported backend".to_string(),
        ))
    }
    fn export_window_rows(&self, _index: usize, _covered: usize) -> crate::tensor::Result<KvRows> {
        Ok(Vec::new())
    }
    fn import_kv_snapshot(
        &mut self,
        _tokens: Vec<u32>,
        _kv_len: usize,
        _rows: Vec<Option<(Vec<f32>, Vec<f32>)>>,
        _dtype_code: u8,
    ) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Whether the model's decode state is more than rows of KV (a recurrent mixer, a windowed
    /// layer) and travels between instances as a whole-state buffer.
    fn handover_carries_state(&self) -> bool {
        false
    }
    /// Positions of `prompt` the longest resident snapshot covers, for a state handover.
    fn state_snapshot_len(&self, _prompt: &[u32]) -> Option<usize> {
        None
    }
    /// The state after the longest run of `prompt` a snapshot covers, with that run's length.
    fn export_state_handover(
        &self,
        _prompt: &[u32],
    ) -> crate::tensor::Result<Option<(usize, Vec<u8>)>> {
        Ok(None)
    }
    /// A snapshot of `tokens` rebuilt from the buffer `export_state_handover` made.
    fn import_state_handover(
        &mut self,
        _tokens: Vec<u32>,
        _state: &[u8],
    ) -> crate::tensor::Result<()> {
        Err(crate::tensor::Error::msg(
            "state handover: unsupported backend".to_string(),
        ))
    }

    /// Tokens the KV cache actually holds, when the backend can say.
    ///
    /// A caller that needs a POSITION must ask here rather than track one
    /// alongside: the decode loop's own counter is for sampling and lags the
    /// cache whenever a sampled token is carried forward before being pushed.
    /// The reference implementation derives its position from the token
    /// sequence for the same reason, with one call shared by the speculative
    /// and non-speculative paths.
    fn kv_len(&self) -> Option<usize> {
        None
    }

    /// Routed experts looked up in the cards' expert caches since the load, and how many of them
    /// a card held: `None` for a model with no such cache.
    fn expert_cache_counters(&self) -> Option<(u64, u64)> {
        None
    }

    /// Seconds the model spends bringing in the experts that `m` rows route to and no card
    /// holds, for `m` up to `rows`; `None` when no expert streams.
    fn expert_miss_secs(&self, _rows: usize) -> Option<Vec<f64>> {
        None
    }

    /// The routing counts of the layers' expert caches since the load, when the model has them.
    fn expert_profile(
        &self,
    ) -> Option<crate::inference::generic_transformer::expert_profile::ExpertProfile> {
        None
    }

    /// Fill the expert caches from `profile` before any prompt: how many experts were copied.
    fn prime_expert_caches(
        &mut self,
        _profile: &crate::inference::generic_transformer::expert_profile::ExpertProfile,
    ) -> crate::tensor::Result<usize> {
        Ok(0)
    }

    /// At a request's end: move the experts held in host memory to what the routing uses most
    /// now, off the caller's thread.
    fn rerank_hot_experts(&self) {}
    /// Before a request's decode: wait for the experts a re-rank is moving.
    /// Whether the experts were being moved.
    fn settle_hot_experts(&self) -> bool {
        false
    }
    /// Marks a decode of the model as running while its cards may wait on a host tier: no
    /// model's hot pages are registered or released until the hold drops.
    #[cfg(feature = "gpu")]
    fn hold_tier_steps(
        &self,
    ) -> Option<crate::inference::generic_transformer::expert_tier::StepHold> {
        None
    }

    /// Where the model's layers run, when the backend can say.
    fn placement(&self) -> Option<crate::inference::place::Placement> {
        None
    }

    // --- Exact-prompt state snapshot (recurrent-hybrid prefix reuse) -----
    //
    // `trim_kv` reuse assumes the state can return to an arbitrary token
    // position. Hybrids carrying a rolling recurrent state (short-conv / SSM)
    // cannot: that state is advanced per token and can never be rewound, nor
    // rebuilt from the KV - which is why `Capabilities::trim_kv` is correctly false
    // for them, and why they re-prefill in full today. An exact-prompt snapshot
    // is the one reuse shape their state does allow: capture everything after a
    // prefill, restore it verbatim when the very same prompt comes back.
    //
    // Defaults are no-ops, so variants that reuse via `trim_kv` are untouched.

    /// Capture per-layer state at position `prompt.len()` plus the prefill
    /// logits. Call AFTER prefilling `[0, prompt.len())`.
    fn snapshot_prefix(&mut self, _prompt: &[u32], _logits: &Tensor) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Open a disk cache of decode states over `store` for this model, `identity` naming the model
    /// files and the numerics. False when the model keeps no recurrent state or cannot use one.
    fn attach_state_cache(
        &mut self,
        _store: std::sync::Arc<crate::inference::cache::state_disk::StateStore>,
        _identity: [u8; 32],
    ) -> bool {
        false
    }

    /// On an EXACT prompt match, restore every layer's state and return the
    /// prefill logits, so decode resumes at `prompt.len()` with no prefill.
    /// An inexact prompt MUST miss: a partial match cannot be replayed.
    fn try_restore_prefix(&mut self, _prompt: &[u32]) -> crate::tensor::Result<Option<Tensor>> {
        Ok(None)
    }

    /// Names the token position up to which the next prompt is the same in the next turn of its
    /// conversation, so a model that cannot rewind its state keeps the state there.
    fn set_prefix_boundary(&mut self, _boundary: Option<usize>) {}

    /// Tokens of the prompt the last `try_restore_prefix` found already read.
    fn prefix_covered(&self) -> usize {
        0
    }

    /// Sets how long a kept conversation state stays after its last use.
    fn set_kv_lease(&mut self, _lease: Option<std::time::Duration>) {}

    // --- CUDA-graph decode path -----------------------------------------

    /// Split step 1: QKV + RoPE + KV write (outside graph).
    fn prepare_all_kv(
        &mut self,
        _x: &Tensor,
        _index_pos: usize,
    ) -> crate::tensor::Result<(Tensor, Vec<Tensor>)> {
        crate::tensor::bail!("prepare_all_kv only for GenericHetero / GenericHeteroVision")
    }

    /// Refresh graph-compatible state (rope buffers + padded mask) for `pos`.
    fn update_graph_state(&mut self, _pos: usize) -> crate::tensor::Result<()> {
        crate::tensor::bail!("update_graph_state only for GenericHetero / GenericHeteroVision")
    }

    /// Compute embedding and write into stable GPU hidden buffer (outside graph).
    fn embed_for_graph(&mut self, _x: &Tensor) -> crate::tensor::Result<()> {
        crate::tensor::bail!("embed_for_graph only for GenericHetero / GenericHeteroVision")
    }

    /// Get the model's actual CUDA stream (for graph capture on the right stream).
    #[cfg(feature = "gpu")]
    fn model_cuda_stream(&self) -> Option<std::sync::Arc<crate::tensor::cuda_ext::CudaStream>> {
        None
    }

    /// Run layers + output proj from stable hidden buffer (inside graph).
    fn forward_from_hidden(&mut self) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!("forward_from_hidden only for GenericHetero / GenericHeteroVision")
    }

    /// The ops of a captured decode step in order, each with whether it is recorded in a graph
    /// and the stream of the card it runs on: one graph is recorded per captured op, and the
    /// others run eagerly at every replay.
    #[cfg(feature = "gpu")]
    fn graph_step_ops(&self) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        self.model_cuda_stream()
            .into_iter()
            .map(|s| (true, s))
            .collect()
    }

    /// Op `op` of the decode step on its card's stream: the logits for the head's op, nothing
    /// for the others.
    fn run_graph_op(&mut self, op: usize) -> crate::tensor::Result<Option<Tensor>> {
        match op {
            0 => self.forward_from_hidden().map(Some),
            _ => crate::tensor::bail!("this backend's decode step has one op"),
        }
    }

    /// True when this model needs the split graph path (F-dtype-only KV
    /// layers present) to avoid scatter_set ILLEGAL_ADDRESS at replay.
    fn needs_split_graph_path(&self) -> bool {
        false
    }

    /// Split-path forward: prepare_all_kv (uncaptured) +
    /// compute_all_from_kv (captured). Engine uses this for both warmup
    /// and capture so the capture region contains only attention/FFN
    /// (no scatter_set with fresh K pointer).
    fn forward_from_hidden_split(
        &mut self,
        _input_ids: &Tensor,
        _pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!(
            "forward_from_hidden_split only for GenericHetero / GenericHeteroVision"
        )
    }

    /// Captured-side half of the split path. Used inside begin_capture.
    fn compute_all_from_kv_captured(&mut self) -> crate::tensor::Result<Tensor> {
        crate::tensor::bail!(
            "compute_all_from_kv_captured only for GenericHetero / GenericHeteroVision"
        )
    }

    /// A recorded decode step ran out of card memory: what the model lends the cards for a
    /// later recording goes back to them.
    fn graph_out_of_card_memory(&mut self) {}

    /// Arch-level auto-enable gate for graph capture.
    fn graph_capture_auto_on(&self) -> bool {
        false
    }

    /// Say whether decode will capture a CUDA graph, and why not when it will not.
    ///
    /// The default covers the backends that never capture; the generic transformer
    /// overrides it with the actual refusal cause. Running uncaptured is not free -
    /// ~717 kernel launches per token, the GPU busy 7.5% of the decode window - so the
    /// decision belongs in the log rather than being inferred from a rate.
    fn log_graph_capture_decision(&self) {
        tracing::info!("🎞️  CUDA graph capture: OFF - this backend does not implement it");
    }

    /// Whether the KV-cache state is safe to capture in a CUDA graph.
    fn kv_state_graph_safe(&self) -> bool {
        false
    }

    /// Drop per-layer graph buffers so the next forward takes the non-graph
    /// path (`forward_attn` keys on `graph_rope_cos.is_some()`).
    fn invalidate_graph_state(&mut self) {}

    /// The model's instance and where the buffers the decode's recorded graphs read stand:
    /// equal values mean the same model, none of whose buffers moved in between. `None` for a
    /// model that does not count its moves, whose graphs are recorded again for every request.
    fn graph_generation(&self) -> Option<(u64, u64)> {
        None
    }

    /// Releases the capture bookkeeping of the caches while graphs kept from an earlier request
    /// wait for their next replay, so that a prefill may grow them.
    fn suspend_graph_captured(&mut self) {}

    /// Graphs kept from an earlier request are live again over the caches.
    fn resume_graph_captured(&mut self) {}

    /// The least free memory over the model's cards, when it runs on cards.
    fn free_device_memory(&self) -> Option<u64> {
        None
    }

    /// A request's decode took `bytes` of a card beyond what it had at its start.
    fn note_decode_reserve(&mut self, _bytes: u64) {}

    /// Whether a layer carries a recurrent state beside its KV cache.
    fn is_recurrent(&self) -> bool {
        false
    }

    /// Every recurrent state, copied: what lets a decode step be run a second time from the
    /// state the first started from, as the probation of a recorded step does. Empty for a
    /// model with none.
    fn recurrent_checkpoint(
        &self,
    ) -> crate::tensor::Result<Vec<Option<crate::inference::generic_transformer::mixer::MixerState>>>
    {
        Ok(Vec::new())
    }

    /// Writes a [`Self::recurrent_checkpoint`] back into the buffers the states live in.
    fn recurrent_restore(
        &mut self,
        _checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        Ok(())
    }

    /// Makes a [`Self::recurrent_checkpoint`] the states again, on the card or the host they
    /// lie on, in new buffers when the old ones differ.
    fn recurrent_rewind(
        &mut self,
        checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        self.recurrent_restore(checkpoint)
    }

    /// Engine hook after a successful graph capture: a live CUDA graph now
    /// references the per-layer KV buffers. Freezes quantized-KV growth +
    /// the capture-time seq ceiling. Default no-op for non-graph backends.
    fn mark_graph_captured(&mut self) {}

    /// The generation of the graphs the engine keeps for the next request, `None` for none.
    fn note_graphs_kept(&mut self, _at: Option<u64>) {}

    /// A graph of the decode was recorded.
    fn note_graphs_recorded(&mut self) {}

    /// Engine hook after each graph-replayed decode token: sync host-side
    /// KV bookkeeping (`current_seq_len`) to the post-token length `_len`.
    /// Replays advance the quantized caches device-side only; without this
    /// the next request's trim/prefix-reuse operates on stale lengths.
    fn sync_kv_len_for_graph(&mut self, _len: usize) {}

    /// Drop captured-region transient tensors (lifetime-extension handles)
    /// WITHOUT dropping the stable graph buffers. Engine calls this before
    /// (re)allocating the capture arena those transients may live in.
    fn clear_graph_transients(&mut self) {}

    /// per-token re-capture for archs whose captured graphs hold
    /// position-dependent pointers (phi2). Auto-on for phi2 only.
    fn recapture_each_token(&self) -> bool {
        false
    }

    /// CUDA device ordinals in this model's device map (for PTX prewarm).
    #[cfg(feature = "gpu")]
    fn cuda_device_ordinals(&self) -> HashSet<usize> {
        HashSet::new()
    }

    /// Per-layer device map segments `(device_label, ordinal, layer_start,
    /// layer_end)` for the GUI topology view. Empty = caller falls back to a
    /// single-entry heuristic on the primary device.
    fn device_layer_distribution(&self) -> Vec<(String, usize, u32, u32)> {
        Vec::new()
    }

    /// For a placement that streams its weights from the host and keeps a resident set on the
    /// cards, the bytes resident on each card: `(ordinal, bytes)`. `None` for a model whose
    /// layers have fixed device homes, which `device_layer_distribution` already reports. This
    /// is what keeps a card-resident streamed model from being drawn as living on the CPU.
    fn card_residency(&self) -> Option<Vec<(usize, u64)>> {
        None
    }

    // --- Vision ---------------------------------------------------------

    /// Whether this model is a vision model (accepts images)
    fn is_vision_model(&self) -> bool {
        false
    }

    /// True iff the model splices a Qwen3-VL vision tower's embeddings into its text stream
    /// (`forward_qwen35_image`), NOT the moondream `encode_image`/`forward_with_img` prepend
    /// path.
    fn is_qwen35_vision(&self) -> bool {
        false
    }

    /// qwen35 vision image-token sentinel id (the single prompt token that
    /// `forward_qwen35_image` expands in place to `n_merged` copies). The
    /// engine's prompt clamp must preserve it - the generic BOS+tail clamp
    /// would drop a front-positioned sentinel and fail the request.
    fn qwen35_image_token(&self) -> Option<u32> {
        None
    }

    /// Encode an image through the vision encoder (Moondream only).
    /// Input: preprocessed image tensor (1, 3, 378, 378)
    /// Output: image embeddings tensor
    fn encode_image(&self, _image: &Tensor) -> crate::tensor::Result<Tensor> {
        Err(crate::tensor::Error::msg(
            "encode_image only supported on vision models".to_string(),
        ))
    }

    /// Pixtral tower? (variable-resolution: encodes from the RAW image and
    /// splices as [prefix, embeds, [IMG_END]+suffix] instead of a BOS-prepend).
    fn is_pixtral_vision(&self) -> bool {
        false
    }

    /// Pixtral: raw RGB image -> decoder-ready embeds [1, n, 5120] (with
    /// [IMG_BREAK] rows). HF-exact preprocessing at native 1024 longest-edge.
    fn encode_raw_image(&self, _img: &image::RgbImage) -> crate::tensor::Result<Tensor> {
        Err(crate::tensor::Error::msg(
            "encode_raw_image is pixtral-only".to_string(),
        ))
    }

    /// Pixtral vision prefill: splice the image embeds INSIDE the prompt as
    /// `[<s>[INST], embeds, [IMG_END] rest-of-prompt]` (transformers/llama.cpp
    /// region layout - the image must sit right after [INST] and be closed by
    /// the [IMG_END] token). `prompt_ids` = the tokenized prompt; a leading
    /// BOS/[INST] pair is absorbed into the prefix (prepended if absent).
    /// Returns (prefill logits, TOTAL sequence length) - the caller decodes
    /// from that position.
    fn forward_pixtral_spliced(
        &mut self,
        _prompt_ids: &[u32],
        _embeds: &Tensor,
        _device: &Device,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        Err(crate::tensor::Error::msg(
            "forward_pixtral_spliced is pixtral-only".to_string(),
        ))
    }

    // --- Audio ---------------------------------------------------------

    /// What a request needs to hand this model audio, `None` when it carries no speech tower.
    fn audio_input(&self) -> Option<AudioInput> {
        None
    }

    /// Mono PCM at the tower's rate to embeddings `[1, n, width]`.
    fn encode_audio(&self, _pcm: &[f32]) -> crate::tensor::Result<Tensor> {
        Err(crate::tensor::Error::msg(
            "this model carries no speech tower".to_string(),
        ))
    }

    /// Embeddings a clip of `samples` yields, known before the tower runs.
    fn audio_embeds_for(&self, _samples: usize) -> usize {
        0
    }

    /// Prefill `prompt` with the token at `at` replaced by `embeds`, a clip's or the prompt's
    /// own. Returns the last logits and the sequence length, which is the next decode position.
    fn forward_audio_spliced(
        &mut self,
        _prompt: &[u32],
        _at: usize,
        _embeds: &Tensor,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        Err(crate::tensor::Error::msg(
            "this model takes no embeddings in its prompt".to_string(),
        ))
    }

    /// Vision-aware prefill: forward with image embeddings (Moondream only).
    /// bos_token: BOS token tensor (1, 1)
    /// text_input: text token tensor (1, seq_len)
    /// image_embeds: encoded image embeddings from encode_image()
    fn forward_with_img(
        &mut self,
        _bos_token: &Tensor,
        _text_input: &Tensor,
        _image_embeds: &Tensor,
    ) -> crate::tensor::Result<Tensor> {
        Err(crate::tensor::Error::msg(
            "forward_with_img only supported on vision models".to_string(),
        ))
    }

    /// qwen35moe (Qwen3-VL) vision prefill. `prompt_tokens` carries one `image_token`
    /// sentinel per item of `items`, an image or one temporal patch of a clip, each given by
    /// its patches and grid `(gh, gw)`; each sentinel expands to `(gh/2)*(gw/2)` copies, then
    /// the tower's embeddings are spliced over them with the multi-axis rotary positions.
    /// Returns `(last_logits, next_decode_pos)` - the decode loop must use `next_decode_pos`
    /// (the continuing logical mRoPE position), not the sequence length.
    fn forward_qwen35_vision(
        &mut self,
        _prompt_tokens: &[u32],
        _items: &[(Tensor, (usize, usize))],
        _device: &Device,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        Err(crate::tensor::Error::msg(
            "forward_qwen35_vision on non-qwen35 (or non-CUDA build)".to_string(),
        ))
    }

    /// Embedding: every position's final hidden state for `prompt_tokens` with its image
    /// placeholders expanded as [`Self::forward_qwen35_vision`] expands them, one `Vec<f32>`
    /// per position in order.
    /// The call leaves no state in the cache.
    /// The caller L2-normalizes each vector.
    fn embed_all_hidden_vision(
        &mut self,
        _prompt_tokens: &[u32],
        _items: &[(Tensor, (usize, usize))],
    ) -> crate::tensor::Result<Vec<Vec<f32>>> {
        crate::tensor::bail!("this model splices no images into its text")
    }

    // --- Misc capabilities ----------------------------------------------

    fn set_early_exit_threshold(&mut self, _val: Option<f32>) {}

    /// Speculative-decode auto-tune calibrator. None keeps the opencl speculative driver
    /// inert, which is what every variant wants today.
    #[cfg(feature = "opencl")]
    fn create_calibrator(
        &self,
    ) -> Option<crate::inference::serve::speculative_config::SpeculativeCalibrator> {
        None
    }

    /// Draft forward (legacy CUDA+OpenCL spec path - removed).
    #[cfg(feature = "opencl")]
    fn forward_draft(
        &mut self,
        _x: &Tensor,
        _index_pos: usize,
    ) -> crate::tensor::Result<(Tensor, Tensor)> {
        Err(crate::tensor::Error::msg(
            "speculative draft path removed".to_string(),
        ))
    }

    /// Verify forward (legacy CUDA+OpenCL spec path - removed).
    #[cfg(feature = "opencl")]
    fn forward_verify_batch(
        &mut self,
        _states: &[(Tensor, usize)],
        _base_pos: usize,
    ) -> crate::tensor::Result<Vec<Tensor>> {
        Err(crate::tensor::Error::msg(
            "speculative verify path removed".to_string(),
        ))
    }

    /// Trim CUDA KV caches only (legacy spec rollback - no-op now).
    #[cfg(feature = "opencl")]
    fn trim_cuda_kv(&mut self, _seq_len: usize) {}

    /// Trim OpenCL KV caches only (legacy spec rollback - no-op now).
    #[cfg(feature = "opencl")]
    fn trim_opencl_kv(&mut self, _seq_len: usize) {}

    // --- Engine-side downcast hooks -------------------------------------

    /// Moondream? (drives the engine's moondream CUDA-graph decode path).
    fn is_moondream(&self) -> bool {
        false
    }

    /// Concrete moondream model access for the engine's graph capture path.
    fn moondream_mut(&mut self) -> Option<&mut moondream::Model> {
        None
    }

    /// The continuous-batch worker, when this model is CB-served. The serial
    /// decode methods are NEVER called on a CB-served model - requests are
    /// delegated to the `ContinuousServer`.
    /// The batched-decode server this model is served through, when it is. The generic
    /// continuous-batch server and the DeepSeek batch worker both provide one; the serial decode
    /// methods are never called on a batch-served model - requests go to the server.
    fn batched_server(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::inference::serve::continuous_serve::BatchedServer>> {
        None
    }

    /// True when this is a `cb_eligible` GPU GenericHetero model that
    /// `cb_maybe_wrap` may move into a ContinuousServer worker.
    fn cb_eligible_gpu(&self) -> bool {
        false
    }

    /// The generic model this backend serves serially, when it serves one.
    fn generic_mut(&mut self) -> Option<&mut GenericHeteroTransformer> {
        None
    }

    /// Extract the inner `GenericHeteroTransformer` (CB-wrap stepping stone);
    /// every other backend returns itself unchanged.
    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend>;

    /// Take a batch-served model back to serial serving; a backend that is not batch-served,
    /// or cannot hand its model back, returns itself unchanged.
    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend>;
}

/// `take_generic` passthrough for every backend that is NOT GenericHetero.
macro_rules! take_generic_passthrough {
    () => {
        fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
            Err(self)
        }
        fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
            Err(self)
        }
    };
}

// ------------------------------------------------------------
// Backend wrapper structs (one per former ModelVariant arm)
// ------------------------------------------------------------

/// How a model takes audio: the rate of the clip, the prompt text the embeddings replace
/// and the width they come in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioInput {
    pub sample_rate: usize,
    /// Written where the audio goes, after `begin`; the prompt is split around it.
    pub placeholder: String,
    /// Written before the placeholder, empty for none.
    pub begin: String,
    /// Every turn is written in the bracket instruction format, not by the file's template.
    pub instruction_format: bool,
}

/// Moondream legacy path (original PyTorch state-dict naming GGUF).
pub(crate) struct MoondreamBackend(pub moondream::Model);

/// Generic hetero transformer covering Qwen2/3, Gemma3, Phi3, GLM4, StableLM, etc.
pub(crate) struct GenericBackend(pub GenericHeteroTransformer);

/// Vision-capable wrapper around GenericHetero: phi2 LM + separate
/// Ollama-style CLIP vision tower (moondream), or llama LM + Pixtral-ViT.
/// Lets vision models shipped as dual-blob Ollama packages use the generic
/// LM hot path (Q8 KV unblock, fused phi2 kernels, shared-Q8_1 QKV) instead
/// of the kernel-poor legacy QuantizedMoondream branch.
/// The tokens of a Pixtral image request before and after the image's rows.
///
/// The image opens the last user turn: the prefix runs through the prompt's last `[INST]`.
/// A prompt without `[INST]` takes `<s>[INST]` as its prefix, after its own `<s>`.
/// The suffix starts with `[IMG_END]` and ends with `[/INST]`, which is added when missing.
/// The ids are the fixed control ids of the tekken vocabulary:
/// 1 `<s>`, 3 `[INST]`, 4 `[/INST]`, 13 `[IMG_END]`.
pub(crate) fn pixtral_splice(prompt: &[u32]) -> (Vec<u32>, Vec<u32>) {
    const BOS: u32 = 1;
    const INST: u32 = 3;
    const INST_END: u32 = 4;
    const IMG_END: u32 = 13;
    let (mut prefix, rest) = match prompt.iter().rposition(|&t| t == INST) {
        Some(at) => (prompt[..=at].to_vec(), &prompt[at + 1..]),
        None => (vec![INST], prompt.strip_prefix(&[BOS]).unwrap_or(prompt)),
    };
    if prefix.first() != Some(&BOS) {
        prefix.insert(0, BOS);
    }
    let mut suffix: Vec<u32> = Vec::with_capacity(rest.len() + 2);
    suffix.push(IMG_END);
    suffix.extend_from_slice(rest);
    // Raw (untemplated) prompts don't close the turn - without [/INST] the
    // model continues the user text instead of answering. Templated chat
    // prompts already end with it; only append when missing.
    if suffix.last() != Some(&INST_END) {
        suffix.push(INST_END);
    }
    (prefix, suffix)
}

pub(crate) struct GenericVisionBackend {
    pub text: GenericHeteroTransformer,
    pub vision: VisionTower,
}

/// Continuous-batch serving: a `cb_eligible` dense model (Qwen2/3) moved into
/// a background `ContinuousServer` worker that multiplexes concurrent requests
/// into batched paged decode (the throughput-vs-vLLM path). The serial decode
/// methods are NEVER called on this variant - requests are delegated to the
/// worker via `ContinuousServer::submit_sampled`.
pub(crate) struct ContinuousBackend(
    pub std::sync::Arc<crate::inference::serve::continuous_serve::ContinuousServer>,
    /// The formats the moved model's projections run in, read before the move.
    pub Option<String>,
);

/// Transient sentinel used ONLY while swapping a loaded GenericHetero model
/// into a Continuous worker (`std::mem::replace` placeholder) - never stored
/// or used; any method call on it is a bug.
pub(crate) struct TakenBackend;

// Safety: Mutex<> provides exclusive access, preventing concurrent RefCell
// mutation (contract inherited from the old `unsafe impl Send for ModelVariant`).
unsafe impl Send for MoondreamBackend {}
unsafe impl Send for GenericBackend {}
unsafe impl Send for GenericVisionBackend {}
unsafe impl Send for ContinuousBackend {}

// ------------------------------------------------------------
// Trait impls
// ------------------------------------------------------------

impl ModelBackend for MoondreamBackend {
    fn forward(&mut self, x: &Tensor, _index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.0.text_model().forward(x)
    }

    fn is_vision_model(&self) -> bool {
        true
    }

    fn encode_image(&self, image: &Tensor) -> crate::tensor::Result<Tensor> {
        #[allow(unused_imports)]
        use crate::tensor::Module;
        image.apply(self.0.vision_encoder())
    }

    fn forward_with_img(
        &mut self,
        bos_token: &Tensor,
        text_input: &Tensor,
        image_embeds: &Tensor,
    ) -> crate::tensor::Result<Tensor> {
        self.0
            .text_model()
            .forward_with_img(bos_token, text_input, image_embeds)
    }

    fn is_moondream(&self) -> bool {
        true
    }

    fn moondream_mut(&mut self) -> Option<&mut moondream::Model> {
        Some(&mut self.0)
    }

    take_generic_passthrough!();
}

impl GenericBackend {
    /// The snapshot of an earlier prompt this one extends, restored and advanced over the new
    /// tokens, with whether tokens were prefilled; `None` when there is none.
    fn restore_prefix_and_advance(
        &mut self,
        prompt: &[u32],
    ) -> crate::tensor::Result<Option<(Tensor, bool)>> {
        // A snapshot of an earlier prompt that this one extends - the previous turn of a
        // conversation - is restored and advanced over the new tokens. With a disk cache the
        // stored states stand in for the in-memory ones when there is none, and a prompt no
        // state covers is prefilled here too, so the states it passes are kept.
        let cache = self.0.state_cache();
        // The position the conversation's next turn shares with this prompt, when it falls
        // inside the part still to read.
        let boundary = self
            .0
            .prefix_boundary()
            .filter(|&b| b > 0 && b < prompt.len());
        let (covered, logits) = match self.0.restore_prefix(prompt, false)? {
            Some((covered, logits)) => (covered, logits),
            None => match &cache {
                Some(cache) if prompt.len() > 1 => {
                    let covered = cache.restore(&mut self.0, prompt);
                    // The reply reports the tokens the stored state spared reading.
                    self.0.set_prefix_covered(covered);
                    if covered == 0 {
                        self.0.trim_kv(0);
                    }
                    (covered, None)
                }
                // Nothing kept to start from: a prompt with a boundary is read here, from a
                // fresh state, so the state at the boundary is kept on the way.
                _ if boundary.is_some() && self.0.is_recurrent() => {
                    self.0.trim_kv(0);
                    (0, None)
                }
                _ => return Ok(None),
            },
        };
        if covered == prompt.len() {
            return Ok(logits.map(|l| (l, false)));
        }
        // The rest of the prompt is prefilled here: the card's memory lent to the caches is
        // taken back for it, as for any prefill.
        self.prepare_prefill(covered, prompt.len() - covered);
        let chunk =
            self.serial_prefill_rows(prompt.len() - covered, prefill_sizing(self.prefill_shape()));
        // A card running out of memory is answered by a smaller chunk, read from the restored
        // state: its recurrent states are copied to host memory before the first pass, and a
        // pass that failed is rewound to that copy.
        // A pass that runs out of memory goes on from the last state it kept.
        // A failure that a new placement answers ends the request's read here, the prompt read
        // so far stored for the read after the re-plan.
        // Any other failure ends in the caller prefilling the whole prompt from position 0,
        // which starts a fresh state.
        let logits = match &cache {
            Some(cache) => {
                let (per_token, fixed) = {
                    let sh = self.prefill_shape();
                    (sh.bytes_per_token, sh.fixed_bytes)
                };
                let history = self.prefill_history_bytes(prompt.len());
                // Without the copy, a replay restores the state from the disk store.
                let restored = match covered > 0 {
                    true => match self.0.recurrent_checkpoint_on_host() {
                        Ok(saved) => Some(saved),
                        Err(e) => {
                            tracing::info!(
                                "state cache prefill: the state at token {covered} is not copied \
                                 to host memory ({e}); a replay takes it from the store"
                            );
                            None
                        }
                    },
                    false => None,
                };
                let free_now = crate::inference::place::vram_manager::free_on_cards(
                    self.prefill_shape().cards,
                ) as usize;
                let first =
                    self.chunk_for_prompt(start_chunk(chunk, per_token, free_now), prompt.len());
                let cards = self.prefill_shape().cards;
                // The states the passes kept on the way, and the position the next pass starts
                // from, where the model stands while `standing` holds.
                let mut grid = Vec::new();
                let mut from = covered;
                let mut standing = true;
                let started = std::time::Instant::now();
                let walked = crate::inference::place::recover::shrink_on_oom(
                    "state cache prefill",
                    first,
                    halved_chunk_within(prompt.len() - covered),
                    |c| {
                        let want = (c * per_token.max(1) + fixed) as u64;
                        crate::inference::place::vram_manager::ensure_gpu_headroom_blocking(
                            "llm", want,
                        )
                    },
                    |c| {
                        crate::inference::place::vram_manager::forget_oom_notes();
                        if !standing {
                            #[cfg(test)]
                            PREFILL_REPLAYS.with(|r| r.set(r.get() + 1));
                            // A failed pass is answered first by the memory only later requests
                            // use.
                            self.reclaim_for_chunk((c * per_token.max(1) + fixed) as u64 + history);
                            grid.clear();
                            from = covered;
                            match &restored {
                                Some(saved) => self.0.rewind_to(covered, saved)?,
                                None => {
                                    self.0.trim_kv(0);
                                    if covered > 0 && cache.restore(&mut self.0, prompt) != covered
                                    {
                                        return Err(crate::tensor::Error::msg(
                                            "state cache: the stored state went away during a \
                                             replay"
                                                .to_string(),
                                        ));
                                    }
                                }
                            }
                        }
                        standing = false;
                        // A model that has not measured a forward reads one chunk first.
                        // The caches then take the prompt's positions, before the chunks that
                        // follow.
                        // The rest takes the chunk the cards hold beside the prompt once a row's
                        // bytes are known.
                        let mut c = c;
                        let mut head = self.measures_rows_first(prompt.len() - from, c);
                        // The pass stops at the boundary once, and the state there joins the
                        // grid: the prompt of the conversation's next turn begins with it.
                        let mut stop_at = boundary.filter(|&b| b > from);
                        let e = loop {
                            if !head {
                                self.reserve_prompt_cache(prompt.len())?;
                            }
                            let end = match head {
                                true => from + c,
                                false => prompt.len(),
                            };
                            let end = stop_at.map_or(end, |b| end.min(b));
                            let stride = cache.stride(c, prompt.len() - from);
                            let pass = self.0.prefill_with_grid_into(
                                &prompt[..end],
                                from,
                                c,
                                stride,
                                cache.layout(),
                                &mut grid,
                            );
                            match pass {
                                Ok(logits) if end == prompt.len() => return Ok(logits),
                                Ok(_) => {
                                    if stop_at == Some(end) {
                                        stop_at = None;
                                        match self.0.capture_point(end, cache.layout()) {
                                            Ok(p) => grid.push(p),
                                            Err(e) => tracing::info!(
                                                "state cache prefill: the state at the boundary \
                                                 {end} is not kept ({e})"
                                            ),
                                        }
                                    }
                                    from = end;
                                    head = false;
                                    self.reserve_prompt_cache(prompt.len())?;
                                    c = self.chunk_for_prompt(c, prompt.len());
                                }
                                Err(e) => break e,
                            }
                        };
                        // A pass that ran out of memory goes on from the last state it kept.
                        if crate::inference::place::ladder::is_out_of_memory(&e) {
                            if let Some(p) = grid.last() {
                                match self.0.resume_at(p) {
                                    Ok(true) => {
                                        tracing::info!(
                                            "state cache prefill: the next pass reads on from the \
                                             state kept at token {}",
                                            p.pos
                                        );
                                        from = p.pos;
                                        standing = true;
                                    }
                                    Ok(false) => {}
                                    Err(e) => tracing::info!(
                                        "state cache prefill: the kept state at token {} is not \
                                         taken back ({e}); the next pass reads from the start",
                                        p.pos
                                    ),
                                }
                            }
                        }
                        Err(placed_elsewhere(cards, e))
                    },
                );
                let secs = started.elapsed().as_secs_f64();
                match walked {
                    Ok((logits, used)) => {
                        remember_shrunk_chunk(used, chunk, prompt.len() - covered, free_now);
                        cache.tuning().prefilled(prompt.len() - covered, secs);
                        cache.save(&self.0, prompt, grid, Some(secs));
                        return Ok(Some((logits, true)));
                    }
                    Err(e) => {
                        // The prompt read so far is stored, so the request read again after a
                        // new placement starts from it.
                        if standing && from > covered {
                            grid.retain(|p| p.pos < from);
                            cache.save(&self.0, &prompt[..from], grid, Some(secs));
                        }
                        Err(e)
                    }
                }
            }
            None => {
                // The state at the boundary is kept between the two spans: the prompt of the
                // conversation's next turn begins with it. The end of this prompt is kept
                // only when there is no boundary.
                let mut at = covered;
                let mut kept = false;
                let mut walk = Ok(None);
                if let Some(b) = boundary.filter(|&b| b > covered) {
                    walk = self.prefill_span(prompt, at, b, chunk).map(Some);
                    if walk.is_ok() {
                        at = b;
                        // The state goes on the cards, before the extra expert slots, else to
                        // host memory (see [`keep_state`]).
                        // The rest of the prompt is then read beside it.
                        let mut keeper = BoundaryKeeper {
                            backend: self,
                            prefix: &prompt[..b],
                            refused: None,
                        };
                        let place = keep_state(&mut keeper);
                        let refused = keeper.refused;
                        kept = place != StateKept::Dropped;
                        match place {
                            StateKept::Cards => {}
                            StateKept::Host => tracing::info!(
                                "conversation state at token {b} kept in host memory: the cards \
                                 have no room for it; the next turn takes it back from there"
                            ),
                            StateKept::Dropped => tracing::info!(
                                "conversation state at token {b} not kept: the cards have no \
                                 room for it, {}, and {}; the next turn reads its prompt whole",
                                refused.unwrap_or("the host does not take it"),
                                self.0.disk_tier(&prompt[..b])
                            ),
                        }
                    }
                }
                if walk.is_ok() {
                    walk = self.prefill_span(prompt, at, prompt.len(), chunk).map(Some);
                }
                self.0.set_prefix_covered(covered);
                match walk {
                    Ok(logits) => Ok((logits, kept)),
                    Err(e) => Err(e),
                }
            }
        };
        let (logits, kept) = match logits {
            Ok((Some(logits), kept)) => (logits, kept),
            Ok((None, _)) => return Ok(None),
            Err(e) => {
                // A card that ran out of memory keeps the state kept for this prompt: the
                // request's out-of-memory ladder reads the prompt on from it, on the model as
                // it is or placed again.
                let oom = crate::inference::place::ladder::is_out_of_memory(&e);
                match oom {
                    true => self.0.trim_kv_keeping_state_for(prompt),
                    false => self.0.trim_kv(0),
                }
                self.0.set_prefix_covered(0);
                // An abandoned request reads nothing more.
                if crate::request_metrics::prefill_cancelled() {
                    return Err(e);
                }
                // A cold prefill of the whole prompt needs more of the same cards than the
                // continuation that ran out.
                if oom {
                    return Err(e);
                }
                tracing::warn!("prefix snapshot advance failed ({e}); prefilling the whole prompt");
                return Ok(None);
            }
        };
        Ok(Some((logits, !kept)))
    }

    /// Keeps the state the model stands at after `prefix` for the conversation's next turn.
    /// False when the cards have no room for it or the copy failed.
    fn keep_boundary(&mut self, prefix: &[u32]) -> bool {
        match self.0.snapshot_boundary(prefix) {
            Ok(kept) => kept,
            Err(e) => {
                tracing::warn!("conversation state not kept: {e}");
                false
            }
        }
    }

    /// Reads `prompt[from..to]` at position `from` in chunks, smaller after a card runs out of
    /// memory. A recurrent state cannot be cut back, so it is copied before the span and put
    /// back before a replay.
    fn prefill_span(
        &mut self,
        prompt: &[u32],
        from: usize,
        to: usize,
        chunk: usize,
    ) -> crate::tensor::Result<Tensor> {
        let rows = to - from;
        let span = Tensor::new(&prompt[from..to], &crate::tensor::Device::Cpu)?.unsqueeze(0)?;
        let checkpoint = if from > 0 {
            Some(self.0.recurrent_checkpoint()?)
        } else {
            None
        };
        let shape = self.prefill_shape();
        // A row far into the prompt makes more against the positions before it.
        let (per_token, fixed) = (
            shape.bytes_per_token + self.0.prefill_row_bytes_at(to) as usize,
            shape.fixed_bytes,
        );
        let free_now = crate::inference::place::vram_manager::free_on_cards(shape.cards) as usize;
        let first = start_chunk(chunk, per_token, free_now).min(rows.max(1));
        let first = match rows > first {
            true => self.chunk_for_prompt(first, to),
            false => first,
        };
        // A chunk a layer-major pass would refuse is halved before it runs, as the refusal
        // would halve it, so the prompt is read in the same chunks without the refused tries.
        // A card that does not hold a chunk of 1 row keeps the chunk: the pass runs it, or its
        // refusal places the model again.
        let mut first = first;
        let halved = halved_chunk_within(rows);
        let floor = self.0.layer_major_holds_chunk(1, from, to);
        while floor && !self.0.layer_major_holds_chunk(first, from, to) {
            match halved(first) {
                Some(half) => first = half,
                None => break,
            }
        }
        let resumes = !self.0.is_recurrent();
        let history = self.prefill_history_bytes(to);
        let mut done = 0usize;
        let mut replay = false;
        let (logits, used) = crate::inference::place::recover::shrink_on_oom(
            "prefill",
            first,
            halved,
            |c| {
                let want = (c * per_token.max(1) + fixed) as u64 + history;
                crate::inference::place::vram_manager::ensure_gpu_headroom_blocking("llm", want)
            },
            |c| {
                crate::inference::place::vram_manager::forget_oom_notes();
                if replay {
                    // A failed pass is answered first by the memory only later requests use.
                    self.reclaim_for_chunk((c * per_token.max(1) + fixed) as u64 + history);
                    if !resumes {
                        done = 0;
                    }
                    self.0.trim_kv(from + done);
                    if let (false, Some(saved)) = (resumes, &checkpoint) {
                        self.0.recurrent_rewind(saved)?;
                    }
                }
                replay = true;
                // A model that has not measured a forward reads one chunk first.
                // The caches then take the span's positions, before the chunks that follow.
                // The rest takes the chunk the cards hold beside the prompt once a row's bytes
                // are known.
                let mut c = c;
                let head = self.measures_rows_first(rows - done, c);
                if head {
                    self.forward_prefill_with_chunk(&span, from, done + c, c, &mut done)
                        .map_err(|e| placed_elsewhere(shape.cards, e))?;
                }
                self.reserve_prompt_cache(to)?;
                if head {
                    c = self.chunk_for_prompt(c, to);
                }
                self.forward_prefill_with_chunk(&span, from, rows, c, &mut done)
                    .map_err(|e| placed_elsewhere(shape.cards, e))
            },
        )?;
        remember_shrunk_chunk(used, chunk, rows, free_now);
        Ok(logits)
    }

    /// The card memory a prefill of the `tokens` rows from position `from` asks for: the chunk the
    /// plan kept room for, the smallest chunk, and the chunk with the rows the caches grow by.
    pub(crate) fn prefill_room_need(&self, from: usize, tokens: usize) -> (u64, u64, u64) {
        let rows = tokens.min(self.prefill_shape().reserve_rows.max(1));
        let history = self.prefill_history_bytes(from + tokens);
        // A prompt read layer by layer keeps every row's residual between layers beside the
        // chunk's work: the whole prompt then crosses each layer's experts once.
        // The need is counted as a pass holds it live, with the blocks the pool keeps beside it.
        let span = (tokens as u64).saturating_mul(self.0.layer_major_row_bytes());
        let at_end = self.0.prefill_row_bytes_at(from + tokens);
        let need = self
            .0
            .as_held(
                self.chunk_need(rows, history)
                    .saturating_add(rows as u64 * at_end)
                    .saturating_add(span),
            )
            .saturating_add(self.0.pool_slack());
        let least = self
            .chunk_need(rows.min(prefill_tile_rows()), history)
            .saturating_add(rows.min(prefill_tile_rows()) as u64 * at_end);
        // The prompt's rows join the cache beside the chunk's work, as the caches grow to hold
        // them.
        let with_rows = need.saturating_add(self.prompt_cache_growth(from, tokens));
        (need, least, with_rows)
    }

    /// Before a prefill is sized: when the cards have less free than the chunk the plan kept
    /// room for needs, the caches give back what they hold past the request, the pools are
    /// handed back, then card memory that only serves later requests is given back, the
    /// cheapest to lose first (see [`take_prefill_room`]).
    /// A conversation state is given back only when the cards lack room even for one tile of
    /// the products.
    fn make_room_for_prefill(&mut self, from: usize, tokens: usize) {
        let (need, least, with_rows) = self.prefill_room_need(from, tokens);
        self.give_back_kept_pool(with_rows);
        // Without a card the kept states sit in host memory, which a prefill does not take.
        if self.0.free_device_memory().is_none() {
            return;
        }
        // The room the caches hold past the prompt and the answer serves no request: it goes
        // back before anything a later request uses.
        #[cfg(test)]
        let every = FIT_CACHES_EVERY_PREFILL.with(|c| c.get());
        #[cfg(not(test))]
        let every = false;
        if every || self.0.free_device_memory().unwrap_or(0) < with_rows {
            self.0.fit_caches_to(self.0.context_need(), with_rows);
        }
        // The tightest free memory of the model's own cards, read from the driver, again after
        // the pools are handed back, without enumerating every card of the machine.
        if self.0.free_device_memory().unwrap_or(0) < with_rows {
            self.0.hand_back_pools();
        }
        let growth = self.prompt_cache_growth(from, tokens);
        self.free_room_for_chunk(need.saturating_add(growth), least.saturating_add(growth));
    }

    /// Card bytes the caches of the tightest card take as they grow to hold the `tokens` rows of
    /// a prompt from position `from`.
    fn prompt_cache_growth(&self, from: usize, tokens: usize) -> u64 {
        self.0
            .history_growth_by_card(from + tokens)
            .iter()
            .map(|&(_, g)| g)
            .max()
            .unwrap_or(0)
    }

    /// Card bytes a chunk of `rows` rows takes beside the `history` its layers read back.
    /// The cuBLAS workspace a forward's products take joins the chunk, as the plan's work
    /// reserve counts it.
    fn chunk_need(&self, rows: usize, history: u64) -> u64 {
        chunk_bytes(&self.prefill_shape(), rows, history)
            .saturating_add(crate::inference::place::runtime_demand::CUBLAS_WORKSPACE_BYTES)
    }

    /// Gives back card memory that only serves later requests, in the order of
    /// [`take_prefill_room`], until the model's cards have `need` bytes free, or `least` for the
    /// conversation states. True when anything was given back.
    fn free_room_for_chunk(&mut self, need: u64, least: u64) -> bool {
        let before = self.0.free_device_memory().unwrap_or(0);
        if before >= need {
            return false;
        }
        let held = self.0.kv_snapshot_bytes();
        let gave = take_prefill_room(need, least, &mut BackendRoom(self));
        if gave.is_empty() {
            return false;
        }
        tracing::info!(
            "prefill: {} MB free of the {} MB a chunk needs ({} MB for the smallest chunk); \
             given back: {gave:?}; free now {} MB, kept states went from {} MB to {} MB",
            before >> 20,
            need >> 20,
            least.min(need) >> 20,
            self.0.free_device_memory().unwrap_or(0) >> 20,
            held >> 20,
            self.0.kv_snapshot_bytes() >> 20
        );
        true
    }

    /// Has the other models on this model's cards give back what they keep for their later
    /// requests until each card has `need` bytes free: their conversation states when `states`,
    /// what they make again at no cost to a conversation otherwise.
    /// True when any gave anything back.
    fn others_make_room(&self, need: u64, states: bool) -> bool {
        use crate::inference::place::reclaim::{Kind, KINDS};
        let kinds: Vec<Kind> = KINDS
            .into_iter()
            .filter(|&k| (k == Kind::Snapshots) == states)
            .collect();
        // This model holds its own state while it runs, so it gives back nothing it uses.
        let me = "";
        let mut given = false;
        for card in self.0.card_ordinals() {
            given |= crate::inference::place::reclaim::make_room_of(
                card,
                need,
                me,
                || crate::inference::place::reclaim::free_on_card(card),
                &kinds,
            );
        }
        given
    }

    /// Gives back card memory that only serves later requests until `need` bytes are free or
    /// none is left; true when anything was given back.
    /// A pass that ran out of memory at its chunk has no smaller chunk to count on: every kind
    /// is asked for `need`.
    fn reclaim_for_chunk(&mut self, need: u64) -> bool {
        // A pass that ran out of memory takes the kept pool first, whatever the cards read.
        if self.give_back_kept_pool(u64::MAX) {
            return true;
        }
        if self.0.free_device_memory().is_none() {
            return false;
        }
        let free = crate::inference::place::vram_manager::tightest_free_on_cards(
            self.prefill_shape().cards,
        );
        // The pass failed with this much free: the next one needs more than the cards read.
        let need = need.max(free.saturating_add(1));
        self.free_room_for_chunk(need, need)
    }

    /// The bytes `rows` rows of this model's cache take at full width, K and V of every layer.
    fn kv_rows_bytes(&self, rows: usize) -> u64 {
        let (layers, n_kv, head_dim) = self.0.kv_layout();
        (rows * layers * 2 * n_kv * head_dim * crate::tensor::DType::F16.size_in_bytes()) as u64
    }

    /// Gives back the paged pool a batch worker left with the model when the model's cards have
    /// less than `need` bytes free.
    /// The serial path then takes that room, and the next worker sizes a new pool.
    /// True when a pool was given back.
    fn give_back_kept_pool(&mut self, need: u64) -> bool {
        #[cfg(feature = "gpu")]
        if let Some(pool) = self.0.take_parked_pool() {
            // The pools the driver does not count as free are handed back before a second read.
            let mut free = self.0.free_device_memory().unwrap_or(0);
            if free < need {
                self.0.hand_back_pools();
                free = self.0.free_device_memory().unwrap_or(0);
            }
            if free >= need {
                self.0.park_pool(pool);
                return false;
            }
            let (blocks, _) = pool.size();
            drop(pool);
            self.0.hand_back_pools();
            crate::inference::place::vram_manager::residency_changed();
            tracing::info!(
                "serial path: {} MB free on its cards; the batch worker's kept pool of {blocks} \
                 blocks is given back",
                free >> 20
            );
            return true;
        }
        let _ = need;
        false
    }
}

impl ModelBackend for GenericBackend {
    fn running_format(&self) -> Option<String> {
        self.0.running_format()
    }

    fn prompt_rooms(&self, upto: usize) -> Vec<CardRoom> {
        // The pools' free blocks count as free: the prompt's own allocations take them.
        crate::inference::place::ladder::release_pools();
        self.0.prompt_card_rooms(upto)
    }

    fn reserve_prompt_cache(&mut self, upto: usize) -> crate::tensor::Result<()> {
        self.0.reserve_prompt_caches(upto)
    }

    fn set_answer_tokens(&mut self, tokens: usize) {
        self.0.set_answer_tokens(tokens);
    }

    fn reclaim_prefill_room(&mut self, need: u64) -> bool {
        self.reclaim_for_chunk(need)
    }

    fn prefill_history_bytes(&self, upto: usize) -> u64 {
        self.0.prefill_history_bytes(upto)
    }

    fn prefill_row_bytes_at(&self, upto: usize) -> u64 {
        self.0.prefill_row_bytes_at(upto)
    }

    #[cfg(feature = "gpu")]
    fn hold_kept_graphs(
        &mut self,
        graphs: Box<dyn std::any::Any + Send>,
        record_secs: f64,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        self.0.hold_kept_graphs(graphs, record_secs)
    }

    #[cfg(feature = "gpu")]
    fn take_kept_graphs(&mut self) -> Option<Box<dyn std::any::Any + Send>> {
        self.0.take_kept_graphs()
    }

    fn measured_prefill_row_bytes(&self) -> u64 {
        self.0.measured_prefill_row_bytes()
    }

    fn seed_prefill_row_bytes(&self, bytes: u64) {
        self.0.seed_prefill_row_bytes(bytes);
    }

    /// A model whose forwards read routed experts that no card keeps takes the rows the cards
    /// afford, at most `rows`, as the batch worker does.
    /// It takes all `rows` when no card is measured.
    /// Any other model takes the sized chunk.
    fn serial_prefill_rows(&self, rows: usize, sizing: PrefillSizing) -> usize {
        if !self.0.wide_forwards_read_experts() {
            return sizing.chunk;
        }
        let afforded = sizing.tightest_free.map_or(usize::MAX, |free| {
            affordable_rows(free as usize, &self.prefill_shape()).max(sizing.chunk)
        });
        let chunk = afforded.min(rows).max(1);
        tracing::info!(
            "serial prefill of {rows} rows: forwards of {chunk} rows, the forwards read routed \
             experts no card keeps"
        );
        chunk
    }

    fn prepare_prefill(&mut self, from: usize, tokens: usize) {
        #[cfg(test)]
        PREFILL_HOLDS_MEMORY.with(|c| c.set(true));
        #[cfg(test)]
        if PREFILL_TAKES_KEPT_STATES.with(|c| c.get()) {
            self.0.drop_kv_snapshots_for(u64::MAX);
        }
        self.0.begin_context_need(from + tokens);
        // The states kept in host memory give way to the prefill as those on the cards do.
        self.0.yield_host_states();
        self.make_room_for_prefill(from, tokens);
        self.0.reserve_context(from + tokens);
        let t = std::time::Instant::now();
        // The chunk's rows make their share against the positions before the prompt's end.
        // The caches grow to hold the prompt's rows before the pass reads them.
        let rows = tokens.min(self.prefill_shape().reserve_rows.max(1)) as u64;
        let history = self.prefill_history_bytes(from + tokens)
            + rows * self.prefill_row_bytes_at(from + tokens)
            + self.prompt_cache_growth(from, tokens);
        let lent = self.0.lend_expert_cache(tokens, history);
        if lent > 0 {
            tracing::debug!(
                "prefill of {tokens} rows: {lent} layers lent their extra expert slots in {:?}",
                t.elapsed()
            );
        }
        #[cfg(feature = "gpu")]
        self.0.price_kept_graphs(from, tokens);
        // The chunk is sized from the memory the cards have now, the lent slots included.
        crate::inference::place::vram_manager::residency_changed();
    }

    fn finish_prefill(&mut self) {
        #[cfg(test)]
        PREFILL_HOLDS_MEMORY.with(|c| c.set(false));
        // The caches take the room of the answer while the expert slots are still lent.
        if let Some(pos) = self.0.kv_len() {
            self.0.grow_caches_ahead(pos);
        }
        let t = std::time::Instant::now();
        match self.0.return_expert_cache() {
            Ok(0) => {}
            Ok(copied) => tracing::debug!(
                "the extra expert slots are back, {copied} experts copied in {:?}",
                t.elapsed()
            ),
            Err(e) => tracing::warn!("the extra expert slots did not come back: {e}"),
        }
    }

    fn finish_decode(&mut self) {
        self.0.note_decode_end();
    }

    fn forward_prefill_with_chunk(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        seq_len: usize,
        chunk_tokens: usize,
        done: &mut usize,
    ) -> crate::tensor::Result<Tensor> {
        #[cfg(test)]
        if chunk_tokens > FORCED_CHUNK_ROWS.with(|c| c.get()) {
            // A card with room for fewer rows than asked: the failure lands after part of the
            // chunk was read, as a real one does.
            self.forward(&x.narrow(1, *done, 1)?, index_pos + *done)?;
            return Err(crate::tensor::Error::msg(
                "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".to_string(),
            ));
        }
        crate::request_metrics::note_prefill(*done, seq_len)?;
        if self.0.layer_major_pays(seq_len - *done, chunk_tokens) {
            // Every layer sees every row before the next layer starts: the pass completes
            // whole or not at all.
            let rest = x.narrow(1, *done, seq_len - *done)?;
            let logits = self
                .0
                .forward_prefill_layer_major(&rest, index_pos + *done, chunk_tokens);
            if logits
                .as_ref()
                .is_err_and(crate::inference::place::recover::is_work_out_of_memory)
            {
                self.0
                    .note_prefill_shortfall(chunk_tokens, index_pos + seq_len);
            }
            let logits = logits?;
            *done = seq_len;
            crate::request_metrics::note_prefill(seq_len, seq_len)?;
            return Ok(logits);
        }
        let chunk_tokens = chunk_tokens.max(1);
        let mut off = *done;
        let mut last: Option<Tensor> = None;
        while off < seq_len {
            let n = chunk_tokens.min(seq_len - off);
            #[cfg(test)]
            {
                let (rows, wider) = FORCED_LATE_OOM.with(|c| c.get());
                if chunk_tokens > wider && off >= rows {
                    return Err(crate::tensor::Error::msg(
                        "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
                            .to_string(),
                    ));
                }
                PREFILL_ROWS_READ.with(|c| c.set(c.get() + n));
                PREFILL_WIDEST_CHUNK.with(|c| c.set(c.get().max(n)));
            }
            let chunk = x.narrow(1, off, n)?;
            let mark = self.0.prefill_forward_mark();
            let out = self.forward(&chunk, index_pos + off);
            if out
                .as_ref()
                .is_err_and(crate::inference::place::recover::is_work_out_of_memory)
            {
                self.0.note_prefill_shortfall(n, index_pos + off + n);
            }
            last = Some(out?);
            self.0.note_prefill_forward(&mark, n, index_pos + off + n);
            if tracing::enabled!(tracing::Level::DEBUG) {
                tracing::debug!(
                    "prefill chunk of {n} rows at {}: {} MB free on the tightest card",
                    index_pos + off,
                    crate::inference::place::vram_manager::tightest_free_on_cards(
                        self.prefill_shape().cards
                    ) >> 20
                );
            }
            off += n;
            *done = off;
            crate::request_metrics::note_prefill(off, seq_len)?;
        }
        last.ok_or_else(|| crate::tensor::Error::msg("empty prefill".to_string()))
    }

    #[cfg(feature = "audio")]
    fn audio_input(&self) -> Option<AudioInput> {
        let tower = self.0.audio_tower()?;
        Some(AudioInput {
            sample_rate: tower.sample_rate(),
            placeholder: tower.facts().placeholder.to_string(),
            begin: tower.facts().begin.to_string(),
            instruction_format: tower.facts().instruction_format,
        })
    }

    #[cfg(feature = "audio")]
    fn encode_audio(&self, pcm: &[f32]) -> crate::tensor::Result<Tensor> {
        self.0
            .audio_tower()
            .ok_or_else(|| {
                crate::tensor::Error::msg("this model carries no speech tower".to_string())
            })?
            .embed(pcm)
    }

    #[cfg(feature = "audio")]
    fn audio_embeds_for(&self, samples: usize) -> usize {
        self.0.audio_tower().map_or(0, |t| t.embeds_for(samples))
    }

    fn forward_audio_spliced(
        &mut self,
        prompt: &[u32],
        at: usize,
        embeds: &Tensor,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        self.0.forward_spliced_audio(prompt, at, embeds)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.0.kv_capacity())
    }

    fn segment_profile(&mut self) -> Option<SegmentProfile> {
        if self.0.segment_unsupported_reason().is_some() {
            return None;
        }
        match self.0.measure_layer_ms() {
            Ok(rates) => Some(SegmentProfile {
                rates,
                kv_quant: self.0.kv_quant(),
                kv_elems_per_token: self.0.kv_elems_per_token(),
                window: self.0.kv_capacity(),
            }),
            Err(e) => {
                tracing::warn!("layer cost not measured: {e}");
                None
            }
        }
    }

    fn adapters(&self) -> Vec<String> {
        self.0.adapters().to_vec()
    }

    fn set_adapters(
        &mut self,
        wanted: &[(String, f32)],
    ) -> crate::tensor::Result<crate::inference::load::lora::AdapterReport> {
        self.0.set_adapters(wanted)
    }

    fn select_adapters(&mut self, wanted: &[(String, f32)]) -> crate::tensor::Result<()> {
        self.0.select_adapters(wanted)
    }

    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.0.step_within_card_room(|m| m.forward(x, index_pos))
    }

    fn widest_ffn(&self) -> usize {
        self.0.widest_ffn()
    }

    fn prefill_shape(&self) -> PrefillShape {
        self.0.prefill_shape()
    }

    fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.0.forward_all(x, index_pos)
    }

    fn embed_last_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<f32>> {
        self.0.embed_last_hidden(x)
    }

    fn embed_all_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.0.embed_all_hidden(x)
    }

    fn last_hidden_at(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Vec<f32>> {
        self.0
            .step_within_card_room(|m| m.last_hidden_at(x, index_pos))
    }

    fn reads_hidden_states(&self) -> bool {
        true
    }

    fn reads_all_logits(&self) -> bool {
        true
    }

    fn trim_kv(&mut self, new_len: usize) {
        self.0.trim_kv(new_len)
    }

    fn draft_head_capture(&mut self, on: bool) -> bool {
        if !self.0.has_draft_head() {
            return false;
        }
        self.0.set_capture_feature(on);
        true
    }

    fn draft_head_tokens(&mut self, tokens: &[u32], k: usize, min_odds: f32) -> Vec<u32> {
        match self.0.draft_tokens(tokens, k, min_odds) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("draft head: {e}");
                Vec::new()
            }
        }
    }

    fn draft_head_reset(&mut self) {
        self.0.draft_reset();
    }

    fn native_draft_tokens(&mut self, next: u32, k: usize) -> Vec<u32> {
        match self.0.block_draft_tokens(next, k) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("block draft: {e}");
                Vec::new()
            }
        }
    }

    fn draft_head_vocab(&mut self, prompt: &[u32]) {
        if let Err(e) = self.0.draft_vocab_for(prompt) {
            tracing::warn!("the draft head keeps its whole vocabulary: {e}");
        }
    }

    fn tier_mailboxes(&self) -> Vec<String> {
        self.0.tier_mailboxes()
    }

    fn tier_check(&self) -> crate::tensor::Result<()> {
        self.0.tier_check()
    }

    fn tier_failure(&self) -> Option<String> {
        self.0.tier_failure()
    }

    fn step_feature(&mut self) {
        self.0.step_feature();
    }

    #[cfg(feature = "gpu")]
    fn verify_window_rows(&self) -> usize {
        self.0.verify_window_rows()
    }

    fn eager_verify_exact(&self) -> bool {
        self.0.eager_verify_exact()
    }

    fn graph_proven(&self, what: usize) -> bool {
        self.0.graph_proven(what)
    }

    fn mark_graph_proven(&mut self, what: usize) {
        self.0.mark_graph_proven(what)
    }

    #[cfg(feature = "gpu")]
    fn verify_window_prepare(&mut self, pos: usize, ids: &[u32]) -> crate::tensor::Result<()> {
        self.0.verify_window_prepare(pos, ids)
    }

    #[cfg(feature = "gpu")]
    fn forward_verify_window(&mut self, rows: usize) -> crate::tensor::Result<Tensor> {
        self.0.forward_verify_window(rows)
    }

    #[cfg(feature = "gpu")]
    fn verify_window_replayed(&mut self) {
        self.0.verify_window_replayed()
    }

    #[cfg(feature = "gpu")]
    fn verify_states_report(&self) -> String {
        self.0.verify_states_report()
    }

    #[cfg(feature = "gpu")]
    fn verify_hops_report(&self, rows: usize) -> String {
        self.0.verify_hops_report(rows)
    }

    #[cfg(feature = "gpu")]
    fn verify_step_ops(&self) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        self.0.verify_step_ops()
    }

    #[cfg(feature = "gpu")]
    fn run_verify_op(&mut self, op: usize, rows: usize) -> crate::tensor::Result<Option<Tensor>> {
        self.0.run_verify_op(op, rows)
    }

    #[cfg(feature = "gpu")]
    fn verify_window_settle(&mut self, kept: usize) -> crate::tensor::Result<()> {
        self.0.verify_window_settle(kept)
    }

    #[cfg(feature = "gpu")]
    fn plain_step_held(&mut self, token: u32, pos: usize) -> crate::tensor::Result<Vec<f32>> {
        self.0.plain_step_held(token, pos)
    }

    fn reset_kv_from(&mut self, keep: usize) {
        self.0.trim_kv(keep)
    }

    fn reset_kv_for(&mut self, prompt: &[u32]) {
        self.0.cut_for_prompt(prompt)
    }

    fn kv_rolls_back(&self) -> bool {
        self.0.kv_rolls_back()
    }

    fn kv_len(&self) -> Option<usize> {
        self.0.kv_len()
    }

    fn expert_cache_counters(&self) -> Option<(u64, u64)> {
        self.0.expert_cache_counters()
    }

    fn expert_miss_secs(&self, rows: usize) -> Option<Vec<f64>> {
        self.0.expert_miss_secs(rows)
    }

    #[cfg(feature = "gpu")]
    fn expert_profile(
        &self,
    ) -> Option<crate::inference::generic_transformer::expert_profile::ExpertProfile> {
        self.0.expert_profile()
    }

    #[cfg(feature = "gpu")]
    fn prime_expert_caches(
        &mut self,
        profile: &crate::inference::generic_transformer::expert_profile::ExpertProfile,
    ) -> crate::tensor::Result<usize> {
        self.0.prime_expert_caches(profile)
    }

    #[cfg(feature = "gpu")]
    fn rerank_hot_experts(&self) {
        self.0.rerank_hot_experts()
    }
    #[cfg(feature = "gpu")]
    fn settle_hot_experts(&self) -> bool {
        self.0.settle_hot_experts()
    }
    #[cfg(feature = "gpu")]
    fn hold_tier_steps(
        &self,
    ) -> Option<crate::inference::generic_transformer::expert_tier::StepHold> {
        self.0.hold_tier_steps()
    }

    fn placement(&self) -> Option<crate::inference::place::Placement> {
        Some(self.0.placement())
    }

    fn shift_kv_tail(&mut self, from: usize, discard: usize) -> crate::tensor::Result<()> {
        self.0.shift_kv_tail(from, discard)
    }

    fn snapshot_kv(&mut self, tokens: Vec<u32>, kv_len: usize) -> crate::tensor::Result<()> {
        self.0.snapshot_kv(tokens, kv_len)
    }
    fn snapshot_leaves_the_cards(&self) -> bool {
        self.0.has_context_shards()
    }
    fn snapshot_prefix(&mut self, prompt: &[u32], logits: &Tensor) -> crate::tensor::Result<()> {
        self.0.snapshot_prefix(prompt, logits)
    }
    fn set_prefix_boundary(&mut self, boundary: Option<usize>) {
        self.0.set_prefix_boundary(boundary);
    }
    fn prefix_covered(&self) -> usize {
        self.0.prefix_covered()
    }
    fn set_kv_lease(&mut self, lease: Option<std::time::Duration>) {
        self.0.set_kv_lease(lease);
    }
    fn try_restore_prefix(&mut self, prompt: &[u32]) -> crate::tensor::Result<Option<Tensor>> {
        let restored = self.restore_prefix_and_advance(prompt);
        self.finish_prefill();
        // The prefix snapshot is taken once the expert slots are back, so its room is measured
        // on the card the decode runs with, not on the memory the prefill borrowed.
        let Some((logits, prefilled)) = restored? else {
            return Ok(None);
        };
        if prefilled {
            self.0.snapshot_prefix(prompt, &logits)?;
        }
        Ok(Some(logits))
    }
    fn attach_state_cache(
        &mut self,
        store: std::sync::Arc<crate::inference::cache::state_disk::StateStore>,
        identity: [u8; 32],
    ) -> bool {
        self.0.attach_state_cache(store, identity)
    }
    fn set_cache_scope(&mut self, scope: crate::inference::engine::cache_scope::CacheScope) {
        self.0.set_cache_scope(scope);
    }
    fn best_kv_snapshot(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        self.0.best_kv_snapshot(prompt)
    }
    fn kept_prefixes(
        &self,
        resident: &[u32],
    ) -> Vec<crate::inference::generic_transformer::KeptPrefix> {
        self.0.kept_prefixes(resident)
    }
    fn restore_kv_snapshot(&mut self, index: usize) -> crate::tensor::Result<(Vec<u32>, usize)> {
        self.0.restore_kv_snapshot(index)
    }

    fn kv_layout(&self) -> Option<(usize, usize, usize)> {
        // A recurrent state is not rows of KV: the disk tier and the hand-over have no rows to
        // store for it.
        // A layer split across cards gives its rows whole.
        // A cache cut over cards gives its rows in the order of their positions.
        (!self.0.is_recurrent()).then(|| self.0.kv_layout())
    }
    fn kv_snapshot_ref(&self, index: usize) -> Option<(&[u32], usize)> {
        self.0.kv_snapshot_ref(index)
    }
    fn export_kv_rows(
        &self,
        index: usize,
        from: usize,
        to: usize,
    ) -> crate::tensor::Result<KvRows> {
        self.0.export_kv_rows(index, from, to)
    }
    fn export_window_rows(&self, index: usize, covered: usize) -> crate::tensor::Result<KvRows> {
        self.0.export_window_rows(index, covered)
    }
    fn import_kv_snapshot(
        &mut self,
        tokens: Vec<u32>,
        kv_len: usize,
        rows: Vec<Option<(Vec<f32>, Vec<f32>)>>,
        dtype_code: u8,
    ) -> crate::tensor::Result<()> {
        // The snapshot is built on the cards, and its restore copies it into the cache.
        let need = self.kv_rows_bytes(kv_len).saturating_mul(2);
        self.give_back_kept_pool(need);
        // The kept snapshots serve later requests: the request that asked for this one
        // takes their room first.
        if let Some(free) = self.0.free_device_memory() {
            if free < need && self.0.kv_snapshot_bytes() > 0 {
                self.0.hand_back_pools();
                let free = self.0.free_device_memory().unwrap_or(0);
                if free < need {
                    self.0.drop_kv_snapshots_for(need - free);
                    crate::inference::place::vram_manager::residency_changed();
                }
            }
        }
        self.0.import_kv_snapshot(tokens, kv_len, rows, dtype_code)
    }
    fn kv_snapshot_dtype(&self, index: usize) -> Option<u8> {
        self.0.kv_snapshot_dtype(index)
    }
    fn handover_carries_state(&self) -> bool {
        self.0.carries_handover_state()
    }
    fn state_snapshot_len(&self, prompt: &[u32]) -> Option<usize> {
        let index = self.0.state_snapshot_covering(prompt)?;
        self.0.kv_snapshot_ref(index).map(|(_, len)| len)
    }
    fn export_state_handover(
        &self,
        prompt: &[u32],
    ) -> crate::tensor::Result<Option<(usize, Vec<u8>)>> {
        let Some(index) = self.0.state_snapshot_covering(prompt) else {
            return Ok(None);
        };
        let Some((_, len)) = self.0.kv_snapshot_ref(index) else {
            return Ok(None);
        };
        Ok(Some((len, self.0.export_state(index)?)))
    }
    fn import_state_handover(
        &mut self,
        tokens: Vec<u32>,
        state: &[u8],
    ) -> crate::tensor::Result<()> {
        self.0
            .import_state(tokens, state)
            .map_err(|e| crate::tensor::Error::msg(e.to_string()))
    }

    fn capabilities(&self) -> Capabilities {
        // A recurrent state advances with every token and cannot be cut back: no trim, no
        // shift, no draft to roll back. Its decode step is captured where the mixers advance
        // it in place.
        if self.0.is_recurrent() {
            return Capabilities {
                graph_mode: true,
                // A verify of drafted rows is recorded and cut back by `trim_kv`.
                pld: true,
                native_draft: self.0.has_block_draft(),
                ..Capabilities::default()
            };
        }
        Capabilities {
            // Routed mixtures were excluded because the top-k choice follows the GEMM
            // shape, and a warm re-prefill used shapes a cold run never had - measured
            // divergent on GPU and host alike. Since reuse snaps to the cold run's chunk
            // grid the warm tail runs the exact cold shapes, expert choice included, so
            // the exclusion is lifted; the cold/warm probe on a routed model is the gate
            // that must hold.
            trim_kv: true,
            // A position learned for each slot cannot be given to another.
            shift_kv: !self.0.has_learned_positions(),
            pld: true,
            graph_mode: true,
            native_draft: self.0.has_block_draft(),
            ..Capabilities::default()
        }
    }

    fn prepare_all_kv(
        &mut self,
        x: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<(Tensor, Vec<Tensor>)> {
        self.0.prepare_all_kv(x, index_pos)
    }

    fn update_graph_state(&mut self, pos: usize) -> crate::tensor::Result<()> {
        self.0.update_graph_state(pos)
    }

    fn embed_for_graph(&mut self, x: &Tensor) -> crate::tensor::Result<()> {
        self.0.embed_for_graph(x)
    }

    #[cfg(feature = "gpu")]
    fn model_cuda_stream(&self) -> Option<std::sync::Arc<crate::tensor::cuda_ext::CudaStream>> {
        self.0.cuda_stream()
    }

    fn forward_from_hidden(&mut self) -> crate::tensor::Result<Tensor> {
        self.0.step_within_card_room(|m| m.forward_from_hidden())
    }

    #[cfg(feature = "gpu")]
    fn graph_step_ops(&self) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        self.0.step_streams()
    }

    fn run_graph_op(&mut self, op: usize) -> crate::tensor::Result<Option<Tensor>> {
        self.0.run_step_op(op)
    }

    fn needs_split_graph_path(&self) -> bool {
        self.0.needs_split_graph_path()
    }

    fn forward_from_hidden_split(
        &mut self,
        input_ids: &Tensor,
        pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        self.0
            .step_within_card_room(|m| m.forward_from_hidden_split(input_ids, pos))
    }

    fn compute_all_from_kv_captured(&mut self) -> crate::tensor::Result<Tensor> {
        self.0
            .step_within_card_room(|m| m.compute_all_from_kv_captured())
    }

    fn graph_out_of_card_memory(&mut self) {
        self.0.graph_out_of_card_memory()
    }

    fn graph_capture_auto_on(&self) -> bool {
        self.0.graph_capture_auto_on()
    }

    fn log_graph_capture_decision(&self) {
        self.0.log_graph_capture_decision()
    }

    fn kv_state_graph_safe(&self) -> bool {
        self.0.kv_state_graph_safe()
    }

    fn invalidate_graph_state(&mut self) {
        self.0.invalidate_graph_state()
    }

    fn graph_generation(&self) -> Option<(u64, u64)> {
        Some((self.0.graph_instance(), self.0.graph_generation()))
    }

    fn suspend_graph_captured(&mut self) {
        self.0.suspend_graph_captured()
    }

    #[cfg(feature = "gpu")]
    fn resume_graph_captured(&mut self) {
        self.0.resume_graph_captured()
    }

    fn free_device_memory(&self) -> Option<u64> {
        self.0.free_device_memory()
    }

    fn note_decode_reserve(&mut self, bytes: u64) {
        self.0.note_decode_reserve(bytes)
    }

    fn is_recurrent(&self) -> bool {
        self.0.is_recurrent()
    }

    fn recurrent_checkpoint(
        &self,
    ) -> crate::tensor::Result<Vec<Option<crate::inference::generic_transformer::mixer::MixerState>>>
    {
        self.0.recurrent_checkpoint()
    }

    fn recurrent_restore(
        &mut self,
        checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        self.0.recurrent_restore(checkpoint)
    }

    fn recurrent_rewind(
        &mut self,
        checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        self.0.recurrent_rewind(checkpoint)
    }

    #[cfg(feature = "gpu")]
    fn mark_graph_captured(&mut self) {
        self.0.note_graphs_recorded();
        self.0.mark_graph_captured()
    }

    fn note_graphs_kept(&mut self, at: Option<u64>) {
        #[cfg(feature = "gpu")]
        self.0.note_graphs_kept(at);
        #[cfg(not(feature = "gpu"))]
        let _ = at;
    }

    fn note_graphs_recorded(&mut self) {
        #[cfg(feature = "gpu")]
        self.0.note_graphs_recorded();
    }

    #[cfg(feature = "gpu")]
    fn sync_kv_len_for_graph(&mut self, len: usize) {
        self.0.sync_kv_len_for_graph(len)
    }

    fn clear_graph_transients(&mut self) {
        self.0.clear_graph_transients()
    }

    fn recapture_each_token(&self) -> bool {
        self.0.recapture_each_token()
    }

    #[cfg(feature = "gpu")]
    fn cuda_device_ordinals(&self) -> HashSet<usize> {
        self.0.cuda_device_ordinals()
    }

    fn device_layer_distribution(&self) -> Vec<(String, usize, u32, u32)> {
        self.0.device_layer_distribution()
    }

    fn expert_cost_shape(
        &self,
    ) -> Option<(
        usize,
        usize,
        crate::tensor::quantized::GgmlDType,
        crate::tensor::quantized::GgmlDType,
    )> {
        self.0.wide_expert_cost_shape()
    }

    fn placement_model_inputs(&self) -> Option<(Vec<u64>, u64, u64, u64)> {
        self.0.wide_placement_inputs()
    }

    fn placement_cut_allowed(&self) -> Vec<bool> {
        self.0.placement_cut_allowed()
    }

    fn card_residency(&self) -> Option<Vec<(usize, u64)>> {
        self.0.wide_card_residency()
    }

    /// A model whose layers keep each sequence's state batches when its token mixers run on a
    /// card.
    fn cb_eligible_gpu(&self) -> bool {
        let paged = self.0.cb_eligible() && !self.0.compute_device().is_cpu();
        paged || (self.0.mixers_on_card() && self.0.sequence_mixers().is_ok())
    }

    fn is_vision_model(&self) -> bool {
        self.0.spliced_image_token().is_some()
    }

    fn is_qwen35_vision(&self) -> bool {
        self.0.spliced_image_token().is_some()
    }

    fn qwen35_image_token(&self) -> Option<u32> {
        self.0.spliced_image_token()
    }

    fn forward_qwen35_vision(
        &mut self,
        prompt_tokens: &[u32],
        items: &[(Tensor, (usize, usize))],
        _device: &Device,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        self.0.forward_spliced_vision(prompt_tokens, items)
    }

    fn embed_all_hidden_vision(
        &mut self,
        prompt_tokens: &[u32],
        items: &[(Tensor, (usize, usize))],
    ) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.0.spliced_vision_rows(prompt_tokens, items)
    }

    fn generic_mut(&mut self) -> Option<&mut GenericHeteroTransformer> {
        Some(&mut self.0)
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Ok(self.0)
    }
    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        Err(self)
    }
}

impl ModelBackend for GenericVisionBackend {
    fn generic_mut(&mut self) -> Option<&mut GenericHeteroTransformer> {
        Some(&mut self.text)
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.text.kv_capacity())
    }

    fn placement(&self) -> Option<crate::inference::place::Placement> {
        Some(self.text.placement())
    }

    fn forward(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.text.forward(x, index_pos)
    }

    fn forward_all(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.text.forward_all(x, index_pos)
    }

    fn embed_last_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<f32>> {
        self.text.embed_last_hidden(x)
    }

    fn embed_all_hidden(&mut self, x: &Tensor) -> crate::tensor::Result<Vec<Vec<f32>>> {
        self.text.embed_all_hidden(x)
    }

    fn last_hidden_at(&mut self, x: &Tensor, index_pos: usize) -> crate::tensor::Result<Vec<f32>> {
        self.text.last_hidden_at(x, index_pos)
    }

    fn reads_hidden_states(&self) -> bool {
        true
    }

    fn reads_all_logits(&self) -> bool {
        true
    }

    fn trim_kv(&mut self, new_len: usize) {
        self.text.trim_kv(new_len)
    }

    fn reset_kv_from(&mut self, keep: usize) {
        self.text.trim_kv(keep)
    }

    fn shift_kv_tail(&mut self, from: usize, discard: usize) -> crate::tensor::Result<()> {
        self.text.shift_kv_tail(from, discard)
    }

    fn capabilities(&self) -> Capabilities {
        // Vision-conditioned generation produces image captions
        // (moondream's primary use): low n-gram repetition, so PLD
        // acceptance is 0-10 % and the multi-position verify cost
        // dominates the rare-accept gain. Measured:
        // PLD on vision adds ~5-10 % decode overhead net.
        // Re-enable per-arch when a vision use case with bursty
        // repeating tokens emerges (e.g. structured-output VLM).
        Capabilities {
            trim_kv: true,
            shift_kv: true,
            pld: false,
            graph_mode: true,
            ..Capabilities::default()
        }
    }

    fn prepare_all_kv(
        &mut self,
        x: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<(Tensor, Vec<Tensor>)> {
        self.text.prepare_all_kv(x, index_pos)
    }

    fn update_graph_state(&mut self, pos: usize) -> crate::tensor::Result<()> {
        self.text.update_graph_state(pos)
    }

    fn embed_for_graph(&mut self, x: &Tensor) -> crate::tensor::Result<()> {
        self.text.embed_for_graph(x)
    }

    #[cfg(feature = "gpu")]
    fn model_cuda_stream(&self) -> Option<std::sync::Arc<crate::tensor::cuda_ext::CudaStream>> {
        self.text.cuda_stream()
    }

    fn forward_from_hidden(&mut self) -> crate::tensor::Result<Tensor> {
        self.text.forward_from_hidden()
    }

    #[cfg(feature = "gpu")]
    fn graph_step_ops(&self) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        self.text.step_streams()
    }

    fn run_graph_op(&mut self, op: usize) -> crate::tensor::Result<Option<Tensor>> {
        self.text.run_step_op(op)
    }

    fn needs_split_graph_path(&self) -> bool {
        self.text.needs_split_graph_path()
    }

    fn forward_from_hidden_split(
        &mut self,
        input_ids: &Tensor,
        pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        self.text.forward_from_hidden_split(input_ids, pos)
    }

    fn compute_all_from_kv_captured(&mut self) -> crate::tensor::Result<Tensor> {
        self.text.compute_all_from_kv_captured()
    }

    fn graph_out_of_card_memory(&mut self) {
        self.text.graph_out_of_card_memory()
    }

    fn graph_capture_auto_on(&self) -> bool {
        self.text.graph_capture_auto_on()
    }

    fn log_graph_capture_decision(&self) {
        self.text.log_graph_capture_decision()
    }

    fn kv_state_graph_safe(&self) -> bool {
        self.text.kv_state_graph_safe()
    }

    fn invalidate_graph_state(&mut self) {
        self.text.invalidate_graph_state()
    }

    fn free_device_memory(&self) -> Option<u64> {
        self.text.free_device_memory()
    }

    fn note_decode_reserve(&mut self, bytes: u64) {
        self.text.note_decode_reserve(bytes)
    }

    fn is_recurrent(&self) -> bool {
        self.text.is_recurrent()
    }

    fn recurrent_checkpoint(
        &self,
    ) -> crate::tensor::Result<Vec<Option<crate::inference::generic_transformer::mixer::MixerState>>>
    {
        self.text.recurrent_checkpoint()
    }

    fn recurrent_restore(
        &mut self,
        checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        self.text.recurrent_restore(checkpoint)
    }

    fn recurrent_rewind(
        &mut self,
        checkpoint: &[Option<crate::inference::generic_transformer::mixer::MixerState>],
    ) -> crate::tensor::Result<()> {
        self.text.recurrent_rewind(checkpoint)
    }

    #[cfg(feature = "gpu")]
    fn mark_graph_captured(&mut self) {
        self.text.mark_graph_captured()
    }

    #[cfg(feature = "gpu")]
    fn sync_kv_len_for_graph(&mut self, len: usize) {
        self.text.sync_kv_len_for_graph(len)
    }

    fn clear_graph_transients(&mut self) {
        self.text.clear_graph_transients()
    }

    fn recapture_each_token(&self) -> bool {
        self.text.recapture_each_token()
    }

    #[cfg(feature = "gpu")]
    fn cuda_device_ordinals(&self) -> HashSet<usize> {
        self.text.cuda_device_ordinals()
    }

    fn device_layer_distribution(&self) -> Vec<(String, usize, u32, u32)> {
        self.text.device_layer_distribution()
    }

    fn is_vision_model(&self) -> bool {
        true
    }

    fn encode_image(&self, image: &Tensor) -> crate::tensor::Result<Tensor> {
        match &self.vision {
            VisionTower::Clip(v) => v.forward(image),
            VisionTower::Pixtral(_) => Err(crate::tensor::Error::msg(
                "pixtral encodes from the raw image (encode_raw_image), not a fixed tensor"
                    .to_string(),
            )),
        }
    }

    fn is_pixtral_vision(&self) -> bool {
        matches!(self.vision, VisionTower::Pixtral(_))
    }

    fn encode_raw_image(&self, img: &image::RgbImage) -> crate::tensor::Result<Tensor> {
        match &self.vision {
            VisionTower::Pixtral(v) => v
                .encode_image_with_breaks(img)
                .map_err(|e| crate::tensor::Error::msg(format!("pixtral encode: {e}"))),
            _ => Err(crate::tensor::Error::msg(
                "encode_raw_image is pixtral-only".to_string(),
            )),
        }
    }

    fn forward_pixtral_spliced(
        &mut self,
        prompt_ids: &[u32],
        embeds: &Tensor,
        device: &Device,
    ) -> crate::tensor::Result<(Tensor, usize)> {
        if !self.is_pixtral_vision() {
            return Err(crate::tensor::Error::msg(
                "forward_pixtral_spliced is pixtral-only".to_string(),
            ));
        }
        let (prefix, suffix) = pixtral_splice(prompt_ids);
        let total = prefix.len() + embeds.dim(1)? + suffix.len();
        let prefix_len = prefix.len();
        let prefix_t = Tensor::from_vec(prefix, &[1usize, prefix_len][..], device)?;
        let suffix_len = suffix.len();
        let suffix_t = Tensor::from_vec(suffix, &[1usize, suffix_len][..], device)?;
        let logits = self
            .text
            .forward_with_audio_embeds(&prefix_t, embeds, &suffix_t)?;
        Ok((logits, total))
    }

    fn forward_with_img(
        &mut self,
        bos_token: &Tensor,
        text_input: &Tensor,
        image_embeds: &Tensor,
    ) -> crate::tensor::Result<Tensor> {
        self.text
            .forward_with_image_embeds(bos_token, text_input, image_embeds)
    }

    take_generic_passthrough!();
}

impl ModelBackend for ContinuousBackend {
    fn forward(&mut self, _x: &Tensor, _index_pos: usize) -> crate::tensor::Result<Tensor> {
        // CB-served models are driven by the worker, never the serial forward.
        Err(crate::tensor::Error::msg(
            "Continuous (CB-served) model: serial forward is not supported; \
             requests must be delegated to the ContinuousServer worker"
                .to_string(),
        ))
    }

    fn batched_server(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::inference::serve::continuous_serve::BatchedServer>> {
        Some(self.0.clone())
    }

    // The worker serves a generic model: a read of its states first takes it back to the
    // serial path.
    fn reads_hidden_states(&self) -> bool {
        true
    }

    fn reads_all_logits(&self) -> bool {
        true
    }

    fn running_format(&self) -> Option<String> {
        self.1.clone()
    }

    fn take_generic(self: Box<Self>) -> Result<GenericHeteroTransformer, BoxedModelBackend> {
        Err(self)
    }
    fn into_serial(self: Box<Self>) -> Result<BoxedModelBackend, BoxedModelBackend> {
        let ContinuousBackend(server, format) = *self;
        let server = match std::sync::Arc::try_unwrap(server) {
            Ok(server) => server,
            Err(shared) => return Err(Box::new(ContinuousBackend(shared, format))),
        };
        match server.park() {
            Ok((model, pool)) => {
                // The model keeps the worker's paged pool for its next worker.
                #[cfg(feature = "gpu")]
                if let Some(pool) = pool {
                    model.park_pool(pool);
                }
                #[cfg(not(feature = "gpu"))]
                let _ = pool;
                Ok(Box::new(GenericBackend(model)))
            }
            Err(e) => {
                tracing::warn!("continuous batching could not hand its model back: {e}");
                Err(Box::new(TakenBackend))
            }
        }
    }
}

impl ModelBackend for TakenBackend {
    fn forward(&mut self, _x: &Tensor, _index_pos: usize) -> crate::tensor::Result<Tensor> {
        Err(crate::tensor::Error::msg(
            "TakenBackend used (model swap placeholder)".to_string(),
        ))
    }
    take_generic_passthrough!();
}

#[cfg(test)]
mod prefill_chunk_memo_tests {
    /// A residency change must discard the memo, or a chunk sized against an empty card
    /// survives into a full one - which is the failure the adaptive sizing exists to prevent.
    /// Judged on the epoch alone, so it needs no GPU: the memo key is (epoch, widest_ffn).
    #[test]
    fn a_residency_change_moves_the_epoch() {
        let before = crate::inference::place::vram_manager::residency_epoch();
        crate::inference::place::vram_manager::residency_changed();
        let after = crate::inference::place::vram_manager::residency_epoch();
        assert_ne!(
            before, after,
            "the memo key never changes, so it never invalidates"
        );
    }

    /// The chunk is the planned one while the free memory holds it, halved while it holds
    /// fewer rows at the model's footprint, never below one row.
    #[test]
    fn the_chunk_is_the_planned_one_halved_to_the_free_memory() {
        const PLANNED: usize = 4096;
        let shape = super::PrefillShape {
            bytes_per_token: 1000,
            fixed_bytes: 10_000,
            reserve_rows: PLANNED,
            cards: 0,
        };
        // The free memory, less the fixed part, over a row.
        assert_eq!(super::affordable_rows(1_010_000, &shape), 1000);
        assert_eq!(super::affordable_rows(9_999, &shape), 0);
        let chunk = |free: usize, s: &super::PrefillShape| {
            super::chunk_beside_the_prompt(
                s.reserve_rows,
                Some(super::affordable_rows(free, s).max(1)),
            )
        };
        assert_eq!(
            chunk(100_000_000, &shape),
            PLANNED,
            "plenty of room takes the plan"
        );
        assert_eq!(
            chunk(3_010_000, &shape),
            PLANNED / 2,
            "3000 rows take half the plan"
        );
        assert_eq!(chunk(10_000, &shape), 1, "none is one row");
        let heavier = super::PrefillShape {
            bytes_per_token: 4000,
            ..shape
        };
        assert!(chunk(6_000_000, &shape) > chunk(6_000_000, &heavier));
        assert!(chunk(3_000_000, &shape) <= chunk(6_000_000, &shape));
    }

    /// A row before a forward counts what each part of a layer makes, and routed experts add
    /// their rows and the rows the plan keeps for them.
    #[test]
    fn the_row_before_a_forward_follows_the_layer() {
        let dense = super::LayerRow {
            hidden: 4096,
            streams: 1,
            attention: 6144,
            ffn: 14336,
            experts: None,
            ngram: 0,
        };
        let wide = super::LayerRow {
            streams: 4,
            ..dense
        };
        let routed = super::LayerRow {
            experts: Some((256, 8, 2048)),
            ..dense
        };
        let gathering = super::LayerRow {
            ngram: 2048,
            ..dense
        };
        let bytes = super::row_bytes_before_a_forward;
        assert!(bytes(&wide) > bytes(&dense));
        assert!(bytes(&routed) > bytes(&dense));
        // An n-gram block keeps its gathered rows and 3 rows of the residual's width.
        assert_eq!(bytes(&gathering) - bytes(&dense), 4 * (3 * 4096 + 2048));
        let tile = super::prefill_tile_rows();
        assert_eq!(super::reserved_chunk_rows(None), tile);
        assert_eq!(super::reserved_chunk_rows(Some((256, 8))), 32 * tile);
    }

    /// Two calls with no residency change in between agree. Without the memo they would too,
    /// but each would have re-probed both cards and trimmed the pools to say so.
    #[test]
    fn the_answer_is_stable_while_residency_is() {
        let row = super::LayerRow {
            streams: 1,
            ffn: 14336,
            ..super::LayerRow::default()
        };
        let a = super::adaptive_prefill_chunk(super::PrefillShape::before_a_forward(&row));
        let b = super::adaptive_prefill_chunk(super::PrefillShape::before_a_forward(&row));
        assert_eq!(a, b);
    }
}

#[cfg(test)]
mod remembered_chunk_tests {
    use super::remembered_chunk;

    /// A remembered chunk stays between one row and the chunk asked for.
    #[test]
    fn a_remembered_chunk_stays_within_the_chunk_asked_for() {
        let chunk = 256;
        assert_eq!(remembered_chunk(1, chunk), 1);
        assert_eq!(remembered_chunk(chunk * 2, chunk), chunk);
        assert_eq!(remembered_chunk(chunk / 2, chunk), chunk / 2);
    }

    /// A prompt shorter than the remembered chunk is read whole.
    #[test]
    fn a_prompt_under_the_remembered_chunk_is_read_whole() {
        assert_eq!(remembered_chunk(32, 24), 24);
        assert_eq!(remembered_chunk(1, 24), 1);
    }
}

#[cfg(test)]
mod prompt_room_tests {
    use super::{chunk_beside_the_prompt, rows_beside_the_prompt, CardRoom};

    /// The 2-card load of the incident: 23 layers on card 0, 5 of them attending, a Q8 cache,
    /// a prompt of 188436 tokens, the 2048-row cap.
    const PROMPT: u64 = 188_436;
    const CAP: usize = 2048;
    /// Card 0 offers 13.56 GB to the layers, beside the 0.55 GB kept for whole chunks.
    const OFFERED: u64 = 13_561_328_704;
    const RESERVE: u64 = 550_000_000;
    /// A layer's weights; with the cache planned at 131072 positions a layer takes 580 MB.
    const LAYER_WEIGHTS: u64 = 544_560_192;
    const LAYERS: u64 = 23;
    const ATTENDING: u64 = 5;
    /// K and V of a position of one attending layer: 2 heads of 256 values in Q8 blocks of 32
    /// values in 34 bytes.
    const POSITION: u64 = 2 * 2 * (256 / 32) * 34;
    /// The positions the cache holds after the load.
    const HELD: u64 = 4096;
    /// What a forward of the model was measured to keep live per row.
    const PER_TOKEN: usize = 187_787;

    /// Card 0 as the prompt finds it, its free bytes left by the load.
    fn card0(free: u64) -> CardRoom {
        CardRoom {
            free,
            growth: ATTENDING * (PROMPT - HELD) * POSITION,
            // One layer's K and V history read back in F16.
            read_back: 2 * PROMPT * 2 * 256 * 2,
        }
    }

    fn loaded_free() -> u64 {
        OFFERED + RESERVE - LAYERS * LAYER_WEIGHTS
    }

    /// The incident's card 0 holds the prompt's cache and history with chunks under 2048 rows:
    /// the chunk shrinks, the layers stay.
    #[test]
    fn the_incident_takes_a_chunk_its_card_holds_at_the_prompts_end() {
        let card1 = CardRoom {
            free: 4_482_000_000,
            ..card0(0)
        };
        let room = card0(loaded_free());
        let rows = rows_beside_the_prompt(&[room, card1], PER_TOKEN, 0);
        let chunk = chunk_beside_the_prompt(CAP, rows);
        assert!(chunk < CAP);
        assert!(chunk <= rows.unwrap() && chunk * 2 > rows.unwrap().min(CAP));
        let at_end = |rows: usize| room.growth + room.read_back + (rows * PER_TOKEN) as u64;
        assert!(at_end(chunk) <= room.free);
        assert!(at_end(CAP) > room.free, "2048 rows do not fit at the end");
    }

    /// The answer's tokens take their room beside the prompt before the prefill: the chunk
    /// leaves it, and the decode then writes into a cache that holds the whole answer.
    #[test]
    fn the_answer_takes_its_room_beside_the_prompt() {
        // The answer of a request that asks for up to 4096 tokens.
        const ANSWER: u64 = 4096;
        let prompt_only = card0(loaded_free());
        let with_answer = CardRoom {
            growth: ATTENDING * (PROMPT + ANSWER - HELD) * POSITION,
            ..prompt_only
        };
        let rows = rows_beside_the_prompt(&[with_answer], PER_TOKEN, 0);
        let chunk = chunk_beside_the_prompt(CAP, rows);
        assert!(
            chunk
                <= chunk_beside_the_prompt(
                    CAP,
                    rows_beside_the_prompt(&[prompt_only], PER_TOKEN, 0)
                )
        );
        let at_end = with_answer.growth + with_answer.read_back + (chunk * PER_TOKEN) as u64;
        assert!(at_end <= with_answer.free);
    }

    /// A card with room for the prompt keeps the chunk it would take anyway.
    #[test]
    fn a_card_with_room_keeps_its_chunk() {
        let rows = rows_beside_the_prompt(&[card0(8_000_000_000)], PER_TOKEN, 0);
        assert_eq!(chunk_beside_the_prompt(CAP, rows), CAP);
        assert_eq!(chunk_beside_the_prompt(CAP, None), CAP);
        assert_eq!(chunk_beside_the_prompt(300, rows), 300);
    }

    /// A backend that reports what the sizing reads, and nothing else.
    struct Sized {
        measured: u64,
        rooms: Vec<CardRoom>,
    }

    impl super::ModelBackend for Sized {
        fn forward(
            &mut self,
            _x: &crate::tensor::Tensor,
            _index_pos: usize,
        ) -> crate::tensor::Result<crate::tensor::Tensor> {
            crate::tensor::bail!("no forward")
        }
        fn measured_prefill_row_bytes(&self) -> u64 {
            self.measured
        }
        fn prompt_rooms(&self, _upto: usize) -> Vec<CardRoom> {
            self.rooms.clone()
        }
        fn prefill_shape(&self) -> super::PrefillShape {
            super::PrefillShape {
                bytes_per_token: self.measured.max(1) as usize,
                cards: 1,
                fixed_bytes: 0,
                reserve_rows: 0,
            }
        }
        fn take_generic(
            self: Box<Self>,
        ) -> Result<super::GenericHeteroTransformer, super::BoxedModelBackend> {
            Err(self)
        }
        fn into_serial(
            self: Box<Self>,
        ) -> Result<super::BoxedModelBackend, super::BoxedModelBackend> {
            Err(self)
        }
    }

    /// A model that has not measured a forward reads one chunk before the rest is sized, and
    /// keeps its chunk until then; once measured, the incident's card takes the rows it holds.
    #[test]
    fn the_rest_is_sized_once_a_forward_measured_a_row() {
        use super::ModelBackend;
        let rooms = vec![card0(loaded_free())];
        let fresh = Sized {
            measured: 0,
            rooms: rooms.clone(),
        };
        assert!(fresh.measures_rows_first(PROMPT as usize, CAP));
        assert!(!fresh.measures_rows_first(CAP, CAP));
        assert_eq!(fresh.chunk_for_prompt(CAP, PROMPT as usize), CAP);
        let measured = Sized {
            measured: PER_TOKEN as u64,
            rooms,
        };
        assert!(!measured.measures_rows_first(PROMPT as usize, CAP));
        let held = chunk_beside_the_prompt(
            CAP,
            rows_beside_the_prompt(&[card0(loaded_free())], PER_TOKEN, 0),
        );
        assert!(held < CAP);
        assert_eq!(measured.chunk_for_prompt(CAP, PROMPT as usize), held);
        let unlisted = Sized {
            measured: PER_TOKEN as u64,
            rooms: Vec::new(),
        };
        assert_eq!(unlisted.chunk_for_prompt(CAP, PROMPT as usize), CAP);
    }

    /// A card the prompt's cache alone fills takes the smallest chunk: the walk then places the
    /// model again.
    #[test]
    fn a_card_the_cache_fills_takes_the_smallest_chunk() {
        let rows = rows_beside_the_prompt(&[card0(1_000_000_000)], PER_TOKEN, 0);
        assert_eq!(rows, Some(0));
        assert_eq!(chunk_beside_the_prompt(CAP, rows), 1);
    }
}

#[cfg(test)]
mod prefill_ladder_tests {
    use super::{halved_chunk_within, least_chunk_rows, prefill_tile_rows};
    use crate::inference::place::recover::{shrink_on_oom, CACHE_GROWTH};
    use std::cell::Cell;

    const FIRST: usize = 2048;

    /// Walks the chunk ladder of a prefill of `rows` rows from `FIRST` with every pass failing
    /// with `error`; returns the chunks tried and the times room was asked for.
    fn walk_rows(rows: usize, error: &str) -> (Vec<usize>, usize) {
        let asked = Cell::new(0);
        let mut tried = Vec::new();
        let got: Result<((), usize), String> = shrink_on_oom(
            "prefill",
            FIRST.min(rows),
            halved_chunk_within(rows),
            |_| {
                asked.set(asked.get() + 1);
                false
            },
            |chunk| {
                tried.push(chunk);
                Err(error.to_string())
            },
        );
        assert_eq!(got.unwrap_err(), error);
        (tried, asked.get())
    }

    /// [`walk_rows`] for a prompt of more passes of a tile than a tile has rows.
    fn walk(error: &str) -> (Vec<usize>, usize) {
        let tile = prefill_tile_rows();
        walk_rows((FIRST * 64).max(tile * tile + 1), error)
    }

    const OOM: &str = "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")";

    /// A forward of a long prompt whose work runs out halves its chunk down to one tile of the
    /// products, asks for room once, and stops there.
    #[test]
    fn a_long_prompt_halves_its_chunk_down_to_a_tile_and_stops() {
        let (tried, asked) = walk(OOM);
        let tile = prefill_tile_rows();
        assert_eq!(*tried.last().unwrap(), tile);
        assert!(tried.windows(2).all(|w| w[1] == (w[0] / 2).max(tile)));
        assert_eq!(halved_chunk_within(tile * tile + 1)(tile), None);
        assert_eq!(asked, 1);
    }

    /// A prompt that fits one tile halves its chunk down to 1 row.
    #[test]
    fn a_prompt_within_a_tile_halves_its_chunk_down_to_one_row() {
        let tile = prefill_tile_rows();
        let (tried, asked) = walk_rows(tile, OOM);
        assert_eq!(tried.first(), Some(&tile));
        assert_eq!(*tried.last().unwrap(), 1);
        assert!(tried.windows(2).all(|w| w[1] == w[0] / 2));
        assert_eq!(least_chunk_rows(tile), 1);
        assert_eq!(asked, 1);
    }

    /// A prompt of a few tiles halves its chunk down to the chunk that reads it in as many
    /// passes as a tile has rows.
    #[test]
    fn a_prompt_of_a_few_tiles_stops_at_a_tile_of_passes() {
        let tile = prefill_tile_rows();
        let rows = 3 * tile + 1;
        let (tried, _) = walk_rows(rows, OOM);
        let least = least_chunk_rows(rows);
        assert_eq!(least, 4);
        assert_eq!(*tried.last().unwrap(), least);
        assert!(rows.div_ceil(least) <= tile);
        assert_eq!(least_chunk_rows(tile * tile + 1), tile);
    }

    /// A KV cache that could not grow takes no smaller chunk: the pass runs once and the failure
    /// goes to the request's re-plan.
    #[test]
    fn a_cache_that_cannot_grow_takes_no_smaller_chunk() {
        let error = format!(
            "quantised KV append: {CACHE_GROWTH} on card 0: 143 MB more needed, 89 MB short \
             (alloc_zeros: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")); the \
             quantised history is kept"
        );
        let (tried, asked) = walk(&error);
        assert_eq!(tried, vec![FIRST]);
        assert_eq!(asked, 0);
    }

    /// A card short while another card of the model has room takes no smaller chunk either:
    /// the pass runs once and the failure goes to the request's re-plan.
    #[test]
    fn a_short_card_beside_a_roomy_one_takes_no_smaller_chunk() {
        let error = format!(
            "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\"); card 0 is short \
             while card 1 has 4642 MB free: {}",
            crate::inference::place::recover::CARD_SHORT
        );
        let (tried, asked) = walk(&error);
        assert_eq!(tried, vec![FIRST]);
        assert_eq!(asked, 0);
    }
}

#[cfg(test)]
mod capabilities_tests {
    use super::Capabilities;

    /// A backend that overrides nothing claims nothing.
    #[test]
    fn the_default_claims_nothing() {
        assert_eq!(
            Capabilities::default(),
            Capabilities {
                trim_kv: false,
                shift_kv: false,
                pld: false,
                graph_mode: false,
                speculative: false,
                native_draft: false,
            }
        );
    }
}

#[cfg(test)]
mod prefill_room_tests {
    use super::{take_prefill_room, PrefillRoom, PrefillRoomSource};

    const MB: u64 = 1 << 20;

    /// A card with `free` bytes and what each kind would give back, asked in turn.
    struct Card {
        free: u64,
        kept: Vec<(PrefillRoom, u64)>,
        asked: Vec<PrefillRoom>,
    }

    impl PrefillRoomSource for Card {
        fn free(&self) -> u64 {
            self.free
        }
        fn give(&mut self, kind: PrefillRoom, _bytes: u64) -> bool {
            self.asked.push(kind);
            let Some(i) = self.kept.iter().position(|(k, _)| *k == kind) else {
                return false;
            };
            self.free += self.kept.remove(i).1;
            true
        }
    }

    /// The short request between two turns of the replay: 1060 MB free on the tightest card,
    /// 1064 MB for the chunk the model wants, less for the smallest chunk.
    /// The conversation state of 70967 tokens held 1775 MB, the extra expert slots 800 MB.
    /// The slots give the chunk its room and the state is kept.
    #[test]
    fn a_short_request_takes_the_expert_slots_before_a_conversation() {
        let mut card = Card {
            free: 1060 * MB,
            kept: vec![
                (PrefillRoom::ExpertSlots, 800 * MB),
                (PrefillRoom::KeptStates, 1775 * MB),
            ],
            asked: Vec::new(),
        };
        let gave = take_prefill_room(1064 * MB, 990 * MB, &mut card);
        assert_eq!(gave, vec![PrefillRoom::ExpertSlots]);
        assert_eq!(
            card.asked,
            vec![PrefillRoom::OthersSpare, PrefillRoom::ExpertSlots]
        );
        assert!(card.kept.contains(&(PrefillRoom::KeptStates, 1775 * MB)));
    }

    /// Without slots, a card that holds the smallest chunk keeps the conversation: the prompt
    /// reads in smaller chunks.
    #[test]
    fn a_card_that_holds_the_smallest_chunk_keeps_the_conversation() {
        let mut card = Card {
            free: 1060 * MB,
            kept: vec![(PrefillRoom::KeptStates, 1775 * MB)],
            asked: Vec::new(),
        };
        assert!(take_prefill_room(1064 * MB, 990 * MB, &mut card).is_empty());
        assert!(!card.asked.contains(&PrefillRoom::KeptStates));
    }

    /// This model's states that go to host memory give the chunk the model wants its room, in
    /// their place in the order.
    #[test]
    fn states_that_go_to_host_memory_give_the_wanted_chunk_its_room() {
        struct HostCard(Card);
        impl PrefillRoomSource for HostCard {
            fn free(&self) -> u64 {
                self.0.free()
            }
            fn give(&mut self, kind: PrefillRoom, bytes: u64) -> bool {
                self.0.give(kind, bytes)
            }
            fn states_move_to_host(&self) -> bool {
                true
            }
        }
        let mut card = HostCard(Card {
            free: 1060 * MB,
            kept: vec![(PrefillRoom::KeptStates, 112 * MB)],
            asked: Vec::new(),
        });
        let gave = take_prefill_room(1064 * MB, 990 * MB, &mut card);
        assert_eq!(gave, vec![PrefillRoom::KeptStates]);
    }

    /// A card short of the smallest chunk once everything else is given asks the other models'
    /// states, then its own.
    #[test]
    fn the_states_go_last_and_only_for_the_smallest_chunk() {
        let mut card = Card {
            free: 500 * MB,
            kept: vec![
                (PrefillRoom::ExpertSlots, 100 * MB),
                (PrefillRoom::KeptStates, 1775 * MB),
            ],
            asked: Vec::new(),
        };
        let gave = take_prefill_room(1064 * MB, 990 * MB, &mut card);
        assert_eq!(
            gave,
            vec![PrefillRoom::ExpertSlots, PrefillRoom::KeptStates]
        );
        assert_eq!(
            card.asked,
            vec![
                PrefillRoom::OthersSpare,
                PrefillRoom::ExpertSlots,
                PrefillRoom::OthersStates,
                PrefillRoom::KeptStates,
            ]
        );
    }
}

#[cfg(test)]
mod state_room_tests {
    use super::{keep_state, StateKeeper, StateKept, StateRoom};

    /// A model whose cards hold the state once the kinds in `frees` are given, and whose host
    /// holds it when `host` is set.
    struct Model {
        frees: Vec<StateRoom>,
        given: Vec<StateRoom>,
        host: bool,
        asked_host: bool,
    }

    impl Model {
        fn new(frees: &[StateRoom], host: bool) -> Self {
            Self {
                frees: frees.to_vec(),
                given: Vec::new(),
                host,
                asked_host: false,
            }
        }
    }

    impl StateKeeper for Model {
        fn on_cards(&mut self) -> bool {
            self.frees.iter().all(|k| self.given.contains(k))
        }
        fn give(&mut self, kind: StateRoom) -> bool {
            self.given.push(kind);
            true
        }
        fn on_host(&mut self) -> bool {
            self.asked_host = true;
            self.host
        }
    }

    /// The step of the replay at 62164 tokens: the cards had room for the state once the extra
    /// expert slots gave theirs, and the slots were back before it was asked.
    /// The slots give way: the state is kept on the cards and the host is not asked.
    #[test]
    fn the_extra_slots_give_way_to_a_kept_state() {
        let mut m = Model::new(&[StateRoom::ExpertSlots], true);
        assert_eq!(keep_state(&mut m), StateKept::Cards);
        assert_eq!(
            m.given,
            vec![StateRoom::PrefillMemory, StateRoom::ExpertSlots]
        );
        assert!(!m.asked_host);
    }

    /// A state the cards hold as they are gives nothing back.
    #[test]
    fn a_state_with_room_takes_nothing() {
        let mut m = Model::new(&[], true);
        assert_eq!(keep_state(&mut m), StateKept::Cards);
        assert!(m.given.is_empty());
    }

    /// A state the cards cannot hold once everything is given goes to host memory.
    #[test]
    fn a_state_the_cards_cannot_hold_goes_to_the_host() {
        let mut never = NeverOnCards(Model::new(&[], true));
        assert_eq!(keep_state(&mut never), StateKept::Host);
        assert_eq!(
            never.0.given,
            vec![StateRoom::PrefillMemory, StateRoom::ExpertSlots]
        );
    }

    /// A state dropped is one neither the cards nor the host hold.
    #[test]
    fn a_state_is_dropped_only_when_neither_holds_it() {
        let mut never = NeverOnCards(Model::new(&[], false));
        assert_eq!(keep_state(&mut never), StateKept::Dropped);
        assert!(never.0.asked_host);
    }

    /// [`Model`] whose cards never hold the state.
    struct NeverOnCards(Model);

    impl StateKeeper for NeverOnCards {
        fn on_cards(&mut self) -> bool {
            false
        }
        fn give(&mut self, kind: StateRoom) -> bool {
            self.0.give(kind)
        }
        fn on_host(&mut self) -> bool {
            self.0.on_host()
        }
    }
}
