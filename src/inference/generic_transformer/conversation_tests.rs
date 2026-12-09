//! A conversation's next turn against a small synthetic hybrid: the state kept at the point the
//! turns share, the tokens a turn reads, the lease and the order states go in.

use super::state_cache_tests::{argmax, floats, prompt, Fixture, VOCAB};
use super::*;
use crate::inference::engine::model_backend::{
    GenericBackend, ModelBackend, FORCED_CHUNK_ROWS, FORCED_LATE_OOM, NO_CARD_ROOM_FOR_STATES,
    NO_HOST_ROOM_FOR_STATES, NO_ROOM_FOR_ROWS_ASIDE, PREFILL_ROWS_READ, PREFILL_TAKES_KEPT_STATES,
    SNAPSHOT_ROOM_FOR_STATES_ONLY, SNAPSHOT_ROOM_HELD_BY_PREFILL,
};

/// `n` tokens that begin with `first`, so two conversations share nothing.
fn conversation(first: u32, n: usize) -> Vec<u32> {
    let mut t = prompt(n);
    t[0] = first;
    t
}

/// The next turn of `previous`: its tokens up to `shared`, then `added` of the turn's own.
fn next_turn(previous: &[u32], shared: usize, added: usize, salt: usize) -> Vec<u32> {
    let mut t = previous[..shared].to_vec();
    t.extend((0..added).map(|i| ((i * 11 + salt) % VOCAB) as u32));
    t
}

/// The logits of `tokens` read cold, in one forward per span between the `cuts`.
fn cold(f: &Fixture, tokens: &[u32], cuts: &[usize]) -> Vec<f32> {
    cold_on(f, None, tokens, cuts)
}

/// [`cold`] with the model on card `ordinal`, or on the host.
fn cold_on(f: &Fixture, ordinal: Option<usize>, tokens: &[u32], cuts: &[usize]) -> Vec<f32> {
    let mut m = f.model_on(ordinal);
    let dev = m.layers[0].cos.device().clone();
    let mut at = 0;
    let mut logits = None;
    for end in cuts.iter().copied().chain([tokens.len()]) {
        let x = Tensor::new(&tokens[at..end], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .to_device(&dev)
            .unwrap();
        logits = Some(floats(&m.forward(&x, at).unwrap()));
        at = end;
    }
    logits.unwrap()
}

fn assert_close(a: &[f32], b: &[f32]) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    eprintln!("worst difference {worst}");
    assert_eq!(
        argmax(a),
        argmax(b),
        "the same token comes next (worst {worst})"
    );
    assert!(worst < 1e-3, "logits differ by {worst}");
}

/// Reads `turn` the way a request does and returns its logits and the tokens it read.
fn read(b: &mut GenericBackend, turn: &[u32], boundary: usize) -> (Vec<f32>, usize) {
    b.set_prefix_boundary(Some(boundary));
    let logits = b
        .try_restore_prefix(turn)
        .unwrap()
        .expect("the turn is read whole or from a kept state");
    (floats(&logits), turn.len() - b.prefix_covered())
}

/// The second turn reads only what it adds: the answer and the new message, not the history.
#[test]
fn the_next_turn_reads_only_the_tokens_it_adds() {
    let f = Fixture::new("conv-two-turns");
    let mut b = GenericBackend(f.model());

    let first = prompt(60);
    let (logits, read_first) = read(&mut b, &first, 50);
    assert_eq!(read_first, 60, "a first turn is read whole");
    assert_close(&logits, &cold(&f, &first, &[50]));

    // The next prompt shares the first up to the boundary, then goes on with the answer.
    let second = next_turn(&first, 50, 40, 3);
    let (logits, read_second) = read(&mut b, &second, 80);
    assert_eq!(
        read_second, 40,
        "the second turn reads only its 40 new tokens"
    );
    assert_close(&logits, &cold(&f, &second, &[50, 80]));

    let third = next_turn(&second, 80, 25, 5);
    let (logits, read_third) = read(&mut b, &third, 95);
    assert_eq!(read_third, 25, "and the third its own");
    assert_close(&logits, &cold(&f, &third, &[50, 80, 95]));
}

/// Makes the cards hold no room for a kept state while a prefill holds its memory, until dropped.
struct RoomHeldByPrefill;

impl RoomHeldByPrefill {
    fn new() -> Self {
        SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(true));
        Self
    }
}

impl Drop for RoomHeldByPrefill {
    fn drop(&mut self) {
        SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(false));
    }
}

/// A state the cards have no room for while the prefill holds its memory is kept once the
/// prefill gives that memory back.
/// The boundary is the prompt's last token but one, as under a template that opens a reasoning
/// block the next turn closes: the end of the prompt is never shared.
#[test]
fn a_state_without_room_during_the_prefill_is_kept_after_it() {
    let f = Fixture::new("conv-room-after-prefill");
    let mut b = GenericBackend(f.model());
    let _held = RoomHeldByPrefill::new();

    let first = prompt(60);
    let (logits, read_first) = read(&mut b, &first, 59);
    assert_eq!(read_first, 60, "a first turn is read whole");
    assert_close(&logits, &cold(&f, &first, &[59]));

    let second = next_turn(&first, 59, 40, 3);
    let (logits, read_second) = read(&mut b, &second, 98);
    assert_eq!(read_second, 40, "the second turn reads only its new tokens");
    assert_close(&logits, &cold(&f, &second, &[59, 98]));

    let third = next_turn(&second, 98, 25, 5);
    let (logits, read_third) = read(&mut b, &third, 122);
    assert_eq!(read_third, 25, "and the third its own");
    assert_close(&logits, &cold(&f, &third, &[59, 98, 122]));
}

/// Makes the cards hold room for a kept state's recurrent states but not for a copy of its
/// attention rows, until dropped.
pub(super) struct RoomForStatesOnly;

impl RoomForStatesOnly {
    pub(super) fn new() -> Self {
        SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(true));
        Self
    }
}

impl Drop for RoomForStatesOnly {
    fn drop(&mut self) {
        SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(false));
    }
}

/// [`read`] after the cut a request makes before its prompt is read.
fn request(b: &mut GenericBackend, turn: &[u32], boundary: usize) -> (Vec<f32>, usize) {
    crate::inference::engine::llm_engine::honest_reuse_start(b, 0, turn);
    read(b, turn, boundary)
}

/// A turn whose attention rows the cards have no room to copy keeps the recurrent states at the
/// boundary and leaves the rows in the cache.
/// The next turn cuts the rows back to the boundary and reads only its new tokens.
#[test]
fn a_turn_without_room_for_a_copy_of_its_rows_resumes_from_the_rows_in_place() {
    let f = Fixture::new("conv-rows-in-place");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    let (logits, n) = request(&mut b, &first, 50);
    assert_eq!(n, 60, "a first turn is read whole");
    assert_close(&logits, &cold(&f, &first, &[50]));

    let second = next_turn(&first, 50, 40, 3);
    let (logits, n) = request(&mut b, &second, 80);
    assert_eq!(n, 40, "the second turn reads only its 40 new tokens");
    assert_close(&logits, &cold(&f, &second, &[50, 80]));

    let third = next_turn(&second, 80, 25, 5);
    let (logits, n) = request(&mut b, &third, 95);
    assert_eq!(n, 25, "and the third its own");
    assert_close(&logits, &cold(&f, &third, &[50, 80, 95]));
}

/// Makes the cards hold no room for the rows a kept state sets aside, until dropped.
struct NoRoomForRowsAside;

impl NoRoomForRowsAside {
    fn new() -> Self {
        NO_ROOM_FOR_ROWS_ASIDE.with(|c| c.set(true));
        Self
    }
}

impl Drop for NoRoomForRowsAside {
    fn drop(&mut self) {
        NO_ROOM_FOR_ROWS_ASIDE.with(|c| c.set(false));
    }
}

/// A state kept without a copy of its rows is not resumed once another prompt wrote over the
/// rows: the turn is read whole and gives the logits of a cold read.
#[test]
fn a_state_whose_rows_were_written_over_is_not_resumed() {
    let f = Fixture::new("conv-rows-written-over");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    request(&mut b, &first, 50);
    // Another conversation's request cuts the cache before it reads, with no room to set aside
    // the rows it writes over.
    let other = conversation(9, 70);
    let aside = NoRoomForRowsAside::new();
    assert_eq!(request(&mut b, &other, 60).1, 70);
    drop(aside);
    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 70, "the rows of the first turn are gone");
    assert_close(&logits, &cold(&f, &second, &[60]));

    // A forward from position 0 writes over the rows without a cut.
    let x = Tensor::new(&other[..], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    b.0.forward(&x, 0).unwrap();
    let third = next_turn(&second, 60, 15, 5);
    let (logits, n) = request(&mut b, &third, 70);
    assert_eq!(n, 75, "the rows of the second turn are gone");
    assert_close(&logits, &cold(&f, &third, &[70]));
}

/// Writes `n` tokens of answer after `prompt`, whose read ended on `logits`, one forward each,
/// as a decode does.
fn answer(b: &mut GenericBackend, prompt: &[u32], logits: &[f32], n: usize) {
    let dev = b.0.layers[0].cos.device().clone();
    let mut next = argmax(logits) as u32;
    for i in 0..n {
        let x = Tensor::new(&[next], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap()
            .to_device(&dev)
            .unwrap();
        next = argmax(&floats(&b.0.forward(&x, prompt.len() + i).unwrap())) as u32;
    }
}

/// A short request that shares nothing with a conversation whose rows the cards have no room to
/// copy, read and answered between 2 turns: the next turn still reads only its new tokens.
/// The short request reads as it would read cold, and so does the next turn.
#[test]
fn a_short_unrelated_request_between_turns_keeps_the_conversation() {
    let f = Fixture::new("conv-side-request");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    let (logits, _) = request(&mut b, &first, 50);
    answer(&mut b, &first, &logits, 6);

    let side = conversation(9, 12);
    b.set_answer_tokens(5);
    let (logits, n) = request(&mut b, &side, 11);
    assert_eq!(n, 12, "the short request is read whole");
    assert_close(&logits, &cold(&f, &side, &[11]));
    answer(&mut b, &side, &logits, 5);

    b.set_answer_tokens(0);
    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 20, "the next turn reads only its 20 new tokens");
    assert_close(&logits, &cold(&f, &second, &[50, 60]));

    // Two short requests in a row, then the next turn.
    for first in [4, 7] {
        let side = conversation(first, 9);
        b.set_answer_tokens(3);
        let (logits, n) = request(&mut b, &side, 8);
        assert_eq!(n, 9);
        assert_close(&logits, &cold(&f, &side, &[8]));
        answer(&mut b, &side, &logits, 3);
    }
    b.set_answer_tokens(0);
    let third = next_turn(&second, 60, 15, 5);
    let (logits, n) = request(&mut b, &third, 70);
    assert_eq!(n, 15, "and the turn after 2 short requests its own");
    assert_close(&logits, &cold(&f, &third, &[50, 60, 70]));
}

/// Makes the cards hold no room for a conversation state, until dropped.
struct NoCardRoomForStates;

impl NoCardRoomForStates {
    fn new() -> Self {
        NO_CARD_ROOM_FOR_STATES.with(|c| c.set(true));
        Self
    }
}

impl Drop for NoCardRoomForStates {
    fn drop(&mut self) {
        NO_CARD_ROOM_FOR_STATES.with(|c| c.set(false));
    }
}

/// Makes the host hold no room for a conversation state, until dropped.
struct NoHostRoomForStates;

impl NoHostRoomForStates {
    fn new() -> Self {
        NO_HOST_ROOM_FOR_STATES.with(|c| c.set(true));
        Self
    }
}

impl Drop for NoHostRoomForStates {
    fn drop(&mut self) {
        NO_HOST_ROOM_FOR_STATES.with(|c| c.set(false));
    }
}

/// A state the cards have no room for goes to host memory, its attention rows left in the cache.
/// The next turn takes it back from there and reads only its new tokens, with a short request
/// read between the 2 turns.
#[test]
fn a_state_the_cards_cannot_hold_goes_to_the_host_and_comes_back() {
    let f = Fixture::new("conv-state-on-host");
    let mut b = GenericBackend(f.model());
    let _cards = NoCardRoomForStates::new();

    let first = prompt(60);
    let (logits, n) = request(&mut b, &first, 50);
    assert_eq!(n, 60, "a first turn is read whole");
    assert_close(&logits, &cold(&f, &first, &[50]));
    let held: Vec<(usize, bool)> =
        b.0.kv_snapshots
            .iter()
            .map(|s| (s.kv_len, s.on_host))
            .collect();
    assert_eq!(held, vec![(50, true)], "the state is kept in host memory");
    assert_eq!(b.0.kv_snapshot_bytes(), 0, "it holds no card memory");
    answer(&mut b, &first, &logits, 6);

    let side = conversation(9, 12);
    b.set_answer_tokens(5);
    let (logits, n) = request(&mut b, &side, 11);
    assert_eq!(n, 12, "the short request is read whole");
    assert_close(&logits, &cold(&f, &side, &[11]));
    answer(&mut b, &side, &logits, 5);

    b.set_answer_tokens(0);
    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 20, "the next turn reads only its 20 new tokens");
    assert_close(&logits, &cold(&f, &second, &[50, 60]));
}

/// The replay of a coding agent: a long conversation kept on the cards, then a short request
/// whose prefill needs the card memory the conversation's state holds.
/// The state moves to host memory, with the rows it set aside, and the conversation's next turn
/// reads only its new tokens.
/// Run with the state's rows copied, and with its rows left in the cache.
#[test]
fn a_state_a_prefill_needs_the_room_of_goes_to_the_host_and_comes_back() {
    for states_only in [false, true] {
        let f = Fixture::new(match states_only {
            false => "conv-evicted-copy",
            true => "conv-evicted-states",
        });
        let mut b = GenericBackend(f.model());
        let room = states_only.then(RoomForStatesOnly::new);

        let first = prompt(60);
        let (logits, _) = request(&mut b, &first, 50);
        answer(&mut b, &first, &logits, 6);
        let held: Vec<(usize, bool)> =
            b.0.kv_snapshots
                .iter()
                .map(|s| (s.kv_len, s.on_host))
                .collect();
        assert_eq!(held, vec![(50, false)], "the state is kept on the cards");

        let side = conversation(9, 12);
        b.set_answer_tokens(5);
        PREFILL_TAKES_KEPT_STATES.with(|c| c.set(true));
        let (logits, n) = request(&mut b, &side, 11);
        PREFILL_TAKES_KEPT_STATES.with(|c| c.set(false));
        assert_eq!(n, 12, "the short request is read whole");
        assert_close(&logits, &cold(&f, &side, &[11]));
        answer(&mut b, &side, &logits, 5);
        let conversation_state = b.0.kv_snapshots.iter().find(|s| s.kv_len == 50);
        assert!(
            conversation_state.is_some_and(|s| s.on_host),
            "the prefill moved the conversation's state to host memory"
        );

        b.set_answer_tokens(0);
        let second = next_turn(&first, 50, 20, 3);
        let (logits, n) = request(&mut b, &second, 60);
        assert_eq!(
            n, 20,
            "the next turn reads only its 20 new tokens (rows left: {states_only})"
        );
        assert_close(&logits, &cold(&f, &second, &[50, 60]));
        drop(room);
    }
}

/// The replay after an agent compacts its history: the old conversation's rows are set aside
/// while the compacted one is read, then a short request comes, then the compacted
/// conversation's next turn.
/// Putting the old conversation's rows back before the short request writes over the rows of
/// the compacted one: those go to host memory first, and its next turn reads only its new
/// tokens.
/// Run with every state kept on the cards, and with the cards holding none, as on full cards.
#[test]
fn a_compacted_conversation_survives_the_rows_of_the_old_one_coming_back() {
    for no_card in [false, true] {
        let f = Fixture::new(match no_card {
            false => "conv-compacted-cards",
            true => "conv-compacted-host",
        });
        let mut b = GenericBackend(f.model());
        let _rows = RoomForStatesOnly::new();
        let cards = no_card.then(NoCardRoomForStates::new);

        let old = prompt(80);
        let (logits, _) = request(&mut b, &old, 70);
        answer(&mut b, &old, &logits, 6);

        let compacted = conversation(9, 50);
        b.set_answer_tokens(6);
        let (logits, n) = request(&mut b, &compacted, 49);
        assert_eq!(n, 50, "the compacted conversation is read whole");
        answer(&mut b, &compacted, &logits, 6);

        let side = conversation(5, 12);
        b.set_answer_tokens(5);
        let (logits, n) = request(&mut b, &side, 11);
        assert_eq!(n, 12);
        assert_close(&logits, &cold(&f, &side, &[11]));
        answer(&mut b, &side, &logits, 5);

        b.set_answer_tokens(6);
        let second = next_turn(&compacted, 49, 20, 3);
        let (logits, n) = request(&mut b, &second, 68);
        assert_eq!(
            n, 20,
            "the compacted conversation's next turn reads only its new tokens (no card: {no_card})"
        );
        assert_close(&logits, &cold(&f, &second, &[49, 68]));
        answer(&mut b, &second, &logits, 6);

        let side = conversation(4, 9);
        b.set_answer_tokens(3);
        let (logits, _) = request(&mut b, &side, 8);
        answer(&mut b, &side, &logits, 3);

        b.set_answer_tokens(0);
        let third = next_turn(&second, 68, 15, 5);
        let (logits, n) = request(&mut b, &third, 82);
        assert_eq!(n, 15, "and the turn after it its own (no card: {no_card})");
        assert_close(&logits, &cold(&f, &third, &[49, 68, 82]));
        drop(cards);
    }
}

/// A state neither the cards nor the host have room for is dropped: the next turn is read whole
/// and gives the logits of a cold read.
#[test]
fn a_state_neither_the_cards_nor_the_host_hold_is_dropped() {
    let f = Fixture::new("conv-state-nowhere");
    let mut b = GenericBackend(f.model());
    let cards = NoCardRoomForStates::new();
    let host = NoHostRoomForStates::new();

    let first = prompt(60);
    request(&mut b, &first, 50);
    assert!(b.0.kv_snapshots.is_empty(), "no state is kept");
    drop((cards, host));

    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 70, "the state was dropped");
    assert_close(&logits, &cold(&f, &second, &[60]));
}

/// A short request whose answer runs past the room it announced writes over rows that were not
/// set aside: the next turn is read whole and gives the logits of a cold read.
#[test]
fn a_short_request_that_writes_past_its_room_drops_the_conversation() {
    let f = Fixture::new("conv-side-past-room");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    request(&mut b, &first, 50);
    let side = conversation(9, 12);
    b.set_answer_tokens(2);
    let (logits, _) = request(&mut b, &side, 11);
    answer(&mut b, &side, &logits, 8);

    b.set_answer_tokens(0);
    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 70, "the rows past the room were written over");
    assert_close(&logits, &cold(&f, &second, &[60]));
}

/// Without room to set aside the rows a short request writes over, the conversation's state is
/// dropped as before: the next turn is read whole and gives the logits of a cold read.
#[test]
fn without_room_for_the_rows_a_short_request_drops_the_conversation() {
    let f = Fixture::new("conv-side-no-room");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    request(&mut b, &first, 50);
    let side = conversation(9, 12);
    let aside = NoRoomForRowsAside::new();
    let (logits, n) = request(&mut b, &side, 11);
    drop(aside);
    assert_eq!(n, 12);
    assert_close(&logits, &cold(&f, &side, &[11]));

    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(n, 70, "the state was dropped");
    assert_close(&logits, &cold(&f, &second, &[60]));
}

/// Two conversations that take turns each keep their own state: the second does not evict the
/// first.
#[test]
fn interleaved_conversations_each_read_only_their_new_tokens() {
    let f = Fixture::new("conv-interleaved");
    let mut b = GenericBackend(f.model());

    let a1 = conversation(1, 70);
    let b1 = conversation(2, 55);
    assert_eq!(read(&mut b, &a1, 60).1, 70);
    assert_eq!(read(&mut b, &b1, 45).1, 55);

    let a2 = next_turn(&a1, 60, 30, 7);
    let (logits, n) = read(&mut b, &a2, 80);
    assert_eq!(n, 30, "the first conversation's turn, after the other's");
    assert_close(&logits, &cold(&f, &a2, &[60, 80]));

    let b2 = next_turn(&b1, 45, 20, 9);
    let (logits, n) = read(&mut b, &b2, 55);
    assert_eq!(n, 20, "the second conversation's turn, after the first's");
    assert_close(&logits, &cold(&f, &b2, &[45, 55]));

    let a3 = next_turn(&a2, 80, 15, 2);
    assert_eq!(read(&mut b, &a3, 90).1, 15);
}

/// A model with no card keeps its states in host memory: a request for card room gives none back.
#[test]
fn states_of_a_model_without_a_card_are_not_given_back_for_card_room() {
    let f = Fixture::new("conv-host-states");
    let mut b = GenericBackend(f.model());
    assert_eq!(b.free_device_memory(), None);
    read(&mut b, &conversation(1, 70), 60);
    read(&mut b, &conversation(2, 55), 45);
    let held = b.0.kv_snapshot_bytes();
    assert!(held > 0, "the two conversations' states are kept");
    assert!(!b.reclaim_prefill_room(u64::MAX));
    assert_eq!(b.0.kv_snapshot_bytes(), held);
    assert_eq!(b.0.kv_snapshots.len(), 2);
}

/// A prefill's demand counts the history a layer reads back whole: the K and V rows of every
/// position before the one the prefill reaches, in F16, growing with that position.
/// A model whose layers read their history where it lies counts none.
#[test]
fn a_prefill_counts_the_history_a_layer_reads_back() {
    let f = Fixture::new("conv-history");
    let b = GenericBackend(f.model());
    let (_, n_kv, head_dim) = b.0.kv_layout();
    assert!(n_kv * head_dim > 0);
    assert_eq!(b.prefill_history_bytes(0), 0);
    let whole = match b.0.reads_history_whole() {
        true => (2 * 20_000 * n_kv * head_dim * 2) as u64,
        false => 0,
    };
    assert_eq!(b.prefill_history_bytes(20_000), whole);
    assert_eq!(
        b.prefill_history_bytes(40_000),
        2 * b.prefill_history_bytes(20_000)
    );
}

/// A prompt the same as the last, read again, reads only what follows the shared point.
#[test]
fn the_same_prompt_again_reads_its_tail() {
    let f = Fixture::new("conv-repeat");
    let mut b = GenericBackend(f.model());
    let turn = prompt(64);
    assert_eq!(read(&mut b, &turn, 56).1, 64);
    let (logits, n) = read(&mut b, &turn, 56);
    assert_eq!(n, 8);
    assert_close(&logits, &cold(&f, &turn, &[56]));
}

/// A state is dropped once its lease has run out, and a turn after that reads its prompt whole.
#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
fn a_state_past_its_lease_is_dropped() {
    let f = Fixture::new("conv-lease");
    let mut b = GenericBackend(f.model());
    let first = prompt(60);
    // The lease is a multiple of how long a read takes on this machine at this moment, so a
    // loaded machine cannot let it run out between two reads of the test.
    let started = std::time::Instant::now();
    read(&mut b, &first, 50);
    let lease = (started.elapsed() * 20).max(std::time::Duration::from_millis(1500));
    b.set_kv_lease(Some(lease));

    let soon = next_turn(&first, 50, 10, 1);
    assert_eq!(read(&mut b, &soon, 55).1, 10, "within the lease");

    std::thread::sleep(lease + std::time::Duration::from_millis(700));
    let late = next_turn(&soon, 55, 10, 4);
    assert_eq!(
        read(&mut b, &late, 60).1,
        65,
        "past the lease the prompt is read whole"
    );
}

/// With no lease a state stays until memory is wanted.
#[test]
fn without_a_lease_a_state_stays() {
    let f = Fixture::new("conv-no-lease");
    let mut b = GenericBackend(f.model());
    b.set_kv_lease(None);
    let first = prompt(60);
    read(&mut b, &first, 50);
    std::thread::sleep(std::time::Duration::from_millis(120));
    let again = next_turn(&first, 50, 10, 1);
    assert_eq!(read(&mut b, &again, 55).1, 10);
}

/// When memory is wanted, a conversation that came back stays and one that never did goes first.
#[test]
fn a_conversation_that_came_back_outlasts_one_that_never_did() {
    let f = Fixture::new("conv-rank");
    let mut m = f.model();
    let a = conversation(1, 40);
    let b = conversation(2, 40);
    let (la, lb) = (a[..30].to_vec(), b[..30].to_vec());
    for (turn, shared) in [(&a, &la), (&b, &lb)] {
        let x = Tensor::new(&turn[..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        m.forward(&x.narrow(1, 0, shared.len()).unwrap(), 0)
            .unwrap();
        assert!(m.snapshot_boundary(shared).unwrap());
        m.trim_kv(0);
    }
    // The first conversation's next turn restores its state; the second's was never asked for.
    let (covered, _) = m
        .restore_prefix(&next_turn(&a, 30, 5, 3), false)
        .unwrap()
        .unwrap();
    assert_eq!(covered, 30);

    let first_to_go = m
        .kv_snapshots
        .iter()
        .min_by_key(|s| s.rank())
        .map(|s| s.tokens.clone())
        .unwrap();
    assert_eq!(
        first_to_go, lb,
        "the conversation that never came back goes first"
    );
}

/// A chunk that runs out of memory is read again smaller, from the state the span began at, and
/// reads the same prompt as one that never failed.
#[test]
fn a_chunk_that_runs_out_of_memory_is_retried_smaller() {
    let f = Fixture::new("conv-oom");
    let mut b = GenericBackend(f.model());
    let first = prompt(60);
    read(&mut b, &first, 50);
    let second = next_turn(&first, 50, 150, 3);

    FORCED_CHUNK_ROWS.with(|c| c.set(40));
    let (logits, n) = read(&mut b, &second, 120);
    FORCED_CHUNK_ROWS.with(|c| c.set(usize::MAX));
    crate::inference::engine::llm_engine::reset_adaptive_prefill_chunk();

    assert_eq!(n, 150, "the span read was the same");
    // Reading in chunks of 35, the first half of the span that fits, from each span's start.
    assert_close(&logits, &cold(&f, &second, &[50, 85, 120, 155, 190]));
}

/// A turn resumed from a kept state that the store does not hold, whose chunk runs out of
/// memory, is read on from that state in smaller chunks.
/// It reads only its new tokens, and its logits are those of a cold read.
#[test]
fn a_resumed_turn_that_runs_out_of_memory_reads_on_from_its_state() {
    use super::state_cache_tests::{attach, open_store_holding_nothing};
    use crate::inference::engine::model_backend::{prefill_tile_rows, PREFILL_REPLAYS};
    let f = Fixture::new("conv-resume-oom");
    let store = open_store_holding_nothing(&f.store_dir());
    let mut b = GenericBackend(f.model());
    attach(&mut b.0, &store, b"");
    let first = prompt(60);
    b.set_prefix_boundary(None);
    b.try_restore_prefix(&first)
        .unwrap()
        .expect("the first turn is read");
    // A turn of one tile of rows: the ladder may read it one row at a time.
    let second = next_turn(&first, first.len(), prefill_tile_rows(), 3);

    FORCED_CHUNK_ROWS.with(|c| c.set(1));
    PREFILL_REPLAYS.with(|c| c.set(0));
    b.set_prefix_boundary(None);
    let read = b.try_restore_prefix(&second);
    let replays = PREFILL_REPLAYS.with(|c| c.get());
    FORCED_CHUNK_ROWS.with(|c| c.set(usize::MAX));
    crate::inference::engine::llm_engine::reset_adaptive_prefill_chunk();

    let logits = read.unwrap().expect("the turn is read from its kept state");
    assert!(replays > 0, "no pass ran out of memory");
    assert_eq!(
        b.prefix_covered(),
        first.len(),
        "the turn did not read on from its kept state"
    );
    assert_close(&floats(&logits), &cold(&f, &second, &[first.len()]));
}

/// A pass that runs out of memory after some chunks went through goes on from the first chunk
/// that did not, smaller: the rows read before it are not read again, and the prompt reads as
/// one that never failed.
#[test]
fn a_late_failure_goes_on_from_the_chunk_that_failed() {
    let f = Fixture::new("conv-late-oom");
    let mut b = GenericBackend(f.model());
    let first = prompt(60);
    read(&mut b, &first, 50);
    let second = next_turn(&first, 50, 150, 3);

    FORCED_LATE_OOM.with(|c| c.set((100, 50)));
    PREFILL_ROWS_READ.with(|c| c.set(0));
    let (logits, n) = read(&mut b, &second, 120);
    let rows = PREFILL_ROWS_READ.with(|c| c.get());
    FORCED_LATE_OOM.with(|c| c.set((usize::MAX, usize::MAX)));
    crate::inference::engine::llm_engine::reset_adaptive_prefill_chunk();

    assert_eq!(n, 150, "the span read was the same");
    assert_eq!(rows, 150, "each row of the span was read once");
    // The first chunk of the span (120 rows) went through whole; the rest followed in a
    // smaller one.
    assert_close(&logits, &cold(&f, &second, &[50, 170]));
}

/// A request abandoned while the kept state of its conversation is advanced over its new tokens
/// ends there with its cancellation: the turn is not read again from the start.
#[test]
fn an_abandoned_next_turn_ends_with_its_cancellation() {
    let f = Fixture::new("conv-cancel");
    let mut b = GenericBackend(f.model());
    let first = prompt(60);
    read(&mut b, &first, 50);
    let second = next_turn(&first, 50, 40, 3);
    b.set_prefix_boundary(Some(80));
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let _bound = crate::request_metrics::bind_prefill(None, Some(cancel));
    PREFILL_ROWS_READ.with(|c| c.set(0));
    let Err(e) = b.try_restore_prefix(&second) else {
        panic!("the abandoned turn ends with its cancellation");
    };
    let rows = PREFILL_ROWS_READ.with(|c| c.get());
    assert!(
        e.to_string()
            .contains(crate::request_metrics::PREFILL_CANCELLED),
        "{e}"
    );
    assert!(rows <= 40, "{rows} rows read, more than the turn added");
}

/// A prompt read layer by layer with a raised flag ends with its cancellation before its first
/// chunk has gone through every layer.
#[test]
fn a_layer_report_stops_an_abandoned_prompt_mid_forward() {
    let f = Fixture::new("conv-layer-cancel");
    let mut m = f.model();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let _bound = crate::request_metrics::bind_prefill(None, Some(cancel));
    let tokens = prompt(20);
    let ids = Tensor::new(&tokens[..], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let Err(e) = m.forward(&ids, 0) else {
        panic!("the abandoned prompt ends with its cancellation");
    };
    assert!(
        e.to_string()
            .contains(crate::request_metrics::PREFILL_CANCELLED),
        "{e}"
    );
}

/// Where a conversation's states are kept in [`answer_past_the_boundary`].
#[derive(Clone, Copy, Debug)]
enum Kept {
    /// Copied whole beside the model's layers.
    Copied,
    /// Their recurrent states copied, their attention rows left in the cache.
    RowsInPlace,
    /// In host memory, their attention rows left in the cache.
    Host,
}

/// A reasoning budget's second generation, then the conversation's next turn.
/// The first turn keeps the state at its boundary.
/// The second generation reads the first prompt, the reasoning written so far and the closing
/// tag, from the state at the boundary, and the state at its end is kept beside it.
/// The next turn renders the answer otherwise: it extends the boundary and not the end of the
/// second generation.
/// It reads only its new tokens, and its logits are those of a cold read.
/// With `side`, a short unrelated request is read and answered before the next turn.
fn answer_past_the_boundary(ordinal: Option<usize>, kept: Kept, side: bool) {
    let f = Fixture::new(&format!("conv-answer-past-{ordinal:?}-{kept:?}-{side}"));
    let mut b = GenericBackend(f.model_on(ordinal));
    assert_eq!(b.0.free_device_memory().is_some(), ordinal.is_some());
    let rows = matches!(kept, Kept::RowsInPlace).then(RoomForStatesOnly::new);
    let host = matches!(kept, Kept::Host).then(NoCardRoomForStates::new);

    let first = prompt(60);
    let (logits, n) = request(&mut b, &first, 50);
    assert_eq!(n, 60, "a first turn is read whole");
    answer(&mut b, &first, &logits, 6);

    let mut reasoned = first.clone();
    reasoned.extend((0..8).map(|i| ((i * 13 + 1) % VOCAB) as u32));
    let (logits, n) = request(&mut b, &reasoned, 50);
    assert_eq!(n, 18, "the second generation reads past the boundary state");
    answer(&mut b, &reasoned, &logits, 6);
    let mut held: Vec<usize> = b.0.kv_snapshots.iter().map(|s| s.kv_len).collect();
    held.sort_unstable();
    assert_eq!(held, vec![50, 68], "both states are kept ({kept:?})");
    if matches!(kept, Kept::Host) {
        assert!(b.0.kv_snapshots.iter().all(|s| s.on_host));
    }

    if side {
        let side = conversation(9, 12);
        b.set_answer_tokens(5);
        let (logits, n) = request(&mut b, &side, 11);
        assert_eq!(n, 12, "the short request is read whole");
        assert_close(&logits, &cold_on(&f, ordinal, &side, &[11]));
        answer(&mut b, &side, &logits, 5);
        b.set_answer_tokens(0);
    }

    let second = next_turn(&first, 50, 20, 3);
    let (logits, n) = request(&mut b, &second, 60);
    assert_eq!(
        n, 20,
        "the next turn reads only its 20 new tokens ({kept:?}, side request: {side})"
    );
    assert_close(&logits, &cold_on(&f, ordinal, &second, &[50, 60]));
    drop((rows, host));
}

#[test]
fn a_kept_answer_leaves_the_next_turn_its_boundary_state() {
    for kept in [Kept::Copied, Kept::RowsInPlace, Kept::Host] {
        for side in [false, true] {
            answer_past_the_boundary(None, kept, side);
        }
    }
}

/// [`a_kept_answer_leaves_the_next_turn_its_boundary_state`] with the model on a card.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_kept_answer_leaves_the_next_turn_its_boundary_state_on_a_card() {
    for kept in [Kept::Copied, Kept::RowsInPlace, Kept::Host] {
        for side in [false, true] {
            answer_past_the_boundary(Some(0), kept, side);
        }
    }
}

/// The tokens of `prompt` the states kept spare its read, as a routing ask counts them, with
/// `resident` the sequence the resident cache holds.
/// Every state listed with rows left in place passes the tests a restore makes.
fn credited(m: &GenericHeteroTransformer, resident: &[u32], prompt: &[u32]) -> usize {
    let kept = m.kept_prefixes(resident);
    for k in kept.iter().filter(|k| !k.copied) {
        assert_ne!(
            m.rows_own_exactly(&k.tokens, k.kv_len),
            Some(false),
            "the state at token {} is listed with rows that are not its own",
            k.kv_len
        );
    }
    kept.iter().map(|k| k.covers(prompt)).max().unwrap_or(0)
}

/// A state whose rows stay in the cache is credited to a prompt while its rows are its own,
/// and the credit is the tokens the prompt's read is spared.
/// Rows set aside with no row written past them keep the state.
/// An answer that writes past them, or a forward that writes over the rows without a cut,
/// takes the credit away.
#[test]
fn a_kept_state_is_credited_while_its_rows_are_its_own() {
    let f = Fixture::new("conv-kept-credit");
    let mut b = GenericBackend(f.model());
    let _room = RoomForStatesOnly::new();

    let first = prompt(60);
    request(&mut b, &first, 50);
    let second = next_turn(&first, 50, 20, 3);
    let credit = credited(&b.0, &first, &second);
    assert_eq!(credit, 50, "the state at the boundary is credited");
    let (_, n) = request(&mut b, &second, 60);
    assert_eq!(second.len() - n, credit);

    // A short request sets the first rows aside and writes no row past them.
    let side = conversation(9, 12);
    b.set_answer_tokens(5);
    let (logits, _) = request(&mut b, &side, 11);
    answer(&mut b, &side, &logits, 5);
    b.set_answer_tokens(0);
    let third = next_turn(&second, 60, 15, 5);
    let credit = credited(&b.0, &side, &third);
    assert_eq!(
        credit, 60,
        "the state whose rows were set aside is credited"
    );
    let (_, n) = request(&mut b, &third, 70);
    assert_eq!(third.len() - n, credit);

    // A short request whose answer writes past the rows set aside.
    let side = conversation(4, 9);
    b.set_answer_tokens(2);
    let (logits, _) = request(&mut b, &side, 8);
    answer(&mut b, &side, &logits, 40);
    b.set_answer_tokens(0);
    let fourth = next_turn(&third, 70, 10, 7);
    assert_eq!(
        credited(&b.0, &side, &fourth),
        0,
        "rows past those set aside were written"
    );
    let (_, n) = request(&mut b, &fourth, 75);
    assert_eq!(n, fourth.len(), "the turn is read whole");

    // A forward from position 0 writes over the rows without a cut.
    let other = conversation(9, 90);
    let x = Tensor::new(&other[..], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    b.0.forward(&x, 0).unwrap();
    assert!(b.0.keeps_rows_in_place(), "the state is still kept");
    let fifth = next_turn(&fourth, 75, 10, 9);
    assert_eq!(
        credited(&b.0, &other, &fifth),
        0,
        "its rows were written over"
    );
    let (_, n) = request(&mut b, &fifth, 80);
    assert_eq!(n, fifth.len(), "the turn is read whole");
}

/// Where a conversation's state finds room in [`side_request_between_turns`].
#[derive(Clone, Copy, Debug)]
enum Tier {
    /// The cards keep it.
    Cards,
    /// The cards have no room: host memory keeps it.
    Host,
    /// Neither the cards nor the host have room: the disk store keeps it, and files of other
    /// programs fill its disk before the short request.
    Disk,
    /// The disk store's filesystem is full from the start: the cards keep it.
    CardsWithFullDisk,
    /// The disk store's filesystem is full and the cards have no room: host memory keeps it.
    HostWithFullDisk,
}

/// The replay of a coding agent with a disk store: a long conversation's 2 turns, a short
/// request that shares nothing with it, then the conversation's third turn.
/// Each turn after the first reads only its new tokens and gives the logits of a cold read.
fn side_request_between_turns(ordinal: Option<usize>, tier: Tier) {
    let f = Fixture::new(&format!("conv-tiers-{ordinal:?}-{tier:?}"));
    let store = super::state_cache_tests::open_store(&f.store_dir());
    let full = matches!(tier, Tier::CardsWithFullDisk | Tier::HostWithFullDisk);
    if full {
        store.set_reach_for_test(Some(0));
    }
    // A token of prefill costs what it costs a large model on a long prompt, so a stored state
    // is worth reading back.
    store.tuning().prefilled(1, 3600.0);
    let mut m = f.model_on(ordinal);
    super::state_cache_tests::attach(&mut m, &store, b"");
    let mut b = GenericBackend(m);
    let no_card = !matches!(tier, Tier::Cards | Tier::CardsWithFullDisk);
    let cards = no_card.then(NoCardRoomForStates::new);
    let host = matches!(tier, Tier::Disk).then(NoHostRoomForStates::new);

    let first = prompt(100);
    let (logits, n) = request(&mut b, &first, 99);
    assert_eq!(n, 100, "a first turn is read whole ({tier:?})");
    assert_close(&logits, &cold_on(&f, ordinal, &first, &[]));
    answer(&mut b, &first, &logits, 6);
    let in_memory = !b.0.kv_snapshots.is_empty();
    assert_eq!(
        in_memory,
        !matches!(tier, Tier::Disk),
        "memory keeps it ({tier:?})"
    );
    if full {
        assert_eq!(store.stats().0, 0, "the full disk keeps nothing");
    }

    let second = next_turn(&first, 100, 30, 3);
    let (logits, n) = request(&mut b, &second, 129);
    assert_eq!(
        n, 30,
        "the second turn reads only its new tokens ({tier:?})"
    );
    assert_close(&logits, &cold_on(&f, ordinal, &second, &[100]));
    answer(&mut b, &second, &logits, 6);
    if matches!(tier, Tier::Disk) {
        // Files of other programs take every free byte of the disk.
        super::state_cache_tests::wait_for_len(&store, second.len());
        store.set_reach_for_test(Some(store.stats().1));
    }

    let side = conversation(9, 70);
    b.set_answer_tokens(5);
    let (logits, n) = request(&mut b, &side, 69);
    assert_eq!(n, 70, "the short request is read whole");
    assert_close(&logits, &cold_on(&f, ordinal, &side, &[]));
    answer(&mut b, &side, &logits, 5);
    b.set_answer_tokens(0);

    let third = next_turn(&second, 130, 20, 5);
    let (logits, n) = request(&mut b, &third, 149);
    assert_eq!(
        n, 20,
        "the third turn reads only its new tokens after the short request ({tier:?})"
    );
    assert_close(&logits, &cold_on(&f, ordinal, &third, &[100, 130]));
    drop((cards, host));
}

#[test]
fn a_short_request_between_turns_leaves_the_conversation_in_its_tier() {
    for tier in [
        Tier::Cards,
        Tier::Host,
        Tier::Disk,
        Tier::CardsWithFullDisk,
        Tier::HostWithFullDisk,
    ] {
        side_request_between_turns(None, tier);
    }
}

/// [`a_short_request_between_turns_leaves_the_conversation_in_its_tier`] with the model on a
/// card.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_short_request_between_turns_leaves_the_conversation_in_its_tier_on_a_card() {
    for tier in [
        Tier::Cards,
        Tier::Host,
        Tier::Disk,
        Tier::CardsWithFullDisk,
        Tier::HostWithFullDisk,
    ] {
        side_request_between_turns(Some(0), tier);
    }
}

/// With a state cache, a turn read from the start keeps the state at its boundary in the cache,
/// and the next turn read by another copy of the model resumes from it.
#[test]
fn a_turn_read_through_the_state_cache_keeps_its_boundary() {
    use super::state_cache_tests::{attach, open_store, wait_for_len};
    let f = Fixture::new("conv-cache-boundary");
    let store = open_store(&f.store_dir());
    let mut writer = f.model();
    attach(&mut writer, &store, b"boundary");
    let mut writer = GenericBackend(writer);
    let first = prompt(200);
    let (_, read_first) = read(&mut writer, &first, 150);
    assert_eq!(read_first, 200, "a first turn is read whole");
    wait_for_len(&store, 150);

    let mut reader = f.model();
    attach(&mut reader, &store, b"boundary");
    let mut reader = GenericBackend(reader);
    let second = next_turn(&first, 150, 40, 3);
    let (logits, read_second) = read(&mut reader, &second, 180);
    assert_eq!(
        read_second, 40,
        "the second turn reads only its 40 new tokens"
    );
    assert_close(&logits, &cold(&f, &second, &[150, 180]));
}
