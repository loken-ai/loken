//! Suffix drafting across requests: the answers a model wrote earlier, indexed in host memory,
//! draft the continuation of a context the model saw before.
//!
//! The method is SuffixDecoding (arXiv 2411.04975), as vLLM's suffix speculator runs it:
//! - Each finished answer is kept with the last prompt tokens before it.
//! - Each position of an answer is indexed under the 2 to 4 tokens before it.
//! - A key keeps the newest occurrence in each of its latest answers.
//! - A lookup counts how far each candidate matches the request's last tokens.
//! - The candidates of the longest match vote on the draft token by token.
//! - The draft ends where the share of its votes falls under the odds a drafted token needs.
//! - The draft is no longer than its match.
//! - Between the request's own tokens and the index, the longer match drafts.
//! - The request's own tokens draft on a tie.
//!
//! An answer drafts only for the requests of the caller scope that wrote it.
//! The index of a model is emptied when the model unloads.
//! It gives back its oldest answers first.
//! It does so to stay inside the host's free memory, and for any consumer short of host memory.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, RwLock, Weak};

use crate::inference::engine::cache_scope::CacheScope;
use crate::inference::engine::decode_step::{DRAFT_MAX, ODDS_FLOOR};
use crate::inference::serve::prompt_lookup::{NgramDraftCache, MAX_NGRAM, MIN_NGRAM};

/// The index of one model, shared by its requests.
pub type SharedSuffixIndex = Arc<RwLock<SuffixIndex>>;

/// One answer with the prompt tokens before it.
struct Answer {
    tokens: Vec<u32>,
    /// Tokens of the prompt at the front of `tokens`.
    lead: usize,
    /// The caller scope its keys are hashed under. 0 is the common scope.
    scope: u64,
}

/// One occurrence: the answer it lies in, and where its continuation starts.
#[derive(Clone, Copy, Debug)]
struct Slot {
    seq: u64,
    pos: u32,
}

/// Bytes of one slot.
const SLOT_BYTES: usize = std::mem::size_of::<Slot>();
/// Bytes of one key of the map: its hash, its list and the map's control byte.
const KEY_BYTES: usize = std::mem::size_of::<(u64, Vec<Slot>)>() + 1;

/// The earlier answers of one model and the keys that find them.
#[derive(Default)]
pub struct SuffixIndex {
    /// Oldest first.
    answers: VecDeque<Answer>,
    /// The sequence number of the oldest answer kept.
    first_seq: u64,
    /// Each key's occurrences, oldest first.
    keys: HashMap<u64, Vec<Slot>>,
    /// Bytes of the answers' tokens.
    answer_bytes: u64,
    /// Bytes of the keys' lists.
    slot_bytes: u64,
}

/// How many tokens a match is counted over: a longer match cannot draft more.
fn depth() -> usize {
    DRAFT_MAX
}

/// Occurrences a key keeps, the newest ones.
///
/// A vote over them gives a token's share in steps of 1 over their count.
/// That step is as fine as the lowest odds a drafted token is asked to have.
fn voters() -> usize {
    (1.0 / ODDS_FLOOR).ceil() as usize
}

/// The key of an n-gram in the caller scope `scope`: the scope, the n-gram's length and its
/// tokens, hashed.
/// 2 scopes never look up each other's keys.
fn key(scope: u64, tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    scope.hash(&mut h);
    tokens.hash(&mut h);
    h.finish()
}

impl SuffixIndex {
    /// Bytes the index holds.
    pub fn bytes(&self) -> u64 {
        self.answer_bytes
            + self.slot_bytes
            + (self.keys.capacity() * KEY_BYTES) as u64
            + (self.answers.capacity() * std::mem::size_of::<Answer>()) as u64
    }

    /// Answers kept.
    pub fn len(&self) -> usize {
        self.answers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.answers.is_empty()
    }

    /// The mark of the index as it stands: the answers stored later lie at or past it.
    pub fn mark(&self) -> u64 {
        self.first_seq + self.answers.len() as u64
    }

    /// Forgets every answer.
    pub fn clear(&mut self) {
        self.first_seq += self.answers.len() as u64;
        self.answers = VecDeque::new();
        self.keys = HashMap::new();
        self.answer_bytes = 0;
        self.slot_bytes = 0;
    }

    /// The keys of the positions of `tokens` from `lead` on in `scope`, each with the position
    /// it leads to.
    fn keys_of(scope: u64, tokens: &[u32], lead: usize) -> impl Iterator<Item = (usize, u64)> + '_ {
        (lead..tokens.len()).flat_map(move |j| {
            (MIN_NGRAM..=MAX_NGRAM)
                .filter(move |&n| j >= n)
                .map(move |n| (j, key(scope, &tokens[j - n..j])))
        })
    }

    /// Keeps `answer`, written after `prompt`, within `room` bytes more than the index holds.
    ///
    /// The answer is indexed with the last prompt tokens a match is counted over.
    /// The oldest answers then give way until the index fits.
    /// An answer that does not fit alone is not kept.
    pub fn insert(&mut self, prompt: &[u32], answer: &[u32], room: u64) {
        self.insert_in(0, prompt, answer, room);
    }

    /// [`Self::insert`] for the caller scope `scope`: only lookups of that scope find it.
    pub fn insert_in(&mut self, scope: u64, prompt: &[u32], answer: &[u32], room: u64) {
        if answer.is_empty() {
            return;
        }
        let allowed = self.bytes().saturating_add(room);
        let lead = prompt.len().min(depth());
        // MEMORY: budget `room`: the oldest answers give way below until the index fits it.
        let mut tokens = Vec::with_capacity(lead + answer.len());
        tokens.extend_from_slice(&prompt[prompt.len() - lead..]);
        tokens.extend_from_slice(answer);
        let seq = self.first_seq + self.answers.len() as u64;
        let keep = voters();
        for (j, k) in Self::keys_of(scope, &tokens, lead) {
            let list = self.keys.entry(k).or_default();
            let before = list.capacity();
            match list.last_mut() {
                Some(s) if s.seq == seq => s.pos = j as u32,
                _ => {
                    if list.len() >= keep {
                        list.remove(0);
                    }
                    // MEMORY: bounded by `voters` slots a key.
                    list.push(Slot { seq, pos: j as u32 });
                }
            }
            self.slot_bytes += ((list.capacity() - before) * SLOT_BYTES) as u64;
        }
        self.answer_bytes += (tokens.capacity() * std::mem::size_of::<u32>()) as u64;
        self.answers.push_back(Answer {
            tokens,
            lead,
            scope,
        });
        while self.bytes() > allowed && !self.answers.is_empty() {
            self.evict_oldest();
        }
    }

    /// Forgets the oldest answer and its occurrences.
    fn evict_oldest(&mut self) {
        let Some(answer) = self.answers.pop_front() else {
            return;
        };
        let seq = self.first_seq;
        self.first_seq += 1;
        self.answer_bytes -= (answer.tokens.capacity() * std::mem::size_of::<u32>()) as u64;
        for (_, k) in Self::keys_of(answer.scope, &answer.tokens, answer.lead) {
            let Some(list) = self.keys.get_mut(&k) else {
                continue;
            };
            while list.first().is_some_and(|s| s.seq <= seq) {
                list.remove(0);
            }
            if list.is_empty() {
                self.slot_bytes -= (list.capacity() * SLOT_BYTES) as u64;
                self.keys.remove(&k);
            }
        }
        if self.answers.is_empty() {
            self.clear();
        }
    }

    /// Gives back at least `needed` bytes, oldest answers first, or all it holds.
    /// Returns the bytes given back.
    pub fn free(&mut self, needed: u64) -> u64 {
        let before = self.bytes();
        while before.saturating_sub(self.bytes()) < needed && !self.answers.is_empty() {
            self.evict_oldest();
        }
        before.saturating_sub(self.bytes())
    }

    /// The draft the earlier answers give after `context`, at most `max_len` tokens, and the
    /// length of the match it continues; `0` when there is no draft.
    ///
    /// `min_odds` is the share of the votes the draft's tokens must keep together.
    pub fn lookup(&self, context: &[u32], max_len: usize, min_odds: f32) -> (Vec<u32>, usize) {
        self.lookup_before(0, context, max_len, min_odds, u64::MAX)
    }

    /// The draft of [`Self::lookup`] for the caller scope `scope`, from the answers of that
    /// scope stored before `mark` alone.
    fn lookup_before(
        &self,
        scope: u64,
        context: &[u32],
        max_len: usize,
        min_odds: f32,
        mark: u64,
    ) -> (Vec<u32>, usize) {
        let len = context.len();
        for n in (MIN_NGRAM..=MAX_NGRAM).rev() {
            if len < n {
                continue;
            }
            let Some(list) = self.keys.get(&key(scope, &context[len - n..])) else {
                continue;
            };
            // The candidates, newest first, with how far each matches.
            // MEMORY: bounded by `voters` slots a key.
            let mut found: Vec<(usize, &[u32], usize)> = Vec::with_capacity(list.len());
            for s in list.iter().rev().filter(|s| s.seq < mark) {
                let Some(answer) = s
                    .seq
                    .checked_sub(self.first_seq)
                    .and_then(|i| self.answers.get(i as usize))
                else {
                    continue;
                };
                let pos = s.pos as usize;
                let matched = (0..depth().min(pos).min(len))
                    .take_while(|&k| answer.tokens[pos - 1 - k] == context[len - 1 - k])
                    .count();
                if matched >= n {
                    found.push((matched, answer.tokens.as_slice(), pos));
                }
            }
            let Some(longest) = found.iter().map(|c| c.0).max() else {
                continue;
            };
            let alive: Vec<(&[u32], usize)> = found
                .into_iter()
                .filter(|c| c.0 == longest)
                .map(|c| (c.1, c.2))
                .collect();
            let draft = vote(alive, max_len.min(longest), min_odds);
            if draft.is_empty() {
                return (draft, 0);
            }
            return (draft, longest);
        }
        (Vec::new(), 0)
    }

    /// The draft for a request whose tokens `cache` holds: the request's own copy or the
    /// index's, the longer match first, the request's own on a tie.
    pub fn propose(&self, cache: &NgramDraftCache, min_odds: f32) -> (Vec<u32>, usize) {
        self.propose_before(0, cache, min_odds, u64::MAX)
    }

    /// The draft of [`Self::propose`] for the caller scope `scope`, with the answers of that
    /// scope stored before `mark` alone.
    pub fn propose_before(
        &self,
        scope: u64,
        cache: &NgramDraftCache,
        min_odds: f32,
        mark: u64,
    ) -> (Vec<u32>, usize) {
        let own = cache.lookup_extended(depth());
        if self.answers.is_empty() || mark <= self.first_seq {
            return own;
        }
        let theirs = self.lookup_before(
            scope,
            &cache.tail(depth()),
            cache.max_draft(),
            min_odds,
            mark,
        );
        if theirs.1 > own.1 || (own.0.is_empty() && !theirs.0.is_empty()) {
            theirs
        } else {
            own
        }
    }
}

/// The tokens `alive` agree on, position by position, up to `max_len`.
///
/// `alive` lists each candidate's answer and where its continuation starts, newest first.
/// At each position the most frequent token wins, the newest candidate's on a tie.
/// Its share is its votes over the candidates that agreed so far.
/// The draft ends before the token that takes the product of the shares under `min_odds`.
fn vote(mut alive: Vec<(&[u32], usize)>, max_len: usize, min_odds: f32) -> Vec<u32> {
    // MEMORY: bounded by the longest draft.
    let mut draft = Vec::with_capacity(max_len);
    let mut odds = 1.0f32;
    for d in 0..max_len {
        let next = |c: &(&[u32], usize)| c.0.get(c.1 + d).copied();
        let mut best: Option<(u32, usize)> = None;
        for c in &alive {
            let Some(t) = next(c) else { continue };
            let votes = alive.iter().filter(|o| next(o) == Some(t)).count();
            if best.is_none_or(|(_, v)| votes > v) {
                best = Some((t, votes));
            }
        }
        let Some((token, votes)) = best else { break };
        odds *= votes as f32 / alive.len() as f32;
        if odds < min_odds {
            break;
        }
        draft.push(token);
        alive.retain(|c| next(c) == Some(token));
    }
    draft
}

/// What a request drafts from without a drafter model: its own tokens and the earlier answers of
/// its model written in its caller scope.
pub(crate) struct CopyDrafts {
    index: SharedSuffixIndex,
    min_odds: f32,
    /// The caller scope of the request, folded. 0 is the common scope.
    scope: u64,
}

impl CopyDrafts {
    /// Drafts from the answers of `index` written in `scope`, each draft's tokens keeping
    /// `min_odds` of the votes together.
    pub(crate) fn new(index: &SharedSuffixIndex, min_odds: f32, scope: CacheScope) -> Self {
        Self {
            index: Arc::clone(index),
            min_odds,
            scope: scope.folded(),
        }
    }

    /// The draft after the tokens `cache` holds, and the length of the match it continues.
    pub(crate) fn propose(&self, cache: &NgramDraftCache) -> (Vec<u32>, usize) {
        self.index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .propose_before(self.scope, cache, self.min_odds, u64::MAX)
    }

    /// The draft after the tokens `cache` holds.
    pub(crate) fn draft(&self, cache: &NgramDraftCache) -> Vec<u32> {
        self.propose(cache).0
    }

    /// The draft after the tokens `cache` holds, from the answers stored before `mark` alone.
    pub(crate) fn draft_before(&self, cache: &NgramDraftCache, mark: u64) -> Vec<u32> {
        self.index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .propose_before(self.scope, cache, self.min_odds, mark)
            .0
    }

    /// The mark of the index as it stands.
    pub(crate) fn mark(&self) -> u64 {
        self.index.read().unwrap_or_else(|e| e.into_inner()).mark()
    }

    /// Keeps `answer`, written after `prompt`, as [`remember`] does, and returns the mark before it.
    pub(crate) fn remember(&self, prompt: &[u32], answer: &[u32]) -> u64 {
        remember(&self.index, self.scope, prompt, answer)
    }
}

/// The last tokens of `prompt` an answer is kept after.
pub fn context_of(prompt: &[u32]) -> &[u32] {
    &prompt[prompt.len().saturating_sub(depth())..]
}

/// Keeps `answer`, written after `prompt` in the folded caller scope `scope`, in `index`,
/// within the host's free memory.
///
/// The room is the host's available memory less its headroom, as every host cache takes it.
/// Returns the mark of the index before the answer.
pub fn remember(index: &SharedSuffixIndex, scope: u64, prompt: &[u32], answer: &[u32]) -> u64 {
    let room = if answer.is_empty() {
        0
    } else {
        crate::inference::place::layer_executor::host_spill_budget_bytes()
    };
    let mut index = index.write().unwrap_or_else(|e| e.into_inner());
    let mark = index.mark();
    index.insert_in(scope, prompt, answer, room);
    mark
}

/// The live indexes of the process, for the host-memory registry.
static INDEXES: Mutex<Vec<Weak<RwLock<SuffixIndex>>>> = Mutex::new(Vec::new());

/// A new empty index, listed with the host caches that give way first.
pub fn shared() -> SharedSuffixIndex {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    let index: SharedSuffixIndex = Arc::default();
    {
        let mut list = INDEXES.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.push(Arc::downgrade(&index));
    }
    REGISTERED.call_once(|| {
        crate::inference::place::vram_manager::register_first_host_cache(
            "suffix-index",
            Box::new(give_back),
        );
    });
    index
}

/// Gives back at least `needed` bytes from the live indexes, oldest answers first.
/// An index a request is writing is left alone.
fn give_back(needed: u64) -> u64 {
    let live: Vec<SharedSuffixIndex> = INDEXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    let mut freed = 0;
    for index in live {
        if freed >= needed {
            break;
        }
        if let Ok(mut i) = index.try_write() {
            freed += i.free(needed - freed);
        }
    }
    freed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Room no test reaches.
    const ROOM: u64 = u64::MAX / 2;

    /// The assistant's header a prompt ends with.
    const HEADER: [u32; 3] = [1, 2, 3];

    fn cache_of(tokens: &[u32]) -> NgramDraftCache {
        let mut c = NgramDraftCache::new_cascade(MIN_NGRAM, MAX_NGRAM, DRAFT_MAX, 256);
        c.push_many(tokens);
        c
    }

    /// An answer drafts for the requests of the caller scope that wrote it and for no other.
    #[test]
    fn an_answer_drafts_only_for_its_scope() {
        let index: SharedSuffixIndex = Arc::default();
        let (a, b) = (CacheScope::of_key("a"), CacheScope::of_key("b"));
        let answer = [10, 11, 12, 13, 14, 15];
        CopyDrafts::new(&index, 0.5, a).remember(&[40, 41, 1, 2, 3], &answer);
        let context = cache_of(&[50, 1, 2, 3, 10, 11, 12]);
        assert_eq!(
            CopyDrafts::new(&index, 0.5, a).draft(&context),
            [13, 14, 15]
        );
        assert!(CopyDrafts::new(&index, 0.5, b).draft(&context).is_empty());
        assert!(CopyDrafts::new(&index, 0.5, CacheScope::COMMON)
            .draft(&context)
            .is_empty());
        index.write().unwrap().free(u64::MAX);
        assert!(index.read().unwrap().is_empty());
    }

    /// A request that opens like an earlier one drafts the earlier answer, as far as its match.
    /// Further in, the answer drafts its rest.
    #[test]
    fn an_answer_seen_before_drafts_its_continuation() {
        let mut index = SuffixIndex::default();
        let answer = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        index.insert(&[40, 41, 1, 2, 3], &answer, ROOM);

        let (draft, matched) = index.propose(&cache_of(&[50, 51, 1, 2, 3]), 0.5);
        assert_eq!(matched, 3, "the header matches");
        assert_eq!(draft, vec![10, 11, 12], "no longer than the match");

        let (draft, matched) = index.propose(&cache_of(&[50, 1, 2, 3, 10, 11, 12, 13, 14]), 0.5);
        assert_eq!(matched, 8);
        assert_eq!(draft, vec![15, 16, 17, 18, 19]);

        assert!(index
            .propose(&cache_of(&[60, 61, 62, 63]), 0.5)
            .0
            .is_empty());
    }

    /// The longer match drafts, the request's own tokens or the index.
    /// On a tie the request's own tokens draft.
    #[test]
    fn the_longer_match_drafts_and_the_request_wins_a_tie() {
        let mut index = SuffixIndex::default();
        index.insert(&HEADER, &[7, 8, 9, 20, 21, 22], ROOM);
        // The request saw 8 9 once, followed by 30.
        let own = cache_of(&[8, 9, 30, 31, 32, 1, 2, 3, 7, 8, 9]);
        assert_eq!(
            own.lookup_extended(DRAFT_MAX),
            (vec![30, 31, 32, 1, 2, 3, 7], 2)
        );
        assert_eq!(index.propose(&own, 0.5), (vec![20, 21, 22], 6));

        let mut tie = SuffixIndex::default();
        tie.insert(&[], &[5, 6, 7, 40, 41], ROOM);
        let own = cache_of(&[5, 6, 7, 30, 31, 5, 6, 7]);
        assert_eq!(tie.propose(&own, 0.5), (vec![30, 31], 3));
    }

    /// The candidates vote: the most frequent continuation drafts, and the draft ends where its
    /// share of the votes falls under the odds asked for.
    #[test]
    fn the_vote_drafts_the_most_frequent_continuation() {
        let mut index = SuffixIndex::default();
        index.insert(&HEADER, &[10, 20, 30], ROOM);
        index.insert(&HEADER, &[10, 20, 30], ROOM);
        index.insert(&HEADER, &[10, 21, 30], ROOM);
        let context = [9, 1, 2, 3];
        assert_eq!(
            index.lookup(&context, DRAFT_MAX, 0.5),
            (vec![10, 20, 30], 3)
        );
        assert_eq!(index.lookup(&context, DRAFT_MAX, 0.7), (vec![10], 3));
        assert_eq!(index.lookup(&context, 1, 0.5), (vec![10], 3));
    }

    /// The index stays inside the host's room as it shrinks.
    /// The oldest answers give way, and the newest still drafts.
    #[test]
    fn the_index_stays_inside_its_room_and_forgets_its_oldest_answers() {
        let mut probe = SuffixIndex::default();
        let answer = |i: u32| (0..64).map(|t| 1000 * (i + 1) + t).collect::<Vec<u32>>();
        probe.insert(&HEADER, &answer(0), ROOM);
        // Room for about 3 answers on a host with nothing else.
        let limit = probe.bytes() * 3;
        let mut index = SuffixIndex::default();
        for i in 0..12 {
            let room = limit.saturating_sub(index.bytes());
            index.insert(&HEADER, &answer(i), room);
            assert!(
                index.bytes() <= limit,
                "answer {i}: {} > {limit}",
                index.bytes()
            );
        }
        assert!(index.len() < 12, "older answers gave way");
        assert!(!index.is_empty(), "the newest is kept");
        let first = answer(0);
        assert!(index.lookup(&first[..8], DRAFT_MAX, 0.5).0.is_empty());
        let last = answer(11);
        assert_eq!(
            index.lookup(&last[..8], DRAFT_MAX, 0.5).0,
            last[8..16].to_vec()
        );

        // An answer larger than the room is not kept.
        let mut small = SuffixIndex::default();
        small.insert(&HEADER, &answer(0), 0);
        assert!(small.is_empty());
        assert_eq!(small.bytes(), 0);
    }

    /// A consumer short of host memory takes the oldest answers first.
    /// A cleared index holds nothing and drafts nothing.
    #[test]
    fn the_index_gives_back_its_oldest_answers_and_clears() {
        let mut index = SuffixIndex::default();
        index.insert(&HEADER, &[10, 11, 12, 13, 14], ROOM);
        index.insert(&[4, 5, 6], &[20, 21, 22, 23, 24], ROOM);
        let freed = index.free(1);
        assert!(freed > 0);
        assert_eq!(index.len(), 1);
        assert!(index.lookup(&HEADER, DRAFT_MAX, 0.5).0.is_empty());
        assert_eq!(index.lookup(&[4, 5, 6], DRAFT_MAX, 0.5).0, vec![20, 21, 22]);

        index.clear();
        assert!(index.is_empty());
        assert_eq!(index.bytes(), 0);
        assert!(index.lookup(&[4, 5, 6], DRAFT_MAX, 0.5).0.is_empty());
    }
}
