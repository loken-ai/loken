//! A disk store of decode-state snapshots, found by the longest prefix of a prompt they cover.
//!
//! A snapshot is a small manifest plus references to content-addressed blocks. The manifest is an
//! opaque blob the caller encodes: the part of the state that belongs to its exact position. A
//! block holds what a block of `block_tokens` tokens added to the state and is named by the chain
//! hash of the tokens up to its end, so every snapshot of one conversation, and every snapshot of
//! conversations that share a prefix, names the same block files and stores each once.
//!
//! The chain: each block of tokens is hashed with its parent's hash and the scope (the identity of
//! the model and numerics); a manifest's key hashes the last full block's chain value with the
//! length and the tokens after that block. A lookup hashes the prompt once and probes one key per
//! distinct stored length, longest first, so it finds the longest stored prefix without the store
//! ever holding a token.
//!
//! Privacy: file names and the index hold lengths, hashes, byte counts, use counts and times; the
//! blobs are whatever the caller encodes, KV tensors and not text. The store is off unless the
//! operator gives it a directory, and the files are prompt-derived state.
//!
//! Durability: every file is written beside its name, synced, then renamed in, so a reader sees a
//! whole file or none. A manifest is written only after every block it names is on disk, and a
//! block a put is about to reference is counted before it is written, so eviction cannot take it
//! away between the two. A write that copies only the blocks not on disk holds the others from
//! the moment it looks until its last put, so eviction cannot take them away either. At open, a stray or foreign file is removed, a manifest whose block is
//! missing is dropped, and a block no manifest names is removed; an unreadable index is dropped
//! with a log line and rebuilt from the names.
//!
//! Eviction: when the manifests plus the blocks they reference pass the budget the least recently
//! used manifests go first, and a block goes with its last reference. In each family of manifests
//! - those sharing a first block - the one used most, the longest among equals, is pinned: it goes
//! last, so a long prefix that conversations keep coming back to outlives the one-off tails around
//! it. The manifest just written is never the victim.
//!
//! The states of conversations that went on go after every other state: a state a turn came back
//! to, and a state that continues one, which takes its uses.
//! On disk, the most recently used of them is the conversation in progress and stays.
//! A write makes its room before it starts, so it never needs space the filesystem lacks.
//!
//! Room: a store on disk without a budget grows into the free space of its filesystem, less one
//! more state of the largest size written.
//! It keeps the place it took when other files fill the filesystem.

use anyhow::{anyhow, Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The hash a stored snapshot or block is found by.
pub type Key = [u8; 16];

const SUFFIX: &str = "snap";
const BLOCK_SUFFIX: &str = "blk";
const BLOCK_DIR: &str = "blocks";
const INDEX_FILE: &str = "index.bin";
const GEOMETRY_FILE: &str = "geometry.bin";
const TMP_PREFIX: &str = ".tmp-";

/// One stored snapshot: its manifest file and the blocks it references.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub key: Key,
    /// Tokens the snapshot's state covers.
    pub len: usize,
    family: u64,
    /// Size of the manifest file.
    pub bytes: u64,
    last_used: u64,
    hits: u64,
    /// The blocks the snapshot references, in token order.
    pub blocks: Vec<Key>,
}

use super::container::{self, STATE_BLOCK, STATE_GEOMETRY, STATE_INDEX, STATE_MANIFEST};

/// The version every kind of file of this store is written at.
const FILE_VERSION: u16 = 1;

/// How often and how recently each snapshot was used, which orders the evictions: one 32-byte
/// record per snapshot, its key, the time it was last used and the times it was used.
fn encode_index(uses: &HashMap<Key, (u64, u64)>) -> Vec<u8> {
    let mut body = Vec::with_capacity(uses.len() * 32);
    for (key, (last_used, hits)) in uses {
        body.extend_from_slice(key);
        body.extend_from_slice(&last_used.to_le_bytes());
        body.extend_from_slice(&hits.to_le_bytes());
    }
    container::seal(STATE_INDEX, FILE_VERSION, &body, false)
}

fn decode_index(file: Vec<u8>) -> Option<HashMap<Key, (u64, u64)>> {
    let (_, body) = container::open(STATE_INDEX, file).ok()?;
    if body.len() % 32 != 0 {
        return None;
    }
    Some(
        body.chunks_exact(32)
            .map(|r| {
                (
                    r[..16].try_into().unwrap(),
                    (
                        u64::from_le_bytes(r[16..24].try_into().unwrap()),
                        u64::from_le_bytes(r[24..32].try_into().unwrap()),
                    ),
                )
            })
            .collect(),
    )
}

/// The block size of each scope: one 40-byte record per scope, its hash and the size in tokens.
fn encode_geometry(geometry: &HashMap<[u8; 32], usize>) -> Vec<u8> {
    let mut body = Vec::with_capacity(geometry.len() * 40);
    for (scope, tokens) in geometry {
        body.extend_from_slice(scope);
        body.extend_from_slice(&(*tokens as u64).to_le_bytes());
    }
    container::seal(STATE_GEOMETRY, FILE_VERSION, &body, false)
}

fn decode_geometry(file: Vec<u8>) -> Option<HashMap<[u8; 32], usize>> {
    let (_, body) = container::open(STATE_GEOMETRY, file).ok()?;
    if body.len() % 40 != 0 {
        return None;
    }
    Some(
        body.chunks_exact(40)
            .map(|r| {
                (
                    r[..32].try_into().unwrap(),
                    u64::from_le_bytes(r[32..40].try_into().unwrap()) as usize,
                )
            })
            .filter(|(_, v)| *v > 0)
            .collect(),
    )
}

struct Inner {
    entries: HashMap<Key, Entry>,
    /// Manifests (and puts in flight) referencing each block, and each block's size on disk.
    refs: HashMap<Key, usize>,
    block_bytes: HashMap<Key, u64>,
}

pub struct StateStore {
    dir: PathBuf,
    /// The files of a store kept in host memory, by path, none of them on disk; `None` for a
    /// store in its directory.
    memory: Option<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>>,
    /// Bytes the operator allows; 0 derives the limit from the filesystem's free space.
    budget: u64,
    /// Tokens per block the operator fixed for every scope; 0 derives one per scope.
    block_tokens: usize,
    /// The block size settled for each scope, kept in the directory so a restart finds the chain
    /// it wrote.
    geometry: Mutex<HashMap<[u8; 32], usize>>,
    inner: Mutex<Inner>,
    tmp_seq: AtomicU64,
    tuning: super::state_tune::Tuning,
    /// Bytes of writes waiting, and the turn they take on the disk one at a time.
    pending: Arc<AtomicU64>,
    turn: Arc<Mutex<()>>,
    /// The states the writes admitted are writing, and the signal a write ends with.
    writing: Arc<Writing>,
    /// Uses recorded in memory that the index file does not hold yet. A use only orders the
    /// evictions, so it is written with the next change and when the store closes, not on every read.
    uses_dirty: std::sync::atomic::AtomicBool,
    /// The most bytes a store on disk has held once a write settled, from what it found at
    /// open: the place it keeps when other files fill the filesystem.
    taken: AtomicU64,
    /// What the store holds and the filesystem has free together, set by a test in place of
    /// the filesystem's.
    #[cfg(test)]
    reach_for_test: Mutex<Option<u64>>,
}

impl Drop for StateStore {
    fn drop(&mut self) {
        if self.memory.is_none() && self.uses_dirty.load(Ordering::Relaxed) {
            self.save_index();
        }
    }
}

/// The keys and lengths of the states being written, and the signal a write ends with.
#[derive(Default)]
struct Writing {
    states: Mutex<Vec<(Key, usize)>>,
    ended: std::sync::Condvar,
}

/// A write admitted to the queue. Dropping it releases its bytes and the states it covers.
pub struct WriteTicket {
    pending: Arc<AtomicU64>,
    turn: Arc<Mutex<()>>,
    bytes: u64,
    writing: Arc<Writing>,
    covered: Vec<Key>,
}

impl WriteTicket {
    /// Waits for the disk's turn, then runs `write`.
    pub fn run<T>(&self, write: impl FnOnce() -> T) -> T {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        write()
    }

    /// Counts the state of the first `len` tokens of the sequence `keys` hashes as written by
    /// this ticket until it is dropped.
    pub fn covers(&mut self, keys: &PrefixKeys, len: usize) {
        if let Some((key, _)) = keys.at(len) {
            let mut states = self
                .writing
                .states
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            states.push((key, len));
            self.covered.push(key);
        }
    }
}

impl Drop for WriteTicket {
    fn drop(&mut self) {
        self.pending.fetch_sub(self.bytes, Ordering::Relaxed);
        let mut states = self
            .writing
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for key in &self.covered {
            if let Some(i) = states.iter().position(|(k, _)| k == key) {
                states.swap_remove(i);
            }
        }
        drop(states);
        self.writing.ended.notify_all();
    }
}

/// Blocks on disk that a write relies on, kept from eviction while this lives.
/// Dropping it releases them, and deletes those no state names.
pub struct HeldBlocks {
    store: Arc<StateStore>,
    hashes: Vec<Key>,
}

impl HeldBlocks {
    /// The first block not held: the blocks before it stay on disk while the hold lives.
    pub fn first(&self) -> usize {
        self.hashes.len()
    }
}

impl Drop for HeldBlocks {
    fn drop(&mut self) {
        self.store.release_blocks(&self.hashes);
    }
}

/// The identity of a model's numerics from the parts that define them, in order: a part that
/// changes (a file digest, a numerics setting) gives another identity.
pub fn identity(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"loken state identity");
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize().into()
}

/// The hashes of a token sequence under one scope: a chain over its full blocks, from which the
/// key at any length up to its own is read.
pub struct PrefixKeys<'a> {
    tokens: &'a [u32],
    block_tokens: usize,
    root: Key,
    chain: Vec<Key>,
}

fn short(digest: impl AsRef<[u8]>) -> Key {
    digest.as_ref()[..16].try_into().unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<Key> {
    if s.len() != 32 {
        return None;
    }
    let mut key = [0u8; 16];
    for (i, b) in key.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(key)
}

fn now_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

impl<'a> PrefixKeys<'a> {
    fn new(scope: &[u8; 32], block_tokens: usize, tokens: &'a [u32]) -> Self {
        let root = short(
            Sha256::new()
                .chain_update(scope)
                .chain_update(b"root")
                .finalize(),
        );
        let mut prev = root;
        let chain = tokens
            .chunks_exact(block_tokens)
            .map(|block| {
                let mut h = Sha256::new().chain_update(prev);
                for t in block {
                    h.update(t.to_le_bytes());
                }
                prev = short(h.finalize());
                prev
            })
            .collect();
        Self {
            tokens,
            block_tokens,
            root,
            chain,
        }
    }

    /// The key of the first `len` tokens and the family it belongs to, `None` past the end.
    fn at(&self, len: usize) -> Option<(Key, u64)> {
        if len > self.tokens.len() || len == 0 {
            return None;
        }
        let full = len / self.block_tokens;
        let parent = if full == 0 {
            self.root
        } else {
            self.chain[full - 1]
        };
        let mut h = Sha256::new()
            .chain_update(parent)
            .chain_update((len as u64).to_le_bytes());
        for t in &self.tokens[full * self.block_tokens..len] {
            h.update(t.to_le_bytes());
        }
        let key = short(h.finalize());
        let family_of = self.chain.first().copied().unwrap_or(key);
        Some((key, u64::from_le_bytes(family_of[..8].try_into().unwrap())))
    }

    /// The hash of the block ending at token `(b + 1) * block_tokens`, `None` past the sequence.
    pub fn block_hash(&self, b: usize) -> Option<Key> {
        self.chain.get(b).copied()
    }

    /// Tokens the sequence has.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

fn file_name(len: usize, family: u64, key: &Key) -> String {
    format!("{len:012}.{family:016x}.{}.{SUFFIX}", hex(key))
}

fn parse_name(name: &str) -> Option<(usize, u64, Key)> {
    let stem = name.strip_suffix(&format!(".{SUFFIX}"))?;
    let mut parts = stem.split('.');
    let len = parts.next()?.parse().ok()?;
    let family = u64::from_str_radix(parts.next()?, 16).ok()?;
    let key = unhex(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((len, family, key))
}

/// The blocks a manifest file names, from its header, and where the caller's payload starts.
/// The blocks a manifest body names and where its payload starts: the count, the hashes, then
/// the payload.
fn read_header(body: &[u8]) -> Option<(Vec<Key>, usize)> {
    let n = u32::from_le_bytes(body.get(..4)?.try_into().ok()?) as usize;
    let end = n.checked_mul(16)?.checked_add(4)?;
    let hashes = body.get(4..end)?;
    Some((
        hashes
            .chunks_exact(16)
            .map(|c| c.try_into().unwrap())
            .collect(),
        end,
    ))
}

impl StateStore {
    /// Open (creating) the store in `dir`. `budget` is in bytes, 0 to derive it from the free
    /// space of the filesystem; `block_tokens` the block size of the hash chain for every scope,
    /// 0 to settle one per scope (see [`Self::settle`]). A block size must not change for a store
    /// in use.
    pub fn open(dir: PathBuf, budget: u64, block_tokens: usize) -> Result<Self> {
        use std::io::Read;
        std::fs::create_dir_all(dir.join(BLOCK_DIR)).with_context(|| dir.display().to_string())?;
        let uses = match std::fs::read(dir.join(INDEX_FILE)) {
            Ok(b) => decode_index(b).unwrap_or_else(|| {
                tracing::warn!("state cache: index unreadable; rebuilt from the file names");
                HashMap::new()
            }),
            Err(_) => HashMap::new(),
        };
        let mut block_bytes: HashMap<Key, u64> = HashMap::new();
        for item in std::fs::read_dir(dir.join(BLOCK_DIR))? {
            let item = item?;
            let name = item.file_name().to_string_lossy().into_owned();
            let hash = name
                .strip_suffix(&format!(".{BLOCK_SUFFIX}"))
                .and_then(unhex);
            match hash {
                Some(h) => {
                    block_bytes.insert(h, item.metadata()?.len());
                }
                None => {
                    let _ = std::fs::remove_file(item.path());
                }
            }
        }
        let mut entries = HashMap::new();
        let mut refs: HashMap<Key, usize> = HashMap::new();
        for item in std::fs::read_dir(&dir)? {
            let item = item?;
            let name = item.file_name().to_string_lossy().into_owned();
            if name == INDEX_FILE || name == BLOCK_DIR || name == GEOMETRY_FILE {
                continue;
            }
            if name.starts_with(TMP_PREFIX) {
                let _ = std::fs::remove_file(item.path());
                continue;
            }
            let Some((len, family, key)) = parse_name(&name) else {
                tracing::warn!("state cache: {name} is not a snapshot of ours; removed");
                let _ = std::fs::remove_file(item.path());
                continue;
            };
            let mut head = Vec::new();
            let blocks = std::fs::File::open(item.path())
                .and_then(|f| {
                    // The file header and the block count, then as many hashes as it says.
                    let mut f = f.take((container::HEADER_LEN + 4) as u64);
                    f.read_to_end(&mut head)?;
                    let n = head
                        .get(container::HEADER_LEN..)
                        .and_then(|b| b.try_into().ok())
                        .map_or(0, |b: [u8; 4]| u32::from_le_bytes(b) as u64);
                    let mut f = f.into_inner().take(n * 16);
                    f.read_to_end(&mut head)
                })
                .ok()
                .filter(|_| container::peek(STATE_MANIFEST, &head).is_some())
                .and_then(|_| read_header(&head[container::HEADER_LEN..]))
                .map(|(b, _)| b);
            let Some(blocks) = blocks.filter(|b| b.iter().all(|h| block_bytes.contains_key(h)))
            else {
                tracing::warn!("state cache: {name} is damaged or names a missing block; removed");
                let _ = std::fs::remove_file(item.path());
                continue;
            };
            let meta = item.metadata()?;
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let (last_used, hits) = uses.get(&key).copied().unwrap_or((mtime, 0));
            for b in &blocks {
                *refs.entry(*b).or_default() += 1;
            }
            entries.insert(
                key,
                Entry {
                    key,
                    len,
                    family,
                    bytes: meta.len(),
                    last_used,
                    hits,
                    blocks,
                },
            );
        }
        // A block no manifest names was an interrupted write.
        block_bytes.retain(|h, _| {
            let keep = refs.contains_key(h);
            if !keep {
                let _ = std::fs::remove_file(
                    dir.join(BLOCK_DIR)
                        .join(format!("{}.{BLOCK_SUFFIX}", hex(h))),
                );
            }
            keep
        });
        let geometry: HashMap<[u8; 32], usize> = std::fs::read(dir.join(GEOMETRY_FILE))
            .ok()
            .and_then(decode_geometry)
            .unwrap_or_default();
        let store = Self {
            dir,
            memory: None,
            budget,
            block_tokens,
            geometry: Mutex::new(geometry),
            inner: Mutex::new(Inner {
                entries,
                refs,
                block_bytes,
            }),
            tmp_seq: AtomicU64::new(0),
            tuning: Default::default(),
            pending: Arc::new(AtomicU64::new(0)),
            turn: Arc::new(Mutex::new(())),
            writing: Default::default(),
            uses_dirty: Default::default(),
            taken: AtomicU64::new(0),
            #[cfg(test)]
            reach_for_test: Mutex::new(None),
        };
        store.taken.store(store.held_bytes(), Ordering::Relaxed);
        Ok(store)
    }

    /// A store in host memory: what a store on disk keeps, held only while the process lives and
    /// never written. `budget` is in bytes, 0 to derive it from the host memory a component may
    /// take; `block_tokens` as [`Self::open`] takes it.
    pub fn in_memory(budget: u64, block_tokens: usize) -> Self {
        Self {
            dir: PathBuf::from("state-cache-in-memory"),
            memory: Some(Mutex::new(HashMap::new())),
            budget,
            block_tokens,
            geometry: Mutex::new(HashMap::new()),
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                refs: HashMap::new(),
                block_bytes: HashMap::new(),
            }),
            tmp_seq: AtomicU64::new(0),
            tuning: Default::default(),
            pending: Arc::new(AtomicU64::new(0)),
            turn: Arc::new(Mutex::new(())),
            writing: Default::default(),
            uses_dirty: Default::default(),
            taken: AtomicU64::new(0),
            #[cfg(test)]
            reach_for_test: Mutex::new(None),
        }
    }

    /// Whether the store is held in host memory rather than in a directory.
    pub fn is_in_memory(&self) -> bool {
        self.memory.is_some()
    }

    /// The bytes of the file at `path`.
    fn load(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        match &self.memory {
            Some(files) => files
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(path)
                .map(|b| b.as_ref().clone())
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound)),
            None => std::fs::read(path),
        }
    }

    /// Removes the file at `path`, if there is one.
    fn unlink(&self, path: &Path) {
        match &self.memory {
            Some(files) => {
                files.lock().unwrap_or_else(|e| e.into_inner()).remove(path);
            }
            None => {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// The block size the operator fixed, 0 when each scope settles its own.
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// The block size of the chain under `scope`: the operator's when one was fixed, else the one
    /// settled for it. Panics when neither exists: a cache settles its scope before it hashes.
    pub fn block_tokens_of(&self, scope: &[u8; 32]) -> usize {
        if self.block_tokens > 0 {
            return self.block_tokens;
        }
        *self
            .geometry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(scope)
            .expect("state cache: the scope's block size was not settled")
    }

    /// Settles the block size of `scope`: the operator's when fixed, the one kept from an earlier
    /// run when there is one, else `derive` computes it from the store's measurements and it is
    /// kept.
    pub fn settle(&self, scope: &[u8; 32], derive: impl FnOnce(&Self) -> usize) -> usize {
        if self.block_tokens > 0 {
            return self.block_tokens;
        }
        if let Some(&b) = self
            .geometry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(scope)
        {
            return b;
        }
        let b = derive(self).max(1);
        let bytes = {
            let mut g = self.geometry.lock().unwrap_or_else(|e| e.into_inner());
            g.insert(*scope, b);
            encode_geometry(&g)
        };
        let _ = self.write_file(&self.dir.join(GEOMETRY_FILE), &bytes);
        b
    }

    /// The directory the store lives in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What the engine and the disk have been measured to do.
    pub fn tuning(&self) -> &super::state_tune::Tuning {
        &self.tuning
    }

    /// Bytes the store may hold with `held` on disk now: the operator's budget, else what is held
    /// and what the filesystem still offers less room for one more state of the largest size
    /// written. `None` when the filesystem cannot say.
    /// A store on disk keeps the place it took while other files fill the filesystem.
    /// A store in host memory follows what the host has free.
    fn limit(&self, held: u64) -> Option<u64> {
        if self.budget > 0 {
            return Some(self.budget);
        }
        let (free, taken) = match self.memory {
            Some(_) => (
                crate::inference::place::layer_executor::host_spill_budget_bytes(),
                0,
            ),
            None => (self.free_on_disk(held)?, self.taken.load(Ordering::Relaxed)),
        };
        Some(super::state_tune::derived_budget(
            held,
            free,
            self.tuning.get().largest_state,
            taken,
        ))
    }

    /// Free bytes on the filesystem of the store's directory, with `held` bytes in the store.
    fn free_on_disk(&self, held: u64) -> Option<u64> {
        #[cfg(test)]
        if let Some(reach) = *self
            .reach_for_test
            .lock()
            .unwrap_or_else(|e| e.into_inner())
        {
            return Some(reach.saturating_sub(held));
        }
        let _ = held;
        super::state_tune::free_space(&self.dir)
    }

    /// Makes the filesystem hold `reach` bytes for what the store holds and what is free beside
    /// it, as when other files take the rest, for a test.
    #[cfg(test)]
    pub(crate) fn set_reach_for_test(&self, reach: Option<u64>) {
        *self
            .reach_for_test
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = reach;
    }

    /// Gives back the states least worth keeping until a write of `bytes` fits beside what the
    /// store holds, within its limit and in the free space of its filesystem.
    /// Blocks a write holds stay.
    /// False, with nothing given back, when `bytes` exceed the limit itself.
    pub fn make_room(&self, bytes: u64) -> bool {
        let held = self.held_bytes();
        let Some(limit) = self.limit(held) else {
            return true;
        };
        if bytes > limit {
            return false;
        }
        self.evict_to(&Key::default(), true, |total| {
            self.limit(total).map(|l| l.saturating_sub(bytes))
        });
        let held = self.held_bytes();
        self.limit(held)
            .is_none_or(|l| held.saturating_add(bytes) <= l)
    }

    /// Bytes the store could hold now: its limit, unbounded when the filesystem cannot say.
    pub fn room(&self) -> u64 {
        self.limit(self.held_bytes()).unwrap_or(u64::MAX)
    }

    /// What restoring `entry` reads: its manifest and its blocks.
    pub fn entry_bytes(&self, entry: &Entry) -> u64 {
        let g = self.lock();
        entry.bytes
            + entry
                .blocks
                .iter()
                .map(|b| g.block_bytes.get(b).copied().unwrap_or(0))
                .sum::<u64>()
    }

    /// The bytes of the manifests and blocks on disk.
    fn held_bytes(&self) -> u64 {
        self.stats().1
    }

    /// Admits a write of `bytes` to the queue when the disk drains what waits within
    /// `window_s`, the compute time of the prompt the state belongs to.
    /// A store in host memory has no disk to wait for: it admits every write.
    pub fn admit(&self, bytes: u64, window_s: Option<f64>) -> Option<WriteTicket> {
        let pending = self.pending.load(Ordering::Relaxed);
        let w = self.tuning.get().write.per_sec();
        if self.memory.is_none() && !super::state_tune::write_may_queue(pending, bytes, w, window_s)
        {
            return None;
        }
        self.pending.fetch_add(bytes, Ordering::Relaxed);
        Some(WriteTicket {
            pending: self.pending.clone(),
            turn: self.turn.clone(),
            bytes,
            writing: self.writing.clone(),
            covered: Vec::new(),
        })
    }

    /// Whether a write admitted holds the state of the first `len` tokens of the sequence
    /// `keys` hashes.
    pub fn is_writing(&self, keys: &PrefixKeys, len: usize) -> bool {
        let states = self
            .writing
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        writes_prefix(&states, keys, len, true)
    }

    /// Waits for the writes admitted of the states the sequence `keys` hashes begins with, of
    /// `max_len` tokens at most.
    /// Each write ends within the time its admission allowed.
    pub fn await_writes(&self, keys: &PrefixKeys, max_len: usize) {
        let states = self
            .writing
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ended = self
            .writing
            .ended
            .wait_while(states, |states| writes_prefix(states, keys, max_len, false))
            .unwrap_or_else(|e| e.into_inner());
    }

    /// Whether block `b` of the sequence `keys` hashes is held already.
    pub fn has_block(&self, keys: &PrefixKeys, b: usize) -> bool {
        keys.block_hash(b)
            .is_some_and(|h| self.lock().block_bytes.contains_key(&h))
    }

    /// The hashes of `tokens` under `scope`.
    pub fn keys<'a>(&self, scope: &[u8; 32], tokens: &'a [u32]) -> PrefixKeys<'a> {
        PrefixKeys::new(scope, self.block_tokens_of(scope), tokens)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn path_of(&self, e: &Entry) -> PathBuf {
        self.dir.join(file_name(e.len, e.family, &e.key))
    }

    fn block_path(&self, h: &Key) -> PathBuf {
        self.dir
            .join(BLOCK_DIR)
            .join(format!("{}.{BLOCK_SUFFIX}", hex(h)))
    }

    /// The stored snapshots that are prefixes of the sequence `keys` hashes and no longer than
    /// `max_len`, longest first.
    pub fn candidates(&self, keys: &PrefixKeys, max_len: usize) -> Vec<Entry> {
        let g = self.lock();
        let mut lens: Vec<usize> = g
            .entries
            .values()
            .map(|e| e.len)
            .filter(|&l| l <= max_len)
            .collect();
        lens.sort_unstable_by(|a, b| b.cmp(a));
        lens.dedup();
        lens.into_iter()
            .filter_map(|l| keys.at(l))
            .filter_map(|(key, _)| g.entries.get(&key).cloned())
            .collect()
    }

    /// The manifest payload of a stored snapshot, counted as a use. A file that cannot be read is
    /// dropped.
    pub fn read(&self, entry: &Entry) -> Result<Vec<u8>> {
        let path = self.path_of(entry);
        let bytes = self.load(&path).map_err(anyhow::Error::from).and_then(|b| {
            let (_, body) = container::open(STATE_MANIFEST, b)?;
            let (_, start) = read_header(&body).ok_or_else(|| anyhow!("manifest header"))?;
            Ok(body[start..].to_vec())
        });
        match bytes {
            Ok(bytes) => {
                {
                    let mut g = self.lock();
                    if let Some(e) = g.entries.get_mut(&entry.key) {
                        e.last_used = now_nanos();
                        e.hits += 1;
                    }
                }
                self.uses_dirty.store(true, Ordering::Relaxed);
                Ok(bytes)
            }
            Err(e) => {
                self.forget(entry);
                Err(anyhow!("{}: {e}", path.display()))
            }
        }
    }

    /// Counts a use of the stored state of the first `len` tokens of the sequence `keys` hashes,
    /// which a turn came back to from a copy held elsewhere.
    /// False when the store holds no such state.
    pub fn note_use(&self, keys: &PrefixKeys, len: usize) -> bool {
        let Some((key, _)) = keys.at(len) else {
            return false;
        };
        let used = {
            let mut g = self.lock();
            g.entries.get_mut(&key).map(|e| {
                e.last_used = now_nanos();
                e.hits += 1;
            })
        };
        if used.is_some() {
            self.uses_dirty.store(true, Ordering::Relaxed);
        }
        used.is_some()
    }

    /// Whether the store holds the state of the first `len` tokens of the sequence `keys`
    /// hashes.
    pub fn holds(&self, keys: &PrefixKeys, len: usize) -> bool {
        keys.at(len)
            .is_some_and(|(key, _)| self.lock().entries.contains_key(&key))
    }

    /// The bytes of a block a manifest references. A block that cannot be read is an error the
    /// caller answers by forgetting the snapshot that needs it.
    pub fn read_block(&self, hash: &Key) -> Result<Vec<u8>> {
        let path = self.block_path(hash);
        self.load(&path)
            .and_then(|b| container::open(STATE_BLOCK, b).map(|(_, body)| body))
            .map_err(|e| anyhow!("{}: {e}", path.display()))
    }

    /// Remove a snapshot that proved unusable, and the blocks only it referenced.
    pub fn forget(&self, entry: &Entry) {
        self.unlink(&self.path_of(entry));
        self.drop_entry(&entry.key);
        self.save_index();
    }

    /// Remove an entry from the index and release its blocks, deleting those no one else names.
    fn drop_entry(&self, key: &Key) {
        let freed: Vec<Key> = {
            let mut g = self.lock();
            let Some(e) = g.entries.remove(key) else {
                return;
            };
            let mut freed = Vec::new();
            for b in e.blocks {
                if let Some(n) = g.refs.get_mut(&b) {
                    *n -= 1;
                    if *n == 0 {
                        g.refs.remove(&b);
                        g.block_bytes.remove(&b);
                        freed.push(b);
                    }
                }
            }
            freed
        };
        for b in freed {
            self.unlink(&self.block_path(&b));
        }
    }

    /// Holds the blocks on disk at the head of the first `nblocks` blocks of the sequence `keys`
    /// hashes, up to the first one missing.
    /// A held block counts as a reference: eviction keeps it on disk until the hold is dropped.
    /// A caller copies only the blocks from [`HeldBlocks::first`] on and puts its states while it
    /// keeps the hold.
    pub fn hold(self: &Arc<Self>, keys: &PrefixKeys, nblocks: usize) -> HeldBlocks {
        let mut g = self.lock();
        let hashes: Vec<Key> = (0..nblocks)
            .map_while(|b| keys.block_hash(b).filter(|h| g.block_bytes.contains_key(h)))
            .collect();
        for h in &hashes {
            *g.refs.entry(*h).or_default() += 1;
        }
        drop(g);
        HeldBlocks {
            store: self.clone(),
            hashes,
        }
    }

    /// Drops one reference from each of `hashes`, deleting the blocks no one names any more.
    fn release_blocks(&self, hashes: &[Key]) {
        let mut freed = Vec::new();
        {
            let mut g = self.lock();
            for h in hashes {
                if let Some(n) = g.refs.get_mut(h) {
                    *n -= 1;
                    if *n == 0 {
                        g.refs.remove(h);
                        g.block_bytes.remove(h);
                        freed.push(*h);
                    }
                }
            }
        }
        for h in freed {
            self.unlink(&self.block_path(&h));
        }
    }

    /// Store the state after the first `len` tokens of the sequence `keys` hashes: `manifest` is
    /// the caller's payload and the state also references the first `nblocks` blocks of the
    /// sequence, whose bytes `block(b)` supplies for those not on disk already. Does nothing when
    /// the state is stored already, or when its manifest alone exceeds the budget.
    pub fn put(
        &self,
        keys: &PrefixKeys,
        len: usize,
        manifest: &[u8],
        nblocks: usize,
        mut block: impl FnMut(usize) -> Vec<u8>,
    ) -> Result<()> {
        let Some((key, family)) = keys.at(len) else {
            return Err(anyhow!("state cache: length {len} is outside the sequence"));
        };
        let hashes: Vec<Key> = (0..nblocks)
            .map(|b| keys.block_hash(b))
            .collect::<Option<_>>()
            .filter(|_| nblocks * keys.block_tokens <= len)
            .ok_or_else(|| anyhow!("state cache: {nblocks} blocks are outside {len} tokens"))?;
        let started = std::time::Instant::now();
        let mut written = 0u64;
        let mut limit = self.limit(self.held_bytes());
        // A store in host memory has the sleeping models' images give way before it refuses.
        if let (Some(_), Some(l)) = (&self.memory, limit) {
            if manifest.len() as u64 > l {
                crate::inference::place::vram_manager::give_way_host_ram(manifest.len() as u64 - l);
                limit = self.limit(self.held_bytes());
            }
        }
        if let Some(limit) = limit {
            if manifest.len() as u64 > limit {
                self.relieve();
                tracing::info!(
                    "state cache: a {} MiB manifest exceeds the {} MiB budget; not stored",
                    manifest.len() >> 20,
                    limit >> 20
                );
                return Ok(());
            }
        }
        // Count the references first, so the blocks cannot be evicted between their write and the
        // manifest that names them.
        {
            let mut g = self.lock();
            if let Some(e) = g.entries.get_mut(&key) {
                e.last_used = now_nanos();
                drop(g);
                self.save_index();
                return Ok(());
            }
            for h in &hashes {
                *g.refs.entry(*h).or_default() += 1;
            }
        }
        let release = |this: &Self| this.release_blocks(&hashes);
        for (b, h) in hashes.iter().enumerate() {
            if self.lock().block_bytes.contains_key(h) {
                continue;
            }
            let bytes = block(b);
            if bytes.is_empty() {
                release(self);
                return Err(anyhow!("state cache: block {b} is not available"));
            }
            let sealed = container::seal(STATE_BLOCK, FILE_VERSION, &bytes, self.memory.is_none());
            let stored = match self.write_file(&self.block_path(h), &sealed) {
                Ok(n) => n,
                Err(e) => {
                    release(self);
                    return Err(e);
                }
            };
            written += stored;
            self.lock().block_bytes.insert(*h, stored);
        }
        let mut body = Vec::with_capacity(4 + hashes.len() * 16 + manifest.len());
        body.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
        for h in &hashes {
            body.extend_from_slice(h);
        }
        body.extend_from_slice(manifest);
        // Not compressed: a store that reopens reads the block names from the start of the file.
        let file = container::seal(STATE_MANIFEST, FILE_VERSION, &body, false);
        let mut entry = Entry {
            key,
            len,
            family,
            bytes: file.len() as u64,
            last_used: now_nanos(),
            hits: self.uses_continued(&hashes, len),
            blocks: hashes.clone(),
        };
        match self.write_file(&self.path_of(&entry), &file) {
            Ok(n) => entry.bytes = n,
            Err(e) => {
                release(self);
                return Err(e);
            }
        }
        written += entry.bytes;
        let whole = file.len() as u64 + {
            let g = self.lock();
            hashes
                .iter()
                .map(|h| g.block_bytes.get(h).copied().unwrap_or(0))
                .sum::<u64>()
        };
        self.lock().entries.insert(key, entry);
        self.tuning.stored(whole, manifest.len() as u64);
        self.tuning
            .write_rate(written, started.elapsed().as_secs_f64());
        self.evict(&key);
        self.save_index();
        Ok(())
    }

    /// The uses of the stored state that a state of `len` tokens over the blocks `hashes`
    /// continues: the most uses of a shorter state whose last block is one of `hashes`.
    /// A block's hash chains every token before it, so a shared block is a shared prefix.
    /// The state a turn came back to passes its uses to the state of the turn that went on.
    fn uses_continued(&self, hashes: &[Key], len: usize) -> u64 {
        self.lock()
            .entries
            .values()
            .filter(|e| e.hits > 0 && e.len < len)
            .filter(|e| {
                e.blocks
                    .last()
                    .is_some_and(|last| hashes.get(e.blocks.len() - 1) == Some(last))
            })
            .map(|e| e.hits)
            .max()
            .unwrap_or(0)
    }

    /// `bytes` in a new file at `path`: written beside it, synced, renamed in.
    /// Write `bytes` to `path` and return the bytes the file takes.
    fn write_file(&self, path: &Path, bytes: &[u8]) -> Result<u64> {
        if let Some(files) = &self.memory {
            files
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(path.to_path_buf(), Arc::new(bytes.to_vec()));
            return Ok(bytes.len() as u64);
        }
        let tmp = self.dir.join(format!(
            "{TMP_PREFIX}{}-{}",
            std::process::id(),
            self.tmp_seq.fetch_add(1, Ordering::Relaxed)
        ));
        write_whole(&tmp, bytes).with_context(|| tmp.display().to_string())?;
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(anyhow!("{}: {e}", path.display()));
        }
        if let Some(parent) = path.parent() {
            if let Ok(d) = std::fs::File::open(parent) {
                let _ = d.sync_all();
            }
        }
        Ok(bytes.len() as u64)
    }

    /// Drop every state and return the bytes given back.
    /// The blocks a write holds stay until its hold is dropped.
    /// A store in host memory is registered with the host-memory registry through this, so any
    /// consumer short of memory can empty it.
    pub fn release_all(&self) -> u64 {
        let held = self.held_bytes();
        let entries: Vec<Entry> = self.lock().entries.values().cloned().collect();
        for e in entries {
            self.unlink(&self.path_of(&e));
            self.drop_entry(&e.key);
        }
        held.saturating_sub(self.held_bytes())
    }

    /// Give back what the store holds beyond its limit now. A store in host memory calls this
    /// before a request takes the memory it needs, since its limit follows what the machine has
    /// free and falls when other work takes it.
    pub fn relieve(&self) {
        self.evict(&Key::default());
    }

    /// Drop manifests, least recently used first and pinned ones last, until the manifests and the
    /// blocks they reference fit the budget. `keep` is never dropped.
    /// On disk, the conversation in progress is not dropped either.
    /// The bytes it holds once within the budget are the place a store on disk keeps.
    fn evict(&self, keep: &Key) {
        self.evict_to(keep, self.memory.is_none(), |total| self.limit(total));
        if self.memory.is_none() {
            self.taken.fetch_max(self.held_bytes(), Ordering::Relaxed);
        }
    }

    /// Drops states, least recently used first and pinned ones last, until `bytes` are given back
    /// or none is left. Returns the bytes given back.
    pub fn free(&self, bytes: u64) -> u64 {
        let before = self.held_bytes();
        self.evict_to(&Key::default(), false, |total| {
            Some(total.saturating_sub(bytes))
        });
        before.saturating_sub(self.held_bytes())
    }

    /// Drops states, least recently used first and pinned ones last, until what the store holds
    /// is at most `target` of it; `keep` is never dropped. `target` of `None` drops nothing.
    /// The states a turn came back to go after the others.
    /// With `spare_current`, the most recently used of those is not dropped: it is the
    /// conversation in progress.
    fn evict_to(&self, keep: &Key, spare_current: bool, target: impl FnOnce(u64) -> Option<u64>) {
        let mut victims = Vec::new();
        let limit;
        {
            let g = self.lock();
            let mut total: u64 = g.entries.values().map(|e| e.bytes).sum::<u64>()
                + g.block_bytes
                    .iter()
                    .filter(|(h, _)| g.refs.contains_key(*h))
                    .map(|(_, n)| *n)
                    .sum::<u64>();
            limit = match target(total) {
                Some(l) => l,
                None => return,
            };
            if total <= limit {
                return;
            }
            let mut pinned: HashMap<u64, Key> = HashMap::new();
            for e in g.entries.values().filter(|e| e.hits > 0) {
                let best = pinned.entry(e.family).or_insert(e.key);
                let cur = &g.entries[best];
                if (e.hits, e.len) > (cur.hits, cur.len) {
                    *best = e.key;
                }
            }
            let is_pinned = |e: &Entry| pinned.get(&e.family) == Some(&e.key);
            let current = g
                .entries
                .values()
                .filter(|e| spare_current && e.hits > 0)
                .max_by_key(|e| e.last_used)
                .map(|e| e.key);
            let mut order: Vec<&Entry> = g
                .entries
                .values()
                .filter(|e| &e.key != keep && Some(e.key) != current)
                .collect();
            order.sort_by_key(|e| (e.hits > 0, is_pinned(e), e.last_used));
            // A block is freed with its last reference: count what each victim really returns.
            let mut left: HashMap<Key, usize> = g.refs.clone();
            for e in order {
                if total <= limit {
                    break;
                }
                total -= e.bytes;
                for b in &e.blocks {
                    if let Some(n) = left.get_mut(b) {
                        *n -= 1;
                        if *n == 0 {
                            total -= g.block_bytes.get(b).copied().unwrap_or(0);
                        }
                    }
                }
                victims.push(e.clone());
            }
        }
        for v in victims {
            tracing::info!(
                "state cache: evicted a {}-token snapshot ({} KiB manifest)",
                v.len,
                v.bytes >> 10
            );
            self.unlink(&self.path_of(&v));
            self.drop_entry(&v.key);
        }
    }

    fn save_index(&self) {
        self.uses_dirty.store(false, Ordering::Relaxed);
        let uses: HashMap<Key, (u64, u64)> = self
            .lock()
            .entries
            .values()
            .map(|e| (e.key, (e.last_used, e.hits)))
            .collect();
        let _ = self.write_file(&self.dir.join(INDEX_FILE), &encode_index(&uses));
    }
    /// Snapshots held and the bytes they and their blocks take.
    pub fn stats(&self) -> (usize, u64) {
        let g = self.lock();
        let blocks: u64 = g
            .block_bytes
            .iter()
            .filter(|(h, _)| g.refs.contains_key(*h))
            .map(|(_, n)| *n)
            .sum();
        (
            g.entries.len(),
            g.entries.values().map(|e| e.bytes).sum::<u64>() + blocks,
        )
    }

    /// The token counts of the snapshots held, ascending.
    pub fn lengths(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.lock().entries.values().map(|e| e.len).collect();
        v.sort_unstable();
        v
    }

    /// Blocks on disk, for tests and status.
    pub fn block_count(&self) -> usize {
        self.lock().block_bytes.len()
    }
}

/// Whether `states`, being written, hold a state of the sequence `keys` hashes of `len` tokens,
/// or of `len` at most without `exact`.
fn writes_prefix(states: &[(Key, usize)], keys: &PrefixKeys, len: usize, exact: bool) -> bool {
    states.iter().any(|&(key, at)| {
        (at == len || (!exact && at < len)) && keys.at(at).is_some_and(|(k, _)| k == key)
    })
}

/// `bytes` in a new file at `path`, synced and handed back to the kernel, so a snapshot never
/// pushes the weights out of the page cache.
fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    super::kv_disk::release_written(&f);
    Ok(())
}

/// Bytes read from the head of each model file for its digest: in a GGUF, the metadata and the
/// tensor table.
pub const DIGEST_HEAD_BYTES: usize = 4 << 20;

/// The identity of a set of model files: each file's length, modification time and head, so a
/// file requantised or replaced gives another digest without its weights being read.
#[derive(Default)]
pub struct FilesDigest(Sha256);

impl FilesDigest {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one file, from its metadata and the first bytes it holds (at most
    /// `DIGEST_HEAD_BYTES` are used).
    pub fn file(&mut self, meta: &std::fs::Metadata, head: &[u8]) {
        self.0.update(meta.len().to_le_bytes());
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        self.0.update(mtime.to_le_bytes());
        self.0.update(&head[..head.len().min(DIGEST_HEAD_BYTES)]);
    }

    /// Add the file at `path`.
    pub fn path(&mut self, path: &Path) -> std::io::Result<()> {
        use std::io::Read;
        let mut head = Vec::new();
        std::fs::File::open(path)?
            .take(DIGEST_HEAD_BYTES as u64)
            .read_to_end(&mut head)?;
        self.file(&std::fs::metadata(path)?, &head);
        Ok(())
    }

    pub fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCOPE: [u8; 32] = [7; 32];

    /// An empty directory of the running test, named after the test: 2 tests that run at once
    /// never share one.
    fn dir() -> PathBuf {
        let test = std::thread::current()
            .name()
            .unwrap_or("main")
            .replace("::", "-");
        let d = crate::test_dir(&format!("loken-state-store-{test}"));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn seq(n: u32, salt: u32) -> Vec<u32> {
        (0..n).map(|i| i * 31 + salt).collect()
    }

    /// A put with `len / block` blocks of 10 bytes each.
    fn put(store: &StateStore, t: &[u32], len: usize, manifest: &[u8]) {
        let nb = len / store.block_tokens();
        store
            .put(&store.keys(&SCOPE, t), len, manifest, nb, |_| vec![1u8; 10])
            .unwrap();
    }

    #[test]
    fn the_longest_stored_prefix_of_a_prompt_is_found() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let base = seq(40, 1);
        put(&store, &base, 13, b"short");
        put(&store, &base, 37, b"long");
        // Storing a state that is stored already changes nothing.
        put(&store, &base, 37, b"long");
        assert_eq!(store.stats().0, 2);
        let mut other = base.clone();
        other[20] ^= 1;
        put(&store, &other, 40, b"diverged");

        let mut prompt = base.clone();
        prompt.extend(seq(10, 99));
        let keys = store.keys(&SCOPE, &prompt);
        let found = store.candidates(&keys, prompt.len());
        assert_eq!(
            found.iter().map(|e| e.len).collect::<Vec<_>>(),
            vec![37, 13]
        );
        assert_eq!(store.read(&found[0]).unwrap(), b"long");
        // A cap below the longest picks the next, and a prompt that diverges early the first only.
        assert_eq!(store.candidates(&keys, 36)[0].len, 13);
        let mut early = base.clone();
        early[5] ^= 1;
        assert!(store.candidates(&store.keys(&SCOPE, &early), 40).is_empty());
        // Another scope shares nothing.
        assert!(store
            .candidates(&store.keys(&[8; 32], &prompt), 50)
            .is_empty());
        // A restart finds the same entries.
        let again = StateStore::open(d.clone(), 0, 8).unwrap();
        assert_eq!(again.candidates(&again.keys(&SCOPE, &prompt), 50).len(), 2);
        let _ = std::fs::remove_dir_all(d);
    }

    /// A store in host memory finds, reads and forgets states as one in a directory does, and
    /// writes nothing.
    #[test]
    fn a_store_in_memory_keeps_its_states_without_a_file() {
        let store = StateStore::in_memory(1 << 20, 8);
        assert!(store.is_in_memory());
        let t = seq(64, 5);
        put(&store, &t, 24, b"m1");
        put(&store, &t, 61, b"m3");
        assert_eq!(store.stats().0, 2);
        assert_eq!(store.block_count(), 7);
        let keys = store.keys(&SCOPE, &t);
        let found = store.candidates(&keys, 64);
        assert_eq!(
            found.iter().map(|e| e.len).collect::<Vec<_>>(),
            vec![61, 24]
        );
        assert_eq!(store.read(&found[0]).unwrap(), b"m3");
        assert_eq!(
            store.read_block(&found[0].blocks[6]).unwrap(),
            vec![1u8; 10]
        );
        store.forget(&found[0]);
        assert_eq!(store.stats().0, 1);
        assert_eq!(store.block_count(), 3);
        assert!(!store.dir().exists(), "a store in memory has no directory");
    }

    /// A store in host memory admits a write while another waits.
    /// A store in a directory refuses one it cannot weigh against the disk.
    #[test]
    fn a_store_in_memory_admits_a_write_while_another_waits() {
        let store = StateStore::in_memory(1 << 20, 8);
        let first = store.admit(100, Some(1.0)).expect("an idle store admits");
        assert!(
            store.admit(100, None).is_some(),
            "the finished state was refused"
        );
        drop(first);
        let d = dir();
        let on_disk = StateStore::open(d.clone(), 0, 8).unwrap();
        let first = on_disk.admit(100, Some(1.0)).expect("an idle disk admits");
        assert!(on_disk.admit(100, None).is_none());
        drop(first);
        assert!(on_disk.admit(100, None).is_some());
        let _ = std::fs::remove_dir_all(d);
    }

    /// A consumer short of host memory empties a store in memory through the registry's hook.
    /// A store asked for room gives back its least recently used states first, and no more than
    /// the room asked for needs.
    #[test]
    fn a_store_asked_for_room_gives_back_its_oldest_states_first() {
        let store = StateStore::in_memory(1 << 30, 8);
        for (i, salt) in [1u32, 2, 3].into_iter().enumerate() {
            put(&store, &seq(16, salt), 16, &vec![i as u8; 1 << 10]);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (n, held) = store.stats();
        assert_eq!(n, 3);
        let freed = store.free(1);
        assert!(freed > 0 && freed < held, "{freed} of {held}");
        assert_eq!(store.stats().0, 2);
        let (oldest, newest) = (seq(16, 1), seq(16, 3));
        let gone = store.keys(&SCOPE, &oldest);
        assert!(
            store.candidates(&gone, 16).is_empty(),
            "the oldest went first"
        );
        let kept = store.keys(&SCOPE, &newest);
        assert_eq!(store.candidates(&kept, 16).len(), 1);
    }

    #[test]
    fn releasing_a_store_in_memory_gives_back_everything_it_held() {
        let store = StateStore::in_memory(1 << 20, 8);
        let t = seq(64, 5);
        put(&store, &t, 24, b"m1");
        put(&store, &t, 61, b"m3");
        let held = store.stats().1;
        assert!(held > 0);
        assert_eq!(store.release_all(), held);
        assert_eq!(store.stats(), (0, 0));
        assert_eq!(store.block_count(), 0);
    }

    /// A block of floats with few distinct values is written smaller than it is, and reads back
    /// as it was; a block that does not compress is written as it is.
    #[test]
    fn a_block_is_stored_compressed_when_that_saves_and_reads_back_whole() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let t = seq(16, 5);
        let keys = store.keys(&SCOPE, &t);
        let few: Vec<u8> = (0..8192u32)
            .flat_map(|i| ((i % 7) as f32 * 0.5).to_le_bytes())
            .collect();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let noise: Vec<u8> = (0..32768)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        store
            .put(&keys, 16, b"m", 2, |b| {
                if b == 0 {
                    few.clone()
                } else {
                    noise.clone()
                }
            })
            .unwrap();
        let e = store.candidates(&keys, 16).remove(0);
        assert_eq!(store.read_block(&e.blocks[0]).unwrap(), few);
        assert_eq!(store.read_block(&e.blocks[1]).unwrap(), noise);
        let size = |h| std::fs::metadata(store.block_path(h)).unwrap().len();
        assert!(size(&e.blocks[0]) < few.len() as u64 / 4);
        assert_eq!(
            size(&e.blocks[1]),
            (noise.len() + container::HEADER_LEN) as u64
        );
        assert!(store.stats().1 < (few.len() + noise.len()) as u64);
    }

    /// The index and the geometry are compact binary files that read back what they hold, and a
    /// use recorded by a read survives closing the store.
    #[test]
    fn the_index_and_the_geometry_are_binary_and_survive_a_reopen() {
        let uses: HashMap<Key, (u64, u64)> = [([7u8; 16], (5, 2)), ([9u8; 16], (8, 0))].into();
        assert_eq!(decode_index(encode_index(&uses)), Some(uses));
        assert_eq!(decode_index(b"{\"uses\":{}}".to_vec()), None);
        let geo: HashMap<[u8; 32], usize> = [([3u8; 32], 64)].into();
        assert_eq!(decode_geometry(encode_geometry(&geo)), Some(geo));

        let d = dir();
        let t = seq(64, 5);
        {
            let store = StateStore::open(d.clone(), 0, 8).unwrap();
            put(&store, &t, 24, b"m1");
            let keys = store.keys(&SCOPE, &t);
            let e = store.candidates(&keys, 64).remove(0);
            store.read(&e).unwrap();
        }
        let store = StateStore::open(d, 0, 8).unwrap();
        let keys = store.keys(&SCOPE, &t);
        assert_eq!(store.candidates(&keys, 64).remove(0).hits, 1);
        assert!(store.dir().join(INDEX_FILE).exists());
    }

    #[test]
    #[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
    fn snapshots_of_one_conversation_store_their_shared_blocks_once() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let t = seq(64, 5);
        put(&store, &t, 24, b"m1");
        assert_eq!(store.block_count(), 3);
        put(&store, &t, 40, b"m2");
        put(&store, &t, 61, b"m3");
        // Three manifests, blocks 0..7 written once each: 7 blocks, not 3 + 5 + 7.
        assert_eq!(store.block_count(), 7);
        let keys = store.keys(&SCOPE, &t);
        let e = store.candidates(&keys, 64).remove(0);
        assert_eq!(e.len, 61);
        assert_eq!(e.blocks.len(), 7);
        assert_eq!(store.read_block(&e.blocks[6]).unwrap(), vec![1u8; 10]);
        // Forgetting the longest frees only the blocks no other manifest names.
        store.forget(&e);
        assert_eq!(store.block_count(), 5);
        let again = StateStore::open(d.clone(), 0, 8).unwrap();
        assert_eq!(again.stats().0, 2);
        assert_eq!(again.block_count(), 5);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_least_recently_used_goes_first_and_the_pinned_prefix_last() {
        let d = dir();
        // Each snapshot is a 10-byte manifest plus the 24 bytes of file header and count; none has
        // blocks.
        let store = StateStore::open(d.clone(), 3 * 34, 8).unwrap();
        let a = seq(7, 1);
        let b = seq(7, 5000);
        let c = seq(7, 9000);
        let blob = [0u8; 10];
        let (ka, kb, kc) = (
            store.keys(&SCOPE, &a),
            store.keys(&SCOPE, &b),
            store.keys(&SCOPE, &c),
        );
        put(&store, &a, 7, &blob);
        put(&store, &b, 7, &blob);
        put(&store, &c, 7, &blob);
        // `a` is the oldest but was restored: pinned. The next write drops `b`, not `a`.
        let ea = store.candidates(&ka, 7).remove(0);
        store.read(&ea).unwrap();
        let e = seq(7, 13000);
        put(&store, &e, 7, &blob);
        assert_eq!(store.stats().0, 3);
        assert!(
            !store.candidates(&ka, 7).is_empty(),
            "the pinned entry stays"
        );
        assert!(
            store.candidates(&kb, 7).is_empty(),
            "the oldest unpinned goes"
        );
        assert!(!store.candidates(&kc, 7).is_empty());
        // A manifest larger than the whole budget is not stored.
        let big = seq(7, 20000);
        put(&store, &big, 7, &[0u8; 120]);
        assert!(store.candidates(&store.keys(&SCOPE, &big), 7).is_empty());
        let _ = std::fs::remove_dir_all(d);
    }

    /// A write that copied only the blocks missing still finds the others when another write
    /// evicts the states that named them before its first put.
    /// The store is back within its budget once the write lets go of them.
    #[test]
    fn a_write_keeps_the_blocks_it_did_not_copy_until_its_last_put() {
        // Blocks are 30 bytes with their header, manifests 24 + 16 per block + payload.
        let budget = 400;
        let store = Arc::new(StateStore::in_memory(budget, 8));
        let t = seq(64, 5);
        put(&store, &t, 24, b"aa");
        let keys = store.keys(&SCOPE, &t);
        let held = store.hold(&keys, 8);
        assert_eq!(held.first(), 3);
        // Another conversation's 394-byte state evicts the only state naming blocks 0..3.
        let other = seq(64, 9000);
        put(&store, &other, 64, b"zz");
        assert!(store.candidates(&keys, 64).is_empty());
        let copied = |b: usize| {
            if b < held.first() {
                Vec::new()
            } else {
                vec![2u8; 10]
            }
        };
        for len in [40, 64] {
            store
                .put(&keys, len, b"bb", len / 8, copied)
                .unwrap_or_else(|e| panic!("the state at {len} was not stored: {e}"));
        }
        drop(held);
        assert_eq!(store.candidates(&keys, 64)[0].len, 64);
        assert_eq!(
            store
                .read_block(&store.candidates(&keys, 64)[0].blocks[0])
                .unwrap(),
            vec![1u8; 10]
        );
        assert!(store.stats().1 <= budget, "{} bytes held", store.stats().1);
        assert_eq!(store.block_count(), 8);
    }

    /// Dropping a hold deletes the held blocks no state names any more.
    #[test]
    fn dropping_a_hold_deletes_the_blocks_no_state_names() {
        let store = Arc::new(StateStore::in_memory(1 << 20, 8));
        let t = seq(32, 5);
        put(&store, &t, 16, b"aa");
        let keys = store.keys(&SCOPE, &t);
        let held = store.hold(&keys, 4);
        assert_eq!(held.first(), 2);
        let e = store.candidates(&keys, 32).remove(0);
        store.forget(&e);
        assert_eq!(store.block_count(), 2, "held blocks stay");
        drop(held);
        assert_eq!(store.stats(), (0, 0));
        assert_eq!(store.block_count(), 0);
    }

    #[test]
    fn eviction_counts_a_block_with_its_last_reference() {
        let d = dir();
        // Blocks are 30 bytes with their header, manifests 24 + 16 per block + payload. Budget for
        // two of the three.
        let store = StateStore::open(d.clone(), 300, 8).unwrap();
        let t = seq(48, 3);
        put(&store, &t, 16, b"aa"); // 2 blocks: 60 + 24 + 32 + 2 = 118 bytes
        put(&store, &t, 24, b"bb"); // + 1 block + 74 -> 222
        assert_eq!(store.stats().0, 2);
        put(&store, &t, 32, b"cc"); // + 1 block + 90 -> 342, over 300: the oldest goes, leaving 284
        assert_eq!(store.stats().0, 2);
        assert!(store.stats().1 <= 300);
        assert!(store.candidates(&store.keys(&SCOPE, &t), 16).is_empty());
        assert_eq!(store.candidates(&store.keys(&SCOPE, &t), 48)[0].len, 32);
        // Blocks 0..4 are all still named by the survivors.
        assert_eq!(store.block_count(), 4);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_half_written_block_or_manifest_is_never_referenced() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let t = seq(32, 9);
        put(&store, &t, 16, b"ok");
        drop(store);
        // An interrupted write leaves a temp file, a block no manifest names, and a manifest that
        // names a block that is gone.
        std::fs::write(d.join(format!("{TMP_PREFIX}9-9")), b"half").unwrap();
        let orphan = d
            .join(BLOCK_DIR)
            .join(format!("{}.{BLOCK_SUFFIX}", hex(&[9u8; 16])));
        std::fs::write(&orphan, b"orphan").unwrap();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        assert!(!orphan.exists());
        assert!(!d.join(format!("{TMP_PREFIX}9-9")).exists());
        let keys = store.keys(&SCOPE, &t);
        let e = store.candidates(&keys, 32).remove(0);
        std::fs::remove_file(store.block_path(&e.blocks[1])).unwrap();
        drop(store);
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        assert_eq!(
            store.stats().0,
            0,
            "a manifest with a missing block is dropped"
        );
        assert_eq!(store.block_count(), 0);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_damaged_directory_opens_and_is_tidied() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let t = seq(16, 3);
        put(&store, &t, 16, b"state");
        drop(store);
        std::fs::write(d.join(INDEX_FILE), b"{ not json").unwrap();
        std::fs::write(d.join("stray.txt"), b"x").unwrap();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        assert_eq!(store.stats().0, 1);
        assert!(!d.join("stray.txt").exists());
        // A file that vanished is dropped on the read that finds it gone.
        let keys = store.keys(&SCOPE, &t);
        let e = store.candidates(&keys, 16).remove(0);
        std::fs::remove_file(store.path_of(&e)).unwrap();
        assert!(store.read(&e).is_err());
        assert!(store.candidates(&keys, 16).is_empty());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_model_file_that_changes_gives_another_digest() {
        let d = dir();
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("model.gguf");
        std::fs::write(&f, b"header-one and the weights").unwrap();
        let digest = |p: &Path| {
            let mut h = FilesDigest::new();
            h.path(p).unwrap();
            h.finish()
        };
        let a = digest(&f);
        assert_eq!(a, digest(&f));
        std::fs::write(&f, b"header-two and the weights").unwrap();
        assert_ne!(a, digest(&f));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn names_and_the_index_hold_hashes_and_numbers_only() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let t = seq(20, 123_456);
        put(&store, &t, 20, b"state");
        let mut text = String::new();
        for item in std::fs::read_dir(&d).unwrap() {
            let p = item.unwrap().path();
            text.push_str(&p.file_name().unwrap().to_string_lossy());
            if p.file_name().is_some_and(|n| n == INDEX_FILE) {
                text.push_str(&String::from_utf8_lossy(&std::fs::read(&p).unwrap()));
            }
        }
        for tok in &t {
            assert!(!text.contains(&tok.to_string()), "token {tok} appears");
        }
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_scopes_block_size_is_settled_once_and_survives_a_restart() {
        let d = dir();
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let store = StateStore::open(d.clone(), 0, 0).unwrap();
        assert_eq!(store.settle(&a, |_| 32), 32);
        assert_eq!(store.settle(&a, |_| 99), 32, "settled: not derived again");
        assert_eq!(
            store.settle(&b, |_| 99),
            99,
            "another scope derives its own"
        );
        drop(store);
        let again = StateStore::open(d.clone(), 0, 0).unwrap();
        assert_eq!(again.block_tokens_of(&a), 32);
        assert_eq!(again.block_tokens_of(&b), 99);
        // An operator's block size wins for every scope.
        let fixed = StateStore::open(dir(), 0, 16).unwrap();
        assert_eq!(fixed.settle(&a, |_| 99), 16);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_write_is_admitted_on_an_empty_queue_and_refused_behind_a_slow_one() {
        let d = dir();
        let store = StateStore::open(d.clone(), 0, 8).unwrap();
        let first = store.admit(1 << 20, None).expect("an empty queue admits");
        assert!(
            store.admit(1 << 20, None).is_none(),
            "unmeasured: no queueing"
        );
        drop(first);
        assert!(
            store.admit(1 << 20, None).is_some(),
            "released bytes leave the queue"
        );
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_budget_follows_the_free_space_unless_the_operator_set_one() {
        let d = dir();
        let derived = StateStore::open(d.clone(), 0, 8).unwrap();
        let free = crate::inference::cache::state_tune::free_space(&d).unwrap();
        let room = derived.room();
        assert!(room > free / 2, "room {room} of {free} free");
        let set = StateStore::open(dir(), 1 << 20, 8).unwrap();
        assert_eq!(set.room(), 1 << 20);
        let _ = std::fs::remove_dir_all(d);
    }

    /// A conversation whose next turn came back: its state at 24, then the state at 56 that
    /// continues it, beside a one-off state written after them.
    fn conversation_and_one_off(store: &StateStore) -> (Vec<u32>, Vec<u32>) {
        let t = seq(64, 5);
        let keys = store.keys(&SCOPE, &t);
        put(store, &t, 24, &[0u8; 100]);
        assert!(store.note_use(&keys, 24));
        put(store, &t, 56, &[0u8; 100]);
        let one_off = seq(16, 9000);
        put(store, &one_off, 16, &[0u8; 100]);
        (t, one_off)
    }

    /// The bytes of the stored state of the first `len` tokens of `t`.
    fn entry_bytes(store: &StateStore, t: &[u32], len: usize) -> u64 {
        let keys = store.keys(&SCOPE, t);
        let e = store.candidates(&keys, len).remove(0);
        assert_eq!(e.len, len);
        store.entry_bytes(&e)
    }

    /// A state that continues one a turn came back to takes its uses, and a one-off state
    /// written after both goes first when the store needs room.
    #[test]
    fn a_one_off_state_gives_way_before_a_conversation_that_went_on() {
        let store = StateStore::open(dir(), 0, 8).unwrap();
        let (t, one_off) = conversation_and_one_off(&store);
        let keys = store.keys(&SCOPE, &t);
        assert_eq!(
            store.candidates(&keys, 56)[0].hits,
            1,
            "the turn's uses carry on"
        );
        let one_off_bytes = entry_bytes(&store, &one_off, 16);
        assert_eq!(store.free(1), one_off_bytes);
        assert!(store.holds(&keys, 24) && store.holds(&keys, 56));
        assert!(!store.holds(&store.keys(&SCOPE, &one_off), 16));
        let _ = std::fs::remove_dir_all(store.dir());
    }

    /// Other files that fill the filesystem leave the store the place it took: nothing is given
    /// back to them.
    /// A write then makes its room from the states least worth keeping, never from the
    /// conversation in progress, and is refused when only that conversation holds the room.
    #[test]
    fn a_disk_filled_by_other_files_leaves_the_conversation_its_place() {
        let store = StateStore::open(dir(), 0, 8).unwrap();
        let (t, one_off) = conversation_and_one_off(&store);
        let keys = store.keys(&SCOPE, &t);
        let held = store.stats().1;
        store.set_reach_for_test(Some(held));
        assert_eq!(store.room(), held, "the store keeps the place it took");
        store.relieve();
        assert_eq!(
            store.stats().1,
            held,
            "nothing is given back to the other files"
        );

        // The one-off state goes first, then the state the conversation went past.
        let one_off_bytes = entry_bytes(&store, &one_off, 16);
        assert!(store.make_room(one_off_bytes));
        assert!(!store.holds(&store.keys(&SCOPE, &one_off), 16));
        assert!(store.holds(&keys, 24) && store.holds(&keys, 56));
        let rest = held - store.stats().1;
        assert!(store.make_room(rest + 1));
        assert!(
            !store.holds(&keys, 24),
            "the state the conversation went past goes"
        );
        assert!(store.holds(&keys, 56));

        // The conversation in progress keeps its place: a write that needs it is refused.
        assert!(!store.make_room(held));
        assert!(store.holds(&keys, 56), "the conversation in progress stays");
        let _ = std::fs::remove_dir_all(store.dir());
    }
}
