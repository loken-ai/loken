//! A disk cache of a recurrent hybrid's decode state, found by the longest prefix of a prompt
//! it covers.
//!
//! A hybrid carries two kinds of state: the recurrent mixers' (a convolution window, a state
//! matrix) and the attention layers' KV. The recurrent part cannot be cut back to a shorter
//! prefix, so a state is stored at the positions a prefill passes, and a prompt restores the
//! longest stored state it extends and prefills the rest.
//!
//! One stored state is a manifest and blocks, both held by [`StateStore`].
//! - The manifest is everything that belongs to one exact position: every recurrent mixer's
//!   state, every windowed layer's resident rows, and the rows of each global layer past the last
//!   whole block.
//! - A block holds the rows of one block of tokens for every global layer, in the cache's own
//!   element type (rows that an f16 holds exactly are stored as f16, the others as f32, so a
//!   restore returns every value bit for bit). It is named by the chain hash of the tokens up to
//!   its end, so states of one conversation, and of conversations sharing a prefix, store it once.
//!
//! - A latent attention layer keeps its token count and its window of key rows in the
//!   manifest.
//! - A latent attention layer that caches 1 latent row per token keeps the rows and indexer
//!   keys of a block's tokens in the block, and the rest in the manifest.
//!   A layer that reads another's latent rows keeps none of them.
//!   A restore gives it the rows of the layer it reads.
//! - A compressed band layer keeps its compressed rows and index keys of a block's groups in
//!   the block, and the rest of its state in the manifest.
//!   A block is then a whole number of groups at every compression ratio.
//! - Latent attention rows are written as the codes of the fp8 or fp4 grid they lie on, and
//!   as f32 when a value is off it, so a restore returns every value bit for bit.
//!
//! - A model with a draft head also keeps the head's state in the manifest: its layer's rows
//!   for the pairs it has read, its indexer, and the prompt row whose pair waits for the next
//!   token, so a restored head drafts as if it had read the prefix.
//! - A state holds no token ids.
//!   A restore gives the engram layers the ids of the prompt prefix the state is named by.
//!
//! The layer kinds are read from the layers the model really has: a state is refused when the
//! kinds, the row geometry or the placement it was written under are not the model's. Every file
//! carries a version, the identity it was written under and a checksum; a file that fails any of
//! them is refused and dropped.

use super::compressed_band::BandState;
use super::latent_mqa::LatentMqaState;
use super::mixer::{ConvState, Mixer, MixerState, SsmState};
use super::mla::MlaState;
use super::packed_rows::Grid;
use super::*;
use crate::inference::cache::state_disk::{Entry, PrefixKeys, StateStore};
use crate::inference::cache::state_tune;
use anyhow::{anyhow, bail, Result as AnyResult};
use sha2::{Digest, Sha256};

const MANIFEST_MAGIC: &[u8; 8] = b"LKHYBM01";
const BLOCK_MAGIC: &[u8; 8] = b"LKHYBB01";
const HANDOVER_MAGIC: &[u8; 8] = b"LKHYBH01";
/// Bumped when the layout of a manifest or a block changes.
pub const FORMAT_VERSION: u32 = 2;
const SUM_BYTES: usize = 16;

/// The tag of a latent window layer in a manifest.
const LATENT_TAG: u8 = 4;

/// The tag of a compressed band layer in a manifest.
const BAND_TAG: u8 = 5;

/// The tag of a latent row cache layer in a manifest.
const LATENT_CACHE_TAG: u8 = 6;

/// What a layer contributes to a stored state, fixed by the layer and not by the position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateKind {
    /// No state: a block that mixes nothing.
    Nothing,
    /// Attention over every position: its rows are in the blocks.
    Global,
    /// Attention over a sliding window: the resident rows are in the manifest.
    Window,
    /// A recurrent mixer: its state is in the manifest.
    Mixer,
    /// Latent attention over a window: its token count and its key rows are in the manifest.
    Latent {
        /// Values of a key row.
        row: usize,
    },
    /// Compressed band attention.
    ///
    /// The compressed rows and index keys of a block's groups are in the block.
    /// The token count, the window, the rows past the last whole block and the filling group
    /// are in the manifest.
    Band {
        /// Values of a key row.
        row: usize,
        /// Tokens pooled into 1 compressed row.
        ratio: usize,
        /// Values of a compressed row, `0` on a layer that builds none.
        compressed: usize,
        /// Values of an index key, `0` on a layer that keeps none.
        index: usize,
    },
    /// Latent attention that caches 1 latent row per token.
    ///
    /// The rows and indexer keys of a block's tokens are in the block.
    /// The token count and the rows past the last whole block are in the manifest.
    LatentCache {
        /// Values of a latent row and its position key, `0` on a layer that reads another's.
        row: usize,
        /// Values of an indexer key, `0` on a layer that runs no indexer.
        index: usize,
        /// The layer whose latent rows this layer attends over: itself when it projects its
        /// own.
        source: usize,
    },
}

impl StateKind {
    fn tag(self) -> u8 {
        match self {
            StateKind::Nothing => 0,
            StateKind::Global => 1,
            StateKind::Window => 2,
            StateKind::Mixer => 3,
            StateKind::Latent { .. } => LATENT_TAG,
            StateKind::Band { .. } => BAND_TAG,
            StateKind::LatentCache { .. } => LATENT_CACHE_TAG,
        }
    }

    /// The widths a latent attention layer's state is checked against, `None` for another kind.
    fn shape(self) -> Option<[usize; 4]> {
        match self {
            StateKind::Latent { row } => Some([row, 0, 0, 0]),
            StateKind::Band {
                row,
                ratio,
                compressed,
                index,
            } => Some([row, ratio, compressed, index]),
            StateKind::LatentCache { row, index, source } => Some([row, index, source, 0]),
            _ => None,
        }
    }

    /// The kind has rows in the blocks.
    fn in_blocks(self) -> bool {
        match self {
            StateKind::Global | StateKind::Band { .. } => true,
            StateKind::LatentCache { row, index, .. } => row + index > 0,
            _ => false,
        }
    }

    /// The layer whose latent rows a layer of this kind reads, when it keeps none of its own.
    fn rows_source(self) -> Option<usize> {
        match self {
            StateKind::LatentCache { row: 0, source, .. } => Some(source),
            _ => None,
        }
    }

    /// The tokens 1 compressed row pools, for a band layer that builds compressed rows.
    fn compression_ratio(self) -> Option<usize> {
        match self {
            StateKind::Band {
                ratio, compressed, ..
            } if compressed > 0 => Some(ratio),
            _ => None,
        }
    }
}

/// The greatest common divisor of `a` and `b`.
fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Rows of a layer's KV, token-major `[n, n_kv, head_dim]`.
#[derive(Clone)]
pub(crate) struct Rows {
    dtype: u8,
    n_kv: usize,
    head_dim: usize,
    n: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// A recurrent state tensor copied to the host.
#[derive(Clone)]
struct Tens {
    dims: Vec<usize>,
    dtype: u8,
    /// Held on a card (a tensor) rather than on the host (a flat vector).
    card: bool,
    data: Vec<f32>,
}

#[derive(Clone)]
enum MixerHost {
    Conv(Option<Tens>),
    Ssm(Option<(Tens, Tens)>),
    Delta(Option<(Tens, Tens)>),
}

/// What a latent attention layer keeps at a position.
#[derive(Clone)]
struct WindowHeld {
    /// Tokens seen.
    len: usize,
    /// The window's key rows, oldest first.
    window: Vec<f32>,
}

/// What a compressed band layer keeps at a position, but the rows of the whole blocks.
#[derive(Clone)]
struct BandHeld {
    window: WindowHeld,
    /// Compressed rows built, those of the blocks included.
    groups: usize,
    /// The compressed rows past the last whole block.
    compressed: Vec<f32>,
    /// The index keys past the last whole block.
    index: Vec<f32>,
    /// The input rows of the group still filling.
    filling: Vec<f32>,
}

/// What a latent row cache layer keeps at a position, but the rows of the whole blocks.
#[derive(Clone)]
struct LatentCacheHeld {
    /// Tokens held.
    len: usize,
    /// The latent rows past the last whole block; empty on a layer that reads another's.
    rows: Vec<f32>,
    /// The indexer keys past the last whole block; empty on a layer without an indexer.
    index: Vec<f32>,
    /// The layer whose rows a layer that keeps none of its own reads.
    source: Option<usize>,
    /// Whether the layer has rows or indexer keys in the blocks.
    blocked: bool,
}

#[derive(Clone)]
enum Held {
    Nothing,
    Global(Rows),
    Window(Rows),
    Mixer(MixerHost),
    Latent(WindowHeld),
    Band(BandHeld),
    LatentCache(LatentCacheHeld),
}

/// A model's state after `pos` tokens, copied to the host: all of it but the blocks.
#[derive(Clone)]
pub(crate) struct Point {
    pub pos: usize,
    layers: Vec<Held>,
    /// Each wide layer's state beyond its KV rows and mixer, one entry per layer; empty for a
    /// model without a gated wide residual.
    extras: Vec<Option<WideExtras>>,
    draft: Option<DraftHeld>,
}

/// A wide layer's state beyond its KV rows and mixer: its indexer cache, and its n-gram block's
/// carried rows and token history.
#[derive(Clone)]
pub(crate) struct WideExtras {
    /// The indexer cache: the raw rows, the pooled keys, their lanes and the tokens held.
    index: Option<(Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
    /// The n-gram block's carried rows, the last tokens seen and how many were.
    ple: Option<(Option<Tens>, Vec<u32>, usize)>,
}

#[derive(Clone)]
pub(crate) struct DraftHeld {
    committed: usize,
    /// The head layer's rows for positions `0..committed`.
    rows: Rows,
    /// The head layer's indexer with `committed` pairs read: the raw rows, the pooled keys,
    /// their lanes and the tokens held.
    indexer: Option<(Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
    /// The last prompt row, `[1, 1, streams * dim]`.
    carried: Option<Tens>,
}

impl Rows {
    /// The K and V rows, host f32.
    pub(super) fn into_kv(self) -> (Vec<f32>, Vec<f32>) {
        (self.k, self.v)
    }

    pub(super) fn host_bytes(&self) -> u64 {
        ((self.k.len() + self.v.len()) * 4) as u64
    }

    /// The K and V rows, host f32, left in place.
    pub(super) fn kv(&self) -> (&[f32], &[f32]) {
        (&self.k, &self.v)
    }

    /// The rows a host F16 cache `c` of `l` holds.
    pub(super) fn of_host_cache(
        l: &GenericTransformerLayer,
        c: &crate::inference::cache::cpu_f16_kv::CpuF16Kv,
    ) -> Rows {
        let (k, v) = c.host_rows(0, c.len());
        Rows {
            dtype: 0,
            n_kv: l.n_kv_head,
            head_dim: l.head_dim,
            n: c.len(),
            k,
            v,
        }
    }

    /// The rows, at most `len`, a copy `s` of the cache of `l` holds on a card, read to the
    /// host.
    /// `None` when `s` holds no rows on a card.
    pub(super) fn of_card_copy(
        l: &GenericTransformerLayer,
        s: &super::LayerKvSnapshot,
        len: usize,
    ) -> Result<Option<Rows>> {
        let dtype = match (&s.spec, &s.quant) {
            (Some(spec), _) => dtype_code(spec.dtype())?,
            (None, Some(_)) => dtype_code(DType::F32)?,
            (None, None) => return Ok(None),
        };
        let n = match s.kv_len() {
            Some(n) if n > 0 => n.min(len),
            _ => return Ok(None),
        };
        let Some((k, v)) = s.host_rows(0, n)? else {
            return Ok(None);
        };
        Ok(Some(Rows {
            dtype,
            n_kv: l.n_kv_head,
            head_dim: l.head_dim,
            n,
            k,
            v,
        }))
    }

    /// The rows made a copy of the cache of `l` again, in the form its own snapshots take.
    pub(super) fn card_copy(&self, l: &GenericTransformerLayer) -> Result<super::LayerKvSnapshot> {
        rows_snapshot(l, &self.k, &self.v, self.dtype)
    }
}

impl Tens {
    fn host_bytes(&self) -> u64 {
        (self.data.len() * 4) as u64
    }
}

impl Point {
    /// The bytes the point's rows and tensors take in host memory.
    fn host_bytes(&self) -> u64 {
        let pair = |p: &Option<(Tens, Tens)>| {
            p.as_ref()
                .map_or(0, |(a, b)| a.host_bytes() + b.host_bytes())
        };
        let window = |w: &WindowHeld| (w.window.len() * 4) as u64;
        let layers: u64 = self
            .layers
            .iter()
            .map(|h| match h {
                Held::Nothing => 0,
                Held::Global(r) | Held::Window(r) => r.host_bytes(),
                Held::Mixer(MixerHost::Conv(t)) => t.as_ref().map_or(0, Tens::host_bytes),
                Held::Mixer(MixerHost::Ssm(p) | MixerHost::Delta(p)) => pair(p),
                Held::Latent(w) => window(w),
                Held::Band(b) => {
                    window(&b.window)
                        + ((b.compressed.len() + b.index.len() + b.filling.len()) * 4) as u64
                }
                Held::LatentCache(c) => ((c.rows.len() + c.index.len()) * 4) as u64,
            })
            .sum();
        let draft = self.draft.as_ref().map_or(0, |d| {
            d.rows.host_bytes()
                + d.indexer
                    .as_ref()
                    .map_or(0, |(a, b, c, _)| ((a.len() + b.len() + c.len()) * 4) as u64)
                + d.carried.as_ref().map_or(0, Tens::host_bytes)
        });
        let extras: u64 = self
            .extras
            .iter()
            .map(|ex| {
                ex.as_ref().map_or(0, |e| {
                    e.index
                        .as_ref()
                        .map_or(0, |(a, b, c, _)| ((a.len() + b.len() + c.len()) * 4) as u64)
                        + e.ple.as_ref().map_or(0, |(conv, prev, _)| {
                            conv.as_ref().map_or(0, Tens::host_bytes) + (prev.len() * 4) as u64
                        })
                })
            })
            .sum();
        layers + draft + extras
    }
}

/// Whether a write of `point` to a store in host memory fits the host's room now.
fn fits_in_memory(point_bytes: u64, room: u64) -> bool {
    memory_for_write(point_bytes) <= room
}

/// The host memory a write of a point of `point_bytes` to a store in host memory takes: the
/// encoded manifest, its sealed form and the store's copy beside the point.
fn memory_for_write(point_bytes: u64) -> u64 {
    point_bytes.saturating_mul(3)
}

/// The host memory a copy of `blocks` blocks whose rows take `block_bytes` as f32 takes: the rows
/// read and 1 block encoded at a time.
fn memory_for_blocks(block_bytes: u64, blocks: usize) -> u64 {
    block_bytes.saturating_add(block_bytes.div_ceil(blocks.max(1) as u64))
}

fn dtype_code(d: DType) -> Result<u8> {
    match d {
        DType::F16 => Ok(0),
        DType::F32 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(crate::tensor::Error::msg(format!(
            "state cache: no code for a {other:?} state"
        ))),
    }
}

fn dtype_of(code: u8) -> AnyResult<DType> {
    match code {
        0 => Ok(DType::F16),
        1 => Ok(DType::F32),
        2 => Ok(DType::BF16),
        c => bail!("state cache: unknown element type {c}"),
    }
}

impl Tens {
    fn of(t: &Tensor) -> Result<Self> {
        Ok(Self {
            dims: t.dims().to_vec(),
            dtype: dtype_code(t.dtype())?,
            card: true,
            // MEMORY: bounded by 1 layer's recurrent state or 1 row of logits.
            data: t
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        })
    }

    fn host(data: &[f32]) -> Self {
        Self {
            dims: vec![data.len()],
            dtype: 1,
            card: false,
            data: data.to_vec(),
        }
    }

    fn tensor(&self, device: &Device) -> Result<Tensor> {
        let dt = dtype_of(self.dtype).map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        Tensor::from_vec(self.data.clone(), self.dims.as_slice(), &Device::Cpu)?
            .to_dtype(dt)?
            .to_device(device)
    }
}

impl MixerHost {
    fn of(state: &MixerState) -> Result<Self> {
        let conv = |c: &ConvState| -> Result<Tens> {
            match c {
                ConvState::Card(t) => Tens::of(t),
                ConvState::Host(v) => Ok(Tens::host(v)),
            }
        };
        let ssm = |s: &SsmState| -> Result<(Tens, Tens)> {
            match s {
                SsmState::Card { conv, h } => Ok((Tens::of(conv)?, Tens::of(h)?)),
                SsmState::Host { conv, h } => Ok((Tens::host(conv), Tens::host(h))),
            }
        };
        Ok(match state {
            MixerState::ShortConv(s) => MixerHost::Conv(s.as_ref().map(conv).transpose()?),
            MixerState::Ssm(s) => MixerHost::Ssm(s.as_ref().map(ssm).transpose()?),
            MixerState::DeltaNet(s) => MixerHost::Delta(s.as_ref().map(ssm).transpose()?),
            MixerState::Wide(_) => {
                return Err(crate::tensor::Error::msg(
                    "a wide-residual layer's state has no stored form",
                ))
            }
            MixerState::Mla(_) | MixerState::LatentMqa(_) | MixerState::CompressedBand(_) => {
                return Err(crate::tensor::Error::msg(
                    "a latent attention layer's cache has no stored form",
                ))
            }
            MixerState::Mamba3(_) | MixerState::DiffAttention(_) | MixerState::Dragon(_) => {
                return Err(crate::tensor::Error::msg(
                    "a Mamba-3, differential attention or Dragon layer's state has no stored form",
                ))
            }
        })
    }

    fn state(&self, device: &Device) -> Result<MixerState> {
        let conv = |t: &Tens| -> Result<ConvState> {
            Ok(if t.card {
                ConvState::Card(t.tensor(device)?)
            } else {
                ConvState::Host(t.data.clone())
            })
        };
        let ssm = |(c, h): &(Tens, Tens)| -> Result<SsmState> {
            Ok(if c.card {
                SsmState::Card {
                    conv: c.tensor(device)?,
                    h: h.tensor(device)?,
                }
            } else {
                SsmState::Host {
                    conv: c.data.clone(),
                    h: h.data.clone(),
                }
            })
        };
        Ok(match self {
            MixerHost::Conv(s) => MixerState::ShortConv(s.as_ref().map(conv).transpose()?),
            MixerHost::Ssm(s) => MixerState::Ssm(s.as_ref().map(ssm).transpose()?),
            MixerHost::Delta(s) => MixerState::DeltaNet(s.as_ref().map(ssm).transpose()?),
        })
    }

    fn variant(&self) -> u8 {
        match self {
            MixerHost::Conv(_) => 0,
            MixerHost::Ssm(_) => 1,
            MixerHost::Delta(_) => 2,
        }
    }
}

// --- Wire format ---------------------------------------------------------------------------

fn checksum(bytes: &[u8]) -> [u8; SUM_BYTES] {
    Sha256::digest(bytes)[..SUM_BYTES].try_into().unwrap()
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    fn u32(&mut self, x: usize) {
        self.0.extend((x as u32).to_le_bytes());
    }
    fn u64(&mut self, x: usize) {
        self.0.extend((x as u64).to_le_bytes());
    }

    /// Values as f16 when each is exactly an f16, else as f32: a read returns the same bits.
    fn packed(&mut self, xs: &[f32]) {
        let half = |x: f32| half::f16::from_f32(x);
        if xs
            .iter()
            .all(|&x| half(x).to_f32().to_bits() == x.to_bits())
        {
            self.u8(1);
            for &x in xs {
                self.0.extend(half(x).to_bits().to_le_bytes());
            }
        } else {
            self.u8(0);
            self.raw(xs);
        }
    }

    fn raw(&mut self, xs: &[f32]) {
        for &x in xs {
            self.0.extend(x.to_bits().to_le_bytes());
        }
    }

    /// The count of `xs`, then their codes on `grid` when each is on it, else their f32 bits:
    /// a read returns the same bits.
    fn grid(&mut self, grid: Grid, xs: &[f32]) {
        self.u64(xs.len());
        match grid.pack(xs) {
            Some(bytes) => {
                self.u8(1);
                self.u64(bytes.len());
                self.0.extend(bytes);
            }
            None => {
                self.u8(0);
                self.raw(xs);
            }
        }
    }

    /// A latent attention layer's token count and window.
    fn window(&mut self, h: &WindowHeld) {
        self.u64(h.len);
        self.grid(Grid::Fp8, &h.window);
    }

    fn rows(&mut self, r: &Rows) {
        self.u8(r.dtype);
        self.u32(r.n_kv);
        self.u32(r.head_dim);
        self.u32(r.n);
        self.packed(&r.k);
        self.packed(&r.v);
    }

    fn tens(&mut self, t: &Tens) {
        self.u32(t.dims.len());
        for &d in &t.dims {
            self.u64(d);
        }
        self.u8(t.dtype);
        self.u8(t.card as u8);
        self.u64(t.data.len());
        self.raw(&t.data);
    }

    fn seal(mut self) -> Vec<u8> {
        let sum = checksum(&self.0);
        self.0.extend(sum);
        self.0
    }
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    /// A reader over the payload of `bytes` once its checksum holds.
    fn open(bytes: &'a [u8]) -> AnyResult<Self> {
        let Some(body) = bytes.len().checked_sub(SUM_BYTES).map(|n| &bytes[..n]) else {
            bail!("state cache: file shorter than its checksum");
        };
        if checksum(body) != bytes[body.len()..] {
            bail!("state cache: checksum mismatch");
        }
        Ok(Self { b: body, i: 0 })
    }

    fn take(&mut self, n: usize) -> AnyResult<&'a [u8]> {
        let end = self
            .i
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| anyhow!("state cache: file ends inside a section"))?;
        let out = &self.b[self.i..end];
        self.i = end;
        Ok(out)
    }

    fn u8(&mut self) -> AnyResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> AnyResult<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn u64(&mut self) -> AnyResult<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize)
    }

    fn raw(&mut self, n: usize) -> AnyResult<Vec<f32>> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| anyhow!("state cache: size"))?,
        )?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
            .collect())
    }

    fn packed(&mut self, n: usize) -> AnyResult<Vec<f32>> {
        match self.u8()? {
            1 => {
                let bytes = self.take(
                    n.checked_mul(2)
                        .ok_or_else(|| anyhow!("state cache: size"))?,
                )?;
                Ok(bytes
                    .chunks_exact(2)
                    .map(|c| {
                        half::f16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32()
                    })
                    .collect())
            }
            0 => self.raw(n),
            t => bail!("state cache: unknown packing {t}"),
        }
    }

    /// Values [`Writer::grid`] wrote on `grid`.
    fn grid(&mut self, grid: Grid) -> AnyResult<Vec<f32>> {
        let n = self.u64()?;
        // A value takes half a byte at the least.
        if n / 2 > self.b.len() - self.i {
            bail!("state cache: file ends inside a section");
        }
        match self.u8()? {
            1 => {
                let len = self.u64()?;
                if grid.packed_len(n) != Some(len) {
                    bail!("state cache: {n} packed values in {len} bytes");
                }
                Ok(grid.unpack(self.take(len)?, n))
            }
            0 => self.raw(n),
            t => bail!("state cache: unknown packing {t}"),
        }
    }

    /// A latent attention layer's token count and window of key rows of `row` values.
    fn window(&mut self, row: usize) -> AnyResult<WindowHeld> {
        let len = self.u64()?;
        let window = self.grid(Grid::Fp8)?;
        if row == 0 || !window.len().is_multiple_of(row) || window.len() / row > len {
            bail!(
                "state cache: a window of {} values for {len} tokens",
                window.len()
            );
        }
        Ok(WindowHeld { len, window })
    }

    fn rows(&mut self) -> AnyResult<Rows> {
        let dtype = self.u8()?;
        let (n_kv, head_dim, n) = (self.u32()?, self.u32()?, self.u32()?);
        let count = n
            .checked_mul(n_kv)
            .and_then(|x| x.checked_mul(head_dim))
            .ok_or_else(|| anyhow!("state cache: size"))?;
        Ok(Rows {
            dtype,
            n_kv,
            head_dim,
            n,
            k: self.packed(count)?,
            v: self.packed(count)?,
        })
    }

    fn tens(&mut self) -> AnyResult<Tens> {
        let rank = self.u32()?;
        let dims = (0..rank)
            .map(|_| self.u64())
            .collect::<AnyResult<Vec<_>>>()?;
        let dtype = self.u8()?;
        let card = self.u8()? != 0;
        let len = self.u64()?;
        if dims.iter().product::<usize>() != len && !(dims.len() == 1 && dims[0] == len) {
            bail!("state cache: a state tensor's shape and size disagree");
        }
        Ok(Tens {
            dims,
            dtype,
            card,
            data: self.raw(len)?,
        })
    }

    fn done(&self) -> AnyResult<()> {
        if self.i != self.b.len() {
            bail!("state cache: trailing bytes");
        }
        Ok(())
    }
}

/// What a stored state is checked against: the model's layer kinds and row geometry.
pub(crate) struct Layout {
    pub kinds: Vec<StateKind>,
    /// `(n_kv_head, head_dim)` of each layer.
    pub geometry: Vec<(usize, usize)>,
    pub block_tokens: usize,
    /// Whether the model has a gated wide residual, whose layers carry an indexer cache and
    /// n-gram rows beyond their KV rows and mixers.
    pub wide: bool,
}

impl Layout {
    /// The compression ratios of the band layers that build compressed rows.
    fn compression_ratios(&self) -> impl Iterator<Item = usize> + '_ {
        self.kinds.iter().filter_map(|k| k.compression_ratio())
    }

    /// The host bytes 1 token adds to the blocks, read as f32.
    ///
    /// A global layer adds both rows.
    /// A band layer adds its share of a compressed row and an index key.
    /// A latent row cache layer adds its latent row and its indexer key.
    fn token_bytes(&self) -> usize {
        let f32_bytes = std::mem::size_of::<f32>();
        self.kinds
            .iter()
            .zip(&self.geometry)
            .map(|(k, (n_kv, hd))| match *k {
                StateKind::Global => 2 * n_kv * hd * f32_bytes,
                StateKind::Band {
                    ratio,
                    compressed,
                    index,
                    ..
                } => ((compressed + index) * f32_bytes).div_ceil(ratio),
                StateKind::LatentCache { row, index, .. } => (row + index) * f32_bytes,
                _ => 0,
            })
            .sum()
    }
}

fn encode_manifest(identity: &[u8; 32], layout: &Layout, p: &Point) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend(MANIFEST_MAGIC);
    w.0.extend(FORMAT_VERSION.to_le_bytes());
    w.0.extend(identity);
    w.u64(p.pos);
    w.u64(layout.block_tokens);
    w.u32(p.layers.len());
    for held in &p.layers {
        match held {
            Held::Nothing => w.u8(StateKind::Nothing.tag()),
            Held::Global(r) => {
                w.u8(StateKind::Global.tag());
                w.rows(r);
            }
            Held::Window(r) => {
                w.u8(StateKind::Window.tag());
                w.rows(r);
            }
            Held::Mixer(m) => {
                w.u8(StateKind::Mixer.tag());
                w.u8(m.variant());
                let tens = |w: &mut Writer, t: &Option<Tens>| match t {
                    Some(t) => {
                        w.u8(1);
                        w.tens(t);
                    }
                    None => w.u8(0),
                };
                match m {
                    MixerHost::Conv(t) => tens(&mut w, t),
                    MixerHost::Ssm(s) | MixerHost::Delta(s) => match s {
                        Some((c, h)) => {
                            w.u8(1);
                            w.tens(c);
                            w.tens(h);
                        }
                        None => w.u8(0),
                    },
                }
            }
            Held::Latent(h) => {
                w.u8(LATENT_TAG);
                w.window(h);
            }
            Held::Band(h) => {
                w.u8(BAND_TAG);
                w.window(&h.window);
                w.u64(h.groups);
                w.grid(Grid::Fp4Scaled, &h.compressed);
                w.grid(Grid::Fp4Pow2, &h.index);
                w.u64(h.filling.len());
                w.raw(&h.filling);
            }
            Held::LatentCache(h) => {
                w.u8(LATENT_CACHE_TAG);
                w.u64(h.len);
                w.packed(&h.rows);
                w.packed(&h.index);
            }
        }
    }
    if layout.wide {
        w.u32(p.extras.len());
        for ex in &p.extras {
            match ex {
                None => w.u8(0),
                Some(e) => {
                    w.u8(1);
                    write_wide_index(&mut w, &e.index);
                    write_wide_ple(&mut w, &e.ple);
                }
            }
        }
    }
    match &p.draft {
        Some(d) => {
            w.u8(1);
            write_draft(&mut w, d);
        }
        None => w.u8(0),
    }
    w.seal()
}

fn write_draft(w: &mut Writer, d: &DraftHeld) {
    w.u64(d.committed);
    w.rows(&d.rows);
    match &d.indexer {
        Some((raw, pooled, lanes, tokens)) => {
            w.u8(1);
            w.u64(*tokens);
            for xs in [raw, pooled, lanes] {
                w.u64(xs.len());
                w.raw(xs);
            }
        }
        None => w.u8(0),
    }
    match &d.carried {
        Some(t) => {
            w.u8(1);
            w.tens(t);
        }
        None => w.u8(0),
    }
}

fn read_draft(r: &mut Reader) -> AnyResult<DraftHeld> {
    let committed = r.u64()?;
    let rows = r.rows()?;
    if rows.n != committed {
        bail!(
            "state cache: the draft head holds {} rows for {committed} pairs",
            rows.n
        );
    }
    let indexer = match r.u8()? {
        0 => None,
        _ => {
            let tokens = r.u64()?;
            let mut part = || -> AnyResult<Vec<f32>> {
                let n = r.u64()?;
                r.raw(n)
            };
            Some((part()?, part()?, part()?, tokens))
        }
    };
    let carried = match r.u8()? {
        0 => None,
        _ => Some(r.tens()?),
    };
    Ok(DraftHeld {
        committed,
        rows,
        indexer,
        carried,
    })
}

/// A wide layer's indexer cache: its tokens held, then the three parts of its rows.
fn write_wide_index(w: &mut Writer, index: &Option<(Vec<f32>, Vec<f32>, Vec<f32>, usize)>) {
    match index {
        Some((raw, pooled, lanes, tokens)) => {
            w.u8(1);
            w.u64(*tokens);
            for xs in [raw, pooled, lanes] {
                w.u64(xs.len());
                w.raw(xs);
            }
        }
        None => w.u8(0),
    }
}

/// A wide layer's n-gram block: its carried rows, the last tokens seen and how many were.
fn write_wide_ple(w: &mut Writer, ple: &Option<(Option<Tens>, Vec<u32>, usize)>) {
    match ple {
        Some((conv, prev, seen)) => {
            w.u8(1);
            match conv {
                Some(t) => {
                    w.u8(1);
                    w.tens(t);
                }
                None => w.u8(0),
            }
            w.u64(prev.len());
            for t in prev {
                w.u32(*t as usize);
            }
            w.u64(*seen);
        }
        None => w.u8(0),
    }
}

/// The wide layer's indexer cache [`write_wide_index`] wrote.
fn read_wide_index(r: &mut Reader) -> AnyResult<Option<(Vec<f32>, Vec<f32>, Vec<f32>, usize)>> {
    match r.u8()? {
        0 => Ok(None),
        _ => {
            let tokens = r.u64()?;
            let mut part = || -> AnyResult<Vec<f32>> {
                let n = r.u64()?;
                r.raw(n)
            };
            Ok(Some((part()?, part()?, part()?, tokens)))
        }
    }
}

/// The wide layer's n-gram block [`write_wide_ple`] wrote.
fn read_wide_ple(r: &mut Reader) -> AnyResult<Option<(Option<Tens>, Vec<u32>, usize)>> {
    match r.u8()? {
        0 => Ok(None),
        _ => {
            let conv = match r.u8()? {
                0 => None,
                _ => Some(r.tens()?),
            };
            let n = r.u64()?;
            let prev = (0..n)
                .map(|_| r.u32().map(|t| t as u32))
                .collect::<AnyResult<Vec<u32>>>()?;
            let seen = r.u64()?;
            Ok(Some((conv, prev, seen)))
        }
    }
}

fn decode_manifest(bytes: &[u8], identity: &[u8; 32], layout: &Layout) -> AnyResult<Point> {
    let mut r = Reader::open(bytes)?;
    if r.take(8)? != MANIFEST_MAGIC {
        bail!("state cache: not a hybrid state manifest");
    }
    let version = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
    if version != FORMAT_VERSION {
        bail!("state cache: format version {version}, this build reads {FORMAT_VERSION}");
    }
    if r.take(32)? != identity {
        bail!("state cache: written under another model or numerics");
    }
    let pos = r.u64()?;
    if r.u64()? != layout.block_tokens {
        bail!("state cache: written under another block size");
    }
    if r.u32()? != layout.kinds.len() {
        bail!("state cache: written for another layer count");
    }
    let mut layers = Vec::with_capacity(layout.kinds.len());
    for (il, kind) in layout.kinds.iter().enumerate() {
        if r.u8()? != kind.tag() {
            bail!("state cache: layer {il} is not the kind it was written as");
        }
        let rows = |r: &mut Reader| -> AnyResult<Rows> {
            let rows = r.rows()?;
            if (rows.n_kv, rows.head_dim) != layout.geometry[il] {
                bail!("state cache: layer {il} has another row geometry");
            }
            Ok(rows)
        };
        layers.push(match kind {
            StateKind::Nothing => Held::Nothing,
            StateKind::Global => Held::Global(rows(&mut r)?),
            StateKind::Window => Held::Window(rows(&mut r)?),
            StateKind::Mixer => {
                let variant = r.u8()?;
                let present = r.u8()? != 0;
                let pair = |r: &mut Reader| -> AnyResult<Option<(Tens, Tens)>> {
                    Ok(if present {
                        Some((r.tens()?, r.tens()?))
                    } else {
                        None
                    })
                };
                Held::Mixer(match variant {
                    0 => MixerHost::Conv(if present { Some(r.tens()?) } else { None }),
                    1 => MixerHost::Ssm(pair(&mut r)?),
                    2 => MixerHost::Delta(pair(&mut r)?),
                    v => bail!("state cache: unknown mixer {v}"),
                })
            }
            StateKind::Latent { row } => Held::Latent(r.window(*row)?),
            StateKind::Band {
                row,
                ratio,
                compressed,
                index,
            } => {
                let window = r.window(*row)?;
                let groups = r.u64()?;
                let tail_compressed = r.grid(Grid::Fp4Scaled)?;
                let tail_index = r.grid(Grid::Fp4Pow2)?;
                let filling = {
                    let n = r.u64()?;
                    r.raw(n)?
                };
                // The blocks hold the groups of the whole blocks, the manifest the rest.
                let blocked = match *compressed {
                    0 => 0,
                    _ => pos / layout.block_tokens * layout.block_tokens / ratio,
                };
                let tail = groups.checked_sub(blocked);
                let fits = |rows: &[f32], width: usize| {
                    tail.and_then(|t| t.checked_mul(width)) == Some(rows.len())
                };
                if (*compressed == 0 && groups != 0)
                    || !fits(&tail_compressed, *compressed)
                    || !fits(&tail_index, *index)
                {
                    bail!("state cache: layer {il} holds {groups} compressed rows that do not fit");
                }
                Held::Band(BandHeld {
                    window,
                    groups,
                    compressed: tail_compressed,
                    index: tail_index,
                    filling,
                })
            }
            StateKind::LatentCache { row, index, .. } => {
                let len = r.u64()?;
                if len != pos {
                    bail!("state cache: layer {il} holds {len} tokens in a {pos}-token state");
                }
                // The blocks hold the rows of the whole blocks, the manifest the rest.
                let tail = pos % layout.block_tokens;
                let size = |width: usize| {
                    tail.checked_mul(width)
                        .ok_or_else(|| anyhow!("state cache: size"))
                };
                let rows = r.packed(size(*row)?)?;
                let index = r.packed(size(*index)?)?;
                Held::LatentCache(LatentCacheHeld {
                    len,
                    rows,
                    index,
                    source: kind.rows_source(),
                    blocked: kind.in_blocks(),
                })
            }
        });
    }
    let extras = if layout.wide {
        let n = r.u32()?;
        if n != layout.kinds.len() {
            bail!("state cache: extras written for another layer count");
        }
        (0..n)
            .map(|_| -> AnyResult<Option<WideExtras>> {
                Ok(match r.u8()? {
                    0 => None,
                    _ => Some(WideExtras {
                        index: read_wide_index(&mut r)?,
                        ple: read_wide_ple(&mut r)?,
                    }),
                })
            })
            .collect::<AnyResult<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let draft = match r.u8()? {
        0 => None,
        _ => Some(read_draft(&mut r)?),
    };
    r.done()?;
    Ok(Point {
        pos,
        layers,
        extras,
        draft,
    })
}

/// The rows of a range of blocks, copied from a model and not yet encoded.
pub(crate) struct BlockRows {
    blocks: std::ops::Range<usize>,
    /// 1 entry per layer with rows in the blocks, in layer order.
    layers: Vec<LayerBlockRows>,
}

/// A layer's 2 sets of rows over a range of blocks.
/// `a_width` and `b_width` are the values each set holds for 1 block.
struct LayerBlockRows {
    a: Vec<f32>,
    b: Vec<f32>,
    a_width: usize,
    b_width: usize,
}

impl BlockRows {
    /// Block `i` of the range, encoded; `None` past the range.
    pub(crate) fn encode_one(&self, i: usize, layout: &Layout) -> Option<Vec<u8>> {
        if i >= self.blocks.len() {
            return None;
        }
        let rows: Vec<(&[f32], &[f32])> = self
            .layers
            .iter()
            .map(|l| {
                (
                    &l.a[i * l.a_width..(i + 1) * l.a_width],
                    &l.b[i * l.b_width..(i + 1) * l.b_width],
                )
            })
            .collect();
        Some(encode_block(&rows, layout))
    }
}

/// The values of the units `range` of `all`, `width` values a unit; `None` when `all` holds
/// fewer.
fn units(all: &[f32], range: &std::ops::Range<usize>, width: usize) -> Option<Vec<f32>> {
    // MEMORY: budget the blocks' bytes checked in `save` before the copy.
    all.get(range.start * width..range.end * width)
        .map(<[f32]>::to_vec)
}

/// A block of `rows`, 1 pair per layer with rows in the blocks, in layer order.
///
/// A global layer's pair is its `(k, v)` rows.
/// A band layer's pair is its compressed rows and its index keys, written on their grids.
fn encode_block(rows: &[(&[f32], &[f32])], layout: &Layout) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend(BLOCK_MAGIC);
    w.0.extend(FORMAT_VERSION.to_le_bytes());
    w.u32(rows.len());
    let kinds = layout.kinds.iter().filter(|k| k.in_blocks());
    for ((a, b), kind) in rows.iter().zip(kinds) {
        match kind {
            StateKind::Band { .. } => {
                w.grid(Grid::Fp4Scaled, a);
                w.grid(Grid::Fp4Pow2, b);
            }
            // A global layer's K and V rows, or a latent layer's rows and indexer keys.
            _ => {
                w.packed(a);
                w.packed(b);
            }
        }
    }
    w.seal()
}

/// The pairs of [`encode_block`] of every layer with rows in the blocks.
fn decode_block(bytes: &[u8], layout: &Layout) -> AnyResult<Vec<(Vec<f32>, Vec<f32>)>> {
    let mut r = Reader::open(bytes)?;
    if r.take(8)? != BLOCK_MAGIC {
        bail!("state cache: not a hybrid state block");
    }
    let version = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
    if version != FORMAT_VERSION {
        bail!("state cache: format version {version}, this build reads {FORMAT_VERSION}");
    }
    let blocked: Vec<usize> = (0..layout.kinds.len())
        .filter(|&il| layout.kinds[il].in_blocks())
        .collect();
    if r.u32()? != blocked.len() {
        bail!("state cache: a block of another layer count");
    }
    let mut out = Vec::with_capacity(blocked.len());
    for il in blocked {
        out.push(match layout.kinds[il] {
            StateKind::Band {
                ratio,
                compressed,
                index,
                ..
            } => {
                let groups = layout.block_tokens / ratio;
                let rows = r.grid(Grid::Fp4Scaled)?;
                let keys = r.grid(Grid::Fp4Pow2)?;
                if rows.len() != groups * compressed || keys.len() != groups * index {
                    bail!("state cache: layer {il} has another row geometry");
                }
                (rows, keys)
            }
            StateKind::LatentCache { row, index, .. } => {
                let g = layout.block_tokens;
                (r.packed(g * row)?, r.packed(g * index)?)
            }
            _ => {
                let (n_kv, hd) = layout.geometry[il];
                let n = layout.block_tokens * n_kv * hd;
                (r.packed(n)?, r.packed(n)?)
            }
        });
    }
    r.done()?;
    Ok(out)
}

// --- The model's side ----------------------------------------------------------------------

/// Rows resident in a layer's KV, whichever store holds them.
pub(super) fn resident_len(l: &GenericTransformerLayer) -> usize {
    if let Some(c) = l.context.as_ref() {
        return c.len();
    }
    let spec = l.kv_cache.current_seq_len();
    let host = l.cpu_f16_kv.as_ref().map_or(0, |c| c.len());
    #[cfg(feature = "gpu")]
    let quant = l.quant_kv.as_ref().map_or(0, |q| q.current_seq_len());
    #[cfg(not(feature = "gpu"))]
    let quant = 0;
    spec.max(host).max(quant)
}

/// The element type a layer's resident KV rows are read back in.
fn cache_dtype(l: &GenericTransformerLayer) -> Result<u8> {
    if l.context.is_some() {
        return dtype_code(super::graph::cut_rows_dtype(l));
    }
    if l.cpu_f16_kv.as_ref().is_some_and(|c| !c.is_empty()) {
        return Ok(0);
    }
    #[cfg(feature = "gpu")]
    if l.quant_kv.as_ref().is_some_and(|q| q.current_seq_len() > 0) {
        return Ok(1);
    }
    match l.kv_cache.k_buffer() {
        Some(k) => dtype_code(k.dtype()),
        None => Ok(0),
    }
}

#[cfg(test)]
thread_local! {
    /// Restores on this thread that fail as a card out of memory before they read anything.
    pub(crate) static FORCED_RESTORE_OOM: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The reads of a layer's rows `live_rows` made on this thread.
    pub(crate) static LIVE_ROWS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tokens `[from, to)` of a layer's resident KV as host f32 rows, with the element type the
/// cache holds them in.
pub(super) fn live_rows(l: &GenericTransformerLayer, from: usize, to: usize) -> Result<Rows> {
    #[cfg(test)]
    LIVE_ROWS_READS.with(|c| c.set(c.get() + 1));
    let (n_kv, head_dim) = (l.n_kv_head, l.head_dim);
    if from == to {
        return Ok(Rows {
            dtype: cache_dtype(l)?,
            n_kv,
            head_dim,
            n: 0,
            k: Vec::new(),
            v: Vec::new(),
        });
    }
    let (dtype, (k, v)) = if let Some(c) = l.context.as_ref() {
        // A cache cut over cards holds F16 rows in its ranges.
        let (k, v) = c.host_rows(from, to)?;
        let wide = |x: Vec<half::f16>| x.into_iter().map(half::f16::to_f32).collect::<Vec<f32>>();
        (cache_dtype(l)?, (wide(k), wide(v)))
    } else if let Some(c) = l
        .cpu_f16_kv
        .as_ref()
        .filter(|c| c.len() >= to && !c.is_empty())
    {
        (0, c.host_rows(from, to))
    } else {
        #[cfg(feature = "gpu")]
        let quant = match l
            .quant_kv
            .as_ref()
            .filter(|q| q.current_seq_len() >= to && q.current_seq_len() > 0)
        {
            // A Q8 cache's rows are read on the host: the card takes no copy of the history.
            Some(q) if q.q8().is_some() => {
                let rows = q.q8().map(|c| c.host_rows(from, to)).transpose();
                rows.map_err(|e| crate::tensor::Error::msg(e.to_string()))?
                    .map(|r| (1, r))
            }
            Some(q) => {
                let (k, v) = q
                    .dequantize_kv(DType::F32)
                    .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
                let snap = crate::inference::serve::spec_kv_cache::SpecKvSnapshot::from_kv_tensors(
                    k,
                    v,
                    q.current_seq_len(),
                );
                Some((1, snap.host_rows(from, to)?))
            }
            None => None,
        };
        #[cfg(not(feature = "gpu"))]
        let quant: Option<(u8, (Vec<f32>, Vec<f32>))> = None;
        match quant {
            Some(q) => q,
            None => {
                let (Some(k), Some(v)) = (l.kv_cache.k_buffer(), l.kv_cache.v_buffer()) else {
                    return Err(crate::tensor::Error::msg(
                        "state cache: a layer holds no KV rows".to_string(),
                    ));
                };
                if l.kv_cache.current_seq_len() < to {
                    return Err(crate::tensor::Error::msg(
                        "state cache: a layer holds fewer rows than asked".to_string(),
                    ));
                }
                let dtype = dtype_code(k.dtype())?;
                let snap = crate::inference::serve::spec_kv_cache::SpecKvSnapshot::from_kv_tensors(
                    k,
                    v,
                    l.kv_cache.current_seq_len(),
                );
                (dtype, snap.host_rows(from, to)?)
            }
        }
    };
    Ok(Rows {
        dtype,
        n_kv,
        head_dim,
        n: to - from,
        k,
        v,
    })
}

impl GenericHeteroTransformer {
    /// What each layer contributes to a stored state, and the geometry its rows have.
    pub(crate) fn state_layout(&self, block_tokens: usize) -> Layout {
        let kinds = self
            .layers
            .iter()
            .enumerate()
            .map(|(il, l)| match &l.mixer {
                Mixer::Attention if l.kv_cache.is_windowed() => StateKind::Window,
                Mixer::Attention => StateKind::Global,
                Mixer::Absent => StateKind::Nothing,
                Mixer::LatentMqa(m) => StateKind::Latent {
                    row: m.dims.head_dim,
                },
                Mixer::CompressedBand(b) => {
                    let (row, compressed, index) = b.state_widths();
                    StateKind::Band {
                        row,
                        ratio: b.band.ratio,
                        compressed,
                        index,
                    }
                }
                Mixer::Mla(m) => self.latent_cache_kind(il, m),
                _ => StateKind::Mixer,
            })
            .collect();
        let geometry = self
            .layers
            .iter()
            .map(|l| (l.n_kv_head, l.head_dim))
            .collect();
        Layout {
            kinds,
            geometry,
            block_tokens,
            wide: self.output_hyper.is_some(),
        }
    }

    /// The kind of layer `il`, whose latent attention `m` caches 1 latent row per token.
    /// A layer that reads the rows of an earlier layer stores none of them.
    fn latent_cache_kind(&self, il: usize, m: &super::mla::Mla) -> StateKind {
        let source = self.layers[..il].iter().position(|s| match &s.mixer {
            Mixer::Mla(src) => m.reads_rows_of(src),
            _ => false,
        });
        StateKind::LatentCache {
            row: if source.is_some() { 0 } else { m.row_width() },
            index: m.index_width(),
            source: source.unwrap_or(il),
        }
    }

    /// Why the disk cache cannot hold this model's state, `None` when it can.
    pub(crate) fn state_cache_refusal(&self) -> Option<&'static str> {
        if !self.is_recurrent() {
            return Some("the model keeps no recurrent state; its KV is reused by trimming");
        }
        if self.has_kv_tier() {
            return Some("a layer keeps its KV in the host tier");
        }
        if self.layers.iter().any(|l| l.cpu_q8_kv.is_some()) {
            return Some("a layer keeps its KV in the host Q8 cache");
        }
        if !self.vulkan.is_empty() {
            return Some(
                "a layer keeps its KV on a Vulkan device, which a stored state does not read",
            );
        }
        None
    }

    /// Opens the disk cache over `store` for this model. `identity` names the model files and the
    /// numerics; the layers' kinds, geometry and placement are added to it. Refused, with `false`,
    /// for a model with no recurrent state (its KV is reused by trimming) or whose KV lives in a
    /// store a state cannot be read from.
    pub(crate) fn attach_state_cache(
        &mut self,
        store: Arc<StateStore>,
        identity: [u8; 32],
    ) -> bool {
        // A model with no recurrent state has no use for the cache: only a refusal of a recurrent
        // model is told at info.
        if let Some(reason) = self.state_cache_refusal() {
            if self.is_recurrent() {
                tracing::info!("state cache off: {reason}");
            } else {
                tracing::debug!("state cache off: {reason}");
            }
            return false;
        }
        // The identity first: the block size is settled under it.
        let mut h = Sha256::new();
        h.update(b"loken hybrid state identity");
        h.update(FORMAT_VERSION.to_le_bytes());
        h.update(identity);
        let probe = self.state_layout(1);
        for (il, l) in self.layers.iter().enumerate() {
            h.update([probe.kinds[il].tag(), l.cos.device().is_cuda() as u8]);
            h.update((probe.geometry[il].0 as u64).to_le_bytes());
            h.update((probe.geometry[il].1 as u64).to_le_bytes());
            for width in probe.kinds[il].shape().into_iter().flatten() {
                h.update((width as u64).to_le_bytes());
            }
            // A layer that stores its keys scaled names the scale: its rows read right only
            // under the same weights.
            if l.key_scaled {
                h.update(b"key scale");
            }
        }
        h.update([self.draft.is_some() as u8]);
        if self.draft.as_ref().is_some_and(|d| d.layer.key_scaled) {
            h.update(b"draft key scale");
        }
        // A gated wide residual stores its layers' extras: the identity names that it does, so a
        // model without one keeps its old identity and its bytes.
        if probe.wide {
            h.update(b"wide extras");
        }
        let identity: [u8; 32] = h.finalize().into();
        // What one token adds to the blocks, at the widest element a cache holds.
        let token_bytes = probe.token_bytes();
        // A block holds whole groups of every band layer: a multiple of every ratio.
        let granule = probe
            .compression_ratios()
            .fold(1usize, |a, r| a / gcd(a, r) * r);
        let Some(block) = state_tune::settle_block_tokens(&store, &identity, granule, token_bytes)
        else {
            tracing::warn!("state cache off: the directory cannot be written to measure it");
            return false;
        };
        if let Some(r) = probe
            .compression_ratios()
            .find(|r| !block.is_multiple_of(*r))
        {
            tracing::warn!(
                "state cache off: a block of {block} tokens is not a whole number of groups at ratio {r}"
            );
            return false;
        }
        let layout = self.state_layout(block);
        self.hybrid_cache = Some(HybridStateCache {
            store,
            identity,
            layout: Arc::new(layout),
            last_stride: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            refused: Arc::new(std::sync::Mutex::new(None)),
        });
        true
    }

    pub(crate) fn state_cache(&self) -> Option<HybridStateCache> {
        self.hybrid_cache.clone()
    }

    /// Every recurrent mixer's state, every windowed layer's rows and every global layer's rows
    /// past the last whole block, as the model stands after `pos` tokens.
    pub(crate) fn capture_point(&self, pos: usize, layout: &Layout) -> Result<Point> {
        let g = layout.block_tokens;
        let tail_from = pos / g * g;
        let mut layers = Vec::with_capacity(self.layers.len());
        for (l, kind) in self.layers.iter().zip(&layout.kinds) {
            layers.push(match kind {
                StateKind::Nothing => Held::Nothing,
                StateKind::Mixer => match l.mixer.snapshot()? {
                    Some(s) => Held::Mixer(MixerHost::of(&s)?),
                    None => {
                        return Err(crate::tensor::Error::msg(
                            "state cache: a mixer holds no state".to_string(),
                        ))
                    }
                },
                StateKind::Global => {
                    let held = resident_len(l);
                    if held != pos {
                        return Err(crate::tensor::Error::msg(format!(
                            "state cache: a global layer holds {held} rows at position {pos}"
                        )));
                    }
                    Held::Global(live_rows(l, tail_from, pos)?)
                }
                StateKind::Window => Held::Window(live_rows(l, 0, resident_len(l))?),
                StateKind::Latent { .. } | StateKind::Band { .. } => {
                    latent_held(*kind, l.mixer.snapshot()?.as_ref(), pos, g)?
                }
                StateKind::LatentCache { .. } => {
                    latent_cache_held(*kind, latent_cache_of(l), pos, g)?
                }
            });
        }
        Ok(Point {
            pos,
            layers,
            extras: self.capture_extras()?,
            draft: self.capture_draft(pos)?,
        })
    }

    /// Each layer's state beyond its KV rows and mixer: its indexer cache and its n-gram block's
    /// carried rows, `None` for a layer that has neither. Empty for a model without a gated
    /// wide residual, whose layers carry none of these.
    pub(crate) fn capture_extras(&self) -> Result<Vec<Option<WideExtras>>> {
        if self.output_hyper.is_none() {
            return Ok(Vec::new());
        }
        self.layers
            .iter()
            .map(|l| -> Result<Option<WideExtras>> {
                let index = match l.sparse.as_ref() {
                    None => None,
                    Some(sp) => {
                        let c = sp.snapshot_cache()?;
                        let (raw, pooled, lanes, tokens) = c.parts();
                        Some((raw.to_vec(), pooled.to_vec(), lanes.to_vec(), tokens))
                    }
                };
                let ple = match l.ngram.as_ref() {
                    None => None,
                    Some(p) => {
                        let s = p.snapshot()?;
                        let (conv, prev, seen) = s.parts();
                        Some((conv.as_ref().map(Tens::of).transpose()?, prev, seen))
                    }
                };
                Ok(match (index.is_some(), ple.is_some()) {
                    (false, false) => None,
                    _ => Some(WideExtras { index, ple }),
                })
            })
            .collect()
    }

    /// The host bytes the indexer caches of [`Self::capture_extras`] take, read from their
    /// lengths; 0 for a model without a gated wide residual.
    pub(crate) fn extras_host_bytes(&self) -> u64 {
        if self.output_hyper.is_none() {
            return 0;
        }
        self.layers
            .iter()
            .filter_map(|l| l.sparse.as_ref())
            .map(|sp| {
                let (raw, pooled, lanes, _) = sp.cache.parts();
                ((raw.len() + pooled.len() + lanes.len()) * std::mem::size_of::<f32>()) as u64
            })
            .sum()
    }

    /// The draft head's state after the target read `pos` tokens; `None` without a head, or
    /// when the head does not hold the pairs of those tokens.
    pub(crate) fn capture_draft(&self, pos: usize) -> Result<Option<DraftHeld>> {
        let Some(d) = self.draft.as_ref() else {
            return Ok(None);
        };
        let held = resident_len(&d.layer);
        let indexer = match (&d.layer.sparse, &d.indexer_mark) {
            (None, _) => None,
            (Some(_), Some((at, c))) if *at == d.committed => Some(c.clone()),
            (Some(s), _) => Some(s.snapshot_cache()?).filter(|c| c.len() == d.committed),
        };
        let agrees = pos > 0
            && d.committed + 1 == pos
            && d.carried.is_some()
            && held >= d.committed
            && (d.layer.sparse.is_none() || indexer.is_some());
        if !agrees {
            tracing::debug!(
                "state cache: no draft head state at token {pos}: the head holds {} pairs, {held} rows",
                d.committed
            );
            return Ok(None);
        }
        Ok(Some(DraftHeld {
            committed: d.committed,
            rows: live_rows(&d.layer, 0, d.committed)?,
            indexer: indexer.map(|c| {
                let (raw, pooled, lanes, tokens) = c.parts();
                (raw.to_vec(), pooled.to_vec(), lanes.to_vec(), tokens)
            }),
            carried: d.carried.as_ref().map(Tens::of).transpose()?,
        }))
    }

    /// Makes `held` the draft head's state: its layer's rows, its indexer and the waiting row.
    /// `None` leaves the head as it is.
    pub(crate) fn restore_draft(&mut self, held: Option<&DraftHeld>) -> Result<()> {
        let (Some(h), true) = (held, self.draft.is_some()) else {
            return Ok(());
        };
        self.draft_reset();
        let d = self.draft.as_mut().expect("checked above");
        let err = |m: &str| crate::tensor::Error::msg(format!("state cache: {m}"));
        if (h.rows.n_kv, h.rows.head_dim) != (d.layer.n_kv_head, d.layer.head_dim) {
            return Err(err("the draft head has another row geometry"));
        }
        if h.indexer.is_some() != d.layer.sparse.is_some() {
            return Err(err(
                "the draft head's indexer is not the one it was written with",
            ));
        }
        if !restore_q8_rows(&mut d.layer, &h.rows.k, &h.rows.v)?
            && !restore_history(&mut d.layer, &h.rows.k, &h.rows.v, h.rows.dtype)?
        {
            let snap = rows_snapshot(&d.layer, &h.rows.k, &h.rows.v, h.rows.dtype)?;
            super::graph::restore_layers(std::slice::from_mut(&mut d.layer), &[snap])?;
        }
        rebuild_host_rows(&mut d.layer);
        if let (Some(s), Some((raw, pooled, lanes, tokens))) = (d.layer.sparse.as_mut(), &h.indexer)
        {
            let cache = super::qsa::IndexerCache::from_parts(
                raw.clone(),
                pooled.clone(),
                lanes.clone(),
                *tokens,
            );
            s.restore_cache(&cache, false);
            d.indexer_mark = Some((h.committed, cache));
        }
        let device = d.layer.cos.device();
        d.carried = h.carried.as_ref().map(|t| t.tensor(&device)).transpose()?;
        d.committed = h.committed;
        d.len = h.committed;
        #[cfg(feature = "gpu")]
        {
            d.step = None;
        }
        Ok(())
    }

    /// Block `b` of the global layers' rows and of the band layers' compressed rows and index
    /// keys, encoded.
    #[cfg(test)]
    pub(crate) fn capture_block(&self, b: usize, layout: &Layout) -> Result<Vec<u8>> {
        let mut one = self.capture_blocks(b..b + 1, layout)?;
        Ok(one.pop().unwrap_or_default())
    }

    /// The blocks `blocks` of the global layers' rows and of the band layers' compressed rows
    /// and index keys, each encoded.
    #[cfg(test)]
    pub(crate) fn capture_blocks(
        &self,
        blocks: std::ops::Range<usize>,
        layout: &Layout,
    ) -> Result<Vec<Vec<u8>>> {
        let rows = self.block_rows(blocks, layout)?;
        Ok((0..rows.blocks.len())
            .filter_map(|i| rows.encode_one(i, layout))
            .collect())
    }

    /// The rows of the blocks `blocks`, copied from the model, to be encoded by
    /// [`BlockRows::encode_one`].
    ///
    /// Each layer's rows of all the blocks are read from its cache once.
    pub(crate) fn block_rows(
        &self,
        blocks: std::ops::Range<usize>,
        layout: &Layout,
    ) -> Result<BlockRows> {
        let g = layout.block_tokens;
        let mut layers = Vec::new();
        if blocks.is_empty() {
            return Ok(BlockRows { blocks, layers });
        }
        let missing = |what: &str| {
            crate::tensor::Error::msg(format!(
                "state cache: a {what} layer holds no rows for blocks {}..{}",
                blocks.start, blocks.end
            ))
        };
        for (l, kind) in self.layers.iter().zip(&layout.kinds) {
            match *kind {
                StateKind::Global => {
                    let r = live_rows(l, blocks.start * g, blocks.end * g)?;
                    let width = g * r.n_kv * r.head_dim;
                    layers.push(LayerBlockRows {
                        a: r.k,
                        b: r.v,
                        a_width: width,
                        b_width: width,
                    });
                }
                StateKind::Band {
                    ratio,
                    compressed,
                    index,
                    ..
                } => {
                    let Mixer::CompressedBand(band) = &l.mixer else {
                        return Err(crate::tensor::Error::msg(
                            "state cache: a band layer without its mixer".to_string(),
                        ));
                    };
                    let empty = BandState::default();
                    let s = band.state.as_ref().unwrap_or(&empty);
                    // The groups of the blocks.
                    let per_block = g / ratio;
                    let groups = blocks.start * per_block..blocks.end * per_block;
                    layers.push(LayerBlockRows {
                        a: units(&s.compressed, &groups, compressed)
                            .ok_or_else(|| missing("band"))?,
                        b: units(&s.index_keys, &groups, index).ok_or_else(|| missing("band"))?,
                        a_width: per_block * compressed,
                        b_width: per_block * index,
                    });
                }
                StateKind::LatentCache { row, index, .. } if row + index > 0 => {
                    let s = latent_cache_of(l).ok_or_else(|| {
                        crate::tensor::Error::msg(
                            "state cache: a latent layer holds no rows".to_string(),
                        )
                    })?;
                    // The tokens of the blocks.
                    let tokens = blocks.start * g..blocks.end * g;
                    layers.push(LayerBlockRows {
                        a: units(&s.rows, &tokens, row).ok_or_else(|| missing("latent"))?,
                        b: units(&s.index_keys, &tokens, index).ok_or_else(|| missing("latent"))?,
                        a_width: g * row,
                        b_width: g * index,
                    });
                }
                _ => {}
            }
        }
        Ok(BlockRows { blocks, layers })
    }

    /// The per-layer snapshots of `point` with the rows of `blocks` before its tail.
    fn point_snapshots(
        &self,
        point: &Point,
        blocks: &[Vec<(Vec<f32>, Vec<f32>)>],
    ) -> Result<Vec<super::LayerKvSnapshot>> {
        // The pair of the next layer with rows in the blocks.
        let mut slot = 0;
        let mut out: Vec<super::LayerKvSnapshot> = Vec::with_capacity(self.layers.len());
        for (l, held) in self.layers.iter().zip(&point.layers) {
            // A latent layer that keeps no rows reads those of an earlier layer's snapshot.
            let source = held_rows_source(held)
                .and_then(|j| out.get(j))
                .and_then(snapshot_latent_cache)
                .map(|s| s.rows.as_slice());
            let snap = held_snapshot(l, held, blocks, &mut slot, source)?;
            out.push(snap);
        }
        Ok(out)
    }

    /// Makes `point`, with the rows of `blocks` before its tail, the resident state.
    ///
    /// `tokens` are the ids of the positions the state holds.
    /// The engram layers hash them.
    fn restore_point(
        &mut self,
        point: &Point,
        blocks: &[Vec<(Vec<f32>, Vec<f32>)>],
        tokens: &[u32],
    ) -> Result<()> {
        if tokens.len() != point.pos {
            crate::tensor::bail!(
                "a state of {} tokens restored with {} ids",
                point.pos,
                tokens.len()
            );
        }
        self.reserve_context(point.pos);
        // A layer is restored before the next one is read: the card holds 1 layer's copy at most.
        let mut slot = 0;
        for (il, held) in point.layers.iter().enumerate().take(self.layers.len()) {
            let snap = match held {
                Held::Global(tail) => {
                    let l = &mut self.layers[il];
                    let (k, v) = joined_rows(blocks, slot, (&tail.k, &tail.v));
                    slot += 1;
                    if restore_q8_rows(l, &k, &v)? || restore_history(l, &k, &v, tail.dtype)? {
                        continue;
                    }
                    rows_snapshot(l, &k, &v, tail.dtype)?
                }
                _ => {
                    // A latent layer that keeps no rows reads those of an earlier layer, restored
                    // before it.
                    let source = held_rows_source(held)
                        .and_then(|j| self.layers.get(j))
                        .and_then(latent_cache_of)
                        .map(|s| s.rows.as_slice());
                    held_snapshot(&self.layers[il], held, blocks, &mut slot, source)?
                }
            };
            super::graph::restore_layer(&mut self.layers[il], &snap)?;
        }
        super::graph::end_windows_at(&mut self.layers, point.pos);
        for l in &mut self.layers {
            rebuild_host_rows(l);
        }
        if let Some(log) = self.wide_sparse.as_ref().and_then(|ws| ws.tokens.as_ref()) {
            log.reset(tokens);
        }
        self.restore_extras(point)?;
        self.restore_draft(point.draft.as_ref())?;
        self.invalidate_graph_state();
        Ok(())
    }

    /// Makes `point`'s wide extras the layers' indexer caches and n-gram blocks, each restored
    /// whole in the store its layer holds it in.
    fn restore_extras(&mut self, point: &Point) -> Result<()> {
        for (l, ex) in self.layers.iter_mut().zip(&point.extras) {
            let Some(WideExtras { index, ple }) = ex.as_ref() else {
                continue;
            };
            if let (Some(sp), Some((raw, pooled, lanes, tokens))) = (l.sparse.as_mut(), index) {
                let cache = super::qsa::IndexerCache::from_parts(
                    raw.clone(),
                    pooled.clone(),
                    lanes.clone(),
                    *tokens,
                );
                sp.restore_cache(&cache, false);
            }
            if let (Some(p), Some((conv, prev, seen))) = (l.ngram.as_mut(), ple) {
                let device = l.cos.device();
                let conv = conv.as_ref().map(|t| t.tensor(&device)).transpose()?;
                p.restore(&super::ngram::PleState::from_parts(
                    conv,
                    prev.clone(),
                    *seen,
                ))?;
            }
        }
        Ok(())
    }

    /// Builds again, from the resident rows, the host stores that the layers attending on the host
    /// decode from. A snapshot restored in an instance that did not prefill the rows has none.
    pub(super) fn rebuild_host_stores(&mut self) {
        for l in &mut self.layers {
            rebuild_host_store(l);
        }
    }

    /// Whether the KV cache is the whole decode state and keeps every position written to it,
    /// so that `trim_kv` to a shorter length leaves exactly the state of that shorter sequence:
    /// no recurrent mixer, no windowed layer.
    pub(crate) fn kv_rolls_back(&self) -> bool {
        !self.is_recurrent() && !self.layers.iter().any(|l| l.kv_cache.is_windowed())
    }

    /// Why this placement takes and gives no hand-over as rows of KV, or `None` when it does.
    /// The rows of a hand-over go through a snapshot of the cache.
    /// A placement whose cache keeps no snapshot refuses it.
    pub(crate) fn kv_handover_refusal(&self) -> Option<&'static str> {
        if self.supports_kv_snapshots() {
            return None;
        }
        Some(if !self.opencl.is_empty() {
            "its layers run through OpenCL, whose cache keeps no snapshot"
        } else if !self.vulkan.is_empty() {
            "its layers run through Vulkan, whose cache keeps no snapshot"
        } else if self.has_kv_tier() {
            "its cache keeps a long context's pages in host memory and no snapshot"
        } else if self.is_recurrent() {
            "its recurrent state does not travel as rows of KV"
        } else {
            "its host cache quantised to 8 bits keeps no snapshot"
        })
    }

    /// Whether this model's decode state is more than rows of KV (a recurrent mixer, a windowed
    /// layer) and can still travel in a state handover: no wide-residual layer, no host q8 cache,
    /// no layer split over cards.
    /// A cache cut over cards travels as its rows in the order of their positions.
    pub(crate) fn carries_handover_state(&self) -> bool {
        let stateful = self.is_recurrent() || self.layers.iter().any(|l| l.kv_cache.is_windowed());
        stateful
            && !self.is_wide()
            && !self.has_split_layers()
            && self.layers.iter().all(|l| l.cpu_q8_kv.is_none())
    }

    /// The state of snapshot `index` as one self-contained buffer: a manifest holding every
    /// layer's whole state (recurrent state, windowed rows, every global layer's rows), then the
    /// logits the snapshot resumes decoding from, when it has them. The block size is one more
    /// than the snapshot's length, so no rows go to blocks.
    pub(crate) fn export_state(&self, index: usize) -> Result<Vec<u8>> {
        let err = |m: &str| crate::tensor::Error::msg(format!("state handover: {m}"));
        let snap = self
            .kv_snapshots
            .get(index)
            .ok_or_else(|| err("the snapshot is gone"))?;
        if snap.layers.iter().any(|s| !s.shards.is_empty()) {
            return Err(err("a layer is split over cards"));
        }
        let pos = snap.kv_len;
        let layout = self.state_layout(pos + 1);
        let mut layers = Vec::with_capacity(self.layers.len());
        for ((l, s), kind) in self.layers.iter().zip(&snap.layers).zip(&layout.kinds) {
            layers.push(match kind {
                StateKind::Nothing => Held::Nothing,
                StateKind::Mixer => {
                    let state = s
                        .mixer
                        .as_ref()
                        .ok_or_else(|| err("a mixer holds no state"))?;
                    Held::Mixer(MixerHost::of(state)?)
                }
                StateKind::Global => {
                    let rows = snapshot_rows(l, s)?;
                    if rows.n != pos {
                        return Err(err("a global layer does not hold the whole prompt"));
                    }
                    Held::Global(rows)
                }
                StateKind::Window => Held::Window(snapshot_rows(l, s)?),
                StateKind::Latent { .. } | StateKind::Band { .. } => {
                    latent_held(*kind, s.mixer.as_ref(), pos, layout.block_tokens)?
                }
                StateKind::LatentCache { .. } => {
                    latent_cache_held(*kind, snapshot_latent_cache(s), pos, layout.block_tokens)?
                }
            });
        }
        let point = Point {
            pos,
            layers,
            extras: self.capture_extras()?,
            draft: None,
        };
        let manifest = encode_manifest(&handover_identity(&layout), &layout, &point);
        let mut w = Writer(Vec::with_capacity(manifest.len() + 64));
        w.0.extend(HANDOVER_MAGIC);
        w.0.extend(FORMAT_VERSION.to_le_bytes());
        w.u64(manifest.len());
        w.0.extend(&manifest);
        match &snap.logits {
            Some(t) => {
                w.u8(1);
                w.tens(&Tens::of(t)?);
            }
            None => w.u8(0),
        }
        Ok(w.seal())
    }

    /// Enters the state `bytes` carry as the snapshot of `tokens`, after the same checks a stored
    /// state passes: the layer kinds, the row geometry and the length. A recurrent model's state
    /// without the logits it resumes from is refused.
    pub(crate) fn import_state(&mut self, tokens: Vec<u32>, bytes: &[u8]) -> AnyResult<()> {
        let pos = tokens.len();
        if pos == 0 {
            bail!("state handover: no tokens");
        }
        let layout = self.state_layout(pos + 1);
        let mut r = Reader::open(bytes)?;
        if r.take(8)? != HANDOVER_MAGIC {
            bail!("state handover: not a state handover");
        }
        let version = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
        if version != FORMAT_VERSION {
            bail!("state handover: format version {version}, this build reads {FORMAT_VERSION}");
        }
        let manifest_len = r.u64()?;
        let point = decode_manifest(r.take(manifest_len)?, &handover_identity(&layout), &layout)?;
        if point.pos != pos {
            bail!("state handover: the state is not the tokens' length");
        }
        let logits = match r.u8()? {
            0 => None,
            _ => Some(r.tens()?.tensor(&Device::Cpu).map_err(|e| anyhow!("{e}"))?),
        };
        r.done()?;
        if logits.is_none() && self.is_recurrent() {
            bail!("state handover: a recurrent state arrives without its logits");
        }
        let layers = self
            .point_snapshots(&point, &[])
            .map_err(|e| anyhow!("{e}"))?;
        self.store_snapshot(tokens, pos, layers, logits, None, false);
        Ok(())
    }

    /// Forward `prompt[from..]` in chunks of at most `chunk` tokens, cut at multiples of `stride`
    /// so the state can be kept where a prefill passes it. Returns the last logits and the states
    /// at the cuts short of the end.
    ///
    /// A prompt that [`Self::layer_major_pays`] for goes in one layer-major pass and keeps no
    /// state short of its end.
    ///
    /// The probe bound to the thread hears of each chunk, the rows before `from` left out.
    ///
    /// A state is kept only while the host has room for it beside the ones kept before it: see
    /// [`HybridStateCache::host_room_for`].
    pub(crate) fn prefill_with_grid(
        &mut self,
        prompt: &[u32],
        from: usize,
        chunk: usize,
        stride: usize,
        layout: &Layout,
    ) -> Result<(Tensor, Vec<Point>)> {
        let mut grid = Vec::new();
        let logits = self.prefill_with_grid_into(prompt, from, chunk, stride, layout, &mut grid)?;
        Ok((logits, grid))
    }

    /// [`Self::prefill_with_grid`] that adds the states at the cuts to `grid`.
    /// A pass that fails leaves in `grid` the states it kept before the failure.
    pub(crate) fn prefill_with_grid_into(
        &mut self,
        prompt: &[u32],
        from: usize,
        chunk: usize,
        stride: usize,
        layout: &Layout,
        grid: &mut Vec<Point>,
    ) -> Result<Tensor> {
        let cache = self.hybrid_cache.clone();
        let first = match grid.last() {
            Some(p) => p.host_bytes(),
            None => cache
                .as_ref()
                .map_or(0, |c| c.tuning().get().manifest_bytes),
        };
        let mut room = move |bytes: u64| match &cache {
            Some(c) => c.host_room_for(bytes),
            None => crate::inference::place::layer_executor::host_spill_budget_bytes() >= bytes,
        };
        self.prefill_grid_within(prompt, from, chunk, stride, layout, first, &mut room, grid)
    }

    /// Puts the model back at `point`, a state the running prefill kept on the host: each cache
    /// is cut to the point's position, each windowed layer takes the point's rows and each
    /// recurrent mixer the point's state.
    ///
    /// Returns false, the model left as it was, when a cut cannot give the point back: a layer
    /// holds fewer rows than the point or keeps latent rows, or the model keeps a draft head or
    /// a token log.
    pub(crate) fn resume_at(&mut self, point: &Point) -> Result<bool> {
        let cuts = point.draft.is_none()
            && self.wide_sparse.is_none()
            && self.layers.len() == point.layers.len()
            && self
                .layers
                .iter()
                .zip(&point.layers)
                .all(|(l, held)| match held {
                    Held::Nothing | Held::Mixer(_) | Held::Window(_) => true,
                    Held::Global(_) => resident_len(l) >= point.pos,
                    Held::Latent(_) | Held::Band(_) | Held::LatentCache(_) => false,
                });
        if !cuts {
            return Ok(false);
        }
        self.trim_kv(point.pos);
        for (l, held) in self.layers.iter_mut().zip(&point.layers) {
            // The experts a cut pass left in transit are forgotten.
            #[cfg(feature = "gpu")]
            if let Some(tier) = l.moe.as_ref().and_then(|m| m.tier.as_ref()) {
                tier.reset_stage()?;
            }
            match held {
                Held::Mixer(m) => {
                    let state = m.state(&l.cos.device())?;
                    l.state_restore(&state)?;
                }
                Held::Window(_) => {
                    let snap = held_snapshot(l, held, &[], &mut 0, None)?;
                    super::graph::restore_layer(l, &snap)?;
                    rebuild_host_rows(l);
                }
                _ => {}
            }
        }
        super::graph::end_windows_at(&mut self.layers, point.pos);
        // A wide point's indexer caches and n-gram blocks are put back to the point's state, as
        // restore_point does: the cut left them at the position the prefill read to.
        self.restore_extras(point)?;
        self.invalidate_graph_state();
        Ok(true)
    }

    /// [`Self::prefill_with_grid`] that keeps a state only when `room` grants its bytes, the
    /// bytes of the state kept before it, `first` for the first.
    /// Once `room` refuses a state, the prefill keeps no state past it.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_with_grid_within(
        &mut self,
        prompt: &[u32],
        from: usize,
        chunk: usize,
        stride: usize,
        layout: &Layout,
        first: u64,
        room: &mut dyn FnMut(u64) -> bool,
    ) -> Result<(Tensor, Vec<Point>)> {
        let mut grid = Vec::new();
        let logits =
            self.prefill_grid_within(prompt, from, chunk, stride, layout, first, room, &mut grid)?;
        Ok((logits, grid))
    }

    /// [`Self::prefill_with_grid_within`] that adds the states at the cuts to `grid`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_grid_within(
        &mut self,
        prompt: &[u32],
        from: usize,
        chunk: usize,
        stride: usize,
        layout: &Layout,
        first: u64,
        room: &mut dyn FnMut(u64) -> bool,
        grid: &mut Vec<Point>,
    ) -> Result<Tensor> {
        let mut point_bytes = first;
        let mut full = false;
        let stride = stride.max(1);
        let chunk = chunk.max(1);
        let mut pos = from;
        let mut last = None;
        let total = prompt.len().saturating_sub(from);
        crate::request_metrics::note_prefill(0, total)?;
        // A prompt the layers read better layer by layer goes through them in one layer-major
        // pass, as a prefill without states does.
        // The pass's forwards end at the prompt's end only: it keeps no state on the way.
        if self.layer_major_pays(total, chunk) {
            let x = Tensor::new(&prompt[from..], &Device::Cpu)?.unsqueeze(0)?;
            let out = self.forward_prefill_layer_major(&x, from, chunk);
            if out
                .as_ref()
                .is_err_and(crate::inference::place::recover::is_work_out_of_memory)
            {
                self.note_prefill_shortfall(chunk, prompt.len());
            }
            let out = out?;
            crate::request_metrics::note_prefill(total, total)?;
            return Ok(out);
        }
        while pos < prompt.len() {
            let boundary = (pos / stride + 1) * stride;
            let end = boundary.min(prompt.len());
            while pos < end {
                let n = chunk.min(end - pos);
                #[cfg(test)]
                if n > crate::inference::engine::model_backend::FORCED_CHUNK_ROWS.with(|c| c.get())
                {
                    // A card with room for fewer rows than asked.
                    return Err(crate::tensor::Error::msg(
                        "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
                            .to_string(),
                    ));
                }
                #[cfg(test)]
                {
                    use crate::inference::engine::model_backend::{
                        FORCED_LATE_OOM, PREFILL_ROWS_READ,
                    };
                    // A pass in chunks wider than `wider` runs out at position `at` and past it.
                    let (at, wider) = FORCED_LATE_OOM.with(|c| c.get());
                    if chunk > wider && pos >= at {
                        return Err(crate::tensor::Error::msg(
                            "alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
                                .to_string(),
                        ));
                    }
                    PREFILL_ROWS_READ.with(|c| c.set(c.get() + n));
                }
                let x = Tensor::new(&prompt[pos..pos + n], &Device::Cpu)?.unsqueeze(0)?;
                let mark = self.prefill_forward_mark();
                let out = self.forward(&x, pos);
                if out
                    .as_ref()
                    .is_err_and(crate::inference::place::recover::is_work_out_of_memory)
                {
                    self.note_prefill_shortfall(n, pos + n);
                }
                last = Some(out?);
                self.note_prefill_forward(&mark, n, pos + n);
                pos += n;
                crate::request_metrics::note_prefill(pos - from, total)?;
            }
            if end == boundary && end < prompt.len() && !full {
                if !room(point_bytes) {
                    full = true;
                    tracing::info!(
                        "state cache: no state kept from token {end}: the host has no room for \
                         another {} MB state",
                        point_bytes >> 20
                    );
                    continue;
                }
                match self.capture_point(end, layout) {
                    Ok(p) => {
                        point_bytes = p.host_bytes();
                        grid.push(p);
                    }
                    Err(e) => tracing::info!("state cache: no state kept at token {end}: {e}"),
                }
            }
        }
        last.ok_or_else(|| crate::tensor::Error::msg("empty prefill".to_string()))
    }
}

/// What a state handover is checked against besides the manifest's own checks: the layer kinds
/// and row geometry, hashed so the two instances need no store to agree on them.
fn handover_identity(layout: &Layout) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"loken state handover");
    h.update(FORMAT_VERSION.to_le_bytes());
    for (kind, (n_kv, head_dim)) in layout.kinds.iter().zip(&layout.geometry) {
        h.update([kind.tag()]);
        h.update((*n_kv as u64).to_le_bytes());
        h.update((*head_dim as u64).to_le_bytes());
        for width in kind.shape().into_iter().flatten() {
            h.update((width as u64).to_le_bytes());
        }
    }
    if layout.wide {
        h.update(b"wide extras");
    }
    h.finalize().into()
}

/// What a latent attention layer of `kind` keeps after `pos` tokens, from its mixer `state`,
/// but the compressed rows of the whole blocks of `block_tokens`.
fn latent_held(
    kind: StateKind,
    state: Option<&MixerState>,
    pos: usize,
    block_tokens: usize,
) -> Result<Held> {
    let err = |m: String| crate::tensor::Error::msg(format!("state cache: {m}"));
    let window = |s: &LatentMqaState| -> Result<WindowHeld> {
        if s.len != pos {
            return Err(err(format!(
                "a latent layer holds {} tokens at position {pos}",
                s.len
            )));
        }
        Ok(WindowHeld {
            len: s.len,
            window: s.window.clone(),
        })
    };
    match (kind, state) {
        (StateKind::Latent { .. }, Some(MixerState::LatentMqa(Some(s)))) => {
            Ok(Held::Latent(window(s)?))
        }
        (
            StateKind::Band {
                ratio,
                compressed,
                index,
                ..
            },
            Some(MixerState::CompressedBand(Some(s))),
        ) => {
            // The groups of the whole blocks, which the blocks hold.
            let blocked = match compressed {
                0 => 0,
                _ => pos / block_tokens * block_tokens / ratio,
            };
            let tail = |rows: &[f32], width: usize| -> Result<Vec<f32>> {
                rows.get(blocked * width..)
                    .map(<[f32]>::to_vec)
                    .ok_or_else(|| err(format!("a band layer holds fewer than {blocked} rows")))
            };
            Ok(Held::Band(BandHeld {
                window: window(&s.window)?,
                groups: s.groups,
                compressed: tail(&s.compressed, compressed)?,
                index: tail(&s.index_keys, index)?,
                filling: s.filling.clone(),
            }))
        }
        _ => Err(err("a latent layer holds no state".to_string())),
    }
}

/// The layer whose latent rows the layer of `held` reads, when it keeps none of its own.
fn held_rows_source(held: &Held) -> Option<usize> {
    match held {
        Held::LatentCache(h) => h.source,
        _ => None,
    }
}

/// The cache of a latent attention layer that caches 1 latent row per token, `None` for another
/// layer or one that holds no token.
fn latent_cache_of(l: &GenericTransformerLayer) -> Option<&MlaState> {
    match &l.mixer {
        Mixer::Mla(m) => m.state.as_ref(),
        _ => None,
    }
}

/// The cache a snapshot of a latent row cache layer holds, `None` for another snapshot.
fn snapshot_latent_cache(s: &super::LayerKvSnapshot) -> Option<&MlaState> {
    match &s.mixer {
        Some(MixerState::Mla(state)) => state.as_ref(),
        _ => None,
    }
}

/// What a latent row cache layer of `kind` keeps after `pos` tokens, from its cache `state`,
/// but the rows and indexer keys of the whole blocks of `block_tokens`.
fn latent_cache_held(
    kind: StateKind,
    state: Option<&MlaState>,
    pos: usize,
    block_tokens: usize,
) -> Result<Held> {
    let err = |m: String| crate::tensor::Error::msg(format!("state cache: {m}"));
    let StateKind::LatentCache { row, index, .. } = kind else {
        return Err(err("a latent row cache of another kind".to_string()));
    };
    let len = state.map_or(0, |s| s.len);
    if len != pos {
        return Err(err(format!(
            "a latent layer holds {len} tokens at position {pos}"
        )));
    }
    let from = pos / block_tokens * block_tokens;
    let tail = |all: Option<&Vec<f32>>, width: usize| -> Result<Vec<f32>> {
        // MEMORY: bounded by the rows of the tokens past the last whole block.
        all.map_or(Some(&[][..]), |v| v.get(from * width..pos * width))
            .filter(|t| t.len() == (pos - from) * width)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| err(format!("a latent layer holds fewer than {pos} rows")))
    };
    Ok(Held::LatentCache(LatentCacheHeld {
        len,
        rows: tail(state.map(|s| &s.rows), row)?,
        index: tail(state.map(|s| &s.index_keys), index)?,
        source: kind.rows_source(),
        blocked: kind.in_blocks(),
    }))
}

/// The rows a layer's snapshot holds, as host f32 with the element type they are held in.
fn snapshot_rows(l: &GenericTransformerLayer, s: &super::LayerKvSnapshot) -> Result<Rows> {
    let (dtype, n, (k, v)) = match (&s.spec, &s.quant, &s.cpu_f16) {
        (Some(spec), _, _) => (
            dtype_code(spec.dtype())?,
            spec.len(),
            spec.host_rows(0, spec.len())?,
        ),
        // A quantised layer's rows come out dequantised to F32, which holds them exactly.
        (None, Some(q), _) => (
            dtype_code(DType::F32)?,
            q.len(),
            q.host_rows(0, q.len())
                .map_err(|e| crate::tensor::Error::msg(e.to_string()))?,
        ),
        // The rows of a cache cut over cards are labelled as the layer's whole cache holds them.
        (None, None, Some(c)) if l.context.is_some() => (
            dtype_code(super::graph::cut_rows_dtype(l))?,
            c.len(),
            c.host_rows(0, c.len()),
        ),
        (None, None, Some(c)) => (0, c.len(), c.host_rows(0, c.len())),
        (None, None, None) => (0, 0, (Vec::new(), Vec::new())),
    };
    Ok(Rows {
        dtype,
        n_kv: l.n_kv_head,
        head_dim: l.head_dim,
        n,
        k,
        v,
    })
}

/// Builds again, from the resident rows, the host store an attention layer on the host decodes
/// from; a layer elsewhere is left as it is.
pub(super) fn rebuild_host_store(l: &mut GenericTransformerLayer) {
    if !matches!(l.cos.device(), Device::Cpu) || !matches!(l.mixer, Mixer::Attention) {
        return;
    }
    let n = l.kv_cache.current_seq_len();
    l.cpu_q8_kv = None;
    l.cpu_f16_kv = None;
    if n > 0 {
        if let Some((k, v)) = l.kv_cache.current_kv() {
            l.cpu_q8_append(&k, &v, n, 0, false);
        }
    }
}

/// A layer attending on the host reads its decode from a store beside the KV cache, built from
/// the same rows as a prefill appends them: built again from the restored rows.
fn rebuild_host_rows(l: &mut GenericTransformerLayer) {
    let n = l.kv_cache.current_seq_len();
    if matches!(l.mixer, Mixer::Attention) && n > 0 {
        l.cpu_q8_kv = None;
        l.cpu_f16_kv = None;
        if let Some((k, v)) = l.kv_cache.current_kv() {
            l.cpu_q8_append(&k, &v, n, 0, false);
        }
    }
}

/// The pairs of `slot` in every block, then `tail`.
fn joined_rows(
    blocks: &[Vec<(Vec<f32>, Vec<f32>)>],
    slot: usize,
    tail: (&[f32], &[f32]),
) -> (Vec<f32>, Vec<f32>) {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for block in blocks {
        a.extend_from_slice(&block[slot].0);
        b.extend_from_slice(&block[slot].1);
    }
    a.extend_from_slice(tail.0);
    b.extend_from_slice(tail.1);
    (a, b)
}

/// The snapshot of layer `l` that `held`, with the rows of `blocks` before its tail, makes.
/// `slot` is the pair of the next layer with rows in the blocks, moved past this layer's.
/// `source_rows` are the latent rows of the layer a latent layer that keeps none reads.
fn held_snapshot(
    l: &GenericTransformerLayer,
    held: &Held,
    blocks: &[Vec<(Vec<f32>, Vec<f32>)>],
    slot: &mut usize,
    source_rows: Option<&[f32]>,
) -> Result<super::LayerKvSnapshot> {
    let with_mixer = |state: Option<MixerState>| super::LayerKvSnapshot {
        spec: None,
        quant: None,
        cpu_f16: None,
        mixer: state,
        shards: Vec::new(),
    };
    Ok(match held {
        Held::Nothing => with_mixer(None),
        Held::Mixer(m) => with_mixer(Some(m.state(&l.cos.device())?)),
        Held::Window(r) => rows_snapshot(l, &r.k, &r.v, r.dtype)?,
        Held::Global(tail) => {
            let (k, v) = joined_rows(blocks, *slot, (&tail.k, &tail.v));
            *slot += 1;
            rows_snapshot(l, &k, &v, tail.dtype)?
        }
        // A state read back has the name 0: no card holds its rows.
        Held::Latent(h) => with_mixer(Some(MixerState::LatentMqa(Some(LatentMqaState {
            len: h.len,
            window: h.window.clone(),
            stamp: 0,
        })))),
        Held::Band(h) => {
            let tail = (h.compressed.as_slice(), h.index.as_slice());
            let (compressed, index_keys) = joined_rows(blocks, *slot, tail);
            *slot += 1;
            with_mixer(Some(MixerState::CompressedBand(Some(BandState {
                window: LatentMqaState {
                    len: h.window.len,
                    window: h.window.window.clone(),
                    stamp: 0,
                },
                groups: h.groups,
                compressed: Arc::new(compressed),
                index_keys: Arc::new(index_keys),
                filling: h.filling.clone(),
            }))))
        }
        Held::LatentCache(h) => {
            let (own, index_keys) = match h.blocked {
                true => {
                    let joined = joined_rows(blocks, *slot, (&h.rows, &h.index));
                    *slot += 1;
                    joined
                }
                false => (Vec::new(), Vec::new()),
            };
            let rows = match h.source {
                // A layer that reads another's rows holds a copy of them.
                Some(_) => source_rows
                    .ok_or_else(|| {
                        crate::tensor::Error::msg(
                            "state cache: a latent layer reads rows its source does not hold"
                                .to_string(),
                        )
                    })?
                    .to_vec(),
                None => own,
            };
            with_mixer(Some(MixerState::Mla(Some(MlaState {
                len: h.len,
                rows,
                index_keys,
            }))))
        }
    })
}

/// Positions `0..n` cut in runs of at most `tile`, longer only when `n` is under twice `tile`.
/// No run holds 1 position unless `n` is 1: a single position takes another quantise kernel.
pub(crate) fn position_tiles(n: usize, tile: usize) -> Vec<std::ops::Range<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let count = n.div_ceil(tile.max(1)).min((n / 2).max(1));
    let (base, extra) = (n / count, n % count);
    let mut at = 0;
    (0..count)
        .map(|i| {
            let m = base + usize::from(i < extra);
            at += m;
            at - m..at
        })
        .collect()
}

/// Makes host rows `k` and `v`, token-major `[n, n_kv, head_dim]`, the whole KV of a layer whose
/// cache is Q8, a tile of positions at a time, and resets its mixer.
/// Returns `false`, the layer untouched, for any other cache.
///
/// The card holds 1 tile beside the cache: see `Q8KvCache::restore_tile`.
/// The cache gets the bytes of 1 append of all the rows: Q8_0 quantises each position alone.
pub(super) fn restore_q8_rows(
    l: &mut GenericTransformerLayer,
    k: &[f32],
    v: &[f32],
) -> Result<bool> {
    #[cfg(feature = "gpu")]
    {
        if l.context.is_some() || !l.quant_kv.as_ref().is_some_and(|q| q.q8().is_some()) {
            return Ok(false);
        }
        let empty = super::LayerKvSnapshot {
            spec: None,
            quant: None,
            cpu_f16: None,
            mixer: None,
            shards: Vec::new(),
        };
        super::graph::restore_layer(l, &empty)?;
        let (n_kv, hd) = (l.n_kv_head, l.head_dim);
        let row = n_kv * hd;
        let n = k.len() / row;
        let dev = l.cos.device();
        let Some(q) = l.quant_kv.as_mut().and_then(|q| q.q8_mut()) else {
            return Ok(false);
        };
        let err = |e: anyhow::Error| crate::tensor::Error::msg(e.to_string());
        q.reserve_rows(n).map_err(err)?;
        for r in position_tiles(n, q.restore_tile(n)) {
            let m = r.len();
            let part = |x: &[f32]| -> Result<crate::tensor::Tensor> {
                let rows = x[r.start * row..r.end * row].to_vec();
                // 1 position is the same run of values in head-major order.
                match m {
                    1 => crate::tensor::Tensor::from_vec(rows, (1, n_kv, 1, hd), &dev),
                    _ => crate::tensor::Tensor::from_vec(rows, (1, m, n_kv, hd), &dev)?
                        .permute((0, 2, 1, 3)),
                }
            };
            q.append(&part(k)?, &part(v)?).map_err(err)?;
        }
        Ok(true)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (l, k, v);
        Ok(false)
    }
}

/// Writes `rows` into the history cache of `l` on a card from position 0, a prefill chunk of
/// positions at a time; see [`restore_history`].
pub(super) fn restore_history_rows(l: &mut GenericTransformerLayer, rows: &Rows) -> Result<bool> {
    restore_history(l, &rows.k, &rows.v, rows.dtype)
}

/// Writes host rows `k` and `v`, token-major `[n, n_kv, head_dim]` F32, into the history cache
/// of `l` on a card from position 0, a prefill chunk of positions at a time, in the dtype of
/// code `dtype`.
/// The card holds 1 chunk of rows beside the cache, not a copy of every row.
/// False for a layer whose history is not such a cache, which the caller restores whole.
fn restore_history(
    l: &mut GenericTransformerLayer,
    k: &[f32],
    v: &[f32],
    dtype: u8,
) -> Result<bool> {
    #[cfg(feature = "gpu")]
    {
        let dev = l.cos.device();
        let history = matches!(l.mixer, Mixer::Attention)
            && l.quant_kv.is_none()
            && l.context.is_none()
            && l.kv_tier.is_none()
            && l.cpu_f16_kv.is_none()
            && !l.kv_cache.is_windowed()
            && dev.is_cuda();
        if !history || k.is_empty() {
            return Ok(false);
        }
        let dt = dtype_of(dtype).map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        let empty = super::LayerKvSnapshot {
            spec: None,
            quant: None,
            cpu_f16: None,
            mixer: None,
            shards: Vec::new(),
        };
        super::graph::restore_layer(l, &empty)?;
        let (n_kv, hd) = (l.n_kv_head, l.head_dim);
        let row = n_kv * hd;
        let n = k.len() / row;
        // The cache's buffers are head-major `[1, n_kv, positions, head_dim]` unless they hold
        // flat rows.
        let head_major = l.kv_cache.k_buffer().is_none_or(|b| b.dims().len() == 4);
        let part = |x: &[f32], r: &std::ops::Range<usize>| -> Result<crate::tensor::Tensor> {
            let t = crate::tensor::Tensor::from_slice(
                &x[r.start * row..r.end * row],
                (1, r.len(), n_kv, hd),
                &crate::tensor::Device::Cpu,
            )?;
            let t = match head_major {
                true => t.permute((0, 2, 1, 3))?.contiguous()?,
                false => t.reshape((1, r.len(), row))?,
            };
            t.to_dtype(dt)?.to_device(&dev)
        };
        let chunk = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS;
        let tiles = position_tiles(n, chunk);
        l.kv_cache
            .restore_tiles(n, &tiles, |r| Ok((part(k, r)?, part(v, r)?)))?;
        Ok(true)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (l, k, v, dtype);
        Ok(false)
    }
}

fn rows_snapshot(
    l: &GenericTransformerLayer,
    k: &[f32],
    v: &[f32],
    dtype: u8,
) -> Result<super::LayerKvSnapshot> {
    if k.is_empty() {
        return Ok(super::LayerKvSnapshot {
            spec: None,
            quant: None,
            cpu_f16: None,
            mixer: None,
            shards: Vec::new(),
        });
    }
    let dt = dtype_of(dtype).map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
    super::graph::layer_snapshot_from_rows(l, k, v, dt)
}

// --- The cache -----------------------------------------------------------------------------

/// The store a model's states are written to and read from, with what names them.
#[derive(Clone)]
pub(crate) struct HybridStateCache {
    store: Arc<StateStore>,
    identity: [u8; 32],
    layout: Arc<Layout>,
    last_stride: Arc<std::sync::atomic::AtomicUsize>,
    /// The last state the store refused, by a hash of its tokens, and why.
    refused: Arc<std::sync::Mutex<Option<(u64, String)>>>,
}

impl HybridStateCache {
    pub(crate) fn tuning(&self) -> &state_tune::Tuning {
        self.store.tuning()
    }

    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Whether the host has room for a state of `bytes` now, within the memory a component may
    /// take.
    /// A store held in host memory gives back its least recently used states for it first.
    pub(crate) fn host_room_for(&self, bytes: u64) -> bool {
        let room = crate::inference::place::layer_executor::host_spill_budget_bytes();
        if room >= bytes {
            return true;
        }
        if self.store.is_in_memory() {
            self.store.free(bytes - room);
        }
        crate::inference::place::layer_executor::host_spill_budget_bytes() >= bytes
    }

    /// Counts, off the request's thread, a use of the stored state of `tokens`, which a turn of
    /// `model` resumed from a copy kept in memory.
    /// The store then keeps that conversation's states before the states no turn came back to.
    pub(crate) fn note_resumed(&self, model: &GenericHeteroTransformer, tokens: &[u32]) {
        if tokens.len() < self.layout.block_tokens {
            return;
        }
        let identity = model.cache_scope.mixed_into(&self.identity);
        let store = self.store.clone();
        let tokens = tokens.to_vec();
        std::thread::spawn(move || {
            let keys = store.keys(&identity, &tokens);
            store.note_use(&keys, tokens.len());
        });
    }

    /// Restores the longest stored state `prompt` extends, shorter than `prompt` by at least a
    /// token so one is left to produce logits, and returns the tokens it covers; zero when none
    /// is usable. A stored state that proves unusable is dropped.
    pub(crate) fn restore(&self, model: &mut GenericHeteroTransformer, prompt: &[u32]) -> usize {
        // A token is left to produce logits; with a draft head, two, so the prefill of the
        // rest is a chunk the head reads.
        let left = 1 + model.has_draft_head() as usize;
        if prompt.len() <= left {
            return 0;
        }
        let identity = model.cache_scope.mixed_into(&self.identity);
        let keys = self.store.keys(&identity, prompt);
        // A state of this prompt still being written is waited for.
        self.store.await_writes(&keys, prompt.len() - left);
        for entry in self.store.candidates(&keys, prompt.len() - left) {
            let bytes = self.store.entry_bytes(&entry);
            let m = self.store.tuning().get();
            if !state_tune::restore_pays(
                entry.len,
                bytes,
                m.restore.secs_per(),
                m.prefill.secs_per(),
            ) {
                tracing::info!(
                    "state cache: a {}-token state is not restored: reading {} MiB is expected to cost more than prefilling the tokens",
                    entry.len,
                    bytes >> 20
                );
                continue;
            }
            let started = std::time::Instant::now();
            let mut restored = self.restore_entry(model, &entry, prompt);
            if restored
                .as_ref()
                .is_err_and(crate::inference::place::ladder::is_out_of_memory)
            {
                // The room the restore lacked is taken from what the cards keep for later
                // requests, once: the conversation states of other prompts, and the pools.
                model.drop_kv_snapshots_for(u64::MAX);
                model.hand_back_pools();
                restored = self.restore_entry(model, &entry, prompt);
            }
            match restored {
                Err(e) if crate::inference::place::ladder::is_out_of_memory(&e) => {
                    // An intact state that a full card cannot take stays stored; a shorter one
                    // needs the same room a layer at a time, so none is tried.
                    tracing::info!(
                        "state cache: a {}-token state is not restored: the cards have no room \
                         for it ({e})",
                        entry.len
                    );
                    return 0;
                }
                Ok(()) => {
                    let secs = started.elapsed().as_secs_f64();
                    self.store.tuning().restored(bytes, secs);
                    tracing::info!(
                        "state cache: restored {} tokens ({} MiB) in {:.2} s; {}",
                        entry.len,
                        bytes >> 20,
                        secs,
                        crate::inference::place::device_probe::card_memory_report()
                    );
                    return entry.len;
                }
                Err(e) => {
                    tracing::warn!("state cache: dropping a {}-token state: {e}", entry.len);
                    self.store.forget(&entry);
                }
            }
        }
        0
    }

    /// Makes the stored state `entry` of a prefix of `prompt` the state of `model`.
    fn restore_entry(
        &self,
        model: &mut GenericHeteroTransformer,
        entry: &Entry,
        prompt: &[u32],
    ) -> AnyResult<()> {
        #[cfg(test)]
        if FORCED_RESTORE_OOM.with(|c| c.replace(c.get().saturating_sub(1))) > 0 {
            bail!("[oom] cuda permute: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")");
        }
        let layout = &*self.layout;
        let identity = model.cache_scope.mixed_into(&self.identity);
        let point = decode_manifest(&self.store.read(entry)?, &identity, layout)?;
        if point.pos != entry.len
            || point.pos > prompt.len()
            || entry.blocks.len() != point.pos / layout.block_tokens
        {
            bail!("state cache: a manifest that does not match its name");
        }
        let blocks = entry
            .blocks
            .iter()
            .map(|h| decode_block(&self.store.read_block(h)?, layout))
            .collect::<AnyResult<Vec<_>>>()?;
        model
            .restore_point(&point, &blocks, &prompt[..point.pos])
            .map_err(|e| anyhow!("{e}"))
    }

    /// The spacing of the states a prefill of `rest` tokens keeps, from what the store has
    /// measured, for a prefill that runs forwards of `chunk` tokens.
    /// The states the spacing gives fit the host memory a component may take now.
    /// Logged when it changes.
    pub(crate) fn stride(&self, chunk: usize, rest: usize) -> usize {
        let m = self.store.tuning().get();
        let stride = state_tune::stride_within_room(
            state_tune::grid_stride(
                self.layout.block_tokens,
                chunk,
                m.manifest_bytes,
                m.write.per_sec(),
                m.prefill.secs_per(),
            ),
            rest,
            m.manifest_bytes,
            crate::inference::place::layer_executor::host_spill_budget_bytes(),
        );
        if self
            .last_stride
            .swap(stride, std::sync::atomic::Ordering::Relaxed)
            != stride
        {
            tracing::info!(
                "state cache: a state every {stride} tokens (chunk {chunk}, manifest {} KiB, write {} MB/s, prefill {} tokens/s)",
                m.manifest_bytes >> 10,
                m.write.per_sec().map_or(0.0, |w| w / 1e6) as u64,
                m.prefill.per_sec().unwrap_or(0.0) as u64
            );
        }
        stride
    }

    /// Keeps the state the model stands in after `prompt`, and the `grid` states a prefill passed
    /// on the way. The model's rows are copied here; encoding and writing run on a thread of their
    /// own, queued behind earlier writes only while the disk drains them within `prefill_secs`,
    /// the time the prefill took. A prompt shorter than a block is not worth a file.
    /// A refusal is logged, and kept for the line that says a copy in memory goes.
    pub(crate) fn save(
        &self,
        model: &GenericHeteroTransformer,
        prompt: &[u32],
        grid: Vec<Point>,
        prefill_secs: Option<f64>,
    ) {
        if prompt.len() < self.layout.block_tokens {
            return;
        }
        let outcome = self.try_save(model, prompt, grid, prefill_secs);
        if let Err(why) = &outcome {
            tracing::info!("state cache: not stored: {why}");
        }
        self.note_outcome(prompt, outcome.err());
    }

    /// Records why the store refused the state of `tokens`, or that it took it.
    fn note_outcome(&self, tokens: &[u32], refused: Option<String>) {
        *self.refused.lock().unwrap_or_else(|e| e.into_inner()) =
            refused.map(|why| (tokens_hash(tokens), why));
    }

    /// What the store holds of the state of `tokens`, said for a line that drops a copy of it
    /// kept in memory.
    pub(crate) fn tier_note(&self, model: &GenericHeteroTransformer, tokens: &[u32]) -> String {
        let identity = model.cache_scope.mixed_into(&self.identity);
        let keys = self.store.keys(&identity, tokens);
        if self.store.holds(&keys, tokens.len()) {
            return "the disk store holds it".to_string();
        }
        if self.store.is_writing(&keys, tokens.len()) {
            return "the disk store is writing it".to_string();
        }
        let refused = self.refused.lock().unwrap_or_else(|e| e.into_inner());
        match refused.as_ref() {
            Some((hash, why)) if *hash == tokens_hash(tokens) => {
                format!("the disk store refused it: {why}")
            }
            _ => "the disk store does not hold it".to_string(),
        }
    }

    /// [`Self::save`] once the prompt fills a block: `Err` says why the store does not take
    /// the state.
    fn try_save(
        &self,
        model: &GenericHeteroTransformer,
        prompt: &[u32],
        grid: Vec<Point>,
        prefill_secs: Option<f64>,
    ) -> std::result::Result<(), String> {
        let layout = &*self.layout;
        let g = layout.block_tokens;
        use crate::inference::place::layer_executor::host_spill_budget_bytes;
        use crate::inference::place::vram_manager::give_way_host_ram;
        // A host with no room left takes no copy of the state for a store in host memory.
        // The sleeping models' images give way first.
        if self.store.is_in_memory()
            && host_spill_budget_bytes() == 0
            && (give_way_host_ram(1) == 0 || host_spill_budget_bytes() == 0)
        {
            return Err("no host memory left".to_string());
        }
        // A state whose indexer caches alone exceed what the store holds is not captured.
        let extras = model.extras_host_bytes();
        if extras > self.store.room() {
            return Err(format!(
                "its indexer caches take {} MB, the store holds {} MB",
                extras >> 20,
                self.store.room() >> 20
            ));
        }
        let end = model
            .capture_point(prompt.len(), layout)
            .map_err(|e| e.to_string())?;
        let identity = model.cache_scope.mixed_into(&self.identity);
        let keys = self.store.keys(&identity, prompt);
        let nblocks = prompt.len() / g;
        // The blocks on disk stay there until the last state is put: only the others are copied.
        let held = self.store.hold(&keys, nblocks);
        let first = held.first();
        // The rows of the blocks to copy, read as f32 before they are encoded.
        let block_bytes = (layout.token_bytes() as u64)
            .saturating_mul(g as u64)
            .saturating_mul(nblocks.saturating_sub(first) as u64);
        if block_bytes > self.store.room() {
            return Err(format!(
                "its blocks take {} MB, the store holds {} MB",
                block_bytes >> 20,
                self.store.room() >> 20
            ));
        }
        // The copy of the blocks' rows takes host memory beside the model.
        if !self.store.is_in_memory() {
            let need = memory_for_blocks(block_bytes, nblocks.saturating_sub(first));
            if need > host_spill_budget_bytes() {
                // The sleeping models' images give way first.
                give_way_host_ram(need - host_spill_budget_bytes());
            }
            if need > host_spill_budget_bytes() {
                return Err(format!(
                    "copying its {} MB of blocks does not fit the {} MB of host memory left",
                    block_bytes >> 20,
                    host_spill_budget_bytes() >> 20
                ));
            }
        }
        // A store in host memory takes a write only while the host has the room for it now.
        // It keeps the blocks beside the state.
        if self.store.is_in_memory() {
            let bytes = end.host_bytes().saturating_add(block_bytes);
            let mut room = host_spill_budget_bytes();
            if !fits_in_memory(bytes, room) {
                // The sleeping models' images give way first.
                give_way_host_ram(memory_for_write(bytes).saturating_sub(room));
                room = host_spill_budget_bytes();
            }
            if !fits_in_memory(bytes, room) {
                // The oldest states give way to the newest.
                self.store
                    .free(memory_for_write(bytes).saturating_sub(room));
                room = host_spill_budget_bytes();
            }
            if !fits_in_memory(bytes, room) {
                return Err(format!(
                    "writing a {} MB state takes {} MB, more than the {} MB of host memory left",
                    bytes >> 20,
                    memory_for_write(bytes) >> 20,
                    room >> 20
                ));
            }
        }
        // The blocks' rows are copied here and encoded on the writer's thread.
        let rows = model
            .block_rows(first..nblocks, layout)
            .map_err(|e| e.to_string())?;
        let m = self.store.tuning().get();
        // The blocks' f32 bytes stand for their encoded bytes.
        let bytes = block_bytes + m.manifest_bytes * (grid.len() as u64 + 1);
        let Some(mut ticket) = self.store.admit(bytes, prefill_secs) else {
            return Err("the disk is still behind its earlier writes".to_string());
        };
        // A restore of a prompt these states begin waits for the write.
        for pos in grid.iter().map(|p| p.pos).chain([prompt.len()]) {
            ticket.covers(&keys, pos);
        }
        let this = self.clone();
        let tokens = prompt.to_vec();
        let manifests = m.manifest_bytes * (grid.len() as u64 + 1);
        std::thread::spawn(move || {
            ticket.run(|| {
                // On disk, the states that least deserve the room give it back before the write.
                // The blocks' f32 bytes stand for their encoded bytes.
                let write = block_bytes + manifests;
                if !this.store.is_in_memory() && !this.store.make_room(write) {
                    let why = format!(
                        "a {} MB write does not fit the store's {} MB",
                        write >> 20,
                        this.store.room() >> 20
                    );
                    tracing::info!("state cache: not stored: {why}");
                    this.note_outcome(&tokens, Some(why));
                    return;
                }
                let keys = this.store.keys(&identity, &tokens);
                let points = grid
                    .into_iter()
                    .chain(std::iter::once(end))
                    .map(|p| (p.pos, encode_manifest(&identity, &this.layout, &p)));
                // Each block is encoded when the store writes it.
                put_points(
                    &this.store,
                    &keys,
                    g,
                    first,
                    |i| rows.encode_one(i, &this.layout),
                    points,
                );
                drop(rows);
                drop(held);
            })
        });
        Ok(())
    }
}

/// A hash of `tokens`, which tells the state of one sequence from another in this process.
fn tokens_hash(tokens: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

/// Puts each of `points`, a position and its manifest in ascending positions, as a state of the
/// sequence `keys` hashes in blocks of `g` tokens.
/// `block` gives the bytes of block `first + i` for `i`, `None` past the blocks copied.
/// A block before `first` that is not on disk stops every point that needs it, with one log line.
/// The points before it stay stored.
/// Returns the points stored.
fn put_points(
    store: &StateStore,
    keys: &PrefixKeys,
    g: usize,
    first: usize,
    block: impl Fn(usize) -> Option<Vec<u8>>,
    points: impl IntoIterator<Item = (usize, Vec<u8>)>,
) -> usize {
    let mut lost: Option<usize> = None;
    let (mut stored, mut skipped) = (0, 0);
    for (pos, manifest) in points {
        let nblocks = pos / g;
        if lost.is_some_and(|b| nblocks > b) {
            skipped += 1;
            continue;
        }
        let mut gone = None;
        let put = store.put(keys, pos, &manifest, nblocks, |b| {
            match b.checked_sub(first).and_then(&block) {
                Some(bytes) => bytes,
                None => {
                    gone = Some(b);
                    Vec::new()
                }
            }
        });
        match (put, gone) {
            (_, Some(b)) => {
                lost = Some(b);
                skipped += 1;
            }
            (Ok(()), None) => {
                stored += 1;
                tracing::info!(
                    "state cache: stored a {pos}-token state ({} KiB manifest, {nblocks} blocks)",
                    manifest.len() >> 10
                );
            }
            (Err(e), None) => tracing::warn!("state cache: not stored at {pos}: {e}"),
        }
    }
    if let Some(b) = lost {
        tracing::warn!(
            "state cache: block {b} left the store after the rows were copied; {skipped} states not stored"
        );
    }
    stored
}

/// A draft head's state encoded and decoded again, for the round-trip test.
#[cfg(test)]
pub(crate) fn draft_round_trip(d: &DraftHeld) -> DraftHeld {
    let mut w = Writer(Vec::new());
    write_draft(&mut w, d);
    let bytes = w.seal();
    let mut r = Reader::open(&bytes).unwrap();
    let out = read_draft(&mut r).unwrap();
    r.done().unwrap();
    out
}

/// A block encoded and decoded again, for the round-trip test.
#[cfg(test)]
pub(crate) fn block_round_trip(
    rows: &[(Vec<f32>, Vec<f32>)],
    layout: &Layout,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let pairs: Vec<(&[f32], &[f32])> = rows.iter().map(|(a, b)| (&a[..], &b[..])).collect();
    decode_block(&encode_block(&pairs, layout), layout).unwrap()
}

/// The manifest of `point`, under an identity of zeros, for the tests.
#[cfg(test)]
pub(crate) fn manifest_bytes(point: &Point, layout: &Layout) -> Vec<u8> {
    encode_manifest(&[0u8; 32], layout, point)
}

/// Makes the manifest `bytes` and the encoded `blocks` of the positions of `tokens` the state of
/// `model`, with the checks a restore from the store makes, for the tests.
#[cfg(test)]
pub(crate) fn restore_from_bytes(
    model: &mut GenericHeteroTransformer,
    bytes: &[u8],
    blocks: &[Vec<u8>],
    layout: &Layout,
    tokens: &[u32],
) -> AnyResult<()> {
    let point = decode_manifest(bytes, &[0u8; 32], layout)?;
    if blocks.len() != point.pos / layout.block_tokens {
        bail!(
            "state cache: {} blocks for a {}-token state",
            blocks.len(),
            point.pos
        );
    }
    let rows = blocks
        .iter()
        .map(|b| decode_block(b, layout))
        .collect::<AnyResult<Vec<_>>>()?;
    model
        .restore_point(&point, &rows, tokens)
        .map_err(|e| anyhow!("{e}"))
}

#[cfg(test)]
mod put_points_tests {
    use crate::inference::cache::state_disk::StateStore;

    /// A block before the copied ones that left the store stops the points that need it, and
    /// the points before them are stored.
    #[test]
    fn a_block_that_left_the_store_stops_only_the_points_that_need_it() {
        let store = StateStore::in_memory(1 << 20, 8);
        let scope = [3u8; 32];
        let t: Vec<u32> = (0..48).collect();
        let keys = store.keys(&scope, &t);
        // Block 0 is on disk, block 1 is not, and the copy starts at block 2.
        store.put(&keys, 8, b"m", 1, |_| vec![1u8; 10]).unwrap();
        let blocks = vec![vec![2u8; 10]; 4];
        let points = [12, 16, 24, 40].map(|pos| (pos, b"m".to_vec()));
        assert_eq!(
            super::put_points(&store, &keys, 8, 2, |i| blocks.get(i).cloned(), points),
            1
        );
        let lens: Vec<usize> = store.candidates(&keys, 48).iter().map(|e| e.len).collect();
        assert_eq!(lens, vec![12, 8]);
        assert_eq!(store.block_count(), 1);
    }
}

#[cfg(test)]
mod in_memory_room_tests {
    /// The tiles of a restore cover every position once, in order, within the tile, and none
    /// holds 1 position of a longer run.
    #[test]
    fn restore_tiles_cover_the_positions_in_runs_of_2_or_more() {
        for n in 0..40 {
            for tile in 1..9 {
                let tiles = super::position_tiles(n, tile);
                let flat: Vec<usize> = tiles.iter().flat_map(|r| r.clone()).collect();
                assert_eq!(flat, (0..n).collect::<Vec<_>>(), "{n} by {tile}");
                for r in &tiles {
                    assert!(n < 2 || r.len() >= 2, "{n} by {tile}: {r:?}");
                    assert!(r.len() <= tile.max(3), "{n} by {tile}: {r:?}");
                }
            }
        }
    }

    /// A write to a store in host memory needs 3 times the state, and is skipped past that.
    #[test]
    fn a_state_is_kept_in_memory_only_within_the_room() {
        assert!(super::fits_in_memory(100, 300));
        assert!(!super::fits_in_memory(101, 300));
        assert!(!super::fits_in_memory(1, 0));
        assert!(!super::fits_in_memory(u64::MAX, u64::MAX - 1));
    }
}
