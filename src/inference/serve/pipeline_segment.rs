//! The boundary of a generic transformer's segments on the wire.
//!
//! A segment hands the next one the residual stream after its last layer, as the binary frame
//! `distributed::wire` defines, and the last segment answers with the logits of the final token.
//! A prefill chunk and a decode step are the same message: only the token count in the shape
//! differs. Each segment keeps the KV cache of its own layers, so what the head learns about a
//! sequence (a new prompt, a cache cut back) reaches the others as the position it names.
//!
//! Every frame names its sequence.
//! A segment keeps a KV cache per sequence: its layers hold the caches of one, and the caches of
//! the others wait beside them until a frame of theirs comes.
//! A sequence a segment has not seen starts there with its first frame.
//! A segment without the room for it, or whose model holds 1 sequence, answers that it waits.
//!
//! Frames, by what they carry:
//!  - boundary: `layer_id` is the position of the first token, the shape is `[1, tokens, hidden]`
//!    and the dtype is the stream's own; the answer is `[1, vocab]` f32 logits. With the top
//!    bit of `layer_id` set (a verify) the answer holds the logits of every token,
//!    `[1, tokens, vocab]`;
//!  - cut: `layer_id` is the length the KV caches are cut back to, one `Q8` byte carries the
//!    operation; the answer is an empty `Q8` frame;
//!  - end: one `Q8` byte; every segment drops the caches of the sequence, and the answer is an
//!    empty `Q8` frame;
//!  - adapters: the operation byte then, for each adapter the request selects, its name's byte
//!    length as 4 little-endian bytes, the name and its strength as 4 little-endian f32 bytes;
//!    every segment applies the selection to its own layers and hands the frame on, and the last
//!    answers with an empty `Q8` frame;
//!  - failure: a non-empty `Q8` answer, whose bytes are the message. Its `layer_id` is
//!    [`WAIT`] when the sequence found no room on a segment.
//!
//! A segment hands a frame on and takes the next one without waiting for the answer.
//! The answers come back from the last segment through every segment, in the order of the
//! frames, so each segment works on a frame of its own at once.
//! A segment that fails a frame hands on, in its place, a frame that carries the failure.
//! The last segment answers it with the failure.
//!
//! A prompt read in chunks streams them: every chunk but the last has bit 30 of `layer_id` set.
//! Such a chunk gets no answer. The last chunk is a boundary as above, and its answer carries
//! the failure of any chunk of the prompt. The chunks of a prompt follow each other on the link
//! in order, each starting where the one before it ended.
//!
//! A Sinkhorn wide-residual model crosses a cut with more than its residual:
//!  - wide boundary: a `Q8` frame, the operation byte then the bytes of a `WideBoundary`.
//!    `layer_id` holds only the bit that asks for every token's logits.
//!    The answer is a boundary's answer.
//!  - wide cut: the cut's byte, then the bytes of a `WideSettle` when the cut keeps part of a
//!    verify.
//!  - PLE boundary: a `Q8` frame, the operation byte then the bytes of the hidden state
//!    (`[1, tokens, hidden]` f32) then the bytes of the per-layer inputs of the layers after
//!    the sender (`[1, tokens, layers_after, ple_dim]` f32). `layer_id` carries the position
//!    bits as a boundary's, and the optional ALL_ROWS bit. An interior segment takes the
//!    per-layer inputs of its own layers and hands on the rest; the last segment uses its own.
//!    The answer is a boundary's answer.
//!  - positioned boundary: a `Q8` frame, the operation byte then the bytes of the hidden state
//!    (`[1, tokens, hidden]` f32) then the M-RoPE position `(t, h, w)` of every row as 3 i32.
//!    `layer_id` carries the position bits as a boundary's. Every segment rotates its rows at
//!    those positions and hands the frame on with its own hidden state.
//!    The answer is a boundary's answer.
//!
//! A boundary can cross in a form narrower than the stage computed it:
//!  - narrowed boundary: a `Q8` frame, the operation byte, the form's tag, the dtype the stage
//!    computed, 1 when the narrowing must be exact, the tokens and the hidden width as 2 u32,
//!    then the rows in the form. `layer_id` carries the bits of a boundary's.
//!    Every segment reads the rows back in the dtype named and hands its own rows on in the
//!    same form. A form that cannot hold a segment's rows gives way to the next wider one.
//!    The answer is a boundary's answer.
//!  - probe: a `Q8` frame, the operation byte, the count of segments it crossed as a u32, then
//!    bytes that only time the link. Every segment adds 1 to the count and hands the frame on.
//!    The last answers a `Q8` frame of the count, its `layer_id` [`PROBED`].
//!    A segment of a build without narrowed forms answers the probe with a failure, and the
//!    head then sends every boundary as computed.

use crate::distributed::cluster_link::WireStream;
use crate::distributed::wire::{read_frame, write_frame, FrameHeader, WireDType};
use crate::distributed::wire_link::WireLink;
use crate::inference::engine::llm_engine::{Fidelity, QualityLevel};
use crate::inference::generic_transformer::wide_pipeline::{WideBoundary, WideSettle};
use crate::inference::generic_transformer::{GenericHeteroTransformer, Refusal, Sequences};
use crate::tensor::{DType, Device, Tensor};
use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Write};
use std::net::{Shutdown, SocketAddr, TcpListener};
use std::time::{Duration, Instant};

/// The operation of a `Q8` frame that cuts the KV caches back.
const OP_CUT: u8 = 1;

/// The operation of a `Q8` frame that carries a wide boundary.
const OP_WIDE: u8 = 2;

/// The operation of a `Q8` frame that ends a sequence.
const OP_END: u8 = 3;

/// The operation of a `Q8` frame that carries the failure of a frame to the last segment.
/// The bytes after it are the message, and its `layer_id` is the answer's.
const OP_FAIL: u8 = 4;

/// The operation of a `Q8` frame that carries the adapters a request selects.
/// The bytes after it are the selection, and every segment applies it to its own layers.
const OP_ADAPTERS: u8 = 5;

/// The operation of a `Q8` frame that carries a PLE boundary: the hidden state and the
/// per-layer inputs of the layers after the segment that sent it. The bytes after the
/// operation byte are the hidden state's f32 values, then the per-layer inputs' f32 values
/// flattened over `[tokens, layers, ple_dim]`. The frame's `shape` holds the hidden state's
/// own shape `[1, tokens, hidden]`; the model's `ple_dim` and the layers after the segment
/// give the rest of the dimensions.
const OP_PLE: u8 = 6;

/// The operation of a `Q8` frame that carries a positioned boundary: the hidden state and the
/// M-RoPE position of each of its rows, which a spliced image gives the rows of a prompt.
const OP_POSITIONED: u8 = 7;

/// The operation of a `Q8` frame that carries a boundary in a narrowed form.
const OP_NARROW: u8 = 8;

/// The operation of a `Q8` frame that times the link and counts the segments it crosses.
const OP_PROBE: u8 = 9;

/// The `layer_id` of the answer to a probe. No failure carries it.
const PROBED: u32 = u32::MAX;

/// The bytes of a probe before the bytes that time the link: the operation and the count.
const PROBE_PREFIX: usize = 5;

/// The bytes of a narrowed boundary before its rows: the operation, the form's tag, the
/// dtype, the exact flag, the tokens and the width.
const NARROW_PREFIX: usize = 12;

/// The bit of a boundary's `layer_id` that asks for the logits of every token.
const ALL_ROWS: u32 = 1 << 31;

/// The bit of a boundary's `layer_id` that says more chunks of the prompt follow.
const MORE: u32 = 1 << 30;

/// The `layer_id` of a failure that says the sequence waits for room on a segment.
const WAIT: u32 = 1;

fn invalid(msg: impl Into<String>) -> crate::tensor::Error {
    crate::tensor::Error::msg(msg.into())
}

/// The selection of adapters an `OP_ADAPTERS` frame carries, after its operation byte: each
/// name's byte length as 4 little-endian bytes, the name, then its strength as 4 little-endian
/// f32 bytes.
fn encode_selection(wanted: &[(String, f32)]) -> crate::tensor::Result<Vec<u8>> {
    let mut bytes = vec![OP_ADAPTERS];
    for (name, strength) in wanted {
        let width = u32::try_from(name.len()).map_err(|_| invalid("an adapter name above u32"))?;
        bytes.extend(width.to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(strength.to_bits().to_le_bytes());
    }
    Ok(bytes)
}

/// The selection an `OP_ADAPTERS` frame carries, after its operation byte.
fn decode_selection(bytes: &[u8]) -> crate::tensor::Result<Vec<(String, f32)>> {
    let mut wanted: Vec<(String, f32)> = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let rest = &bytes[at..];
        if rest.len() < 4 {
            return Err(invalid("an adapter name length is cut"));
        }
        let width = usize::try_from(u32::from_le_bytes(rest[..4].try_into().expect("a length")));
        let width = width.map_err(|_| invalid("an adapter name length above usize"))?;
        if rest.len() < width + 8 {
            return Err(invalid("an adapter selection is cut"));
        }
        let name = String::from_utf8(rest[4..4 + width].to_vec())
            .map_err(|_| invalid("an adapter name is not text"))?;
        let strength = f32::from_bits(u32::from_le_bytes(
            rest[4 + width..8 + width].try_into().expect("a strength"),
        ));
        wanted.push((name, strength));
        at += 8 + width;
    }
    Ok(wanted)
}

/// A tensor of the dtypes a residual stream or logits take, as a frame's parts.
fn to_frame(t: &Tensor) -> crate::tensor::Result<(WireDType, Vec<u32>, Vec<u8>)> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    let shape = t.dims().iter().map(|&d| d as u32).collect();
    let flat = t.flatten_all()?;
    let (dtype, bytes) = match t.dtype() {
        // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans, or a
        // verify window.
        DType::F32 => (
            WireDType::F32,
            flat.to_vec1::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        // MEMORY: bounded by 1 forward's rows, as above.
        DType::F16 => (
            WireDType::F16,
            flat.to_vec1::<half::f16>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        // MEMORY: bounded by 1 forward's rows, as above.
        DType::BF16 => (
            WireDType::BF16,
            flat.to_vec1::<half::bf16>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        other => return Err(invalid(format!("a {other:?} tensor has no frame dtype"))),
    };
    Ok((dtype, shape, bytes))
}

/// The tensor a frame carries, on the host.
fn from_frame(h: &FrameHeader, bytes: &[u8]) -> crate::tensor::Result<Tensor> {
    let dims: Vec<usize> = h.shape.iter().map(|&d| d as usize).collect();
    macro_rules! tensor_of {
        ($ty:ty, $w:expr) => {{
            let v: Vec<$ty> = bytes
                .chunks_exact($w)
                .map(|c| <$ty>::from_le_bytes(c.try_into().expect("a chunk of the width")))
                .collect();
            Tensor::from_vec(v, dims.as_slice(), &Device::Cpu)
        }};
    }
    match h.dtype {
        WireDType::F32 => tensor_of!(f32, 4),
        WireDType::F16 => tensor_of!(half::f16, 2),
        WireDType::BF16 => tensor_of!(half::bf16, 2),
        WireDType::Q8 => Err(invalid("a Q8 frame carries no tensor")),
    }
}

/// `index_pos` as the position bits of a boundary's `layer_id`.
fn position(index_pos: usize) -> crate::tensor::Result<u32> {
    u32::try_from(index_pos)
        .ok()
        .filter(|p| p & (ALL_ROWS | MORE) == 0)
        .ok_or_else(|| invalid("position above 2^30"))
}

/// The operation byte `op`, the shape of `hidden` as two u32 LE values (tokens, hidden width)
/// and its f32 values: the start of a PLE or a positioned boundary frame.
fn encode_hidden_payload(op: u8, hidden: &Tensor) -> crate::tensor::Result<Vec<u8>> {
    let h = hidden
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let (_, tokens, width) = h.dims3()?;
    let dim =
        |n: usize| u32::try_from(n).map_err(|_| invalid("pipeline segment: boundary too wide"));
    let mut bytes = vec![op];
    bytes.extend(dim(tokens)?.to_le_bytes());
    bytes.extend(dim(width)?.to_le_bytes());
    // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
    for v in h.flatten_all()?.to_vec1::<f32>()? {
        bytes.extend(v.to_le_bytes());
    }
    Ok(bytes)
}

/// The f32 LE values of `bytes` as a host tensor of `shape`.
fn f32_tensor(bytes: &[u8], shape: Vec<usize>) -> crate::tensor::Result<Tensor> {
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Tensor::from_vec(values, shape, &Device::Cpu)
}

/// The hidden state at the start of a PLE or a positioned boundary frame, on the host, and
/// the bytes after it.
/// A payload shorter than the shape it names is an error.
fn decode_hidden_payload(payload: &[u8]) -> crate::tensor::Result<(Tensor, &[u8])> {
    let short = || invalid("pipeline segment: boundary frame too short");
    let word = |at: usize| -> crate::tensor::Result<usize> {
        let b = payload.get(at..at + 4).ok_or_else(short)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let (tokens, width) = (word(1)?, word(5)?);
    // A byte count past `usize` is short.
    let hidden_end = tokens
        .checked_mul(width)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(9))
        .ok_or_else(short)?;
    let hidden = f32_tensor(
        payload.get(9..hidden_end).ok_or_else(short)?,
        vec![1, tokens, width],
    )?;
    Ok((hidden, &payload[hidden_end..]))
}

/// The bytes of a PLE boundary frame: the start of [`encode_hidden_payload`], then the
/// per-layer inputs' f32 values flattened over `[tokens, layers_after, ple_dim]`.
fn encode_ple_payload(hidden: &Tensor, ple: Vec<Tensor>) -> crate::tensor::Result<Vec<u8>> {
    let mut bytes = encode_hidden_payload(OP_PLE, hidden)?;
    for t in ple {
        // MEMORY: bounded by 1 forward's rows: the per-layer inputs of 1 prompt chunk.
        for v in t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()? {
            bytes.extend(v.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// The hidden state and the per-layer inputs of a PLE boundary frame, on the host.
/// The tokens and the hidden width are read from the payload; `ple_dim` is the model's width.
/// A payload whose length does not match those shapes is an error.
fn decode_ple_payload(
    payload: &[u8],
    ple_dim: usize,
) -> crate::tensor::Result<(Tensor, Vec<Tensor>)> {
    let (hidden, rest) = decode_hidden_payload(payload)?;
    let tokens = hidden.dim(1)?;
    let per_layer = tokens
        .checked_mul(ple_dim)
        .and_then(|n| n.checked_mul(4))
        .unwrap_or(0);
    if per_layer == 0 || !rest.len().is_multiple_of(per_layer) {
        return Err(invalid(
            "pipeline segment: PLE boundary inputs do not fill whole layers",
        ));
    }
    let ple = rest
        .chunks_exact(per_layer)
        .map(|layer| f32_tensor(layer, vec![1, tokens, ple_dim]))
        .collect::<crate::tensor::Result<Vec<_>>>()?;
    Ok((hidden, ple))
}

/// The bytes of a positioned boundary frame: the start of [`encode_hidden_payload`], then the
/// M-RoPE position `(t, h, w)` of each row of `hidden` as 3 i32 LE values.
fn encode_positioned_payload(hidden: &Tensor, pos: &[[i32; 3]]) -> crate::tensor::Result<Vec<u8>> {
    if pos.len() != hidden.dim(1)? {
        return Err(invalid(format!(
            "pipeline segment: {} positions for {} rows",
            pos.len(),
            hidden.dim(1)?
        )));
    }
    let mut bytes = encode_hidden_payload(OP_POSITIONED, hidden)?;
    for v in pos.iter().flatten() {
        bytes.extend(v.to_le_bytes());
    }
    Ok(bytes)
}

/// The hidden state and the M-RoPE position of each of its rows of a positioned boundary
/// frame, on the host.
/// A payload that does not hold one position per row is an error.
fn decode_positioned_payload(payload: &[u8]) -> crate::tensor::Result<(Tensor, Vec<[i32; 3]>)> {
    let (hidden, rest) = decode_hidden_payload(payload)?;
    if hidden.dim(1)?.checked_mul(12) != Some(rest.len()) {
        return Err(invalid(
            "pipeline segment: a positioned boundary holds one position per row",
        ));
    }
    let pos = rest
        .chunks_exact(12)
        .map(|r| {
            let axis = |k: usize| i32::from_le_bytes([r[k], r[k + 1], r[k + 2], r[k + 3]]);
            [axis(0), axis(4), axis(8)]
        })
        .collect();
    Ok((hidden, pos))
}

/// A form the rows of a boundary cross a cut in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// The dtype the stage computed the rows in.
    AsComputed,
    /// 16 bits a value: F16 when every finite value stays finite in it, else BF16.
    Half,
    /// 1 signed byte a value and 1 f32 scale a row.
    /// The scale is the row's largest magnitude over the largest signed byte, `i8::MAX`.
    /// Each value rounds to its nearest multiple of the scale.
    Int8,
}

/// The tag of a narrowed boundary in F16.
const TAG_F16: u8 = 1;

/// The tag of a narrowed boundary in BF16.
const TAG_BF16: u8 = 2;

/// The tag of a narrowed boundary in signed bytes with a scale per row.
const TAG_INT8: u8 = 3;

impl Form {
    /// The form as the log names it.
    pub fn name(self) -> &'static str {
        match self {
            Form::AsComputed => "as computed",
            Form::Half => "16 bits",
            Form::Int8 => "8 bits",
        }
    }

    /// Whether the form may change a value: any form narrower than the stage computed, unless
    /// the narrowing must be `exact`.
    pub fn lossy(self, exact: bool) -> bool {
        self != Form::AsComputed && !exact
    }

    /// The next wider form, `None` for the form the stage computed.
    fn wider(self) -> Option<Form> {
        match self {
            Form::AsComputed => None,
            Form::Half => Some(Form::AsComputed),
            Form::Int8 => Some(Form::Half),
        }
    }

    /// The bytes of `rows` rows of `width` values the stage computed in `computed` bytes each.
    pub fn bytes(self, rows: usize, width: usize, computed: usize) -> usize {
        match self {
            Form::AsComputed => rows * width * computed,
            Form::Half => rows * width * computed.min(2),
            Form::Int8 => rows * (width + 4),
        }
    }
}

/// The forms `fidelity` lets a boundary cross in, widest first, and whether a narrowing must
/// give back every value exactly.
///
/// `reference` keeps every value.
/// `balanced` takes 16 bits.
/// `fast` takes 8 bits.
pub fn allowed_forms(fidelity: Fidelity) -> (&'static [Form], bool) {
    match fidelity {
        Fidelity::Reference => (&[Form::AsComputed, Form::Half], true),
        Fidelity::Balanced => (&[Form::AsComputed, Form::Half], false),
        Fidelity::Fast => (&[Form::AsComputed, Form::Half, Form::Int8], false),
    }
}

/// The level whose budget in the quality harness bounds what the lossy forms `fidelity`
/// allows may change in the answers.
///
/// `reference` takes no lossy form.
/// `balanced` takes 1 times the model's noise.
/// `fast` takes the multiple of the noise the harness gives it.
pub fn boundary_quality(fidelity: Fidelity) -> QualityLevel {
    match fidelity {
        Fidelity::Reference => QualityLevel::Exact,
        Fidelity::Balanced => QualityLevel::Balanced,
        Fidelity::Fast => QualityLevel::Fast,
    }
}

/// What the links of a pipeline carry, as the head timed them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkSpeed {
    /// The seconds 1 byte takes to cross 1 cut.
    pub secs_per_byte: f64,
    /// The seconds the smallest frame takes through every cut and back.
    pub latency_secs: f64,
    /// The cuts a boundary crosses.
    pub cuts: usize,
}

impl LinkSpeed {
    /// The speed a probe of `extra` bytes more than the smallest one gives, from the fastest
    /// round trip of each and the cuts they crossed.
    ///
    /// A frame takes a fixed latency plus its bytes over the bandwidth.
    /// The difference of the 2 times over `extra` is the time of a byte through every cut.
    /// Each cut takes its share of it.
    fn of_probes(small: Duration, large: Duration, extra: usize, cuts: usize) -> Self {
        let span = large.saturating_sub(small).as_secs_f64();
        Self {
            secs_per_byte: span / extra.max(1) as f64 / cuts.max(1) as f64,
            latency_secs: small.as_secs_f64(),
            cuts,
        }
    }
}

/// The form a boundary of `rows` rows of `width` values, computed in `computed` bytes each,
/// crosses in after `compute` spent in the stage's layers.
///
/// It is the widest of `forms`, widest first, whose bytes cross 1 cut of `speed` within
/// `compute`.
/// When none does, it is the narrowest of `forms`.
/// No form leaves the rows as computed.
pub fn choose_form(
    forms: &[Form],
    speed: &LinkSpeed,
    rows: usize,
    width: usize,
    computed: usize,
    compute: Duration,
) -> Form {
    let budget = compute.as_secs_f64();
    forms
        .iter()
        .copied()
        .find(|f| f.bytes(rows, width, computed) as f64 * speed.secs_per_byte <= budget)
        .or(forms.last().copied())
        .unwrap_or(Form::AsComputed)
}

/// The wire dtype of a tensor's dtype, `None` for a dtype no frame carries.
fn wire_dtype(dtype: DType) -> Option<WireDType> {
    match dtype {
        DType::F32 => Some(WireDType::F32),
        DType::F16 => Some(WireDType::F16),
        DType::BF16 => Some(WireDType::BF16),
        _ => None,
    }
}

/// The 16-bit encoding of `values` as its tag and its bytes, `None` when no 16-bit form
/// holds them.
///
/// F16 keeps more bits of each value, and is taken when every finite value stays finite.
/// BF16 keeps the range of F32.
/// With `exact`, a form is taken only when each value reads back with the same bits.
fn encode_half(values: &[f32], exact: bool) -> Option<(u8, Vec<u8>)> {
    let f16_fits = values.iter().all(|&v| {
        let h = half::f16::from_f32(v);
        match exact {
            true => h.to_f32().to_bits() == v.to_bits(),
            false => h.is_finite() || !v.is_finite(),
        }
    });
    if f16_fits {
        // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
        let bytes = values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        return Some((TAG_F16, bytes));
    }
    let bf16_fits = !exact
        || values
            .iter()
            .all(|&v| half::bf16::from_f32(v).to_f32().to_bits() == v.to_bits());
    if !bf16_fits {
        return None;
    }
    // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
    let bytes = values
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect();
    Some((TAG_BF16, bytes))
}

/// The 8-bit encoding of `values`, in rows of `width`: each row's scale as f32, then its
/// signed bytes.
/// `None` when a row holds a value that is not finite.
fn encode_int8(values: &[f32], width: usize) -> Option<Vec<u8>> {
    let width = width.max(1);
    let rows = values.len() / width;
    // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
    let mut bytes = Vec::with_capacity(Form::Int8.bytes(rows, width, 4));
    for row in values.chunks_exact(width) {
        let top = row.iter().fold(0f32, |a, v| a.max(v.abs()));
        if !top.is_finite() {
            return None;
        }
        let top_byte = f32::from(i8::MAX);
        let scale = top / top_byte;
        bytes.extend(scale.to_le_bytes());
        for &v in row {
            let q = match scale > 0.0 {
                true => (v / scale).round().clamp(-top_byte, top_byte) as i8,
                false => 0,
            };
            bytes.extend(q.to_le_bytes());
        }
    }
    Some(bytes)
}

/// The bytes of a narrowed boundary frame of `hidden`, `[1, tokens, width]`, in `form`.
///
/// `None` when `form` is not narrower than the dtype computed.
/// `None` when `form` cannot hold the rows: a value out of its range, or a narrowing that
/// `exact` asks to be exact and is not.
fn encode_narrow(
    hidden: &Tensor,
    form: Form,
    exact: bool,
) -> crate::tensor::Result<Option<Vec<u8>>> {
    let Some(dtype) = wire_dtype(hidden.dtype()) else {
        return Ok(None);
    };
    let narrows = match form {
        Form::AsComputed => false,
        Form::Half => dtype == WireDType::F32,
        Form::Int8 => !exact,
    };
    if !narrows {
        return Ok(None);
    }
    let (_, tokens, width) = hidden.dims3()?;
    let h = hidden.to_device(&Device::Cpu)?.contiguous()?;
    // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
    let values = h.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let encoded = match form {
        Form::Half => encode_half(&values, exact),
        _ => encode_int8(&values, width).map(|b| (TAG_INT8, b)),
    };
    let Some((tag, rows)) = encoded else {
        return Ok(None);
    };
    let dim =
        |n: usize| u32::try_from(n).map_err(|_| invalid("pipeline segment: boundary too wide"));
    // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
    let mut bytes = Vec::with_capacity(NARROW_PREFIX + rows.len());
    bytes.extend([OP_NARROW, tag, dtype as u8, u8::from(exact)]);
    bytes.extend(dim(tokens)?.to_le_bytes());
    bytes.extend(dim(width)?.to_le_bytes());
    bytes.extend(rows);
    Ok(Some(bytes))
}

/// The rows of a narrowed boundary frame on the host, in the dtype the stage computed them,
/// with the form they crossed in and whether it had to be exact.
/// A payload whose length does not match its shape and its form is an error.
fn decode_narrow(payload: &[u8]) -> crate::tensor::Result<(Tensor, Form, bool)> {
    let short = || invalid("pipeline segment: narrowed boundary does not match its shape");
    let head = payload.get(..NARROW_PREFIX).ok_or_else(short)?;
    let word = |at: usize| {
        u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as usize
    };
    let (tokens, width) = (word(4), word(8));
    let rows = &payload[NARROW_PREFIX..];
    let values = tokens.checked_mul(width).ok_or_else(short)?;
    let (form, f32s): (Form, Vec<f32>) = match head[1] {
        TAG_F16 | TAG_BF16 => {
            if values.checked_mul(2) != Some(rows.len()) {
                return Err(short());
            }
            let read = |c: &[u8]| match head[1] {
                TAG_F16 => half::f16::from_le_bytes([c[0], c[1]]).to_f32(),
                _ => half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
            };
            // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
            (Form::Half, rows.chunks_exact(2).map(read).collect())
        }
        TAG_INT8 => {
            let row_bytes = width.checked_add(4).ok_or_else(short)?;
            if width == 0 || tokens.checked_mul(row_bytes) != Some(rows.len()) {
                return Err(short());
            }
            // MEMORY: bounded by 1 forward's rows: a prompt chunk the prefill sizing plans.
            let mut out = Vec::with_capacity(values);
            for row in rows.chunks_exact(row_bytes) {
                let scale = f32::from_le_bytes([row[0], row[1], row[2], row[3]]);
                out.extend(row[4..].iter().map(|&q| f32::from(q as i8) * scale));
            }
            (Form::Int8, out)
        }
        other => {
            return Err(invalid(format!(
                "pipeline segment: unknown boundary form {other}"
            )))
        }
    };
    let dtype = match head[2] {
        t if t == WireDType::F32 as u8 => DType::F32,
        t if t == WireDType::F16 as u8 => DType::F16,
        t if t == WireDType::BF16 as u8 => DType::BF16,
        other => {
            return Err(invalid(format!(
                "pipeline segment: unknown boundary dtype {other}"
            )))
        }
    };
    let hidden = Tensor::from_vec(f32s, vec![1, tokens, width], &Device::Cpu)?.to_dtype(dtype)?;
    Ok((hidden, form, head[3] != 0))
}

/// `hidden` as a frame's parts in `form`, or in the first wider form that holds its rows.
/// The form the stage computed holds every row.
fn narrowed_frame(
    hidden: &Tensor,
    form: Form,
    exact: bool,
) -> crate::tensor::Result<(WireDType, Vec<u32>, Vec<u8>)> {
    let mut at = Some(form);
    while let Some(f) = at {
        if let Some(bytes) = encode_narrow(hidden, f, exact)? {
            let len = u32::try_from(bytes.len()).map_err(|_| invalid("boundary above u32"))?;
            return Ok((WireDType::Q8, vec![len], bytes));
        }
        at = f.wider();
    }
    to_frame(hidden)
}

/// How a head narrows its boundaries: the forms it may send, the link it timed, and whether a
/// narrowing must give back every value.
#[derive(Debug, Clone)]
pub struct Narrowing {
    /// Widest first.
    forms: Vec<Form>,
    exact: bool,
    speed: LinkSpeed,
}

/// What comes back to the head for a frame, as a frame's parts.
struct Reply {
    layer_id: u32,
    dtype: WireDType,
    shape: Vec<u32>,
    bytes: Vec<u8>,
}

impl Reply {
    fn of(dtype: WireDType, shape: Vec<u32>, bytes: Vec<u8>) -> Self {
        Self {
            layer_id: 0,
            dtype,
            shape,
            bytes,
        }
    }

    /// The empty answer of a cut or an end.
    fn done() -> Self {
        Self::of(WireDType::Q8, vec![0], Vec::new())
    }

    fn failure(msg: &str) -> Self {
        let bytes = msg.as_bytes().to_vec();
        Self::of(WireDType::Q8, vec![bytes.len() as u32], bytes)
    }

    /// The failure of a frame whose sequence waits for room.
    fn wait(msg: &str) -> Self {
        Self {
            layer_id: WAIT,
            ..Self::failure(msg)
        }
    }
}

/// Tell the segment listening at `addr` that no head will come: it ends when the connection
/// closes, as it does when a head hangs up, and frees what it holds.
/// With a cluster secret, the connection proves it first, as a head's does.
pub fn release_segment(addr: SocketAddr) {
    drop(crate::distributed::cluster_auth::connect_wire(addr));
}

/// What the pipeline answered a boundary with.
pub enum Logits {
    /// The logits of the last token, or of every token for a verify.
    Ready(Tensor),
    /// The sequence found no room on a segment, for this reason, and holds nothing there.
    Wait(String),
}

/// The head's end of the link to the segment after it.
///
/// Every frame it sends names the sequence [`Self::set_sequence`] chose last, 0 at the start.
pub struct SegmentLink {
    link: WireLink,
    sequence: u32,
    /// How boundaries narrow, `None` while every boundary crosses as computed.
    narrowing: Option<Narrowing>,
}

impl SegmentLink {
    /// With a cluster secret, the link proves it to the segment before any frame.
    pub fn connect(addr: SocketAddr) -> std::io::Result<Self> {
        Ok(Self {
            link: WireLink::from_stream(crate::distributed::cluster_auth::connect_wire(addr)?)?,
            sequence: 0,
            narrowing: None,
        })
    }

    /// The sequence the frames sent from now on belong to.
    pub fn set_sequence(&mut self, sequence: u32) {
        self.sequence = sequence;
    }

    /// Time the link with probes of 0 and `bytes` bytes to time, and count its cuts.
    ///
    /// Each size is sent in rounds, and a round that times neither faster than before ends
    /// the probe.
    /// The fastest time of each size gives the speed.
    /// `None` when a segment does not read narrowed boundaries.
    pub fn measure(&mut self, bytes: usize) -> crate::tensor::Result<Option<LinkSpeed>> {
        let small = [OP_PROBE, 0, 0, 0, 0];
        // MEMORY: bounded by 1 prompt chunk's boundary, the largest frame a head sends.
        let mut large = vec![0u8; PROBE_PREFIX + bytes];
        large[0] = OP_PROBE;
        let mut best = [Duration::MAX; 2];
        let mut cuts = 0;
        loop {
            let mut faster = false;
            for (k, probe) in [&small[..], &large[..]].into_iter().enumerate() {
                let started = Instant::now();
                let Some(counted) = self.probe(probe)? else {
                    return Ok(None);
                };
                let took = started.elapsed();
                cuts = counted;
                if took < best[k] {
                    best[k] = took;
                    faster = true;
                }
            }
            if !faster {
                break;
            }
        }
        Ok(Some(LinkSpeed::of_probes(best[0], best[1], bytes, cuts)))
    }

    /// The cuts the probe `bytes` crossed, `None` when a segment answered it with a failure.
    fn probe(&mut self, bytes: &[u8]) -> crate::tensor::Result<Option<usize>> {
        let shape = vec![u32::try_from(bytes.len()).map_err(|_| invalid("probe above u32"))?];
        let (h, payload) = self
            .link
            .request(self.sequence, 0, WireDType::Q8, shape, bytes)
            .map_err(link_error)?;
        match (h.dtype, h.layer_id, payload.len()) {
            (WireDType::Q8, PROBED, 4) => {
                let cuts = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                Ok(Some(cuts as usize))
            }
            _ => Ok(None),
        }
    }

    /// Send the boundaries from now on in the narrowest of `forms`, widest first, that
    /// `speed` needs.
    /// With `exact`, a narrowing that changes a value gives way to the next wider form.
    pub fn narrow_on(&mut self, forms: &[Form], exact: bool, speed: LinkSpeed) {
        self.narrowing = Some(Narrowing {
            // MEMORY: bounded by the forms of a boundary.
            forms: forms.to_vec(),
            exact,
            speed,
        });
    }

    /// Send every boundary from now on in the form the stage computed, and return how they
    /// narrowed before.
    pub fn as_computed(&mut self) -> Option<Narrowing> {
        self.narrowing.take()
    }

    /// Narrow the boundaries from now on as `narrowing` says, as computed for `None`.
    pub fn narrow_as(&mut self, narrowing: Option<Narrowing>) {
        self.narrowing = narrowing;
    }

    /// The forms the boundaries may cross in, widest first, and whether a narrowing must be
    /// exact; `None` while every boundary crosses as computed.
    pub fn narrowed_forms(&self) -> Option<(&[Form], bool)> {
        self.narrowing.as_ref().map(|n| (&n.forms[..], n.exact))
    }

    /// `hidden` as a boundary frame's parts, in the form its link needs after `compute`.
    fn boundary_frame(
        &self,
        hidden: &Tensor,
        compute: Duration,
    ) -> crate::tensor::Result<(WireDType, Vec<u32>, Vec<u8>)> {
        let Some(n) = &self.narrowing else {
            return to_frame(hidden);
        };
        let (_, rows, width) = hidden.dims3()?;
        let computed = hidden.dtype().size_in_bytes();
        let form = choose_form(&n.forms, &n.speed, rows, width, computed, compute);
        narrowed_frame(hidden, form, n.exact)
    }

    /// Hand `hidden`, the boundary of the tokens that start at `index_pos`, to the next
    /// segment and return the logits of the last token, `[1, vocab]`.
    /// `compute` is the time the layers before the link took for it.
    pub fn boundary(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
        compute: Duration,
    ) -> crate::tensor::Result<Tensor> {
        self.post_boundary(hidden, index_pos, false, compute)?;
        self.receive_logits()?.ready()
    }

    /// [`Self::boundary`] for a verify: the logits of every token of `hidden`, `[1, tokens,
    /// vocab]`.
    pub fn boundary_all(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
        compute: Duration,
    ) -> crate::tensor::Result<Tensor> {
        self.post_boundary(hidden, index_pos, true, compute)?;
        self.receive_logits()?.ready()
    }

    /// Hand `hidden`, the boundary of the tokens that start at `index_pos`, to the next segment.
    /// [`Self::receive_logits`] reads the answer, after the answers of the frames posted before.
    /// `compute` is the time the layers before the link took for it.
    pub fn post_boundary(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
        all_rows: bool,
        compute: Duration,
    ) -> crate::tensor::Result<()> {
        let (dtype, shape, bytes) = self.boundary_frame(hidden, compute)?;
        let pos = position(index_pos)?;
        let pos = if all_rows { pos | ALL_ROWS } else { pos };
        self.link
            .post(self.sequence, pos, dtype, shape, &bytes)
            .map_err(link_error)
    }

    /// Hand `hidden` and the per-layer inputs `ple` of the layers after this segment to the next
    /// segment, as a PLE boundary frame, and await the answer.
    pub fn ple_boundary(
        &mut self,
        hidden: &Tensor,
        ple: Vec<Tensor>,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<Tensor> {
        self.post_ple_boundary(hidden, ple, index_pos, all_rows)?;
        self.receive_logits()?.ready()
    }

    /// Hand `hidden` and the per-layer inputs `ple` of the layers after this segment to the next
    /// segment as a PLE boundary frame. [`Self::receive_logits`] reads the answer, after the
    /// answers of the frames posted before.
    pub fn post_ple_boundary(
        &mut self,
        hidden: &Tensor,
        ple: Vec<Tensor>,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<()> {
        let bytes = encode_ple_payload(hidden, ple)?;
        let pos = position(index_pos)?;
        let pos = if all_rows { pos | ALL_ROWS } else { pos };
        self.link
            .post(
                self.sequence,
                pos,
                WireDType::Q8,
                vec![bytes.len() as u32],
                &bytes,
            )
            .map_err(link_error)
    }

    /// Hand `hidden`, a chunk of a prompt that is not its last, and the per-layer inputs `ple`
    /// of the layers after this segment to the next segment, with no answer awaited.
    pub fn post_ple_boundary_more(
        &mut self,
        hidden: &Tensor,
        ple: Vec<Tensor>,
        index_pos: usize,
    ) -> crate::tensor::Result<()> {
        let bytes = encode_ple_payload(hidden, ple)?;
        let pos = position(index_pos)? | MORE;
        self.link
            .send(
                self.sequence,
                pos,
                WireDType::Q8,
                vec![bytes.len() as u32],
                &bytes,
            )
            .map_err(link_error)
    }

    /// Hand `hidden` and the M-RoPE position `pos` of each of its rows to the next segment as
    /// a positioned boundary frame, the last chunk of a prompt. [`Self::receive_logits`] reads
    /// the answer, after the answers of the frames posted before.
    pub fn post_positioned_boundary(
        &mut self,
        hidden: &Tensor,
        pos: &[[i32; 3]],
        index_pos: usize,
    ) -> crate::tensor::Result<()> {
        let bytes = encode_positioned_payload(hidden, pos)?;
        let at = position(index_pos)?;
        self.link
            .post(
                self.sequence,
                at,
                WireDType::Q8,
                vec![bytes.len() as u32],
                &bytes,
            )
            .map_err(link_error)
    }

    /// Hand `hidden`, a chunk of a prompt that is not its last, and the M-RoPE position `pos` of
    /// each of its rows to the next segment, with no answer awaited.
    pub fn positioned_boundary_more(
        &mut self,
        hidden: &Tensor,
        pos: &[[i32; 3]],
        index_pos: usize,
    ) -> crate::tensor::Result<()> {
        let bytes = encode_positioned_payload(hidden, pos)?;
        let at = position(index_pos)? | MORE;
        self.link
            .send(
                self.sequence,
                at,
                WireDType::Q8,
                vec![bytes.len() as u32],
                &bytes,
            )
            .map_err(link_error)
    }

    /// Hand `hidden`, a chunk of a prompt that is not its last, to the next segment, with no
    /// answer awaited. The prompt's last chunk goes by [`Self::boundary`].
    /// `compute` is the time the layers before the link took for it.
    pub fn boundary_more(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
        compute: Duration,
    ) -> crate::tensor::Result<()> {
        let (dtype, shape, bytes) = self.boundary_frame(hidden, compute)?;
        let pos = position(index_pos)? | MORE;
        self.link
            .send(self.sequence, pos, dtype, shape, &bytes)
            .map_err(link_error)
    }

    /// The answer to the oldest boundary posted and not answered yet.
    ///
    /// A failure of the pipeline is an error.
    pub fn receive_logits(&mut self) -> crate::tensor::Result<Logits> {
        let (h, payload) = self.link.receive().map_err(link_error)?;
        if h.dtype != WireDType::Q8 {
            return from_frame(&h, &payload).map(Logits::Ready);
        }
        let msg = String::from_utf8_lossy(&payload).into_owned();
        match h.layer_id == WAIT {
            true => Ok(Logits::Wait(msg)),
            false => Err(invalid(format!("pipeline segment: {msg}"))),
        }
    }

    /// The frames posted whose answer is not read yet.
    pub fn awaited(&self) -> usize {
        self.link.awaited()
    }

    /// Hand the wide boundary `b` to the next segment and return the logits of its last token,
    /// `[1, vocab]`, or of every token with `all_rows`, `[1, tokens, vocab]`.
    pub fn wide_boundary(
        &mut self,
        b: &WideBoundary,
        all_rows: bool,
    ) -> crate::tensor::Result<Tensor> {
        self.post_wide_boundary(b, all_rows)?;
        self.receive_logits()?.ready()
    }

    /// [`Self::wide_boundary`] with the answer read by [`Self::receive_logits`].
    pub fn post_wide_boundary(
        &mut self,
        b: &WideBoundary,
        all_rows: bool,
    ) -> crate::tensor::Result<()> {
        let mut bytes = vec![OP_WIDE];
        bytes.extend(b.to_bytes()?);
        let shape = vec![u32::try_from(bytes.len()).map_err(|_| invalid("boundary above u32"))?];
        let flag = if all_rows { ALL_ROWS } else { 0 };
        self.link
            .post(self.sequence, flag, WireDType::Q8, shape, &bytes)
            .map_err(link_error)
    }

    /// [`Self::wide_boundary`] for a chunk of a prompt that is not its last, with no answer
    /// awaited.
    pub fn wide_boundary_more(&mut self, b: &WideBoundary) -> crate::tensor::Result<()> {
        let mut bytes = vec![OP_WIDE];
        bytes.extend(b.to_bytes()?);
        let shape = vec![u32::try_from(bytes.len()).map_err(|_| invalid("boundary above u32"))?];
        self.link
            .send(self.sequence, MORE, WireDType::Q8, shape, &bytes)
            .map_err(link_error)
    }

    /// Cut the KV cache of every later segment back to `new_len` positions.
    pub fn cut(&mut self, new_len: usize) -> crate::tensor::Result<()> {
        self.cut_with(new_len, None)
    }

    /// [`Self::cut`] for a wide residual: `settle` is what the band's sources before the cut
    /// left for the rows of a verify the cut keeps.
    pub fn cut_with(
        &mut self,
        new_len: usize,
        settle: Option<&WideSettle>,
    ) -> crate::tensor::Result<()> {
        let len = u32::try_from(new_len).map_err(|_| invalid("length above u32"))?;
        let mut bytes = vec![OP_CUT];
        if let Some(s) = settle {
            bytes.extend(s.to_bytes()?);
        }
        self.control(len, bytes)
    }

    /// Drop the caches every later segment keeps for the sequence.
    pub fn end(&mut self) -> crate::tensor::Result<()> {
        self.control(0, vec![OP_END])
    }

    /// Tell every later segment the adapters its next frames select, each at its strength.
    /// An empty list clears them. Every segment applies the selection to its own layers.
    pub fn adapters(&mut self, wanted: &[(String, f32)]) -> crate::tensor::Result<()> {
        self.control(0, encode_selection(wanted)?)
    }

    fn control(&mut self, layer_id: u32, bytes: Vec<u8>) -> crate::tensor::Result<()> {
        let shape = vec![u32::try_from(bytes.len()).map_err(|_| invalid("control above u32"))?];
        let (h, payload) = self
            .link
            .request(self.sequence, layer_id, WireDType::Q8, shape, &bytes)
            .map_err(link_error)?;
        match (h.dtype, payload.is_empty()) {
            (WireDType::Q8, true) => Ok(()),
            (WireDType::Q8, false) => Err(invalid(format!(
                "pipeline segment: {}",
                String::from_utf8_lossy(&payload)
            ))),
            _ => Err(invalid("pipeline segment answered a cut with a tensor")),
        }
    }
}

impl Logits {
    /// The logits, or the wait as an error.
    pub fn ready(self) -> crate::tensor::Result<Tensor> {
        match self {
            Logits::Ready(t) => Ok(t),
            Logits::Wait(why) => Err(invalid(format!("pipeline segment: waits: {why}"))),
        }
    }
}

/// Where a sequence stands inside a prompt whose chunks arrive one behind the other.
enum Stream {
    /// The chunks so far ran, and the next one starts at this position.
    At(usize),
    /// A chunk failed with this reply.
    /// The chunks after it are dropped, and the prompt's last chunk is answered with it.
    Failed(Reply),
}

/// The link to the segment after this one: frames go down it, and their answers come back on it
/// to the thread that relays them to the head.
struct Down {
    writer: BufWriter<WireStream>,
    closer: WireStream,
}

impl Down {
    /// Hand on a frame of the head as `layer_id` and the payload parts, under its request id
    /// and its sequence.
    fn forward(
        &mut self,
        h: &FrameHeader,
        layer_id: u32,
        dtype: WireDType,
        shape: Vec<u32>,
        bytes: &[u8],
    ) -> crate::tensor::Result<()> {
        let out = FrameHeader {
            request_id: h.request_id,
            sequence: h.sequence,
            layer_id,
            dtype,
            shape,
        };
        write_frame(&mut self.writer, &out, bytes)
            .and_then(|_| self.writer.flush())
            .map_err(link_error)
    }
}

/// A segment as it serves the head: its layers, the link to the segment after it, and the
/// caches and streamed prompt of each sequence.
struct Segment<'a> {
    model: &'a mut GenericHeteroTransformer,
    down: Option<Down>,
    /// The caches of every sequence open on this segment.
    sequences: Sequences,
    /// Where each sequence inside a streamed prompt stands. A sequence absent is in none.
    streams: HashMap<u32, Stream>,
    /// Runs before each boundary, and fails it with its error.
    pace: &'a mut dyn FnMut(&FrameHeader) -> crate::tensor::Result<()>,
}

fn link_error(e: std::io::Error) -> crate::tensor::Error {
    invalid(format!("pipeline link: {e}"))
}

impl Segment<'_> {
    /// Make the layers hold the caches of `seq`.
    fn select(&mut self, seq: u32) -> Result<(), Refusal> {
        self.sequences.select(self.model, seq)
    }

    /// Cut the caches the layers hold back to `new_len`, and return what the later segments of
    /// a wide residual take with the cut.
    fn trim(
        &mut self,
        new_len: usize,
        settle: Option<&WideSettle>,
    ) -> crate::tensor::Result<Option<WideSettle>> {
        if self.model.cuts_wide() {
            return self.model.wide_trim_after(new_len, settle);
        }
        self.model.trim_kv(new_len);
        Ok(None)
    }
}

/// One frame of the head, run by this segment.
///
/// Returns the frame's answer when this segment makes it: the last segment's answer, or the
/// failure of a frame this segment did not hand on. `None` for a frame handed on, and for a
/// chunk that is not a prompt's last.
fn handle(seg: &mut Segment<'_>, h: &FrameHeader, payload: &[u8]) -> Option<Reply> {
    let seq = h.sequence;
    let op = (h.dtype == WireDType::Q8).then(|| payload.first().copied());
    match op {
        Some(Some(OP_FAIL)) => {
            // A segment before this one failed the frame: its sequence's streamed prompt ends.
            seg.streams.remove(&seq);
            let reply = Reply {
                layer_id: h.layer_id,
                ..Reply::failure(&String::from_utf8_lossy(&payload[1..]))
            };
            return answer_or_hand_on(seg, h, reply);
        }
        Some(Some(OP_PROBE)) => {
            return match probe(seg, h, payload) {
                Ok(reply) => reply,
                Err(e) => answer_or_hand_on(seg, h, Reply::failure(&e.to_string())),
            };
        }
        Some(Some(OP_WIDE))
        | Some(Some(OP_PLE))
        | Some(Some(OP_POSITIONED))
        | Some(Some(OP_NARROW))
        | None => {}
        Some(_) => {
            // A cut or an end gives up any streamed prompt of the sequence.
            seg.streams.remove(&seq);
            return match control(seg, h, payload) {
                Ok(reply) => reply,
                Err(e) => answer_or_hand_on(seg, h, Reply::failure(&e.to_string())),
            };
        }
    }
    let more = h.layer_id & MORE != 0;
    let at = match seg.streams.remove(&seq) {
        Some(Stream::Failed(why)) if more => {
            seg.streams.insert(seq, Stream::Failed(why));
            return None;
        }
        Some(Stream::Failed(why)) => return answer_or_hand_on(seg, h, why),
        Some(Stream::At(next)) => Some(next),
        None => None,
    };
    let ran = match seg.select(seq) {
        Ok(()) => {
            run_boundary(seg, h, payload, at, more).map_err(|e| Reply::failure(&e.to_string()))
        }
        Err(Refusal::Wait(why)) => Err(Reply::wait(&why)),
        Err(Refusal::Failed(e)) => Err(Reply::failure(&e.to_string())),
    };
    match (ran, more) {
        (Ok((end, _)), true) => {
            seg.streams.insert(seq, Stream::At(end));
            None
        }
        (Err(why), true) => {
            seg.streams.insert(seq, Stream::Failed(why));
            None
        }
        (Ok((_, reply)), false) => reply,
        (Err(why), false) => answer_or_hand_on(seg, h, why),
    }
}

/// The failure `reply` of a frame of the head: the answer on the last segment, else handed on
/// to the last segment in the frame's place.
/// A failure that cannot be handed on is the answer: the link down is gone.
fn answer_or_hand_on(seg: &mut Segment<'_>, h: &FrameHeader, reply: Reply) -> Option<Reply> {
    let Some(down) = seg.down.as_mut() else {
        return Some(reply);
    };
    let mut bytes = vec![OP_FAIL];
    bytes.extend_from_slice(&reply.bytes);
    let shape = vec![bytes.len() as u32];
    match down.forward(h, reply.layer_id, WireDType::Q8, shape, &bytes) {
        Ok(()) => None,
        Err(e) => Some(Reply::failure(&e.to_string())),
    }
}

/// A probe of the head: its count of segments, with this one added, handed on unchanged
/// otherwise.
/// Returns the answer on the last segment, `None` once handed on.
fn probe(
    seg: &mut Segment<'_>,
    h: &FrameHeader,
    payload: &[u8],
) -> crate::tensor::Result<Option<Reply>> {
    let count = payload
        .get(1..PROBE_PREFIX)
        .ok_or_else(|| invalid("a probe misses its count"))?;
    let count = u32::from_le_bytes([count[0], count[1], count[2], count[3]]).saturating_add(1);
    let Some(down) = seg.down.as_mut() else {
        let bytes = count.to_le_bytes().to_vec();
        return Ok(Some(Reply {
            layer_id: PROBED,
            ..Reply::of(WireDType::Q8, vec![4], bytes)
        }));
    };
    // MEMORY: bounded by 1 prompt chunk's boundary, the largest frame a head sends.
    let mut relay = payload.to_vec();
    relay[1..PROBE_PREFIX].copy_from_slice(&count.to_le_bytes());
    down.forward(
        h,
        h.layer_id,
        WireDType::Q8,
        vec![relay.len() as u32],
        &relay,
    )?;
    Ok(None)
}

/// A `Q8` frame of the head that carries no boundary: a cut or an end of the sequence's caches.
/// Returns the answer on the last segment, `None` once handed on.
fn control(
    seg: &mut Segment<'_>,
    h: &FrameHeader,
    payload: &[u8],
) -> crate::tensor::Result<Option<Reply>> {
    let seq = h.sequence;
    let relay = match payload.first() {
        Some(&OP_END) => {
            seg.sequences.end(seg.model, seq);
            payload.to_vec()
        }
        Some(&OP_ADAPTERS) => {
            // The selection names adapters by name: each segment resolves what it holds and
            // applies the selection to its own layers.
            seg.model
                .select_adapters(&decode_selection(&payload[1..])?)?;
            payload.to_vec()
        }
        Some(&OP_CUT) => {
            let new_len = h.layer_id as usize;
            let settle = match payload.len() > 1 {
                true => Some(WideSettle::from_bytes(&payload[1..])?),
                false => None,
            };
            // A sequence that holds nothing here has nothing to cut.
            let left = match seg.sequences.holds(seq) {
                true => {
                    seg.select(seq).map_err(|r| match r {
                        Refusal::Wait(why) => invalid(why),
                        Refusal::Failed(e) => e,
                    })?;
                    seg.trim(new_len, settle.as_ref())?
                }
                false if new_len == 0 => None,
                false => {
                    return Err(invalid(format!(
                        "sequence {seq} holds nothing here to keep {new_len} positions of"
                    )))
                }
            };
            // A wide residual's later segments take what this one's band sources left.
            let mut relay = vec![OP_CUT];
            match (seg.model.cuts_wide(), left) {
                (true, Some(s)) => relay.extend(s.to_bytes()?),
                (true, None) => {}
                (false, _) => relay = payload.to_vec(),
            }
            relay
        }
        _ => return Err(invalid("unknown pipeline operation")),
    };
    match seg.down.as_mut() {
        Some(down) => {
            let shape = vec![relay.len() as u32];
            down.forward(h, h.layer_id, WireDType::Q8, shape, &relay)?;
            Ok(None)
        }
        None => Ok(Some(Reply::done())),
    }
}

/// A boundary of the head, run by this segment over the caches of its sequence and handed on.
///
/// `at` is where the chunk must start when it follows a chunk of a streamed prompt.
/// With `more` the chunk is not the prompt's last: it is handed on with no answer awaited.
/// Returns the position after the chunk and, on the last segment, the answer to the head.
fn run_boundary(
    seg: &mut Segment<'_>,
    h: &FrameHeader,
    payload: &[u8],
    at: Option<usize>,
    more: bool,
) -> crate::tensor::Result<(usize, Option<Reply>)> {
    let all_rows = h.layer_id & ALL_ROWS != 0;
    let wide = h.dtype == WireDType::Q8 && payload.first() == Some(&OP_WIDE);
    let ple_in = h.dtype == WireDType::Q8 && payload.first() == Some(&OP_PLE);
    if wide != seg.model.cuts_wide() {
        return Err(invalid(match wide {
            true => "a wide boundary reached a model whose residual is not wide",
            false => "a wide residual takes wide boundaries",
        }));
    }
    let wide_in = match wide {
        true => Some(WideBoundary::from_bytes(&payload[1..])?),
        false => None,
    };
    let first = match &wide_in {
        Some(b) => b.first,
        None => (h.layer_id & !(ALL_ROWS | MORE)) as usize,
    };
    if let Some(at) = at.filter(|&at| at != first) {
        return Err(invalid(format!(
            "a chunk starts at {first}, the chunk before it ended at {at}"
        )));
    }
    (seg.pace)(h)?;
    let ple_dim = seg.model.segment_ple_dim();
    let own_layers = seg.model.segment_layers();
    let model = &mut *seg.model;
    // What the segment hands on, as a frame's parts, and the position after the chunk.
    let (out, end) = match wide_in {
        Some(b) => {
            let end = b.first + b.rows();
            let out = match seg.down {
                Some(_) => {
                    let mut relay = vec![OP_WIDE];
                    relay.extend(model.wide_interior_forward(&b, all_rows)?.to_bytes()?);
                    let shape = vec![relay.len() as u32];
                    (WireDType::Q8, shape, relay)
                }
                None => to_frame(
                    &model
                        .wide_tail_forward(&b, all_rows)?
                        .to_dtype(DType::F32)?,
                )?,
            };
            (out, end)
        }
        None => {
            let positioned = h.dtype == WireDType::Q8 && payload.first() == Some(&OP_POSITIONED);
            let narrowed = h.dtype == WireDType::Q8 && payload.first() == Some(&OP_NARROW);
            // The form the rows crossed in, which this segment's rows cross in after it.
            let mut form = None;
            let (hidden, ple_in, pos) = match (ple_in, positioned) {
                (true, _) => {
                    let (h, p) = decode_ple_payload(payload, ple_dim)?;
                    (h, Some(p), None)
                }
                (false, true) => {
                    let (h, p) = decode_positioned_payload(payload)?;
                    (h, None, Some(p))
                }
                (false, false) if narrowed => {
                    let (h, f, exact) = decode_narrow(payload)?;
                    form = Some((f, exact));
                    (h, None, None)
                }
                (false, false) => (from_frame(h, payload)?, None, None),
            };
            let end = first + hidden.dim(1)?;
            // The segment uses the per-layer inputs of its own layers and hands on the rest.
            // A frame that carries the inputs of fewer layers than the segment holds is an error.
            let (own, rest) = match ple_in {
                Some(mut own) => {
                    if own.len() < own_layers {
                        return Err(invalid(
                            "pipeline segment: PLE boundary misses the inputs of its layers",
                        ));
                    }
                    let rest = own.split_off(own_layers);
                    (Some(own), (!rest.is_empty()).then_some(rest))
                }
                None => (None, None),
            };
            let down = seg.down.is_some();
            let forward = |model: &mut GenericHeteroTransformer| match (down, all_rows) {
                (true, true) => model.segment_interior_forward_all(hidden, own, first),
                (true, false) => model.segment_interior_forward(hidden, own, first),
                (false, true) => model
                    .segment_tail_forward_all(hidden, own, first)?
                    .to_dtype(DType::F32),
                (false, false) => model
                    .segment_tail_forward(hidden, own, first)?
                    .to_dtype(DType::F32),
            };
            // A positioned boundary's rows rotate at the positions it carries.
            let out = match &pos {
                Some(pos) => model.at_mrope_positions(pos, forward)?,
                None => forward(model)?,
            };
            let out = match (down, rest, pos) {
                (true, Some(rest), _) => {
                    let bytes = encode_ple_payload(&out, rest)?;
                    (WireDType::Q8, vec![bytes.len() as u32], bytes)
                }
                (true, None, Some(pos)) => {
                    let bytes = encode_positioned_payload(&out, &pos)?;
                    (WireDType::Q8, vec![bytes.len() as u32], bytes)
                }
                (true, None, None) => match form {
                    Some((f, exact)) => narrowed_frame(&out, f, exact)?,
                    None => to_frame(&out)?,
                },
                _ => to_frame(&out)?,
            };
            (out, end)
        }
    };
    let (dtype, shape, bytes) = out;
    match (seg.down.as_mut(), more) {
        (Some(down), _) => {
            down.forward(h, h.layer_id, dtype, shape, &bytes)?;
            Ok((end, None))
        }
        // The logits of a chunk before the prompt's last are not asked for.
        (None, true) => Ok((end, None)),
        (None, false) => Ok((end, Some(Reply::of(dtype, shape, bytes)))),
    }
}

/// Copy the answers that come up from the segment after this one to the head, in their order,
/// until that segment hangs up. The head's connection is then shut, so a head still waiting
/// learns the pipeline is gone.
///
/// A thread of its own reads the answers as they come and queues them.
/// So the segment after this one never waits on a head that reads its answers late.
fn relay_answers(from: WireStream, to: WireStream) {
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut reader = BufReader::new(from);
        while let Ok(frame) = read_frame(&mut reader) {
            if tx.send(frame).is_err() {
                break;
            }
        }
    });
    let closer = to.try_clone();
    let mut writer = BufWriter::new(to);
    for (h, payload) in rx {
        if write_frame(&mut writer, &h, &payload)
            .and_then(|_| writer.flush())
            .is_err()
        {
            break;
        }
    }
    if let Ok(c) = closer {
        let _ = c.shutdown(Shutdown::Both);
    }
    let _ = reader.join();
}

/// Serve the segment `model` holds on `listener` until the head hangs up. `next` is the node
/// running the layers after this segment, `None` when this one ends the stack and answers with
/// logits. Blocking: run it on its own thread.
/// With a cluster secret, a connection that does not prove it is closed and the next is awaited.
pub fn serve_segment(
    model: GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
) -> std::io::Result<()> {
    serve_segment_within(model, next, listener, None)
}

/// [`serve_segment`], ending with `TimedOut` when no head connects within `wait`.
/// `None` waits without end.
pub fn serve_segment_within(
    mut model: GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
    wait: Option<std::time::Duration>,
) -> std::io::Result<()> {
    serve_waiting(&mut model, next, listener, &mut |_| Ok(()), wait).map(|_| ())
}

/// [`serve_segment`] over a borrowed model, with `pace` run before each boundary.
/// An error of `pace` fails that boundary as an error of the layers does.
/// Returns the sequences still open when the head hung up.
#[cfg(test)]
pub(crate) fn serve_paced(
    model: &mut GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
    pace: &mut dyn FnMut(&FrameHeader) -> crate::tensor::Result<()>,
) -> std::io::Result<usize> {
    serve_waiting(model, next, listener, pace, None)
}

/// [`serve_paced`], ending with `TimedOut` when no head connects within `wait`.
fn serve_waiting(
    model: &mut GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
    pace: &mut dyn FnMut(&FrameHeader) -> crate::tensor::Result<()>,
    wait: Option<std::time::Duration>,
) -> std::io::Result<usize> {
    let down_stream = next
        .map(crate::distributed::cluster_auth::connect_wire)
        .transpose()?;
    let auth = crate::distributed::cluster_auth::current();
    let up =
        crate::distributed::cluster_auth::accept_peer_within(&listener, auth.as_deref(), wait)?;
    up.set_nodelay(true)?;
    let mut reader = BufReader::new(up.try_clone()?);
    let mut answers = None;
    let mut relay = None;
    let down = match down_stream {
        Some(s) => {
            s.set_nodelay(true)?;
            let (from, to) = (s.try_clone()?, up.try_clone()?);
            relay = Some(std::thread::spawn(move || relay_answers(from, to)));
            Some(Down {
                writer: BufWriter::new(s.try_clone()?),
                closer: s,
            })
        }
        None => {
            answers = Some(BufWriter::new(up.try_clone()?));
            None
        }
    };
    let mut seg = Segment {
        model,
        down,
        sequences: Sequences::default(),
        streams: HashMap::new(),
        pace,
    };
    let served = loop {
        let (h, payload) = match read_frame(&mut reader) {
            Ok(v) => v,
            // The head hanging up is how a link ends, not a failure to report.
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break Ok(()),
            Err(e) => break Err(e),
        };
        let Some(reply) = handle(&mut seg, &h, &payload) else {
            continue;
        };
        // Only the last segment answers, or a segment whose link down is gone.
        let Some(w) = answers.as_mut() else {
            break Err(std::io::Error::other(
                "the link to the next segment is gone",
            ));
        };
        let out = FrameHeader {
            request_id: h.request_id,
            sequence: h.sequence,
            layer_id: reply.layer_id,
            dtype: reply.dtype,
            shape: reply.shape,
        };
        if let Err(e) = write_frame(w, &out, &reply.bytes).and_then(|_| w.flush()) {
            break Err(e);
        }
    };
    // The segment after this one ends once its link closes, and its answers end with it.
    if let Some(down) = seg.down.take() {
        let _ = down.closer.shutdown(Shutdown::Write);
    }
    if let Some(relay) = relay {
        let _ = relay.join();
    }
    let _ = up.shutdown(Shutdown::Both);
    served.map(|_| seg.sequences.open())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::generic_transformer::tiny_model;
    use crate::inference::place::layer_executor::HeteroPlan;

    const LAYERS: usize = 4;

    /// A selection of several adapters crosses the link whole: each name with its strength.
    #[test]
    fn a_selection_of_adapters_reads_back_as_written() {
        let wanted = vec![("attention".to_string(), 0.5f32), ("full".to_string(), 1.0)];
        let bytes = encode_selection(&wanted).unwrap();
        assert_eq!(bytes[0], OP_ADAPTERS);
        assert_eq!(decode_selection(&bytes[1..]).unwrap(), wanted);
        assert!(decode_selection(&bytes[1..bytes.len() - 1]).is_err());
    }

    /// A PLE boundary crosses the link whole: the hidden state and each later layer's inputs.
    /// A frame cut short, or whose inputs do not fill whole layers, is refused.
    #[test]
    fn a_ple_boundary_reads_back_as_written() {
        let values = |n: usize, from: f32| (0..n).map(|i| from + i as f32).collect::<Vec<_>>();
        let hidden =
            Tensor::from_vec(values(2 * 3, 0.0), (1usize, 2usize, 3usize), &Device::Cpu).unwrap();
        let layer = |from| {
            Tensor::from_vec(values(2 * 4, from), (1usize, 2usize, 4usize), &Device::Cpu).unwrap()
        };
        let bytes = encode_ple_payload(&hidden, vec![layer(10.0), layer(20.0)]).unwrap();
        assert_eq!(bytes[0], OP_PLE);
        let (h, ple) = decode_ple_payload(&bytes, 4).unwrap();
        assert_eq!(row(&h), row(&hidden));
        assert_eq!(ple.len(), 2);
        assert_eq!(row(&ple[1]), row(&layer(20.0)));
        assert!(decode_ple_payload(&bytes[..bytes.len() - 4], 4).is_err());
        assert!(decode_ple_payload(&bytes[..6], 4).is_err());
    }

    /// A positioned boundary reads back as written, and one without a position per row fails.
    #[test]
    fn a_positioned_boundary_reads_back_as_written() {
        let values = (0..2 * 3).map(|i| i as f32).collect::<Vec<_>>();
        let hidden = Tensor::from_vec(values, (1usize, 2usize, 3usize), &Device::Cpu).unwrap();
        let pos = [[4, 4, 4], [5, 6, 7]];
        let bytes = encode_positioned_payload(&hidden, &pos).unwrap();
        assert_eq!(bytes[0], OP_POSITIONED);
        let (h, back) = decode_positioned_payload(&bytes).unwrap();
        assert_eq!(row(&h), row(&hidden));
        assert_eq!(back, pos.to_vec());
        assert!(decode_positioned_payload(&bytes[..bytes.len() - 12]).is_err());
        assert!(decode_positioned_payload(&bytes[..6]).is_err());
        assert!(encode_positioned_payload(&hidden, &pos[..1]).is_err());
    }

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap()
    }

    fn row(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The layers `[from, to)` of the model at `path`, read alone.
    fn share(path: &std::path::Path, from: usize, to: usize) -> GenericHeteroTransformer {
        let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
            .shifted(from, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
        let bytes = g.mmap.clone();
        GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap()
    }

    /// A segment serving on a loopback port of its own, relaying to `next`.
    fn serve(
        model: GenericHeteroTransformer,
        next: Option<SocketAddr>,
    ) -> (SocketAddr, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let thread = std::thread::spawn(move || {
            serve_segment(model, next, listener).unwrap();
        });
        (addr, thread)
    }

    /// Run `steps` through a head and the chain behind it, and the whole model beside them:
    /// every answer is bit-identical.
    fn assert_chain_equals_whole(cuts: &[usize]) {
        let path = tiny_model::write(&format!("wire{}", cuts.len()), LAYERS);
        let mut whole = tiny_model::load(&path, LAYERS);
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(LAYERS);
        // The tail first, so each segment's downstream listens before it connects.
        let mut next = None;
        let mut threads = Vec::new();
        for w in bounds.windows(2).skip(1).rev() {
            let (addr, t) = serve(share(&path, w[0], w[1]), next);
            next = Some(addr);
            threads.push(t);
        }
        let mut head = share(&path, 0, bounds[1]);
        let mut link = SegmentLink::connect(next.unwrap()).unwrap();
        let run = |whole: &mut GenericHeteroTransformer,
                   head: &mut GenericHeteroTransformer,
                   link: &mut SegmentLink,
                   toks: &[u32],
                   pos: usize| {
            let want = row(&whole.forward(&ids(toks), pos).unwrap());
            let (h, _) = head.segment_head_forward(&ids(toks), pos).unwrap();
            let got = row(&link.boundary(&h, pos, Duration::ZERO).unwrap());
            assert_eq!(got, want, "tokens {toks:?} at {pos} over cuts {cuts:?}");
        };
        run(&mut whole, &mut head, &mut link, &[1, 4, 2, 9, 3, 5], 0);
        run(&mut whole, &mut head, &mut link, &[8], 6);
        run(&mut whole, &mut head, &mut link, &[2], 7);
        // A verify batch: every token's logits come back through the whole chain.
        let batch = ids(&[5, 1]);
        let want = row(&whole.forward_all(&batch, 8).unwrap());
        let (h, _) = head.segment_head_forward_all(&batch, 8).unwrap();
        let got = row(&link.boundary_all(&h, 8, Duration::ZERO).unwrap());
        assert_eq!(got, want, "verify over cuts {cuts:?}");
        whole.trim_kv(8);
        head.trim_kv(8);
        link.cut(8).unwrap();
        run(&mut whole, &mut head, &mut link, &[7], 8);
        // A new prompt from position 0 replaces the sequence, a cut resumes inside it.
        run(&mut whole, &mut head, &mut link, &[6, 6, 1], 0);
        whole.trim_kv(1);
        head.trim_kv(1);
        link.cut(1).unwrap();
        run(&mut whole, &mut head, &mut link, &[3, 10], 1);
        drop(link);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// One head and one tail, over loopback.
    #[test]
    fn two_segments_answer_as_one_model() {
        assert_chain_equals_whole(&[2]);
    }

    /// A head, two interior segments and a tail: each boundary is relayed on.
    #[test]
    fn a_chain_of_segments_answers_as_one_model() {
        assert_chain_equals_whole(&[1, 2, 3]);
    }

    /// A tail that cannot run a boundary answers with its reason, not with a hung link.
    #[test]
    fn a_failing_segment_answers_with_its_reason() {
        let path = tiny_model::write("fail", LAYERS);
        let (addr, thread) = serve(share(&path, 2, 4), None);
        let mut link = SegmentLink::connect(addr).unwrap();
        // A boundary of the wrong width.
        let bad = Tensor::zeros((1usize, 1usize, 3usize), DType::F32).unwrap();
        let err = link
            .boundary(&bad, 0, Duration::ZERO)
            .unwrap_err()
            .to_string();
        assert!(err.contains("pipeline segment"), "{err}");
        // The link still answers.
        link.cut(0).unwrap();
        drop(link);
        thread.join().unwrap();
        tiny_model::remove(&path);
    }

    /// The f32 values of `t` and the rows of a decoded narrowed frame of it in `form`.
    fn through(t: &Tensor, form: Form, exact: bool) -> (Vec<f32>, Vec<f32>, u8, DType) {
        let bytes = encode_narrow(t, form, exact)
            .unwrap()
            .expect("the form holds the rows");
        let (back, got, _) = decode_narrow(&bytes).unwrap();
        assert_eq!(got, form);
        let dtype = back.dtype();
        let f32s = |t: &Tensor| row(&t.to_dtype(DType::F32).unwrap());
        (f32s(t), f32s(&back), bytes[1], dtype)
    }

    /// Rows of `width` values of a pattern with a large and a small value in each row.
    fn rows_of(tokens: usize, width: usize, large: f32) -> Tensor {
        let values: Vec<f32> = (0..tokens * width)
            .map(|i| match i % width {
                0 => large * (1.0 + (i / width) as f32),
                1 => -1e-4,
                k => (k as f32 * 0.37).sin() * (1.0 + (i / width) as f32),
            })
            .collect();
        Tensor::from_vec(values, (1usize, tokens, width), &Device::Cpu).unwrap()
    }

    /// Each form reads back in the dtype computed: 16 bits within their rounding, exact
    /// narrowings bit for bit, 8 bits within half the scale of each row.
    #[test]
    fn each_form_reads_back_within_its_bound() {
        let t = rows_of(3, 16, 5.0);
        let (want, got, tag, dtype) = through(&t, Form::Half, false);
        assert_eq!((tag, dtype), (TAG_F16, DType::F32));
        for (w, g) in want.iter().zip(&got) {
            assert_eq!(*g, half::f16::from_f32(*w).to_f32());
        }
        // Past the range of F16, BF16 carries the rows.
        let wide = rows_of(2, 16, 1e6);
        let (want, got, tag, _) = through(&wide, Form::Half, false);
        assert_eq!(tag, TAG_BF16);
        for (w, g) in want.iter().zip(&got) {
            assert_eq!(*g, half::bf16::from_f32(*w).to_f32());
        }
        // Values F16 holds exactly cross bit for bit at reference.
        let quarters: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 4.0).collect();
        let exact = Tensor::from_vec(quarters, (1usize, 2usize, 16usize), &Device::Cpu).unwrap();
        let (want, got, _, _) = through(&exact, Form::Half, true);
        assert_eq!(bits(&got), bits(&want));
        // A value F16 and BF16 round is not narrowed at reference: the rows cross as computed.
        assert!(encode_narrow(&t, Form::Half, true).unwrap().is_none());
        let (dtype, _, _) = narrowed_frame(&t, Form::Int8, true).unwrap();
        assert_eq!(dtype, WireDType::F32);
        // 8 bits: each value within half the scale of its row.
        // The f32 rounding of the scale and of its product adds 1 ulp of the row's largest.
        let (want, got, tag, _) = through(&t, Form::Int8, false);
        assert_eq!(tag, TAG_INT8);
        for (w, g) in want.chunks(16).zip(got.chunks(16)) {
            let top = w.iter().fold(0f32, |a, v| a.max(v.abs()));
            let bound = 0.5 * top / f32::from(i8::MAX) + f32::EPSILON * top;
            for (a, b) in w.iter().zip(g) {
                assert!((a - b).abs() <= bound, "{a} {b}");
            }
        }
        // A row that is not finite takes the next wider form.
        let mut values = row(&t);
        values[3] = f32::INFINITY;
        let inf = Tensor::from_vec(values, (1usize, 3usize, 16usize), &Device::Cpu).unwrap();
        let (_, _, bytes) = narrowed_frame(&inf, Form::Int8, false).unwrap();
        assert_eq!((bytes[0], bytes[1]), (OP_NARROW, TAG_F16));
        // A stage that computes in BF16 gets BF16 rows back, and 16 bits do not narrow them.
        let b = t.to_dtype(DType::BF16).unwrap();
        assert_eq!(through(&b, Form::Int8, false).3, DType::BF16);
        assert!(encode_narrow(&b, Form::Half, false).unwrap().is_none());
        // A frame cut short is refused.
        let bytes = encode_narrow(&t, Form::Int8, false).unwrap().unwrap();
        assert!(decode_narrow(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode_narrow(&bytes[..NARROW_PREFIX - 1]).is_err());
    }

    /// The form is the widest the level allows whose bytes cross 1 cut within the stage's
    /// compute, else the narrowest allowed.
    #[test]
    fn the_form_follows_the_link_and_the_level() {
        // 2 probes 2 MB apart, 2 ms apart, through 2 cuts: 0.5 ns a byte on each cut.
        let speed = LinkSpeed::of_probes(
            Duration::from_millis(1),
            Duration::from_millis(3),
            2_000_000,
            2,
        );
        assert!((speed.secs_per_byte - 5e-10).abs() < 1e-18);
        // A prompt chunk of 512 rows of 4096 f32: 4.2 ms as computed, 2.1 ms in 16 bits and
        // 1.05 ms in 8 bits.
        let form = |fidelity, ms: f64| {
            let forms = allowed_forms(fidelity).0;
            choose_form(
                forms,
                &speed,
                512,
                4096,
                4,
                Duration::from_secs_f64(ms * 1e-3),
            )
        };
        use Fidelity::{Balanced, Fast, Reference};
        for level in [Reference, Balanced, Fast] {
            assert_eq!(form(level, 5.0), Form::AsComputed, "{level:?}");
            assert_eq!(form(level, 3.0), Form::Half, "{level:?}");
        }
        assert_eq!(form(Reference, 1.5), Form::Half);
        assert_eq!(form(Balanced, 1.5), Form::Half);
        assert_eq!(form(Fast, 1.5), Form::Int8);
        assert_eq!(form(Fast, 0.1), Form::Int8);
        assert_eq!(form(Balanced, 0.1), Form::Half);
        // A decode step of 1 row crosses as computed within the time of its layers.
        let step = choose_form(
            allowed_forms(Fast).0,
            &speed,
            1,
            4096,
            4,
            Duration::from_millis(1),
        );
        assert_eq!(step, Form::AsComputed);
        // Only the reference level asks a narrowing to be exact.
        assert!(allowed_forms(Reference).1);
        assert!(!allowed_forms(Balanced).1 && !allowed_forms(Fast).1);
        // Without a form, the rows cross as computed.
        let none = choose_form(&[], &speed, 512, 4096, 4, Duration::ZERO);
        assert_eq!(none, Form::AsComputed);
        // Only a narrowing that need not be exact is lossy.
        let lossy = |level| {
            let (forms, exact) = allowed_forms(level);
            forms.iter().filter(|f| f.lossy(exact)).count()
        };
        assert_eq!((lossy(Reference), lossy(Balanced), lossy(Fast)), (0, 1, 2));
    }

    /// A segment of a build without narrowed forms answers the probe with a failure, and the
    /// head then sends every boundary as computed.
    #[test]
    fn a_segment_without_narrowed_forms_gets_boundaries_as_computed() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let (seen_tx, seen) = std::sync::mpsc::channel();
        // The answers of a segment that knows no probe and no narrowed boundary.
        let server = std::thread::spawn(move || {
            crate::distributed::wire_link::serve_once(listener, |h, payload| {
                seen_tx.send(h.dtype).unwrap();
                let reply = match h.dtype {
                    WireDType::Q8 if payload.first().is_some_and(|op| *op > OP_POSITIONED) => {
                        Reply::failure("unknown pipeline operation")
                    }
                    _ => Reply::of(WireDType::F32, vec![1, 1], vec![0; 4]),
                };
                let out = FrameHeader {
                    request_id: h.request_id,
                    sequence: h.sequence,
                    layer_id: reply.layer_id,
                    dtype: reply.dtype,
                    shape: reply.shape,
                };
                Some((out, reply.bytes))
            })
            .unwrap();
        });
        let mut link = SegmentLink::connect(addr).unwrap();
        assert_eq!(link.measure(64).unwrap(), None);
        let t = rows_of(2, 16, 5.0);
        link.boundary(&t, 0, Duration::ZERO).unwrap();
        drop(link);
        server.join().unwrap();
        let dtypes: Vec<WireDType> = seen.iter().collect();
        assert_eq!(dtypes, vec![WireDType::Q8, WireDType::F32]);
    }

    /// The probe crosses every cut of a chain, and the last segment answers with their count.
    #[test]
    fn the_probe_counts_the_cuts() {
        let path = tiny_model::write("probe", LAYERS);
        let cuts = [1, 2, 3];
        let (mut link, threads) = chain(&path, &cuts);
        let speed = link
            .measure(1 << 16)
            .unwrap()
            .expect("every segment reads the probe");
        assert_eq!(speed.cuts, cuts.len());
        assert!(speed.secs_per_byte >= 0.0 && speed.latency_secs > 0.0);
        drop(link);
        for t in threads {
            t.join().unwrap();
        }
        tiny_model::remove(&path);
    }

    /// A chain of segments over `cuts` of the model at `path`, and the link of its head.
    fn chain(
        path: &std::path::Path,
        cuts: &[usize],
    ) -> (SegmentLink, Vec<std::thread::JoinHandle<()>>) {
        let mut bounds = vec![0];
        bounds.extend_from_slice(cuts);
        bounds.push(LAYERS);
        let mut next = None;
        let mut threads = Vec::new();
        for w in bounds.windows(2).skip(1).rev() {
            let (addr, t) = serve(share(path, w[0], w[1]), next);
            next = Some(addr);
            threads.push(t);
        }
        (SegmentLink::connect(next.unwrap()).unwrap(), threads)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The index of the largest value of `v`.
    fn argmax(v: &[f32]) -> u32 {
        (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32
    }

    /// The prompt the greedy runs read.
    const PROMPT: [u32; 6] = [1, 4, 2, 9, 3, 5];

    /// Tokens the greedy runs decode after the prompt.
    const STEPS: usize = 8;

    /// The logits of the prompt and of each decode step of `tokens` after it, through
    /// `forward` at each position.
    fn run_tokens(
        tokens: &[u32],
        forward: &mut dyn FnMut(&[u32], usize) -> Vec<f32>,
    ) -> Vec<Vec<f32>> {
        let mut rows = vec![forward(&PROMPT, 0)];
        for (k, &t) in tokens.iter().enumerate() {
            rows.push(forward(&[t], PROMPT.len() + k));
        }
        rows
    }

    /// The tokens the whole model picks greedily after the prompt, and its logits for them.
    fn whole_greedy(path: &std::path::Path) -> (Vec<u32>, Vec<Vec<f32>>) {
        let mut whole = tiny_model::load(path, LAYERS);
        let mut tokens = Vec::new();
        let mut rows = vec![row(&whole.forward(&ids(&PROMPT), 0).unwrap())];
        for k in 0..STEPS {
            let t = argmax(rows.last().unwrap());
            tokens.push(t);
            rows.push(row(&whole.forward(&ids(&[t]), PROMPT.len() + k).unwrap()));
        }
        (tokens, rows)
    }

    /// The logits a chain over `cuts` gives for `tokens` after the prompt, its boundaries
    /// narrowed within `fidelity` over a link too slow for any wider form.
    fn cut_rows(
        path: &std::path::Path,
        cuts: &[usize],
        fidelity: Fidelity,
        tokens: &[u32],
    ) -> Vec<Vec<f32>> {
        let (mut link, threads) = chain(path, cuts);
        let measured = link
            .measure(1 << 12)
            .unwrap()
            .expect("every segment narrows");
        let slow = LinkSpeed {
            secs_per_byte: f64::INFINITY,
            ..measured
        };
        let (forms, exact) = allowed_forms(fidelity);
        link.narrow_on(forms, exact, slow);
        let mut head = share(path, 0, cuts[0]);
        let rows = run_tokens(tokens, &mut |toks, pos| {
            let started = Instant::now();
            let (h, _) = head.segment_head_forward(&ids(toks), pos).unwrap();
            row(&link.boundary(&h, pos, started.elapsed()).unwrap())
        });
        drop(link);
        for t in threads {
            t.join().unwrap();
        }
        rows
    }

    /// The worst error of `got` against `want`, as a share of the largest logit of `want`.
    fn worst_share(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
        let scale = want.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));
        let err = got
            .iter()
            .flatten()
            .zip(want.iter().flatten())
            .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
        err / scale.max(f32::MIN_POSITIVE)
    }

    /// Over a link too slow for any wider form, a cut gives the bits of the whole model at
    /// reference and its greedy text at balanced.
    /// At fast, the logits stay within the share of the largest logit that 8 bits leave each
    /// value of a row, once per cut.
    #[test]
    fn narrowed_boundaries_keep_the_answers_of_their_level() {
        let path = tiny_model::write("narrow", LAYERS);
        let (tokens, want) = whole_greedy(&path);
        for cuts in [&[2][..], &[1, 2, 3][..]] {
            let got = cut_rows(&path, cuts, Fidelity::Reference, &tokens);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(bits(g), bits(w), "reference over cuts {cuts:?}");
            }
            let got = cut_rows(&path, cuts, Fidelity::Balanced, &tokens);
            let picked: Vec<u32> = got.iter().map(|r| argmax(r)).collect();
            let wanted: Vec<u32> = want.iter().map(|r| argmax(r)).collect();
            assert_eq!(picked, wanted, "balanced over cuts {cuts:?}");
            let got = cut_rows(&path, cuts, Fidelity::Fast, &tokens);
            let share = worst_share(&got, &want);
            assert!(
                share <= cuts.len() as f32 * 0.5 / f32::from(i8::MAX),
                "fast over cuts {cuts:?}: logits off by {share} of the largest"
            );
        }
        tiny_model::remove(&path);
    }
}
