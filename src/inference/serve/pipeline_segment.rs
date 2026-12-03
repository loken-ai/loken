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

use crate::distributed::wire::{read_frame, write_frame, FrameHeader, WireDType};
use crate::distributed::wire_link::WireLink;
use crate::inference::generic_transformer::wide_pipeline::{WideBoundary, WideSettle};
use crate::inference::generic_transformer::{GenericHeteroTransformer, Refusal, Sequences};
use crate::tensor::{DType, Device, Tensor};
use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};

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
    let h = hidden.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.contiguous()?;
    let (_, tokens, width) = h.dims3()?;
    let dim = |n: usize| {
        u32::try_from(n).map_err(|_| invalid("pipeline segment: boundary too wide"))
    };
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
    let hidden = f32_tensor(payload.get(9..hidden_end).ok_or_else(short)?, vec![1, tokens, width])?;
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
    let per_layer = tokens.checked_mul(ple_dim).and_then(|n| n.checked_mul(4)).unwrap_or(0);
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
}

impl SegmentLink {
    /// With a cluster secret, the link proves it to the segment before any frame.
    pub fn connect(addr: SocketAddr) -> std::io::Result<Self> {
        Ok(Self {
            link: WireLink::from_stream(crate::distributed::cluster_auth::connect_wire(addr)?)?,
            sequence: 0,
        })
    }

    /// The sequence the frames sent from now on belong to.
    pub fn set_sequence(&mut self, sequence: u32) {
        self.sequence = sequence;
    }

    /// Hand `hidden`, the boundary of the tokens that start at `index_pos`, to the next
    /// segment and return the logits of the last token, `[1, vocab]`.
    pub fn boundary(&mut self, hidden: &Tensor, index_pos: usize) -> crate::tensor::Result<Tensor> {
        self.post_boundary(hidden, index_pos, false)?;
        self.receive_logits()?.ready()
    }

    /// [`Self::boundary`] for a verify: the logits of every token of `hidden`, `[1, tokens,
    /// vocab]`.
    pub fn boundary_all(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<Tensor> {
        self.post_boundary(hidden, index_pos, true)?;
        self.receive_logits()?.ready()
    }

    /// Hand `hidden`, the boundary of the tokens that start at `index_pos`, to the next segment.
    /// [`Self::receive_logits`] reads the answer, after the answers of the frames posted before.
    pub fn post_boundary(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
        all_rows: bool,
    ) -> crate::tensor::Result<()> {
        let (dtype, shape, bytes) = to_frame(hidden)?;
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
            .post(self.sequence, pos, WireDType::Q8, vec![bytes.len() as u32], &bytes)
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
            .send(self.sequence, pos, WireDType::Q8, vec![bytes.len() as u32], &bytes)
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
            .post(self.sequence, at, WireDType::Q8, vec![bytes.len() as u32], &bytes)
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
            .send(self.sequence, at, WireDType::Q8, vec![bytes.len() as u32], &bytes)
            .map_err(link_error)
    }

    /// Hand `hidden`, a chunk of a prompt that is not its last, to the next segment, with no
    /// answer awaited. The prompt's last chunk goes by [`Self::boundary`].
    pub fn boundary_more(
        &mut self,
        hidden: &Tensor,
        index_pos: usize,
    ) -> crate::tensor::Result<()> {
        let (dtype, shape, bytes) = to_frame(hidden)?;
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
    writer: BufWriter<TcpStream>,
    closer: TcpStream,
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
        Some(Some(OP_WIDE)) | Some(Some(OP_PLE)) | Some(Some(OP_POSITIONED)) | None => {}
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
            let (hidden, ple_in, pos) = match (ple_in, positioned) {
                (true, _) => {
                    let (h, p) = decode_ple_payload(payload, ple_dim)?;
                    (h, Some(p), None)
                }
                (false, true) => {
                    let (h, p) = decode_positioned_payload(payload)?;
                    (h, None, Some(p))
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
fn relay_answers(from: TcpStream, to: TcpStream) {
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
    mut model: GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
) -> std::io::Result<()> {
    serve_paced(&mut model, next, listener, &mut |_| Ok(())).map(|_| ())
}

/// [`serve_segment`] over a borrowed model, with `pace` run before each boundary.
/// An error of `pace` fails that boundary as an error of the layers does.
/// Returns the sequences still open when the head hung up.
pub(crate) fn serve_paced(
    model: &mut GenericHeteroTransformer,
    next: Option<SocketAddr>,
    listener: TcpListener,
    pace: &mut dyn FnMut(&FrameHeader) -> crate::tensor::Result<()>,
) -> std::io::Result<usize> {
    let down_stream = next
        .map(crate::distributed::cluster_auth::connect_wire)
        .transpose()?;
    let auth = crate::distributed::cluster_auth::current();
    let up = crate::distributed::cluster_auth::accept_peer(&listener, auth.as_deref())?;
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
        let hidden = Tensor::from_vec(values(2 * 3, 0.0), (1usize, 2usize, 3usize), &Device::Cpu)
            .unwrap();
        let layer = |from| Tensor::from_vec(values(2 * 4, from), (1usize, 2usize, 4usize), &Device::Cpu)
            .unwrap();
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
            let got = row(&link.boundary(&h, pos).unwrap());
            assert_eq!(got, want, "tokens {toks:?} at {pos} over cuts {cuts:?}");
        };
        run(&mut whole, &mut head, &mut link, &[1, 4, 2, 9, 3, 5], 0);
        run(&mut whole, &mut head, &mut link, &[8], 6);
        run(&mut whole, &mut head, &mut link, &[2], 7);
        // A verify batch: every token's logits come back through the whole chain.
        let batch = ids(&[5, 1]);
        let want = row(&whole.forward_all(&batch, 8).unwrap());
        let (h, _) = head.segment_head_forward_all(&batch, 8).unwrap();
        let got = row(&link.boundary_all(&h, 8).unwrap());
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
        let err = link.boundary(&bad, 0).unwrap_err().to_string();
        assert!(err.contains("pipeline segment"), "{err}");
        // The link still answers.
        link.cut(0).unwrap();
        drop(link);
        thread.join().unwrap();
        tiny_model::remove(&path);
    }
}
