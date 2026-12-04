//! BitsAndBytes checkpoints: weights quantised to 4-bit codes per block, or to 8-bit codes per
//! row.
//!
//! ## 4 bits, per `Linear(in = k, out = n)`
//! - `weight`: the `n * k` codes of the row-major matrix, 2 per byte, U8.
//!   The high nibble of byte `j` holds code `2j`, the low nibble code `2j + 1`.
//! - `weight.quant_map`: the 16 values a code stands for, F32.
//! - `weight.absmax`: the scale of each run of `blocksize` codes, F32.
//! - `weight.quant_state.bitsandbytes__<book>`: a JSON object stored as U8 bytes.
//!   It gives `blocksize`, `dtype` and `shape`.
//!   With double quantisation it also gives `nested_blocksize` and `nested_offset`.
//!
//! With double quantisation `weight.absmax` holds 1 byte per block:
//! - `weight.nested_quant_map`: the 256 values a byte stands for, F32.
//! - `weight.nested_absmax`: the scale of each run of `nested_blocksize` bytes, F32.
//! - The scale of block `b` is `nested_quant_map[absmax[b]] * nested_absmax[b / nested_blocksize]`,
//!   then `nested_offset` is added, each step rounded to F32.
//!
//! `W[o, i]` is `quant_map[code] * scale` for the code at `o * k + i` and the scale of its
//! block, rounded to F32 and then once to `dtype`.
//!
//! ## 8 bits
//! - `weight`: `[n, k]` I8.
//! - `SCB`: `[n]` F32, the absolute maximum of each row.
//! - `weight_format`: a U8 scalar, 0 for rows, the only layout the reference reads.
//!
//! `W[o, i]` is `weight[o, i] * SCB[o]`, then times `1 / 127`, each step rounded to F32.

use crate::tensor::quantized::GgmlDType;
use half::{bf16, f16};

/// The `quant_method` of a BitsAndBytes `quantization_config`.
const METHOD: &str = "bitsandbytes";

/// The names the code book of a 4-bit weight takes in the name of its state.
const CODE_BOOKS: [&str; 2] = ["nf4", "fp4"];

/// What precedes the code book's name in the name of a 4-bit weight's state.
const STATE_PREFIX: &str = "quant_state.bitsandbytes__";

/// Bits of one 4-bit code.
const CODE_BITS: usize = 4;

/// Codes in one byte of a 4-bit weight.
const CODES_PER_BYTE: usize = u8::BITS as usize / CODE_BITS;

/// Entries of the code book of a 4-bit weight.
const CODES: usize = 1 << CODE_BITS;

/// Entries of the code book a double-quantised scale byte indexes.
const NESTED_CODES: usize = 1 << u8::BITS;

/// The code an 8-bit row gives its absolute maximum.
const ROW_CODE_MAX: f32 = i8::MAX as f32;

/// Bytes of one F32 value.
const F32_BYTES: usize = std::mem::size_of::<f32>();

/// Whether a `quantization_config` is a BitsAndBytes one.
pub fn is_bnb(qc: &serde_json::Value) -> bool {
    qc.get("quant_method")
        .and_then(|m| m.as_str())
        .is_some_and(|m| m.eq_ignore_ascii_case(METHOD))
}

/// The names the state of the 4-bit weight `weight` may take, one per code book.
pub fn state_names(weight: &str) -> impl Iterator<Item = String> + '_ {
    CODE_BOOKS
        .iter()
        .map(move |book| format!("{weight}.{STATE_PREFIX}{book}"))
}

/// The tensors a 4-bit weight stores beside it, with their stored types: its block scales and
/// its code book.
const FOUR_BIT_LEAVES: [(&str, &str); 2] = [("absmax", "F32"), ("quant_map", "F32")];

/// The tensors a double-quantised 4-bit weight also stores, with their stored types: the nested
/// scales and their code book.
const NESTED_LEAVES: [(&str, &str); 2] = [("nested_absmax", "F32"), ("nested_quant_map", "F32")];

/// The stored type of double-quantised block scales: 1 byte each.
const NESTED_ABSMAX_TYPE: &str = "U8";

/// The tensors `projection` stores beside its codes `weight`, with their stored types, in the
/// order [`write_rows`] reads them after the codes.
pub fn stored_parts(weight: &str, projection: &Projection) -> Vec<(String, &'static str)> {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    let Projection::FourBit { state: s, .. } = projection else {
        return vec![(row_scales_name(stem), "F32")];
    };
    let nested: &[(&str, &str)] = if s.nested.is_some() {
        &NESTED_LEAVES
    } else {
        &[]
    };
    FOUR_BIT_LEAVES
        .iter()
        .chain(nested)
        .map(|&(leaf, dtype)| {
            let dtype = match (leaf, s.nested) {
                ("absmax", Some(_)) => NESTED_ABSMAX_TYPE,
                _ => dtype,
            };
            (format!("{weight}.{leaf}"), dtype)
        })
        .collect()
}

/// The tensor of row scales stored beside the 8-bit projection `stem`.
pub fn row_scales_name(stem: &str) -> String {
    format!("{stem}.SCB")
}

/// The tensor naming the layout of the 8-bit projection `stem`.
pub fn layout_name(stem: &str) -> String {
    format!("{stem}.weight_format")
}

/// Whether the stored layout of an 8-bit weight is rows: every byte 0.
pub fn rows_layout(stored: &[u8]) -> bool {
    stored.iter().all(|b| *b == 0)
}

/// How the block scales of a 4-bit weight are quantised in turn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nested {
    /// Block scales per nested scale.
    pub blocksize: usize,
    /// What is added to every decoded block scale.
    pub offset: f32,
}

/// The state stored beside a 4-bit weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantState {
    /// Codes per block scale.
    pub blocksize: usize,
    /// The width the reference rounds each value to.
    pub dtype: GgmlDType,
    /// Output features.
    pub n: usize,
    /// Input features.
    pub k: usize,
    /// How the block scales are quantised, when they are.
    pub nested: Option<Nested>,
}

/// The width a state's `dtype` names.
fn width_of(name: &str) -> Result<GgmlDType, String> {
    match name {
        "float16" => Ok(GgmlDType::F16),
        "bfloat16" => Ok(GgmlDType::BF16),
        "float32" => Ok(GgmlDType::F32),
        other => Err(format!("a BitsAndBytes dtype of {other:?}")),
    }
}

impl QuantState {
    /// The state a 4-bit weight stores as the bytes of a JSON object.
    pub fn parse(blob: &[u8]) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_slice(blob)
            .map_err(|e| format!("a BitsAndBytes state that is not JSON: {e}"))?;
        let size = |key: &str| {
            v.get(key)
                .and_then(|x| x.as_u64())
                .filter(|x| *x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| format!("a BitsAndBytes state without a positive {key}"))
        };
        let blocksize = size("blocksize")?;
        let dtype = width_of(
            v.get("dtype")
                .and_then(|d| d.as_str())
                .ok_or("a BitsAndBytes state without a dtype")?,
        )?;
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or("a BitsAndBytes state without a shape")?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize))
            .collect::<Option<_>>()
            .ok_or("a BitsAndBytes shape of other than sizes")?;
        let [n, k] = shape[..] else {
            return Err(format!(
                "a BitsAndBytes weight of shape {shape:?}: a matrix is read"
            ));
        };
        let nested = match v.get("nested_offset") {
            None => None,
            Some(offset) => {
                let width = v.get("nested_dtype").and_then(|d| d.as_str());
                if width.is_some_and(|w| width_of(w) != Ok(GgmlDType::F32)) {
                    return Err(format!("nested BitsAndBytes scales of {width:?}"));
                }
                Some(Nested {
                    blocksize: size("nested_blocksize")?,
                    offset: offset
                        .as_f64()
                        .ok_or("a BitsAndBytes nested_offset that is not a number")?
                        as f32,
                })
            }
        };
        Ok(Self {
            blocksize,
            dtype,
            n,
            k,
            nested,
        })
    }

    /// Codes in the weight.
    pub fn values(&self) -> usize {
        self.n * self.k
    }

    /// Bytes of the packed codes.
    pub fn packed_bytes(&self) -> usize {
        self.values().div_ceil(CODES_PER_BYTE)
    }

    /// Block scales.
    pub fn blocks(&self) -> usize {
        self.values().div_ceil(self.blocksize)
    }

    /// Bytes of the stored block scales: 1 per block when nested, else 1 F32.
    pub fn absmax_bytes(&self) -> usize {
        match self.nested {
            Some(_) => self.blocks(),
            None => self.blocks() * F32_BYTES,
        }
    }

    /// Nested scales, 0 when the block scales are not quantised.
    pub fn nested_blocks(&self) -> usize {
        self.nested
            .map_or(0, |n| self.blocks().div_ceil(n.blocksize))
    }
}

/// The block formats a 4-bit projection may be held in when the load may narrow values, by
/// increasing error against the reference's values.
///
/// They are the candidates of about 4.5 bits per value whose values come nearest the
/// reference's for NF4 and FP4 projections.
/// `bnb_four_bit_held_format_has_the_least_error` measures the candidates and holds this order.
pub const FOUR_BIT_HELD: [GgmlDType; 2] = [GgmlDType::Q4K, GgmlDType::Iq4Nl];

/// The error a format of [`FOUR_BIT_HELD`] holds a 4-bit projection within, against the
/// reference's values: the root mean square of the differences over that of the values.
#[cfg(test)]
pub(crate) const FOUR_BIT_HELD_ERROR: f32 = 0.08;

/// The format a 4-bit projection of `state` is held in.
///
/// When `narrows` is false it is the state's width, which holds each value as the reference
/// rounds it.
/// When `narrows` is true it is the first format of [`FOUR_BIT_HELD`] whose blocks fill the
/// rows, about the size of the stored codes.
/// A projection whose rows fill the blocks of none keeps the state's width.
pub fn four_bit_held(state: &QuantState, narrows: bool) -> GgmlDType {
    let fills = |f: &&GgmlDType| state.k.is_multiple_of(f.block_size());
    match FOUR_BIT_HELD.iter().find(fills) {
        Some(format) if narrows => *format,
        _ => state.dtype,
    }
}

/// One quantised projection of a checkpoint and the format it is held in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    /// 4-bit codes in blocks of `state`, held in `held`: the state's width or a block format.
    FourBit { state: QuantState, held: GgmlDType },
    /// 8-bit codes in rows of `k`, held in `held`.
    EightBit { n: usize, k: usize, held: GgmlDType },
}

impl Projection {
    /// `[n, k]`.
    pub fn dims(&self) -> [usize; 2] {
        match self {
            Self::FourBit { state, .. } => [state.n, state.k],
            Self::EightBit { n, k, .. } => [*n, *k],
        }
    }

    /// The format the projection is held in.
    ///
    /// The reference rounds every 4-bit value once to its state's width.
    /// A 4-bit projection held in that width holds each value exactly.
    pub fn held(&self) -> GgmlDType {
        match self {
            Self::FourBit { held, .. } | Self::EightBit { held, .. } => *held,
        }
    }

    /// Stored tensors [`write_rows`] reads for the projection: the codes, then their scales
    /// and code books.
    pub fn sources(&self) -> usize {
        match self {
            Self::FourBit { state, .. } => {
                1 + FOUR_BIT_LEAVES.len() + state.nested.map_or(0, |_| NESTED_LEAVES.len())
            }
            Self::EightBit { .. } => 2,
        }
    }

    /// Bytes of the stored codes.
    pub fn code_bytes(&self) -> usize {
        match self {
            Self::FourBit { state, .. } => state.packed_bytes(),
            Self::EightBit { n, k, .. } => n * k,
        }
    }
}

/// The format that holds both `a` and `b`, for the experts of one stack.
///
/// 8-bit rows held `Q8_0` and `F16` are held `F16` together.
pub fn common_held(a: GgmlDType, b: GgmlDType) -> Option<GgmlDType> {
    match (a, b) {
        _ if a == b => Some(a),
        (GgmlDType::Q8_0, GgmlDType::F16) | (GgmlDType::F16, GgmlDType::Q8_0) => {
            Some(GgmlDType::F16)
        }
        _ => None,
    }
}

/// F32 value `at` of little-endian bytes.
fn f32_at(bytes: &[u8], at: usize) -> f32 {
    let b = &bytes[at * F32_BYTES..(at + 1) * F32_BYTES];
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// `v` rounded to `width`, read back.
fn rounded(v: f32, width: GgmlDType) -> f32 {
    match width {
        GgmlDType::F16 => f16::from_f32(v).to_f32(),
        GgmlDType::BF16 => bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

/// `v` written in the float `width` into `dst`.
fn put(v: f32, width: GgmlDType, dst: &mut [u8]) {
    match width {
        GgmlDType::F16 => dst.copy_from_slice(&f16::from_f32(v).to_le_bytes()),
        GgmlDType::BF16 => dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes()),
        _ => dst.copy_from_slice(&v.to_le_bytes()),
    }
}

/// Whether `format` is a float width rows are written in value by value.
fn float_width(format: GgmlDType) -> bool {
    matches!(format, GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32)
}

/// Checks that `got` bytes are `want` bytes of the stored tensor `name`.
fn sized(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("BitsAndBytes {name} of {got} bytes: {want} wanted"))
    }
}

/// One 4-bit projection as its checkpoint stores it, read in place.
pub struct Stored4bit<'a> {
    pub state: QuantState,
    /// The codes, 2 per byte.
    pub packed: &'a [u8],
    /// The block scales: F32, or 1 byte each when nested.
    pub absmax: &'a [u8],
    /// The 16 values of the code book, F32.
    pub quant_map: &'a [u8],
    /// The nested scales and their code book, F32, when the block scales are quantised.
    pub nested: Option<(&'a [u8], &'a [u8])>,
}

impl Stored4bit<'_> {
    /// Whether every tensor holds the bytes the state gives.
    pub fn check(&self) -> Result<(), String> {
        let s = &self.state;
        sized("weight", self.packed.len(), s.packed_bytes())?;
        sized("absmax", self.absmax.len(), s.absmax_bytes())?;
        sized("quant_map", self.quant_map.len(), CODES * F32_BYTES)?;
        match (s.nested, self.nested) {
            (None, None) => Ok(()),
            (Some(_), Some((scales, map))) => {
                sized("nested_absmax", scales.len(), s.nested_blocks() * F32_BYTES)?;
                sized("nested_quant_map", map.len(), NESTED_CODES * F32_BYTES)
            }
            (Some(_), None) => Err("a nested BitsAndBytes state without nested scales".into()),
            (None, Some(_)) => Err("nested BitsAndBytes scales without a nested state".into()),
        }
    }

    /// The scale of block `b`, in F32.
    fn scale(&self, b: usize) -> f32 {
        match (self.state.nested, self.nested) {
            (Some(nest), Some((scales, map))) => {
                let decoded =
                    f32_at(map, self.absmax[b] as usize) * f32_at(scales, b / nest.blocksize);
                decoded + nest.offset
            }
            _ => f32_at(self.absmax, b),
        }
    }

    /// The code at flat index `at`.
    fn code(&self, at: usize) -> usize {
        let byte = self.packed[at / CODES_PER_BYTE];
        let high = at.is_multiple_of(CODES_PER_BYTE);
        (if high {
            byte >> CODE_BITS
        } else {
            byte & (CODES as u8 - 1)
        }) as usize
    }

    /// The value at flat index `at`, rounded to the state's width.
    pub fn value(&self, at: usize) -> f32 {
        let product = f32_at(self.quant_map, self.code(at)) * self.scale(at / self.state.blocksize);
        rounded(product, self.state.dtype)
    }
}

/// One 8-bit projection as its checkpoint stores it, read in place.
pub struct Stored8bit<'a> {
    /// `[n, k]` I8.
    pub weight: &'a [u8],
    /// `[n]` F32.
    pub scb: &'a [u8],
    pub n: usize,
    pub k: usize,
}

/// The F16 scale a `Q8_0` block of a row of absolute maximum `scb` takes.
/// `None` when F16 holds it with less than its full precision.
fn q8_scale(scb: f32) -> Option<f16> {
    let d = f16::from_f32(scb * (1.0 / ROW_CODE_MAX));
    (d.is_normal() || scb == 0.0).then_some(d)
}

/// The format an 8-bit projection of `k` inputs and row maxima `scb` (F32) is held in.
///
/// `Q8_0` holds every code exactly, and each row's scale rounded to F16.
/// It takes rows of whole blocks and scales that are normal F16 numbers.
/// Any other projection is held F16.
pub fn eight_bit_held(k: usize, scb: &[u8]) -> GgmlDType {
    let whole = k.is_multiple_of(GgmlDType::Q8_0.block_size());
    let normal = (0..scb.len() / F32_BYTES).all(|o| q8_scale(f32_at(scb, o)).is_some());
    if whole && normal {
        GgmlDType::Q8_0
    } else {
        GgmlDType::F16
    }
}

impl Stored8bit<'_> {
    /// Whether every tensor holds the bytes of the shape.
    pub fn check(&self) -> Result<(), String> {
        sized("weight", self.weight.len(), self.n * self.k)?;
        sized("SCB", self.scb.len(), self.n * F32_BYTES)
    }

    /// `W[o, i]`, in F32.
    pub fn value(&self, o: usize, i: usize) -> f32 {
        let code = self.weight[o * self.k + i] as i8 as f32;
        (code * f32_at(self.scb, o)) * (1.0 / ROW_CODE_MAX)
    }

    /// Row `o` as `Q8_0` blocks: the row's scale in F16, then the codes.
    fn write_q8_0_row(&self, o: usize, row: &mut [u8]) -> Result<(), String> {
        let format = GgmlDType::Q8_0;
        let block = format.block_size();
        let d = q8_scale(f32_at(self.scb, o))
            .ok_or_else(|| format!("row {o}: an 8-bit scale F16 does not hold"))?;
        let scale_bytes = std::mem::size_of::<f16>();
        let codes = &self.weight[o * self.k..(o + 1) * self.k];
        for (dst, src) in row
            .chunks_exact_mut(format.type_size())
            .zip(codes.chunks_exact(block))
        {
            dst[..scale_bytes].copy_from_slice(&d.to_le_bytes());
            dst[scale_bytes..].copy_from_slice(src);
        }
        Ok(())
    }
}

/// Bytes of `n` rows of `k` values in `format`.
fn rows_bytes(format: GgmlDType, n: usize, k: usize) -> Result<usize, String> {
    if !k.is_multiple_of(format.block_size()) {
        return Err(format!("rows of {k} values in {format:?}"));
    }
    Ok(n * (k / format.block_size() * format.type_size()))
}

/// Write `projection` into `out` as `n` rows of `k` values in `format`, one row per output.
///
/// `format` is the projection's held format, or for 8-bit rows any float width.
/// `sources` are its stored tensors in [`Projection::sources`] order.
/// A 4-bit projection reads its codes, scales and code book, then the nested scales and their
/// code book.
/// A 4-bit projection is written in its state's width, or encoded in a block format from the
/// values in that width.
/// An 8-bit projection reads its codes and its row scales.
pub fn write_rows(
    projection: &Projection,
    sources: &[&[u8]],
    format: GgmlDType,
    out: &mut [u8],
) -> Result<(), String> {
    use rayon::prelude::*;
    let [n, k] = projection.dims();
    if sources.len() != projection.sources() {
        return Err(format!(
            "{} stored tensors for a BitsAndBytes projection of {}",
            sources.len(),
            projection.sources()
        ));
    }
    sized("rows", out.len(), rows_bytes(format, n, k)?)?;
    if out.is_empty() {
        return Ok(());
    }
    let row_bytes = out.len() / n;
    match projection {
        Projection::FourBit { state, .. } => {
            let stored = Stored4bit {
                state: *state,
                packed: sources[0],
                absmax: sources[1],
                quant_map: sources[2],
                nested: state.nested.map(|_| (sources[3], sources[4])),
            };
            stored.check()?;
            if format == state.dtype {
                let width = format.type_size();
                out.par_chunks_mut(row_bytes)
                    .enumerate()
                    .for_each(|(o, row)| {
                        for (i, dst) in row.chunks_exact_mut(width).enumerate() {
                            put(stored.value(o * k + i), format, dst);
                        }
                    });
                return Ok(());
            }
            if float_width(format) {
                return Err(format!(
                    "4-bit BitsAndBytes rows of {:?} written as {format:?}",
                    state.dtype
                ));
            }
            out.par_chunks_mut(row_bytes)
                .enumerate()
                .try_for_each(|(o, row)| {
                    // MEMORY: bounded by 1 row: its values in the state's width and its blocks.
                    let values: Vec<f32> = (0..k).map(|i| stored.value(o * k + i)).collect();
                    // CONVERSION: the row's values, as the reference rounds them, are encoded
                    // in the block format the level holds.
                    let blocks = crate::tensor::quant_cpu::from_float_bytes(format, &values)
                        .map_err(|e| format!("4-bit BitsAndBytes rows in {format:?}: {e}"))?;
                    row.copy_from_slice(&blocks);
                    Ok(())
                })
        }
        Projection::EightBit { .. } => {
            let stored = Stored8bit {
                weight: sources[0],
                scb: sources[1],
                n,
                k,
            };
            stored.check()?;
            out.par_chunks_mut(row_bytes)
                .enumerate()
                .try_for_each(|(o, row)| match format {
                    GgmlDType::Q8_0 => stored.write_q8_0_row(o, row),
                    f if float_width(f) => {
                        for (i, dst) in row.chunks_exact_mut(f.type_size()).enumerate() {
                            put(stored.value(o, i), f, dst);
                        }
                        Ok(())
                    }
                    other => Err(format!("no 8-bit BitsAndBytes rows in {other:?}")),
                })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The values below come from bitsandbytes 0.49.2 on the host: `dequantize_4bit` and
    // `int8_vectorwise_dequant` of the tensors the tests build.

    /// The NF4 code book `get_4bit_type("nf4")` gives, as F32 bits.
    const NF4_MAP: &str = "bf800000bf3239b1bf066b30beca32a0be91a24dbe3d353fbdba7871000000003da2faff3e24cae33e7c04dd3ead033a3ee1a4b83f1007ab3f3913b33f800000";

    /// The FP4 code book `get_4bit_type("fp4")` gives, as F32 bits.
    const FP4_MAP: &str = "000000003baaaaab3f2aaaab3f8000003eaaaaab3f0000003e2aaaab3e80000000000000bbaaaaabbf2aaaabbf800000beaaaaabbf000000be2aaaabbe800000";

    /// NF4 codes of [`codes`] over [`ABSMAX`], dequantised to BF16.
    const NF4_BF16: &str = "bf403e82be98bf40be0ebe0e00003e3d3df73f403ea9be5a3f0b3df7bf403f0bbe98be98be0e3d7400003ed83e3dbeca3ea900003f0b3ea9bf06bf06be98bd8cbe0e3e823d74bf403e3dbe0e3ea93e3d3f0b3f40bf06be5abe983df7be0e3f0b3d74be983e3d3d743ea93ed83f40becabf060000be983ea9bd8cbf063d74bd8c3b463b883be3bc4a3c4abb15bc0c3b46bb9f3c4aba93bb653a803b023b463c123be3bb9f3c4a3a80bc0c3be3bb65bbd4ba9300003a803bb23b88bc0c3be3ba933c4a3b88bbd4bc4abb65bb15ba933b463a803c4a3b88bb653be33b023c4a3c12bbd4bb9fbb653a80ba933be33b02bbd43b8800003be33bb2bc4abc0cbbd4ba93";

    /// FP4 codes of [`codes`] over [`ABSMAX`], dequantised to F16.
    const FP4_F16: &str = "0000ba003a000000360036003200b8009c00b200b4003400b0009c000000b0003a003a00360000003200b600b8003800b4003200b000b4001c001c003a0030003600ba0000000000b8003600b400b800b000b2001c0034003a009c003600b00000003a00b8000000b400b600b20038001c0032003a00b40030001c0000003000a033a24c9e4c00009a4c1e4c0433a033224c9a4c18331c3300008433a03398339e4c224c9a4c000004339e4c1c33203318331a4c00009c33a24c04339e4c18339a4ca24c203300001c331e4c1833a03300009a4ca24c1c339e4c84339a4c98332033224c1c33000018339e4c84332033a24c1a4c9e4c9c330000043320331833";

    /// NF4 codes of [`codes`], their block scales double-quantised as [`NESTED_CODES_STORED`]
    /// over [`nested_map`], dequantised to BF16.
    const NESTED_BF16: &str = "beb23df0be0cbeb2bd83bd8300003daf3d653eb23e1dbdca3e803d65beb23e80be0cbe0cbd833ce200003e483dafbe3a3e1d00003e803e1dbe77be77be0cbd01bd833df03ce2beb23dafbd833e1d3daf3e803eb2be77bdcabe0c3d65bd833e803ce2be0c3daf3ce23e1d3e483eb2be3abe770000be0c3e1dbd01be773ce2bd01bd93bdcabe283e96be963d5d3e50bd933decbe963cda3daabcbfbd41bd93be58be283decbe96bcbf3e50be283daa3e1d3cda8000bcbfbe04bdca3e50be283cdabe96bdca3e1d3e963daa3d5d3cdabd93bcbfbe96bdca3daabe28bd41be96be583e1d3dec3daabcbf3cdabe28bd413e1dbdca8000be28be043e963e503e1d3cda";

    /// The block scales the reference decodes from [`NESTED_CODES_STORED`], as F32 bits.
    const NESTED_SCALES: &str = "3eb19192be95b5b6";

    /// [`int8_codes`] over [`SCB`], dequantised to F32.
    const INT8_F32: &str = "be972e5dbe28d1a3bd0d1a343dc489123e67cf9fbe8a952abe0f9f3ebc2142853df6eddc3e808102be7bf7f0bdecd9b33c71e3c83e14a9533e8d1a34be62c58bbdba74ea3d2142853e2ddbb73e99b367be499326bd8810203d83060c3e470e1cbe9af5ecbe3060c1bd2b56ad3db56ad63e604081be8e5cb9be172e5dbc8d1a343f7a5b1d4006b3cfc00c2517bf8810203d829ed83f9863fb40144f05bffd13c1bf59b3673e8d816a3fb39a684021ea3bbfe1dd55bf23468d3efa5b1d3fced0d5c02b707bbfc6a6e8bed9b3673f339a683fea0741c01dd544bfab707bbe59b3673f6a074140029ed8c0103a0ebf903a0e000000003f903a0e40103a0ec0029ed8";

    const N: usize = 2;
    const K: usize = 64;
    const BLOCK: usize = 64;
    const ABSMAX: [f32; 2] = [0.75, 0.0123];
    const NESTED_CODES_STORED: [u8; 2] = [200, 37];
    const NESTED_ABSMAX: f32 = 0.5;
    const NESTED_OFFSET: f32 = 0.0625;
    const SCB: [f32; 2] = [0.3125, 2.7];
    const INT8_K: usize = 32;
    const NESTED_BLOCK: usize = 256;

    /// Words of `width` hex digits.
    fn words(hex: &str, width: usize) -> Vec<u32> {
        (0..hex.len() / width)
            .map(|i| u32::from_str_radix(&hex[i * width..(i + 1) * width], 16).unwrap())
            .collect()
    }

    /// F32 values of 8-digit words, as little-endian bytes.
    fn f32_bytes(hex: &str) -> Vec<u8> {
        words(hex, 8).iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn le(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The packed bytes every 4-bit test reads.
    fn codes() -> Vec<u8> {
        (0..N * K / CODES_PER_BYTE)
            .map(|j| ((j * 37 + 11) & 0xFF) as u8)
            .collect()
    }

    /// The nested code book: 256 steps from -1 to 1.
    fn nested_map() -> Vec<f32> {
        let mid = (NESTED_CODES - 1) as f32 / 2.0;
        (0..NESTED_CODES).map(|i| (i as f32 - mid) / mid).collect()
    }

    fn int8_codes() -> Vec<u8> {
        (0..N * INT8_K)
            .map(|i| (((i * 53 + 7) % 255) as i32 - 127) as i8 as u8)
            .collect()
    }

    fn state(dtype: GgmlDType, nested: Option<Nested>) -> QuantState {
        QuantState {
            blocksize: BLOCK,
            dtype,
            n: N,
            k: K,
            nested,
        }
    }

    /// A 4-bit projection held in its state's width.
    fn exact(state: QuantState) -> Projection {
        Projection::FourBit {
            state,
            held: state.dtype,
        }
    }

    /// The block formats of about 4.5 bits per value the tree writes, candidates to hold a
    /// 4-bit projection.
    const CANDIDATES: [GgmlDType; 4] = [
        GgmlDType::Iq4Nl,
        GgmlDType::Iq4Xs,
        GgmlDType::Q4K,
        GgmlDType::Q4_0,
    ];

    /// Outputs and inputs of a synthetic projection: rows of whole blocks of every candidate.
    const SYNTHETIC: [usize; 2] = [32, 1024];

    /// Row lengths the choice of a held format is checked at: rows that fill the blocks of
    /// every candidate, of some, and of none.
    const ROW_LENGTHS: [usize; 5] = [48, 64, 128, 256, 1024];

    /// Inputs between 2 outliers of a synthetic projection.
    const OUTLIER_EVERY: usize = 211;

    /// How far an outlier of a synthetic projection lies beyond the spread of its row.
    const OUTLIER_SCALE: f32 = 6.0;

    /// Normal deviates of a fixed `seed`.
    fn normals(count: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uniform = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..count)
            .map(|_| {
                let (u, v) = (uniform(), uniform());
                ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
            })
            .collect()
    }

    /// The packed codes and F32 block scales of a synthetic projection of the code book `map`.
    /// Its weights are normal, each row of its own spread, with a few outliers.
    /// They are quantised as the reference quantises them: each block over its largest
    /// magnitude, each value to the nearest entry of the book.
    fn synthetic(map: &[f32], seed: u64, outliers: bool) -> (Vec<u8>, Vec<u8>) {
        let [n, k] = SYNTHETIC;
        let weights: Vec<f32> = normals(n * k, seed)
            .into_iter()
            .enumerate()
            .map(|(at, v)| {
                let spread = (1 + at / k % 7) as f32;
                let outlier = if outliers && at % OUTLIER_EVERY == 0 {
                    OUTLIER_SCALE
                } else {
                    1.0
                };
                v * spread * outlier
            })
            .collect();
        let absmax: Vec<f32> = weights
            .chunks(BLOCK)
            .map(|b| b.iter().fold(0f32, |m, v| m.max(v.abs())))
            .collect();
        let nearest = |v: f32| {
            (0..map.len())
                .min_by(|a, b| (map[*a] - v).abs().total_cmp(&(map[*b] - v).abs()))
                .expect("a code book has entries") as u8
        };
        let codes: Vec<u8> = weights
            .chunks(BLOCK)
            .zip(&absmax)
            .flat_map(|(b, s)| b.iter().map(move |v| nearest(v / s)).collect::<Vec<_>>())
            .collect();
        let packed = codes.chunks(2).map(|c| c[0] << CODE_BITS | c[1]).collect();
        (packed, le(&absmax))
    }

    /// The error of the rows `write_rows` writes in `format` against the values of `stored`:
    /// the root mean square of the differences over that of the values.
    fn relative_error(stored: &Stored4bit, format: GgmlDType) -> f32 {
        use crate::tensor::quant_cpu::to_float_bytes;
        let s = stored.state;
        let projection = Projection::FourBit {
            state: s,
            held: format,
        };
        let mut rows = vec![0u8; rows_bytes(format, s.n, s.k).unwrap()];
        let sources = [stored.packed, stored.absmax, stored.quant_map];
        write_rows(&projection, &sources, format, &mut rows).unwrap();
        let mut got = vec![0f32; s.values()];
        to_float_bytes(format, &rows, &mut got).unwrap();
        let (mut diff, mut norm) = (0f64, 0f64);
        for (at, g) in got.iter().enumerate() {
            let want = stored.value(at) as f64;
            diff += (*g as f64 - want).powi(2);
            norm += want.powi(2);
        }
        (diff / norm).sqrt() as f32
    }

    /// For each row length, the held block format is the candidate of least mean error against
    /// the reference's values of NF4 and FP4 projections, among those whose blocks fill the row.
    /// Each held format stays within the stated bound.
    /// It takes no more bits per value than the codes and F32 block scales it replaces.
    #[test]
    fn bnb_four_bit_held_format_has_the_least_error() {
        let [n, k] = SYNTHETIC;
        let mut sums = [0f32; CANDIDATES.len()];
        for (book, hex) in [("nf4", NF4_MAP), ("fp4", FP4_MAP)] {
            let map = f32_bytes(hex);
            let book_values: Vec<f32> = words(hex, 8).into_iter().map(f32::from_bits).collect();
            for width in [GgmlDType::BF16, GgmlDType::F16] {
                for (seed, outliers) in [(1, true), (2, true), (3, false), (4, false)] {
                    let (packed, absmax) = synthetic(&book_values, seed, outliers);
                    let stored = Stored4bit {
                        state: QuantState {
                            blocksize: BLOCK,
                            dtype: width,
                            n,
                            k,
                            nested: None,
                        },
                        packed: &packed,
                        absmax: &absmax,
                        quant_map: &map,
                        nested: None,
                    };
                    stored.check().unwrap();
                    for (c, format) in CANDIDATES.iter().enumerate() {
                        let error = relative_error(&stored, *format);
                        sums[c] += error;
                        if FOUR_BIT_HELD.contains(format) {
                            assert!(
                                error <= FOUR_BIT_HELD_ERROR,
                                "{book} {width:?} seed {seed}: {format:?} differs by {error}"
                            );
                        }
                    }
                }
            }
        }
        // The held format of each row length is the candidate of least mean error that fills
        // its rows.
        let state_of = |k: usize| QuantState {
            k,
            ..state(GgmlDType::BF16, None)
        };
        for k in ROW_LENGTHS {
            let least = CANDIDATES
                .iter()
                .zip(&sums)
                .filter(|(f, _)| k.is_multiple_of(f.block_size()))
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map_or(GgmlDType::BF16, |(f, _)| *f);
            assert_eq!(four_bit_held(&state_of(k), true), least, "{k}: {sums:?}");
            assert_eq!(four_bit_held(&state_of(k), false), GgmlDType::BF16);
        }
        // A held format takes no more bits per value than the codes and F32 block scales.
        let stored_bits = 8 * (K / CODES_PER_BYTE + K / BLOCK * F32_BYTES);
        for format in FOUR_BIT_HELD {
            let held_bits = 8 * format.type_size() * K / format.block_size();
            assert!(
                held_bits <= stored_bits,
                "{format:?}: {held_bits} against {stored_bits}"
            );
        }
    }

    /// The bits of every value `stored` gives, at `width` bits per value.
    fn bits_of(stored: &Stored4bit, width: GgmlDType) -> Vec<u32> {
        (0..N * K)
            .map(|at| {
                let v = stored.value(at);
                match width {
                    GgmlDType::F16 => f16::from_f32(v).to_bits() as u32,
                    GgmlDType::BF16 => bf16::from_f32(v).to_bits() as u32,
                    _ => v.to_bits(),
                }
            })
            .collect()
    }

    /// NF4 and FP4 codes over F32 block scales give the reference's values to the bit.
    #[test]
    fn bnb_nf4_and_fp4_values_are_the_reference_dequantisation() {
        let packed = codes();
        let absmax = le(&ABSMAX);
        for (map, width, want) in [
            (NF4_MAP, GgmlDType::BF16, NF4_BF16),
            (FP4_MAP, GgmlDType::F16, FP4_F16),
        ] {
            let map = f32_bytes(map);
            let stored = Stored4bit {
                state: state(width, None),
                packed: &packed,
                absmax: &absmax,
                quant_map: &map,
                nested: None,
            };
            stored.check().unwrap();
            assert_eq!(bits_of(&stored, width), words(want, 4), "{width:?}");
        }
    }

    /// Double-quantised block scales decode as the reference decodes them, and the NF4 values
    /// over them are the reference's to the bit.
    #[test]
    fn bnb_double_quantised_nf4_values_are_the_reference_dequantisation() {
        let packed = codes();
        let map = f32_bytes(NF4_MAP);
        let nested_map = le(&nested_map());
        let nested_scales = le(&[NESTED_ABSMAX]);
        let stored = Stored4bit {
            state: state(
                GgmlDType::BF16,
                Some(Nested {
                    blocksize: NESTED_BLOCK,
                    offset: NESTED_OFFSET,
                }),
            ),
            packed: &packed,
            absmax: &NESTED_CODES_STORED,
            quant_map: &map,
            nested: Some((nested_scales.as_slice(), nested_map.as_slice())),
        };
        stored.check().unwrap();
        let scales: Vec<u32> = (0..N).map(|b| stored.scale(b).to_bits()).collect();
        assert_eq!(scales, words(NESTED_SCALES, 8));
        assert_eq!(bits_of(&stored, GgmlDType::BF16), words(NESTED_BF16, 4));
    }

    /// 8-bit rows give the reference's F32 values to the bit.
    #[test]
    fn bnb_int8_values_are_the_reference_dequantisation() {
        let weight = int8_codes();
        let scb = le(&SCB);
        let stored = Stored8bit {
            weight: &weight,
            scb: &scb,
            n: N,
            k: INT8_K,
        };
        stored.check().unwrap();
        let got: Vec<u32> = (0..N)
            .flat_map(|o| (0..INT8_K).map(move |i| (o, i)))
            .map(|(o, i)| stored.value(o, i).to_bits())
            .collect();
        assert_eq!(got, words(INT8_F32, 8));
    }

    /// The rows written in the held format give the reference values back: 4-bit rows to the
    /// bit, 8-bit `Q8_0` rows within the F16 rounding of their scale.
    #[test]
    fn bnb_rows_hold_the_reference_values() {
        use crate::tensor::quant_cpu::to_float_bytes;
        let packed = codes();
        let absmax = le(&ABSMAX);
        let map = f32_bytes(NF4_MAP);
        for width in [GgmlDType::F16, GgmlDType::BF16, GgmlDType::F32] {
            let projection = exact(state(width, None));
            let mut rows = vec![0u8; rows_bytes(width, N, K).unwrap()];
            let sources = [&packed[..], &absmax[..], &map[..]];
            write_rows(&projection, &sources, width, &mut rows).unwrap();
            let mut got = vec![0f32; N * K];
            to_float_bytes(width, &rows, &mut got).unwrap();
            let stored = Stored4bit {
                state: state(width, None),
                packed: &packed,
                absmax: &absmax,
                quant_map: &map,
                nested: None,
            };
            for (at, g) in got.iter().enumerate() {
                assert_eq!(g.to_bits(), stored.value(at).to_bits(), "{width:?} {at}");
            }
        }
        let weight = int8_codes();
        let scb = le(&SCB);
        let held = eight_bit_held(INT8_K, &scb);
        assert_eq!(held, GgmlDType::Q8_0);
        let projection = Projection::EightBit {
            n: N,
            k: INT8_K,
            held,
        };
        let mut rows = vec![0u8; rows_bytes(held, N, INT8_K).unwrap()];
        write_rows(&projection, &[&weight[..], &scb[..]], held, &mut rows).unwrap();
        // The same rows written F16 hold each value to half a unit of F16.
        let mut wide = vec![0u8; rows_bytes(GgmlDType::F16, N, INT8_K).unwrap()];
        write_rows(
            &projection,
            &[&weight[..], &scb[..]],
            GgmlDType::F16,
            &mut wide,
        )
        .unwrap();
        let mut got_wide = vec![0f32; N * INT8_K];
        to_float_bytes(GgmlDType::F16, &wide, &mut got_wide).unwrap();
        let mut got = vec![0f32; N * INT8_K];
        to_float_bytes(held, &rows, &mut got).unwrap();
        let want: Vec<f32> = words(INT8_F32, 8).into_iter().map(f32::from_bits).collect();
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            // Half a unit in the last place of an F16 scale.
            assert!(
                (g - w).abs() <= w.abs() * 2f32.powi(-11),
                "{at}: {g} against {w}"
            );
            assert_eq!(got_wide[at], f16::from_f32(*w).to_f32(), "{at}");
        }
        // A 4-bit projection is written in its state's width only.
        let projection = exact(state(GgmlDType::BF16, None));
        let mut rows = vec![0u8; rows_bytes(GgmlDType::F16, N, K).unwrap()];
        let sources = [&packed[..], &absmax[..], &map[..]];
        assert!(write_rows(&projection, &sources, GgmlDType::F16, &mut rows).is_err());
    }

    /// An 8-bit projection whose rows are not whole blocks, or whose scale F16 does not hold
    /// in full, is held F16; a zero row keeps `Q8_0`.
    #[test]
    fn bnb_int8_rows_take_q8_0_only_when_it_holds_them() {
        let block = GgmlDType::Q8_0.block_size();
        assert_eq!(eight_bit_held(block, &le(&[1.0, 0.0])), GgmlDType::Q8_0);
        assert_eq!(eight_bit_held(block + 1, &le(&[1.0])), GgmlDType::F16);
        assert_eq!(eight_bit_held(block, &le(&[1e-4])), GgmlDType::F16);
        assert_eq!(
            common_held(GgmlDType::Q8_0, GgmlDType::F16),
            Some(GgmlDType::F16)
        );
        assert_eq!(common_held(GgmlDType::BF16, GgmlDType::F16), None);
    }

    /// The state blob the reference writes reads back, nested or not; a weight of other than 2
    /// dimensions and an unknown width are refused.
    #[test]
    fn bnb_state_is_read_from_its_json_bytes() {
        let nested = br#"{"quant_type": "nf4", "blocksize": 64, "dtype": "float32", "shape": [8, 64], "nested_blocksize": 256, "nested_dtype": "float32", "nested_offset": 2.6499216556549072}"#;
        let s = QuantState::parse(nested).unwrap();
        assert_eq!(
            (s.n, s.k, s.blocksize, s.dtype),
            (8, 64, 64, GgmlDType::F32)
        );
        assert_eq!(
            s.nested,
            Some(Nested {
                blocksize: 256,
                offset: 2.6499216556549072f64 as f32
            })
        );
        assert_eq!((s.blocks(), s.absmax_bytes(), s.nested_blocks()), (8, 8, 1));
        let plain =
            br#"{"quant_type": "fp4", "blocksize": 64, "dtype": "bfloat16", "shape": [8, 64]}"#;
        let s = QuantState::parse(plain).unwrap();
        assert_eq!(
            (s.dtype, s.nested, s.absmax_bytes()),
            (GgmlDType::BF16, None, 32)
        );
        assert!(
            QuantState::parse(br#"{"blocksize": 64, "dtype": "float16", "shape": [512]}"#)
                .unwrap_err()
                .contains("matrix")
        );
        assert!(
            QuantState::parse(br#"{"blocksize": 64, "dtype": "int8", "shape": [8, 64]}"#).is_err()
        );
        let names: Vec<String> = state_names("m.q_proj.weight").collect();
        assert_eq!(names[0], "m.q_proj.weight.quant_state.bitsandbytes__nf4");
        // The tensors stored beside the codes, as the reference names and types them.
        let parts = stored_parts("m.q_proj.weight", &exact(s));
        assert_eq!(
            parts,
            [
                ("m.q_proj.weight.absmax".to_string(), "F32"),
                ("m.q_proj.weight.quant_map".to_string(), "F32"),
            ]
        );
        let s = QuantState::parse(nested).unwrap();
        let parts = stored_parts("m.q_proj.weight", &exact(s));
        assert_eq!(parts.len() + 1, exact(s).sources());
        assert_eq!(parts[0].1, "U8");
        assert_eq!(parts[3].0, "m.q_proj.weight.nested_quant_map");
        let eight = Projection::EightBit {
            n: 8,
            k: 64,
            held: GgmlDType::Q8_0,
        };
        assert_eq!(
            stored_parts("m.q_proj.weight", &eight),
            [("m.q_proj.SCB".to_string(), "F32")]
        );
    }

    /// Tensors of other sizes than the state gives are refused.
    #[test]
    fn bnb_tensors_of_another_size_are_refused() {
        let packed = codes();
        let absmax = le(&ABSMAX);
        let map = f32_bytes(NF4_MAP);
        let short = Stored4bit {
            state: state(GgmlDType::F16, None),
            packed: &packed[1..],
            absmax: &absmax,
            quant_map: &map,
            nested: None,
        };
        assert!(short.check().unwrap_err().contains("weight"));
        let bare = Stored4bit {
            state: state(
                GgmlDType::F16,
                Some(Nested {
                    blocksize: NESTED_BLOCK,
                    offset: 0.0,
                }),
            ),
            packed: &packed,
            absmax: &NESTED_CODES_STORED,
            quant_map: &map,
            nested: None,
        };
        assert!(bare.check().is_err());
        let weight = int8_codes();
        let eight = Stored8bit {
            weight: &weight,
            scb: &le(&SCB[..1]),
            n: N,
            k: INT8_K,
        };
        assert!(eight.check().unwrap_err().contains("SCB"));
    }
}
