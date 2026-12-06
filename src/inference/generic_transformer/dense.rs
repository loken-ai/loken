//! A dense safetensors checkpoint presented as the tensors of a GGUF file.
//!
//! The checkpoint's shards are mapped and each tensor is listed under the name the generic
//! loader asks for (`blk.N.attn_q.weight`, `token_embd.weight`) with its stored width: F32, F16
//! or BF16 are read in place, never widened. The loader then builds the model exactly as it
//! builds one from a GGUF file. What differs is carried by the checkpoint itself: its rows are
//! in the order the framework wrote them (see `hf_rows` in the loader), and a long-context rope
//! is declared in the configuration where a GGUF file stores the table, so the table is
//! computed here.
//!
//! The class of the checkpoint names a layout (`dense_layouts.rs`): which stored tensor is which
//! of the loader's, and how the ones that differ in shape or content are made. A tensor the
//! loader reads as stored is listed in place. One it reads otherwise (a fused projection split
//! by head, experts stacked, a norm shifted by one) is an [`Assembly`], built from the stored
//! bytes when the loader asks for it and held nowhere else.

use super::dense_layouts::{layout, Layout, Rule};
use crate::inference::load::awq_loader::{frequency_factors, AwqConfigJson};
use crate::inference::load::bnb;
use crate::inference::load::gptq::{GptqPacking, StoredGptq, WORD_BITS};
use crate::inference::load::hf_config::{hf_class, lookup, lookup_b, lookup_u, LayoutKind};
use crate::tensor::quantized::gguf_file::{Content, TensorInfo, Value, VersionedMagic};
use crate::tensor::quantized::GgmlDType;
use crate::tensor::{Error, Result, Shape};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

mod block_scaled;
pub use block_scaled::{header_names, BlockScaledCheckpoint, TableRows};

/// One mapped shard, its tensors listed under loader names.
pub(super) struct DensePart {
    pub content: Content,
    pub mmap: Arc<memmap2::Mmap>,
}

/// A tensor the loader reads that no stored tensor is as it is: the bytes it is made of and
/// how they are put together.
pub(super) struct Assembly {
    dtype: GgmlDType,
    dims: Vec<usize>,
    /// The stored tensors it is made from: the part holding each, and its listing.
    srcs: Vec<(usize, TensorInfo)>,
    op: Op,
}

enum Op {
    /// Each source is `slabs` matrices of `rows` by `cols`, each transposed when `transpose`
    /// says; the rows in `pick` of every matrix, in order, one source after another.
    Gather {
        slabs: usize,
        rows: usize,
        cols: usize,
        transpose: bool,
        pick: Vec<usize>,
    },
    /// MXFP4 rows made of the blocks (first source) and block scales (second): `slabs`
    /// matrices of `rows` rows of `blocks` blocks, the rows in `pick`.
    Blocks {
        slabs: usize,
        rows: usize,
        blocks: usize,
        pick: Vec<usize>,
    },
    /// Every value through a function, written F32.
    Map(fn(f32) -> f32),
    /// Every value times a factor, written F32.
    Scale(f32),
    /// Each source pair is fp8 e4m3 bytes `[rows, cols]` and the f32 scale of each `block x
    /// block` tile, `[ceil(rows / block), ceil(cols / block)]`; the pairs are dequantised one
    /// after another, written F32.
    Fp8Blocks {
        rows: usize,
        cols: usize,
        block: usize,
    },
    /// Each run of sources is one GPTQ projection of `n` outputs over `k` inputs: its packed
    /// codes, its packed zeros, its scales in `scales` and, when `g_idx`, the group of each
    /// input.
    /// The projections are written one after another as rows of the assembly's type.
    Gptq {
        packing: GptqPacking,
        k: usize,
        n: usize,
        scales: GgmlDType,
        g_idx: bool,
    },
    /// Each run of sources is one BitsAndBytes projection of `projections`, its codes first.
    /// The projections are written one after another as rows of the assembly's type.
    Bnb { projections: Vec<bnb::Projection> },
}

/// A tensor stored as fp8 matrices with tile scales, read in place from the mapping: 1 pair for a
/// matrix, 1 pair per expert for a stack of routed experts.
pub(super) struct Fp8Tiles {
    rows: usize,
    cols: usize,
    block: usize,
    /// Per matrix: the part and listing of its bytes, then of its scales.
    pairs: Vec<[(usize, TensorInfo); 2]>,
}

impl Fp8Tiles {
    /// Each matrix as an fp8 weight over the bytes of `parts`.
    fn weights(
        &self,
        parts: &[DensePart],
    ) -> Result<Vec<crate::tensor::blockscaled::fp8::Fp8Weight>> {
        use crate::tensor::blockscaled::fp8::{Fp8Weight, ScaleFormat};
        let mapped = |(p, info): &(usize, TensorInfo)| {
            let part = &parts[*p];
            let at = (part.content.tensor_data_offset + info.offset) as usize;
            crate::tensor::mapped::MappedBytes::new(part.mmap.clone(), at, info.size_in_bytes())
        };
        self.pairs
            .iter()
            .map(|[values, scales]| {
                Fp8Weight::with_scales(
                    mapped(values)?,
                    mapped(scales)?,
                    ScaleFormat::F32,
                    self.rows,
                    self.cols,
                    self.block,
                )
            })
            .collect()
    }

    /// Bytes of the tiles and their scales as stored.
    fn stored_bytes(&self) -> u64 {
        self.pairs
            .iter()
            .flatten()
            .map(|(_, info)| info.size_in_bytes() as u64)
            .sum()
    }
}

/// The shards of a checkpoint, and the header the loader reads the model from.
pub struct DenseCheckpoint {
    pub(super) parts: Vec<DensePart>,
    /// Bytes of tensors the checkpoint does not store but the loader reads, with the part that
    /// lists them.
    pub(super) computed: (Content, Vec<u8>),
    /// The tensors made from stored ones, by the loader's name.
    pub(super) assembled: HashMap<String, Assembly>,
    /// The tensors stored as fp8 tiles, by the loader's name: the host reads them in place.
    pub(super) fp8: HashMap<String, Fp8Tiles>,
    /// The metadata of `base` and every tensor of every part.
    pub content: Content,
    /// Rotary lanes are paired as a GGUF file pairs them (adjacent), which a vendor's native
    /// layout does; the framework's layout pairs each lane with the one half a head away.
    pub adjacent_rope: bool,
    /// The layout reads an output head: false for a model whose class has none.
    pub has_head: bool,
    /// The layout reads a token table: false for a model fed by embeddings alone.
    pub has_token_table: bool,
    /// The layout reads tensors outside the blocks: false for a model whose last block gives
    /// its output, with no final norm.
    pub has_final_norm: bool,
    /// The ungated feed-forward runs the error-function GELU.
    pub erf_gelu: bool,
    /// A card holds the stored 16-bit float weights at F32.
    pub wide_floats: bool,
}

/// One tensor of a shard: its name, the shard, stored type, dimensions and start in the data.
#[derive(Clone)]
struct Listed {
    name: String,
    part: usize,
    dtype: String,
    shape: Vec<usize>,
    start: u64,
}

/// The tensors a layout makes of a listing: those read in place and those assembled.
#[derive(Default)]
struct Translation {
    direct: HashMap<String, (usize, TensorInfo)>,
    assembled: HashMap<String, Assembly>,
    fp8: HashMap<String, Fp8Tiles>,
}

fn dtype_of(s: &str) -> Option<GgmlDType> {
    Some(match s {
        "F32" => GgmlDType::F32,
        "F16" => GgmlDType::F16,
        "BF16" => GgmlDType::BF16,
        // Raw bytes: the blocks and scales of a quantised stack, and the fp8 values whose
        // block scales sit in a tensor of their own.
        "U8" | "F8_E4M3" => GgmlDType::I8,
        _ => return None,
    })
}

fn float_dtype(l: &Listed) -> Result<GgmlDType> {
    match dtype_of(&l.dtype) {
        Some(d) if d != GgmlDType::I8 => Ok(d),
        _ => Err(Error(format!(
            "{} is {}; dense checkpoints are F32, F16 or BF16",
            l.name, l.dtype
        ))),
    }
}

/// The layout a checkpoint's class names, the vendor's own for a native one.
fn layout_of(cfg: &AwqConfigJson) -> Result<&'static Layout> {
    let kind = if cfg.native {
        LayoutKind::Native
    } else {
        match hf_class(&cfg.hf_arch) {
            Some(c) => c.layout,
            None => {
                return Err(Error(format!(
                    "no tensor layout for class {:?}",
                    cfg.hf_arch
                )))
            }
        }
    };
    Ok(layout(kind))
}

/// Whether `part` is the part of a block `template` names; `{e}` stands for an expert's index,
/// which is returned.
fn matches(template: &str, part: &str) -> Option<Option<usize>> {
    match template.split_once("{e}") {
        None => (template == part).then_some(None),
        Some((pre, post)) => part
            .strip_prefix(pre)?
            .strip_suffix(post)?
            .parse::<usize>()
            .ok()
            .map(Some),
    }
}

/// What the configuration says about the shapes a rule needs.
struct Shapes {
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    experts: usize,
    groups: usize,
    delta: (usize, usize, usize, usize),
    grouped_qkv: bool,
    /// Side of the square tiles the checkpoint's fp8 weights are scaled in.
    fp8_block: Option<usize>,
    /// How the checkpoint packs its GPTQ projections.
    gptq: Option<GptqPacking>,
    /// The checkpoint's BitsAndBytes projections, by the name of their weight.
    bnb: BnbProjections,
}

impl Shapes {
    fn of(cfg: &AwqConfigJson) -> Self {
        let r = &cfg.root;
        let u = |keys: &[&str]| lookup_u(r, keys);
        Self {
            n_head: cfg.n_head,
            n_kv: cfg.n_kv_head,
            head_dim: cfg.head_dim.unwrap_or(cfg.hidden_size / cfg.n_head.max(1)),
            experts: u(&[
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
                "moe_num_experts",
                "ffn_config.moe_num_experts",
                "moe.num_experts",
            ])
            .unwrap_or(0),
            // ARCH-NAME-EXEMPT: the keys of a configuration that name a state-space model's groups.
            groups: u(&["n_groups", "mamba_n_groups"]).unwrap_or(1),
            delta: (
                u(&["linear_num_key_heads"]).unwrap_or(0),
                u(&["linear_key_head_dim"]).unwrap_or(0),
                u(&["linear_num_value_heads"]).unwrap_or(0),
                u(&["linear_value_head_dim"]).unwrap_or(0),
            ),
            grouped_qkv: lookup_b(r, &["new_decoder_architecture"]) == Some(true)
                || lookup_b(r, &["multi_query"]) == Some(false),
            fp8_block: fp8_block_of(r),
            gptq: None,
            bnb: BnbProjections::new(),
        }
    }
}

/// The type a GPTQ projection's listing carries: its stored tensors are named beside it.
const GPTQ_LISTING: &str = "GPTQ";

/// How a GPTQ `quantization_config` packs the checkpoint's projections.
/// `None` for a configuration of another method.
fn gptq_of(root: &serde_json::Value) -> Result<Option<GptqPacking>> {
    let Some(qc) = crate::inference::load::hf_config::lookup(root, &["quantization_config"]) else {
        return Ok(None);
    };
    GptqPacking::of(qc).transpose().map_err(Error)
}

/// Bytes of one value of a stored type, `None` for a type no GPTQ tensor takes.
fn gptq_width(dtype: &str) -> Option<usize> {
    match dtype {
        "I32" | "U32" | "F32" => Some(4),
        "F16" | "BF16" => Some(2),
        _ => None,
    }
}

/// `items` with a listing `<stem>.weight` of `[n, k]` for each GPTQ projection `<stem>.qweight`.
/// The layout's rules then name the projection as they name a float one.
fn with_gptq(items: &[Listed], packing: &GptqPacking) -> Result<Vec<Listed>> {
    let mut out = items.to_vec();
    for l in items {
        let Some(stem) = l.name.strip_suffix(".qweight") else {
            continue;
        };
        let [rows, n] = l.shape[..] else {
            return Err(Error(format!("{}: GPTQ codes are a matrix", l.name)));
        };
        if !(rows * WORD_BITS).is_multiple_of(packing.bits) {
            return Err(Error(format!(
                "{}: {rows} rows of words do not hold whole {}-bit codes",
                l.name, packing.bits
            )));
        }
        out.push(Listed {
            name: format!("{stem}.weight"),
            part: l.part,
            dtype: GPTQ_LISTING.to_string(),
            shape: vec![n, rows * WORD_BITS / packing.bits],
            start: l.start,
        });
    }
    Ok(out)
}

/// The stored tensors of one GPTQ projection and how they are read.
struct GptqParts {
    srcs: Vec<(usize, TensorInfo)>,
    op: Op,
    held: GgmlDType,
}

impl GptqParts {
    /// The width of the scales and whether the groups are stored: what the experts of one
    /// stack share.
    fn read(&self) -> Option<(GgmlDType, bool)> {
        match self.op {
            Op::Gptq { scales, g_idx, .. } => Some((scales, g_idx)),
            _ => None,
        }
    }
}

/// The type a BitsAndBytes projection's listing carries: its stored tensors are named beside
/// it.
const BNB_LISTING: &str = "BNB";

/// The BitsAndBytes projections of a checkpoint, by the name of their weight.
type BnbProjections = HashMap<String, bnb::Projection>;

/// Bytes of one value of a stored type, `None` for a type no rule reads.
fn stored_width(dtype: &str) -> Option<usize> {
    match dtype {
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

/// `items` with each BitsAndBytes weight listed as the `[n, k]` matrix it holds, and what each
/// one is.
/// The layout's rules then name the projection as they name a float one.
///
/// `read` gives the stored bytes of a listing.
/// Only small tensors are read: the state of a 4-bit weight, the row scales and the layout of
/// an 8-bit one.
/// A 4-bit projection takes the format [`bnb::four_bit_held`] gives at `level`, the level of the
/// load.
/// A checkpoint whose `quantization_config` is not a BitsAndBytes one is returned as listed.
fn with_bnb<'a>(
    items: Vec<Listed>,
    cfg: &AwqConfigJson,
    level: crate::inference::engine::llm_engine::Fidelity,
    read: impl Fn(&Listed) -> Option<&'a [u8]>,
) -> Result<(Vec<Listed>, BnbProjections)> {
    let quantised = crate::inference::load::hf_config::lookup(&cfg.root, &["quantization_config"])
        .is_some_and(bnb::is_bnb);
    if !quantised {
        return Ok((items, BnbProjections::new()));
    }
    let by_name: HashMap<&str, &Listed> = items.iter().map(|l| (l.name.as_str(), l)).collect();
    let bytes = |l: &Listed| {
        read(l).ok_or_else(|| Error(format!("{}: its stored bytes do not read", l.name)))
    };
    // The fidelity level of the load decides the format of a 4-bit projection.
    let narrows = level.narrows();
    let mut found = BnbProjections::new();
    for l in &items {
        let Some(stem) = l.name.strip_suffix(".weight") else {
            continue;
        };
        let state = bnb::state_names(&l.name).find_map(|n| by_name.get(n.as_str()).copied());
        let projection = if let Some(blob) = state {
            let s = bnb::QuantState::parse(bytes(blob)?)
                .map_err(|e| Error(format!("{}: {e}", blob.name)))?;
            if l.dtype != "U8" || l.shape.iter().product::<usize>() != s.packed_bytes() {
                return Err(Error(format!(
                    "{}: stored {:?} {}, {} bytes of 4-bit codes wanted for [{}, {}]",
                    l.name,
                    l.shape,
                    l.dtype,
                    s.packed_bytes(),
                    s.n,
                    s.k
                )));
            }
            bnb::Projection::FourBit {
                held: bnb::four_bit_held(&s, narrows),
                state: s,
            }
        } else if let Some(scb) = by_name.get(bnb::row_scales_name(stem).as_str()) {
            let [n, k] = l.shape[..] else {
                return Err(Error(format!("{}: 8-bit codes are a matrix", l.name)));
            };
            if !matches!(l.dtype.as_str(), "I8" | "U8") || scb.dtype != "F32" || scb.shape != [n] {
                return Err(Error(format!(
                    "{}: stored {} beside {} {:?}: I8 codes and {n} F32 row scales wanted",
                    l.name, l.dtype, scb.name, scb.shape
                )));
            }
            if let Some(layout) = by_name.get(bnb::layout_name(stem).as_str()) {
                let rows = bnb::rows_layout(bytes(layout)?);
                if !rows {
                    return Err(Error(format!(
                        "{}: 8-bit codes not stored as rows",
                        layout.name
                    )));
                }
            }
            bnb::Projection::EightBit {
                n,
                k,
                held: bnb::eight_bit_held(k, bytes(scb)?),
            }
        } else {
            continue;
        };
        found.insert(l.name.clone(), projection);
    }
    let items = items
        .into_iter()
        .map(|l| match found.get(&l.name) {
            Some(p) => Listed {
                dtype: BNB_LISTING.to_string(),
                shape: p.dims().to_vec(),
                ..l
            },
            None => l,
        })
        .collect();
    Ok((items, found))
}

/// Side of the square tiles an fp8 `quantization_config` scales its weights in; `None` for a
/// configuration without fp8 tiles or with tiles that are not square.
fn fp8_block_of(root: &serde_json::Value) -> Option<usize> {
    let qc = crate::inference::load::hf_config::lookup(root, &["quantization_config"])?;
    let size = qc.get("weight_block_size")?.as_array()?;
    match (size.first()?.as_u64()?, size.get(1)?.as_u64()?) {
        (r, c) if r == c && r > 0 => Some(r as usize),
        _ => None,
    }
}

/// The names the tensor that holds the tile scales of the fp8 weight `name` takes: the
/// framework's `<stem>.weight_scale_inv`, then a vendor's `<stem>.qscale_weight`.
fn fp8_scale_names(name: &str) -> [String; 2] {
    let vendor = match name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.qscale_weight"),
        None => format!("{name}.qscale_weight"),
    };
    [format!("{name}_scale_inv"), vendor]
}

/// The name of the tensor that holds the tile scales of the fp8 weight `name`.
fn fp8_scales_of(name: &str) -> String {
    fp8_scale_names(name)[0].clone()
}

/// The rows of a fused projection grouped by key-value head, as query rows, key rows and
/// value rows in turn.
fn grouped_rows(n_head: usize, n_kv: usize, head_dim: usize) -> Vec<usize> {
    let group = n_head / n_kv.max(1);
    let size = group + 2;
    let block = |kv: usize, j: usize| (kv * size + j) * head_dim..(kv * size + j + 1) * head_dim;
    let mut rows = Vec::with_capacity((n_head + 2 * n_kv) * head_dim);
    for kv in 0..n_kv {
        for j in 0..group {
            rows.extend(block(kv, j));
        }
    }
    for j in [group, group + 1] {
        for kv in 0..n_kv {
            rows.extend(block(kv, j));
        }
    }
    rows
}

/// The rows of the delta rule's `qkvz` projection, grouped by key head (its query, key, values
/// and gate in turn): the `qkv` rows of every head, and the gate's.
fn delta_rows(shapes: (usize, usize, usize, usize)) -> (Vec<usize>, Vec<usize>) {
    let (kh, kd, vh, vd) = shapes;
    let per = vh / kh.max(1) * vd;
    let group = 2 * kd + 2 * per;
    let mut qkv = Vec::new();
    for (offset, len) in [(0, kd), (kd, kd), (2 * kd, per)] {
        for g in 0..kh {
            qkv.extend(g * group + offset..g * group + offset + len);
        }
    }
    let z = (0..kh)
        .flat_map(|g| g * group + 2 * kd + per..(g + 1) * group)
        .collect();
    (qkv, z)
}

/// The blocks a stored `_blocks` tensor holds, and the name of its scales.
fn scales_of(name: &str) -> String {
    name.replace("_blocks", "_scales")
}

impl Translation {
    fn put_view(&mut self, name: String, l: &Listed, dims: Vec<usize>) -> Result<()> {
        let dtype = float_dtype(l)?;
        let info = TensorInfo {
            ggml_dtype: dtype,
            shape: Shape::from(dims),
            offset: l.start,
        };
        self.direct.insert(name, (l.part, info));
        Ok(())
    }

    fn put_assembly(&mut self, name: String, a: Assembly) {
        self.assembled.insert(name, a);
    }

    fn source(l: &Listed) -> Result<(usize, TensorInfo)> {
        Ok((
            l.part,
            TensorInfo {
                ggml_dtype: dtype_of(&l.dtype).ok_or_else(|| {
                    Error(format!("{} is {}, which no rule reads", l.name, l.dtype))
                })?,
                shape: Shape::from(l.shape.clone()),
                offset: l.start,
            },
        ))
    }

    /// The fp8 pair of a weight `l`: its bytes and the tile scales the checkpoint stores beside
    /// them, with the tile side the configuration gives.
    fn fp8_pair(
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
    ) -> Result<([(usize, TensorInfo); 2], usize)> {
        let block = shapes.fp8_block.ok_or_else(|| {
            Error(format!(
                "{} is fp8 and the configuration gives no square weight_block_size",
                l.name
            ))
        })?;
        let [rows, cols] = l.shape[..] else {
            return Err(Error(format!("{}: an fp8 weight is a matrix", l.name)));
        };
        let scales = fp8_scale_names(&l.name)
            .iter()
            .find_map(|n| by_name.get(n.as_str()))
            .ok_or_else(|| Error(format!("{} has no {}", l.name, fp8_scales_of(&l.name))))?;
        let tiles = vec![rows.div_ceil(block), cols.div_ceil(block)];
        if scales.dtype != "F32" || scales.shape != tiles {
            return Err(Error(format!(
                "{}: scales {:?} {} do not tile [{rows}, {cols}] by {block}: {tiles:?} f32 wanted",
                l.name, scales.shape, scales.dtype
            )));
        }
        Ok(([Self::source(l)?, Self::source(scales)?], block))
    }

    /// An fp8 weight read as stored: dequantised to F32 when the loader asks for it.
    fn apply_fp8(
        &mut self,
        rule: Rule,
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
        name: &dyn Fn(&str) -> String,
    ) -> Result<()> {
        let Rule::Same(t) = rule else {
            return Err(Error(format!(
                "{} is fp8, which is read as stored and cannot be reshaped",
                l.name
            )));
        };
        let (pair, block) = Self::fp8_pair(l, by_name, shapes)?;
        let (rows, cols) = (l.shape[0], l.shape[1]);
        // A card widens the matrix; the host reads its tiles in place.
        self.put_assembly(
            name(t),
            Assembly {
                dtype: GgmlDType::F32,
                dims: l.shape.clone(),
                srcs: pair.iter().map(|(p, i)| (*p, info_clone(i))).collect(),
                op: Op::Fp8Blocks { rows, cols, block },
            },
        );
        self.fp8.insert(
            name(t),
            Fp8Tiles {
                rows,
                cols,
                block,
                pairs: vec![pair],
            },
        );
        Ok(())
    }

    /// The stored tensors of the GPTQ projection listed as `l`, checked against its shape.
    fn gptq_parts(
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
    ) -> Result<GptqParts> {
        let packing = shapes.gptq.ok_or_else(|| {
            Error(format!(
                "{}: GPTQ codes without a GPTQ configuration",
                l.name
            ))
        })?;
        let stem = l.name.strip_suffix(".weight").unwrap_or(&l.name);
        let [n, k] = l.shape[..] else {
            return Err(Error(format!("{}: a GPTQ projection is a matrix", l.name)));
        };
        let (bits, groups) = (packing.bits, packing.groups(k));
        if !(n * bits).is_multiple_of(WORD_BITS) {
            return Err(Error(format!(
                "{stem}: {n} outputs do not pack whole words of {bits}-bit zeros"
            )));
        }
        let tensor = |leaf: &str, want: &[usize]| -> Result<Option<(usize, TensorInfo, String)>> {
            let name = format!("{stem}.{leaf}");
            let Some(t) = by_name.get(name.as_str()) else {
                return Ok(None);
            };
            let width = gptq_width(&t.dtype).ok_or_else(|| {
                Error(format!("{name} is {}, which GPTQ does not store", t.dtype))
            })?;
            if t.shape != want {
                return Err(Error(format!(
                    "{name}: stored {:?}, {want:?} wanted for {n} outputs over {k} inputs",
                    t.shape
                )));
            }
            let info = TensorInfo {
                ggml_dtype: GgmlDType::I8,
                shape: Shape::from(vec![want.iter().product::<usize>() * width]),
                offset: t.start,
            };
            Ok(Some((t.part, info, t.dtype.clone())))
        };
        let needed = |leaf: &str, want: &[usize]| {
            tensor(leaf, want)?.ok_or_else(|| Error(format!("{stem} has no {leaf}")))
        };
        let qweight = needed("qweight", &[k * bits / WORD_BITS, n])?;
        let qzeros = needed("qzeros", &[groups, n * bits / WORD_BITS])?;
        let scales = needed("scales", &[groups, n])?;
        let g_idx = tensor("g_idx", &[k])?;
        let scales_format = match scales.2.as_str() {
            "F16" => GgmlDType::F16,
            "BF16" => GgmlDType::BF16,
            "F32" => GgmlDType::F32,
            other => return Err(Error(format!("{stem}.scales is {other}"))),
        };
        let op = Op::Gptq {
            packing,
            k,
            n,
            scales: scales_format,
            g_idx: g_idx.is_some(),
        };
        let srcs = [Some(qweight), Some(qzeros), Some(scales), g_idx]
            .into_iter()
            .flatten()
            .map(|(part, info, _)| (part, info))
            .collect();
        Ok(GptqParts {
            srcs,
            op,
            held: packing.held_format(k, scales_format),
        })
    }

    /// A GPTQ projection read whole: unpacked into the format its packing holds it in.
    fn apply_gptq(
        &mut self,
        rule: Rule,
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
        name: &dyn Fn(&str) -> String,
    ) -> Result<()> {
        let t = match rule {
            Rule::Same(t) => t,
            Rule::Qkv(t) if !shapes.grouped_qkv => t,
            other => {
                return Err(Error(format!(
                    "{} is GPTQ, which is read whole and cannot be read by {other:?}",
                    l.name
                )))
            }
        };
        let parts = Self::gptq_parts(l, by_name, shapes)?;
        self.put_assembly(
            name(t),
            Assembly {
                dtype: parts.held,
                dims: l.shape.clone(),
                srcs: parts.srcs,
                op: parts.op,
            },
        );
        Ok(())
    }

    /// The stored tensors of the BitsAndBytes projection listed as `l`, its codes first, and
    /// what the projection is.
    fn bnb_parts(
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
    ) -> Result<(Vec<(usize, TensorInfo)>, bnb::Projection)> {
        let projection = *shapes
            .bnb
            .get(&l.name)
            .ok_or_else(|| Error(format!("{}: BitsAndBytes codes without a state", l.name)))?;
        let raw = |t: &Listed, bytes: usize| {
            let info = TensorInfo {
                ggml_dtype: GgmlDType::I8,
                shape: Shape::from(vec![bytes]),
                offset: t.start,
            };
            (t.part, info)
        };
        let mut srcs = vec![raw(l, projection.code_bytes())];
        for (part, dtype) in bnb::stored_parts(&l.name, &projection) {
            let t = by_name
                .get(part.as_str())
                .ok_or_else(|| Error(format!("{} has no {part}", l.name)))?;
            let width = stored_width(&t.dtype).filter(|_| t.dtype == dtype);
            let Some(width) = width else {
                return Err(Error(format!("{part} is {}: {dtype} wanted", t.dtype)));
            };
            srcs.push(raw(t, t.shape.iter().product::<usize>() * width));
        }
        Ok((srcs, projection))
    }

    /// A BitsAndBytes projection read whole: decoded into the format it is held in.
    fn apply_bnb(
        &mut self,
        rule: Rule,
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
        name: &dyn Fn(&str) -> String,
    ) -> Result<()> {
        let t = match rule {
            Rule::Same(t) => t,
            Rule::Qkv(t) if !shapes.grouped_qkv => t,
            other => {
                return Err(Error(format!(
                    "{} is BitsAndBytes, which is read whole and cannot be read by {other:?}",
                    l.name
                )))
            }
        };
        let (srcs, projection) = Self::bnb_parts(l, by_name, shapes)?;
        self.put_assembly(
            name(t),
            Assembly {
                dtype: projection.held(),
                dims: l.shape.clone(),
                srcs,
                op: Op::Bnb {
                    projections: vec![projection],
                },
            },
        );
        Ok(())
    }

    /// `rule` applied to the stored tensor `l`, its results named `name(tail)`.
    fn apply(
        &mut self,
        rule: Rule,
        l: &Listed,
        by_name: &HashMap<&str, &Listed>,
        shapes: &Shapes,
        name: &dyn Fn(&str) -> String,
    ) -> Result<()> {
        if l.dtype == "F8_E4M3" {
            return self.apply_fp8(rule, l, by_name, shapes, name);
        }
        if l.dtype == GPTQ_LISTING {
            return self.apply_gptq(rule, l, by_name, shapes, name);
        }
        if l.dtype == BNB_LISTING {
            return self.apply_bnb(rule, l, by_name, shapes, name);
        }
        let dims = &l.shape;
        let cols = if dims.len() >= 2 {
            dims[dims.len() - 1]
        } else {
            1
        };
        let bad = |what: &str| {
            Error(format!(
                "{}: stored {:?} is not {what} of the checkpoint's configuration",
                l.name, l.shape
            ))
        };
        let gather = |dtype: GgmlDType, out: Vec<usize>, op: Op| Assembly {
            dtype,
            dims: out,
            srcs: vec![Self::source(l).expect("a gathered source has a dtype")],
            op,
        };
        match rule {
            Rule::Same(t) => self.put_view(name(t), l, dims.clone())?,
            Rule::PlusOne(t) => {
                float_dtype(l)?;
                self.put_assembly(
                    name(t),
                    gather(GgmlDType::F32, dims.clone(), Op::Map(|x| x + 1.0)),
                );
            }
            Rule::InvExp(t) => {
                float_dtype(l)?;
                self.put_assembly(
                    name(t),
                    gather(GgmlDType::F32, dims.clone(), Op::Map(|x| (-x).exp())),
                );
            }
            Rule::NegExp(t) | Rule::NegExpColumn(t) => {
                float_dtype(l)?;
                let mut out = dims.clone();
                if matches!(rule, Rule::NegExpColumn(_)) {
                    out.push(1);
                }
                self.put_assembly(name(t), gather(GgmlDType::F32, out, Op::Map(|x| -x.exp())));
            }
            Rule::Squeeze(t) => {
                if dims.len() != 3 || dims[1] != 1 {
                    return Err(bad("a stack of one-wide filters"));
                }
                self.put_view(name(t), l, vec![dims[0], dims[2]])?;
            }
            Rule::Flatten(t) => {
                if dims.len() != 2 || dims[0] != 1 {
                    return Err(bad("a single row"));
                }
                self.put_view(name(t), l, vec![dims[1]])?;
            }
            Rule::Column(t) => self.put_view(name(t), l, vec![dims[0], 1])?,
            Rule::Groups(t) => {
                let g = shapes.groups.max(1);
                if dims.len() != 1 || !dims[0].is_multiple_of(g) {
                    return Err(bad("a vector of whole groups"));
                }
                self.put_view(name(t), l, vec![g, dims[0] / g])?;
            }
            Rule::Experts(t) => {
                let e = shapes.experts;
                if e == 0 || dims.len() != 2 || !dims[0].is_multiple_of(e) {
                    return Err(bad("a flat stack of experts"));
                }
                self.put_view(name(t), l, vec![e, dims[0] / e, dims[1]])?;
            }
            Rule::Qkv(t) | Rule::Grouped(t) => {
                let grouped = matches!(rule, Rule::Grouped(_)) || shapes.grouped_qkv;
                if !grouped {
                    return self.put_view(name(t), l, dims.clone());
                }
                let want = (shapes.n_head + 2 * shapes.n_kv) * shapes.head_dim;
                if dims[0] != want {
                    return Err(bad("a fused projection of the heads"));
                }
                let pick = grouped_rows(shapes.n_head, shapes.n_kv, shapes.head_dim);
                let op = Op::Gather {
                    slabs: 1,
                    rows: dims[0],
                    cols,
                    transpose: false,
                    pick,
                };
                self.put_assembly(name(t), gather(float_dtype(l)?, dims.clone(), op));
            }
            Rule::Qkvz => {
                let (kh, kd, vh, vd) = shapes.delta;
                let (qkv, z) = delta_rows(shapes.delta);
                if dims[0] != 2 * kh * kd + 2 * vh * vd {
                    return Err(bad("a fused projection of the delta rule"));
                }
                for (t, pick) in [("attn_qkv.weight", qkv), ("attn_gate.weight", z)] {
                    let mut out = dims.clone();
                    out[0] = pick.len();
                    let op = Op::Gather {
                        slabs: 1,
                        rows: dims[0],
                        cols,
                        transpose: false,
                        pick,
                    };
                    self.put_assembly(name(t), gather(float_dtype(l)?, out, op));
                }
            }
            Rule::Half(t, second) => {
                if dims.len() != 3 || !dims[1].is_multiple_of(2) {
                    return Err(bad("a stack of experts of two halves"));
                }
                let half = dims[1] / 2;
                let pick = (0..half)
                    .map(|r| r + if second { half } else { 0 })
                    .collect();
                let op = Op::Gather {
                    slabs: dims[0],
                    rows: dims[1],
                    cols,
                    transpose: false,
                    pick,
                };
                self.put_assembly(
                    name(t),
                    gather(float_dtype(l)?, vec![dims[0], half, cols], op),
                );
            }
            Rule::Alternating(t, odd) => {
                if dims.len() != 3 || !dims[2].is_multiple_of(2) {
                    return Err(bad("a stack of experts of alternating columns"));
                }
                let half = dims[2] / 2;
                let pick = (0..half).map(|r| 2 * r + usize::from(odd)).collect();
                let op = Op::Gather {
                    slabs: dims[0],
                    rows: dims[1],
                    cols: dims[2],
                    transpose: true,
                    pick,
                };
                self.put_assembly(
                    name(t),
                    gather(float_dtype(l)?, vec![dims[0], half, dims[1]], op),
                );
            }
            Rule::AlternatingBias(t, odd) => {
                if dims.len() != 2 || !dims[1].is_multiple_of(2) {
                    return Err(bad("a bias of alternating columns"));
                }
                let (e, half) = (dims[0], dims[1] / 2);
                let pick = (0..e)
                    .flat_map(|x| (0..half).map(move |f| x * dims[1] + 2 * f + usize::from(odd)))
                    .collect();
                let op = Op::Gather {
                    slabs: 1,
                    rows: e * dims[1],
                    cols: 1,
                    transpose: false,
                    pick,
                };
                self.put_assembly(name(t), gather(float_dtype(l)?, vec![e, half], op));
            }
            Rule::Transposed(t) => {
                if dims.len() != 3 {
                    return Err(bad("a stack of matrices"));
                }
                let op = Op::Gather {
                    slabs: dims[0],
                    rows: dims[1],
                    cols: dims[2],
                    transpose: true,
                    pick: (0..dims[2]).collect(),
                };
                self.put_assembly(
                    name(t),
                    gather(float_dtype(l)?, vec![dims[0], dims[2], dims[1]], op),
                );
            }
            Rule::ExpertsTransposed(t) => {
                let e = shapes.experts;
                if e == 0 || dims.len() != 2 || !dims[0].is_multiple_of(e) {
                    return Err(bad("a flat stack of experts"));
                }
                let op = Op::Gather {
                    slabs: e,
                    rows: dims[0] / e,
                    cols: dims[1],
                    transpose: true,
                    pick: (0..dims[1]).collect(),
                };
                self.put_assembly(
                    name(t),
                    gather(float_dtype(l)?, vec![e, dims[1], dims[0] / e], op),
                );
            }
            Rule::AlternatingBlocks(t, _) | Rule::Blocks(t) => {
                let odd = matches!(rule, Rule::AlternatingBlocks(_, true));
                let scales = by_name
                    .get(scales_of(&l.name).as_str())
                    .ok_or_else(|| Error(format!("{} has no scales", l.name)))?;
                if l.shape.len() != 4 || l.shape[3] != 16 {
                    return Err(bad("MXFP4 blocks"));
                }
                let (slabs, rows, blocks) = (l.shape[0], l.shape[1], l.shape[2]);
                let alternating = matches!(rule, Rule::AlternatingBlocks(..));
                let pick: Vec<usize> = if alternating {
                    (0..rows / 2).map(|f| 2 * f + usize::from(odd)).collect()
                } else {
                    (0..rows).collect()
                };
                let out = vec![slabs, pick.len(), blocks * 32];
                self.put_assembly(
                    name(t),
                    Assembly {
                        dtype: GgmlDType::MxFp4,
                        dims: out,
                        srcs: vec![Self::source(l)?, Self::source(scales)?],
                        op: Op::Blocks {
                            slabs,
                            rows,
                            blocks,
                            pick,
                        },
                    },
                );
            }
            Rule::Stack(_) => unreachable!("stacks are built from their group"),
            Rule::DragonDepth(_) => unreachable!("a depth factor is applied with its block"),
        }
        Ok(())
    }

    /// The norm scale `l` of the Dragon block `n` times the block's depth factor, named `t`.
    fn apply_dragon_depth(
        &mut self,
        t: &str,
        l: &Listed,
        n: usize,
        cfg: &AwqConfigJson,
        name: &dyn Fn(&str) -> String,
    ) -> Result<()> {
        float_dtype(l)?;
        let factor = dragon_depth_factor(cfg, n)?;
        let source = Self::source(l)?;
        self.put_assembly(
            name(t),
            Assembly {
                dtype: GgmlDType::F32,
                dims: l.shape.clone(),
                srcs: vec![source],
                op: Op::Scale(factor),
            },
        );
        Ok(())
    }
}

/// The factor the Dragon block `n` scales its normed rows by: `1 / sqrt(n + 2)` for a checkpoint
/// trained with the first offset, `1 / sqrt(n + 1)` otherwise.
/// A checkpoint trained with unit scaling scales its projections too, which no rule reads.
fn dragon_depth_factor(cfg: &AwqConfigJson, n: usize) -> Result<f32> {
    if lookup_b(&cfg.root, &["use_uscaling"]) == Some(true) {
        return Err(Error(
            "a Dragon checkpoint trained with unit scaling scales its projections, which no \
             rule reads"
                .into(),
        ));
    }
    let offset = match lookup_b(&cfg.root, &["old_lns"]) {
        Some(true) => 2,
        _ => 1,
    };
    Ok(1.0 / ((n + offset) as f32).sqrt())
}

/// The shortest prefix the first block of `layers` is listed under.
fn blocks_prefix(items: &[Listed], layers: &str) -> Result<String> {
    let first = format!("{layers}.0.");
    items
        .iter()
        .filter_map(|l| {
            let at = l.name.find(&first)?;
            let prefix = &l.name[..at];
            (prefix.is_empty() || prefix.ends_with('.')).then(|| prefix.to_string())
        })
        .min_by_key(|p| p.len())
        .ok_or_else(|| Error(format!("the checkpoint has no {first}")))
}

/// What a layout makes of the tensors listed, or why it cannot.
#[cfg(test)]
fn translate(items: &[Listed], layout: &Layout, cfg: &AwqConfigJson) -> Result<Translation> {
    translate_under(items, layout, layout.layers, cfg, BnbProjections::new())
}

/// [`translate`] with the blocks under `layers` in place of the layout's own path, and the
/// BitsAndBytes projections [`with_bnb`] found in `items`.
fn translate_under(
    items: &[Listed],
    layout: &Layout,
    layers: &str,
    cfg: &AwqConfigJson,
    bnb: BnbProjections,
) -> Result<Translation> {
    let mut shapes = Shapes::of(cfg);
    shapes.gptq = gptq_of(&cfg.root)?;
    shapes.bnb = bnb;
    let gptq_items;
    let items = match &shapes.gptq {
        Some(packing) => {
            gptq_items = with_gptq(items, packing)?;
            &gptq_items[..]
        }
        None => items,
    };
    let by_name: HashMap<&str, &Listed> = items.iter().map(|l| (l.name.as_str(), l)).collect();
    // The model's prefix is where its embedding table is, or where its blocks are when it has
    // no table.
    let table = match layout.embed.is_empty() {
        true => None,
        false => Some(
            layout
                .embed
                .iter()
                .flat_map(|e| {
                    items
                        .iter()
                        .filter(move |l| l.name.ends_with(e) && (!layout.rooted || l.name == *e))
                        .map(move |l| (l, *e))
                })
                .min_by_key(|(l, _)| l.name.len())
                .ok_or_else(|| {
                    Error(format!(
                        "the checkpoint has no {}",
                        layout.embed.first().copied().unwrap_or("embedding table")
                    ))
                })?,
        ),
    };
    let model = match (layout.rooted, table) {
        (true, _) => String::new(),
        (false, Some((l, e))) => l.name.trim_end_matches(e).to_string(),
        (false, None) => blocks_prefix(items, layers)?,
    };
    let wrapper = model
        .trim_end_matches('.')
        .rsplit_once('.')
        .map_or(String::new(), |(w, _)| format!("{w}."));
    let mut out = Translation::default();
    if let Some((l, _)) = table {
        out.put_view("token_embd.weight".into(), l, l.shape.clone())?;
    }
    let plain = |t: &str| t.to_string();
    for (part, rule) in layout.top {
        if let Some(l) = by_name.get(format!("{model}{part}").as_str()) {
            out.apply(*rule, l, &by_name, &shapes, &plain)?;
        }
    }
    for (part, rule) in layout.head {
        let found = [wrapper.as_str(), model.as_str(), ""]
            .iter()
            .find_map(|p| by_name.get(format!("{p}{part}").as_str()));
        if let Some(l) = found {
            out.apply(*rule, l, &by_name, &shapes, &plain)?;
        }
    }
    let root = format!("{model}{layers}.");
    // Experts stored one tensor each, gathered by the tensor they stack into.
    let mut stacks: BTreeMap<String, BTreeMap<usize, &Listed>> = BTreeMap::new();
    for l in items {
        let Some(rest) = l.name.strip_prefix(root.as_str()) else {
            continue;
        };
        let Some((n, part)) = rest.split_once('.') else {
            continue;
        };
        let Ok(n) = n.parse::<usize>() else { continue };
        let block = |t: &str| format!("blk.{n}.{t}");
        let hits = layout.layer.iter().find_map(|table| {
            let hits: Vec<(Rule, Option<usize>)> = table
                .iter()
                .filter_map(|(template, rule)| matches(template, part).map(|e| (*rule, e)))
                .collect();
            (!hits.is_empty()).then_some(hits)
        });
        for (rule, expert) in hits.unwrap_or_default() {
            match (rule, expert) {
                (Rule::Stack(t), Some(e)) => {
                    stacks.entry(block(t)).or_default().insert(e, l);
                }
                (Rule::DragonDepth(t), _) => out.apply_dragon_depth(t, l, n, cfg, &block)?,
                _ => out.apply(rule, l, &by_name, &shapes, &block)?,
            }
        }
    }
    for (name, experts) in stacks {
        let count = experts.len();
        if experts.keys().copied().ne(0..count) {
            return Err(Error(format!("{name}: experts are not numbered from 0")));
        }
        let first = experts.values().next().expect("a stack has an expert");
        if first.dtype == GPTQ_LISTING {
            // Each expert is unpacked in turn into one stack of the held format.
            let head = Translation::gptq_parts(first, &by_name, &shapes)?;
            let mut srcs = Vec::new();
            for l in experts.values() {
                let parts = Translation::gptq_parts(l, &by_name, &shapes)?;
                if l.shape != first.shape || parts.held != head.held || parts.read() != head.read()
                {
                    return Err(Error(format!("{name}: experts differ in shape or type")));
                }
                srcs.extend(parts.srcs);
            }
            let mut dims = vec![count];
            dims.extend(first.shape.iter());
            out.put_assembly(
                name,
                Assembly {
                    dtype: head.held,
                    dims,
                    srcs,
                    op: head.op,
                },
            );
            continue;
        }
        if first.dtype == BNB_LISTING {
            // Each expert is decoded in turn into one stack of a format that holds them all.
            let (mut srcs, mut projections, mut held) = (Vec::new(), Vec::new(), None);
            for l in experts.values() {
                let (s, p) = Translation::bnb_parts(l, &by_name, &shapes)?;
                let common = match held {
                    None => Some(p.held()),
                    Some(h) => bnb::common_held(h, p.held()),
                };
                if l.shape != first.shape || common.is_none() {
                    return Err(Error(format!("{name}: experts differ in shape or type")));
                }
                held = common;
                srcs.extend(s);
                projections.push(p);
            }
            let mut dims = vec![count];
            dims.extend(first.shape.iter());
            out.put_assembly(
                name,
                Assembly {
                    dtype: held.expect("a stack has an expert"),
                    dims,
                    srcs,
                    op: Op::Bnb { projections },
                },
            );
            continue;
        }
        if first.dtype == "F8_E4M3" {
            // The experts stay fp8 in the mapping: each is read in place, never widened.
            let mut pairs = Vec::new();
            for l in experts.values() {
                if l.shape != first.shape || l.dtype != first.dtype {
                    return Err(Error(format!("{name}: experts differ in shape or type")));
                }
                pairs.push(Translation::fp8_pair(l, &by_name, &shapes)?.0);
            }
            let block = Translation::fp8_pair(first, &by_name, &shapes)?.1;
            let (rows, cols) = (first.shape[0], first.shape[1]);
            out.fp8.insert(
                name,
                Fp8Tiles {
                    rows,
                    cols,
                    block,
                    pairs,
                },
            );
            continue;
        }
        let dtype = float_dtype(first)?;
        let mut srcs = Vec::new();
        for l in experts.values() {
            if l.shape != first.shape || float_dtype(l)? != dtype {
                return Err(Error(format!("{name}: experts differ in shape or type")));
            }
            srcs.push(Translation::source(l)?);
        }
        let rows = first.shape[0];
        let cols = first.shape.get(1).copied().unwrap_or(1);
        let mut dims = vec![count];
        dims.extend(first.shape.iter());
        out.put_assembly(
            name,
            Assembly {
                dtype,
                dims,
                srcs,
                op: Op::Gather {
                    slabs: 1,
                    rows,
                    cols,
                    transpose: false,
                    pick: (0..rows).collect(),
                },
            },
        );
    }
    Ok(out)
}

fn listing_of(mapped: &[(Arc<memmap2::Mmap>, Vec<RawTensor>, u64)]) -> Vec<Listed> {
    mapped
        .iter()
        .enumerate()
        .flat_map(|(part, (_, tensors, _))| {
            tensors.iter().map(move |t| Listed {
                name: t.0.clone(),
                part,
                dtype: t.1.clone(),
                shape: t.2.clone(),
                start: t.3,
            })
        })
        .collect()
}

/// Bytes the text model's blocks take as stored, and bytes its head takes uploaded as F16 (the
/// embedding table standing in for an absent head), for a checkpoint's mapped shards. Tensors
/// of other parts of a composite model (a speech tower) count for neither.
/// A projection counts in the format it is held in at `level`.
pub fn text_bytes(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    cfg: &AwqConfigJson,
    level: crate::inference::engine::llm_engine::Fidelity,
) -> Option<(u64, u64)> {
    text_bytes_under(st, cfg, None, false, level)
}

/// [`text_bytes`] with the blocks under `layers` when it is given, and the blocks' 16-bit
/// floats counted at F32 when `wide_floats`.
pub fn text_bytes_under(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    cfg: &AwqConfigJson,
    layers: Option<&str>,
    wide_floats: bool,
    level: crate::inference::engine::llm_engine::Fidelity,
) -> Option<(u64, u64)> {
    let sizes: HashMap<String, usize> = st.byte_sizes().into_iter().collect();
    let items: Vec<Listed> = st
        .names()
        .iter()
        .filter_map(|n| {
            let shape = st.shape_of(n)?;
            let elems: usize = shape.iter().product::<usize>().max(1);
            let dtype = match sizes.get(*n)? / elems {
                4 => "F32",
                // The scales of a GPTQ projection are F16, which decides the format it is held in.
                2 if n.ends_with(".scales") => "F16",
                2 => "BF16",
                1 if fp8_scale_names(n).iter().any(|s| sizes.contains_key(s)) => "F8_E4M3",
                _ => "U8",
            };
            Some(Listed {
                name: n.to_string(),
                part: 0,
                dtype: dtype.to_string(),
                shape,
                start: 0,
            })
        })
        .collect();
    let (items, bnb) = with_bnb(items, cfg, level, |l| {
        st.stored_bytes(&l.name).ok().map(|(b, _, _)| b)
    })
    .ok()?;
    let layout = layout_of(cfg).ok()?;
    let t = translate_under(&items, layout, layers.unwrap_or(layout.layers), cfg, bnb).ok()?;
    let size = |dtype: GgmlDType, dims: &[usize]| {
        let dtype = match (wide_floats, dtype) {
            (true, GgmlDType::F16 | GgmlDType::BF16) => GgmlDType::F32,
            _ => dtype,
        };
        (dims.iter().product::<usize>() / dtype.block_size() * dtype.type_size()) as u64
    };
    let block_bytes: u64 = t
        .direct
        .iter()
        .map(|(n, (_, i))| (n, size(i.ggml_dtype, i.shape.dims())))
        .chain(t.assembled.iter().map(|(n, a)| (n, size(a.dtype, &a.dims))))
        .filter(|(n, _)| n.starts_with("blk."))
        .map(|(_, b)| b)
        .sum();
    // A layout with no head gives the model none.
    if layout.head.is_empty() {
        return Some((block_bytes, 0));
    }
    let head = t
        .direct
        .get("output.weight")
        .or_else(|| t.direct.get("token_embd.weight"))?;
    let head_bytes = head.1.shape.elem_count() as u64 * 2;
    Some((block_bytes, head_bytes))
}

/// The tensors of one shard: name, stored dtype, dimensions and start in the data.
type RawTensor = (String, String, Vec<usize>, u64);

fn read_header(mmap: &memmap2::Mmap, path: &str) -> Result<(Vec<RawTensor>, u64)> {
    let bad = |m: &str| Error(format!("{path}: {m}"));
    let len = mmap.get(..8).ok_or_else(|| bad("shorter than a header"))?;
    let len = u64::from_le_bytes(len.try_into().map_err(|_| bad("header length"))?) as usize;
    let json = mmap
        .get(8..8 + len)
        .ok_or_else(|| bad("header past the end"))?;
    let header: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| bad(&format!("header: {e}")))?;
    let mut out = Vec::new();
    for (name, v) in header
        .as_object()
        .ok_or_else(|| bad("header is not an object"))?
    {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|d| d.as_str())
            .unwrap_or("")
            .to_string();
        let shape = v
            .get("shape")
            .and_then(|s| s.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|d| d.as_u64().map(|d| d as usize))
                    .collect()
            })
            .unwrap_or_default();
        let start = v
            .get("data_offsets")
            .and_then(|o| o.get(0))
            .and_then(|o| o.as_u64())
            .ok_or_else(|| bad("a tensor has no data_offsets"))?;
        out.push((name.clone(), dtype, shape, start));
    }
    Ok((out, 8 + len as u64))
}

impl Assembly {
    /// The assembled tensor's bytes in its own type, `parts` being the shards the sources are in.
    fn bytes(&self, parts: &[DensePart]) -> Result<Vec<u8>> {
        let sources: Vec<&[u8]> = self
            .srcs
            .iter()
            .map(|(p, info)| {
                let part = &parts[*p];
                let at = (part.content.tensor_data_offset + info.offset) as usize;
                part.mmap
                    .get(at..at + info.size_in_bytes())
                    .ok_or_else(|| Error("a tensor reaches past its shard".to_string()))
            })
            .collect::<Result<_>>()?;
        let width = self.srcs[0].1.ggml_dtype.type_size();
        Ok(match &self.op {
            Op::Gather {
                slabs,
                rows,
                cols,
                transpose,
                pick,
            } => {
                let matrix = rows * cols * width;
                let mut out = Vec::with_capacity(sources.len() * slabs * pick.len() * cols * width);
                for src in &sources {
                    for slab in 0..*slabs {
                        let m = &src[slab * matrix..(slab + 1) * matrix];
                        for &p in pick {
                            if *transpose {
                                for i in 0..*rows {
                                    let at = (i * cols + p) * width;
                                    out.extend_from_slice(&m[at..at + width]);
                                }
                            } else {
                                out.extend_from_slice(&m[p * cols * width..(p + 1) * cols * width]);
                            }
                        }
                    }
                }
                out
            }
            Op::Blocks {
                slabs,
                rows,
                blocks,
                pick,
            } => {
                let (data, scales) = (sources[0], sources[1]);
                let mut out = Vec::with_capacity(slabs * pick.len() * blocks * 17);
                for slab in 0..*slabs {
                    for &p in pick {
                        for b in 0..*blocks {
                            let at = (slab * rows + p) * blocks + b;
                            out.push(scales[at]);
                            let packed = &data[at * 16..(at + 1) * 16];
                            // Stored: byte i holds values 2i (low) and 2i + 1 (high); the
                            // block holds value j (low) and j + 16 (high) in byte j.
                            let value = |k: usize| (packed[k / 2] >> (4 * (k % 2))) & 0xF;
                            out.extend((0..16).map(|j| value(j) | (value(j + 16) << 4)));
                        }
                    }
                }
                out
            }
            Op::Fp8Blocks { rows, cols, block } => {
                let mut out = Vec::with_capacity(self.srcs.len() / 2 * rows * cols * 4);
                for pair in sources.chunks_exact(2) {
                    let scales: Vec<f32> = pair[1]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let values = crate::tensor::blockscaled::dequant::dequant_fp8_blocked(
                        pair[0], &scales, *rows, *cols, *block,
                    );
                    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                }
                out
            }
            Op::Gptq {
                packing,
                k,
                n,
                scales,
                g_idx,
            } => {
                let per = 3 + usize::from(*g_idx);
                let matrix = n * (k / self.dtype.block_size() * self.dtype.type_size());
                // MEMORY: bounded by 1 weight of 1 layer: one projection, or the stack of one
                // layer's experts.
                let mut out = vec![0u8; sources.len() / per * matrix];
                for (src, dst) in sources.chunks_exact(per).zip(out.chunks_exact_mut(matrix)) {
                    let stored = StoredGptq {
                        qweight: src[0],
                        qzeros: src[1],
                        scales: src[2],
                        scales_format: *scales,
                        g_idx: g_idx.then(|| src[3]),
                        k: *k,
                        n: *n,
                    };
                    // CONVERSION: the packed codes are held in a format the host and card
                    // kernels read.
                    stored
                        .write_rows(packing, self.dtype, dst)
                        .map_err(|e| Error(format!("a GPTQ projection: {e}")))?;
                }
                out
            }
            Op::Bnb { projections } => {
                let format = self.dtype;
                let matrix = |p: &bnb::Projection| {
                    let [n, k] = p.dims();
                    n * (k / format.block_size() * format.type_size())
                };
                // MEMORY: bounded by 1 weight of 1 layer: one projection, or the stack of one
                // layer's experts.
                let mut out = vec![0u8; projections.iter().map(matrix).sum()];
                let (mut at, mut from) = (0, 0);
                for p in projections {
                    let (size, count) = (matrix(p), p.sources());
                    let srcs = sources
                        .get(from..from + count)
                        .ok_or_else(|| Error("a BitsAndBytes projection lacks a tensor".into()))?;
                    // CONVERSION: the codes are decoded into a format the host and card kernels
                    // read, which holds the reference's values.
                    bnb::write_rows(p, srcs, format, &mut out[at..at + size])
                        .map_err(|e| Error(format!("a BitsAndBytes projection: {e}")))?;
                    (at, from) = (at + size, from + count);
                }
                out
            }
            Op::Map(_) | Op::Scale(_) => {
                let dtype = self.srcs[0].1.ggml_dtype;
                let mut out = Vec::with_capacity(sources[0].len() / width * 4);
                for v in sources[0].chunks_exact(width) {
                    let x = match dtype {
                        GgmlDType::F32 => f32::from_le_bytes([v[0], v[1], v[2], v[3]]),
                        GgmlDType::F16 => half::f16::from_le_bytes([v[0], v[1]]).to_f32(),
                        _ => half::bf16::from_le_bytes([v[0], v[1]]).to_f32(),
                    };
                    let y = match &self.op {
                        Op::Map(f) => f(x),
                        Op::Scale(s) => x * s,
                        _ => unreachable!("a value op"),
                    };
                    out.extend_from_slice(&y.to_le_bytes());
                }
                out
            }
        })
    }
}

impl DenseCheckpoint {
    /// The tensor assembled under `name`, as `(type, dimensions, bytes)`; `None` when the
    /// checkpoint reads no such tensor that way.
    pub(super) fn assemble(&self, name: &str) -> Result<Option<(GgmlDType, Vec<usize>, Vec<u8>)>> {
        let Some(a) = self.assembled.get(name) else {
            return Ok(None);
        };
        Ok(Some((a.dtype, a.dims.clone(), a.bytes(&self.parts)?)))
    }

    /// The fp8 weights the tensor `name` is made of, read in place from the shards: one for a
    /// matrix, one per expert for a stack. `None` for a tensor not made of fp8 tiles.
    pub(super) fn fp8_in_place(
        &self,
        name: &str,
    ) -> Result<Option<Vec<crate::tensor::blockscaled::fp8::Fp8Weight>>> {
        self.fp8
            .get(name)
            .map(|t| t.weights(&self.parts))
            .transpose()
    }

    /// Bytes of the shards the fp8 tensor `name` is made of, its tiles and their scales;
    /// `None` for a tensor not made of fp8 tiles.
    pub(super) fn fp8_stored_bytes(&self, name: &str) -> Option<u64> {
        self.fp8.get(name).map(Fp8Tiles::stored_bytes)
    }

    /// The values of the loader's tensor `name` decoded to F32, row-major, with its dimensions.
    ///
    /// The values are those the loader reads: in place, assembled, dequantised from fp8 tiles,
    /// or computed from the configuration.
    /// `None` when the checkpoint lists no such tensor.
    pub(super) fn values_of(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        if let Some((dtype, dims, bytes)) = self.assemble(name)? {
            return decode_values(dtype, &bytes).map(|v| Some((dims, v)));
        }
        let stored = |(p, info): &(usize, TensorInfo)| -> Result<&[u8]> {
            let part = &self.parts[*p];
            let at = (part.content.tensor_data_offset + info.offset) as usize;
            part.mmap
                .get(at..at + info.size_in_bytes())
                .ok_or_else(|| Error(format!("{name}: a tensor reaches past its shard")))
        };
        if let Some(t) = self.fp8.get(name) {
            let mut values = Vec::with_capacity(t.pairs.len() * t.rows * t.cols);
            for [bytes, scales] in &t.pairs {
                let scales: Vec<f32> = stored(scales)?
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                values.extend(crate::tensor::blockscaled::dequant::dequant_fp8_blocked(
                    stored(bytes)?,
                    &scales,
                    t.rows,
                    t.cols,
                    t.block,
                ));
            }
            return Ok(Some((vec![t.pairs.len(), t.rows, t.cols], values)));
        }
        if let Some(info) = self.computed.0.tensor_infos.get(name) {
            let at = info.offset as usize;
            let bytes = self
                .computed
                .1
                .get(at..at + info.size_in_bytes())
                .ok_or_else(|| Error(format!("{name}: past the computed tensors")))?;
            return decode_values(info.ggml_dtype, bytes)
                .map(|v| Some((info.shape.dims().to_vec(), v)));
        }
        for (p, part) in self.parts.iter().enumerate() {
            if let Some(info) = part.content.tensor_infos.get(name) {
                let bytes = stored(&(p, info_clone(info)))?;
                return decode_values(info.ggml_dtype, bytes)
                    .map(|v| Some((info.shape.dims().to_vec(), v)));
            }
        }
        Ok(None)
    }

    /// Bytes of the shards the fp8 tensors of the names that start with `prefix` are made of.
    pub(super) fn fp8_stored_bytes_under(&self, prefix: &str) -> u64 {
        self.fp8
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(_, t)| t.stored_bytes())
            .sum()
    }

    /// Map `shards` and list their tensors under the loader's names. `base` carries the
    /// metadata the model is configured from; `cfg` the rope scaling the table is computed for.
    /// The projections are listed in the formats they are held in at `level`.
    pub fn open(
        base: &Content,
        shards: &[String],
        cfg: &AwqConfigJson,
        level: crate::inference::engine::llm_engine::Fidelity,
    ) -> Result<Self> {
        Self::open_under(base, shards, cfg, None, level)
    }

    /// [`Self::open`] with the blocks under `layers` when it is given, in place of the layout's
    /// own path.
    pub fn open_under(
        base: &Content,
        shards: &[String],
        cfg: &AwqConfigJson,
        layers: Option<&str>,
        level: crate::inference::engine::llm_engine::Fidelity,
    ) -> Result<Self> {
        let mut mapped = Vec::new();
        for path in shards {
            let file = std::fs::File::open(path).map_err(|e| Error(format!("{path}: {e}")))?;
            let mmap =
                unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Error(format!("{path}: {e}")))?;
            let (listing, data_start) = read_header(&mmap, path)?;
            mapped.push((Arc::new(mmap), listing, data_start));
        }
        let (items, bnb) = with_bnb(listing_of(&mapped), cfg, level, |l| {
            let (mmap, _, data_start) = &mapped[l.part];
            let len = l.shape.iter().product::<usize>() * stored_width(&l.dtype)?;
            let at = (data_start + l.start) as usize;
            mmap.get(at..at + len)
        })?;
        let layout = layout_of(cfg)?;
        let layers = layers.unwrap_or(layout.layers);
        let translation = translate_under(&items, layout, layers, cfg, bnb)?;
        let mut parts = Vec::new();
        let mut union: HashMap<String, TensorInfo> = HashMap::new();
        for (index, (mmap, _, data_start)) in mapped.into_iter().enumerate() {
            let mut infos = HashMap::new();
            for (name, (part, info)) in &translation.direct {
                if *part == index {
                    union.insert(name.clone(), info_clone(info));
                    infos.insert(name.clone(), info_clone(info));
                }
            }
            let owner: Arc<dyn std::any::Any + Send + Sync> = mmap.clone();
            parts.push(DensePart {
                content: Content {
                    magic: VersionedMagic::GgufV3,
                    metadata: HashMap::new(),
                    tensor_infos: infos,
                    tensor_data_offset: data_start,
                    mmap_owner: Some(owner),
                },
                mmap,
            });
        }
        // The rope table a GGUF file stores, computed from the configuration's scaling, and
        // the listing of the tensors made from stored ones.
        let mut computed_infos = HashMap::new();
        let mut bytes = Vec::new();
        let head_dim = cfg.head_dim.unwrap_or(cfg.hidden_size / cfg.n_head);
        let factors = match cfg.frequency_scaling {
            Some(scaling) => Some(frequency_factors(head_dim, cfg.rope_theta, scaling)),
            None => crate::inference::load::hf_config::proportional_factors(
                &cfg.root,
                crate::inference::load::hf_config::global_head_dim(&cfg.root).unwrap_or(head_dim),
            ),
        };
        if let Some(factors) = factors {
            bytes = factors.iter().flat_map(|f| f.to_le_bytes()).collect();
            let info = TensorInfo {
                ggml_dtype: GgmlDType::F32,
                shape: Shape::from(vec![factors.len()]),
                offset: 0,
            };
            union.insert("rope_freqs.weight".into(), info_clone(&info));
            computed_infos.insert("rope_freqs.weight".to_string(), info);
        }
        for (name, a) in &translation.assembled {
            let info = TensorInfo {
                ggml_dtype: a.dtype,
                shape: Shape::from(a.dims.clone()),
                offset: 0,
            };
            union.insert(name.clone(), info_clone(&info));
            computed_infos.insert(name.clone(), info);
        }
        // A tensor read in place only, a stack of fp8 experts, is listed as the raw bytes of its
        // experts: what placement weighs and what the header's expert count and widths are read
        // from.
        for (name, t) in &translation.fp8 {
            if translation.assembled.contains_key(name) {
                continue;
            }
            let info = TensorInfo {
                ggml_dtype: GgmlDType::I8,
                shape: Shape::from(vec![t.pairs.len(), t.rows, t.cols]),
                offset: 0,
            };
            union.insert(name.clone(), info);
        }
        let computed = Content {
            magic: VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: computed_infos,
            tensor_data_offset: 0,
            mmap_owner: None,
        };
        let mut content = Content {
            magic: base.magic,
            metadata: base.metadata.clone(),
            tensor_infos: union,
            tensor_data_offset: 0,
            mmap_owner: None,
        };
        fix_metadata(&mut content, cfg);
        let adjacent_rope = cfg.native || hf_class(&cfg.hf_arch).is_some_and(|c| c.adjacent_rope);
        // A configuration that names the tanh form of GELU runs it, whatever the class runs
        // by default.
        let tanh_named = lookup(&cfg.root, &["hidden_act"])
            .and_then(serde_json::Value::as_str)
            .is_some_and(|a| matches!(a, "gelu_new" | "gelu_fast" | "gelu_pytorch_tanh"));
        let erf_gelu =
            !cfg.native && !tanh_named && hf_class(&cfg.hf_arch).is_some_and(|c| c.erf_gelu);
        Ok(Self {
            parts,
            computed: (computed, bytes),
            assembled: translation.assembled,
            fp8: translation.fp8,
            content,
            adjacent_rope,
            has_head: !layout.head.is_empty(),
            has_token_table: !layout.embed.is_empty(),
            has_final_norm: !layout.top.is_empty(),
            erf_gelu,
            wide_floats: false,
        })
    }
}

/// The header keys the tensors say better than the configuration: a hybrid's per-block key-value
/// heads, the width of a routed expert, the window of a short convolution.
fn fix_metadata(content: &mut Content, cfg: &AwqConfigJson) {
    use super::mixer::{layer_mixer_kind, MixerKind};
    let a = cfg.gguf_arch.clone();
    let dim = |content: &Content, tail: &str, axis: usize| {
        (0..cfg.n_layers).find_map(|il| {
            content
                .tensor_infos
                .get(&format!("blk.{il}.{tail}"))
                .and_then(|t| t.shape.dims().get(axis).copied())
        })
    };
    let kinds: Vec<MixerKind> = (0..cfg.n_layers)
        .map(|il| layer_mixer_kind(content, il))
        .collect();
    if kinds.contains(&MixerKind::Attention) && kinds.iter().any(|k| *k != MixerKind::Attention) {
        let heads = Value::Array(
            kinds
                .iter()
                .map(|k| {
                    Value::U32(if *k == MixerKind::Attention {
                        cfg.n_kv_head as u32
                    } else {
                        0
                    })
                })
                .collect(),
        );
        content
            .metadata
            .insert(format!("{a}.attention.head_count_kv"), heads);
    }
    let experts = dim(content, "ffn_up_exps.weight", 1)
        .or_else(|| dim(content, "ffn_gate_exps.weight", 1))
        .or_else(|| dim(content, "ffn_gate_up_exps.weight", 1).map(|rows| rows / 2));
    if let Some(width) = experts {
        content.metadata.insert(
            format!("{a}.expert_feed_forward_length"),
            Value::U32(width as u32),
        );
    }
    if let Some(l_cache) = dim(content, "shortconv.conv.weight", 1) {
        content
            .metadata
            .insert(format!("{a}.shortconv.l_cache"), Value::U32(l_cache as u32));
    }
}

/// The values `bytes` hold in `dtype`, decoded to F32.
///
/// A float type is read value by value, at any alignment.
/// A block type is copied into blocks of its own alignment first.
fn decode_values(dtype: GgmlDType, bytes: &[u8]) -> Result<Vec<f32>> {
    let width = dtype.type_size();
    match dtype {
        GgmlDType::F32 => Ok(bytes
            .chunks_exact(width)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect()),
        GgmlDType::F16 => Ok(bytes
            .chunks_exact(width)
            .map(|v| half::f16::from_le_bytes([v[0], v[1]]).to_f32())
            .collect()),
        GgmlDType::BF16 => Ok(bytes
            .chunks_exact(width)
            .map(|v| half::bf16::from_le_bytes([v[0], v[1]]).to_f32())
            .collect()),
        _ => {
            let blocks = bytes.len() / width;
            let mut aligned = vec![0u64; bytes.len().div_ceil(8)];
            // Safety: `aligned` holds at least `bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    aligned.as_mut_ptr() as *mut u8,
                    bytes.len(),
                )
            };
            // Safety: the view covers the bytes copied in.
            let view =
                unsafe { std::slice::from_raw_parts(aligned.as_ptr() as *const u8, bytes.len()) };
            let mut values = vec![0f32; blocks * dtype.block_size()];
            crate::tensor::quant_cpu::to_float_bytes(dtype, view, &mut values)
                .map_err(|e| Error(e.to_string()))?;
            Ok(values)
        }
    }
}

fn info_clone(i: &TensorInfo) -> TensorInfo {
    TensorInfo {
        ggml_dtype: i.ggml_dtype,
        shape: i.shape.clone(),
        offset: i.offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listed(names: &[(&str, &[usize])]) -> Vec<Listed> {
        names
            .iter()
            .map(|(n, s)| Listed {
                name: n.to_string(),
                part: 0,
                dtype: "F32".into(),
                shape: s.to_vec(),
                start: 0,
            })
            .collect()
    }

    fn config(class: &str) -> AwqConfigJson {
        config_with(class, "")
    }

    fn config_with(class: &str, extra: &str) -> AwqConfigJson {
        let text = format!(
            r#"{{"architectures": ["{class}"], "hidden_size": 8, "num_hidden_layers": 2,
            "num_attention_heads": 2, "vocab_size": 4, "intermediate_size": 8{extra}}}"#
        );
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = crate::test_dir(&format!("loken-dense-names-{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), text).unwrap();
        let cfg = crate::inference::load::awq_loader::parse_config_json(dir.to_str().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        cfg.unwrap()
    }

    #[test]
    fn checkpoint_names_become_loader_names() {
        let cfg = config("LlamaForCausalLM");
        let l = layout_of(&cfg).unwrap();
        let t = translate(
            &listed(&[
                ("model.embed_tokens.weight", &[4, 8]),
                ("model.norm.weight", &[8]),
                ("lm_head.weight", &[4, 8]),
                ("model.layers.3.self_attn.o_proj.weight", &[8, 8]),
                ("model.layers.3.mlp.up_proj.weight", &[8, 8]),
                ("audio_tower.conv1.weight", &[8, 4]),
            ]),
            l,
            &cfg,
        )
        .unwrap();
        let mut names: Vec<&str> = t.direct.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "blk.3.attn_output.weight",
                "blk.3.ffn_up.weight",
                "output.weight",
                "output_norm.weight",
                "token_embd.weight"
            ]
        );
        // A wrapper's prefix is the embedding table's, the head sits beside the wrapper.
        let t = translate(
            &listed(&[
                ("language_model.model.embed_tokens.weight", &[4, 8]),
                ("language_model.model.norm.weight", &[8]),
                ("language_model.lm_head.weight", &[4, 8]),
            ]),
            l,
            &cfg,
        )
        .unwrap();
        assert!(t.direct.contains_key("output.weight"));
        assert!(t.direct.contains_key("output_norm.weight"));
    }

    /// The talker and the code predictor of a speech checkpoint, read from `root`.
    fn speech_configs(root: serde_json::Value) -> (AwqConfigJson, AwqConfigJson) {
        use crate::inference::load::awq_loader::config_from_value;
        use crate::inference::load::hf_config::nested_config;
        use crate::inference::load::hf_config::tests::{PREDICTOR_CLASS, SPEECH_CLASS};
        let predictor = config_from_value(
            nested_config(&root, PREDICTOR_CLASS),
            PREDICTOR_CLASS.into(),
            "qwen3".into(),
        )
        .unwrap();
        let talker = config_from_value(root, SPEECH_CLASS.into(), "qwen3".into()).unwrap();
        (talker, predictor)
    }

    /// The loader's tensors of a model of `cfg` and their shapes, its token table `embed_width`
    /// wide, with a head when `head`.
    fn loader_shapes(
        cfg: &AwqConfigJson,
        embed_width: usize,
        head: bool,
    ) -> BTreeMap<String, Vec<usize>> {
        let (h, f, v) = (cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size);
        let hd = cfg.head_dim.unwrap();
        let (q, kv) = (cfg.n_head * hd, cfg.n_kv_head * hd);
        let mut out = BTreeMap::new();
        out.insert("token_embd.weight".to_string(), vec![v, embed_width]);
        out.insert("output_norm.weight".to_string(), vec![h]);
        if head {
            out.insert("output.weight".to_string(), vec![v, h]);
        }
        for il in 0..cfg.n_layers {
            for (part, dims) in [
                ("attn_norm", vec![h]),
                ("ffn_norm", vec![h]),
                ("attn_q", vec![q, h]),
                ("attn_k", vec![kv, h]),
                ("attn_v", vec![kv, h]),
                ("attn_output", vec![h, q]),
                ("attn_q_norm", vec![hd]),
                ("attn_k_norm", vec![hd]),
                ("ffn_gate", vec![f, h]),
                ("ffn_up", vec![f, h]),
                ("ffn_down", vec![h, f]),
            ] {
                out.insert(format!("blk.{il}.{part}.weight"), dims);
            }
        }
        out
    }

    /// The tensors a layout reads from `items`, with their shapes; none is assembled.
    fn read_shapes(items: &[Listed], cfg: &AwqConfigJson) -> BTreeMap<String, Vec<usize>> {
        let t = translate(items, layout_of(cfg).unwrap(), cfg).unwrap();
        assert!(t.assembled.is_empty());
        t.direct
            .into_iter()
            .map(|(n, (_, info))| (n, info.shape.dims().to_vec()))
            .collect()
    }

    /// The stored names of a speech checkpoint of the talker `t` and the code predictor `p`:
    /// the tensors both layouts read, and the ones they leave to the speech model.
    fn speech_listing(t: &AwqConfigJson, p: &AwqConfigJson, groups: usize) -> Vec<Listed> {
        let mut names: Vec<(String, Vec<usize>)> = Vec::new();
        let mut model = |prefix: &str, cfg: &AwqConfigJson| {
            let shapes = loader_shapes(cfg, 0, false);
            for il in 0..cfg.n_layers {
                for (part, stored) in [
                    ("attn_norm", "input_layernorm"),
                    ("ffn_norm", "post_attention_layernorm"),
                    ("attn_q", "self_attn.q_proj"),
                    ("attn_k", "self_attn.k_proj"),
                    ("attn_v", "self_attn.v_proj"),
                    ("attn_output", "self_attn.o_proj"),
                    ("attn_q_norm", "self_attn.q_norm"),
                    ("attn_k_norm", "self_attn.k_norm"),
                    ("ffn_gate", "mlp.gate_proj"),
                    ("ffn_up", "mlp.up_proj"),
                    ("ffn_down", "mlp.down_proj"),
                ] {
                    let dims = shapes[&format!("blk.{il}.{part}.weight")].clone();
                    names.push((format!("{prefix}layers.{il}.{stored}.weight"), dims));
                }
            }
            names.push((format!("{prefix}norm.weight"), vec![cfg.hidden_size]));
        };
        model("talker.model.", t);
        model("talker.code_predictor.model.", p);
        let (h, ph) = (t.hidden_size, p.hidden_size);
        names.push((
            "talker.model.codec_embedding.weight".into(),
            vec![t.vocab_size, h],
        ));
        names.push(("talker.model.text_embedding.weight".into(), vec![97, h]));
        names.push(("talker.codec_head.weight".into(), vec![t.vocab_size, h]));
        for fc in ["linear_fc1", "linear_fc2"] {
            names.push((format!("talker.text_projection.{fc}.weight"), vec![h, h]));
            names.push((format!("talker.text_projection.{fc}.bias"), vec![h]));
        }
        names.push((
            "talker.code_predictor.small_to_mtp_projection.weight".into(),
            vec![ph, h],
        ));
        names.push((
            "talker.code_predictor.small_to_mtp_projection.bias".into(),
            vec![ph],
        ));
        for g in 0..groups - 1 {
            names.push((
                format!("talker.code_predictor.model.codec_embedding.{g}.weight"),
                vec![p.vocab_size, h],
            ));
            names.push((
                format!("talker.code_predictor.lm_head.{g}.weight"),
                vec![p.vocab_size, ph],
            ));
        }
        names
            .into_iter()
            .map(|(name, shape)| Listed {
                name,
                part: 0,
                dtype: "BF16".into(),
                shape,
                start: 0,
            })
            .collect()
    }

    /// A speech checkpoint is read as 2 models: the talker under its prefix with the codec
    /// table and head, the code predictor under its own prefix with no head.
    #[test]
    fn a_speech_checkpoint_reads_as_a_talker_and_a_code_predictor() {
        let root = crate::inference::load::hf_config::tests::speech_config();
        let groups = root["talker_config"]["num_code_groups"].as_u64().unwrap() as usize;
        let (talker, predictor) = speech_configs(root);
        let items = speech_listing(&talker, &predictor, groups);
        assert_eq!(
            read_shapes(&items, &talker),
            loader_shapes(&talker, talker.hidden_size, true)
        );
        assert_eq!(
            read_shapes(&items, &predictor),
            loader_shapes(&predictor, talker.hidden_size, false)
        );
    }

    /// The published checkpoint's header, and only its header, maps to the same loader names
    /// and shapes.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs a checkpoint in the model store"
    )]
    fn the_published_speech_header_reads_as_a_talker_and_a_code_predictor() {
        let Some(dir) = crate::inference::load::hf_config::tests::speech_snapshot() else {
            eprintln!("the published checkpoint is not in the test store");
            return;
        };
        let root: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let (talker, predictor) = speech_configs(root);
        let path = dir.join("model.safetensors");
        let file = std::fs::File::open(&path).unwrap();
        let mmap = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let (listing, start) = read_header(&mmap, &path.to_string_lossy()).unwrap();
        let items = listing_of(&[(Arc::new(mmap), listing, start)]);
        assert_eq!(
            read_shapes(&items, &talker),
            loader_shapes(&talker, talker.hidden_size, true)
        );
        assert_eq!(
            read_shapes(&items, &predictor),
            loader_shapes(&predictor, talker.hidden_size, false)
        );
    }

    /// A fused projection is read in place unless the configuration says its rows are grouped by
    /// key-value head.
    #[test]
    fn the_configuration_says_how_a_fused_projection_is_laid_out() {
        let names = [
            ("transformer.word_embeddings.weight", &[4usize, 8][..]),
            (
                "transformer.h.0.self_attention.query_key_value.weight",
                &[16, 8],
            ),
        ];
        let tensors = listed(&names);
        let common = r#", "num_kv_heads": 1, "head_dim": 4"#;
        for (extra, grouped) in [
            (r#", "multi_query": true"#, false),
            (
                r#", "multi_query": true, "new_decoder_architecture": true"#,
                true,
            ),
        ] {
            let cfg = config_with("FalconForCausalLM", &format!("{common}{extra}"));
            let t = translate(&tensors, layout_of(&cfg).unwrap(), &cfg).unwrap();
            let name = "blk.0.attn_qkv.weight";
            assert_eq!(t.assembled.contains_key(name), grouped, "{extra}");
            assert_eq!(t.direct.contains_key(name), !grouped, "{extra}");
        }
    }

    /// Stored rows become the loader's: a fused projection grouped by key-value head is read
    /// query rows, key rows, value rows; per-expert tensors are stacked; a norm scale is shifted.
    #[test]
    fn assembled_tensors_hold_the_bytes_the_rules_say() {
        let rows = grouped_rows(4, 2, 3);
        // Two key-value heads of two query heads: q0 q1 k v | q2 q3 k v, three rows each.
        let block = |i: usize| (3 * i..3 * i + 3).collect::<Vec<_>>();
        let want: Vec<usize> = [0, 1, 4, 5, 2, 6, 3, 7]
            .iter()
            .flat_map(|i| block(*i))
            .collect();
        assert_eq!(rows, want);
        let (qkv, z) = delta_rows((2, 2, 4, 3));
        // Per key head: query 2, key 2, values and gate 6 each.
        assert_eq!(qkv.len(), 2 * 2 + 2 * 2 + 12);
        assert_eq!(z.len(), 12);
        assert_eq!(qkv[0..2], [0, 1]);
        assert_eq!(qkv[2..4], [16, 17]);
        assert_eq!(z[0..6], [10, 11, 12, 13, 14, 15]);
        assert_eq!(
            matches(
                "mlp.experts.{e}.up_proj.weight",
                "mlp.experts.12.up_proj.weight"
            ),
            Some(Some(12))
        );
        assert_eq!(
            matches("mlp.experts.{e}.up_proj.weight", "mlp.up_proj.weight"),
            None
        );
    }

    #[test]
    fn a_long_context_rope_keeps_short_wavelengths_and_divides_long_ones() {
        let f = frequency_factors(64, 500_000.0, (32.0, 1.0, 4.0, 8192.0));
        assert_eq!(f.len(), 32);
        assert_eq!(f[0], 1.0);
        assert_eq!(f[31], 32.0);
        assert!(f.windows(2).all(|w| w[0] <= w[1]));
    }

    /// A seeded toy checkpoint against the reference's logits: the model built from the
    /// checkpoint's own tensors, in the width they are stored, gives the logits of the last
    /// position. The CPU path keeps its cache quantised, so agreement is to a few percent of the
    /// logits' range; a wrong rope pairing is off by more than the range itself.
    fn logits_match(dir: &str, tolerance: f32) {
        use crate::inference::load::awq_loader as awql;
        use crate::inference::place::layer_executor::HeteroPlan;
        use crate::tensor::safetensors::MmapedSafetensors;
        use crate::tensor::{Device, Tensor};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/dense_llama")
            .join(dir);
        let cfg = awql::parse_config_json(root.to_str().unwrap()).unwrap();
        assert!(!cfg.quantized);
        let shards = vec![root.join("model.safetensors").to_string_lossy().to_string()];
        let header = awql::synth_gguf_content(&cfg, awql::AwqTensorPresence::default());
        let ck = DenseCheckpoint::open(&header, &shards, &cfg, Default::default()).unwrap();
        let plan = HeteroPlan::calculate_with_kv(cfg.n_layers, 1 << 20, &[], &[], 1.0, 0);
        let mut model =
            crate::inference::generic_transformer::GenericHeteroTransformer::from_dense_checkpoint(
                &ck,
                &HashMap::new(),
                &plan,
                crate::inference::engine::llm_engine::KvQuant::Off,
                None,
                false,
                false,
            )
            .unwrap();
        let vectors = unsafe { MmapedSafetensors::new(root.join("vectors.safetensors")) }.unwrap();
        let ids: Vec<u32> = vectors
            .load("ids", &Device::Cpu)
            .unwrap()
            .to_dtype(crate::tensor::DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| *v as u32)
            .collect();
        let want = vectors.load("logits", &Device::Cpu).unwrap();
        let vocab = want.dim(1).unwrap();
        let rows = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let scale = rows.iter().map(|v| v.abs()).fold(0f32, f32::max);
        // Every prefix of the prompt: a fresh prefill of the first n tokens gives row n - 1.
        let mut report = Vec::new();
        // The CPU decode path keeps its cache in Q8 blocks of 32 values, which a head of 8 cannot
        // form, so only the whole prompt is prefilled.
        for n in ids.len()..=ids.len() {
            let input = Tensor::from_vec(ids[..n].to_vec(), (1usize, n), &Device::Cpu).unwrap();
            let got = model
                .forward(&input, 0)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(got.len(), vocab);
            let want = &rows[(n - 1) * vocab..n * vocab];
            let worst = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            report.push((n, worst / scale));
        }
        assert!(
            report.iter().all(|(_, e)| *e <= tolerance),
            "{dir}: error per prefix length {report:?}"
        );
    }

    /// The rope table: the frequencies the model rotates by are the reference's, whichever
    /// scaling the configuration declares.
    #[test]
    fn the_rope_frequencies_are_the_references() {
        use crate::inference::load::awq_loader as awql;
        use crate::tensor::safetensors::MmapedSafetensors;
        use crate::tensor::Device;
        for dir in ["f32", "plain"] {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/vectors/dense_llama")
                .join(dir);
            let cfg = awql::parse_config_json(root.to_str().unwrap()).unwrap();
            let want = unsafe { MmapedSafetensors::new(root.join("vectors.safetensors")) }
                .unwrap()
                .load("inv_freq", &Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let head_dim = cfg.head_dim.unwrap();
            let factors = match cfg.frequency_scaling {
                Some(s) => awql::frequency_factors(head_dim, cfg.rope_theta, s),
                None => vec![1.0; head_dim / 2],
            };
            for (i, (w, f)) in want.iter().zip(&factors).enumerate() {
                let got = 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / head_dim as f32) / f;
                assert!(
                    ((got - w) / w).abs() < 1e-5,
                    "{dir} pair {i}: {got} against {w}"
                );
            }
            assert_eq!(want.len(), factors.len());
        }
    }

    #[test]
    fn a_dense_f32_checkpoint_gives_the_reference_logits() {
        logits_match("f32", 6e-2);
    }

    /// The same weights under an unscaled rope: the frequency table is the only difference.
    #[test]
    fn a_dense_checkpoint_without_rope_scaling_gives_the_reference_logits() {
        logits_match("plain", 6e-2);
    }

    #[test]
    fn a_dense_bf16_checkpoint_gives_the_reference_logits() {
        logits_match("bf16", 8e-2);
    }

    /// The model and the prompt of the seeded toy checkpoint, on the CPU, as the logits tests
    /// build them.
    fn toy_model_and_ids(
        dir: &str,
    ) -> (
        crate::inference::generic_transformer::GenericHeteroTransformer,
        Vec<u32>,
    ) {
        use crate::inference::load::awq_loader as awql;
        use crate::inference::place::layer_executor::HeteroPlan;
        use crate::tensor::safetensors::MmapedSafetensors;
        use crate::tensor::Device;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/dense_llama")
            .join(dir);
        let cfg = awql::parse_config_json(root.to_str().unwrap()).unwrap();
        let shards = vec![root.join("model.safetensors").to_string_lossy().to_string()];
        let header = awql::synth_gguf_content(&cfg, awql::AwqTensorPresence::default());
        let ck = DenseCheckpoint::open(&header, &shards, &cfg, Default::default()).unwrap();
        let plan = HeteroPlan::calculate_with_kv(cfg.n_layers, 1 << 20, &[], &[], 1.0, 0);
        let model =
            crate::inference::generic_transformer::GenericHeteroTransformer::from_dense_checkpoint(
                &ck,
                &HashMap::new(),
                &plan,
                crate::inference::engine::llm_engine::KvQuant::Off,
                None,
                false,
                false,
            )
            .unwrap();
        let vectors = unsafe { MmapedSafetensors::new(root.join("vectors.safetensors")) }.unwrap();
        let ids = vectors
            .load("ids", &Device::Cpu)
            .unwrap()
            .to_dtype(crate::tensor::DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|v| *v as u32)
            .collect();
        (model, ids)
    }

    /// The paged slots of `len` positions in the blocks `blocks`.
    fn slots_of(blocks: &[u32], len: usize, block_size: usize) -> Vec<usize> {
        (0..len)
            .map(|p| blocks[p / block_size] as usize * block_size + p % block_size)
            .collect()
    }

    /// The batch decode of a sequence gives the logits it gives alone: the other sequences of
    /// the batch, of other lengths, change none of its rows. Reports the largest difference as
    /// a share of the logits' range.
    #[test]
    fn a_sequence_decodes_to_the_same_logits_alone_and_inside_a_batch() {
        use crate::inference::cache::paged_kv::PagedKvStore;
        let (model, ids) = toy_model_and_ids("f32");
        assert!(model.cb_eligible(), "{:?}", model.cb_unsupported_reason());
        let (n_kv, hd, n_layers, vocab) = model.paged_geometry();
        let device = model.compute_device();
        let (block_size, num_blocks) = (4usize, 32usize);
        let stores = || -> Vec<PagedKvStore> {
            (0..n_layers)
                .map(|_| {
                    PagedKvStore::new(
                        num_blocks,
                        block_size,
                        n_kv,
                        hd,
                        crate::tensor::DType::F32,
                        &device,
                    )
                    .unwrap()
                })
                .collect()
        };
        // Three sequences of different lengths, each from its own blocks.
        let n = ids.len();
        let prompts: Vec<Vec<u32>> = vec![
            ids.clone(),
            (0..n - 2).map(|i| ids[(i + 3) % n]).collect(),
            (0..n - 1).map(|i| ids[(i + 5) % n]).collect(),
        ];
        let blocks: Vec<Vec<u32>> = (0..prompts.len())
            .map(|s| {
                (0..(n / block_size + 2) as u32)
                    .map(|b| s as u32 * 8 + b)
                    .collect()
            })
            .collect();
        let slots: Vec<Vec<usize>> = prompts
            .iter()
            .zip(&blocks)
            .map(|(p, b)| slots_of(b, p.len(), block_size))
            .collect();
        let argmax = |row: &[f32]| -> u32 {
            row.iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |m, (i, &v)| if v > m.1 { (i, v) } else { m },
                )
                .0 as u32
        };
        // Prefills the sequences `which`, together, and returns their next tokens.
        let prefill = |stores: &mut Vec<PagedKvStore>, which: &[usize]| -> Vec<u32> {
            let seqs: Vec<(&[u32], &[usize])> = which
                .iter()
                .map(|&s| (prompts[s].as_slice(), slots[s].as_slice()))
                .collect();
            let logits = model.paged_prefill_batch(&seqs, stores).unwrap();
            let rows = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            (0..which.len())
                .map(|r| argmax(&rows[r * vocab..(r + 1) * vocab]))
                .collect()
        };
        // One decode step of the sequences `which`, each with its next token `next`.
        let decode = |stores: &mut Vec<PagedKvStore>, which: &[usize], next: &[u32]| -> Vec<f32> {
            let pos: Vec<usize> = which.iter().map(|&s| prompts[s].len()).collect();
            let at: Vec<usize> = which
                .iter()
                .zip(&pos)
                .map(|(&s, &p)| blocks[s][p / block_size] as usize * block_size + p % block_size)
                .collect();
            let tables: Vec<Vec<u32>> = which.iter().map(|&s| blocks[s].clone()).collect();
            let ctx: Vec<usize> = pos.iter().map(|p| p + 1).collect();
            model
                .batched_paged_decode(next, &pos, &at, &tables, &ctx, stores)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };

        let mut alone_stores = stores();
        let first = prefill(&mut alone_stores, &[0]);
        let alone = decode(&mut alone_stores, &[0], &first);

        let mut batch_stores = stores();
        let firsts = prefill(&mut batch_stores, &[0, 1, 2]);
        assert_eq!(
            firsts[0], first[0],
            "the prefill of the batch changed the first token"
        );
        let batch = decode(&mut batch_stores, &[0, 1, 2], &firsts);

        let scale = alone.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let worst = alone
            .iter()
            .zip(&batch[..vocab])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "batch invariance: largest logit difference {:.3e} of a range {scale:.3}",
            worst / scale
        );
        assert!(
            worst / scale <= 1e-4,
            "a sequence's logits changed inside a batch by {} of their range",
            worst / scale
        );
    }

    /// A prompt whose prefix the cache holds, prefilled beside other prompts in one forward,
    /// gets the logits it gets prefilled alone over its suffix.
    #[test]
    fn a_prefix_cached_prompt_prefills_beside_others_as_it_does_alone() {
        use crate::inference::cache::paged_kv::PagedKvStore;
        use crate::inference::generic_transformer::CachedPrompt;
        let (model, ids) = toy_model_and_ids("f32");
        let (n_kv, hd, n_layers, vocab) = model.paged_geometry();
        let device = model.compute_device();
        let (block_size, num_blocks) = (4usize, 64usize);
        let stores = || -> Vec<PagedKvStore> {
            (0..n_layers)
                .map(|_| {
                    PagedKvStore::new(
                        num_blocks,
                        block_size,
                        n_kv,
                        hd,
                        crate::tensor::DType::F32,
                        &device,
                    )
                    .unwrap()
                })
                .collect()
        };
        let n = ids.len();
        let prefix = (n / block_size) * block_size;
        assert!(
            prefix >= block_size && prefix < n,
            "the toy prompt must hold a whole block"
        );
        // The first prompt fills the cache. The second shares its first blocks and has a suffix
        // of its own. The third is a plain prompt.
        let first = ids.clone();
        let mut second: Vec<u32> = ids[..prefix].to_vec();
        second.extend((0..5).map(|i| ids[(i + 2) % n]));
        let third: Vec<u32> = (0..n - 3).map(|i| ids[(i + 4) % n]).collect();
        let first_blocks: Vec<u32> = (0..(n / block_size + 1) as u32).collect();
        let shared = prefix / block_size;
        let mut second_blocks: Vec<u32> = first_blocks[..shared].to_vec();
        second_blocks.extend([20u32, 21, 22]);
        let third_blocks: Vec<u32> = (30u32..40).collect();
        let slot = |blocks: &[u32], p: usize| {
            blocks[p / block_size] as usize * block_size + p % block_size
        };
        let first_slots: Vec<usize> = (0..first.len()).map(|p| slot(&first_blocks, p)).collect();
        let second_suffix: Vec<usize> = (prefix..second.len())
            .map(|p| slot(&second_blocks, p))
            .collect();
        let third_slots: Vec<usize> = (0..third.len()).map(|p| slot(&third_blocks, p)).collect();
        let rows = |t: &crate::tensor::Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();

        // Alone: the cached prompt over its suffix, then the plain one.
        let mut alone = stores();
        model
            .paged_prefill_batch(&[(first.as_slice(), first_slots.as_slice())], &mut alone)
            .unwrap();
        let cached_alone = rows(
            &model
                .paged_prefill_seq_cached(
                    &second,
                    &second_suffix,
                    prefix,
                    &second_blocks,
                    &mut alone,
                )
                .unwrap(),
        );
        let plain_alone = rows(
            &model
                .paged_prefill_batch(&[(third.as_slice(), third_slots.as_slice())], &mut alone)
                .unwrap(),
        );

        // Together: the plain prompt and the cached one in one forward.
        let mut together = stores();
        model
            .paged_prefill_batch(&[(first.as_slice(), first_slots.as_slice())], &mut together)
            .unwrap();
        let mixed = rows(
            &model
                .paged_prefill_mixed(
                    &[(third.as_slice(), third_slots.as_slice())],
                    &[CachedPrompt {
                        tokens: &second,
                        suffix_slots: &second_suffix,
                        cached_len: prefix,
                        block_table: &second_blocks,
                    }],
                    &mut together,
                )
                .unwrap(),
        );
        let scale = cached_alone
            .iter()
            .chain(&plain_alone)
            .map(|v| v.abs())
            .fold(0f32, f32::max);
        let worst = |want: &[f32], got: &[f32]| {
            want.iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
                / scale
        };
        let plain_worst = worst(&plain_alone, &mixed[..vocab]);
        let cached_worst = worst(&cached_alone, &mixed[vocab..2 * vocab]);
        eprintln!("mixed prefill: plain {plain_worst:.2e}, cached {cached_worst:.2e} of the range");
        assert!(
            plain_worst <= 1e-4,
            "the plain prompt changed by {plain_worst}"
        );
        assert!(
            cached_worst <= 1e-4,
            "the cached prompt changed by {cached_worst}"
        );
    }

    /// The vectors' `both` tensor and its tile scales, as one anonymous shard and the listing of
    /// the two tensors in it.
    fn fp8_shard() -> (Vec<DensePart>, Listed, Listed, Vec<f32>) {
        let v = crate::tensor::blockscaled::test_vectors::block_vectors();
        let (w, sc) = (&v["both.weight"], &v["both.weight_scale_inv"]);
        let mut data = w.bytes.clone();
        let scales_at = data.len() as u64;
        data.extend(&sc.bytes);
        let mut m = memmap2::MmapMut::map_anon(data.len()).unwrap();
        m.copy_from_slice(&data);
        let part = DensePart {
            content: Content {
                magic: VersionedMagic::GgufV3,
                metadata: HashMap::new(),
                tensor_infos: HashMap::new(),
                tensor_data_offset: 0,
                mmap_owner: None,
            },
            mmap: Arc::new(m.make_read_only().unwrap()),
        };
        let weight = Listed {
            name: "w.weight".into(),
            part: 0,
            dtype: "F8_E4M3".into(),
            shape: w.shape.clone(),
            start: 0,
        };
        let scales = Listed {
            name: "w.weight_scale_inv".into(),
            part: 0,
            dtype: "F32".into(),
            shape: sc.shape.clone(),
            start: scales_at,
        };
        (vec![part], weight, scales, v["both.expected"].f32s())
    }

    fn fp8_config() -> AwqConfigJson {
        config_with(
            "Qwen3MoeForCausalLM",
            r#", "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}"#,
        )
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// A weight stored as fp8 beside `weight_scale_inv` is read as the F32 torch computes from
    /// them, and each expert of a stack of such weights as a projection over the same values.
    #[test]
    fn fp8_weights_and_stacks_are_dequantised_with_their_tile_scales() {
        let cfg = fp8_config();
        let l = layout_of(&cfg).unwrap();
        let (parts, weight, scales, expected) = fp8_shard();
        let named = |l: &Listed, name: &str| Listed {
            name: name.into(),
            ..l.clone()
        };
        let mut all = listed(&[("model.embed_tokens.weight", &[4, 8])]);
        let proj = "model.layers.0.self_attn.q_proj.weight";
        all.push(named(&weight, proj));
        all.push(named(&scales, &format!("{proj}_scale_inv")));
        for e in 0..2 {
            let stem = format!("model.layers.1.mlp.experts.{e}.gate_proj.weight");
            all.push(named(&weight, &stem));
            all.push(named(&scales, &format!("{stem}_scale_inv")));
        }
        let t = translate(&all, l, &cfg).unwrap();
        assert_eq!(t.assembled["blk.0.attn_q.weight"].dims, vec![129, 130]);
        let read = |n: &str| floats(&t.assembled[n].bytes(&parts).unwrap());
        assert_eq!(read("blk.0.attn_q.weight"), expected);
        let matrix = t.fp8["blk.0.attn_q.weight"].weights(&parts).unwrap();
        assert_eq!(matrix.len(), 1);
        assert_eq!(matrix[0].dense_f32(), expected);
        let stack = &t.fp8["blk.1.ffn_gate_exps.weight"];
        assert_eq!((stack.pairs.len(), stack.rows, stack.cols), (2, 129, 130));
        assert!(!t.assembled.contains_key("blk.1.ffn_gate_exps.weight"));
        for (e, w) in stack.weights(&parts).unwrap().iter().enumerate() {
            assert_eq!(w.dense_f32(), expected, "expert {e}");
        }
    }

    /// An fp8 weight without scales, with scales of another shape, or in a checkpoint that
    /// states no tile side is refused with the tensor named.
    #[test]
    fn fp8_weights_that_cannot_be_scaled_are_refused() {
        let cfg = fp8_config();
        let l = layout_of(&cfg).unwrap();
        let (_, weight, scales, _) = fp8_shard();
        let proj = "model.layers.0.self_attn.q_proj.weight";
        let weight = Listed {
            name: proj.into(),
            ..weight
        };
        let scales = Listed {
            name: format!("{proj}_scale_inv"),
            ..scales
        };
        let table = listed(&[("model.embed_tokens.weight", &[4, 8])]);
        let run = |extra: Vec<Listed>, cfg: &AwqConfigJson| {
            let mut all = table.clone();
            all.push(weight.clone());
            all.extend(extra);
            translate(&all, layout_of(cfg).unwrap(), cfg)
                .err()
                .map(|e| e.0)
        };
        let message = run(vec![], &cfg).expect("scales are missing");
        assert!(message.contains("weight_scale_inv"), "{message}");
        let wrong = Listed {
            shape: vec![1, 2],
            ..scales.clone()
        };
        let message = run(vec![wrong], &cfg).expect("scales of another shape");
        assert!(message.contains("do not tile"), "{message}");
        assert!(run(vec![scales.clone()], &cfg).is_none());
        let message = run(vec![scales], &config("Qwen3MoeForCausalLM")).expect("no tile side");
        assert!(message.contains("weight_block_size"), "{message}");
        let _ = l;
    }
}
