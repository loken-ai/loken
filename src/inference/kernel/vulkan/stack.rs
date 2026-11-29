//! A run of dense decoder layers on one Vulkan device: their weights, their f16 KV caches, and
//! the command buffers a step replays.
//!
//! A step takes up to [`MAX_TOKENS`] rows of the residual stream. Its command buffer is recorded
//! once for each (rows, layer range) and replayed: the position of the first row travels in a
//! host-mapped step buffer, so a replay needs no recording. A longer prompt runs in chunks.

use super::{f32_bytes, Buffer, Context};
use crate::inference::kernel::low_rank::{self, LowRank};
use crate::tensor::quantized::GgmlDType;
use ash::vk;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// Rows of the residual stream one step carries: the engine's prefill chunk.
pub const MAX_TOKENS: usize = crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS;
/// Rows a mat-vec dispatch carries: the size of the mat-vec shader's per-token arrays.
/// A product over more rows runs the mat-vec in several dispatches, or a mat-mat.
pub const MV_TOKENS: usize = 8;
/// Rows and tokens of a mat-mat workgroup's tile.
const MM_ROWS: u32 = 64;
use super::shaders::MM_TOKENS;
/// Rows of a mat-vec grid's x dimension; the rest go to y.
const GRID_X: u32 = 32768;

/// Workgroups the attention of a decode step aims for, by cutting the keys into slices.
const ATTENTION_GROUPS: usize = 64;
/// Most slices the keys of a head are cut into.
const MAX_SPLITS: usize = 8;
use super::shaders::lanes_per_row;

/// The workgroup grid of the mat-vec `kernel` over `rows` rows on workgroups of `workgroup`
/// lanes.
fn matvec_groups(kernel: &str, rows: u32, workgroup: u32) -> [u32; 3] {
    let groups = rows.div_ceil(workgroup / lanes_per_row(kernel));
    [groups.min(GRID_X), groups.div_ceil(GRID_X), 1]
}

/// The mat-mat kernel `w` runs on `tokens` tokens and the rows and tokens its workgroup covers;
/// none where the mat-vec runs.
fn mat_mat_for(w: &Matrix, tokens: usize) -> Option<(&'static str, (u32, u32))> {
    if tokens <= w.switch.matvec_most {
        return None;
    }
    match w.switch.coop_from {
        Some(from) if tokens >= from => mat_mat_of(w, Path::Coop),
        _ => mat_mat_of(w, Path::MatMat),
    }
}

/// Where the products of a matrix change kernel with the tokens of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Switch {
    /// Most tokens the mat-vec takes; more take a mat-mat where the format has one.
    matvec_most: usize,
    /// Fewest tokens the cooperative-matrix mat-mat takes over the integer one, none for never.
    coop_from: Option<usize>,
}

impl Switch {
    /// The switch of a matrix not timed, and of every matrix at the `reference` level: the
    /// mat-vec up to the tokens one dispatch carries, the integer mat-mat past them.
    const RULE: Switch = Switch {
        matvec_most: MV_TOKENS,
        coop_from: None,
    };
}

impl crate::tensor::choice::Kept for Switch {
    fn encode(&self) -> String {
        match self.coop_from {
            Some(c) => format!("{} {c}", self.matvec_most),
            None => self.matvec_most.to_string(),
        }
    }
    fn decode(text: &str) -> Option<Self> {
        let mut parts = text.split(' ');
        let matvec_most = parts.next()?.parse().ok()?;
        let coop_from = match parts.next() {
            Some(c) => Some(c.parse().ok()?),
            None => None,
        };
        Some(Self {
            matvec_most,
            coop_from,
        })
    }
}

/// The switch of `m` on `ctx`, read back from the kept picks when they hold it, else timed by
/// [`timed_switch`] and kept.
/// A switch that cannot be timed is none: the caller keeps the rule.
fn kept_switch(ctx: &Arc<Context>, m: &Matrix) -> Option<Switch> {
    static CHOSEN: std::sync::OnceLock<
        crate::tensor::choice::Remembered<(usize, &'static str, usize, usize), Switch>,
    > = std::sync::OnceLock::new();
    let device = crate::tensor::choice::PickDevice {
        card: ctx.info.name.clone(),
        driver: format!("vulkan driver {:#x}", ctx.info.driver_version),
    };
    let key = (ctx.info.index, m.kernel, m.rows, m.cols);
    let shape = format!("{} {}x{}", m.kernel, m.rows, m.cols);
    crate::tensor::choice::kept(
        CHOSEN.get_or_init(Default::default),
        &key,
        ("vulkan product by rows", &device, &shape),
        || match timed_switch(ctx, m) {
            Ok(sw) => Some(sw),
            Err(e) => {
                tracing::debug!("vulkan {shape}: switch untimed, the rule kept: {e}");
                None
            }
        },
    )
}

/// The switch of `m` on `ctx`, timed: the mat-vec against the integer mat-mat at every token
/// count up to twice what a mat-vec dispatch carries, and the 2 mat-mats against each other at
/// every multiple of the integer tile up to twice the cooperative tile.
/// The mat-vec keeps the token counts up to the first where it is slower.
/// The cooperative mat-mat takes over from the first token count past them where the integer
/// one is slower.
fn timed_switch(ctx: &Arc<Context>, m: &Matrix) -> anyhow::Result<Switch> {
    if m.mat_mat.is_none() {
        return Ok(Switch::RULE);
    }
    let narrow: Vec<usize> = (2..=2 * MV_TOKENS).collect();
    let wide: Vec<usize> = match m.coop_mat {
        Some(_) => (MM_TOKENS as usize..=2 * super::coop::TOKENS as usize)
            .step_by(MM_TOKENS as usize)
            .collect(),
        None => Vec::new(),
    };
    let most = narrow.iter().chain(&wide).copied().max().unwrap_or(1);
    let x = vec![0.0f32; most * m.cols];
    let run = |tokens: usize, path: Path| -> Box<dyn Fn() -> anyhow::Result<f64> + '_> {
        let x = &x[..tokens * m.cols];
        Box::new(move || product_with(ctx, m, x, tokens, Some(path), 1).map(|r| r.2))
    };
    let mut runs = Vec::new();
    for &t in &narrow {
        runs.push(run(t, Path::MatVec));
        runs.push(run(t, Path::MatMat));
    }
    for &t in &wide {
        runs.push(run(t, Path::MatMat));
        runs.push(run(t, Path::Coop));
    }
    let pairs = runs.len() / 2;
    let started = std::time::Instant::now();
    let t = crate::tensor::choice::self_timed(&runs, |t| {
        (0..pairs).all(|p| t.settled(2 * p, 2 * p + 1))
    })?;
    let matvec_most = narrow
        .iter()
        .enumerate()
        .take_while(|(i, _)| !t.slower(2 * i, 2 * i + 1))
        .last()
        .map_or(1, |(_, n)| *n);
    let coop_from = wide.iter().enumerate().find_map(|(i, &n)| {
        let p = narrow.len() + i;
        (n > matvec_most && t.slower(2 * p, 2 * p + 1)).then_some(n)
    });
    let switch = Switch {
        matvec_most,
        coop_from,
    };
    crate::tensor::choice::log_pick(
        "vulkan product by rows",
        &format!("{} {}x{}", m.kernel, m.rows, m.cols),
        &format!("vulkan device {} {}", ctx.info.index, ctx.info.name),
        &format!("{switch:?}"),
        &format!(
            "medians {:?} us in pairs from 2 rows, {} rounds in {} ms",
            t.median
                .iter()
                .map(|v| (v * 10.0).round() / 10.0)
                .collect::<Vec<_>>(),
            t.rounds,
            started.elapsed().as_millis()
        ),
    );
    Ok(switch)
}

/// The quantiser's flags for activations the products of `ws` read on `tokens` rows.
///
/// Flag 1: one of them reads the f32 copy.
/// Flag 2: one of them runs a K-quant integer mat-mat, which weighs each 128 columns by a
/// single activation scale.
/// Without flag 2 every block of 32 has its own scale.
fn quant_flags(ws: &[&Matrix], tokens: usize) -> u32 {
    reader_flags(ws, |w| mat_mat_for(w, tokens).map(|(k, _)| k))
}

/// [`quant_flags`] for products whose mat-mat kernel `mat_mat` names, none for a mat-vec.
fn reader_flags(ws: &[&Matrix], mat_mat: impl Fn(&Matrix) -> Option<&'static str>) -> u32 {
    let f32_copy = ws
        .iter()
        .any(|w| matches!(w.kernel, "mv_f16" | "mv_bf16" | "mv_f32"));
    let wide = ws
        .iter()
        .any(|w| matches!(mat_mat(w), Some("mm_q4k" | "mm_q6k" | "ex_q4k" | "ex_q6k")));
    u32::from(f32_copy) | (u32::from(wide) << 1)
}

/// The grouped expert kernel the experts of `w` run on a step of `tokens` rows; none where
/// each pair runs the mat-vec.
///
/// The grouped kernel runs where the pairs an expert expects pass the rows a mat-vec takes.
fn grouped_for(w: &Matrix, s: &DenseSpec, tokens: usize) -> Option<&'static str> {
    w.mat_mat
        .filter(|_| tokens * s.used / s.experts.max(1) > w.switch.matvec_most)
        .and_then(super::shaders::grouped_kernel)
}

/// Most tiles `pairs` pairs over `experts` experts fill: each expert with a pair rounds up its
/// last tile.
fn max_tiles(pairs: usize, experts: usize) -> usize {
    pairs.div_ceil(MM_TOKENS as usize) + experts.min(pairs)
}

/// The shape of the decoder: what every layer of the stack shares.
#[derive(Debug, Clone)]
pub struct DenseSpec {
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    /// Lanes of each head RoPE rotates; the rest pass through.
    pub rope_dim: usize,
    /// RoPE pairs adjacent lanes; otherwise lanes half the rotated width apart.
    pub rope_adjacent: bool,
    pub attn_scale: f32,
    /// Positions each layer's cache holds.
    pub ctx: usize,
    /// The FFN's gate is GELU (tanh form) rather than SiLU.
    pub gelu: bool,
    /// Experts a routed FFN has, how many a token uses, and the width of one; zero experts for
    /// a dense stack.
    pub experts: usize,
    pub used: usize,
    pub expert_ffn: usize,
    /// The chosen experts' weights are scaled to sum to one.
    pub norm_topk: bool,
    /// The factor a block's output is scaled by before it joins the residual.
    pub residual_scale: Option<f32>,
    /// The cap the attention scores are squashed under by `cap * tanh(score / cap)`.
    pub attn_softcap: Option<f32>,
    /// The experts' gate and up combine through the clamped SwiGLU, `(alpha, limit)`.
    pub swiglu_clamp: Option<(f32, f32)>,
    /// The width of the shared expert a routed FFN runs beside its routed ones; 0 for none.
    pub shared_ffn: usize,
    /// How the router scores and weighs the experts.
    pub routing: Routing,
}

/// How a router turns its logits into the chosen experts and their weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Routing {
    /// The softmax of the logits, the chosen weights renormalised with
    /// [`DenseSpec::norm_topk`].
    Softmax,
    /// The sigmoid of each logit, the experts chosen on it plus each layer's choice bias, the
    /// chosen weights renormalised with `normalize`, then multiplied by `scale`.
    Sigmoid { normalize: bool, scale: f32 },
}

/// A weight as the file stores it.
pub struct RawTensor<'a> {
    pub dtype: GgmlDType,
    /// Rows (outputs) then columns (inputs).
    pub rows: usize,
    pub cols: usize,
    pub bytes: Cow<'a, [u8]>,
}

/// The FFN of a layer as the file stores it.
pub enum FfnTensors<'a> {
    Dense {
        gate: RawTensor<'a>,
        up: RawTensor<'a>,
        down: RawTensor<'a>,
    },
    /// A routed FFN: the router's weights, and each projection's experts stacked, rows of one
    /// expert after the other.
    /// The biases are the router's, one a logit, and each projection's, one row an expert.
    Experts {
        router: Vec<f32>,
        gate: RawTensor<'a>,
        up: RawTensor<'a>,
        down: RawTensor<'a>,
        router_bias: Option<Vec<f32>>,
        gate_bias: Option<Vec<f32>>,
        up_bias: Option<Vec<f32>>,
        down_bias: Option<Vec<f32>>,
        /// Added to the sigmoid scores for the choice only, one an expert.
        choice_bias: Option<Vec<f32>>,
        shared: Option<SharedTensors<'a>>,
    },
}

/// The expert every token runs beside its routed ones: a SwiGLU FFN whose output is weighed by
/// the sigmoid of `x . scalar_gate` when the file gives that gate.
pub struct SharedTensors<'a> {
    pub gate: RawTensor<'a>,
    pub up: RawTensor<'a>,
    pub down: RawTensor<'a>,
    pub scalar_gate: Option<Vec<f32>>,
}

/// One layer's tensors, read from the file.
pub struct LayerTensors<'a> {
    /// The RMS norm that opens the attention, or none when the attention reads the residual.
    pub attn_norm: Option<Vec<f32>>,
    pub q: RawTensor<'a>,
    /// The projection whose sigmoid gates the attention output, lane by lane of every head.
    pub q_gate: Option<RawTensor<'a>>,
    pub k: RawTensor<'a>,
    pub v: RawTensor<'a>,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub o: RawTensor<'a>,
    pub o_bias: Option<Vec<f32>>,
    /// Each head's sink logit, which joins its softmax denominator and adds no value.
    pub sinks: Option<Vec<f32>>,
    /// The RMS norm that opens the FFN, or none when the FFN reads the residual.
    pub ffn_norm: Option<Vec<f32>>,
    pub ffn: FfnTensors<'a>,
    /// Norms that close the attention and the FFN before their outputs join the residual.
    pub post_attn_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    /// Keys the layer attends to, the last `window` of them, in a step of a few rows and in a
    /// step of many; 0 for all.
    pub window: usize,
    pub prefill_window: usize,
    /// Which of the stack's RoPE tables the layer rotates by.
    pub rope: usize,
}

/// Whether the stack runs mat-vecs of `dtype`.
pub fn runs_format(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::Q8_0
            | GgmlDType::Q5_0
            | GgmlDType::MxFp4
            | GgmlDType::F16
            | GgmlDType::BF16
            | GgmlDType::F32
    )
}

/// Why the mat-vec cannot read a matrix of `cols` columns in `dtype`, or `None` when it can.
pub fn matrix_refusal(dtype: GgmlDType, cols: usize) -> Option<String> {
    if !runs_format(dtype) {
        return Some(format!("vulkan: no mat-vec for {}", dtype.gguf_name()));
    }
    (!cols.is_multiple_of(dtype.block_size()) || !cols.is_multiple_of(32))
        .then(|| format!("vulkan: a {} matrix of {cols} columns", dtype.gguf_name()))
}

/// Why the stack cannot run attention of `n_head` query heads over `n_kv` key/value heads of
/// `head_dim` lanes, or `None` when it can.
pub fn heads_refusal(n_head: usize, n_kv: usize, head_dim: usize) -> Option<String> {
    let runs = head_dim <= 256
        && head_dim.is_multiple_of(8)
        && n_kv != 0
        && n_head.is_multiple_of(n_kv)
        && n_head / n_kv <= super::shaders::ATTN_ROWS as usize;
    (!runs).then(|| format!("vulkan: heads of {head_dim} lanes in {n_head}/{n_kv} groups"))
}

struct Matrix {
    buf: Buffer,
    kernel: &'static str,
    /// The mat-mat kernel of the format, when it has one.
    mat_mat: Option<&'static str>,
    /// The cooperative-matrix mat-mat of the format, on a device that runs it.
    coop_mat: Option<&'static str>,
    rows: usize,
    cols: usize,
    /// Where its products change kernel with the tokens of a step.
    switch: Switch,
}

impl Matrix {
    fn upload(ctx: &Arc<Context>, t: &RawTensor, coop: bool) -> anyhow::Result<Self> {
        let block = t.dtype.block_size();
        let want = t.rows * t.cols / block * t.dtype.type_size();
        if !t.cols.is_multiple_of(block) || t.bytes.len() != want {
            anyhow::bail!(
                "vulkan: a {} matrix of {}x{} holds {} bytes, expected {want}",
                t.dtype.gguf_name(),
                t.rows,
                t.cols,
                t.bytes.len()
            );
        }
        if let Some(why) = matrix_refusal(t.dtype, t.cols) {
            anyhow::bail!("{why}");
        }
        let (kernel, mat_mat, bytes): (&'static str, Option<&'static str>, Cow<[u8]>) =
            match t.dtype {
                GgmlDType::Q4K => ("mv_q4k", Some("mm_q4k"), Cow::Borrowed(&t.bytes)),
                // Q5_K runs the mat-vec at every token count: it has no mat-mat.
                GgmlDType::Q5K => ("mv_q5k", None, Cow::Borrowed(&t.bytes)),
                GgmlDType::F16 => ("mv_f16", Some("mm_f16"), Cow::Borrowed(&t.bytes)),
                // BF16 and F32 run the mat-vec at every token count: they have no mat-mat.
                GgmlDType::BF16 => ("mv_bf16", None, Cow::Borrowed(&t.bytes)),
                GgmlDType::F32 => ("mv_f32", None, Cow::Borrowed(&t.bytes)),
                GgmlDType::Q6K => (
                    "mv_q6k",
                    Some("mm_q6k"),
                    Cow::Owned(repack(&t.bytes, 210, 208, 224)),
                ),
                GgmlDType::Q8_0 => (
                    "mv_q8_0",
                    Some("mm_q8_0"),
                    Cow::Owned(repack_q8_0(&t.bytes)),
                ),
                GgmlDType::Q5_0 => (
                    "mv_q5_0",
                    Some("mm_q5_0"),
                    Cow::Owned(repack_q5_0(&t.bytes)),
                ),
                GgmlDType::MxFp4 => ("mv_mxfp4", None, Cow::Owned(repack_mxfp4(&t.bytes))),
                other => anyhow::bail!("vulkan: no mat-vec for {}", other.gguf_name()),
            };
        let coop_mat = mat_mat.filter(|_| coop);
        Ok(Self {
            coop_mat: coop_mat.map(super::coop::kernel_for),
            buf: ctx.upload(&bytes)?,
            kernel,
            mat_mat,
            rows: t.rows,
            cols: t.cols,
            switch: Switch::RULE,
        })
    }
}

/// Blocks of `from` bytes whose last two bytes are the f16 scale, written as blocks of `to`
/// bytes with the scale moved to the aligned offset `at`.
fn repack(bytes: &[u8], from: usize, at: usize, to: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() / from * to];
    for (src, dst) in bytes.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
        dst[..from - 2].copy_from_slice(&src[..from - 2]);
        dst[at..at + 2].copy_from_slice(&src[from - 2..]);
    }
    out
}

/// Q8_0 blocks (the f16 scale first, then 32 int8) written with the scale in a word of its own.
fn repack_q8_0(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() / 34 * 36];
    for (src, dst) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(36)) {
        dst[..2].copy_from_slice(&src[..2]);
        dst[4..].copy_from_slice(&src[2..]);
    }
    out
}

/// Q5_0 blocks (the f16 scale, 4 bytes of fifth bits, then 16 bytes of nibbles) written with
/// the scale and the fifth bits in a word each.
fn repack_q5_0(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() / 22 * 24];
    for (src, dst) in bytes.chunks_exact(22).zip(out.chunks_exact_mut(24)) {
        dst[..2].copy_from_slice(&src[..2]);
        dst[4..].copy_from_slice(&src[2..]);
    }
    out
}

/// MXFP4 blocks (the E8M0 exponent, then 16 bytes of nibbles) written with the block's scale as
/// an f32 word: half the exponent's power of two, as the kernel reads each code at twice its value.
fn repack_mxfp4(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() / 17 * 20];
    for (src, dst) in bytes.chunks_exact(17).zip(out.chunks_exact_mut(20)) {
        let e = u32::from(src[0]);
        let bits = if e < 2 {
            0x0020_0000 << e
        } else {
            (e - 1) << 23
        };
        dst[..4].copy_from_slice(&bits.to_le_bytes());
        dst[4..].copy_from_slice(&src[1..]);
    }
    out
}

/// A layer's FFN on the device.
enum Ffn {
    Dense {
        gate: Matrix,
        up: Matrix,
        down: Matrix,
    },
    Experts {
        router: Buffer,
        gate: Matrix,
        up: Matrix,
        down: Matrix,
        router_bias: Option<Buffer>,
        gate_bias: Option<Buffer>,
        up_bias: Option<Buffer>,
        down_bias: Option<Buffer>,
        choice_bias: Option<Buffer>,
        shared: Option<Shared>,
    },
}

/// The shared expert of a routed FFN on the device.
struct Shared {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    /// The scalar gate as a matrix of one row, read by the f32 mat-vec.
    scalar_gate: Option<Matrix>,
}

struct Layer {
    attn_norm: Option<Buffer>,
    q: Matrix,
    q_gate: Option<Matrix>,
    k: Matrix,
    v: Matrix,
    q_bias: Option<Buffer>,
    k_bias: Option<Buffer>,
    v_bias: Option<Buffer>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    o: Matrix,
    o_bias: Option<Buffer>,
    sinks: Option<Buffer>,
    ffn_norm: Option<Buffer>,
    ffn: Ffn,
    qk_full: bool,
    post_attn_norm: Option<Buffer>,
    post_ffn_norm: Option<Buffer>,
    window: u32,
    prefill_window: u32,
    rope: usize,
    k_cache: Buffer,
    v_cache: Buffer,
}

/// The final norm and the output projection, when the stack ends the model.
impl Layer {
    /// The matrices whose products run on the step's tokens: every one but the routed experts.
    fn dense_matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut all = vec![&mut self.q, &mut self.k, &mut self.v, &mut self.o];
        all.extend(self.q_gate.as_mut());
        match &mut self.ffn {
            Ffn::Dense { gate, up, down } => all.extend([gate, up, down]),
            Ffn::Experts {
                shared: Some(sh), ..
            } => {
                all.extend([&mut sh.gate, &mut sh.up, &mut sh.down]);
                all.extend(sh.scalar_gate.as_mut());
            }
            Ffn::Experts { shared: None, .. } => {}
        }
        all
    }
}

struct Head {
    norm: Buffer,
    proj: Matrix,
    logits: Buffer,
    out: Buffer,
}

/// One dispatch of a step.
struct Op {
    kernel: &'static str,
    bufs: [vk::Buffer; super::BINDINGS as usize],
    args: [u32; 16],
    groups: [u32; 3],
    /// Waits for every earlier write of the step before it runs.
    barrier: bool,
}

/// One pair of an adapter on a projection of a layer, on the device.
struct LowRankPair {
    layer: usize,
    site: usize,
    rank: usize,
    cols: usize,
    rows: usize,
    /// `[rank, cols]`.
    down: Buffer,
    /// `[rows, rank]`.
    up: Buffer,
}

/// A recorded step: its command buffer and the descriptor sets it binds.
struct Program {
    pool: vk::CommandPool,
    descriptors: vk::DescriptorPool,
    cmd: vk::CommandBuffer,
}

/// Layers of a dense decoder resident on a Vulkan device.
pub struct VulkanStack {
    ctx: Arc<Context>,
    spec: DenseSpec,
    layers: Vec<Layer>,
    head: Option<Head>,
    /// RoPE tables, a cosine and a sine buffer each.
    ropes: Vec<(Buffer, Buffer)>,
    table_half: usize,
    table_len: usize,
    x: Buffer,
    xn: Buffer,
    xq: Buffer,
    xm: Buffer,
    q_raw: Buffer,
    k_raw: Buffer,
    v_raw: Buffer,
    q: Buffer,
    attn: Buffer,
    /// The logits of the attention output's gate.
    attn_gate: Buffer,
    /// The output of a block that a post norm closes.
    block: Buffer,
    gate: Buffer,
    up: Buffer,
    /// The logit of the shared expert's scalar gate for each token.
    shared_logit: Buffer,
    /// What the chosen experts of every token give: gate, up and down products.
    moe_gate: Buffer,
    moe_up: Buffer,
    moe_down: Buffer,
    /// The experts chosen for each token and their weights.
    route: Buffer,
    /// The pairs grouped by expert and the tiles of the grouped expert kernels.
    order: Buffer,
    tiles: Buffer,
    part: Buffer,
    io: Buffer,
    step: Buffer,
    dummy: Buffer,
    /// The pairs of the adapters attached to the model, added at strength 1.
    attached: Vec<LowRankPair>,
    /// The pairs of each adapter a request selected once, by name.
    held: Vec<(String, Vec<LowRankPair>)>,
    /// The held adapters the running request selected: their place in `held` and strength.
    selected: Vec<(usize, f32)>,
    /// The activations against a pair's `down`: [`MAX_TOKENS`] rows of the largest rank held.
    low_rank: Buffer,
    /// The steps recorded for the adapters in use, by rows, layer range and head.
    /// A change of the adapters in use forgets them.
    programs: HashMap<(usize, usize, usize, bool), Program>,
    /// Dispatches a step stops after, where a test wants the rows partway through.
    #[cfg(test)]
    stop_after: Option<usize>,
}

impl std::fmt::Debug for VulkanStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VulkanStack({} layers on {:?})",
            self.layers.len(),
            self.ctx
        )
    }
}

impl VulkanStack {
    /// Uploads `layers` to Vulkan device `device`, each as it comes, so the host holds the
    /// tensors of one layer at a time. `tables` are the RoPE tables as cosines and sines, rows
    /// of `table_half` values per position.
    pub fn new<'a>(
        device: usize,
        spec: DenseSpec,
        layers: impl IntoIterator<Item = anyhow::Result<LayerTensors<'a>>>,
        tables: &[(Vec<f32>, Vec<f32>)],
        table_half: usize,
    ) -> anyhow::Result<Self> {
        let ctx = super::context(device)?;
        let s = &spec;
        if let Some(why) = heads_refusal(s.n_head, s.n_kv, s.head_dim) {
            anyhow::bail!("{why}");
        }
        if s.rope_dim > s.head_dim || s.rope_dim / 2 > table_half {
            anyhow::bail!(
                "vulkan: RoPE over {} lanes with tables of {}",
                s.rope_dim,
                table_half
            );
        }
        if tables.is_empty() {
            anyhow::bail!("vulkan: a stack without a RoPE table");
        }
        let f32buf = |v: &[f32]| ctx.upload(&f32_bytes(v));
        let opt = |v: &Option<Vec<f32>>| v.as_deref().map(f32buf).transpose();
        let cache_bytes = (s.ctx * s.n_kv * s.head_dim * 2) as u64;
        let mut built = Vec::new();
        let mut gated = false;
        for l in layers {
            let l = l?;
            if l.rope >= tables.len() {
                anyhow::bail!("vulkan: a layer names a RoPE table the stack lacks");
            }
            gated |= l.q_gate.is_some();
            built.push(Layer {
                attn_norm: opt(&l.attn_norm)?,
                q: Matrix::upload(&ctx, &l.q, ctx.coop())?,
                q_gate: l
                    .q_gate
                    .as_ref()
                    .map(|g| Matrix::upload(&ctx, g, ctx.coop()))
                    .transpose()?,
                k: Matrix::upload(&ctx, &l.k, ctx.coop())?,
                v: Matrix::upload(&ctx, &l.v, ctx.coop())?,
                q_bias: opt(&l.q_bias)?,
                k_bias: opt(&l.k_bias)?,
                v_bias: opt(&l.v_bias)?,
                q_norm: opt(&l.q_norm)?,
                k_norm: opt(&l.k_norm)?,
                o: Matrix::upload(&ctx, &l.o, ctx.coop())?,
                o_bias: opt(&l.o_bias)?,
                sinks: opt(&l.sinks)?,
                ffn_norm: opt(&l.ffn_norm)?,
                ffn: match &l.ffn {
                    FfnTensors::Dense { gate, up, down } => Ffn::Dense {
                        gate: Matrix::upload(&ctx, gate, ctx.coop())?,
                        up: Matrix::upload(&ctx, up, ctx.coop())?,
                        down: Matrix::upload(&ctx, down, ctx.coop())?,
                    },
                    FfnTensors::Experts {
                        router,
                        gate,
                        up,
                        down,
                        router_bias,
                        gate_bias,
                        up_bias,
                        down_bias,
                        choice_bias,
                        shared,
                    } => Ffn::Experts {
                        router: f32buf(router)?,
                        gate: Matrix::upload(&ctx, gate, false)?,
                        up: Matrix::upload(&ctx, up, false)?,
                        down: Matrix::upload(&ctx, down, false)?,
                        router_bias: opt(router_bias)?,
                        gate_bias: opt(gate_bias)?,
                        up_bias: opt(up_bias)?,
                        down_bias: opt(down_bias)?,
                        choice_bias: opt(choice_bias)?,
                        shared: shared
                            .as_ref()
                            .map(|sh| -> anyhow::Result<Shared> {
                                Ok(Shared {
                                    gate: Matrix::upload(&ctx, &sh.gate, ctx.coop())?,
                                    up: Matrix::upload(&ctx, &sh.up, ctx.coop())?,
                                    down: Matrix::upload(&ctx, &sh.down, ctx.coop())?,
                                    scalar_gate: sh
                                        .scalar_gate
                                        .as_ref()
                                        .map(|w| {
                                            Matrix::upload(
                                                &ctx,
                                                &RawTensor {
                                                    dtype: GgmlDType::F32,
                                                    rows: 1,
                                                    cols: w.len(),
                                                    bytes: Cow::Owned(f32_bytes(w)),
                                                },
                                                false,
                                            )
                                        })
                                        .transpose()?,
                                })
                            })
                            .transpose()?,
                    },
                },
                qk_full: s.n_head * s.head_dim != s.head_dim
                    && l.q_norm
                        .as_ref()
                        .is_some_and(|n| n.len() == s.n_head * s.head_dim),
                post_attn_norm: opt(&l.post_attn_norm)?,
                post_ffn_norm: opt(&l.post_ffn_norm)?,
                window: l.window as u32,
                prefill_window: l.prefill_window as u32,
                rope: l.rope,
                k_cache: ctx.buffer(cache_bytes, false)?,
                v_cache: ctx.buffer(cache_bytes, false)?,
            });
        }
        // Each dense matrix shape times its switch once, and every matrix of that shape takes
        // it. At the `reference` level every matrix keeps the rule, the same on every device.
        if !crate::tensor::choice::fixed_order() {
            let mut timed: HashMap<(&'static str, usize, usize), Switch> = HashMap::new();
            for l in built.iter_mut() {
                for m in l.dense_matrices_mut() {
                    let key = (m.kernel, m.rows, m.cols);
                    let switch = match timed.get(&key) {
                        Some(sw) => *sw,
                        None => {
                            let sw = kept_switch(&ctx, m).unwrap_or(Switch::RULE);
                            timed.insert(key, sw);
                            sw
                        }
                    };
                    m.switch = switch;
                }
            }
        }
        let card = |elems: usize| ctx.buffer((elems * 4) as u64, false);
        let t = MAX_TOKENS;
        let qd = s.n_head * s.head_dim;
        let kvd = s.n_kv * s.head_dim;
        let ffn = s.ffn.max(s.shared_ffn);
        let kmax = s.hidden.max(qd).max(ffn);
        let pairs = t * s.used;
        // Rows the quantiser holds: a step's tokens, or with experts, every chosen pair.
        let act = (t * kmax).max(pairs * s.expert_ffn);
        Ok(Self {
            layers: built,
            head: None,
            ropes: tables
                .iter()
                .map(|(c, s)| Ok((f32buf(c)?, f32buf(s)?)))
                .collect::<anyhow::Result<_>>()?,
            table_half,
            table_len: tables[0].0.len() / table_half.max(1),
            x: card(t * s.hidden)?,
            xn: card(t * kmax)?,
            xq: card(act / 4)?,
            xm: card(act / 8)?,
            q_raw: card(t * qd)?,
            k_raw: card(t * kvd)?,
            v_raw: card(t * kvd)?,
            q: card(t * qd)?,
            attn: card(t * qd)?,
            attn_gate: card(if gated { t * qd } else { 4 })?,
            block: card(t * s.hidden)?,
            gate: card(t * ffn)?,
            up: card(t * ffn)?,
            shared_logit: card(t)?,
            moe_gate: card(pairs * s.expert_ffn + 4)?,
            moe_up: card(pairs * s.expert_ffn + 4)?,
            moe_down: card(pairs * s.hidden + 4)?,
            route: ctx.buffer((pairs.max(1) * 8) as u64, false)?,
            order: card(pairs.max(1))?,
            tiles: card(1 + 3 * max_tiles(pairs, s.experts))?,
            part: card(MV_TOKENS * s.n_head * MAX_SPLITS * (s.head_dim + 2))?,
            io: ctx.buffer((t * s.hidden * 4) as u64, true)?,
            step: ctx.buffer(16, true)?,
            dummy: ctx.buffer(16, false)?,
            attached: Vec::new(),
            held: Vec::new(),
            selected: Vec::new(),
            low_rank: ctx.buffer(16, false)?,
            programs: HashMap::new(),
            #[cfg(test)]
            stop_after: None,
            ctx,
            spec,
        })
    }

    /// Puts the model's final norm and output projection on the device, so a step that ends
    /// the stack hands back logits.
    pub fn attach_head(&mut self, norm: &[f32], proj: &RawTensor) -> anyhow::Result<()> {
        let proj = Matrix::upload(&self.ctx, proj, self.ctx.coop())?;
        if proj.cols != self.spec.hidden {
            anyhow::bail!("vulkan: an output head of {} columns", proj.cols);
        }
        let rows = proj.rows;
        self.head = Some(Head {
            norm: self.ctx.upload(&f32_bytes(norm))?,
            logits: self.ctx.buffer((rows * 4) as u64, false)?,
            out: self.ctx.buffer((rows * 4) as u64, true)?,
            proj,
        });
        self.forget_programs();
        Ok(())
    }

    /// Destroys every recorded step, so the next step of each shape records again.
    fn forget_programs(&mut self) {
        if self.programs.is_empty() {
            return;
        }
        let dev = self.ctx.device();
        unsafe {
            let _ = dev.device_wait_idle();
            for (_, p) in self.programs.drain() {
                dev.destroy_command_pool(p.pool, None);
                dev.destroy_descriptor_pool(p.descriptors, None);
            }
        }
    }

    /// The pairs `pairs` on the device, each checked against the projection it names.
    fn upload_pairs(&mut self, pairs: &[LowRank]) -> anyhow::Result<Vec<LowRankPair>> {
        let mut out = Vec::with_capacity(pairs.len());
        let mut widest = 0;
        for p in pairs {
            let shape = self
                .layers
                .get(p.layer)
                .and_then(|l| Self::projection(l, p.site))
                .map(|w| (w.rows, w.cols));
            if shape != Some((p.rows, p.cols)) || !p.is_whole() {
                anyhow::bail!(
                    "vulkan: an adapter pair of {}x{} rank {} on projection {} of layer {}, which is {shape:?}",
                    p.rows,
                    p.cols,
                    p.rank,
                    p.site,
                    p.layer
                );
            }
            out.push(LowRankPair {
                layer: p.layer,
                site: p.site,
                rank: p.rank,
                cols: p.cols,
                rows: p.rows,
                down: self.ctx.upload(&f32_bytes(&p.down))?,
                up: self.ctx.upload(&f32_bytes(&p.up))?,
            });
            widest = widest.max(p.rank);
        }
        let need = (MAX_TOKENS * widest * 4) as u64;
        if need > self.low_rank.size {
            self.forget_programs();
            self.low_rank = self.ctx.buffer(need, false)?;
        }
        Ok(out)
    }

    /// The matrix of projection `site` of layer `l`: none for the projections of routed
    /// experts.
    fn projection(l: &Layer, site: usize) -> Option<&Matrix> {
        match (site, &l.ffn) {
            (low_rank::Q, _) => Some(&l.q),
            (low_rank::K, _) => Some(&l.k),
            (low_rank::V, _) => Some(&l.v),
            (low_rank::O, _) => Some(&l.o),
            (low_rank::GATE, Ffn::Dense { gate, .. }) => Some(gate),
            (low_rank::UP, Ffn::Dense { up, .. }) => Some(up),
            (low_rank::DOWN, Ffn::Dense { down, .. }) => Some(down),
            _ => None,
        }
    }

    /// Keeps the pairs of adapter `name` on the device for the requests that select it.
    ///
    /// Returns the bytes they take there.
    /// An adapter already held is not uploaded again.
    pub fn hold_adapter(&mut self, name: &str, pairs: &[LowRank]) -> anyhow::Result<u64> {
        if !self.holds_adapter(name) {
            let held = self.upload_pairs(pairs)?;
            self.held.push((name.to_string(), held));
        }
        Ok(pairs.iter().map(LowRank::bytes).sum())
    }

    /// Whether the pairs of adapter `name` are on the device.
    pub fn holds_adapter(&self, name: &str) -> bool {
        self.held.iter().any(|(n, _)| n == name)
    }

    /// Replaces the pairs of the adapters attached to the model, which every step adds.
    /// An empty list attaches none.
    pub fn set_attached(&mut self, pairs: &[LowRank]) -> anyhow::Result<()> {
        if self.attached.is_empty() && pairs.is_empty() {
            return Ok(());
        }
        self.forget_programs();
        self.attached = self.upload_pairs(pairs)?;
        Ok(())
    }

    /// Selects the held adapters the next steps add, each at its strength.
    /// An empty list adds none.
    pub fn select_adapters(&mut self, wanted: &[(String, f32)]) -> anyhow::Result<()> {
        let mut selected = Vec::with_capacity(wanted.len());
        for (name, strength) in wanted {
            let at = self
                .held
                .iter()
                .position(|(n, _)| n == name)
                .ok_or_else(|| anyhow::anyhow!("vulkan: adapter {name} is not on the device"))?;
            selected.push((at, *strength));
        }
        if selected != self.selected {
            self.forget_programs();
            self.selected = selected;
        }
        Ok(())
    }

    /// The pairs the steps add, each with its strength.
    fn active(&self) -> impl Iterator<Item = (&LowRankPair, f32)> {
        self.attached.iter().map(|p| (p, 1.0)).chain(
            self.selected
                .iter()
                .flat_map(|&(at, s)| self.held[at].1.iter().map(move |p| (p, s))),
        )
    }

    /// The quantiser's flag that writes the f32 activations, when a pair in use reads them for
    /// one of the projections `sites` of layer `layer`.
    fn low_rank_flag(&self, layer: usize, sites: &[usize]) -> u32 {
        u32::from(
            self.active()
                .any(|(p, _)| p.layer == layer && sites.contains(&p.site)),
        )
    }

    /// Adds `scale` times the pairs in use on projection `site` of layer `layer` to its output
    /// `y`, from the f32 activations the quantiser left in `xn`.
    fn low_rank_ops(
        &self,
        ops: &mut Vec<Op>,
        layer: usize,
        site: usize,
        y: &Buffer,
        scale: f32,
        tokens: usize,
    ) {
        for (p, strength) in self.active() {
            if p.layer != layer || p.site != site {
                continue;
            }
            let mut a = [0u32; 16];
            a[..2].copy_from_slice(&[p.cols as u32, p.rank as u32]);
            ops.push(self.op(
                "low_rank_down",
                &[&self.xn, &p.down, &self.low_rank],
                a,
                [p.rank as u32, tokens as u32, 1],
                true,
            ));
            let mut a = [0u32; 16];
            a[..5].copy_from_slice(&[
                p.rows as u32,
                p.rank as u32,
                0,
                p.rows as u32,
                (strength * scale).to_bits(),
            ]);
            ops.push(self.op(
                "low_rank_up",
                &[&self.low_rank, &p.up, y],
                a,
                [(p.rows as u32).div_ceil(64), tokens as u32, 1],
                true,
            ));
        }
    }

    /// Whether the stack holds the output head.
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Layers the stack holds.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Positions a cache holds.
    pub fn context(&self) -> usize {
        self.spec.ctx
    }

    /// Runs `rows` (`[tokens, hidden]`, the first at position `index_pos`) through the stack's
    /// layers `[from, to)` and returns the rows that leave the last one.
    pub fn forward(
        &mut self,
        rows: &[f32],
        index_pos: usize,
        from: usize,
        to: usize,
    ) -> anyhow::Result<Vec<f32>> {
        Ok(self.run(rows, index_pos, from, to, false)?.0)
    }

    /// [`Self::forward`] through the head as well: the rows and the logits of the last row.
    pub fn forward_to_logits(
        &mut self,
        rows: &[f32],
        index_pos: usize,
        from: usize,
    ) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        if self.head.is_none() {
            anyhow::bail!("vulkan: the stack holds no output head");
        }
        let to = self.layers.len();
        let (rows, logits) = self.run(rows, index_pos, from, to, true)?;
        Ok((rows, logits.unwrap_or_default()))
    }

    fn run(
        &mut self,
        rows: &[f32],
        index_pos: usize,
        from: usize,
        to: usize,
        head: bool,
    ) -> anyhow::Result<(Vec<f32>, Option<Vec<f32>>)> {
        let h = self.spec.hidden;
        let tokens = rows.len() / h;
        if rows.len() != tokens * h || tokens == 0 {
            anyhow::bail!("vulkan: {} values are not rows of {h}", rows.len());
        }
        if to > self.layers.len() || from > to {
            anyhow::bail!(
                "vulkan: layers {from}..{to} of a stack of {}",
                self.layers.len()
            );
        }
        let end = index_pos + tokens;
        if end > self.spec.ctx || end > self.table_len {
            anyhow::bail!(
                "vulkan: position {end} is past the cache of {} positions",
                self.spec.ctx.min(self.table_len)
            );
        }
        let mut out = Vec::with_capacity(rows.len());
        let mut logits = None;
        let mut start = 0;
        while start < tokens {
            let n = (tokens - start).min(MAX_TOKENS);
            let last = start + n == tokens;
            let with_head = head && last;
            self.io
                .write(0, &f32_bytes(&rows[start * h..(start + n) * h]));
            self.step
                .write(0, &((index_pos + start) as u32).to_le_bytes());
            let key = (n, from, to, with_head);
            if !self.programs.contains_key(&key) {
                let program = self.record(n, from, to, with_head)?;
                self.programs.insert(key, program);
            }
            self.ctx.run(self.programs[&key].cmd)?;
            self.io.read_f32s(n * h, &mut out);
            if with_head {
                let head = self.head.as_ref().expect("checked");
                let mut values = Vec::new();
                head.out.read_f32s(head.proj.rows, &mut values);
                logits = Some(values);
            }
            start += n;
        }
        Ok((out, logits))
    }

    /// Pushes `y = w x` for the `tokens` rows of activations the last [`Self::quant`] left in
    /// `xq` and `xm` (and in `xn`, as f32, for the F16 kernel).
    fn matvec(
        &self,
        ops: &mut Vec<Op>,
        w: &Matrix,
        y: &Buffer,
        bias: Option<&Buffer>,
        accumulate: bool,
        scale: Option<f32>,
        tokens: usize,
        barrier: bool,
    ) {
        let rows = w.rows as u32;
        let flags = u32::from(accumulate)
            | (u32::from(bias.is_some()) << 1)
            | (u32::from(scale.is_some()) << 2);
        let bufs = [
            &w.buf,
            &self.xq,
            y,
            bias.unwrap_or(&self.dummy),
            &self.xm,
            &self.xn,
        ];
        let mut args = [0u32; 16];
        let scale = scale.unwrap_or(1.0).to_bits();
        args[..8].copy_from_slice(&[rows, w.cols as u32, tokens as u32, 0, 0, flags, scale, rows]);
        match mat_mat_for(w, tokens) {
            Some((kernel, tile)) => ops.push(self.op(
                kernel,
                &bufs,
                args,
                [rows.div_ceil(tile.0), (tokens as u32).div_ceil(tile.1), 1],
                barrier,
            )),
            None => {
                for first in (0..tokens).step_by(MV_TOKENS) {
                    args[2] = (tokens - first).min(MV_TOKENS) as u32;
                    args[3] = first as u32;
                    ops.push(self.op(
                        w.kernel,
                        &bufs,
                        args,
                        matvec_groups(w.kernel, rows, self.ctx.workgroup),
                        barrier && first == 0,
                    ));
                }
            }
        }
    }

    /// The routed FFN of a layer: route each token, run the chosen experts' gate and up, the
    /// activation, their down, and weigh the results into the residual.
    fn expert_ops(&self, ops: &mut Vec<Op>, tokens: usize, l: &Layer) {
        let Ffn::Experts {
            router,
            gate,
            up,
            down,
            router_bias,
            gate_bias,
            up_bias,
            down_bias,
            choice_bias,
            shared,
        } = &l.ffn
        else {
            return;
        };
        let s = &self.spec;
        let pairs = (tokens * s.used) as u32;
        let grouped = |w: &Matrix| grouped_for(w, s, tokens);
        // The router reads the f32 copy.
        // The shared expert's gate and up read the same activations as the routed ones.
        let shared_flags = shared
            .as_ref()
            .map_or(0, |sh| quant_flags(&[&sh.gate, &sh.up], tokens));
        ops.push(self.opening_quant(
            l.ffn_norm.as_ref(),
            tokens,
            1 | reader_flags(&[gate, up], grouped) | shared_flags,
        ));
        let (sigmoid, normalize, scale) = match s.routing {
            Routing::Softmax => (false, s.norm_topk, 1.0f32),
            Routing::Sigmoid { normalize, scale } => (true, normalize, scale),
        };
        let mut a = [0u32; 16];
        a[..9].copy_from_slice(&[
            tokens as u32,
            s.hidden as u32,
            s.experts as u32,
            s.used as u32,
            u32::from(normalize),
            u32::from(router_bias.is_some()),
            u32::from(sigmoid),
            scale.to_bits(),
            u32::from(choice_bias.is_some()),
        ]);
        ops.push(self.op(
            super::shaders::router_kernel(s.experts),
            &[
                &self.xn,
                router,
                &self.route,
                router_bias.as_ref().unwrap_or(&self.dummy),
                choice_bias.as_ref().unwrap_or(&self.dummy),
            ],
            a,
            [tokens as u32, 1, 1],
            true,
        ));
        // The scalar gate reads the f32 copy before a later quantiser overwrites it.
        if let Some(w) = shared.as_ref().and_then(|sh| sh.scalar_gate.as_ref()) {
            self.matvec(ops, w, &self.shared_logit, None, false, None, tokens, false);
        }
        if [gate, up, down].iter().any(|&w| grouped(w).is_some()) {
            let mut a = [0u32; 16];
            a[..3].copy_from_slice(&[pairs, s.experts as u32, MM_TOKENS]);
            ops.push(self.op(
                "route_tiles",
                &[&self.route, &self.order, &self.tiles],
                a,
                [1, 1, 1],
                true,
            ));
        }
        let tiles = max_tiles(pairs as usize, s.experts) as u32;
        let rows_per = s.expert_ffn;
        let product = |w: &Matrix,
                       y: &Buffer,
                       bias: Option<&Buffer>,
                       xmode: u32,
                       rows: usize,
                       barrier: bool| {
            let mut a = [0u32; 16];
            a[..8].copy_from_slice(&[
                rows as u32,
                w.cols as u32,
                s.used as u32,
                0,
                0,
                u32::from(bias.is_some()) << 1,
                xmode,
                rows as u32,
            ]);
            if let Some(kernel) = grouped(w) {
                return self.op(
                    kernel,
                    &[
                        &w.buf,
                        &self.xq,
                        y,
                        bias.unwrap_or(&self.dummy),
                        &self.xm,
                        &self.xn,
                        &self.order,
                        &self.tiles,
                    ],
                    a,
                    [(rows as u32).div_ceil(MM_ROWS), tiles, 1],
                    barrier,
                );
            }
            let mut groups = matvec_groups(w.kernel, rows as u32, self.ctx.workgroup);
            groups[2] = pairs;
            self.op(
                super::shaders::expert_kernel(w.kernel),
                &[
                    &w.buf,
                    &self.xq,
                    y,
                    bias.unwrap_or(&self.dummy),
                    &self.xm,
                    &self.xn,
                    &self.route,
                ],
                a,
                groups,
                barrier,
            )
        };
        ops.push(product(
            gate,
            &self.moe_gate,
            gate_bias.as_ref(),
            0,
            rows_per,
            true,
        ));
        ops.push(product(
            up,
            &self.moe_up,
            up_bias.as_ref(),
            0,
            rows_per,
            false,
        ));
        if let Some(sh) = shared {
            self.matvec(ops, &sh.gate, &self.gate, None, false, None, tokens, false);
            self.matvec(ops, &sh.up, &self.up, None, false, None, tokens, false);
        }
        let mode = match (s.swiglu_clamp, s.gelu) {
            (Some(_), _) => 4,
            (None, true) => 3,
            (None, false) => 2,
        };
        let mut act = self.quant(
            mode,
            &self.moe_gate,
            &self.moe_up,
            pairs as usize,
            rows_per,
            0,
            reader_flags(&[down], grouped),
        );
        if let Some((alpha, limit)) = s.swiglu_clamp {
            act.args[6] = alpha.to_bits();
            act.args[7] = limit.to_bits();
        }
        ops.push(act);
        ops.push(product(
            down,
            &self.moe_down,
            down_bias.as_ref(),
            1,
            s.hidden,
            true,
        ));
        // The shared expert's activation waits for the routed down projection, which reads the
        // quantiser's last rows.
        if let Some(sh) = shared {
            ops.push(self.quant(
                2,
                &self.gate,
                &self.up,
                tokens,
                s.shared_ffn,
                0,
                quant_flags(&[&sh.down], tokens),
            ));
            self.matvec(ops, &sh.down, &self.block, None, false, None, tokens, true);
        }
        let flags = shared
            .as_ref()
            .map_or(0, |sh| 1 | (u32::from(sh.scalar_gate.is_some()) << 1));
        let mut a = [0u32; 16];
        a[..5].copy_from_slice(&[
            tokens as u32,
            s.hidden as u32,
            s.residual_scale.unwrap_or(1.0).to_bits(),
            s.used as u32,
            flags,
        ]);
        ops.push(self.op(
            "moe_combine",
            &[
                &self.moe_down,
                &self.route,
                &self.x,
                &self.block,
                &self.shared_logit,
            ],
            a,
            [tokens as u32, 1, 1],
            true,
        ));
    }

    /// The product that ends a block, with its bias when it has one: scaled by the residual
    /// scale, then added to the residual, or with a post norm, normed first.
    /// The pairs in use on projection `site` of layer `layer` join the product before the
    /// scale and the norm.
    fn closing_product(
        &self,
        ops: &mut Vec<Op>,
        tokens: usize,
        w: &Matrix,
        bias: Option<&Buffer>,
        norm: Option<&Buffer>,
        (layer, site): (usize, usize),
    ) {
        let scale = self.spec.residual_scale;
        let Some(norm) = norm else {
            self.matvec(ops, w, &self.x, bias, true, scale, tokens, true);
            self.low_rank_ops(ops, layer, site, &self.x, scale.unwrap_or(1.0), tokens);
            return;
        };
        self.matvec(ops, w, &self.block, bias, false, scale, tokens, true);
        self.low_rank_ops(ops, layer, site, &self.block, scale.unwrap_or(1.0), tokens);
        let mut args = [0u32; 16];
        args[..4].copy_from_slice(&[
            tokens as u32,
            self.spec.hidden as u32,
            0,
            self.spec.eps.to_bits(),
        ]);
        ops.push(self.op(
            "post_norm",
            &[&self.block, norm, &self.x],
            args,
            [tokens as u32, 1, 1],
            true,
        ));
    }

    /// The products of the quantised activations: the first waits for them, the others run
    /// beside it.
    fn products(
        &self,
        ops: &mut Vec<Op>,
        tokens: usize,
        ws: &[(&Matrix, &Buffer, Option<&Buffer>, bool)],
    ) {
        for (i, (w, y, bias, accumulate)) in ws.iter().enumerate() {
            self.matvec(ops, w, y, *bias, *accumulate, None, tokens, i == 0);
        }
    }

    fn op(
        &self,
        kernel: &'static str,
        bufs: &[&Buffer],
        args: [u32; 16],
        groups: [u32; 3],
        barrier: bool,
    ) -> Op {
        let mut all = [self.dummy.buf; super::BINDINGS as usize];
        for (slot, b) in all.iter_mut().zip(bufs) {
            *slot = b.buf;
        }
        Op {
            kernel,
            bufs: all,
            args,
            groups,
            barrier,
        }
    }

    /// Quantises `rows` rows of `n` values of `a`, from float `src_off`, into `xq` and `xm`:
    /// as they are (mode 0), RMS normed with weight `b` (1), as `silu(a) * b` (2), or by
    /// another transform of the shader's list. `flags` are the quantiser's (see
    /// [`quant_flags`]).
    fn quant(
        &self,
        mode: u32,
        a: &Buffer,
        b: &Buffer,
        rows: usize,
        n: usize,
        src_off: usize,
        flags: u32,
    ) -> Op {
        let mut args = [0u32; 16];
        args[..6].copy_from_slice(&[
            rows as u32,
            n as u32,
            src_off as u32,
            self.spec.eps.to_bits(),
            flags,
            mode,
        ]);
        self.op(
            "quant",
            &[a, b, &self.dummy, &self.xq, &self.xm, &self.xn],
            args,
            [rows as u32, 1, 1],
            true,
        )
    }

    /// Quantises the residual's `tokens` rows for the block that opens: RMS normed with weight
    /// `norm`, or as they are without one.
    fn opening_quant(&self, norm: Option<&Buffer>, tokens: usize, flags: u32) -> Op {
        let (mode, weight) = match norm {
            Some(norm) => (1, norm),
            None => (0, &self.dummy),
        };
        self.quant(mode, &self.x, weight, tokens, self.spec.hidden, 0, flags)
    }

    /// The dispatches of a step of `tokens` rows through layers `[from, to)`.
    fn ops(&self, tokens: usize, from: usize, to: usize, head: bool) -> Vec<Op> {
        let s = &self.spec;
        let t = tokens as u32;
        let mut ops = Vec::new();
        for (li, l) in self.layers.iter().enumerate().take(to).skip(from) {
            let qkv = [low_rank::Q, low_rank::K, low_rank::V];
            let mut opening = vec![&l.q, &l.k, &l.v];
            opening.extend(&l.q_gate);
            ops.push(self.opening_quant(
                l.attn_norm.as_ref(),
                tokens,
                quant_flags(&opening, tokens) | self.low_rank_flag(li, &qkv),
            ));
            let mut projections = vec![
                (&l.q, &self.q_raw, l.q_bias.as_ref(), false),
                (&l.k, &self.k_raw, l.k_bias.as_ref(), false),
                (&l.v, &self.v_raw, l.v_bias.as_ref(), false),
            ];
            if let Some(g) = &l.q_gate {
                projections.push((g, &self.attn_gate, None, false));
            }
            self.products(&mut ops, tokens, &projections);
            for (site, y) in qkv.into_iter().zip([&self.q_raw, &self.k_raw, &self.v_raw]) {
                self.low_rank_ops(&mut ops, li, site, y, 1.0, tokens);
            }
            if l.qk_full {
                for (raw, norm, width) in [
                    (&self.q_raw, l.q_norm.as_ref(), s.n_head * s.head_dim),
                    (&self.k_raw, l.k_norm.as_ref(), s.n_kv * s.head_dim),
                ] {
                    let mut a = [0u32; 16];
                    a[..4].copy_from_slice(&[tokens as u32, width as u32, 1, s.eps.to_bits()]);
                    ops.push(self.op(
                        "post_norm",
                        &[raw, norm.unwrap_or(&self.dummy), raw],
                        a,
                        [t, 1, 1],
                        true,
                    ));
                }
            }
            let prep = |heads: usize, norm: Option<&Buffer>| {
                let mut a = [0u32; 16];
                a[..8].copy_from_slice(&[
                    heads as u32,
                    s.head_dim as u32,
                    u32::from(norm.is_some()),
                    s.eps.to_bits(),
                    s.rope_dim as u32,
                    u32::from(s.rope_adjacent),
                    s.n_kv as u32,
                    self.table_half as u32,
                ]);
                a
            };
            ops.push(
                self.op(
                    "prep_q",
                    &[
                        &self.q_raw,
                        l.q_norm
                            .as_ref()
                            .filter(|_| !l.qk_full)
                            .unwrap_or(&self.dummy),
                        &self.q,
                        &self.dummy,
                        &self.dummy,
                        &self.step,
                        &self.ropes[l.rope].0,
                        &self.ropes[l.rope].1,
                    ],
                    prep(s.n_head, l.q_norm.as_ref().filter(|_| !l.qk_full)),
                    [s.n_head as u32, t, 1],
                    true,
                ),
            );
            ops.push(
                self.op(
                    "prep_kv",
                    &[
                        &self.k_raw,
                        l.k_norm
                            .as_ref()
                            .filter(|_| !l.qk_full)
                            .unwrap_or(&self.dummy),
                        &l.k_cache,
                        &self.v_raw,
                        &l.v_cache,
                        &self.step,
                        &self.ropes[l.rope].0,
                        &self.ropes[l.rope].1,
                    ],
                    prep(s.n_kv, l.k_norm.as_ref().filter(|_| !l.qk_full)),
                    [s.n_kv as u32, t, 1],
                    false,
                ),
            );
            let mut a = [0u32; 16];
            a[..5].copy_from_slice(&[
                s.n_head as u32,
                s.n_kv as u32,
                s.head_dim as u32,
                s.attn_scale.to_bits(),
                s.ctx as u32,
            ]);
            a[7] = s.attn_softcap.unwrap_or(0.0).to_bits();
            a[8] = u32::from(l.sinks.is_some());
            let sinks = l.sinks.as_ref().unwrap_or(&self.dummy);
            let wide = s.head_dim > 128;
            if tokens > MV_TOKENS {
                a[5] = t;
                a[6] = l.prefill_window;
                ops.push(self.op(
                    if wide {
                        "attn_tiled_wide"
                    } else {
                        "attn_tiled"
                    },
                    &[
                        &self.q, &l.k_cache, &l.v_cache, &self.attn, sinks, &self.step,
                    ],
                    a,
                    [
                        s.n_kv as u32,
                        t.div_ceil(super::shaders::ATTN_ROWS / (s.n_head / s.n_kv) as u32),
                        1,
                    ],
                    true,
                ));
            } else {
                // Enough workgroups to fill the card: the keys are cut into slices.
                let splits = (ATTENTION_GROUPS / (s.n_head * tokens)).clamp(1, MAX_SPLITS) as u32;
                a[5] = splits;
                a[6] = l.window;
                ops.push(self.op(
                    if wide { "attention_wide" } else { "attention" },
                    &[
                        &self.q,
                        &l.k_cache,
                        &l.v_cache,
                        &self.part,
                        &self.dummy,
                        &self.step,
                    ],
                    a,
                    [s.n_head as u32, t, splits],
                    true,
                ));
                ops.push(self.op(
                    "attention_join",
                    &[&self.part, &self.dummy, &self.dummy, &self.attn, sinks],
                    a,
                    [s.n_head as u32, t, 1],
                    true,
                ));
            }
            // A gated output is the attention times the sigmoid of its gate.
            let (mode, gate) = match &l.q_gate {
                Some(_) => (5, &self.attn_gate),
                None => (0, &self.dummy),
            };
            ops.push(self.quant(
                mode,
                &self.attn,
                gate,
                tokens,
                s.n_head * s.head_dim,
                0,
                quant_flags(&[&l.o], tokens) | self.low_rank_flag(li, &[low_rank::O]),
            ));
            self.closing_product(
                &mut ops,
                tokens,
                &l.o,
                l.o_bias.as_ref(),
                l.post_attn_norm.as_ref(),
                (li, low_rank::O),
            );
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    let gate_up = [low_rank::GATE, low_rank::UP];
                    ops.push(self.opening_quant(
                        l.ffn_norm.as_ref(),
                        tokens,
                        quant_flags(&[gate, up], tokens) | self.low_rank_flag(li, &gate_up),
                    ));
                    self.products(
                        &mut ops,
                        tokens,
                        &[(gate, &self.gate, None, false), (up, &self.up, None, false)],
                    );
                    for (site, y) in gate_up.into_iter().zip([&self.gate, &self.up]) {
                        self.low_rank_ops(&mut ops, li, site, y, 1.0, tokens);
                    }
                    ops.push(self.quant(
                        if s.gelu { 3 } else { 2 },
                        &self.gate,
                        &self.up,
                        tokens,
                        s.ffn,
                        0,
                        quant_flags(&[down], tokens) | self.low_rank_flag(li, &[low_rank::DOWN]),
                    ));
                    self.closing_product(
                        &mut ops,
                        tokens,
                        down,
                        None,
                        l.post_ffn_norm.as_ref(),
                        (li, low_rank::DOWN),
                    );
                }
                Ffn::Experts { .. } => self.expert_ops(&mut ops, tokens, l),
            }
        }
        if let Some(hd) = self.head.as_ref().filter(|_| head) {
            ops.push(self.quant(
                1,
                &self.x,
                &hd.norm,
                1,
                s.hidden,
                (tokens - 1) * s.hidden,
                quant_flags(&[&hd.proj], 1),
            ));
            self.products(&mut ops, 1, &[(&hd.proj, &hd.logits, None, false)]);
        }
        ops
    }

    fn record(&self, tokens: usize, from: usize, to: usize, head: bool) -> anyhow::Result<Program> {
        #[allow(unused_mut)]
        let mut ops = self.ops(tokens, from, to, head);
        #[cfg(test)]
        if let Some(n) = self.stop_after {
            ops.truncate(n);
        }
        let dev = self.ctx.device();
        let sets = ops.len().max(1) as u32;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(sets * super::BINDINGS)];
        let descriptors = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(sets)
                    .pool_sizes(&sizes),
                None,
            )?
        };
        let layouts = vec![self.ctx.set_layout(); ops.len()];
        let sets = if ops.is_empty() {
            Vec::new()
        } else {
            unsafe {
                dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&layouts),
                )?
            }
        };
        for (op, &set) in ops.iter().zip(&sets) {
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = op
                .bufs
                .iter()
                .map(|&b| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .range(vk::WHOLE_SIZE)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
        let pool = self.ctx.command_pool()?;
        let cmd = self.ctx.command_buffer(pool)?;
        let bytes = (tokens * self.spec.hidden * 4) as u64;
        let barrier = |src: vk::AccessFlags,
                       dst: vk::AccessFlags,
                       from: vk::PipelineStageFlags,
                       to: vk::PipelineStageFlags| unsafe {
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)];
            dev.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &mb, &[], &[]);
        };
        let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        unsafe {
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            barrier(rw, vk::AccessFlags::TRANSFER_WRITE, compute, transfer);
            let region = [vk::BufferCopy::default().size(bytes)];
            dev.cmd_copy_buffer(cmd, self.io.buf, self.x.buf, &region);
            barrier(vk::AccessFlags::TRANSFER_WRITE, rw, transfer, compute);
            for (op, &set) in ops.iter().zip(&sets) {
                if op.barrier {
                    barrier(rw, rw, compute, compute);
                }
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ctx.pipeline(op.kernel)?,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ctx.pipeline_layout(),
                    0,
                    &[set],
                    &[],
                );
                let words: Vec<u8> = op.args.iter().flat_map(|a| a.to_le_bytes()).collect();
                dev.cmd_push_constants(
                    cmd,
                    self.ctx.pipeline_layout(),
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &words,
                );
                dev.cmd_dispatch(cmd, op.groups[0], op.groups[1], op.groups[2]);
            }
            barrier(rw, vk::AccessFlags::TRANSFER_READ, compute, transfer);
            dev.cmd_copy_buffer(cmd, self.x.buf, self.io.buf, &region);
            if let Some(hd) = self.head.as_ref().filter(|_| head) {
                let region = [vk::BufferCopy::default().size(hd.logits.size)];
                dev.cmd_copy_buffer(cmd, hd.logits.buf, hd.out.buf, &region);
            }
            barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
                transfer,
                vk::PipelineStageFlags::HOST,
            );
            dev.end_command_buffer(cmd)?;
        }
        Ok(Program {
            pool,
            descriptors,
            cmd,
        })
    }
}

#[cfg(test)]
impl VulkanStack {
    /// Stops every step after its first `n` dispatches (all of them for `None`).
    pub fn stop_after(&mut self, n: Option<usize>) {
        self.stop_after = n;
        self.programs.clear();
    }

    /// The position of the first dispatch of a step of `tokens` rows through layer 0 whose
    /// kernel name starts with `prefix`.
    pub fn first_dispatch(&self, tokens: usize, prefix: &str) -> Option<usize> {
        self.ops(tokens, 0, 1, false)
            .iter()
            .position(|o| o.kernel.starts_with(prefix))
    }

    /// Microseconds each kernel takes over one step of `tokens` rows at position `index_pos`
    /// through every layer and the head, summed by kernel.
    pub fn profile(
        &self,
        tokens: usize,
        index_pos: usize,
    ) -> anyhow::Result<Vec<(&'static str, f64)>> {
        let ops = self.ops(tokens, 0, self.layers.len(), self.head.is_some());
        let dev = self.ctx.device();
        let n = ops.len() as u32 + 1;
        let pool = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(n),
                None,
            )?
        };
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(ops.len() as u32 * super::BINDINGS)];
        let descriptors = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(ops.len() as u32)
                    .pool_sizes(&sizes),
                None,
            )?
        };
        let layouts = vec![self.ctx.set_layout(); ops.len()];
        let sets = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptors)
                    .set_layouts(&layouts),
            )?
        };
        for (op, &set) in ops.iter().zip(&sets) {
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = op
                .bufs
                .iter()
                .map(|&b| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .range(vk::WHOLE_SIZE)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
        self.step.write(0, &(index_pos as u32).to_le_bytes());
        let mut pipes = Vec::new();
        for op in &ops {
            pipes.push(self.ctx.pipeline(op.kernel)?);
        }
        self.ctx.submit_once(|cmd| unsafe {
            dev.cmd_reset_query_pool(cmd, pool, 0, n);
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 0);
            for (i, (op, &set)) in ops.iter().zip(&sets).enumerate() {
                // Every op serialised, so each interval is that op alone.
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mb,
                    &[],
                    &[],
                );
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipes[i]);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ctx.pipeline_layout(),
                    0,
                    &[set],
                    &[],
                );
                let words: Vec<u8> = op.args.iter().flat_map(|a| a.to_le_bytes()).collect();
                dev.cmd_push_constants(
                    cmd,
                    self.ctx.pipeline_layout(),
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &words,
                );
                dev.cmd_dispatch(cmd, op.groups[0], op.groups[1], op.groups[2]);
                dev.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    i as u32 + 1,
                );
            }
        })?;
        let mut stamps = vec![0u64; n as usize];
        unsafe {
            dev.get_query_pool_results(
                pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            dev.destroy_query_pool(pool, None);
            dev.destroy_descriptor_pool(descriptors, None);
        }
        let mut by: Vec<(&'static str, f64)> = Vec::new();
        let mut streamed: Vec<(&'static str, f64)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let us = (stamps[i + 1] - stamps[i]) as f64 * self.ctx.timestamp_period as f64 / 1e3;
            let name = if (op.kernel.starts_with("mv_") || op.kernel.starts_with("mm_"))
                && op.args[0] > 50_000
            {
                "head"
            } else {
                op.kernel
            };
            match by.iter_mut().find(|(k, _)| *k == name) {
                Some(e) => e.1 += us,
                None => by.push((name, us)),
            }
            if op.kernel.starts_with("mv_") || op.kernel.starts_with("mm_") {
                let bytes = self.weight_bytes(op);
                match streamed.iter_mut().find(|(k, _)| *k == name) {
                    Some(e) => e.1 += bytes,
                    None => streamed.push((name, bytes)),
                }
            }
        }
        for (name, bytes) in streamed {
            let us = by.iter().find(|(k, _)| *k == name).map_or(1.0, |e| e.1);
            eprintln!(
                "{name}: {:.1} MB, {:.1} GB/s",
                bytes / 1e6,
                bytes / us / 1e3
            );
        }
        Ok(by)
    }
}

#[cfg(test)]
impl VulkanStack {
    /// Bytes of weights a mat-vec op reads.
    fn weight_bytes(&self, op: &Op) -> f64 {
        let rows = op.args[0] as f64;
        let k = op.args[1] as f64;
        let per = match op.kernel {
            "mv_q4k" | "mm_q4k" => 144.0 / 256.0,
            "mv_q6k" | "mm_q6k" => 224.0 / 256.0,
            "mv_q8_0" | "mm_q8_0" => 36.0 / 32.0,
            _ => 2.0,
        };
        rows * k * per
    }
}

impl Drop for VulkanStack {
    fn drop(&mut self) {
        let dev = self.ctx.device();
        unsafe {
            let _ = dev.device_wait_idle();
            for (_, p) in self.programs.drain() {
                dev.destroy_command_pool(p.pool, None);
                dev.destroy_descriptor_pool(p.descriptors, None);
            }
        }
    }
}

/// The f16 words the cache store writes for keys `k` and values `v`, rows of `heads` heads of
/// `hd` values, at position 0 with no norm and no rotation, on device `device`.
#[cfg(test)]
pub(super) fn cache_store_probe(
    device: usize,
    k: &[f32],
    v: &[f32],
    heads: usize,
    hd: usize,
) -> anyhow::Result<(Vec<u16>, Vec<u16>)> {
    let ctx = super::context(device)?;
    let n = heads * hd;
    let kb = ctx.upload(&f32_bytes(k))?;
    let vb = ctx.upload(&f32_bytes(v))?;
    let step = ctx.upload(&0u32.to_le_bytes())?;
    let table = ctx.upload(&f32_bytes(&[1.0; 4]))?;
    let dummy = ctx.buffer(16, false)?;
    let kc = ctx.buffer((n * 2) as u64, false)?;
    let vc = ctx.buffer((n * 2) as u64, false)?;
    let out = ctx.buffer((n * 4) as u64, true)?;
    let dev = ctx.device();
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(super::BINDINGS)];
    let pool = unsafe {
        dev.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )?
    };
    let layouts = [ctx.set_layout()];
    let set = unsafe {
        dev.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )?
    }[0];
    let used: [&Buffer; 8] = [&kb, &dummy, &kc, &vb, &vc, &step, &table, &table];
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> = used
        .iter()
        .map(|b| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b.buf)
                .range(vk::WHOLE_SIZE)]
        })
        .collect();
    let writes: Vec<vk::WriteDescriptorSet> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
    let mut args = [0u32; 16];
    args[..8].copy_from_slice(&[heads as u32, hd as u32, 0, 0, 0, 0, heads as u32, 0]);
    let imm: Vec<u8> = args.iter().flat_map(|a| a.to_le_bytes()).collect();
    let pipeline = ctx.pipeline("prep_kv")?;
    ctx.submit_once(|cmd| unsafe {
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        dev.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            ctx.pipeline_layout(),
            0,
            &[set],
            &[],
        );
        dev.cmd_push_constants(
            cmd,
            ctx.pipeline_layout(),
            vk::ShaderStageFlags::COMPUTE,
            0,
            &imm,
        );
        dev.cmd_dispatch(cmd, heads as u32, 1, 1);
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &mb,
            &[],
            &[],
        );
        let half = (n * 2) as u64;
        dev.cmd_copy_buffer(
            cmd,
            kc.buf,
            out.buf,
            &[vk::BufferCopy::default().size(half)],
        );
        dev.cmd_copy_buffer(
            cmd,
            vc.buf,
            out.buf,
            &[vk::BufferCopy::default().dst_offset(half).size(half)],
        );
    })?;
    unsafe { dev.destroy_descriptor_pool(pool, None) };
    let mut bytes = vec![0u8; n * 4];
    out.read(0, &mut bytes);
    let words: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    Ok((words[..n].to_vec(), words[n..].to_vec()))
}

/// `W x` for `tokens` rows of `x` through the quantiser and the mat-vec kernel of `w`'s format,
/// on device `device`: the kernels alone, for the checks against the host.
/// Also returns how many values share an activation scale, as the stack quantises them.
#[cfg(test)]
pub(super) fn matvec_probe(
    device: usize,
    w: &RawTensor,
    x: &[f32],
    tokens: usize,
    coop: bool,
) -> anyhow::Result<(Vec<f32>, usize)> {
    product_run(device, w, x, tokens, coop, 1).map(|(ys, shared, _)| (ys, shared))
}

/// [`matvec_probe`] with the products run `reps` times in one submission, and the seconds
/// that submission took.
pub(super) fn product_run(
    device: usize,
    w: &RawTensor,
    x: &[f32],
    tokens: usize,
    coop: bool,
    reps: u32,
) -> anyhow::Result<(Vec<f32>, usize, f64)> {
    let ctx = super::context(device)?;
    let m = Matrix::upload(&ctx, w, coop && ctx.coop())?;
    // A product asked for the cooperative kernels takes them wherever a mat-mat runs.
    let path = (m.coop_mat.is_some() && tokens > m.switch.matvec_most).then_some(Path::Coop);
    product_with(&ctx, &m, x, tokens, path, reps)
}

/// The kernels a product of a matrix runs on a step's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    MatVec,
    MatMat,
    Coop,
}

/// The mat-mat kernel `path` names for `m`, with the rows and tokens of its workgroup; none
/// for the mat-vec, and none where `m` has no such kernel.
fn mat_mat_of(m: &Matrix, path: Path) -> Option<(&'static str, (u32, u32))> {
    match path {
        Path::MatVec => None,
        Path::MatMat => m.mat_mat.map(|k| (k, (MM_ROWS, MM_TOKENS))),
        Path::Coop => m
            .coop_mat
            .map(|k| (k, (super::coop::ROWS, super::coop::TOKENS))),
    }
}

/// [`product_run`] over the uploaded matrix `m` through the kernels of `path`, or through the
/// kernels the stack gives `tokens` tokens without one.
fn product_with(
    ctx: &Arc<Context>,
    m: &Matrix,
    x: &[f32],
    tokens: usize,
    path: Option<Path>,
    reps: u32,
) -> anyhow::Result<(Vec<f32>, usize, f64)> {
    let mat_mat = match path {
        Some(p) => mat_mat_of(m, p),
        None => mat_mat_for(m, tokens),
    };
    let xb = ctx.upload(&f32_bytes(x))?;
    let yb = ctx.buffer((tokens * m.rows * 4) as u64, false)?;
    let out = ctx.buffer((tokens * m.rows * 4) as u64, true)?;
    let dummy = ctx.buffer(16, false)?;
    let xq = ctx.buffer((tokens * m.cols) as u64, false)?;
    let xm = ctx.buffer((tokens * m.cols / 2) as u64, false)?;
    let xn = ctx.buffer((tokens * m.cols * 4) as u64, false)?;
    let dev = ctx.device();
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(2 * super::BINDINGS)];
    let pool = unsafe {
        dev.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&sizes),
            None,
        )?
    };
    let layouts = [ctx.set_layout(), ctx.set_layout()];
    let sets = unsafe {
        dev.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )?
    };
    let bind = |set: vk::DescriptorSet, used: [&Buffer; 6]| {
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = used
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buf)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    };
    bind(sets[0], [&xb, &dummy, &dummy, &xq, &xm, &xn]);
    bind(sets[1], [&m.buf, &xq, &yb, &dummy, &xm, &xn]);
    let rows = m.rows as u32;
    let words = |a: [u32; 8]| -> Vec<u8> {
        let mut all = [0u32; 16];
        all[..8].copy_from_slice(&a);
        all.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let flags = 1 | reader_flags(&[m], |_| mat_mat.map(|(k, _)| k));
    let quant = words([tokens as u32, m.cols as u32, 0, 0, flags, 0, 0, 0]);
    let mv = |count: usize, first: usize| {
        words([
            rows,
            m.cols as u32,
            count as u32,
            first as u32,
            0,
            0,
            0,
            rows,
        ])
    };
    let quant_pipe = ctx.pipeline("quant")?;
    // The mat-mat takes every token in one dispatch; the mat-vec takes them in batches of
    // `MV_TOKENS`, as the stack dispatches it.
    let dispatches: Vec<(vk::Pipeline, Vec<u8>, [u32; 3])> = match mat_mat {
        Some((k, tile)) => vec![(
            ctx.pipeline(k)?,
            mv(tokens, 0),
            [rows.div_ceil(tile.0), (tokens as u32).div_ceil(tile.1), 1],
        )],
        None => {
            let pipeline = ctx.pipeline(m.kernel)?;
            let groups = matvec_groups(m.kernel, rows, ctx.workgroup);
            (0..tokens)
                .step_by(MV_TOKENS)
                .map(|first| (pipeline, mv((tokens - first).min(MV_TOKENS), first), groups))
                .collect()
        }
    };
    let started = std::time::Instant::now();
    ctx.submit_once(|cmd| unsafe {
        let run = |pipe: vk::Pipeline, set: vk::DescriptorSet, imm: &[u8], g: [u32; 3]| {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                ctx.pipeline_layout(),
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                ctx.pipeline_layout(),
                vk::ShaderStageFlags::COMPUTE,
                0,
                imm,
            );
            dev.cmd_dispatch(cmd, g[0], g[1], g[2]);
        };
        let barrier = |dst: vk::AccessFlags, to: vk::PipelineStageFlags| {
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(dst)];
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                to,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        };
        run(quant_pipe, sets[0], &quant, [tokens as u32, 1, 1]);
        barrier(
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );
        for rep in 0..reps {
            // Each run writes the same output: it waits for the run before it.
            if rep > 0 {
                barrier(
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
            }
            for (pipeline, imm, groups) in &dispatches {
                run(*pipeline, sets[1], imm, *groups);
            }
        }
        barrier(
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::TRANSFER,
        );
        let region = [vk::BufferCopy::default().size(yb.size)];
        dev.cmd_copy_buffer(cmd, yb.buf, out.buf, &region);
    })?;
    let seconds = started.elapsed().as_secs_f64();
    unsafe { dev.destroy_descriptor_pool(pool, None) };
    let mut bytes = vec![0u8; tokens * m.rows * 4];
    out.read(0, &mut bytes);
    let shared = if flags & 2 != 0 && m.cols.is_multiple_of(128) {
        128
    } else {
        32
    };
    let ys = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((ys, shared, seconds))
}

/// The products of the experts of `w`, `experts` matrices stacked by rows, on routed pairs:
/// through the grouped expert kernel, then through the per-pair kernel, on device `device`.
///
/// `chosen` holds the expert of each pair, `used` pairs a token.
/// `x` holds a row a token, or with `by_pair`, a row a pair.
/// Both kernels read the activations quantised as the grouped kernel wants them.
/// The last value is the count of values that share a scale.
#[cfg(test)]
pub(super) fn grouped_probe(
    device: usize,
    w: &RawTensor,
    experts: usize,
    x: &[f32],
    chosen: &[u32],
    used: usize,
    by_pair: bool,
) -> anyhow::Result<(Vec<f32>, Vec<f32>, usize)> {
    let ctx = super::context(device)?;
    let m = Matrix::upload(&ctx, w, false)?;
    let kernel = m
        .mat_mat
        .and_then(super::shaders::grouped_kernel)
        .ok_or_else(|| anyhow::anyhow!("vulkan: no grouped kernel for {}", m.kernel))?;
    let rows = m.rows / experts;
    let pairs = chosen.len();
    let xrows = x.len() / m.cols;
    let tiles = max_tiles(pairs, experts);
    let flags = 1 | reader_flags(&[&m], |_| Some(kernel));
    let route: Vec<u8> = chosen
        .iter()
        .flat_map(|&e| [e, 0])
        .flat_map(u32::to_le_bytes)
        .collect();
    let xb = ctx.upload(&f32_bytes(x))?;
    let rb = ctx.upload(&route)?;
    let order = ctx.buffer((pairs * 4) as u64, false)?;
    let tb = ctx.buffer(((1 + 3 * tiles) * 4) as u64, false)?;
    let dummy = ctx.buffer(16, false)?;
    let xq = ctx.buffer((xrows * m.cols) as u64, false)?;
    let xm = ctx.buffer((xrows * m.cols / 2) as u64, false)?;
    let xn = ctx.buffer((xrows * m.cols * 4) as u64, false)?;
    let grouped_y = ctx.buffer((pairs * rows * 4) as u64, true)?;
    let pair_y = ctx.buffer((pairs * rows * 4) as u64, true)?;
    let args = |a: &[u32]| {
        let mut all = [0u32; 16];
        all[..a.len()].copy_from_slice(a);
        all
    };
    let (r, k, u, mode) = (rows as u32, m.cols as u32, used as u32, u32::from(by_pair));
    let mut per_pair = matvec_groups(m.kernel, r, ctx.workgroup);
    per_pair[2] = pairs as u32;
    let d = &dummy;
    let dispatches: [(&'static str, [&Buffer; 8], [u32; 16], [u32; 3]); 4] = [
        (
            "quant",
            [&xb, d, d, &xq, &xm, &xn, d, d],
            args(&[xrows as u32, k, 0, 0, flags, 0]),
            [xrows as u32, 1, 1],
        ),
        (
            "route_tiles",
            [&rb, &order, &tb, d, d, d, d, d],
            args(&[pairs as u32, experts as u32, MM_TOKENS]),
            [1, 1, 1],
        ),
        (
            kernel,
            [&m.buf, &xq, &grouped_y, d, &xm, &xn, &order, &tb],
            args(&[r, k, u, 0, 0, 0, mode]),
            [r.div_ceil(MM_ROWS), tiles as u32, 1],
        ),
        (
            super::shaders::expert_kernel(m.kernel),
            [&m.buf, &xq, &pair_y, d, &xm, &xn, &rb, d],
            args(&[r, k, u, 0, 0, 0, mode, r]),
            per_pair,
        ),
    ];
    let dev = ctx.device();
    let n = dispatches.len() as u32;
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(n * super::BINDINGS)];
    let pool = unsafe {
        dev.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(n)
                .pool_sizes(&sizes),
            None,
        )?
    };
    let layouts = vec![ctx.set_layout(); n as usize];
    let sets = unsafe {
        dev.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts),
        )?
    };
    let mut pipes = Vec::new();
    for (&(name, bufs, _, _), &set) in dispatches.iter().zip(&sets) {
        pipes.push(ctx.pipeline(name)?);
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buf)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }
    ctx.submit_once(|cmd| unsafe {
        let barrier = |dst: vk::AccessFlags, to: vk::PipelineStageFlags| {
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(dst)];
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                to,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        };
        for (((_, _, a, g), &set), &pipe) in dispatches.iter().zip(&sets).zip(&pipes) {
            barrier(
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                ctx.pipeline_layout(),
                0,
                &[set],
                &[],
            );
            let words: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            dev.cmd_push_constants(
                cmd,
                ctx.pipeline_layout(),
                vk::ShaderStageFlags::COMPUTE,
                0,
                &words,
            );
            dev.cmd_dispatch(cmd, g[0], g[1], g[2]);
        }
        barrier(vk::AccessFlags::HOST_READ, vk::PipelineStageFlags::HOST);
    })?;
    unsafe { dev.destroy_descriptor_pool(pool, None) };
    let (mut got, mut want) = (Vec::new(), Vec::new());
    grouped_y.read_f32s(pairs * rows, &mut got);
    pair_y.read_f32s(pairs * rows, &mut want);
    let shared = if flags & 2 != 0 { 128 } else { 32 };
    Ok((got, want, shared))
}
