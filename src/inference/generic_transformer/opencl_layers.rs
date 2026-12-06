//! The layers a placement gives an OpenCL device.
//!
//! Each OpenCL segment of the plan holds its layers in a [`OpenClStack`] built from the file's
//! blocks. The host keeps its own build of those layers, which no forward runs; the layer loop
//! hands an OpenCL segment's rows to the stack and takes the rows it returns. The stack's caches
//! are positional, so a forward from `index_pos` overwrites what a cut cache dropped.
//!
//! Without the `opencl` feature the set is always empty.

use super::*;

/// A tensor of the file, as stored: its format, rows, columns and bytes.
#[cfg_attr(not(feature = "opencl"), allow(dead_code))]
pub(super) type RawRead<'a> = dyn Fn(&str) -> Result<Option<(crate::tensor::quantized::GgmlDType, usize, usize, Vec<u8>)>>
    + 'a;

#[cfg(feature = "opencl")]
struct Segment {
    from: usize,
    to: usize,
    /// The OpenCL device that runs the segment.
    device: usize,
    stack: crate::inference::kernel::opencl_stack::OpenClStack,
}

/// The model's OpenCL segments, by the layers they run.
#[derive(Default)]
pub(crate) struct OpenClLayers {
    #[cfg(feature = "opencl")]
    segments: Vec<Segment>,
    /// The logits of the last row of the step that just left the last layer, when the segment
    /// that ran it holds the output head.
    #[cfg(feature = "opencl")]
    logits: Option<Vec<f32>>,
}

impl OpenClLayers {
    /// Whether no layer runs through OpenCL.
    pub(crate) fn is_empty(&self) -> bool {
        #[cfg(feature = "opencl")]
        return self.segments.is_empty();
        #[cfg(not(feature = "opencl"))]
        true
    }

    /// The OpenCL device that runs layer `layer`, when one does.
    pub(crate) fn device_of(&self, layer: usize) -> Option<usize> {
        #[cfg(feature = "opencl")]
        return self
            .segments
            .iter()
            .find(|s| (s.from..s.to).contains(&layer))
            .map(|s| s.device);
        #[cfg(not(feature = "opencl"))]
        {
            let _ = layer;
            None
        }
    }

    /// The end of the OpenCL segment that runs layer `layer`, when one does.
    pub(crate) fn end_of(&self, layer: usize) -> Option<usize> {
        #[cfg(feature = "opencl")]
        return self
            .segments
            .iter()
            .find(|s| (s.from..s.to).contains(&layer))
            .map(|s| s.to);
        #[cfg(not(feature = "opencl"))]
        {
            let _ = layer;
            None
        }
    }

    /// Runs `hidden` (`[1, rows, hidden]`, the first row at `index_pos`) through layers
    /// `[from, to)`, which one segment holds, and returns the rows on the host.
    pub(crate) fn run(
        &mut self,
        hidden: Tensor,
        index_pos: usize,
        from: usize,
        to: usize,
    ) -> Result<Tensor> {
        #[cfg(feature = "opencl")]
        {
            let seg = self
                .segments
                .iter_mut()
                .find(|s| s.from <= from && to <= s.to)
                .ok_or_else(|| {
                    crate::tensor::Error::msg(format!(
                        "no OpenCL segment holds layers {from}..{to}"
                    ))
                })?;
            let shape = hidden.dims().to_vec();
            // MEMORY: bounded by 1 forward's rows: the host copy the OpenCL layers take.
            let rows = hidden
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (local_from, local_to) = (from - seg.from, to - seg.from);
            let run = if local_to == seg.stack.len() && seg.stack.has_head() {
                seg.stack
                    .forward_to_logits(&rows, index_pos, local_from)
                    .map(|(rows, logits)| (rows, Some(logits)))
            } else {
                seg.stack
                    .forward(&rows, index_pos, local_from, local_to)
                    .map(|rows| (rows, None))
            };
            let (out, logits) = run.map_err(|e| crate::tensor::Error::msg(format!("{e:#}")))?;
            self.logits = logits;
            Tensor::from_vec(out, shape, &Device::Cpu)
        }
        #[cfg(not(feature = "opencl"))]
        {
            let _ = (index_pos, from, to);
            Ok(hidden)
        }
    }

    /// The logits the output head on the device gave for the step that just ran, `[1, vocab]`,
    /// taken once.
    pub(crate) fn take_logits(&mut self) -> Option<Tensor> {
        #[cfg(feature = "opencl")]
        return self.logits.take().and_then(|l| {
            let n = l.len();
            Tensor::from_vec(l, (1, n), &Device::Cpu).ok()
        });
        #[cfg(not(feature = "opencl"))]
        None
    }

    /// Chooses whether decode steps run each layer in one launch, on the segments that can.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn set_single_launch(&mut self, on: bool) {
        for s in &mut self.segments {
            s.stack.set_single_launch(on);
        }
    }

    /// The workgroups of the single-launch layer of the first segment, and a way to set them.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn single_launch_groups(&self) -> usize {
        self.segments
            .first()
            .map_or(0, |s| s.stack.single_launch_groups())
    }

    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn set_single_launch_groups(&mut self, groups: usize) {
        for s in &mut self.segments {
            s.stack.set_single_launch_groups(groups);
        }
    }

    /// What the device of each segment reports of its single-launch layer kernel.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn single_launch_facts(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.stack.single_launch_facts())
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Whether every segment runs decode steps with one launch to a layer.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn single_launch(&self) -> bool {
        self.segments.iter().all(|s| s.stack.single_launch())
    }

    /// The tile of the prompt attention of the first segment at `pos`, 0 for a workgroup to a
    /// (row, head), the tiles it can run, and a way to keep one.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn prompt_tile(&self, pos: usize) -> usize {
        self.segments
            .first()
            .map_or(0, |s| s.stack.prompt_tile(pos))
    }

    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn prompt_tiles(&self) -> Vec<usize> {
        self.segments
            .first()
            .map_or(Vec::new(), |s| s.stack.prompt_tiles())
    }

    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn set_prompt_tile(&mut self, tile: usize) -> anyhow::Result<()> {
        for s in &mut self.segments {
            s.stack.set_prompt_tile(tile)?;
        }
        Ok(())
    }

    /// Starts tracing the stages of every segment.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn start_trace(&mut self) {
        for s in &mut self.segments {
            s.stack.start_trace();
        }
    }

    /// The stages every segment traced, and the end of the trace.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn take_trace(&mut self) -> Vec<(&'static str, f64, usize)> {
        self.segments
            .iter_mut()
            .flat_map(|s| s.stack.take_trace())
            .collect()
    }

    /// Starts reading the activation buffers of every segment after each stage.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn start_probe(&mut self) {
        for s in &mut self.segments {
            s.stack.start_probe();
        }
    }

    /// The buffers every segment read, stage by stage, and the end of the probe.
    #[cfg(all(test, feature = "opencl"))]
    pub(crate) fn take_probe(
        &mut self,
    ) -> Vec<(
        &'static str,
        crate::inference::kernel::opencl_stack::Snapshot,
    )> {
        self.segments
            .iter_mut()
            .flat_map(|s| s.stack.take_probe())
            .collect()
    }

    /// The first `rows` positions of layer `li`'s key and value cache on its segment, the RoPE
    /// tables of that segment and the values each position holds in them.
    #[cfg(all(test, feature = "opencl"))]
    #[allow(clippy::type_complexity)]
    pub(crate) fn cache_and_tables(
        &self,
        li: usize,
        rows: usize,
    ) -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize)> {
        let s = self
            .segments
            .iter()
            .find(|s| s.from <= li && li < s.to)
            .ok_or_else(|| anyhow::anyhow!("no segment runs layer {li}"))?;
        s.stack.cache_and_tables(li - s.from, rows)
    }

    /// Whether every segment holds the pairs of adapter `name` on its device.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    pub(crate) fn holds_adapter(&self, name: &str) -> bool {
        #[cfg(feature = "opencl")]
        return self.segments.iter().all(|s| s.stack.holds_adapter(name));
        #[cfg(not(feature = "opencl"))]
        {
            let _ = name;
            true
        }
    }

    /// Keeps the pairs of adapter `name` on the device of each segment, for the requests that
    /// select it, and returns the bytes they take there.
    /// `pairs` name the model's layers; each segment takes those of its own layers.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    pub(crate) fn hold_adapter(
        &mut self,
        name: &str,
        pairs: &[crate::inference::kernel::low_rank::LowRank],
    ) -> Result<u64> {
        #[cfg(feature = "opencl")]
        {
            let mut bytes = 0;
            for s in &mut self.segments {
                let own = Self::own_pairs(s, pairs);
                bytes += s.stack.hold_adapter(name, &own).map_err(|e| {
                    crate::tensor::Error::msg(format!(
                        "opencl({}): adapter {name}: {e:#}",
                        s.device
                    ))
                })?;
            }
            Ok(bytes)
        }
        #[cfg(not(feature = "opencl"))]
        {
            let _ = (name, pairs);
            Ok(0)
        }
    }

    /// Replaces the pairs of the attached adapters on the device of each segment.
    /// `pairs` name the model's layers; each segment takes those of its own layers.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    pub(crate) fn set_attached(
        &mut self,
        pairs: &[crate::inference::kernel::low_rank::LowRank],
    ) -> Result<()> {
        #[cfg(feature = "opencl")]
        for s in &mut self.segments {
            let own = Self::own_pairs(s, pairs);
            s.stack.set_attached(&own).map_err(|e| {
                crate::tensor::Error::msg(format!("opencl({}): attached adapters: {e:#}", s.device))
            })?;
        }
        #[cfg(not(feature = "opencl"))]
        let _ = pairs;
        Ok(())
    }

    /// Selects the held adapters the next steps of every segment add, each at its strength.
    #[cfg(any(feature = "vulkan", feature = "opencl"))]
    pub(crate) fn select_adapters(&mut self, wanted: &[(String, f32)]) -> Result<()> {
        #[cfg(feature = "opencl")]
        for s in &mut self.segments {
            s.stack
                .select_adapters(wanted)
                .map_err(|e| crate::tensor::Error::msg(format!("{e:#}")))?;
        }
        #[cfg(not(feature = "opencl"))]
        let _ = wanted;
        Ok(())
    }

    /// The pairs of `pairs` on the layers of segment `s`, counted from its first layer.
    #[cfg(feature = "opencl")]
    fn own_pairs(
        s: &Segment,
        pairs: &[crate::inference::kernel::low_rank::LowRank],
    ) -> Vec<crate::inference::kernel::low_rank::LowRank> {
        pairs
            .iter()
            .filter(|p| (s.from..s.to).contains(&p.layer))
            .map(|p| crate::inference::kernel::low_rank::LowRank {
                layer: p.layer - s.from,
                ..p.clone()
            })
            .collect()
    }

    /// Forgets the logits of an earlier step.
    pub(crate) fn clear_logits(&mut self) {
        #[cfg(feature = "opencl")]
        {
            self.logits = None;
        }
    }

    /// Builds a stack for every OpenCL segment of `plan`. `layers` are the host builds of the
    /// model's layers, the first being layer `first` of the stack; `read` gives the file's
    /// blocks; `cos` and `sin` are the host RoPE tables. `head_norm` is the final RMS norm's
    /// weight when the output head may run on the device of the segment that ends the model.
    #[cfg_attr(not(feature = "opencl"), allow(unused_variables))]
    pub(super) fn build(
        plan: &HeteroPlan,
        config: &GenericTransformerConfig,
        layers: &[GenericTransformerLayer],
        first: usize,
        read: &RawRead<'_>,
        cos: &Tensor,
        sin: &Tensor,
        head_norm: Option<&Tensor>,
    ) -> Result<Self> {
        #[cfg(feature = "opencl")]
        {
            use crate::inference::place::layer_executor::DeviceKind;
            let mut segments = Vec::new();
            for seg in &plan.segments {
                let DeviceKind::OpenCL(device) = seg.kind else {
                    continue;
                };
                let from = seg.layer_start - first;
                let to = seg.layer_end - first;
                let ends = seg.layer_end == plan.total_layers;
                let head = head_norm.filter(|_| ends);
                let stack = build_stack(
                    device,
                    config,
                    &layers[from..to],
                    seg.layer_start,
                    read,
                    cos,
                    sin,
                    head,
                )
                .map_err(|e| {
                    crate::tensor::Error::msg(format!(
                        "opencl({device}): layers {}..{}: {e:#}",
                        seg.layer_start, seg.layer_end
                    ))
                })?;
                tracing::info!(
                    "opencl({device}): layers {}..{} resident",
                    seg.layer_start,
                    seg.layer_end
                );
                segments.push(Segment {
                    from,
                    to,
                    device,
                    stack,
                });
            }
            Ok(Self {
                segments,
                logits: None,
            })
        }
        #[cfg(not(feature = "opencl"))]
        Ok(Self::default())
    }
}

/// Why the OpenCL layers cannot build a model of `config`, read from its header, or `None`
/// when they can.
///
/// `stored` gives the format and the columns the header lists a tensor with, `None` for a
/// tensor it does not list.
/// A layer tensor the mat-vec does not read, in its format or its columns, refuses the model.
/// Heads the attention does not run refuse it too.
pub(crate) fn header_refusal(
    config: &GenericTransformerConfig,
    stored: &dyn Fn(&str) -> Option<(crate::tensor::quantized::GgmlDType, usize)>,
) -> Option<String> {
    #[cfg(feature = "opencl")]
    {
        use crate::inference::kernel::opencl_stack::{heads_refusal, matrix_refusal, runs_format};
        use crate::tensor::quantized::GgmlDType;
        if let Some(why) = config_refusal(config) {
            return Some(format!("the OpenCL layers do not run {why}"));
        }
        if let Some(why) = heads_refusal(config.n_head, config.n_kv_head, config.head_dim) {
            return Some(why);
        }
        (0..config.n_layers)
            .flat_map(|il| LAYER_TENSORS.map(|t| format!("blk.{il}.{t}.weight")))
            .find_map(|name| {
                let (dtype, cols) = stored(&name)?;
                if !float_format(dtype) && !runs_format(dtype) {
                    return Some(format!(
                        "{name} is {}, which the OpenCL mat-vec does not read",
                        dtype.gguf_name()
                    ));
                }
                // A float format the mat-vec does not read reaches it as F32.
                let read = match runs_format(dtype) {
                    true => dtype,
                    false => GgmlDType::F32,
                };
                matrix_refusal(read, cols).map(|why| format!("{name}: {why}"))
            })
    }
    #[cfg(not(feature = "opencl"))]
    {
        let _ = (config, stored);
        Some("this build has no OpenCL layers".to_string())
    }
}

/// The tensors of a layer the stack reads in their own format.
#[cfg(feature = "opencl")]
const LAYER_TENSORS: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Whether `dtype` is a float format.
#[cfg(feature = "opencl")]
fn float_format(dtype: crate::tensor::quantized::GgmlDType) -> bool {
    use crate::tensor::quantized::GgmlDType;
    matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
}

/// Why the stack cannot run this model's layers, or `None` when it can.
#[cfg(feature = "opencl")]
fn refusal(
    config: &GenericTransformerConfig,
    layers: &[GenericTransformerLayer],
) -> Option<String> {
    if let Some(why) = config_refusal(config) {
        return Some(why.to_string());
    }
    for l in layers {
        let shape = [
            (!l.attends(), "a recurrent layer"),
            (l.moe.is_some(), "routed experts"),
            (l.ffn_norm.is_none(), "a layer without an FFN norm"),
            (
                l.rope_freq_factors.is_some() != layers[0].rope_freq_factors.is_some(),
                "RoPE frequency factors on some layers only",
            ),
            (l.attn_v_norm_ones.is_some(), "normalised values"),
            (
                l.attn_layer_scale.is_some() || l.ffn_layer_scale.is_some(),
                "a scale per channel on a residual branch",
            ),
            (l.flags.erf_gelu, "the error-function GELU"),
            (
                !matches!(l.attn_norm, super::config::WeightedNorm::Rms(_)),
                "a norm other than RMS",
            ),
        ];
        if let Some((_, why)) = shape.iter().find(|(on, _)| *on) {
            return Some(why.to_string());
        }
    }
    None
}

/// Why the stack cannot run a model of `config`, whatever its layers hold, or `None` when it
/// can.
#[cfg(feature = "opencl")]
fn config_refusal(config: &GenericTransformerConfig) -> Option<&'static str> {
    let c = config;
    let f = &c.flags;
    let checks: [(bool, &str); 19] = [
        (f.is_moe, "a mixture of experts"),
        (f.fused_qkv, "a fused QKV projection"),
        (
            f.fused_ffn_gate_up || f.is_phi2_simple_ffn,
            "a fused or gate-less FFN",
        ),
        (f.use_gelu, "a GELU FFN"),
        (f.layer_norm, "LayerNorm"),
        (f.has_post_attn_norm || f.has_post_ffn_norm, "post norms"),
        (f.parallel_attn, "parallel attention"),
        (f.has_attn_sinks, "attention sinks"),
        (f.value_rms_norm, "normalised values"),
        (
            f.has_attn_output_bias || f.has_ffn_bias,
            "output or FFN biases",
        ),
        (c.sliding_window.is_some(), "a sliding window"),
        (c.attn_logit_softcapping.is_some(), "attention softcapping"),
        (c.residual_scale.is_some(), "a residual scale"),
        (c.shared_kv_layers > 0, "shared KV layers"),
        (c.ssm.is_some(), "a recurrent mixer"),
        (
            c.hyper.is_some() || c.ngram.is_some(),
            "wide residual streams",
        ),
        (c.attn_output_gate, "a gated attention output"),
        (c.indexer.is_some(), "sparse attention"),
        (c.max_alibi_bias.is_some(), "an ALiBi position bias"),
    ];
    checks.iter().find(|(on, _)| *on).map(|(_, why)| *why)
}

#[cfg(feature = "opencl")]
fn build_stack(
    device: usize,
    config: &GenericTransformerConfig,
    layers: &[GenericTransformerLayer],
    first: usize,
    read: &RawRead<'_>,
    cos: &Tensor,
    sin: &Tensor,
    head_norm: Option<&Tensor>,
) -> anyhow::Result<crate::inference::kernel::opencl_stack::OpenClStack> {
    use crate::inference::kernel::opencl_stack::{
        matrix_refusal, runs_format, DenseSpec, LayerTensors, RawTensor,
    };
    if let Some(why) = refusal(config, layers) {
        anyhow::bail!("the OpenCL layers do not run {why}");
    }
    // MEMORY: bounded by 1 weight of 1 layer.
    let host = |t: &Tensor| -> anyhow::Result<Vec<f32>> {
        Ok(t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    };
    let raw = |name: String| -> anyhow::Result<RawTensor> {
        let (dtype, rows, cols, bytes) =
            read(&name)?.ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        if !runs_format(dtype) {
            anyhow::bail!(
                "{name} is {}, which the OpenCL mat-vec does not read",
                dtype.gguf_name()
            );
        }
        Ok(RawTensor {
            dtype,
            rows,
            cols,
            bytes,
        })
    };
    let rope_dim = config
        .rope_dim
        .filter(|&d| d > 0 && d < config.head_dim)
        .unwrap_or(config.head_dim);
    let spec = DenseSpec {
        hidden: config.embedding_length,
        n_head: config.n_head,
        n_kv: config.n_kv_head,
        head_dim: config.head_dim,
        ffn: config.flags.intermediate_size.max(config.ffn_dim),
        eps: config.rms_norm_eps as f32,
        rope_dim,
        rope_adjacent: config.flags.use_rope_i,
        attn_scale: config
            .attention_scale
            .unwrap_or_else(|| 1.0 / (config.head_dim as f64).sqrt()) as f32,
        ctx: config.effective_max_context(),
    };
    let mut tensors = Vec::with_capacity(layers.len());
    for (i, l) in layers.iter().enumerate() {
        let p = format!("blk.{}", first + i);
        let norm_of =
            |n: &Option<crate::tensor::layer::RmsNorm>| -> anyhow::Result<Option<Vec<f32>>> {
                n.as_ref().map(|n| host(n.weight())).transpose()
            };
        let bias = |b: &Option<Tensor>| -> anyhow::Result<Option<Vec<f32>>> {
            b.as_ref().map(host).transpose()
        };
        let ffn = raw(format!("{p}.ffn_gate.weight"))?;
        if ffn.rows != spec.ffn {
            anyhow::bail!(
                "{p}: an FFN of {} rows, the config says {}",
                ffn.rows,
                spec.ffn
            );
        }
        tensors.push(LayerTensors {
            attn_norm: host(l.attn_norm.weight())?,
            q: raw(format!("{p}.attn_q.weight"))?,
            k: raw(format!("{p}.attn_k.weight"))?,
            v: raw(format!("{p}.attn_v.weight"))?,
            q_bias: bias(&l.attn_q_bias)?,
            k_bias: bias(&l.attn_k_bias)?,
            v_bias: bias(&l.attn_v_bias)?,
            q_norm: norm_of(&l.attn_q_norm)?,
            k_norm: norm_of(&l.attn_k_norm)?,
            o: raw(format!("{p}.attn_output.weight"))?,
            ffn_norm: host(
                l.ffn_norm
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("{p}: no FFN norm"))?
                    .weight(),
            )?,
            gate: ffn,
            up: raw(format!("{p}.ffn_up.weight"))?,
            down: raw(format!("{p}.ffn_down.weight"))?,
        });
    }
    // Every layer rotates by the first layer's phases, its frequency factors applied.
    let (cos, sin) = match layers.first() {
        Some(l) if l.rope_freq_factors.is_some() => {
            l.rope_table().rows(0, cos.dim(0)?, &Device::Cpu)?
        }
        _ => (cos.clone(), sin.clone()),
    };
    let half = cos.dim(1)?;
    let mut stack = crate::inference::kernel::opencl_stack::OpenClStack::new(
        device,
        spec,
        tensors,
        &host(&cos)?,
        &host(&sin)?,
        half,
    )?;
    // The head goes with the last layer when the file's projection is in a format the
    // mat-vec reads; otherwise the host keeps it.
    if let Some(norm) = head_norm {
        let proj = ["output.weight", "token_embd.weight"]
            .into_iter()
            .find_map(|n| read(n).transpose())
            .transpose()?;
        match proj {
            Some((dtype, rows, cols, bytes)) if matrix_refusal(dtype, cols).is_none() => {
                let proj = RawTensor {
                    dtype,
                    rows,
                    cols,
                    bytes,
                };
                stack.attach_head(&host(norm)?, &proj)?;
            }
            _ => tracing::info!("opencl({device}): the output head stays on the host"),
        }
    }
    Ok(stack)
}
