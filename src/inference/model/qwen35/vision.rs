//! Qwen3.5 (Qwen3-VL) vision encoder - 27-block ViT + patch-embed + learned
//! pos-embed (bilinear-interpolated) + 2D rope + 2x2 spatial-merge merger.
//!
//! Input: pixel_values [n_patches, patch_dim=1536] (from image_processor::
//! preprocess_qwen35vl, 2x2-merge-grouped order) + grid (grid_h, grid_w).
//! Output: image embeddings [n_merged, 2048] (text embedding dim) where
//! n_merged = (grid_h/2).(grid_w/2), spliced into the text stream at the
//! image_token positions.
//!
//! Ported from ollama's `model/models/qwen3vl/model_vision.go` (cos/sin
//! rotate-half 2D rope) + llama.cpp qwen3vl.cpp. patch_embed is effectively a
//! Linear(1536->1152) (conv stride=patch ⇒ per-patch independent). All weights
//! F16 (run F32). NOT YET VALIDATED end-to-end - needs ollama image-embedding
//! comparison once splice+API are wired (steps 4-5).

use crate::tensor::quantized::gguf_file;
use crate::tensor::{DType, Device, Result, Tensor, D};
use std::io::{Read, Seek};

fn ld<R: Read + Seek>(c: &gguf_file::Content, r: &mut R, name: &str, d: &Device) -> Result<Tensor> {
    // MEMORY: bounded by 1 weight: the tower reads 1 tensor at a time.
    c.tensor(r, name, d)?.dequantize(d)?.to_dtype(DType::F32)
}

/// The card bytes the tower of `c` takes once loaded: every `v.` tensor in F32, the form `ld`
/// gives it.
pub fn card_bytes(c: &gguf_file::Content) -> u64 {
    c.tensor_infos
        .iter()
        .filter(|(name, _)| name.starts_with("v."))
        .map(|(_, t)| (t.shape.elem_count() * DType::F32.size_in_bytes()) as u64)
        .sum()
}
/// How the family reads a clip, as its video processor does: frames sampled at a rate within a
/// floor and a ceiling, each resized so the clip's pixels over its temporal patches stay within
/// a range.
pub struct VideoFacts {
    pub sampling: crate::inference::media::video_io::Sampling,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

/// The family's clip reading (`video_preprocessor_config.json`: `size.shortest_edge` and
/// `size.longest_edge`; the processor's `fps`, `min_frames`, `max_frames`).
pub const VIDEO: VideoFacts = VideoFacts {
    sampling: crate::inference::media::video_io::Sampling {
        fps: 2.0,
        min_frames: 4,
        max_frames: 768,
        temporal: 2,
    },
    min_pixels: 4096,
    max_pixels: 25_165_824,
};

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub n_layers: usize,      // 27
    pub hidden: usize,        // 1152
    pub n_head: usize,        // 16
    pub head_dim: usize,      // 72
    pub patch_size: usize,    // 16
    pub merge_size: usize,    // 2
    pub eps: f64,             // 1e-6
    pub rope_theta: f32,      // 10000
    pub grid_per_side: usize, // 48 (sqrt of num pos embeddings)
    pub out_dim: usize,       // 2048 (text hidden)
}
impl VisionConfig {
    pub fn from_gguf(ct: &gguf_file::Content, text_hidden: usize) -> Self {
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map_or("", |s| s.as_str());
        let g = |k: &str| ct.metadata.get(&format!("{arch}.vision.{k}"));
        let u = |k: &str, d: usize| {
            g(k).and_then(|v| v.to_u32().ok())
                .map(|v| v as usize)
                .unwrap_or(d)
        };
        let f = |k: &str, d: f32| g(k).and_then(|v| v.to_f32().ok()).unwrap_or(d);
        let hidden = u("embedding_length", 1152);
        let n_head = u("attention.head_count", 16);
        // num_positional_embeddings not always present -> infer from pos_embed rows at load.
        VisionConfig {
            n_layers: u("block_count", 27),
            hidden,
            n_head,
            head_dim: hidden / n_head.max(1),
            patch_size: u("patch_size", 16),
            merge_size: u("spatial_merge_size", 2),
            eps: f("attention.layer_norm_epsilon", 1e-6) as f64,
            rope_theta: f("rope.freq_base", 10000.0),
            grid_per_side: 48,
            out_dim: text_hidden,
        }
    }
}

struct VBlock {
    q: Tensor,
    qb: Tensor,
    k: Tensor,
    kb: Tensor,
    v: Tensor,
    vb: Tensor,
    o: Tensor,
    ob: Tensor,
    n1w: Tensor,
    n1b: Tensor,
    n2w: Tensor,
    n2b: Tensor,
    fc1: Tensor,
    fc1b: Tensor,
    fc2: Tensor,
    fc2b: Tensor,
}

fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + eps)?.sqrt()?)?
        .broadcast_mul(w)?
        .broadcast_add(b)
}
fn lin(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    x.broadcast_matmul(&w.t()?)?.broadcast_add(b)
}
fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let x1 = x.narrow(D::Minus1, 0, d / 2)?;
    let x2 = x.narrow(D::Minus1, d / 2, d / 2)?;
    // MEMORY: bounded by its input: the output has the shape of `x`.
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

pub struct Qwen35Vision {
    cfg: VisionConfig,
    patch_w: Tensor,   // [hidden, patch_dim]
    patch_b: Tensor,   // [hidden]
    pos_embed: Tensor, // [grid_per_side², hidden]
    blocks: Vec<VBlock>,
    merger_nw: Tensor,
    merger_nb: Tensor,
    merger_fc1: Tensor,
    merger_fc1b: Tensor,
    merger_fc2: Tensor,
    merger_fc2b: Tensor,
    device: Device,
}

impl Qwen35Vision {
    pub fn from_gguf<R: Read + Seek>(
        c: &gguf_file::Content,
        r: &mut R,
        text_hidden: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut cfg = VisionConfig::from_gguf(c, text_hidden);
        // Two namings: the tower inside an ollama model's file, and a llama.cpp projector file,
        // which holds the patch embedding as one slice per frame of a temporal patch, fuses the
        // attention projections and calls the merger by position.
        let projector = c.tensor_infos.contains_key("v.patch_embd.weight");
        let (patch_w, patch_b, pos_embed) = if projector {
            let mut slice = |name: &str| -> Result<Tensor> {
                let w = ld(c, r, name, device)?;
                let per_channel = w.elem_count() / (cfg.hidden * 3);
                w.reshape((cfg.hidden, 3, 1, per_channel))
            };
            // [hidden, channel, frame, pixel]: the order the patches are laid out in.
            // MEMORY: bounded by 1 weight: the slices of the patch projection laid side by side.
            let w = Tensor::cat(
                &[
                    &slice("v.patch_embd.weight")?,
                    &slice("v.patch_embd.weight.1")?,
                ],
                2,
            )?;
            let patch_dim = w.elem_count() / cfg.hidden;
            (
                w.reshape((cfg.hidden, patch_dim))?,
                ld(c, r, "v.patch_embd.bias", device)?,
                ld(c, r, "v.position_embd.weight", device)?,
            )
        } else {
            // patch_embed weight [16,16,2,3456] = 1152x1536 elems -> Linear(1536->1152).
            let pw = ld(c, r, "v.patch_embed.weight", device)?;
            let patch_dim = pw.elem_count() / cfg.hidden;
            (
                pw.reshape((cfg.hidden, patch_dim))?,
                ld(c, r, "v.patch_embed.bias", device)?,
                ld(c, r, "v.pos_embed.weight", device)?,
            )
        };
        let pos_embed = pos_embed.reshape((pos_embed.elem_count() / cfg.hidden, cfg.hidden))?;
        cfg.grid_per_side = (pos_embed.dim(0)? as f64).sqrt().round() as usize;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("v.blk.{i}");
            let mut w = |name: &str| ld(c, r, &format!("{p}.{name}"), device);
            blocks.push(if projector {
                let h = cfg.hidden;
                let qkv = w("attn_qkv.weight")?.reshape((3 * h, h))?;
                let qkvb = w("attn_qkv.bias")?;
                let part = |t: &Tensor, i: usize| t.narrow(0, i * h, h)?.contiguous();
                VBlock {
                    q: part(&qkv, 0)?,
                    qb: part(&qkvb, 0)?,
                    k: part(&qkv, 1)?,
                    kb: part(&qkvb, 1)?,
                    v: part(&qkv, 2)?,
                    vb: part(&qkvb, 2)?,
                    o: w("attn_out.weight")?,
                    ob: w("attn_out.bias")?,
                    n1w: w("ln1.weight")?,
                    n1b: w("ln1.bias")?,
                    n2w: w("ln2.weight")?,
                    n2b: w("ln2.bias")?,
                    fc1: w("ffn_up.weight")?,
                    fc1b: w("ffn_up.bias")?,
                    fc2: w("ffn_down.weight")?,
                    fc2b: w("ffn_down.bias")?,
                }
            } else {
                VBlock {
                    q: w("attn_q.weight")?,
                    qb: w("attn_q.bias")?,
                    k: w("attn_k.weight")?,
                    kb: w("attn_k.bias")?,
                    v: w("attn_v.weight")?,
                    vb: w("attn_v.bias")?,
                    o: w("attn_out.weight")?,
                    ob: w("attn_out.bias")?,
                    n1w: w("norm1.weight")?,
                    n1b: w("norm1.bias")?,
                    n2w: w("norm2.weight")?,
                    n2b: w("norm2.bias")?,
                    fc1: w("mlp.linear_fc1.weight")?,
                    fc1b: w("mlp.linear_fc1.bias")?,
                    fc2: w("mlp.linear_fc2.weight")?,
                    fc2b: w("mlp.linear_fc2.bias")?,
                }
            });
        }
        let mut merger = |ollama: &str, projector_name: &str| {
            ld(
                c,
                r,
                if projector { projector_name } else { ollama },
                device,
            )
        };
        Ok(Self {
            patch_w,
            patch_b,
            pos_embed,
            merger_nw: merger("v.merger.norm.weight", "v.post_ln.weight")?,
            merger_nb: merger("v.merger.norm.bias", "v.post_ln.bias")?,
            merger_fc1: merger("v.merger.linear_fc1.weight", "mm.0.weight")?,
            merger_fc1b: merger("v.merger.linear_fc1.bias", "mm.0.bias")?,
            merger_fc2: merger("v.merger.linear_fc2.weight", "mm.2.weight")?,
            merger_fc2b: merger("v.merger.linear_fc2.bias", "mm.2.bias")?,
            cfg,
            blocks,
            device: device.clone(),
        })
    }

    /// Bilinear-interpolate the learned pos_embed (grid_per_side²) to (gh,gw),
    /// in the 2x2-merge-grouped patch order (matching preprocess). Returns [n_patches, hidden].
    fn interp_pos_embed(&self, gh: usize, gw: usize) -> Result<Tensor> {
        let gps = self.cfg.grid_per_side;
        let ms = self.cfg.merge_size;
        let n = gh * gw;
        // gather 4 corner rows + bilinear weights for each patch, in merge-grouped order
        let mut idx: Vec<u32> = Vec::with_capacity(n * 4);
        let mut wts: Vec<f32> = Vec::with_capacity(n * 4);
        let step_h = (gps - 1) as f32 / (gh.max(2) - 1) as f32;
        let step_w = (gps - 1) as f32 / (gw.max(2) - 1) as f32;
        let mut h = 0;
        while h < gh {
            let mut w = 0;
            while w < gw {
                for mh in 0..ms {
                    for mw in 0..ms {
                        let (yh, xw) = (h + mh, w + mw);
                        let y = yh as f32 * step_h;
                        let x = xw as f32 * step_w;
                        let (fy, fx) = (y.floor() as usize, x.floor() as usize);
                        let cy = (fy + 1).min(gps - 1);
                        let cx = (fx + 1).min(gps - 1);
                        let (dy, dx) = (y - fy as f32, x - fx as f32);
                        idx.push((fy * gps + fx) as u32);
                        wts.push((1.0 - dy) * (1.0 - dx));
                        idx.push((fy * gps + cx) as u32);
                        wts.push((1.0 - dy) * dx);
                        idx.push((cy * gps + fx) as u32);
                        wts.push(dy * (1.0 - dx));
                        idx.push((cy * gps + cx) as u32);
                        wts.push(dy * dx);
                    }
                }
                w += ms;
            }
            h += ms;
        }
        let idx_t = Tensor::from_vec(idx, n * 4, &self.device)?;
        let rows = self.pos_embed.index_select(&idx_t, 0)?; // [n*4, hidden]
        let wts_t = Tensor::from_vec(wts, (n * 4, 1), &self.device)?;
        let weighted = rows
            .broadcast_mul(&wts_t)?
            .reshape((n, 4, self.cfg.hidden))?;
        weighted.sum(1) // [n, hidden]
    }

    /// 2D rope cos/sin for the patches in merge-grouped order. Returns (cos,sin) [n_patches, head_dim].
    fn rope_cos_sin(&self, gh: usize, gw: usize) -> Result<(Tensor, Tensor)> {
        let hd = self.cfg.head_dim;
        let half = hd / 2; // 36
        let quarter = half / 2; // 18
        let theta = self.cfg.rope_theta as f64;
        let ms = self.cfg.merge_size;
        let n = gh * gw;
        // per-patch (y,x) in merge-grouped order; freq[j] = pos / theta^(2j/half)
        let mut cos = vec![0f32; n * hd];
        let mut sin = vec![0f32; n * hd];
        let invf: Vec<f64> = (0..quarter)
            .map(|j| 1.0 / theta.powf((2 * j) as f64 / half as f64))
            .collect();
        let mut pi = 0usize;
        let mut h = 0;
        while h < gh {
            let mut w = 0;
            while w < gw {
                for mh in 0..ms {
                    for mw in 0..ms {
                        let (y, x) = ((h + mh) as f64, (w + mw) as f64);
                        // first `quarter` freqs use y, next `quarter` use x -> [y-freqs(18), x-freqs(18)] = half(36)
                        for j in 0..quarter {
                            let ay = (y * invf[j]) as f32;
                            let ax = (x * invf[j]) as f32;
                            // dims [j] and [j+half] share angle ay (rotate-half pairs i, i+half)
                            cos[pi * hd + j] = ay.cos();
                            sin[pi * hd + j] = ay.sin();
                            cos[pi * hd + half + j] = ay.cos();
                            sin[pi * hd + half + j] = ay.sin();
                            cos[pi * hd + quarter + j] = ax.cos();
                            sin[pi * hd + quarter + j] = ax.sin();
                            cos[pi * hd + half + quarter + j] = ax.cos();
                            sin[pi * hd + half + quarter + j] = ax.sin();
                        }
                        pi += 1;
                    }
                }
                w += ms;
            }
            h += ms;
        }
        Ok((
            Tensor::from_vec(cos, (n, hd), &self.device)?,
            Tensor::from_vec(sin, (n, hd), &self.device)?,
        ))
    }

    pub fn forward(&self, pixel_values: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let xs = pixel_values.to_dtype(DType::F32)?.to_device(&self.device)?; // [n_patches, 1536]
        let n = xs.dim(0)?;
        // patch embed (linear) + pos embed
        let mut h = lin(&xs, &self.patch_w, &self.patch_b)?; // [n, hidden]
        h = (h + self.interp_pos_embed(grid_h, grid_w)?)?;
        let (cos, sin) = self.rope_cos_sin(grid_h, grid_w)?; // [n, head_dim]
        let nh = self.cfg.n_head;
        let hd = self.cfg.head_dim;
        for blk in &self.blocks {
            let res = h.clone();
            let hn = layernorm(&h, &blk.n1w, &blk.n1b, self.cfg.eps)?;
            // qkv: [n, nh*hd] -> [nh, n, hd]
            let q = lin(&hn, &blk.q, &blk.qb)?
                .reshape((n, nh, hd))?
                .transpose(0, 1)?
                .contiguous()?;
            let k = lin(&hn, &blk.k, &blk.kb)?
                .reshape((n, nh, hd))?
                .transpose(0, 1)?
                .contiguous()?;
            let v = lin(&hn, &blk.v, &blk.vb)?
                .reshape((n, nh, hd))?
                .transpose(0, 1)?
                .contiguous()?;
            // apply rope: cos/sin [n,hd] broadcast over heads
            let cb = cos.reshape((1, n, hd))?;
            let sb = sin.reshape((1, n, hd))?;
            let q = (q.broadcast_mul(&cb)? + rotate_half(&q)?.broadcast_mul(&sb)?)?;
            let k = (k.broadcast_mul(&cb)? + rotate_half(&k)?.broadcast_mul(&sb)?)?;
            // full attention [nh, n, n]
            let scale = 1.0 / (hd as f64).sqrt();
            let scores = (q.matmul(&k.transpose(1, 2)?)? * scale)?;
            let probs = crate::tensor::ops::softmax_last_dim(&scores)?;
            let attn = probs.matmul(&v)?; // [nh, n, hd]
            let attn = attn.transpose(0, 1)?.reshape((n, nh * hd))?;
            let attn = lin(&attn, &blk.o, &blk.ob)?;
            h = (res + attn)?;
            let res = h.clone();
            let hn = layernorm(&h, &blk.n2w, &blk.n2b, self.cfg.eps)?;
            let ff = lin(&lin(&hn, &blk.fc1, &blk.fc1b)?.gelu()?, &blk.fc2, &blk.fc2b)?;
            h = (res + ff)?;
        }
        // merger: group 2x2 -> [n/4, hidden*4]; norm (over hidden, pre-merge); fc2(gelu(fc1))
        // patches are already in 2x2-merge-grouped order, so consecutive groups of 4 = one merged token.
        let hn = layernorm(&h, &self.merger_nw, &self.merger_nb, self.cfg.eps)?; // [n, hidden]
        let merged = hn.reshape((n / 4, self.cfg.hidden * 4))?; // [n_merged, 4608]
        let out = merger_mlp(
            &merged,
            &self.merger_fc1,
            &self.merger_fc1b,
            &self.merger_fc2,
            &self.merger_fc2b,
        )?;
        Ok(out) // [n_merged, out_dim=2048]
    }
}

/// The merger's projection of merged patches: `fc2(gelu(fc1(x)))`.
///
/// The merger's GELU is the exact erf form.
/// The blocks' GELU is the tanh approximation.
fn merger_mlp(
    x: &Tensor,
    fc1: &Tensor,
    fc1b: &Tensor,
    fc2: &Tensor,
    fc2b: &Tensor,
) -> Result<Tensor> {
    lin(&lin(x, fc1, fc1b)?.gelu_erf()?, fc2, fc2b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tower is counted at the F32 form it is loaded in, whatever form the file stores.
    #[test]
    fn the_tower_is_counted_in_the_form_it_is_loaded_in() {
        use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
        use crate::tensor::quantized::GgmlDType;
        let dir = crate::test_dir("loken-tower-bytes");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tower.gguf");
        let entry = |name: &str, n: usize| GgufEntry {
            name: name.to_string(),
            dims: vec![n],
            dtype: GgmlDType::F16,
            data: crate::tensor::quant_cpu::from_float_bytes(GgmlDType::F16, &vec![0.5f32; n])
                .unwrap(),
        };
        let entries = vec![
            entry("v.patch_embed.weight", 64),
            entry("v.blk.0.attn_q.weight", 32),
            entry("blk.0.attn_q.weight", 128),
        ];
        write_gguf_with_metadata(&path, &[], &entries).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let content = gguf_file::Content::read(&mut f).unwrap();
        assert_eq!(card_bytes(&content), (64 + 32) * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The merger activates with the erf GELU, not its tanh approximation.
    #[test]
    fn the_merger_activates_with_the_erf_gelu() {
        let dev = Device::Cpu;
        let eye =
            Tensor::from_vec(vec![1f32, 0., 0., 0., 1., 0., 0., 0., 1.], (3, 3), &dev).unwrap();
        let zero = Tensor::from_vec(vec![0f32; 3], 3, &dev).unwrap();
        let x = Tensor::from_vec(vec![-1f32, 0.5, 2.0], (1, 3), &dev).unwrap();
        let out = merger_mlp(&x, &eye, &zero, &eye, &zero)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1_f32()
            .unwrap();
        // 0.5 x (1 + erf(x / sqrt 2)) at -1, 0.5 and 2.
        let erf_gelu = [-0.158_655_25f32, 0.345_731_23, 1.954_499_7];
        for (got, want) in out.iter().zip(erf_gelu) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
    }
}
