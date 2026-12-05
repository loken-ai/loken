//! Pixtral (image->text) - the Pixtral-ViT vision encoder + 2-layer GELU projector that maps patch
//! features into the language model's embedding space.
//!
//! Loaded from the llama.cpp `mmproj-*-pixtral-*.gguf` (`clip-vision`, projector_type "pixtral").
//! Tensors: `v.*` = the ViT, `mm.*` = the projector, `v.token_embd.img_break` = the [IMG_BREAK]
//! embedding (inserted between image rows in the decoder stream). The width, depth, heads,
//! patch, image size, normalisation and epsilon come from the `clip.vision.*` metadata.
//!
//! Also loaded from a checkpoint in the vendor's native layout whose `params.json` declares a
//! `vision_encoder`: `vision_encoder.*` = the ViT, `vision_language_adapter.*` = the projector.
//! Such a tower may merge each square of `spatial_merge_size` patches into one row
//! (`patch_merger.merging_layer`) after a norm (`pre_mm_projector_norm`).
//! The [IMG_BREAK] embedding is then the row of the token table at `image_break_token_id`.
//!
//! Pixtral-ViT (bias-free attention, RMSNorm, SwiGLU, 2D-RoPE θ=10000; ln_pre then blocks, NO final
//! norm): image [1,3,H,W] -> patch Conv2d -> [gh.gw,dim] -> ln_pre -> blocks[rms->attn(+rope)->res,
//! rms->SwiGLU->res] -> projector mm.1->GELU->mm.2 -> [gh.gw, proj].
//!
//! Pixtral RoPE-2D: freqs=1/θ^(i/half), i∈0..half with half = hd/2; height uses freqs[0::2], width
//! freqs[1::2]; patch (r,c) -> rot = cat(r.freqs_h, c.freqs_w) -> emb=cat(rot,rot)[hd] -> cos/sin,
//! rotate_half.
//!
//! Self-contained on the native substrate (mmproj-dequant->F32, explicit matmuls). The native GGUF
//! reader reverses ggml `ne` -> weights arrive [out,in], conv [out,in,kh,kw].

use crate::inference::model::mmproj::MmprojVision;
use crate::tensor::layer::{Conv2d, Conv2dConfig};
use crate::tensor::{Device, Result, Tensor};

/// The rotary base of the towers an `mmproj` carries: the file does not state it.
const THETA: f32 = 10000.0;

fn err(m: String) -> crate::tensor::Error {
    crate::tensor::Error(m)
}

/// Preprocess EXACTLY like HF `PixtralImageProcessor` (so the ViT sees identical pixel_values):
/// ratio = max(h,w)/longest_edge; if >1 floor-scale both; grid = CEIL(dim/patch); resize the
/// ORIGINAL straight to (gh.patch, gw.patch) with bicubic (CatmullRom = PIL BICUBIC);
/// normalise with the mmproj's statistics. Returns native `[1,3,H,W]` + the patch grid.
///
/// Each side is a whole number of `merge x merge` squares of patches.
fn preprocess(
    img: &image::RgbImage,
    geo: &MmprojVision,
    merge: usize,
    dev: &Device,
) -> Result<(Tensor, usize, usize)> {
    let longest_edge = geo.image_size;
    let patch = geo.patch * merge.max(1);
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    let ratio = (h0 as f32 / longest_edge as f32).max(w0 as f32 / longest_edge as f32);
    let (mut h, mut w) = (h0, w0);
    if ratio > 1.0 {
        h = (h0 as f32 / ratio).floor() as usize;
        w = (w0 as f32 / ratio).floor() as usize;
    }
    // A very thin/wide image floors a side to 0; keep at least one patch so
    // `(dim-1)` can't underflow (release: wraps to usize::MAX -> OOM abort).
    let (h, w) = (h.max(patch), w.max(patch));
    let (gh, gw) = ((h - 1) / patch + 1, (w - 1) / patch + 1);
    let (h, w) = (gh * patch, gw * patch);
    let rz = if w == w0 && h == h0 {
        img.clone()
    } else {
        image::imageops::resize(
            img,
            w as u32,
            h as u32,
            image::imageops::FilterType::CatmullRom,
        )
    };
    let mut v = vec![0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let p = rz.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                v[c * h * w + y * w + x] = (p[c] as f32 / 255.0 - geo.mean[c]) / geo.std[c];
            }
        }
    }
    let t = Tensor::from_vec_f32(v, (1usize, 3usize, h, w))?.to_device(dev)?;
    Ok((t, h / geo.patch, w / geo.patch))
}

/// `x [n,in] . wᵀ` (`w` is `[out,in]`) -> `[n,out]`, optional bias.
fn lin(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.matmul(&w.transpose(0, 1)?.contiguous()?)?;
    match b {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}

/// RMSNorm: x / sqrt(mean(x²)+eps) . w. Pixtral vision uses these genuinely-small trained weights
/// BARE (γ ≈ 0.02, some negative) - VERIFIED against the HF safetensors (ln_pre.weight mean 0.0215
/// range [-0.004,0.112] == the mmproj value, i.e. the mmproj stored the raw HF weight, no delta).
/// Confirmed bit-exact (cosine 1.0 per-layer) vs the real transformers PixtralVisionModel. The small
/// γ keeps the per-block signal small; the residual still grows to ~3 by the last block (attention/
/// FFN projections dominate), matching transformers exactly.
fn rmsnorm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    x.rms_norm(w, eps)
}

/// rotate_half: [x1, x2] (halves along last dim) -> [-x2, x1].
/// The GGUF/mmproj stores the ViT Q/K projections PERMUTED for interleaved (GPT-J) rope - the same
/// row-interleave llama.cpp applies at conversion. Our 2D-RoPE uses `rotate_half` (NeoX/split-half,
/// matching transformers `PixtralVisionModel`), so un-permute Q/K rows back to NeoX layout at load:
/// per head, neox[i]=int[2i], neox[hd/2+i]=int[2i+1]. Without this the ViT features are wrong
/// (cos≈0.03 vs the reference) and perception fails (dog->cow). V/O are rope-free - left untouched.
fn deinterleave_qk(w: Vec<f32>, out_dim: usize, in_dim: usize, hd: usize) -> Vec<f32> {
    let (nh, half) = (out_dim / hd, hd / 2);
    let mut o = vec![0f32; w.len()];
    for h in 0..nh {
        let base = h * hd;
        for i in 0..half {
            let (s0, d0) = ((base + 2 * i) * in_dim, (base + i) * in_dim);
            let (s1, d1) = ((base + 2 * i + 1) * in_dim, (base + half + i) * in_dim);
            o[d0..d0 + in_dim].copy_from_slice(&w[s0..s0 + in_dim]);
            o[d1..d1 + in_dim].copy_from_slice(&w[s1..s1 + in_dim]);
        }
    }
    o
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let d = x.shape().dims();
    let last = d[d.len() - 1];
    let h = last / 2;
    let x1 = x.narrow(d.len() - 1, 0, h)?;
    let x2 = x.narrow(d.len() - 1, h, h)?;
    // MEMORY: bounded by its input: the output has the shape of `x`.
    Tensor::cat(&[&x2.affine(-1.0, 0.0)?, &x1], d.len() - 1)
}

/// Pixtral 2D-RoPE cos/sin for a grid of `ghxgw` patches (row-major). Returns `([n,hd],[n,hd])`.
fn rope_cos_sin(
    gh: usize,
    gw: usize,
    hd: usize,
    theta: f32,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = hd / 2;
    let nf = half / 2;
    // freqs[i] = 1/θ^(i/half), i∈0..half ; h uses even indices, w uses odd.
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf(i as f32 / half as f32))
        .collect();
    let fh: Vec<f32> = (0..nf).map(|i| freqs[2 * i]).collect();
    let fw: Vec<f32> = (0..nf).map(|i| freqs[2 * i + 1]).collect();
    let n = gh * gw;
    let mut cos = vec![0f32; n * hd];
    let mut sin = vec![0f32; n * hd];
    for r in 0..gh {
        for c in 0..gw {
            let p = r * gw + c;
            for i in 0..nf {
                let ah = r as f32 * fh[i];
                let aw = c as f32 * fw[i];
                // rot = [r.fh (nf), c.fw (nf)] ; emb = cat(rot,rot) (hd)
                for &(off, a) in &[(i, ah), (nf + i, aw)] {
                    cos[p * hd + off] = a.cos();
                    cos[p * hd + half + off] = a.cos();
                    sin[p * hd + off] = a.sin();
                    sin[p * hd + half + off] = a.sin();
                }
            }
        }
    }
    Ok((
        Tensor::from_vec_f32(cos, (n, hd))?.to_device(dev)?,
        Tensor::from_vec_f32(sin, (n, hd))?.to_device(dev)?,
    ))
}

struct Block {
    ln1_w: Tensor,
    ln2_w: Tensor,
    q_w: Tensor,
    k_w: Tensor,
    v_w: Tensor,
    o_w: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
    heads: usize,
    hd: usize,
    eps: f32,
}

impl Block {
    /// x `[seq, dim]`, full (non-causal) attention over all patches. cos/sin `[seq, hd]`.
    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (heads, hd) = (self.heads, self.hd);
        let seq = x.dim(0)?;
        let h = rmsnorm(x, &self.ln1_w, self.eps)?;
        let q = lin(&h, &self.q_w, None)?.reshape((seq, heads, hd))?;
        let k = lin(&h, &self.k_w, None)?.reshape((seq, heads, hd))?;
        let v = lin(&h, &self.v_w, None)?.reshape((seq, heads, hd))?;
        // rope: cos/sin [seq,hd] -> [seq,1,hd]
        let cos3 = cos.reshape((seq, 1, hd))?;
        let sin3 = sin.reshape((seq, 1, hd))?;
        let q = q
            .broadcast_mul(&cos3)?
            .add(&rotate_half(&q)?.broadcast_mul(&sin3)?)?;
        let k = k
            .broadcast_mul(&cos3)?
            .add(&rotate_half(&k)?.broadcast_mul(&sin3)?)?;
        // [seq,H,hd] -> [H,seq,hd]
        let q = q.transpose(0, 1)?.contiguous()?;
        let k = k.transpose(0, 1)?.contiguous()?;
        let v = v.transpose(0, 1)?.contiguous()?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        // Query-tiled attention (never materializes [H,seq,seq]) - for Pixtral at native 1024px the
        // grid is up to 64x64=4096 patches, so the full scores tensor would be GBs. Non-causal.
        let o =
            crate::inference::model::sdpa::sdpa_tiled(&q, &k, &v, None, false, scale, 1.0, 512)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((seq, heads * hd))?;
        let attn = lin(&o, &self.o_w, None)?;
        let x = x.add(&attn)?;
        // SwiGLU FFN: down(silu(gate(x)) . up(x))
        let h = rmsnorm(&x, &self.ln2_w, self.eps)?;
        let g = lin(&h, &self.gate_w, None)?.silu()?;
        let u = lin(&h, &self.up_w, None)?;
        let ff = lin(&g.mul(&u)?, &self.down_w, None)?;
        x.add(&ff)
    }
}

/// The map from the tower's patch rows to the language model's embedding space.
///
/// An optional norm and an optional merge of squares of patches come first.
/// 2 linear maps around a GELU follow.
struct Projector {
    /// The RMS norm of each patch row before the merge, and its epsilon.
    norm: Option<(Tensor, f32)>,
    /// `[width, width * merge * merge]`: the map of one square of patches to one row.
    merger: Option<Tensor>,
    w1: Tensor,
    b1: Option<Tensor>,
    w2: Tensor,
    b2: Option<Tensor>,
}

pub struct PixtralVision {
    patch: Conv2d,
    pre_ln_w: Tensor,
    blocks: Vec<Block>,
    projector: Projector,
    img_break: Tensor, // [proj] - inserted between image rows in the decoder stream
    geo: MmprojVision,
    /// Patches on a side of the square one embedding row covers.
    merge: usize,
    /// The base of the 2D rotation.
    theta: f32,
    dev: Device,
}

/// The rows of a `gh x gw` patch grid `[gh * gw, d]` gathered by squares of `m x m` patches,
/// `[gh / m * gw / m, d * m * m]`, merged rows in row-major order.
///
/// Lane `c * m * m + ki * m + kj` of merged row `(i, j)` holds lane `c` of patch
/// `(i * m + ki, j * m + kj)`.
fn gather_squares(x: &Tensor, gh: usize, gw: usize, m: usize) -> Result<Tensor> {
    let d = x.dim(1)?;
    let (mh, mw) = (gh / m, gw / m);
    // MEMORY: bounded by 1 image: the patch rows of the grid, once.
    let v = x
        .to_device(&Device::Cpu)?
        .to_dtype(crate::tensor::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let wide = d * m * m;
    let mut out = vec![0f32; mh * mw * wide];
    for i in 0..mh {
        for j in 0..mw {
            let row = (i * mw + j) * wide;
            for ki in 0..m {
                for kj in 0..m {
                    let src = ((i * m + ki) * gw + (j * m + kj)) * d;
                    for c in 0..d {
                        out[row + c * m * m + ki * m + kj] = v[src + c];
                    }
                }
            }
        }
    }
    Tensor::from_vec_f32(out, (mh * mw, wide))?.to_device(&x.device())
}

/// The tensors of a native checkpoint that belong to the tower.
const CHECKPOINT_TOWER: [&str; 4] = [
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
];

/// The table whose row at the break token is the [IMG_BREAK] embedding.
const TOKEN_TABLE: &str = "tok_embeddings.weight";

/// The `params.json` of a native checkpoint that declares a `vision_encoder`.
fn declared_tower(dir: &std::path::Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(dir.join("params.json")).ok()?;
    let params: serde_json::Value = serde_json::from_str(&text).ok()?;
    params.get("vision_encoder").filter(|v| v.is_object())?;
    Some(params)
}

/// Whether `dir` is a native checkpoint whose `params.json` declares a vision encoder.
pub fn checkpoint_has_tower(dir: &std::path::Path) -> bool {
    dir.is_dir()
        && declared_tower(dir).is_some()
        && crate::inference::load::awq_loader::checkpoint_shards(dir)
            .is_ok_and(|(native, _)| native)
}

/// Bytes the tower of the checkpoint at `dir` holds once loaded: every tensor is F32 then.
pub fn resident_bytes(dir: &std::path::Path) -> u64 {
    let Ok((_, shards)) = crate::inference::load::awq_loader::checkpoint_shards(dir) else {
        return 0;
    };
    let Ok(st) = (unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(&shards) }) else {
        return 0;
    };
    let width = st.shape_of(TOKEN_TABLE).and_then(|d| d.last().copied());
    st.names()
        .iter()
        .filter(|n| CHECKPOINT_TOWER.iter().any(|p| n.starts_with(p)))
        .filter_map(|n| st.shape_of(n))
        .map(|d| d.iter().product::<usize>())
        .chain(width)
        .map(|n| n as u64 * std::mem::size_of::<f32>() as u64)
        .sum()
}

/// Row `row` of the 2-D tensor `name` as F32, read from the mapping alone.
fn table_row(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    name: &str,
    row: usize,
) -> Result<Vec<f32>> {
    use crate::tensor::DType as CDType;
    let (bytes, dims, dtype) = st.stored_bytes(name)?;
    let (rows, width) = match dims.as_slice() {
        [r, w] => (*r, *w),
        _ => return Err(err(format!("{name}: {dims:?} is not a table"))),
    };
    if row >= rows {
        return Err(err(format!("{name}: no row {row} in {rows}")));
    }
    let size = dtype.size_in_bytes();
    let at = &bytes[row * width * size..(row + 1) * width * size];
    match dtype {
        CDType::BF16 => Ok(at
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        CDType::F16 => Ok(at
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        CDType::F32 => Ok(at
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => Err(err(format!("{name}: a table stored as {other:?}"))),
    }
}

impl PixtralVision {
    pub fn load_mmproj(path: &str, dev: &Device) -> Result<Self> {
        use crate::tensor::quantized::gguf_file;
        use crate::tensor::DType as CDType;
        use crate::tensor::Device as CDevice;
        let content = gguf_file::open_mapped(std::path::Path::new(path))
            .map_err(|e| err(format!("gguf {path}: {e}")))?;
        let geo = MmprojVision::read(&content)?;
        let (dim, hd) = (geo.width, geo.head_dim());
        let dqd = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            // MEMORY: bounded by 1 weight: the tower reads 1 tensor at a time.
            let t = content
                .tensor(name, &CDevice::Cpu)
                .and_then(|t| t.dequantize(&CDevice::Cpu))
                .and_then(|t| t.to_dtype(CDType::F32))
                .map_err(|e| err(format!("dq {name}: {e}")))?;
            let dims = t.dims().to_vec();
            // MEMORY: bounded by 1 weight, as above.
            let v = t
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| err(format!("vec {name}: {e}")))?;
            Ok((v, dims))
        };
        let t2 = |v: Vec<f32>, r: usize, c: usize| -> Result<Tensor> {
            Tensor::from_vec_f32(v, (r, c)).and_then(|t| t.to_device(dev))
        };
        let t1 = |v: Vec<f32>| -> Result<Tensor> {
            let n = v.len();
            Tensor::from_vec_f32(v, (n,)).and_then(|t| t.to_device(dev))
        };

        // patch conv: native reader gives [out,in,kh,kw] = [dim,3,patch,patch].
        let (pw, pd) = dqd("v.patch_embd.weight")?;
        let patchw = Tensor::from_vec_f32(pw, (pd[0], pd[1], pd[2], pd[3]))?.to_device(dev)?;
        let patch = Conv2d::new(
            patchw,
            None,
            Conv2dConfig {
                padding: 0,
                stride: geo.patch,
                ..Default::default()
            },
        );

        let (pre, _) = dqd("v.pre_ln.weight")?;

        let mut blocks = Vec::with_capacity(geo.blocks);
        for i in 0..geo.blocks {
            let p = format!("v.blk.{i}");
            let (qw, _) = dqd(&format!("{p}.attn_q.weight"))?;
            let (kw, _) = dqd(&format!("{p}.attn_k.weight"))?;
            // GGUF Q/K are interleaved-rope permuted -> un-permute to NeoX for our rotate_half rope.
            let qw = deinterleave_qk(qw, dim, dim, hd);
            let kw = deinterleave_qk(kw, dim, dim, hd);
            let (vw, _) = dqd(&format!("{p}.attn_v.weight"))?;
            let (ow, _) = dqd(&format!("{p}.attn_out.weight"))?;
            let (l1, _) = dqd(&format!("{p}.ln1.weight"))?;
            let (l2, _) = dqd(&format!("{p}.ln2.weight"))?;
            let (gw, gd) = dqd(&format!("{p}.ffn_gate.weight"))?; // [ffn,dim]
            let (uw, ud) = dqd(&format!("{p}.ffn_up.weight"))?; // [ffn,dim]
            let (dw, dd) = dqd(&format!("{p}.ffn_down.weight"))?; // [dim,ffn]
            blocks.push(Block {
                ln1_w: t1(l1)?,
                ln2_w: t1(l2)?,
                q_w: t2(qw, dim, dim)?,
                k_w: t2(kw, dim, dim)?,
                v_w: t2(vw, dim, dim)?,
                o_w: t2(ow, dim, dim)?,
                gate_w: t2(gw, gd[0], gd[1])?,
                up_w: t2(uw, ud[0], ud[1])?,
                down_w: t2(dw, dd[0], dd[1])?,
                heads: geo.heads,
                hd,
                eps: geo.eps,
            });
        }
        let (m1, m1d) = dqd("mm.1.weight")?; // [proj,dim]
        let (m1b, _) = dqd("mm.1.bias")?;
        let (m2, m2d) = dqd("mm.2.weight")?; // [proj,proj]
        let (m2b, _) = dqd("mm.2.bias")?;
        let (ib, _) = dqd("v.token_embd.img_break")?;
        Ok(Self {
            patch,
            pre_ln_w: t1(pre)?,
            blocks,
            projector: Projector {
                norm: None,
                merger: None,
                w1: t2(m1, m1d[0], m1d[1])?,
                b1: Some(t1(m1b)?),
                w2: t2(m2, m2d[0], m2d[1])?,
                b2: Some(t1(m2b)?),
            },
            img_break: t1(ib)?,
            geo,
            merge: 1,
            theta: THETA,
            dev: dev.clone(),
        })
    }

    /// The tower of the native checkpoint at `dir`, on `dev`.
    ///
    /// `params.json` gives the shapes, the merge, the rotary base, the norm epsilon and the
    /// break token.
    /// `processor_config.json` gives the image statistics and the longest edge.
    /// The tensors present decide the pre-merge norm, the merge and the projector biases.
    pub fn from_checkpoint(dir: &std::path::Path, dev: &Device) -> Result<Self> {
        use crate::tensor::DType as CDType;
        let params = declared_tower(dir).ok_or_else(|| {
            err(format!(
                "{}: params.json declares no vision encoder",
                dir.display()
            ))
        })?;
        let ve = &params["vision_encoder"];
        let n = |key: &str| -> Result<usize> {
            ve.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| err(format!("vision_encoder.{key}: missing")))
        };
        let processor: serde_json::Value =
            std::fs::read_to_string(dir.join("processor_config.json"))
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .ok_or_else(|| err(format!("{}: no processor_config.json", dir.display())))?;
        let image = processor.get("image_processor").unwrap_or(&processor);
        let rgb = |key: &str| -> Result<[f32; 3]> {
            let v: Vec<f32> = image
                .get(key)
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_f64())
                        .map(|x| x as f32)
                        .collect()
                })
                .unwrap_or_default();
            v.try_into()
                .map_err(|v: Vec<f32>| err(format!("{key}: {} channels", v.len())))
        };
        let longest_edge = match image
            .get("size")
            .and_then(|s| s.get("longest_edge"))
            .and_then(|v| v.as_u64())
        {
            Some(edge) => edge as usize,
            None => n("max_image_size").or_else(|_| n("image_size"))?,
        };

        let (native, shards) = crate::inference::load::awq_loader::checkpoint_shards(dir)
            .map_err(|e| err(e.to_string()))?;
        if !native {
            return Err(err(format!("{}: not a native checkpoint", dir.display())));
        }
        let st = unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(&shards)? };
        let read = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            // MEMORY: bounded by 1 weight: the tower reads 1 tensor at a time.
            let t = st
                .load(name, &Device::Cpu)
                .and_then(|t| t.to_dtype(CDType::F32))
                .map_err(|e| err(format!("{name}: {e}")))?;
            let dims = t.dims().to_vec();
            let v = t.flatten_all()?.to_vec1::<f32>()?;
            Ok((v, dims))
        };
        let matrix = |name: &str| -> Result<Tensor> {
            let (v, d) = read(name)?;
            match d.as_slice() {
                [r, c] => Tensor::from_vec_f32(v, (*r, *c))?.to_device(dev),
                _ => Err(err(format!("{name}: {d:?} is not a matrix"))),
            }
        };
        let vector = |name: &str| -> Result<Tensor> {
            let (v, _) = read(name)?;
            let len = v.len();
            Tensor::from_vec_f32(v, (len,))?.to_device(dev)
        };
        let optional = |name: &str| -> Result<Option<Tensor>> {
            match st.shape_of(name) {
                Some(_) => vector(name).map(Some),
                None => Ok(None),
            }
        };

        let (width, heads, depth) = (
            n("hidden_size")?,
            n("num_attention_heads")?,
            n("num_hidden_layers")?,
        );
        let eps = params
            .get("norm_eps")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .ok_or_else(|| err("norm_eps: missing".into()))?;
        let theta = ve
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .ok_or_else(|| err("vision_encoder.rope_theta: missing".into()))?;
        let w_out = st
            .shape_of("vision_language_adapter.w_out.weight")
            .ok_or_else(|| err("vision_language_adapter.w_out.weight: missing".into()))?;
        let geo = MmprojVision {
            width,
            heads,
            blocks: depth,
            feed_forward: n("intermediate_size")?,
            patch: n("patch_size")?,
            image_size: longest_edge,
            projection: w_out[0],
            eps,
            mean: rgb("image_mean")?,
            std: rgb("image_std")?,
        };
        let hd = geo.head_dim();

        let (pw, pd) = read("vision_encoder.patch_conv.weight")?;
        let patch = match pd.as_slice() {
            [o, i, kh, kw] => Conv2d::new(
                Tensor::from_vec_f32(pw, (*o, *i, *kh, *kw))?.to_device(dev)?,
                None,
                Conv2dConfig {
                    padding: 0,
                    stride: geo.patch,
                    ..Default::default()
                },
            ),
            _ => return Err(err(format!("vision_encoder.patch_conv.weight: {pd:?}"))),
        };

        // The native layout stores the Q and K rows of each head in interleaved rotation
        // pairs, as the `mmproj` does.
        // They are put back in split halves for `rotate_half`.
        let qk = |name: &str| -> Result<Tensor> {
            let (w, _) = read(name)?;
            Tensor::from_vec_f32(deinterleave_qk(w, width, width, hd), (width, width))?
                .to_device(dev)
        };
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("vision_encoder.transformer.layers.{i}");
            blocks.push(Block {
                ln1_w: vector(&format!("{p}.attention_norm.weight"))?,
                ln2_w: vector(&format!("{p}.ffn_norm.weight"))?,
                q_w: qk(&format!("{p}.attention.wq.weight"))?,
                k_w: qk(&format!("{p}.attention.wk.weight"))?,
                v_w: matrix(&format!("{p}.attention.wv.weight"))?,
                o_w: matrix(&format!("{p}.attention.wo.weight"))?,
                gate_w: matrix(&format!("{p}.feed_forward.w1.weight"))?,
                up_w: matrix(&format!("{p}.feed_forward.w3.weight"))?,
                down_w: matrix(&format!("{p}.feed_forward.w2.weight"))?,
                heads,
                hd,
                eps,
            });
        }

        let merger = match st.shape_of("patch_merger.merging_layer.weight") {
            Some(_) => Some(matrix("patch_merger.merging_layer.weight")?),
            None => None,
        };
        let merge = match &merger {
            Some(m) => {
                let side = n("spatial_merge_size")?;
                if m.dims() != [width, width * side * side] {
                    return Err(err(format!(
                        "patch_merger.merging_layer.weight: {:?} for a merge of {side}",
                        m.dims()
                    )));
                }
                side
            }
            None => 1,
        };
        let norm = optional("pre_mm_projector_norm.weight")?.map(|w| (w, eps));
        let img_break = table_row(&st, TOKEN_TABLE, n("image_break_token_id")?)?;
        let len = img_break.len();
        Ok(Self {
            patch,
            pre_ln_w: vector("vision_encoder.ln_pre.weight")?,
            blocks,
            projector: Projector {
                norm,
                merger,
                w1: matrix("vision_language_adapter.w_in.weight")?,
                b1: optional("vision_language_adapter.w_in.bias")?,
                w2: matrix("vision_language_adapter.w_out.weight")?,
                b2: optional("vision_language_adapter.w_out.bias")?,
            },
            img_break: Tensor::from_vec_f32(img_break, (len,))?.to_device(dev)?,
            geo,
            merge,
            theta,
            dev: dev.clone(),
        })
    }

    /// `img [1,3,H,W]` (H,W multiples of the patch times the merge, normalized) -> embeds
    /// `[rows, proj]`, one row a merged square of patches, and the grid of those rows
    /// `(rows down, rows across)` (for img_break row insertion by the caller).
    pub fn forward(&self, img: &Tensor) -> Result<(Tensor, (usize, usize))> {
        let (_, e, g) = self.forward_hidden(img)?;
        Ok((e, g))
    }

    /// Same as `forward` but also returns the ViT hidden state BEFORE the projector (`[gh.gw, dim]`),
    /// i.e. `(vit_out, embeds, grid)` - for A/B against the transformers `PixtralVisionModel`.
    pub fn forward_hidden(&self, img: &Tensor) -> Result<(Tensor, Tensor, (usize, usize))> {
        let img = img.to_device(&self.dev)?;
        let d = img.shape().dims();
        let (h, w) = (d[d.len() - 2], d[d.len() - 1]);
        let (gh, gw) = (h / self.geo.patch, w / self.geo.patch);
        let dim = self.geo.width;
        let x = self.patch.forward(&img)?; // [1,dim,gh,gw]
        let x = x.reshape((dim, gh * gw))?.transpose(0, 1)?.contiguous()?; // [gh.gw, dim]
        let mut x = rmsnorm(&x, &self.pre_ln_w, self.geo.eps)?;
        let (cos, sin) = rope_cos_sin(gh, gw, self.geo.head_dim(), self.theta, &self.dev)?;
        for b in self.blocks.iter() {
            x = b.forward(&x, &cos, &sin)?;
        }
        let vit_out = x.clone(); // [gh.gw, dim] pre-projector
        let (x, grid) = self.project(&x, gh, gw)?;
        Ok((vit_out, x, grid))
    }

    /// The projector over the ViT rows of a `gh x gw` patch grid: the embeds and their grid.
    fn project(&self, x: &Tensor, gh: usize, gw: usize) -> Result<(Tensor, (usize, usize))> {
        let p = &self.projector;
        let x = match &p.norm {
            Some((w, eps)) => rmsnorm(x, w, *eps)?,
            None => x.clone(),
        };
        let m = self.merge;
        let (x, grid) = match &p.merger {
            Some(w) => (
                lin(&gather_squares(&x, gh, gw, m)?, w, None)?,
                (gh / m, gw / m),
            ),
            None => (x, (gh, gw)),
        };
        let h = lin(&x, &p.w1, p.b1.as_ref())?.gelu_erf()?;
        Ok((lin(&h, &p.w2, p.b2.as_ref())?, grid))
    }

    /// The normalised pixels `[1,3,H,W]` of `img` and its patch grid, as the tower reads them.
    pub fn preprocess(&self, img: &image::RgbImage) -> Result<(Tensor, usize, usize)> {
        preprocess(img, &self.geo, self.merge, &self.dev)
    }

    /// Width of the projector's output rows.
    pub fn embedding_width(&self) -> usize {
        self.geo.projection
    }

    /// The [IMG_BREAK] embedding (`[proj]`) - inserted between image rows in the decoder stream.
    pub fn img_break(&self) -> &Tensor {
        &self.img_break
    }

    /// Engine entry: raw RGB image -> decoder-ready image embeds `[1, rows + rows down - 1, proj]`
    /// (compat, CPU) with the `[IMG_BREAK]` embedding interleaved between rows of the grid (one
    /// per grid row except the last - the caller closes the region with the `[IMG_END]` TOKEN in
    /// the text suffix). The longest edge is the model's image_size, HF-exact preprocessing.
    pub fn encode_image_with_breaks(&self, img: &image::RgbImage) -> Result<crate::tensor::Tensor> {
        let (px, _, _) = self.preprocess(img)?;
        self.encode_pixels_with_breaks(&px)
    }

    /// [`Self::encode_image_with_breaks`] over normalised pixels `[1,3,H,W]`, each side a whole
    /// number of merged squares of patches.
    pub fn encode_pixels_with_breaks(&self, px: &Tensor) -> Result<crate::tensor::Tensor> {
        let (patch_emb, (gh, gw)) = self.forward(px)?;
        let proj = patch_emb.dim(1)?;
        let pv = patch_emb.to_vec_f32(); // [gh.gw, proj]
        let bv = self.img_break.to_vec_f32(); // [proj]
        let mut seq: Vec<f32> = Vec::with_capacity((gh * gw + gh) * proj);
        for r in 0..gh {
            seq.extend_from_slice(&pv[r * gw * proj..(r + 1) * gw * proj]);
            if r + 1 < gh {
                seq.extend_from_slice(&bv);
            }
        }
        let n_tok = gh * gw + (gh - 1);
        crate::tensor::Tensor::from_vec(
            seq,
            &[1usize, n_tok, proj][..],
            &crate::tensor::Device::Cpu,
        )
        .map_err(|e| err(format!("embeds: {e}")))
    }
}

#[cfg(test)]
mod tests;
