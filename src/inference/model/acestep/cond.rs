//! ACE-Step 1.5 - condition encoder ( M1). Builds the DiT cross-attn source
//! `enc_hidden [S_total, 2048]` packed as `cat(lyric, timbre[0:1], text_proj)`
//! (oracle `cond-enc.h`):
//!   - lyric_embed [S_lyric,1024] -> Linear(1024->2048)+bias -> 8x Qwen3 encoder
//!     (alternating SWA-128/full) -> norm -> [S_lyric,2048]
//!   - text_hidden [S_text,1024] -> text_projector Linear(1024->2048) no bias -> [S_text,2048]
//!   - timbre_feats [S_ref,64] -> Linear(64->2048)+bias -> (XL: CLS) -> 4x encoder ->
//!     norm -> frame[0] -> [1,2048]
//! Weights live in the DiT GGUF (`encoder.*`). Reuses the Qwen3 pre-norm encoder
//! layer (`DetokLayer`) validated by the FSQ de-tokenizer; only the alternating
//! sliding-window mask (even layers SWA-128, odd full) differs from the detok's
//! full-attention layers.

use crate::inference::model::acestep::fsq::{
    detok_lin, detok_load_t, load_component, load_stack, rope_tables, DetokLayer, DetokLinear,
    StackGeometry,
};
use crate::tensor::{Device, Tensor};

/// The ACE-Step condition encoder (lyric + timbre encoders + text projector).
pub struct CondModel {
    pub lyric_embed: DetokLinear, // Linear(1024->2048)+bias
    pub lyric_layers: Vec<DetokLayer>,
    pub lyric_norm: Tensor,
    pub timbre_embed: DetokLinear, // Linear(64->2048)+bias
    pub timbre_layers: Vec<DetokLayer>,
    pub timbre_norm: Tensor,
    pub timbre_cls: Option<Tensor>, // [H] learned CLS (XL only)
    pub text_proj: DetokLinear,     // Linear(1024->2048) no bias
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub device: Device,
}

impl CondModel {
    /// Load the condition encoder from acestep-v15-turbo-Q8_0.gguf (`encoder.*`).
    /// The width, heads and layer counts are those of the checkpoint's tensors.
    /// The projections are held in half precision when `narrows` is set, in F32 otherwise.
    pub fn from_gguf(path: &str, narrows: bool) -> crate::tensor::Result<Self> {
        use crate::tensor::quantized::gguf_file;
        let mut f = std::fs::File::open(path)?;
        let c = gguf_file::read_mapped_file(&f)?;
        load_component(
            "ACE-Step condition encoder",
            &c,
            &["encoder."],
            narrows,
            |device| {
                let lyric = StackGeometry::read(&c, "encoder.lyric_encoder")?;
                let timbre = StackGeometry::read(&c, "encoder.timbre_encoder")?;
                let lyric_layers = load_stack(
                    &c,
                    &mut f,
                    "encoder.lyric_encoder",
                    lyric.layers,
                    device,
                    narrows,
                )?;
                let timbre_layers = load_stack(
                    &c,
                    &mut f,
                    "encoder.timbre_encoder",
                    timbre.layers,
                    device,
                    narrows,
                )?;
                // The CLS token is used only when the checkpoint declares an encoder hidden
                // size: the special_token tensor is present on every model and unused on the
                // smaller ones.
                let use_cls = c
                    .metadata
                    .get("acestep.encoder_hidden_size")
                    .and_then(|v| v.to_u32().ok())
                    .unwrap_or(0)
                    > 0;
                let timbre_cls = if use_cls {
                    detok_load_t(&c, &mut f, "encoder.timbre_encoder.special_token", device).ok()
                } else {
                    None
                };
                Ok(CondModel {
                    lyric_embed: detok_lin(
                        &c,
                        &mut f,
                        "encoder.lyric_encoder.embed_tokens",
                        true,
                        device,
                        narrows,
                    )?,
                    lyric_layers,
                    lyric_norm: detok_load_t(
                        &c,
                        &mut f,
                        "encoder.lyric_encoder.norm.weight",
                        device,
                    )?,
                    timbre_embed: detok_lin(
                        &c,
                        &mut f,
                        "encoder.timbre_encoder.embed_tokens",
                        true,
                        device,
                        narrows,
                    )?,
                    timbre_layers,
                    timbre_norm: detok_load_t(
                        &c,
                        &mut f,
                        "encoder.timbre_encoder.norm.weight",
                        device,
                    )?,
                    timbre_cls,
                    text_proj: detok_lin(
                        &c,
                        &mut f,
                        "encoder.text_projector",
                        false,
                        device,
                        narrows,
                    )?,
                    hidden: lyric.hidden,
                    n_head: lyric.n_head,
                    n_kv: lyric.n_kv,
                    head_dim: lyric.head_dim,
                    rope_theta: 1e6,
                    sliding_window: 128,
                    device: device.clone(),
                })
            },
        )
    }

    fn rms_eps(&self) -> f32 {
        1e-6
    }

    /// proj -> heads -> qk-norm -> NEOX RoPE -> `[1,heads,S,D]` on-device (validated layout).
    fn qk_roped(
        &self,
        lin: &DetokLinear,
        qknorm: &Tensor,
        x: &Tensor,
        n_heads: usize,
        s: usize,
    ) -> crate::tensor::Result<Tensor> {
        let d = self.head_dim;
        let proj = lin.forward(x)?;
        let q = proj
            .reshape((s, n_heads, d))?
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?;
        let q = q.rms_norm(qknorm, self.rms_eps())?;
        let (cosv, sinv) = rope_tables(s, d, self.rope_theta);
        let cos = Tensor::from_vec_f32(cosv, (s, d / 2))?.to_device(&self.device)?;
        let sin = Tensor::from_vec_f32(sinv, (s, d / 2))?.to_device(&self.device)?;
        q.rope(&cos, &sin) // [1,heads,S,D]
    }

    /// Bidirectional GQA self-attention with a sliding-window mask (`win`; pass
    /// `usize::MAX` for full). `x [S,H]` -> `[S,H]` post o_proj.
    fn self_attn(
        &self,
        l: &DetokLayer,
        x: &Tensor,
        s: usize,
        win: usize,
    ) -> crate::tensor::Result<Tensor> {
        use crate::inference::model::sdpa::{repeat_kv, sdpa};
        let (nh, nkv, d) = (self.n_head, self.n_kv, self.head_dim);
        let q = self.qk_roped(&l.q, &l.q_norm, x, nh, s)?; // [1,nh,s,d]
        let k = self.qk_roped(&l.k, &l.k_norm, x, nkv, s)?; // [1,nkv,s,d]
        let v =
            l.v.forward(x)?
                .reshape((s, nkv, d))?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?; // [1,nkv,s,d]
        let nrep = nh / nkv;
        let (k, v) = (repeat_kv(k, nrep)?, repeat_kv(v, nrep)?); // [1,nh,s,d]
        let scale = 1.0f32 / (d as f32).sqrt();
        // Bidirectional sliding-window mask (|i-j|>win = -inf); None for full attention.
        let mask = if win < usize::MAX {
            let mut m = vec![0f32; s * s];
            for i in 0..s {
                for j in 0..s {
                    if (i as i64 - j as i64).unsigned_abs() as usize > win {
                        m[i * s + j] = f32::NEG_INFINITY;
                    }
                }
            }
            Some(Tensor::from_vec_f32(m, (s, s))?.to_device(&self.device)?)
        } else {
            None
        };
        let attn = sdpa(&q, &k, &v, mask.as_ref(), false, scale, 1.0)?; // [1,nh,s,d]
        let ao = attn.transpose(1, 2)?.contiguous()?.reshape((s, nh * d))?;
        l.o.forward(&ao) // [s,h]
    }

    /// One Qwen3 pre-norm encoder layer (plain residual, no AdaLN), window `win`.
    fn enc_layer(
        &self,
        l: &DetokLayer,
        x: &Tensor,
        s: usize,
        win: usize,
    ) -> crate::tensor::Result<Tensor> {
        let eps = self.rms_eps();
        let norm = x.rms_norm(&l.input_ln, eps)?;
        let x = x.add(&self.self_attn(l, &norm, s, win)?)?;
        let norm2 = x.rms_norm(&l.post_ln, eps)?;
        let gate = l.gate.forward(&norm2)?;
        let up = l.up.forward(&norm2)?;
        let ff = gate.silu()?.mul(&up)?;
        x.add(&l.down.forward(&ff)?)
    }

    /// The attention window of layer `i` of a stack: the sliding window on even layers, the
    /// whole sequence on odd ones.
    fn layer_window(&self, i: usize) -> usize {
        if i.is_multiple_of(2) {
            self.sliding_window
        } else {
            usize::MAX
        }
    }

    /// Run an embed-linear + N-layer encoder stack (alternating SWA-128/full on
    /// even/odd layers) + final norm. `embedded [S,H]` (on device) -> `[S,H]`.
    fn encode_stack(
        &self,
        embedded: Tensor,
        layers: &[DetokLayer],
        norm: &Tensor,
        s: usize,
    ) -> crate::tensor::Result<Vec<f32>> {
        let mut hid = embedded;
        for (i, l) in layers.iter().enumerate() {
            hid = self.enc_layer(l, &hid, s, self.layer_window(i))?;
        }
        // MEMORY: bounded by the request's tokens: 1 row of `H` a token of the caption or the
        // lyrics.
        hid.rms_norm(norm, self.rms_eps())?
            .flatten_all()?
            .to_vec1_f32()
    }

    /// Lyric path: `lyric_embed [S,E]` -> embed Linear(+bias) -> encoder stack -> norm -> `[S,H]`.
    pub fn lyric_forward(&self, lyric_embed: &[f32], s: usize) -> crate::tensor::Result<Vec<f32>> {
        let width = lyric_embed.len() / s.max(1);
        let x = Tensor::from_vec_f32(lyric_embed.to_vec(), (s, width))?.to_device(&self.device)?;
        let emb = self.lyric_embed.forward(&x)?;
        self.encode_stack(emb, &self.lyric_layers, &self.lyric_norm, s)
    }

    /// Text path: `text_hidden [S,E]` -> text_projector Linear (no bias) -> `[S,H]`.
    pub fn text_forward(&self, text_hidden: &[f32], s: usize) -> crate::tensor::Result<Vec<f32>> {
        let width = text_hidden.len() / s.max(1);
        let x = Tensor::from_vec_f32(text_hidden.to_vec(), (s, width))?.to_device(&self.device)?;
        // MEMORY: bounded by the request's tokens: 1 row of `H` a token of the caption.
        self.text_proj.forward(&x)?.flatten_all()?.to_vec1_f32()
    }

    /// Timbre path: `timbre_feats [S_ref,64]` -> embed Linear(64->2048)+bias -> 4L ->
    /// norm -> take frame[0] -> `[2048]`. (2B models: no CLS token; XL prepend the
    /// learned CLS and take its position-0 output - same "frame[0]" rule.)
    pub fn timbre_forward(
        &self,
        timbre_feats: &[f32],
        s_ref: usize,
    ) -> crate::tensor::Result<Vec<f32>> {
        let h = self.hidden;
        let x =
            Tensor::from_vec_f32(timbre_feats.to_vec(), (s_ref, 64))?.to_device(&self.device)?;
        let emb = self.timbre_embed.forward(&x)?; // [S_ref,H] on device
        let mut s = s_ref;
        let emb = if let Some(cls) = &self.timbre_cls {
            // XL: prepend the learned CLS token -> [1+S_ref, H].
            let cls_row = cls.reshape((1, h))?.to_device(&self.device)?;
            s += 1;
            // MEMORY: bounded by the reference clip's frames, 1 row of `H` each, and 1 class row.
            Tensor::cat(&[&cls_row, &emb], 0)?
        } else {
            emb
        };
        let out = self.encode_stack(emb, &self.timbre_layers, &self.timbre_norm, s)?;
        Ok(out[0..h].to_vec()) // frame[0]
    }

    /// Full condition encoder: pack `cat(lyric, timbre[0:1], text_proj)` ->
    /// `enc_hidden [S_total, 2048]` (row-major). `S_total = S_lyric + 1 + S_text`
    /// when timbre is present.
    pub fn forward(
        &self,
        text_hidden: &[f32],
        s_text: usize,
        lyric_embed: &[f32],
        s_lyric: usize,
        timbre_feats: Option<(&[f32], usize)>,
    ) -> crate::tensor::Result<(Vec<f32>, usize)> {
        let h = self.hidden;
        let lyric = self.lyric_forward(lyric_embed, s_lyric)?;
        let text = self.text_forward(text_hidden, s_text)?;
        let timbre = match timbre_feats {
            Some((tf, s_ref)) => Some(self.timbre_forward(tf, s_ref)?),
            None => None,
        };
        let s_total = s_lyric + timbre.as_ref().map_or(0, |_| 1) + s_text;
        let mut out = Vec::with_capacity(s_total * h);
        out.extend_from_slice(&lyric);
        if let Some(t) = &timbre {
            out.extend_from_slice(t);
        }
        out.extend_from_slice(&text);
        Ok((out, s_total))
    }
}

#[cfg(test)]
mod tests {
    //! The ignored cases here need real weights, a device, or a reference dump on
    //! this machine; nothing about them is automatic. Run one by name with
    //!   cargo test --release -p loken --lib NAME -- --ignored --nocapture
    use super::*;

    fn load_dump(name: &str) -> (Vec<f32>, Vec<usize>) {
        let b = std::fs::read(crate::test_reference("acestep", name)).unwrap();
        let nd = i32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let mut shape = Vec::with_capacity(nd);
        for i in 0..nd {
            shape.push(i32::from_le_bytes(b[4 + i * 4..8 + i * 4].try_into().unwrap()) as usize);
        }
        let off = 4 + nd * 4;
        let data = b[off..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        (data, shape)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }

    /// The cosine one stage of the lyric encoder keeps against the reference, both fed the
    /// reference's own input of that stage.
    ///
    /// The reference rounds the input of each Q8_0 product to Q8_0.
    /// A block of `QK8_0` values is held on a step of the block's largest magnitude over
    /// `i8::MAX`.
    /// The rounding error is at most half a step, so its rms is at most
    /// sqrt(QK8_0) / (i8::MAX . sqrt(12)) of the block's rms.
    ///
    /// A stage chains at most 2 rounded products: q, k and v then o, gate and up then down.
    /// A relative error `e` keeps a cosine of 1 - e^2 / 2.
    /// loken rounds the same inputs to F16, 2^-11 relative, which the bar covers.
    fn lyric_stage_bar() -> f32 {
        let block = crate::tensor::quant_cpu::QK8_0 as f64;
        let step = block.sqrt() / (f64::from(i8::MAX) * 12f64.sqrt());
        let e = 2.0 * step;
        (1.0 - e * e / 2.0) as f32
    }

    // enc_hidden packs [lyric, timbre(1), text].
    // Each stage of the lyric path is validated from the reference's own input of that stage.
    // The whole lyric path is reported: over 8 layers the reference's roundings grow past the
    // bar of 1 stage, since the last layer writes a few channels far above the others and the
    // final norm divides each row by them.
    // The text projector is validated against its rows.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs DiT GGUF (config.test HF hub) + the detok reference dumps"
    )]
    fn validate_cond_vs_oracle() {
        let gguf =
            crate::inference::model::acestep::fsq::acestep_gguf("acestep-v15-turbo-Q8_0.gguf");
        let m = CondModel::from_gguf(
            gguf.to_str().unwrap(),
            crate::inference::engine::llm_engine::Fidelity::default().narrows(),
        )
        .unwrap();
        let (enc, es) = load_dump("detok/enc_hidden.bin"); // [66,2048]
        let (lyric_in, ls) = load_dump("detok/lyric_embed.bin"); // [S_lyric,1024]
        let (text_in, ts) = load_dump("detok/text_hidden.bin"); // [S_text,1024]
        let h = 2048;
        let (s_lyric, s_text) = (ls[0], ts[0]);
        assert_eq!(es, vec![s_lyric + 1 + s_text, h], "pack count");

        let lyric_ref = &enc[0..s_lyric * h];
        let bar = lyric_stage_bar();
        let on_card = |v: &[f32], width: usize| {
            Tensor::from_vec_f32(v.to_vec(), (s_lyric, width))
                .unwrap()
                .to_device(&m.device)
                .unwrap()
        };
        let read = |t: Tensor| t.flatten_all().unwrap().to_vec1_f32().unwrap();
        let (mut stage_in, _) = load_dump("detok/lyric_stage_embed.bin");
        let embed = read(m.lyric_embed.forward(&on_card(&lyric_in, ls[1])).unwrap());
        let mut stages = vec![("embed".to_string(), cosine(&embed, &stage_in))];
        for (i, l) in m.lyric_layers.iter().enumerate() {
            let (stage_out, _) = load_dump(&format!("detok/lyric_stage_layer{i}.bin"));
            let x = on_card(&stage_in, h);
            let out = read(m.enc_layer(l, &x, s_lyric, m.layer_window(i)).unwrap());
            stages.push((format!("layer{i}"), cosine(&out, &stage_out)));
            stage_in = stage_out;
        }
        let normed = read(
            on_card(&stage_in, h)
                .rms_norm(&m.lyric_norm, m.rms_eps())
                .unwrap(),
        );
        stages.push(("norm".to_string(), cosine(&normed, lyric_ref)));
        for (name, c) in &stages {
            println!("lyric {name} cosine={c:.7} (bar {bar:.7})");
        }

        let lyric_out = m.lyric_forward(&lyric_in, s_lyric).unwrap();
        let c_lyric = cosine(&lyric_out, lyric_ref);
        println!("lyric whole path cosine={c_lyric:.6} (S={s_lyric})");

        let text_out = m.text_forward(&text_in, s_text).unwrap();
        let text_ref = &enc[(s_lyric + 1) * h..(s_lyric + 1 + s_text) * h];
        let c_text = cosine(&text_out, text_ref);
        println!("text_proj cosine={c_text:.6} (S={s_text})");

        for (name, c) in &stages {
            assert!(*c > bar, "lyric {name} cosine {c} under {bar}");
        }
        assert!(c_text > 0.999, "text_proj cosine {c_text} too low");
    }

    // Full cond encoder: feed dumped text_hidden + lyric_embed + timbre_feats ->
    // forward -> compare the whole packed enc_hidden [238,2048].
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs DiT GGUF (config.test HF hub) + the detok reference dumps"
    )]
    fn validate_cond_full_vs_oracle() {
        let gguf =
            crate::inference::model::acestep::fsq::acestep_gguf("acestep-v15-turbo-Q8_0.gguf");
        let m = CondModel::from_gguf(
            gguf.to_str().unwrap(),
            crate::inference::engine::llm_engine::Fidelity::default().narrows(),
        )
        .unwrap();
        let (enc, es) = load_dump("detok/enc_hidden.bin");
        let (lyric_in, ls) = load_dump("detok/lyric_embed.bin");
        let (text_in, ts) = load_dump("detok/text_hidden.bin");
        let (timbre_in, tfs) = load_dump("detok/timbre_feats.bin"); // [64] = S_ref 1
        let s_ref = tfs.iter().product::<usize>() / 64;
        let (out, s_total) = m
            .forward(&text_in, ts[0], &lyric_in, ls[0], Some((&timbre_in, s_ref)))
            .unwrap();
        assert_eq!(s_total, es[0], "S_total");
        let c = cosine(&out, &enc);
        let timbre_ref = &enc[ls[0] * 2048..(ls[0] + 1) * 2048];
        let timbre_out = m.timbre_forward(&timbre_in, s_ref).unwrap();
        let c_timbre = cosine(&timbre_out, timbre_ref);
        println!(
            "cond FULL enc_hidden cosine={c:.6} (S_total={s_total}); timbre cosine={c_timbre:.6}"
        );
        assert!(c > 0.999, "full cond cosine {c} too low");
    }
}

impl CondModel {
    /// Where this model's layers sit, by device.
    pub fn placement(&self) -> Vec<crate::inference::serve::progress::placement::Placed> {
        let layers: Vec<_> = self
            .lyric_layers
            .iter()
            .chain(&self.timbre_layers)
            .collect();
        crate::inference::model::qwen3::encoder::stack_placement(&self.device, &layers)
    }
}
