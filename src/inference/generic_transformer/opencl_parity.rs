//! A dense model placed on an OpenCL device answers as the host does: its first layer within a
//! tolerance, and its greedy text token for token. Every OpenCL GPU the loader lists is tried.
//!
//! Ignored by default: it needs the model in the store and an OpenCL device. Run with
//!   cargo test --lib --features opencl --profile gate opencl_ -- --ignored --test-threads=2

use super::native_judge::*;
use super::*;
use crate::inference::place::layer_executor::{DeviceKind, HeteroSegment};
use crate::tensor::quantized::GgmlDType;

/// The model the tests read from the store.
const TAG: &str = "qwen3:0.6b";

/// The tokens the greedy answer runs for.
const STEPS: usize = 32;

impl Fixture {
    /// Layers `[0, upto)` on OpenCL device `device`, the rest on the host.
    fn on_opencl(&self, device: usize, upto: usize) -> HeteroPlan {
        let segment = |kind, layer_start, layer_end| HeteroSegment {
            kind,
            layer_start,
            layer_end,
            free_memory_bytes: u64::MAX,
        };
        let mut segments = vec![segment(DeviceKind::OpenCL(device), 0, upto)];
        if upto < self.n_layers {
            segments.push(segment(DeviceKind::Cpu, upto, self.n_layers));
        }
        HeteroPlan {
            segments,
            tp_cards: None,
            total_layers: self.n_layers,
            host_experts_from: None,
            level: Default::default(),
        }
    }
}

/// How a product reads its activation rows, from its weights' type and the rows' length.
type Read = fn(GgmlDType, &[f32], usize) -> Vec<f32>;

/// Activation rows read as they are, for the products in plain f32.
fn exact(_: GgmlDType, x: &[f32], _: usize) -> Vec<f32> {
    x.to_vec()
}

/// Activation rows read as the OpenCL products read them.
const CARD: Read = crate::inference::kernel::opencl_stack::host_quantised;

/// Layers `layers` of the model in f32 over dequantised weights, each product reading its
/// activations through `read`.
/// `x` holds the rows the first of them reads.
/// The weights are the file's, or, with `held`, each in the format the layers of that built
/// model give it, as a device that reads the file holds it.
/// With [`exact`] and the file's weights it is the reference the OpenCL layers are held to,
/// free of the host's quantised activations.
/// With [`CARD`] and a model built for an OpenCL device it is that device's arithmetic,
/// computed on the host.
fn reference_layers(
    fx: &Fixture,
    x: &[f32],
    tokens: usize,
    layers: std::ops::Range<usize>,
    read: Read,
    held: Option<&GenericHeteroTransformer>,
) -> Vec<f32> {
    let c = self_content(&fx.mmap);
    let arch = c.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let cfg = GenericTransformerConfig::from_gguf(&c, &arch).unwrap();
    let w = |name: &str| -> Vec<f32> {
        host_vec(
            &c.tensor(&mut std::io::Cursor::new(&fx.mmap[..]), name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap(),
        )
    };
    let has = |name: &str| c.tensor_infos.contains_key(name);
    let (h, nh, nkv, hd) = (
        cfg.embedding_length,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
    );
    let eps = cfg.rms_norm_eps as f32;
    let rms = |v: &[f32], g: &[f32]| -> Vec<f32> {
        let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + eps).sqrt();
        v.iter().zip(g).map(|(a, b)| a * r * b).collect()
    };
    let mm = |x: &[f32], name: &str, rows: usize, bias: Option<&[f32]>| -> Vec<f32> {
        let cols = x.len() / tokens;
        let (wt, dtype) = match held {
            Some(m) => {
                let stored = c
                    .tensor(&mut std::io::Cursor::new(&fx.mmap[..]), name, &Device::Cpu)
                    .unwrap();
                let q = super::loader::in_layer_format(&m.layers, name, stored).unwrap();
                (host_vec(&q.dequantize(&Device::Cpu).unwrap()), q.dtype())
            }
            None => (w(name), c.tensor_infos[name].ggml_dtype),
        };
        let x = read(dtype, x, cols);
        (0..tokens * rows)
            .into_par_iter()
            .map(|i| {
                let (t, r) = (i / rows, i % rows);
                (0..cols)
                    .map(|k| wt[r * cols + k] as f64 * x[t * cols + k] as f64)
                    .sum::<f64>() as f32
                    + bias.map_or(0.0, |b| b[r])
            })
            .collect()
    };
    // The file's frequency factors divide each pair's frequency.
    let factors = has("rope_freqs.weight").then(|| w("rope_freqs.weight"));
    let rope = |v: &mut [f32], pos: usize| {
        let half = hd / 2;
        for i in 0..half {
            let factor = factors.as_ref().map_or(1.0, |f| f[i]);
            let theta =
                pos as f32 * cfg.rope_freq_base.powf(-((2 * i) as f32) / hd as f32) / factor;
            let (sn, cs) = theta.sin_cos();
            let (a, b) = if cfg.flags.use_rope_i {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + half)
            };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * cs - x1 * sn;
            v[b] = x0 * sn + x1 * cs;
        }
    };
    let mut x = x.to_vec();
    for li in layers {
        let p = format!("blk.{li}");
        let bias = |n: &str| has(&format!("{p}.{n}")).then(|| w(&format!("{p}.{n}")));
        let an = w(&format!("{p}.attn_norm.weight"));
        let xn: Vec<f32> = x.chunks(h).flat_map(|r| rms(r, &an)).collect();
        let mut q = mm(
            &xn,
            &format!("{p}.attn_q.weight"),
            nh * hd,
            bias("attn_q.bias").as_deref(),
        );
        let mut k = mm(
            &xn,
            &format!("{p}.attn_k.weight"),
            nkv * hd,
            bias("attn_k.bias").as_deref(),
        );
        let v = mm(
            &xn,
            &format!("{p}.attn_v.weight"),
            nkv * hd,
            bias("attn_v.bias").as_deref(),
        );
        for (buf, norm) in [
            (&mut q, "attn_q_norm.weight"),
            (&mut k, "attn_k_norm.weight"),
        ] {
            let g = bias(norm);
            let heads = buf.len() / tokens / hd;
            for t in 0..tokens {
                for hh in 0..heads {
                    let row = &mut buf[(t * heads + hh) * hd..(t * heads + hh + 1) * hd];
                    if let Some(g) = &g {
                        let n = rms(row, g);
                        row.copy_from_slice(&n);
                    }
                    rope(row, t);
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0f32; tokens * nh * hd];
        for t in 0..tokens {
            for hh in 0..nh {
                let g = hh / (nh / nkv);
                let qr = &q[(t * nh + hh) * hd..][..hd];
                let s: Vec<f32> = (0..=t)
                    .map(|j| {
                        qr.iter()
                            .zip(&k[(j * nkv + g) * hd..][..hd])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                let sum: f32 = e.iter().sum();
                for d in 0..hd {
                    attn[(t * nh + hh) * hd + d] = (0..=t)
                        .map(|j| e[j] * v[(j * nkv + g) * hd + d])
                        .sum::<f32>()
                        / sum;
                }
            }
        }
        let o = mm(&attn, &format!("{p}.attn_output.weight"), h, None);
        let x1: Vec<f32> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
        let fnw = w(&format!("{p}.ffn_norm.weight"));
        let xn2: Vec<f32> = x1.chunks(h).flat_map(|r| rms(r, &fnw)).collect();
        let gate = mm(&xn2, &format!("{p}.ffn_gate.weight"), cfg.ffn_dim, None);
        let up = mm(&xn2, &format!("{p}.ffn_up.weight"), cfg.ffn_dim, None);
        let act: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let down = mm(&act, &format!("{p}.ffn_down.weight"), h, None);
        x = x1.iter().zip(&down).map(|(a, b)| a + b).collect();
    }
    x
}

/// The logits of the last row after all layers, in plain f32.
fn reference_logits(fx: &Fixture, tokens: &[u32]) -> Vec<f32> {
    reference_rows(fx, tokens, tokens.len() - 1, exact, None).remove(0)
}

/// The logits of rows `[from, tokens.len())` after all layers, each product reading its
/// activations through `read` and its weights as [`reference_layers`] does.
fn reference_rows(
    fx: &Fixture,
    tokens: &[u32],
    from: usize,
    read: Read,
    held: Option<&GenericHeteroTransformer>,
) -> Vec<Vec<f32>> {
    let c = self_content(&fx.mmap);
    let cfg = GenericTransformerConfig::from_gguf(
        &c,
        &c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone(),
    )
    .unwrap();
    let w = |name: &str| -> Vec<f32> {
        host_vec(
            &c.tensor(&mut std::io::Cursor::new(&fx.mmap[..]), name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap(),
        )
    };
    let h = cfg.embedding_length;
    let embed = w("token_embd.weight");
    let x: Vec<f32> = tokens
        .iter()
        .flat_map(|&t| embed[t as usize * h..(t as usize + 1) * h].to_vec())
        .collect();
    drop(embed);
    let out = reference_layers(fx, &x, tokens.len(), 0..fx.n_layers, read, held);
    let g = w("output_norm.weight");
    let head_name = if c.tensor_infos.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let head = w(head_name);
    out[from * h..]
        .chunks(h)
        .map(|last| {
            let r = 1.0
                / (last.iter().map(|a| a * a).sum::<f32>() / h as f32 + cfg.rms_norm_eps as f32)
                    .sqrt();
            let normed: Vec<f32> = last.iter().zip(&g).map(|(a, b)| a * r * b).collect();
            let normed = read(c.tensor_infos[head_name].ggml_dtype, &normed, h);
            head.par_chunks(h)
                .map(|row| {
                    row.iter()
                        .zip(&normed)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>() as f32
                })
                .collect()
        })
        .collect()
}

/// The picks of the OpenCL arithmetic computed on the host at the rows of `host`, fed the
/// host's tokens, with the weights of the model placed whole on OpenCL device `device`.
fn card_picks(fx: &Fixture, device: usize, prompt: &[u32], host: &[Vec<f32>]) -> Vec<usize> {
    let m = fx.build(&fx.on_opencl(device, fx.n_layers));
    let mut tokens = prompt.to_vec();
    tokens.extend(host[..host.len() - 1].iter().map(|row| top2(row).0 as u32));
    reference_rows(fx, &tokens, prompt.len() - 1, CARD, Some(&m))
        .iter()
        .map(|row| top2(row).0)
        .collect()
}

fn reference_layer0(
    fx: &Fixture,
    x: &[f32],
    tokens: usize,
    read: Read,
    held: Option<&GenericHeteroTransformer>,
) -> Vec<f32> {
    reference_layers(fx, x, tokens, 0..1, read, held)
}

fn prompt() -> Vec<u32> {
    (0..24u32).map(|i| 1000 + (i * 37) % 20000).collect()
}

/// The greedy continuation of the prompt, and the decode rate in tokens per second.
fn greedy(m: &mut GenericHeteroTransformer, prompt: &[u32]) -> (Vec<u32>, f64) {
    let mut tokens = vec![argmax(&m.forward(&ids(prompt), 0).unwrap())];
    let start = std::time::Instant::now();
    for i in 0..STEPS - 1 {
        let next = m.forward(&ids(&tokens[i..=i]), prompt.len() + i).unwrap();
        tokens.push(argmax(&next));
    }
    let rate = (STEPS - 1) as f64 / start.elapsed().as_secs_f64();
    (tokens, rate)
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_first_layer_matches_the_host() {
    let fx = Fixture::open_tag(TAG);
    let prompt = prompt();
    let mut host = fx.build(&fx.host());
    let (h, _) = host.embed_stage(&ids(&prompt), 0).unwrap();
    let (want, _) = host
        .run_layers_in(h.clone(), None, 0, prompt.len(), 0, 1)
        .unwrap();
    let host_rows = host_vec(&want);
    let embed = host_vec(&h);
    let reference = reference_layer0(&fx, &embed, prompt.len(), exact, None);
    // The layer's own contribution, against which an error is measured: the residual it adds
    // to is exact everywhere.
    let delta: f32 = reference
        .iter()
        .zip(&embed)
        .fold(0f32, |m, (w, e)| m.max((w - e).abs()));
    let max_err = |rows: &[f32]| -> f32 {
        rows.iter()
            .zip(&reference)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs()))
    };
    println!(
        "{TAG} layer 0 on the host: max error {:.3e} of a change {delta:.3e}",
        max_err(&host_rows)
    );
    let mut beyond = Vec::new();
    for d in devices() {
        let mut m = fx.build(&fx.on_opencl(d.0, 1));
        let (got, _) = m
            .run_layers_in(h.clone(), None, 0, prompt.len(), 0, 1)
            .unwrap();
        let got = host_vec(&got);
        // The device's arithmetic computed on the host: the error its own products give.
        let card = reference_layer0(&fx, &embed, prompt.len(), CARD, Some(&m));
        let card_err = max_err(&card);
        println!(
            "{TAG} layer 0 in the arithmetic of {} on the host: max error {card_err:.3e}",
            d.1
        );
        // The bound is the larger of 2 errors.
        // The first is the native runtime's error, where the build has a native card.
        // The second is the error of the device's arithmetic computed on the host in f64.
        // A device that computes its own arithmetic exactly reaches the second.
        let bound = fx
            .first_layer_bound(TAG, &h, prompt.len(), card_err, max_err)
            .max(card_err);
        let err = max_err(&got);
        let off = got
            .iter()
            .zip(&card)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        println!(
            "{TAG} layer 0 on {}: max error {err:.3e} of a change {delta:.3e}, {off:.3e} from its arithmetic on the host",
            d.1
        );
        if err > bound {
            beyond.push(format!("{}: error {err}, bound {bound}", d.1));
        }
    }
    assert!(
        beyond.is_empty(),
        "layer 0 differs from the f32 reference beyond its bound on {}",
        beyond.join("; ")
    );
}

/// The chat prompt the text tests answer.
const TEXT: &str =
    "<|im_start|>user\nExplain in two sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n";

/// The host's greedy answer and, fed the same tokens, the OpenCL one: at every step the
/// OpenCL argmax is the host's, or the native card's leaves the host's too. The free-running
/// answers and the decode rates are printed beside.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_greedy_text_matches_the_host() {
    greedy_text_against_host(TAG);
}

/// The greedy text test on a model whose RoPE has frequency factors.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_greedy_text_matches_the_host_llama32() {
    greedy_text_against_host("llama3.2:1b");
}

fn greedy_text_against_host(tag: &str) {
    let fx = Fixture::open_tag(tag);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    let prompt = tokenizer.encode(TEXT, false).unwrap().get_ids().to_vec();
    let decode = |t: &[u32]| tokenizer.decode(t, false).unwrap_or_default();
    let (want, host_rate) = greedy(&mut fx.build(&fx.host()), &prompt);
    println!("{tag}: host {host_rate:.1} tok/s {:?}", decode(&want));
    let host = fx.host_rows(&prompt, STEPS);
    let mut picks = Vec::new();
    for d in devices() {
        let mut whole = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        // One copy serves both runs.
        // The teacher-forced run comes first, on the fresh copy, fed the host's tokens.
        picks.push((
            format!("{tag} opencl {}", d.1),
            forced_picks(&mut whole, &prompt, &host),
        ));
        let (got, rate) = greedy(&mut whole, &prompt);
        println!("{tag}: opencl {}: {rate:.1} tok/s {:?}", d.1, decode(&got));
    }
    // The native copy loads once every OpenCL copy is freed.
    let native = native_or_card(&fx, &prompt, &host);
    judge_devices(&host, &native, &picks);
}

/// A prompt that crosses the chunk a step carries and several tiles of keys: the OpenCL argmax
/// is the host's at the prompt's last row and at the steps that follow, or the native card's
/// leaves the host's too.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_long_prompt_matches_the_host() {
    let fx = Fixture::open_tag(TAG);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    let text = TEXT.repeat(14);
    let prompt = tokenizer
        .encode(text.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    assert!(prompt.len() > 2 * 128, "{} tokens", prompt.len());
    let host = fx.host_rows(&prompt, 8);
    let mut picks = Vec::new();
    for d in devices() {
        let mut m = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        picks.push((
            format!("{TAG} opencl {} with {} tokens", d.1, prompt.len()),
            forced_picks(&mut m, &prompt, &host),
        ));
    }
    // The native copy loads once every OpenCL copy is freed.
    let native = native_or_card(&fx, &prompt, &host);
    judge_devices(&host, &native, &picks);
}

/// The native card's picks at the rows of `host`.
/// Without a native card, the picks of the OpenCL arithmetic computed on the host, with the
/// weights of the model placed whole on the first OpenCL device.
fn native_or_card(fx: &Fixture, prompt: &[u32], host: &[Vec<f32>]) -> Native {
    match fx.native_picks(prompt, host) {
        Native::Absent => Native::Arithmetic(card_picks(fx, devices()[0].0, prompt, host)),
        n => n,
    }
}

/// Judges the picks of every device, and fails naming each device whose picks do not hold.
fn judge_devices(host: &[Vec<f32>], native: &Native, picks: &[(String, Vec<usize>)]) {
    let failed: Vec<String> = picks
        .iter()
        .filter_map(|(at, got)| {
            let gaps = pick_gaps(at, host, native, got);
            println!("{at}: {}", if gaps.is_empty() { "ok" } else { "fails" });
            (!gaps.is_empty()).then(|| format!("{at}: {}", gaps.join("; ")))
        })
        .collect();
    assert!(failed.is_empty(), "{}", failed.join(" | "));
}

/// Every OpenCL GPU, as `(index, name)`.
/// A card a native runtime also drives is one of them: the tests compare both on it.
fn devices() -> Vec<(usize, String)> {
    let found: Vec<(usize, String)> = crate::inference::kernel::opencl::layer_devices()
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            (
                i,
                opencl3::device::Device::new(id)
                    .name()
                    .unwrap_or_else(|_| "unknown".to_string()),
            )
        })
        .collect();
    assert!(!found.is_empty(), "no OpenCL device: these tests need one");
    found
}

/// The decode rate of a model: a prompt, then greedy steps, tokens per second.
fn bench(label: &str, m: &mut GenericHeteroTransformer, prompt: &[u32]) {
    let start = std::time::Instant::now();
    let mut next = argmax(&m.forward(&ids(prompt), 0).unwrap());
    let prefill = start.elapsed().as_secs_f64();
    let steps = 64;
    let cpu = cpu_seconds();
    let start = std::time::Instant::now();
    for i in 0..steps {
        next = argmax(&m.forward(&ids(&[next]), prompt.len() + i).unwrap());
    }
    let rate = steps as f64 / start.elapsed().as_secs_f64();
    let cpu_ms = (cpu_seconds() - cpu) * 1e3 / steps as f64;
    println!(
        "{label}: prefill {} tokens {:.1} tok/s, decode {rate:.1} tok/s, {cpu_ms:.1} ms of CPU a token",
        prompt.len(),
        prompt.len() as f64 / prefill
    );
}

/// The CPU time the process has used, every thread counted, in seconds.
fn cpu_seconds() -> f64 {
    // SAFETY: getrusage fills the zeroed struct it is given.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    t(u.ru_utime) + t(u.ru_stime)
}

/// A decode step with one launch to a layer gives the logits of the launches it replaces.
fn single_launch_against_launches(tag: &str) {
    let fx = Fixture::open_tag(tag);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    let prompt = tokenizer.encode(TEXT, false).unwrap().get_ids().to_vec();
    for d in devices() {
        let mut one = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        let mut many = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        println!(
            "{tag} on {}: single launch available: {}, {} workgroups, {}",
            d.1,
            one.opencl.single_launch(),
            one.opencl.single_launch_groups(),
            one.opencl.single_launch_facts()
        );
        if !one.opencl.single_launch() {
            continue;
        }
        many.opencl.set_single_launch(false);
        let mut fed = prompt.clone();
        let mut a = host_vec(&one.forward(&ids(&prompt), 0).unwrap());
        let mut b = host_vec(&many.forward(&ids(&prompt), 0).unwrap());
        for step in 0..STEPS {
            let gap = a
                .iter()
                .zip(&b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            println!("{tag} step {step}: largest logit difference {gap:.2e}");
            // Both quantise the activations alike, so a rounding that lands on the other side
            // of a boundary moves a logit by about what one quantised product does.
            let (b1, b2) = top2(&b);
            let (a1, _) = top2(&a);
            assert!(gap < 4.0, "step {step}: {gap}");
            assert!(
                a1 == b1 || b[b1] - b[b2] < 1.0,
                "step {step}: {a1} against {b1}"
            );
            let next = b1 as u32;
            fed.push(next);
            a = host_vec(&one.forward(&ids(&[next]), fed.len() - 1).unwrap());
            b = host_vec(&many.forward(&ids(&[next]), fed.len() - 1).unwrap());
        }
    }
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_single_launch_matches_qwen3() {
    single_launch_against_launches("qwen3:0.6b");
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_single_launch_matches_qwen25() {
    single_launch_against_launches("qwen2.5:0.5b");
}

fn bench_tag(tag: &str) {
    let fx = Fixture::open_tag(tag);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    // A short prompt for the decode rate, a long one for the prompt rate.
    for repeat in [1usize, 24] {
        let text = TEXT.repeat(repeat);
        let prompt = tokenizer
            .encode(text.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        bench(&format!("{tag} host"), &mut fx.build(&fx.host()), &prompt);
        for d in devices() {
            let mut m = fx.build(&fx.on_opencl(d.0, fx.n_layers));
            if m.opencl.single_launch() {
                m.opencl.set_single_launch(false);
                bench(
                    &format!("{tag} opencl {}, a launch to a phase", d.1),
                    &mut m,
                    &prompt,
                );
                m.opencl.set_single_launch(true);
                for _ in 0..2 {
                    let mut m2 = fx.build(&fx.on_opencl(d.0, fx.n_layers));
                    bench(
                        &format!(
                            "{tag} opencl {}, a launch to a layer of {} workgroups",
                            d.1,
                            m2.opencl.single_launch_groups()
                        ),
                        &mut m2,
                        &prompt,
                    );
                }
            } else {
                bench(&format!("{tag} opencl {}", d.1), &mut m, &prompt);
            }
        }
    }
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "a measurement on the model in the store and a OpenCL device"
)]
fn bench_opencl_qwen3() {
    bench_tag("qwen3:0.6b");
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "a measurement on the model in the store and a OpenCL device"
)]
fn bench_opencl_qwen25() {
    bench_tag("qwen2.5:0.5b");
}

/// The unit roundoff of f32: a rounded operation is off by at most this share of its result.
const U: f64 = f32::EPSILON as f64 / 2.0;

/// Higham's bound on the relative error of `n` rounded operations chained in f32.
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// The largest share of its bound a phase's difference to its arithmetic takes, over every
/// phase checked, with the phase.
#[derive(Default)]
struct Slack {
    /// Per phase: the largest difference, the largest bound and the largest share.
    phases: Vec<(String, f64, f64, f64)>,
    /// The phases where a difference passes its bound.
    beyond: Vec<String>,
}

impl Slack {
    /// Holds the device's values `got` to the arithmetic `want`, value by value, within `bound`.
    fn hold(&mut self, phase: String, got: &[f32], want: &[f64], bound: &[f64]) {
        let (mut diff, mut most, mut share) = (0f64, 0f64, 0f64);
        for ((g, w), b) in got.iter().zip(want).zip(bound) {
            let d = (*g as f64 - w).abs();
            diff = diff.max(d);
            most = most.max(*b);
            share = share.max(d / b.max(f64::MIN_POSITIVE));
            if d > *b || d.is_nan() {
                self.beyond.push(format!(
                    "{phase}: {g} against {w}, off by {d:.3e} beyond {b:.3e}"
                ));
                break;
            }
        }
        self.phases.push((phase, diff, most, share));
    }
}

/// The magnitudes `|scale * code| + |min|` of every value of a weight held in `dtype`, which
/// bound the terms of its products in f32.
/// A format without a min gives the values' own magnitudes.
/// Q4_K stores, per block of 256, an f16 scale and min, then 8 six-bit scales and mins, then the
/// 4-bit codes.
fn weight_magnitudes(q: &crate::tensor::quantized::QTensor, values: &[f32]) -> Vec<f32> {
    match q.dtype() {
        GgmlDType::Q4K => {
            let raw = q.data().unwrap();
            let mut out = Vec::with_capacity(values.len());
            let f16 = |b: &[u8]| half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            for block in raw.chunks_exact(144) {
                let (d, dmin) = (f16(&block[0..2]), f16(&block[2..4]));
                let sc = &block[4..16];
                let qs = &block[16..144];
                let scale_min = |j: usize| -> (f32, f32) {
                    if j < 4 {
                        ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
                    } else {
                        (
                            ((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4)) as f32,
                            ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32,
                        )
                    }
                };
                for g in 0..4 {
                    let (s1, m1) = scale_min(2 * g);
                    let (s2, m2) = scale_min(2 * g + 1);
                    let bytes = &qs[32 * g..32 * g + 32];
                    out.extend(
                        bytes
                            .iter()
                            .map(|b| (d * s1 * (b & 0xf) as f32).abs() + (dmin * m1).abs()),
                    );
                    out.extend(
                        bytes
                            .iter()
                            .map(|b| (d * s2 * (b >> 4) as f32).abs() + (dmin * m2).abs()),
                    );
                }
            }
            assert_eq!(out.len(), values.len(), "Q4_K blocks of the weight");
            out
        }
        GgmlDType::Q4_1 | GgmlDType::Q5_1 | GgmlDType::Q2K | GgmlDType::Q5K => {
            panic!(
                "{:?} holds a min this test reads no magnitude for",
                q.dtype()
            )
        }
        _ => values.iter().map(|v| v.abs()).collect(),
    }
}

/// A weight of layer `l` as the device holds it: its values, the magnitudes of their terms and
/// whether its products read q8_0 codes.
struct Held {
    w: Vec<f32>,
    mag: Vec<f32>,
    codes: bool,
    rows: usize,
    cols: usize,
}

fn held_weight(fx: &Fixture, m: &GenericHeteroTransformer, name: &str) -> Held {
    let c = self_content(&fx.mmap);
    let stored = c
        .tensor(&mut std::io::Cursor::new(&fx.mmap[..]), name, &Device::Cpu)
        .unwrap();
    let q = super::loader::in_layer_format(&m.layers, name, stored).unwrap();
    let w = host_vec(&q.dequantize(&Device::Cpu).unwrap());
    let mag = weight_magnitudes(&q, &w);
    let dims = q.shape().dims().to_vec();
    let (rows, cols) = (dims[0], dims[1]);
    Held {
        codes: !matches!(q.dtype(), GgmlDType::F16 | GgmlDType::F32),
        w,
        mag,
        rows,
        cols,
    }
}

/// Codes and block scales as the device holds them: `(codes, per block its scale then its scale
/// times the sum of its codes)`.
type Codes = (Vec<i8>, Vec<f32>);

/// The rows the device's product reads from `codes` of `tokens` rows of `cols` values: each code
/// times its block's f16 scale.
fn read_codes(codes: &Codes, tokens: usize, cols: usize) -> Vec<f64> {
    (0..tokens * cols)
        .map(|i| codes.0[i] as f64 * codes.1[2 * (i / 32)] as f64)
        .collect()
}

/// Holds the device's q8_0 codes of its own rows `x` to the host's quantiser.
///
/// A block's scale is its largest magnitude over 127, rounded to f16.
/// A code is the value times the reciprocal of that scale in f32, rounded to the nearest integer.
/// The device's division and reciprocal are each within 2.5 units in the last place.
/// Its product by the reciprocal is within 0.5.
/// A code of the device that differs from the host's is a flip when the value times the exact
/// reciprocal lies within 12 roundings of the rounding boundary.
/// A scale that differs is a flip of the f16 rounding within the same 6 roundings of the scale.
/// Returns the flips.
fn hold_codes(
    slack: &mut Slack,
    phase: &str,
    x: &[f32],
    codes: &Codes,
    tokens: usize,
    cols: usize,
) -> usize {
    let f16 = |v: f64| half::f16::from_f32(v as f32).to_f32() as f64;
    let mut flips = 0;
    for b in 0..tokens * cols / 32 {
        let block = &x[32 * b..32 * b + 32];
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
        let d = amax / 127.0;
        let dh = codes.1[2 * b] as f64;
        let scales = [f16(d * (1.0 - 6.0 * U)), f16(d * (1.0 + 6.0 * U))];
        if !scales.contains(&dh) {
            slack
                .beyond
                .push(format!("{phase}: block {b} scale {dh} against {d}"));
            return flips;
        }
        flips += (dh != f16(d)) as usize;
        for (i, &v) in block.iter().enumerate() {
            let got = codes.0[32 * b + i] as f64;
            let t = if d == 0.0 { 0.0 } else { v as f64 / d };
            let ends = [
                (t * (1.0 - 12.0 * U)).round().clamp(-127.0, 127.0),
                (t * (1.0 + 12.0 * U)).round().clamp(-127.0, 127.0),
            ];
            if !ends.contains(&got) {
                slack
                    .beyond
                    .push(format!("{phase}: code {got} of {v} at scale {d}"));
                return flips;
            }
            flips += (got != t.round().clamp(-127.0, 127.0)) as usize;
        }
    }
    flips
}

/// The product of `tokens` rows `x` with weight `h`, plus `bias`, in f64, and the bound on the
/// device's distance to it.
///
/// A weight read in q8_0 codes runs, per block of 32, an integer sum the device computes exactly.
/// Its scales then meet it in at most 6 rounded operations, a Q4_K min included, and the block
/// joins the sum of the row in 1 more.
/// The device's terms differ from the host's values by at most 4 roundings of their magnitudes.
/// A product over `K` values then lies within `gamma(K / 32 + 10)` times the sum of the term
/// magnitudes.
/// A float weight sums `K` float terms: `gamma(K + 2)`.
/// A bias adds 1 rounding.
fn product(h: &Held, x: &[f64], tokens: usize, bias: Option<&[f32]>) -> (Vec<f64>, Vec<f64>) {
    let g = if h.codes {
        gamma(h.cols / 32 + 10)
    } else {
        gamma(h.cols + 2)
    };
    (0..tokens * h.rows)
        .into_par_iter()
        .map(|i| {
            let (t, r) = (i / h.rows, i % h.rows);
            let (mut sum, mut size) = (0f64, 0f64);
            for k in 0..h.cols {
                let xk = x[t * h.cols + k];
                sum += h.w[r * h.cols + k] as f64 * xk;
                size += h.mag[r * h.cols + k] as f64 * xk.abs();
            }
            let e = g * size;
            match bias {
                Some(b) => {
                    let out = sum + b[r] as f64;
                    (out, e + U * (out.abs() + e))
                }
                None => (sum, e),
            }
        })
        .unzip()
}

/// The norm of each row of `width` values of `x`, times `g`, in f64, and the bound on the
/// device's distance to it.
///
/// The device sums the squares of a row in `width / 128` terms per thread and a tree of 7
/// levels: `gamma(width + 8)` of the sum.
/// The mean takes a division within 2.5 units in the last place, the epsilon 1 rounding.
/// The inverse square root is within 2 units, and halves the relative error under it.
/// The 2 products by the scale and the weight add 2 roundings.
fn norm(x: &[f32], g: &[f32], width: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let rel = gamma(width + 8) / 2.0 + 3.0 * U + 4.0 * U + 2.0 * U;
    let mut out = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    for row in x.chunks(width) {
        let s: f64 = row.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let scale = 1.0 / (s / width as f64 + eps).sqrt();
        for (v, w) in row.iter().zip(g) {
            let y = *v as f64 * scale * *w as f64;
            out.0.push(y);
            out.1.push(rel * 1.01 * y.abs());
        }
    }
    out
}

/// Every phase of layer `l` of `m` on its OpenCL device, over the rows `x` of `tokens`
/// positions from position 0, held to the f64 arithmetic of the phase's own device inputs.
///
/// The phases and their device inputs are read through the stack's probe.
/// Each phase's bound is the f32 rounding of its own operations: nothing an earlier phase
/// rounded reaches it.
/// The q8_0 codes are held to the host's quantiser of the device's rows.
/// A flip within the rounding of a boundary is allowed.
/// The products read the device's codes.
fn hold_layer(
    fx: &Fixture,
    m: &mut GenericHeteroTransformer,
    (input, x): (Tensor, &[f32]),
    tokens: usize,
    l: usize,
    slack: &mut Slack,
) -> (Vec<f32>, usize) {
    let c = self_content(&fx.mmap);
    let arch = c.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let cfg = GenericTransformerConfig::from_gguf(&c, &arch).unwrap();
    let has = |name: &str| c.tensor_infos.contains_key(name);
    let w = |name: &str| -> Vec<f32> {
        host_vec(
            &c.tensor(&mut std::io::Cursor::new(&fx.mmap[..]), name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap(),
        )
    };
    let (h, nh, nkv, hd) = (
        cfg.embedding_length,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
    );
    let eps = cfg.rms_norm_eps as f32 as f64;
    let p = format!("blk.{l}");
    let opt = |n: &str| has(&format!("{p}.{n}")).then(|| w(&format!("{p}.{n}")));
    assert!(
        tokens <= crate::inference::kernel::opencl_stack::CHUNK,
        "{tokens} rows in 1 chunk"
    );
    m.opencl.start_probe();
    let (out, _) = m.run_layers_in(input, None, 0, tokens, l, l + 1).unwrap();
    let out = host_vec(&out);
    let shots = m.opencl.take_probe();
    let (kc, vc, cos, sin, half_tab) = m.opencl.cache_and_tables(l, tokens).unwrap();
    let names = [
        "norms",
        "quantise",
        "q k v",
        "qkv post",
        "attention",
        "quantise",
        "o",
        "norms",
        "quantise",
        "gate up",
        "quantise",
        "down",
    ];
    let at = shots
        .iter()
        .position(|(n, _)| *n == "norms")
        .expect("a norm stage");
    let s: Vec<&crate::inference::kernel::opencl_stack::Snapshot> = shots[at..at + names.len()]
        .iter()
        .zip(names)
        .map(|((n, shot), want)| {
            assert_eq!(*n, want, "the stages of a layer");
            shot
        })
        .collect();
    let rows = |v: &[f32], width: usize| v[..tokens * width].to_vec();
    let mut flips = 0;
    let name = |what: &str| format!("layer {l} {what}");

    // The first norm reads the rows as given.
    let xn = rows(&s[0].xn, h);
    let (want, bound) = norm(x, &w(&format!("{p}.attn_norm.weight")), h, eps);
    slack.hold(name("attention norm"), &xn, &want, &bound);
    flips += hold_codes(
        slack,
        &name("attention norm codes"),
        &xn,
        &s[1].qn,
        tokens,
        h,
    );
    let read = |codes: &Codes, f: &[f32], hw: &Held| -> Vec<f64> {
        if hw.codes {
            read_codes(codes, tokens, hw.cols)
        } else {
            f.iter().map(|v| *v as f64).collect()
        }
    };
    let mut q_raw = Vec::new();
    let mut k_raw = Vec::new();
    for (proj, width, dev) in [
        ("attn_q", nh * hd, &s[2].q),
        ("attn_k", nkv * hd, &s[2].k),
        ("attn_v", nkv * hd, &s[2].v),
    ] {
        let hw = held_weight(fx, m, &format!("{p}.{proj}.weight"));
        let b = opt(&format!("{proj}.bias"));
        let (want, bound) = product(&hw, &read(&s[1].qn, &xn, &hw), tokens, b.as_deref());
        let got = rows(dev, width);
        slack.hold(name(proj), &got, &want, &bound);
        match proj {
            "attn_q" => q_raw = got,
            "attn_k" => k_raw = got,
            _ => {}
        }
    }
    let v_raw = rows(&s[2].v, nkv * hd);

    // The norm of each head and the rotation by the device's own tables.
    // A rotation `a c - b s` takes 3 roundings of `|a c| + |b s|`, and passes the norm's
    // bound through `|c| + |s|`.
    let post = |raw: &[f32], heads: usize, gname: &str| -> (Vec<f64>, Vec<f64>) {
        let g = opt(gname);
        let (normed, nb) = match &g {
            Some(g) => norm(raw, g, hd, eps),
            None => (
                raw.iter().map(|v| *v as f64).collect(),
                vec![0.0; raw.len()],
            ),
        };
        let mut out = (normed.clone(), nb.clone());
        let half = hd / 2;
        for t in 0..tokens {
            for hh in 0..heads {
                let at = (t * heads + hh) * hd;
                for i in 0..half {
                    let (cs, sn) = (cos[t * half_tab + i] as f64, sin[t * half_tab + i] as f64);
                    let (ia, ib) = if cfg.flags.use_rope_i {
                        (at + 2 * i, at + 2 * i + 1)
                    } else {
                        (at + i, at + i + half)
                    };
                    let (a, b) = (normed[ia], normed[ib]);
                    let (ea, eb) = (nb[ia], nb[ib]);
                    out.0[ia] = a * cs - b * sn;
                    out.0[ib] = a * sn + b * cs;
                    let spread = (cs.abs() + sn.abs()) * (ea + eb);
                    out.1[ia] = gamma(3) * ((a * cs).abs() + (b * sn).abs()) + spread;
                    out.1[ib] = gamma(3) * ((a * sn).abs() + (b * cs).abs()) + spread;
                }
            }
        }
        out
    };
    let q_post = rows(&s[3].q, nh * hd);
    let (want, bound) = post(&q_raw, nh, "attn_q_norm.weight");
    slack.hold(name("query rotation"), &q_post, &want, &bound);
    let (want, bound) = post(&k_raw, nkv, "attn_k_norm.weight");
    slack.hold(name("key rotation"), &kc, &want, &bound);
    let exact: Vec<f64> = v_raw.iter().map(|v| *v as f64).collect();
    slack.hold(name("value cache"), &vc, &exact, &vec![0.0; exact.len()]);

    // The attention of the device's own queries, keys and values.
    // A score is a sum of `hd` products, then a product by the scale: within
    // `gamma(hd + 2)` of the sum of its magnitudes.
    // A score that moves by at most `ds` moves each softmax weight by a factor within
    // `exp(2 ds)`.
    // Each weight then passes through at most 9 roundings per position seen, its exponentials
    // and their corrections included.
    // The output sums the weighted values: `gamma(n + 3)` of their magnitudes.
    let scale = cfg
        .attention_scale
        .unwrap_or_else(|| 1.0 / (hd as f64).sqrt()) as f32 as f64;
    let mut att = (vec![0f64; tokens * nh * hd], vec![0f64; tokens * nh * hd]);
    for t in 0..tokens {
        for hh in 0..nh {
            let g = hh / (nh / nkv);
            let qa = (t * nh + hh) * hd;
            let (sc, ds): (Vec<f64>, Vec<f64>) = (0..=t)
                .map(|j| {
                    let ka = (j * nkv + g) * hd;
                    let (mut dot, mut size) = (0f64, 0f64);
                    for d in 0..hd {
                        let (a, b) = (q_post[qa + d] as f64, kc[ka + d] as f64);
                        dot += a * b;
                        size += (a * b).abs();
                    }
                    (dot * scale, gamma(hd + 2) * size * scale)
                })
                .unzip();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
            let sum: f64 = e.iter().sum();
            let worst = ds.iter().cloned().fold(0f64, f64::max);
            let ew = gamma(9 * (t + 3));
            let f = (2.0 * worst).exp() * (1.0 + ew) / (1.0 - ew) - 1.0;
            for d in 0..hd {
                let (mut o, mut size) = (0f64, 0f64);
                for j in 0..=t {
                    let v = vc[(j * nkv + g) * hd + d] as f64;
                    o += e[j] / sum * v;
                    size += e[j] / sum * v.abs();
                }
                att.0[qa + d] = o;
                att.1[qa + d] = f * size + gamma(t + 3) * (1.0 + f) * size;
            }
        }
    }
    let att_dev = rows(&s[4].att, nh * hd);
    slack.hold(name("attention"), &att_dev, &att.0, &att.1);
    flips += hold_codes(
        slack,
        &name("attention codes"),
        &att_dev,
        &s[5].qa,
        tokens,
        nh * hd,
    );

    // The output projection adds the rows it was given: 1 rounding.
    let hw = held_weight(fx, m, &format!("{p}.attn_output.weight"));
    let (o, ob) = product(&hw, &read(&s[5].qa, &att_dev, &hw), tokens, None);
    let x1_dev = rows(&s[6].b, h);
    let want: Vec<f64> = o.iter().zip(x).map(|(a, b)| a + *b as f64).collect();
    let bound: Vec<f64> = ob
        .iter()
        .zip(&want)
        .map(|(e, y)| e + U * (y.abs() + e))
        .collect();
    slack.hold(name("attn_output"), &x1_dev, &want, &bound);

    let xn2 = rows(&s[7].xn, h);
    let (want, bound) = norm(&x1_dev, &w(&format!("{p}.ffn_norm.weight")), h, eps);
    slack.hold(name("ffn norm"), &xn2, &want, &bound);
    flips += hold_codes(slack, &name("ffn norm codes"), &xn2, &s[8].qn, tokens, h);

    // The SiLU of the gate times the up.
    // The SiLU's slope is at most 1.1, and `g / (1 + exp(-g))` takes 12 roundings: an
    // exponential within 3 units, a sum and a division within 2.5.
    // The product by the up adds 1 rounding.
    let gw = held_weight(fx, m, &format!("{p}.ffn_gate.weight"));
    let uw = held_weight(fx, m, &format!("{p}.ffn_up.weight"));
    let (gv, ge) = product(&gw, &read(&s[8].qn, &xn2, &gw), tokens, None);
    let (uv, ue) = product(&uw, &read(&s[8].qn, &xn2, &uw), tokens, None);
    let mut act = (Vec::with_capacity(gv.len()), Vec::with_capacity(gv.len()));
    for i in 0..gv.len() {
        let silu = gv[i] / (1.0 + (-gv[i]).exp());
        let se = 1.1 * ge[i] + 12.0 * U * (silu.abs() + 1.1 * ge[i]);
        let y = silu * uv[i];
        let e = silu.abs() * ue[i] + (uv[i].abs() + ue[i]) * se;
        act.0.push(y);
        act.1.push(e + U * (y.abs() + e));
    }
    let act_dev = rows(&s[9].act, cfg.ffn_dim);
    slack.hold(name("gate and up"), &act_dev, &act.0, &act.1);
    flips += hold_codes(
        slack,
        &name("activation codes"),
        &act_dev,
        &s[10].qf,
        tokens,
        cfg.ffn_dim,
    );

    // The down projection adds to the rows after the attention: 1 rounding.
    let hw = held_weight(fx, m, &format!("{p}.ffn_down.weight"));
    let (dv, de) = product(&hw, &read(&s[10].qf, &act_dev, &hw), tokens, None);
    let want: Vec<f64> = dv.iter().zip(&x1_dev).map(|(a, b)| a + *b as f64).collect();
    let bound: Vec<f64> = de
        .iter()
        .zip(&want)
        .map(|(e, y)| e + U * (y.abs() + e))
        .collect();
    let y_dev = rows(&s[11].b, h);
    slack.hold(name("ffn_down"), &y_dev, &want, &bound);
    assert_eq!(y_dev, out, "the probe's last rows are the layer's output");
    (out, flips)
}

/// The largest difference between `a` and `b`.
fn max_gap(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// The OpenCL stack against the f32 reference, over the chat prompt, in 2 checks.
///
/// The arithmetic: the logits of the last prompt row in the device's arithmetic, computed on the
/// host in f64, are no farther from the reference than the host's own logits.
///
/// The device: each layer is fed the reference's rows before it.
/// Each of its phases is held to the f64 arithmetic of the phase's own device inputs, read
/// through the stack's probe ([`hold_layer`]).
/// The gap of the device's own logits and its error at each layer print beside.
fn logits_against_reference(tag: &str) {
    let fx = Fixture::open_tag(tag);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    let prompt = tokenizer.encode(TEXT, false).unwrap().get_ids().to_vec();
    let tokens = prompt.len();
    let want = reference_logits(&fx, &prompt);
    let mut host = fx.build(&fx.host());
    let host_gap = max_gap(&host_vec(&host.forward(&ids(&prompt), 0).unwrap()), &want);
    println!("{tag}: host against the reference {host_gap:.3}");

    // The reference's rows before each layer, and after the last.
    let (h, _) = host.embed_stage(&ids(&prompt), 0).unwrap();
    drop(host);
    let mut rows = vec![host_vec(&h)];
    for l in 0..fx.n_layers {
        let next = reference_layers(&fx, &rows[l], tokens, l..l + 1, exact, None);
        rows.push(next);
    }
    let input = |l: usize| -> Tensor {
        Tensor::from_vec(rows[l].clone(), h.dims().to_vec(), &Device::Cpu)
            .unwrap()
            .to_dtype(h.dtype())
            .unwrap()
    };

    let mut beyond = Vec::new();
    for d in devices() {
        let mut m = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        let own = max_gap(&host_vec(&m.forward(&ids(&prompt), 0).unwrap()), &want);
        let card = reference_rows(&fx, &prompt, tokens - 1, CARD, Some(&m)).remove(0);
        let card_gap = max_gap(&card, &want);
        println!(
            "{tag}: {} against the reference {own:.3}, its arithmetic on the host {card_gap:.3}",
            d.1
        );
        if card_gap > host_gap.max(0.05) {
            beyond.push(format!(
                "{}: its arithmetic is {card_gap} from the reference, the host {host_gap}",
                d.1
            ));
        }
        let mut slack = Slack::default();
        let mut flips = 0;
        for l in 0..fx.n_layers {
            let (got, f) = hold_layer(&fx, &mut m, (input(l), &rows[l]), tokens, l, &mut slack);
            flips += f;
            println!(
                "{tag} layer {l} on {}: error {:.3e} against the reference, {f} flips",
                d.1,
                max_gap(&got, &rows[l + 1])
            );
        }
        for (phase, diff, bound, share) in &slack.phases {
            println!(
                "{tag} {} {phase}: {diff:.3e} from its arithmetic, bound {bound:.3e}, at most {:.3} of the bound",
                d.1, share
            );
        }
        let worst = slack.phases.iter().map(|p| p.3).fold(0f64, f64::max);
        println!(
            "{tag} {}: {flips} flips, every phase within {worst:.3} of its bound",
            d.1
        );
        beyond.extend(slack.beyond.iter().map(|b| format!("{}: {b}", d.1)));
    }
    assert!(beyond.is_empty(), "{tag}: {}", beyond.join("; "));
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_logits_match_the_reference_qwen3() {
    logits_against_reference("qwen3:0.6b");
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_logits_match_the_reference_qwen25() {
    logits_against_reference("qwen2.5:0.5b");
}

/// Where a single-launch layer first departs from the launches it replaces: the hidden state
/// after each of the first layers of a decode step.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the store and an OpenCL device"
)]
fn opencl_single_launch_layer_by_layer() {
    let fx = Fixture::open_tag("qwen3:0.6b");
    let prompt: Vec<u32> = (0..9u32).map(|i| 1000 + (i * 37) % 20000).collect();
    for d in devices() {
        let mut one = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        let mut many = fx.build(&fx.on_opencl(d.0, fx.n_layers));
        if !one.opencl.single_launch() {
            continue;
        }
        many.opencl.set_single_launch(false);
        one.forward(&ids(&prompt), 0).unwrap();
        many.forward(&ids(&prompt), 0).unwrap();
        let next = [prompt[prompt.len() - 1] + 1];
        let pos = prompt.len();
        let (h, _) = one.embed_stage(&ids(&next), pos).unwrap();
        for upto in [4, 5, 6, 7, 8] {
            let a = one.opencl.run(h.clone(), pos, 0, upto).unwrap();
            let b = many.opencl.run(h.clone(), pos, 0, upto).unwrap();
            let (a, b) = (host_vec(&a), host_vec(&b));
            let gap = a
                .iter()
                .zip(&b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let scale = b.iter().fold(0f32, |m, y| m.max(y.abs()));
            println!("after {upto} layers: largest difference {gap:.3e} of {scale:.3e}");
        }
    }
}

/// Where the time of a prompt goes on each OpenCL device: each stage of the stack waits for the
/// device and takes its time, against the same prompt untraced.
/// A short and a long prompt are traced with the prompt attention the stack settled on, then
/// with a workgroup to a (row, head), then with each tile the device runs.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "a measurement on the model in the store and a OpenCL device"
)]
fn opencl_prompt_trace() {
    let fx = Fixture::open_tag(TAG);
    let tokenizer =
        crate::inference::engine::llm_engine::build_tokenizer_from_gguf(&self_content(&fx.mmap))
            .unwrap();
    for repeat in [6, 58] {
        let text = TEXT.repeat(repeat);
        let prompt = tokenizer
            .encode(text.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        for d in devices() {
            let mut m = fx.build(&fx.on_opencl(d.0, fx.n_layers));
            let label = format!(
                "{TAG} on {}, settled (tile {} at the first chunk, {} at the last)",
                d.1,
                m.opencl.prompt_tile(0),
                m.opencl.prompt_tile(prompt.len())
            );
            trace_prompt(&label, &mut m, &prompt);
            for tile in std::iter::once(0).chain(m.opencl.prompt_tiles()) {
                m.opencl.set_prompt_tile(tile).unwrap();
                trace_prompt(&format!("{TAG} on {}, tile {tile}", d.1), &mut m, &prompt);
            }
        }
    }
}

/// Runs `prompt` once to warm, once untraced and once traced, and prints each stage.
fn trace_prompt(label: &str, m: &mut GenericHeteroTransformer, prompt: &[u32]) {
    m.forward(&ids(prompt), 0).unwrap();
    let start = std::time::Instant::now();
    m.forward(&ids(prompt), 0).unwrap();
    let plain = start.elapsed().as_secs_f64();
    m.opencl.start_trace();
    let start = std::time::Instant::now();
    m.forward(&ids(prompt), 0).unwrap();
    let traced = start.elapsed().as_secs_f64() * 1e3;
    let stages = m.opencl.take_trace();
    let in_stack = stages.iter().map(|s| s.1).sum::<f64>() / 1e3;
    println!(
        "{label}: {} tokens, {:.1} tok/s untraced; traced {traced:.0} ms, {in_stack:.0} ms in the stack",
        prompt.len(),
        prompt.len() as f64 / plain
    );
    for (name, us, n) in stages {
        println!(
            "  {name:<20} {:>9.1} ms {n:>6} passes {:>9.1} us a pass",
            us / 1e3,
            us / n as f64
        );
    }
}
