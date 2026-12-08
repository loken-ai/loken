//! A model's final hidden state with its first layers on a card, against the same state
//! computed wholly on the host. The first layer count at which they part names the layer
//! kind the card computes differently.
//!
//! Ignored by default: it needs the model in the store and a CUDA card. Run with
//!   cargo test --release card_and_host_agree -- --ignored --nocapture
//! The model is [`PARITY_MODEL`].

use super::*;

fn model_blob(tag: &str) -> std::path::PathBuf {
    let (name, tag) = tag.split_once(':').unwrap_or((tag, "latest"));
    // The store that holds the tag and its blobs.
    let store = crate::config::Config::load_test()
        .find_ollama_store(name, tag)
        .expect("a configured store holds the tag");
    let m = crate::inference::load::ollama_manager::OllamaManager::new(store.clone());
    let manifest = m
        .read_manifest_json(name, tag)
        .expect("manifest in the store");
    let digest = manifest["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")
        .and_then(|l| l["digest"].as_str())
        .expect("a model layer")
        .replace(':', "-");
    store.join("blobs").join(digest)
}

/// The model of the store the parity tests read.
const PARITY_MODEL: &str = "olmo2:7b";

/// The layer whose weights the parity tests compare.
const PARITY_LAYER: usize = 0;

/// The repository whose snapshot is the checkpoint folder of the folder-based parity tests.
const PARITY_CHECKPOINT: &str = "models--allenai--OLMo-2-0425-1B-Instruct";

/// The checkpoint folder the folder-based parity tests read, from the configured model store.
fn parity_dir() -> String {
    crate::inference::cache::hf::snapshot(PARITY_CHECKPOINT)
        .unwrap_or_else(|| {
            panic!(
                "no snapshot of {PARITY_CHECKPOINT} in {}",
                crate::inference::cache::hf::snapshots(PARITY_CHECKPOINT).display()
            )
        })
        .to_string_lossy()
        .into_owned()
}

/// Where the generic route places the first layers of a model: the card, opened, the layers
/// from the first it holds there, and the first layer whose routed experts it keeps on the host.
struct Routed {
    index: usize,
    card: Device,
    held: usize,
    experts_from: Option<usize>,
}

impl Routed {
    /// The first `on_card` layers on the card, the rest on the host, the experts kept where the
    /// route keeps them.
    fn plan(&self, n_layers: usize, on_card: usize) -> HeteroPlan {
        let mut plan = HeteroPlan::forced_gpu(n_layers, on_card, self.index);
        plan.host_experts_from = self.experts_from;
        plan
    }
}

/// Where the generic route places the first layers of the model at `path`.
/// `None`, said on the output, when the route keeps the first layer on the host.
fn routed_card(path: &std::path::Path) -> Option<Routed> {
    let plan = crate::inference::engine::llm_engine::planned_now(path)
        .expect("the route plans the model")
        .expect("the route plans the model by layers");
    let routed = plan.segments.first().and_then(|s| match s.kind {
        crate::inference::place::layer_executor::DeviceKind::Cuda(index)
            if s.layer_start == 0 && s.layer_end > 0 =>
        {
            Some(Routed {
                index,
                card: Device::new_cuda(index).ok()?,
                held: s.layer_end,
                experts_from: plan.host_experts_from,
            })
        }
        _ => None,
    });
    if routed.is_none() {
        eprintln!(
            "the route keeps the first layer of {} on the host: no card to compare",
            path.display()
        );
    }
    routed
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn card_and_host_agree() {
    let tag = String::from(PARITY_MODEL);
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let n_layers = GenericTransformerConfig::from_gguf(&read(), {
        let c = read();
        &c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone()
    })
    .unwrap()
    .n_layers;
    let Some(routed) = routed_card(&path) else {
        return;
    };
    let (index, card, held) = (routed.index, routed.card.clone(), routed.held);
    let cards: HashMap<usize, Device> = [(index, card)].into_iter().collect();
    // A prompt long enough to take several prefill chunks.
    let ids: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let input = Tensor::new(ids.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let hidden = |on_card: usize| {
        let plan = routed.plan(n_layers, on_card);
        let mut m = GenericHeteroTransformer::from_gguf(read(), &mmap[..], &cards, &plan).unwrap();
        m.embed_last_hidden(&input).unwrap()
    };
    let host = hidden(0);
    let mut counts = vec![1usize, 2, 4, 8, 16];
    counts.push(held);
    counts.retain(|&n| n <= held);
    for n in counts {
        let h = hidden(n);
        let worst = host
            .iter()
            .zip(&h)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "{tag}: {n:>3} layers on the card: cosine {:.6}, max diff {worst:.4}",
            cosine(&host, &h)
        );
    }
}

/// Layer 0's operations one by one, each fed the same host input on the card and on the
/// host: the first one whose outputs part is the one the card computes differently.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn first_layer_operations_agree() {
    let tag = String::from(PARITY_MODEL);
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let Some(routed) = routed_card(&path) else {
        return;
    };
    let (index, card, held) = (routed.index, routed.card.clone(), routed.held);
    let cards: HashMap<usize, Device> = [(index, card.clone())].into_iter().collect();
    let n_layers = {
        let c = read();
        let arch = c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone();
        GenericTransformerConfig::from_gguf(&c, &arch)
            .unwrap()
            .n_layers
    };
    let host_m = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(n_layers, 0, 0),
    )
    .unwrap();
    let card_m = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &routed.plan(n_layers, held),
    )
    .unwrap();
    let layer = PARITY_LAYER;
    let (h, c) = (&host_m.layers[layer], &card_m.layers[layer]);
    let dt = |m: Option<&QMatMul>| {
        m.and_then(|q| q.cpu_raw())
            .map(|r| format!("{:?} k={}", r.0, r.1))
            .unwrap_or_default()
    };
    println!(
        "layer {layer}: attn_v {} ffn_down {}",
        dt(h.attn_v.as_ref()),
        dt(Some(&h.ffn_down))
    );
    let ids: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let input = Tensor::new(ids.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let x = host_m
        .embeddings
        .forward(
            &input
                .to_device(&host_m.embeddings.embeddings().device())
                .unwrap(),
        )
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let report = |what: &str, a: &Tensor, b: &Tensor| {
        let a = a
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = b
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let scale = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
        println!(
            "{what:>14}: cosine {:.7}  max diff {worst:.5}  (max |x| {scale:.3})",
            cosine(&a, &b)
        );
    };
    let on_card = |t: &Tensor| t.to_device(&card).unwrap();
    let pair =
        |f: &dyn Fn(&GenericTransformerLayer, &Tensor) -> Tensor| (f(h, &x), f(c, &on_card(&x)));
    // One row is what a decode step feeds the projections: the GEMV kernels, not the GEMM.
    let row = x.narrow(1, 299, 1).unwrap();
    for (name, hp, cp) in [&h.attn_q, &h.attn_k, &h.attn_v, &h.attn_qkv]
        .into_iter()
        .zip([&c.attn_q, &c.attn_k, &c.attn_v, &c.attn_qkv])
        .zip(["attn_q/1", "attn_k/1", "attn_v/1", "attn_qkv/1"])
        .map(|((a, b), n)| (n, a, b))
    {
        if let (Some(hp), Some(cp)) = (hp, cp) {
            let out = (
                hp.forward(&row).unwrap(),
                cp.forward(&on_card(&row)).unwrap(),
            );
            report(name, &out.0, &out.1);
        }
    }
    let up1 = (
        h.ffn_up.forward(&row).unwrap(),
        c.ffn_up.forward(&on_card(&row)).unwrap(),
    );
    report("ffn_up/1", &up1.0, &up1.1);
    // ffn_down reads the FFN width: half a fused gate+up output.
    let d_in = if h.ffn_gate.is_none() {
        up1.0.narrow(2, 0, up1.0.dims()[2] / 2).unwrap()
    } else {
        up1.0.clone()
    };
    let down1 = (
        h.ffn_down.forward(&d_in).unwrap(),
        c.ffn_down.forward(&on_card(&d_in)).unwrap(),
    );
    report("ffn_down/1", &down1.0, &down1.1);
    for (name, hp, cp) in [
        ("attn_q", &h.attn_q, &c.attn_q),
        ("attn_k", &h.attn_k, &c.attn_k),
        ("attn_v", &h.attn_v, &c.attn_v),
        ("attn_qkv", &h.attn_qkv, &c.attn_qkv),
    ] {
        if let (Some(hp), Some(cp)) = (hp, cp) {
            let out = (hp.forward(&x).unwrap(), cp.forward(&on_card(&x)).unwrap());
            report(name, &out.0, &out.1);
            if name == "attn_q" {
                if let (Some(hn), Some(cn)) = (&h.attn_q_norm, &c.attn_q_norm) {
                    let qn = (
                        hn.forward(&out.0).unwrap(),
                        cn.forward(&on_card(&out.0)).unwrap(),
                    );
                    report("q_norm", &qn.0, &qn.1);
                }
            }
        }
    }
    let up = pair(&|l, t| l.ffn_up.forward(t).unwrap());
    report("ffn_up", &up.0, &up.1);
    // A fused gate+up projection carries the gate in its first half.
    let ffn_in = match &h.ffn_gate {
        Some(g) => g.forward(&x).unwrap().silu().unwrap().mul(&up.0).unwrap(),
        None => {
            let half = up.0.dims()[2] / 2;
            let g = up.0.narrow(2, 0, half).unwrap();
            let u = up.0.narrow(2, half, half).unwrap();
            g.silu().unwrap().mul(&u).unwrap()
        }
    };
    let down = (
        h.ffn_down.forward(&ffn_in).unwrap(),
        c.ffn_down.forward(&on_card(&ffn_in)).unwrap(),
    );
    report("ffn_down", &down.0, &down.1);
    let attn_in = Tensor::randn(0f32, 1f32, (1, 300, h.n_head * h.head_dim), &Device::Cpu).unwrap();
    let o = (
        h.attn_output.forward(&attn_in).unwrap(),
        c.attn_output.forward(&on_card(&attn_in)).unwrap(),
    );
    report("attn_output", &o.0, &o.1);
    if let (Some(hn), Some(cn)) = (&h.post_attn_norm, &c.post_attn_norm) {
        let pn = (
            hn.forward(&o.0).unwrap(),
            cn.forward(&on_card(&o.0)).unwrap(),
        );
        report("post_attn_norm", &pn.0, &pn.1);
    }
    let mut hl = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(n_layers, 0, 0),
    )
    .unwrap();
    let mut cl = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &routed.plan(n_layers, held),
    )
    .unwrap();
    let mask = hl.make_mask(300, 0, None).ok();
    let whole = (
        hl.layers[layer]
            .forward(&x, mask.as_ref(), 0, None, None, None, None)
            .unwrap(),
        cl.layers[layer]
            .forward(
                &on_card(&x),
                mask.as_ref().map(on_card).as_ref(),
                0,
                None,
                None,
                None,
                None,
            )
            .unwrap(),
    );
    report("whole layer", &whole.0, &whole.1);
}

/// Greedy decode after the same prompt, wholly on the host and wholly on the card: the step
/// at which the tokens part, and how close the logits were when they did.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn card_and_host_decode_alike() {
    let tag = String::from(PARITY_MODEL);
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let Some(routed) = routed_card(&path) else {
        return;
    };
    let (index, card, held) = (routed.index, routed.card.clone(), routed.held);
    let cards: HashMap<usize, Device> = [(index, card)].into_iter().collect();
    let n_layers = {
        let c = read();
        let arch = c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone();
        GenericTransformerConfig::from_gguf(&c, &arch)
            .unwrap()
            .n_layers
    };
    let prompt: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let run = |on_card: usize| -> Vec<(u32, Vec<f32>)> {
        let plan = routed.plan(n_layers, on_card);
        let mut m = GenericHeteroTransformer::from_gguf(read(), &mmap[..], &cards, &plan).unwrap();
        let mut out = Vec::new();
        let mut input = Tensor::new(prompt.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mut pos = 0;
        for _ in 0..40 {
            let n = input.dims()[1];
            let logits = m.forward(&input, pos).unwrap();
            pos += n;
            let l = logits
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let t = l
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                )
                .0 as u32;
            out.push((t, l));
            input = Tensor::new(&[t], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
        }
        out
    };
    let host = run(0);
    for n in [held] {
        let on_card = run(n);
        println!("{tag}: {n} layers on the card");
        for (i, ((ht, hl), (ct, cl))) in host.iter().zip(&on_card).enumerate() {
            let mut sorted = hl.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            println!(
            "{tag} step {i:>2}: host {ht:>6} card {ct:>6}  logits cosine {:.6}  host margin {:.3}",
            cosine(hl, cl),
            sorted[0] - sorted[1]
        );
            if ht != ct {
                break;
            }
        }
    }
}

/// Layer 0 alone: a prefill, then one decoded token, on the card and on the host from the
/// same inputs. Separates the decode path from the prefill path.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn first_layer_decode_agrees() {
    let tag = String::from(PARITY_MODEL);
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let Ok(card) = Device::new_cuda(0) else {
        eprintln!("no CUDA device");
        return;
    };
    let cards: HashMap<usize, Device> = [(0usize, card.clone())].into_iter().collect();
    let n_layers = {
        let c = read();
        let arch = c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone();
        GenericTransformerConfig::from_gguf(&c, &arch)
            .unwrap()
            .n_layers
    };
    let mut hm = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(n_layers, 0, 0),
    )
    .unwrap();
    let mut cm = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(n_layers, 1, 0),
    )
    .unwrap();
    let embed = |m: &GenericHeteroTransformer, ids: &[u32]| {
        let input = Tensor::new(ids, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        m.embeddings
            .forward(
                &input
                    .to_device(&m.embeddings.embeddings().device())
                    .unwrap(),
            )
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
    };
    let prompt: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let x = embed(&hm, &prompt);
    let mask = hm.make_mask(300, 0, None).unwrap();
    let hp = hm.layers[0]
        .forward(&x, Some(&mask), 0, None, None, None, None)
        .unwrap();
    let cp = cm.layers[0]
        .forward(
            &x.to_device(&card).unwrap(),
            Some(&mask.to_device(&card).unwrap()),
            0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    println!(
        "{tag} prefill: cosine {:.7}",
        cosine(&flat(&hp), &flat(&cp))
    );
    for (step, tok) in [4815u32, 1075, 2000].into_iter().enumerate() {
        let x1 = embed(&hm, &[tok]);
        let pos = 300 + step;
        let hd = hm.layers[0]
            .forward(&x1, None, pos, None, None, None, None)
            .unwrap();
        let cd = cm.layers[0]
            .forward(
                &x1.to_device(&card).unwrap(),
                None,
                pos,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let (a, b) = (flat(&hd), flat(&cd));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        println!(
            "{tag} decode {step}: cosine {:.7}  max diff {worst:.5}",
            cosine(&a, &b)
        );
    }
}

/// Every layer fed the host's own input for it, on the card and on the host, through a
/// prefill and one decoded token: which layers the card decodes differently, in isolation
/// from the error the layers before them carry.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn each_layer_decodes_alike() {
    let tag = String::from(PARITY_MODEL);
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let Some(routed) = routed_card(&path) else {
        return;
    };
    let (index, card, held) = (routed.index, routed.card.clone(), routed.held);
    let cards: HashMap<usize, Device> = [(index, card.clone())].into_iter().collect();
    let n_layers = {
        let c = read();
        let arch = c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone();
        GenericTransformerConfig::from_gguf(&c, &arch)
            .unwrap()
            .n_layers
    };
    let mut hm = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(n_layers, 0, 0),
    )
    .unwrap();
    let mut cm = GenericHeteroTransformer::from_gguf(
        read(),
        &mmap[..],
        &cards,
        &routed.plan(n_layers, held),
    )
    .unwrap();
    let embed = |m: &GenericHeteroTransformer, ids: &[u32]| {
        let input = Tensor::new(ids, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        m.embeddings
            .forward(
                &input
                    .to_device(&m.embeddings.embeddings().device())
                    .unwrap(),
            )
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
    };
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let prompt: Vec<u32> = (0..300u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let mask = hm.make_mask(300, 0, None).unwrap();
    let card_mask = mask.to_device(&card).unwrap();
    let mut xp = embed(&hm, &prompt);
    let mut xd = embed(&hm, &[4815u32]);
    for l in 0..held {
        let hp = hm.layers[l]
            .forward(&xp, Some(&mask), 0, None, None, None, None)
            .unwrap();
        let cp = cm.layers[l]
            .forward(
                &xp.to_device(&card).unwrap(),
                Some(&card_mask),
                0,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let hd = hm.layers[l]
            .forward(&xd, None, 300, None, None, None, None)
            .unwrap();
        let cd = cm.layers[l]
            .forward(
                &xd.to_device(&card).unwrap(),
                None,
                300,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        let (a, b) = (flat(&hd), flat(&cd));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let scale = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
        println!(
            "{tag} layer {l:>2}: prefill cosine {:.7}  decode cosine {:.7}  decode max diff {worst:.4} of {scale:.1}",
            cosine(&flat(&hp), &flat(&cp)),
            cosine(&a, &b)
        );
        xp = hp;
        xd = hd;
    }
}

/// The same prompt decoded twice on the card, each time by a freshly loaded model: greedy
/// decoding must repeat itself exactly. The first step whose logits differ names where the
/// card's arithmetic depends on something other than its inputs.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a model in the store and a CUDA card"
)]
fn card_decodes_the_same_twice() {
    let tag = String::from("olmoe:latest");
    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let Some(routed) = routed_card(&path) else {
        return;
    };
    let (index, card, held) = (routed.index, routed.card.clone(), routed.held);
    let cards: HashMap<usize, Device> = [(index, card)].into_iter().collect();
    let n_layers = {
        let c = read();
        let arch = c.metadata["general.architecture"]
            .to_string()
            .unwrap()
            .clone();
        GenericTransformerConfig::from_gguf(&c, &arch)
            .unwrap()
            .n_layers
    };
    let prompt: Vec<u32> = (0..40u32).map(|i| 1000 + (i * 37) % 20000).collect();
    let run = || -> Vec<(u32, Vec<f32>)> {
        let plan = routed.plan(n_layers, held);
        let mut m = GenericHeteroTransformer::from_gguf(read(), &mmap[..], &cards, &plan).unwrap();
        let mut out = Vec::new();
        let mut input = Tensor::new(prompt.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mut pos = 0;
        for _ in 0..24 {
            let n = input.dims()[1];
            let logits = m.forward(&input, pos).unwrap();
            pos += n;
            let l = logits
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let t = l
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                )
                .0 as u32;
            out.push((t, l));
            input = Tensor::new(&[t], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
        }
        out
    };
    let a = run();
    let b = run();
    for (i, ((at, al), (bt, bl))) in a.iter().zip(&b).enumerate() {
        let worst = al
            .iter()
            .zip(bl)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        println!("{tag} step {i:>2}: tokens {at} {bt}  max logit diff {worst:.6}");
        if at != bt {
            break;
        }
    }
}

/// The prompt and the tokens a reference engine decoded greedily after it, read from
/// `path`: either `{"prompt_tokens": [..], "greedy_tokens": [..]}`, or a reference server's
/// raw non-streamed generate response, whose `context` holds the prompt's ids followed by
/// the generated ones and whose `prompt_eval_count` says where the prompt ends.
/// A reference run: the prompt's ids, the greedy ids, and the reference's candidates at each
/// step when the file holds them.
struct ReferenceRun {
    prompt: Vec<u32>,
    greedy: Vec<u32>,
    candidates: Option<Vec<Vec<u32>>>,
}

fn reference_run(path: &std::path::Path) -> ReferenceRun {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "no reference at {}: {e}. Record one with a reference server on an idle card, \
             greedy and without a template, and save the response as that file:\n  \
             curl -s localhost:11434/api/generate -d '{{\"model\":\"<tag>\",\
             \"prompt\":\"The capital of France is\",\"raw\":true,\"stream\":false,\
             \"options\":{{\"temperature\":0,\"top_k\":1,\"num_predict\":32}}}}'",
            path.display()
        )
    });
    let v: serde_json::Value = serde_json::from_str(&text).expect("reference JSON");
    let ids = |key: &str| -> Option<Vec<u32>> {
        v.get(key)?
            .as_array()?
            .iter()
            .map(|x| x.as_u64().map(|n| n as u32))
            .collect()
    };
    if let (Some(prompt), Some(greedy)) = (ids("prompt_tokens"), ids("greedy_tokens")) {
        let candidates = v.get("reference_top").and_then(|t| {
            t.as_array()?
                .iter()
                .map(|step| {
                    step.as_array()?
                        .iter()
                        .map(|x| x.as_u64().map(|n| n as u32))
                        .collect::<Option<Vec<u32>>>()
                })
                .collect::<Option<Vec<_>>>()
        });
        return ReferenceRun {
            prompt,
            greedy,
            candidates,
        };
    }
    let context = ids("context").expect("prompt_tokens/greedy_tokens or context");
    let n_prompt = v["prompt_eval_count"]
        .as_u64()
        .expect("prompt_eval_count beside context") as usize;
    ReferenceRun {
        prompt: context[..n_prompt].to_vec(),
        greedy: context[n_prompt..].to_vec(),
        candidates: None,
    }
}

/// The model stored under `default_tag`, placed by the generic route's own plan over the cards
/// and the host, decodes greedily what a reference run decoded. The reference is read from
/// `tests/vectors/<vector>`; the file's architecture must be one of `arches`.
fn generic_route_matches_the_reference(default_tag: &str, arches: &[&str], vector: &str) {
    let tag = default_tag.to_string();
    let reference = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join(vector);
    let ReferenceRun {
        prompt,
        greedy,
        candidates,
    } = reference_run(&reference);
    assert!(!prompt.is_empty() && !greedy.is_empty(), "empty reference");

    let path = model_blob(&tag);
    let file = std::fs::File::open(&path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let content =
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
            .unwrap();
    let arch = content.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    assert!(
        arches.contains(&arch.as_str()),
        "{tag} is a {arch} file, not one of {arches:?}"
    );
    // The route places the layers by what each card and the host hold.
    let plan = crate::inference::engine::llm_engine::planned_now(&path)
        .expect("the route plans the model")
        .expect("the route plans the model by layers");
    let mut cards: HashMap<usize, Device> = HashMap::new();
    for idx in 0.. {
        let Ok(card) = Device::new_cuda(idx) else {
            break;
        };
        cards.insert(idx, card);
    }
    let mut m = GenericHeteroTransformer::from_gguf(content, &mmap[..], &cards, &plan).unwrap();

    let mut input = Tensor::new(prompt.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let mut pos = 0;
    let mut decoded = Vec::with_capacity(greedy.len());
    for (step, &want) in greedy.iter().enumerate() {
        let n = input.dims()[1];
        let logits = m
            .forward(&input, pos)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        pos += n;
        let (got, top) =
            logits.iter().enumerate().fold(
                (0usize, f32::MIN),
                |b, (i, &v)| if v > b.1 { (i, v) } else { b },
            );
        let margin = top - logits[want as usize];
        println!(
            "{tag} step {step:>2}: generic {got:>6}  reference {want:>6}  logit gap {margin:.4}"
        );
        decoded.push(got as u32);
        // A step where the engines part is accepted when each one's token is among the other's
        // candidates: a near tie that 2 valid summation orders may break either way.
        if got as u32 != want {
            let theirs = candidates
                .as_ref()
                .and_then(|c| c.get(step))
                .expect("the reference's candidates, to judge a step where the engines part");
            let mut ranked: Vec<usize> = (0..logits.len()).collect();
            ranked.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            let ours = &ranked[..theirs.len()];
            assert!(
                ours.contains(&(want as usize)) && theirs.contains(&(got as u32)),
                "{tag} step {step}: generic {got} and reference {want} are not among each \
                 other's {} candidates",
                theirs.len()
            );
        }
        // Teacher forcing: the next step reads the reference token, so one divergence is
        // reported once rather than cascading.
        input = Tensor::new(&[want], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
    }
    let agree = decoded.iter().zip(&greedy).filter(|(a, b)| a == b).count();
    println!("{tag}: {agree}/{} greedy tokens agree", greedy.len());
}

/// gpt-oss through the generic route decodes greedily what the reference decoded.
///
/// Ignored by default: it needs gpt-oss:20b in the store, the CUDA cards idle, and a
/// reference run (see `reference_run`). Run with
///   cargo test --release --lib \
///     gptoss_generic_route_matches_the_reference -- --ignored --nocapture
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs gpt-oss:20b in the store and a CUDA card"
)]
fn gptoss_generic_route_matches_the_reference() {
    generic_route_matches_the_reference("gpt-oss:20b", &["gptoss"], "gptoss_20b_greedy.json");
}

/// lfm2 (short convolutions and attention, dense or routed) through the generic route
/// decodes greedily what the reference decoded.
///
/// Ignored by default: it needs lfm2:latest in the store, the CUDA cards idle, and a
/// reference run recorded as `reference_run` says, with `"model":"lfm2:latest"`. Run with
///   cargo test --release --lib \
///     lfm2_generic_route_matches_the_reference -- --ignored --nocapture
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs lfm2:latest in the store and a CUDA card"
)]
fn lfm2_generic_route_matches_the_reference() {
    generic_route_matches_the_reference(
        "lfm2:latest",
        &["lfm2", "lfm2moe"],
        "lfm2_latest_greedy.json",
    );
}

/// nemotron-H (Mamba2 blocks, attention blocks, routed blocks) through the generic route
/// decodes greedily what the reference decoded.
///
/// Ignored by default: it needs nemotron-3-nano:latest in the store, the CUDA cards idle,
/// and a reference run recorded as `reference_run` says. Run with
///   cargo test --release --lib \
///     nemotron_h_generic_route_matches_the_reference -- --ignored --nocapture
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs nemotron-3-nano:latest in the store and a CUDA card"
)]
fn nemotron_h_generic_route_matches_the_reference() {
    generic_route_matches_the_reference(
        "nemotron-3-nano:latest",
        &["nemotron_h_moe"],
        "nemotron_3_nano_greedy.json",
    );
}

/// qwen3.5 (gated delta rule and gated attention, dense or routed) through the generic
/// route decodes greedily what the reference decoded.
///
/// Ignored by default: it needs qwen3.5:latest in the store, the CUDA cards idle, and a
/// reference run recorded as `reference_run` says. Run with
///   cargo test --release --lib \
///     qwen35_generic_route_matches_the_reference -- --ignored --nocapture
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs qwen3.5:latest in the store and a CUDA card"
)]
fn qwen35_generic_route_matches_the_reference() {
    generic_route_matches_the_reference(
        "qwen3.5:latest",
        &["qwen35", "qwen35moe"],
        "qwen35_latest_greedy.json",
    );
}

/// qwen3-next (packed beta/alpha projection) through the generic route decodes greedily
/// what the reference decoded.
///
/// Ignored by default: it needs qwen3next:latest in the store, the CUDA cards idle, and a
/// reference run recorded as `reference_run` says. Run with
///   cargo test --release --lib \
///     qwen3next_generic_route_matches_the_reference -- --ignored --nocapture
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs qwen3next:latest in the store and a CUDA card"
)]
fn qwen3next_generic_route_matches_the_reference() {
    generic_route_matches_the_reference(
        "qwen3next:latest",
        &["qwen3next"],
        "qwen3next_latest_greedy.json",
    );
}

/// A checkpoint folder of safetensors ([`PARITY_CHECKPOINT`]), loaded as the server loads it:
/// a short prompt, then decoded tokens, on the card and on the host from the same inputs.
/// The first step at which the card parts from the host names the stage the card computes
/// differently.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a checkpoint folder and a CUDA card"
)]
fn a_checkpoint_decodes_alike_on_the_card_and_the_host() {
    let dir = parity_dir();
    let Some(routed) = routed_card(std::path::Path::new(&dir)) else {
        return;
    };
    let cards: HashMap<usize, Device> = [(routed.index, routed.card.clone())].into_iter().collect();
    let (header, shards) =
        crate::inference::engine::llm_engine::awq_checkpoint(&dir, Default::default())
            .expect("a checkpoint folder");
    let arch = header.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let n_layers = GenericTransformerConfig::from_gguf(&header, &arch)
        .unwrap()
        .n_layers;
    let prompt: Vec<u32> = vec![5, 17, 300, 42, 99];
    for kv in [
        crate::inference::engine::llm_engine::KvQuant::Off,
        crate::inference::engine::llm_engine::KvQuant::Q8,
    ] {
        let run = |on_card: usize| -> Vec<(u32, Vec<f32>)> {
            let plan = routed.plan(n_layers, on_card);
            let mut m = crate::inference::engine::llm_engine::GenericWeights::Awq {
                dir: &dir,
                shards: &shards,
            }
            .build(&cards, &plan, kv, None, false, false)
            .unwrap();
            let mut out = Vec::new();
            let mut input = Tensor::new(prompt.as_slice(), &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            let mut pos = 0;
            for _ in 0..12 {
                let n = input.dims()[1];
                let logits = m.forward(&input, pos).unwrap();
                pos += n;
                let l = logits
                    .to_device(&Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let t = l
                    .iter()
                    .enumerate()
                    .fold(
                        (0usize, f32::MIN),
                        |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                    )
                    .0 as u32;
                out.push((t, l));
                input = Tensor::new(&[t], &Device::Cpu)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
            }
            out
        };
        let host = run(0);
        let on_card = run(routed.held);
        println!("{kv:?}: {} of {n_layers} layers on the card", routed.held);
        for (i, ((ht, hl), (ct, cl))) in host.iter().zip(&on_card).enumerate() {
            println!(
                "step {i:>2}: host {ht:>6} card {ct:>6}  logits cosine {:.6}",
                cosine(hl, cl)
            );
            if ht != ct {
                break;
            }
        }
    }
}

/// The decode step the graph records, run eagerly (the per-step buffers filled, no capture),
/// against the plain decode of the same token on the same card: the first token at which they
/// part names whether the graph's state or its kernels are wrong.
/// At most 2 copies of the model are held at once.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a checkpoint folder and a CUDA card"
)]
fn a_graph_step_decodes_like_the_plain_step() {
    let dir = parity_dir();
    let path = std::path::Path::new(&dir);
    let (header, shards) =
        crate::inference::engine::llm_engine::awq_checkpoint(&dir, Default::default())
            .expect("a checkpoint folder");
    let arch = header.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let n_layers = GenericTransformerConfig::from_gguf(&header, &arch)
        .unwrap()
        .n_layers;
    let kv = crate::inference::engine::llm_engine::KvQuant::Q8;
    // A copy of the model placed by the route's plan of the cards as they are now: the copies
    // already built hold their part of the cards.
    // `None`, said on the output, when the route keeps a layer on the host: the step this test
    // compares runs the whole stack on the card.
    let build = || -> Option<GenericHeteroTransformer> {
        let routed = routed_card(path)?;
        if routed.held < n_layers {
            eprintln!(
                "the route keeps {} of {n_layers} layers of {dir} on the card: no whole step to compare",
                routed.held
            );
            return None;
        }
        let cards: HashMap<usize, Device> =
            [(routed.index, routed.card.clone())].into_iter().collect();
        let m = crate::inference::engine::llm_engine::GenericWeights::Awq {
            dir: &dir,
            shards: &shards,
        }
        .build(
            &cards,
            &routed.plan(n_layers, n_layers),
            kv,
            None,
            false,
            false,
        )
        .unwrap();
        Some(m)
    };
    let prompt: Vec<u32> = vec![5, 17, 300, 42, 99];
    let input = Tensor::new(prompt.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let arg = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |b, (i, &x)| if x > b.1 { (i, x) } else { b },
            )
            .0
    };
    // A hidden state on the card of the layer `l`.
    let on = |t: &Tensor, l: &GenericTransformerLayer| t.to_device(&l.cos.device()).unwrap();
    let token = {
        let Some(mut first) = build() else {
            return;
        };
        arg(&flat(&first.forward(&input, 0).unwrap())) as u32
    };
    let mut token_in = Tensor::new(&[token], &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    // Layer 0 alone, by three routes, each on a model of its own so the caches start alike.
    {
        let pos = prompt.len();
        for route in ["plain", "forward in the step", "forward_graph"] {
            let Some(mut m) = build() else {
                return;
            };
            let _ = m.forward(&input, 0).unwrap();
            m.ensure_graph_workspaces();
            m.update_graph_state(pos).unwrap();
            m.embed_for_graph(&token_in).unwrap();
            let start = m
                .graph_hidden_buffer
                .clone()
                .unwrap()
                .force_contiguous()
                .unwrap();
            let Some(mut reference) = build() else {
                return;
            };
            let _ = reference.forward(&input, 0).unwrap();
            let first = on(&start, &reference.layers[0]);
            let want = reference.layers[0]
                .forward(&first, None, pos, None, None, None, None)
                .unwrap();
            let got = match route {
                "plain" => m.layers[0]
                    .forward(&start, None, pos, None, None, None, None)
                    .unwrap(),
                "forward in the step" => {
                    let _step = graph::GraphStep::enter();
                    m.layers[0]
                        .forward(&start, None, pos, None, None, None, None)
                        .unwrap()
                }
                _ => {
                    let _step = graph::GraphStep::enter();
                    m.layers[0].forward_graph(&start).unwrap()
                }
            };
            println!(
                "layer 0 by {route}: cosine {:.6}",
                cosine(&flat(&want), &flat(&got))
            );
        }
    }
    // Layer by layer on the second step, after a first step run whole on each side.
    {
        let Some(mut plain2) = build() else {
            return;
        };
        let Some(mut stepped2) = build() else {
            return;
        };
        let _ = plain2.forward(&input, 0).unwrap();
        let _ = stepped2.forward(&input, 0).unwrap();
        stepped2.ensure_graph_workspaces();
        let pos0 = prompt.len();
        let want0 = flat(&plain2.forward(&token_in, pos0).unwrap());
        stepped2.update_graph_state(pos0).unwrap();
        stepped2.embed_for_graph(&token_in).unwrap();
        let got0 = {
            let _step = graph::GraphStep::enter();
            flat(&stepped2.forward_from_hidden().unwrap())
        };
        stepped2.sync_kv_len_for_graph(pos0 + 1);
        println!(
            "second-step study, first step cosine {:.6}",
            cosine(&want0, &got0)
        );
        let next = arg(&want0) as u32;
        let pos = pos0 + 1;
        let tok = Tensor::new(&[next], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        stepped2.update_graph_state(pos).unwrap();
        stepped2.embed_for_graph(&tok).unwrap();
        let start = stepped2.graph_hidden_buffer.clone().unwrap();
        let mut plain_h = on(&start, &plain2.layers[0]).force_contiguous().unwrap();
        let mut graph_h = start.force_contiguous().unwrap();
        for li in 0..n_layers {
            plain_h = plain2.layers[li]
                .forward(&plain_h, None, pos, None, None, None, None)
                .unwrap();
            graph_h = {
                let _step = graph::GraphStep::enter();
                stepped2.layers[li].forward_graph(&graph_h).unwrap()
            };
            println!(
                "second step, layer {li:>2}: cosine {:.6}",
                cosine(&flat(&plain_h), &flat(&graph_h))
            );
        }
    }
    let Some(mut plain) = build() else {
        return;
    };
    let Some(mut stepped) = build() else {
        return;
    };
    let _ = plain.forward(&input, 0).unwrap();
    let _ = stepped.forward(&input, 0).unwrap();
    stepped.ensure_graph_workspaces();
    println!(
        "graph capture decision: {:?}",
        stepped.graph_capture_decision()
    );
    // The layers one by one on the first step: where the graph's layer parts from the plain one.
    {
        let pos = prompt.len();
        stepped.update_graph_state(pos).unwrap();
        stepped.embed_for_graph(&token_in).unwrap();
        let start = stepped.graph_hidden_buffer.clone().unwrap();
        let mut plain_h = on(&start, &plain.layers[0]).force_contiguous().unwrap();
        let mut graph_h = start.force_contiguous().unwrap();
        for li in 0..n_layers {
            plain_h = plain.layers[li]
                .forward(&plain_h, None, pos, None, None, None, None)
                .unwrap();
            graph_h = {
                let _step = graph::GraphStep::enter();
                stepped.layers[li].forward_graph(&graph_h).unwrap()
            };
            println!(
                "layer {li:>2}: cosine {:.6}",
                cosine(&flat(&plain_h), &flat(&graph_h))
            );
        }
    }
    for step in 0..10 {
        let pos = prompt.len() + step;
        let want = flat(&plain.forward(&token_in, pos).unwrap());
        stepped.update_graph_state(pos).unwrap();
        stepped.embed_for_graph(&token_in).unwrap();
        let got = {
            let _step = graph::GraphStep::enter();
            let logits = stepped.forward_from_hidden().unwrap();
            // The step's kernels run on the model's own stream: wait before reading the answer.
            if let Some(stream) = stepped.cuda_stream() {
                stream.synchronize().unwrap();
            }
            flat(&logits)
        };
        stepped.sync_kv_len_for_graph(pos + 1);
        println!(
            "step {step}: plain {} graph-step {}  logits cosine {:.6}",
            arg(&want),
            arg(&got),
            cosine(&want, &got)
        );
        token_in = Tensor::new(&[arg(&want) as u32], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
    }
}

/// The words a checkpoint folder ([`PARITY_CHECKPOINT`]) gives for the prompt
/// `The capital of France is` with the layers the route keeps on the card, and with at most half
/// of the stack there: the host rebuilds the float weights in four bits instead of eight.
/// Prints the token ids of each answer: a tokenizer outside the test turns them back into words.
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs a checkpoint folder and a CUDA card"
)]
fn a_checkpoint_answers_in_each_precision() {
    let dir = parity_dir();
    let Some(routed) = routed_card(std::path::Path::new(&dir)) else {
        return;
    };
    let cards: HashMap<usize, Device> = [(routed.index, routed.card.clone())].into_iter().collect();
    let (header, shards) =
        crate::inference::engine::llm_engine::awq_checkpoint(&dir, Default::default())
            .expect("a checkpoint folder");
    let arch = header.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let n_layers = GenericTransformerConfig::from_gguf(&header, &arch)
        .unwrap()
        .n_layers;
    let prompt: Vec<u32> = vec![700, 9689, 315, 10298, 357];
    // The layers the route keeps on the card, then at most half of the stack.
    for on_card in [routed.held, routed.held.min(n_layers / 2)] {
        let label = format!("{on_card} of {n_layers} layers on the card");
        let plan = routed.plan(n_layers, on_card);
        let mut m = crate::inference::engine::llm_engine::GenericWeights::Awq {
            dir: &dir,
            shards: &shards,
        }
        .build(
            &cards,
            &plan,
            crate::inference::engine::llm_engine::KvQuant::Q8,
            None,
            false,
            false,
        )
        .unwrap();
        let mut input = Tensor::new(prompt.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let (mut pos, mut ids) = (0, Vec::new());
        for _ in 0..24 {
            let n = input.dims()[1];
            let l = m
                .forward(&input, pos)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            pos += n;
            let t = l
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                )
                .0 as u32;
            ids.push(t);
            input = Tensor::new(&[t], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
        }
        println!("IDS {label}: {ids:?}");
    }
}
