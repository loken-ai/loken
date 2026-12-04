//! The state cache of the generic route over latent attention layers that cache 1 latent row
//! per token, on a small synthetic model on the host.
//!
//! A state is captured from a model that read part of a prompt, written to bytes, and read
//! into a model that never saw the tokens.
//! Both read the rest of the prompt and decode the same bits.
//!
//! The variants cover a layer that projects its own rows, a layer that reads the rows of an
//! earlier layer, and layers that run a sparse indexer.

use super::state_cache::*;
use super::*;
use crate::inference::cache::state_disk::StateStore;
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::Value;
use crate::tensor::quantized::GgmlDType;

const ARCH: &str = "mistral_large4";
const LAYERS: usize = 4;
const HIDDEN: usize = 32;
const HEADS: usize = 4;
const FFN: usize = 64;
const VOCAB: usize = 64;
const Q_LORA: usize = 16;
const KV_LORA: usize = 16;
const NOPE: usize = 8;
const ROPE: usize = 4;
const V_DIM: usize = 8;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 8;
/// Tokens an indexed query attends to: fewer than the prompt holds.
const INDEX_TOP_K: usize = 4;
/// Tokens per block of the states under test.
const BLOCK: usize = 8;

/// The rows each layer attends over and the layers that run an indexer.
#[derive(Clone, Copy, Debug)]
struct Variant {
    /// Per layer, the layer whose latent rows it reads; `None` when each reads its own.
    sources: Option<[u32; LAYERS]>,
    /// Per layer, whether it runs an indexer; `None` for a model without one.
    indexed: Option<[bool; LAYERS]>,
}

const VARIANTS: [Variant; 4] = [
    Variant {
        sources: None,
        indexed: None,
    },
    Variant {
        sources: Some([0, 0, 2, 2]),
        indexed: None,
    },
    Variant {
        sources: None,
        indexed: Some([true, false, true, false]),
    },
    // Layer 1 reads the rows of layer 0 and runs its own indexer.
    // Layer 2 reuses the selection of layer 1.
    Variant {
        sources: Some([0, 0, 2, 2]),
        indexed: Some([true, true, false, true]),
    },
];

/// Deterministic values in `[-amp, amp]`.
fn values(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

/// The header of the model of `v`.
fn metadata(v: Variant) -> Vec<(String, Value)> {
    let u = |k: &str, n: usize| (format!("{ARCH}.{k}"), Value::U32(n as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Value::String(ARCH.into()),
        ),
        u("block_count", LAYERS),
        u("embedding_length", HIDDEN),
        u("feed_forward_length", FFN),
        u("attention.head_count", HEADS),
        (
            format!("{ARCH}.attention.head_count_kv"),
            Value::Array(vec![Value::U32(0); LAYERS]),
        ),
        u("attention.key_length", NOPE + ROPE),
        u("attention.value_length", V_DIM),
        u("context_length", 256),
        (
            format!("{ARCH}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        ),
        (format!("{ARCH}.rope.freq_base"), Value::F32(10000.0)),
        u("attention.q_lora_rank", Q_LORA),
        u("attention.kv_lora_rank", KV_LORA),
        u("attention.key_length_mla", NOPE + ROPE),
        u("attention.value_length_mla", V_DIM),
        u("rope.dimension_count", ROPE),
    ];
    if let Some(sources) = v.sources {
        meta.push((
            format!("{ARCH}.attention.kv_source_map"),
            Value::Array(sources.iter().map(|&s| Value::U32(s)).collect()),
        ));
    }
    if let Some(indexed) = v.indexed {
        meta.push(u("attention.indexer.head_count", INDEX_HEADS));
        meta.push(u("attention.indexer.key_length", INDEX_DIM));
        meta.push(u("attention.indexer.top_k", INDEX_TOP_K));
        meta.push((
            format!("{ARCH}.attention.indexer.types"),
            Value::Array(indexed.iter().map(|&b| Value::Bool(b)).collect()),
        ));
    }
    meta
}

/// The tensors of the model of `v`, name and dimensions in the GGUF layout.
fn tensors(v: Variant) -> Vec<(String, Vec<usize>)> {
    let mut t: Vec<(String, Vec<usize>)> = vec![
        ("token_embd.weight".into(), vec![VOCAB, HIDDEN]),
        ("output_norm.weight".into(), vec![HIDDEN]),
        ("output.weight".into(), vec![VOCAB, HIDDEN]),
    ];
    for il in 0..LAYERS {
        let mut put =
            |name: &str, dims: &[usize]| t.push((format!("blk.{il}.{name}"), dims.to_vec()));
        put("attn_norm.weight", &[HIDDEN]);
        put("attn_q_a.weight", &[Q_LORA, HIDDEN]);
        put("attn_q_a_norm.weight", &[Q_LORA]);
        put("attn_q_b.weight", &[HEADS * (NOPE + ROPE), Q_LORA]);
        if v.sources.is_none_or(|s| s[il] as usize == il) {
            put("attn_kv_a_mqa.weight", &[KV_LORA + ROPE, HIDDEN]);
            put("attn_kv_a_norm.weight", &[KV_LORA]);
        }
        put("attn_kv_b.weight", &[HEADS * (NOPE + V_DIM), KV_LORA]);
        put("attn_output.weight", &[HIDDEN, HEADS * V_DIM]);
        if v.indexed.is_some_and(|x| x[il]) {
            put(
                "indexer.attn_q_b.weight",
                &[INDEX_HEADS * INDEX_DIM, Q_LORA],
            );
            put("indexer.attn_k.weight", &[INDEX_DIM, HIDDEN]);
            put("indexer.k_norm.weight", &[INDEX_DIM]);
            put("indexer.k_norm.bias", &[INDEX_DIM]);
            put("indexer.proj.weight", &[INDEX_HEADS, HIDDEN]);
        }
        put("ffn_norm.weight", &[HIDDEN]);
        put("ffn_gate.weight", &[FFN, HIDDEN]);
        put("ffn_up.weight", &[FFN, HIDDEN]);
        put("ffn_down.weight", &[HIDDEN, FFN]);
    }
    t
}

/// The model of `v`, written to a file under `tag` and loaded on the host.
fn model(v: Variant, tag: &str) -> GenericHeteroTransformer {
    let dir = crate::test_dir(&format!("loken-latent-cache-{tag}"));
    let path = dir.join("latent.gguf");
    let entries: Vec<GgufEntry> = tensors(v)
        .into_iter()
        .enumerate()
        .map(|(i, (name, dims))| {
            let n: usize = dims.iter().product();
            let vals = if name.contains("norm.weight") {
                values(n, i as u64, 0.1)
                    .into_iter()
                    .map(|x| 1.0 + x)
                    .collect()
            } else {
                let fan_in = *dims.last().unwrap() as f32;
                values(n, i as u64 + 1, 1.5 / fan_in.sqrt())
            };
            GgufEntry {
                name,
                dims,
                dtype: GgmlDType::F32,
                data: crate::tensor::quant_cpu::from_float_bytes(GgmlDType::F32, &vals).unwrap(),
            }
        })
        .collect();
    write_gguf_with_metadata(&path, &metadata(v), &entries).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let content =
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
            .unwrap();
    let plan = crate::inference::place::layer_executor::HeteroPlan::forced_gpu(LAYERS, 0, 0);
    let m =
        GenericHeteroTransformer::from_gguf(content, &mmap[..], &HashMap::new(), &plan).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    m
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + 3) % VOCAB) as u32)
        .collect()
}

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &Device::Cpu).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The logits bits of each of `steps` decoded from `pos`.
fn decode(m: &mut GenericHeteroTransformer, steps: &[u32], pos: usize) -> Vec<Vec<u32>> {
    steps
        .iter()
        .enumerate()
        .map(|(i, &t)| bits(&m.forward(&ids(&[t]), pos + i).unwrap()))
        .collect()
}

/// The latent values each layer holds: its rows and its indexer keys.
fn held_values(m: &GenericHeteroTransformer) -> Vec<(usize, usize)> {
    m.layers
        .iter()
        .map(|l| match &l.mixer {
            mixer::Mixer::Mla(x) => x
                .state
                .as_ref()
                .map_or((0, 0), |s| (s.rows.len(), s.index_keys.len())),
            _ => (0, 0),
        })
        .collect()
}

/// A layer that projects its rows stores them, a layer that reads another's stores none and
/// names its source, and a layer with an indexer stores its keys.
#[test]
fn a_latent_layer_is_stored_with_its_rows_or_its_source() {
    for v in VARIANTS {
        let m = model(v, "kinds");
        let kinds = m.state_layout(BLOCK).kinds;
        for (il, kind) in kinds.iter().enumerate() {
            let StateKind::LatentCache { row, index, source } = *kind else {
                panic!("{v:?} layer {il} is {kind:?}");
            };
            let want = v.sources.map_or(il, |s| s[il] as usize);
            assert_eq!(source, want, "{v:?} layer {il}");
            assert_eq!(row > 0, source == il, "{v:?} layer {il}");
            assert!(row == 0 || row == KV_LORA + ROPE, "{v:?} layer {il}");
            let indexed = v.indexed.is_some_and(|x| x[il]);
            assert_eq!(
                index,
                if indexed { INDEX_DIM } else { 0 },
                "{v:?} layer {il}"
            );
        }
    }
}

/// A state kept at a split, written to bytes and read into a model that never saw the tokens,
/// reads the rest of the prompt and decodes the bits of a cold model that read the prompt in
/// the same 2 forwards.
/// The rest of the prompt gives the bits of a cold read of the whole prompt in 1 forward.
///
/// The splits fall inside the first block, on a block boundary and past it.
/// Too few blocks are refused.
#[test]
fn a_restored_latent_cache_reads_on_like_a_cold_read() {
    // Every model loads at the default level: no test sets another level until this one ends.
    let _level = LEVEL_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let tokens = prompt(40);
    for v in VARIANTS {
        // The whole prompt in 1 forward.
        let whole = bits(&model(v, "whole").forward(&ids(&tokens), 0).unwrap());
        for split in [3usize, 8, 21, 32] {
            let mut cold = model(v, "cold");
            cold.forward(&ids(&tokens[..split]), 0).unwrap();
            let layout = &cold.state_layout(BLOCK);
            let point = cold.capture_point(split, layout).unwrap();
            let nb = split / BLOCK;
            let blocks: Vec<Vec<u8>> = (0..nb)
                .map(|b| cold.capture_block(b, layout).unwrap())
                .collect();
            let manifest = manifest_bytes(&point, layout);
            // A layer that reads another's rows writes none of them.
            let own: usize = held_values(&cold)
                .iter()
                .zip(&layout.kinds)
                .map(|((rows, keys), k)| match k {
                    StateKind::LatentCache { row: 0, .. } => *keys,
                    _ => rows + keys,
                })
                .sum();
            let tail = (split % BLOCK) as f64 / split as f64;
            assert!(
                (manifest.len() as f64) < own as f64 * 4.0 * tail + 1024.0,
                "{v:?} split {split}: {} bytes for {own} values",
                manifest.len()
            );

            if nb > 0 {
                let mut short = model(v, "short");
                let refused = restore_from_bytes(
                    &mut short,
                    &manifest,
                    &blocks[1..],
                    layout,
                    &tokens[..split],
                );
                assert!(refused.is_err(), "{v:?} split {split}: too few blocks");
            }
            let mut restored = model(v, "restored");
            restore_from_bytes(&mut restored, &manifest, &blocks, layout, &tokens[..split])
                .unwrap();
            assert_eq!(
                held_values(&restored),
                held_values(&cold),
                "{v:?} split {split}: the restored caches"
            );

            let rest = &tokens[split..];
            let want = bits(&cold.forward(&ids(rest), split).unwrap());
            let got = bits(&restored.forward(&ids(rest), split).unwrap());
            assert_eq!(got, want, "{v:?} split {split}: the rest of the prompt");
            assert_eq!(got, whole, "{v:?} split {split}: the prompt in 1 forward");
            let steps = [5u32, 9, 11];
            assert_eq!(
                decode(&mut restored, &steps, tokens.len()),
                decode(&mut cold, &steps, tokens.len()),
                "{v:?} split {split}: decode after the restore"
            );
        }
    }
}

/// Through a store in host memory, as a served prompt runs: a first prompt kept on its grid and
/// at its end, then a longer prompt restored at the first's end. The rest and the decode after
/// it give the bits of a twin that read both prompts.
#[test]
fn a_stored_latent_cache_restores_through_the_store() {
    // Every model loads at the default level: no test sets another level until this one ends.
    let _level = LEVEL_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let tokens = prompt(60);
    let (first, second) = (&tokens[..37], &tokens[..]);
    for v in VARIANTS {
        let identity = crate::inference::cache::state_disk::identity(&[b"latent cache".as_slice()]);
        let store = Arc::new(StateStore::in_memory(1 << 26, BLOCK));

        let mut writer = model(v, "writer");
        assert!(writer.attach_state_cache(store.clone(), identity));
        let cache = writer.state_cache().unwrap();
        let layout = writer.state_layout(BLOCK);
        let (_, grid) = writer
            .prefill_with_grid(first, 0, BLOCK, 2 * BLOCK, &layout)
            .unwrap();
        assert_eq!(
            grid.iter().map(|p| p.pos).collect::<Vec<_>>(),
            vec![16, 32],
            "{v:?}"
        );
        cache.save(&writer, first, grid, None);
        let mut stored = false;
        for _ in 0..600 {
            if store.lengths().contains(&first.len()) {
                stored = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(stored, "{v:?}: no state was stored: {:?}", store.lengths());

        let mut restored = model(v, "store-restored");
        assert!(restored.attach_state_cache(store.clone(), identity));
        let covered = restored
            .state_cache()
            .unwrap()
            .restore(&mut restored, second);
        assert_eq!(covered, first.len(), "{v:?}");
        let (got, _) = restored
            .prefill_with_grid(second, covered, BLOCK, 2 * BLOCK, &layout)
            .unwrap();

        let mut twin = model(v, "twin");
        twin.prefill_with_grid(first, 0, BLOCK, 2 * BLOCK, &layout)
            .unwrap();
        let (want, _) = twin
            .prefill_with_grid(second, first.len(), BLOCK, 2 * BLOCK, &layout)
            .unwrap();
        assert_eq!(bits(&got), bits(&want), "{v:?}: the rest of the prompt");
        let steps = [5u32, 7, 13];
        assert_eq!(
            decode(&mut restored, &steps, second.len()),
            decode(&mut twin, &steps, second.len()),
            "{v:?}: decode after the restore"
        );
    }
}
