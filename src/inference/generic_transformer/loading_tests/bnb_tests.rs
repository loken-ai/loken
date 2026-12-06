//! BitsAndBytes checkpoints load through the dense layouts and answer as their float twins do.
//!
//! Each test quantises the projections of a tiny model as BitsAndBytes does, writes them under
//! the names and types the reference stores, and writes a twin whose projections are the
//! reference's dequantised weights in F32.

use super::{
    assert_runs, host_plan, scratch, stored, values, write_stored, Checkpoint, Stored, VOCAB,
};
use crate::inference::engine::llm_engine::{Fidelity, GenericWeights, KvQuant};
use crate::inference::generic_transformer::DenseCheckpoint;
use crate::inference::load::bnb;
use crate::tensor::quantized::GgmlDType;
use crate::tensor::Device;
use std::collections::HashMap;

/// The NF4 code book of the reference.
const NF4: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// The FP4 code book of the reference before its division by the largest magnitude.
const FP4_UNSCALED: [f32; 16] = [
    0.0, 0.0625, 8.0, 12.0, 4.0, 6.0, 2.0, 3.0, -0.0, -0.0625, -8.0, -12.0, -4.0, -6.0, -2.0, -3.0,
];

/// Codes per block scale, the reference's default.
const BLOCK: usize = 64;

/// Block scales per nested scale, the reference's default.
const NESTED_BLOCK: usize = 256;

/// The share of the logits' range a BitsAndBytes model may differ from its float twin by.
const BNB_LOGIT_TOLERANCE: f32 = 2e-2;

/// The share of the logits' range a BitsAndBytes model whose 4-bit projections are held in a
/// format of [`bnb::FOUR_BIT_HELD`] may differ from its float twin by.
const BNB_NARROWED_LOGIT_TOLERANCE: f32 = 0.2;

#[derive(Clone, Copy)]
enum BnbCase {
    /// 4-bit codes of the NF4 book (else FP4), rounded to `dtype`, block scales double
    /// quantised when `nested`.
    FourBit {
        nf4: bool,
        dtype: GgmlDType,
        nested: bool,
    },
    /// 8-bit rows.
    EightBit,
}

impl BnbCase {
    /// The format the loader holds each projection in at `level`.
    /// The rows of the tiny model fill IQ4_NL blocks and no Q4_K block.
    fn held(self, level: Fidelity) -> GgmlDType {
        match self {
            Self::FourBit { .. } if level.narrows() => GgmlDType::Iq4Nl,
            Self::FourBit { dtype, .. } => dtype,
            Self::EightBit => GgmlDType::Q8_0,
        }
    }
}

fn book(nf4: bool) -> [f32; 16] {
    if nf4 {
        NF4
    } else {
        let top = FP4_UNSCALED.iter().fold(0f32, |m, v| m.max(v.abs()));
        FP4_UNSCALED.map(|v| v / top)
    }
}

/// The index of the entry of `map` nearest `v`.
fn nearest(map: &[f32], v: f32) -> usize {
    (0..map.len())
        .min_by(|a, b| (map[*a] - v).abs().total_cmp(&(map[*b] - v).abs()))
        .expect("a code book has entries")
}

fn rounded(v: f32, dtype: GgmlDType) -> f32 {
    match dtype {
        GgmlDType::F16 => half::f16::from_f32(v).to_f32(),
        GgmlDType::BF16 => half::bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

fn dtype_name(dtype: GgmlDType) -> &'static str {
    match dtype {
        GgmlDType::F16 => "float16",
        GgmlDType::BF16 => "bfloat16",
        _ => "float32",
    }
}

fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The stored tensors of the 4-bit projection `name` of `w` (`[n, k]` row-major), and the
/// reference's dequantised values.
fn four_bit(
    name: &str,
    w: &[f32],
    n: usize,
    k: usize,
    nf4: bool,
    dtype: GgmlDType,
    nested: bool,
) -> (Vec<Stored>, Vec<f32>) {
    let map = book(nf4);
    let absmax: Vec<f32> = w
        .chunks(BLOCK)
        .map(|b| b.iter().fold(0f32, |m, v| m.max(v.abs())))
        .collect();
    let codes: Vec<u8> = w
        .chunks(BLOCK)
        .zip(&absmax)
        .flat_map(|(b, s)| b.iter().map(move |v| nearest(&map, v / s) as u8))
        .collect();
    let packed: Vec<u8> = codes.chunks(2).map(|c| c[0] << 4 | c[1]).collect();
    let mut out: Vec<Stored> = vec![(name.to_string(), "U8", vec![packed.len(), 1], packed)];
    // The scale of each block as the reference decodes it.
    let mut scales = absmax.clone();
    let mut state = format!(
        r#"{{"quant_type": "{}", "blocksize": {BLOCK}, "dtype": "{}", "shape": [{n}, {k}]"#,
        if nf4 { "nf4" } else { "fp4" },
        dtype_name(dtype)
    );
    if nested {
        let offset = absmax.iter().sum::<f32>() / absmax.len() as f32;
        let centred: Vec<f32> = absmax.iter().map(|a| a - offset).collect();
        let mid = 127.5f32;
        let nested_map: Vec<f32> = (0..256).map(|i| (i as f32 - mid) / mid).collect();
        let nested_absmax: Vec<f32> = centred
            .chunks(NESTED_BLOCK)
            .map(|b| b.iter().fold(0f32, |m, v| m.max(v.abs())))
            .collect();
        let bytes: Vec<u8> = centred
            .iter()
            .enumerate()
            .map(|(b, a)| nearest(&nested_map, a / nested_absmax[b / NESTED_BLOCK]) as u8)
            .collect();
        scales = bytes
            .iter()
            .enumerate()
            .map(|(b, c)| nested_map[*c as usize] * nested_absmax[b / NESTED_BLOCK] + offset)
            .collect();
        out.push((
            format!("{name}.absmax"),
            "U8",
            vec![bytes.len()],
            bytes.clone(),
        ));
        out.push((
            format!("{name}.nested_absmax"),
            "F32",
            vec![nested_absmax.len()],
            le(&nested_absmax),
        ));
        out.push((
            format!("{name}.nested_quant_map"),
            "F32",
            vec![nested_map.len()],
            le(&nested_map),
        ));
        state.push_str(&format!(
            r#", "nested_blocksize": {NESTED_BLOCK}, "nested_dtype": "float32", "nested_offset": {}"#,
            offset as f64
        ));
    } else {
        out.push((
            format!("{name}.absmax"),
            "F32",
            vec![absmax.len()],
            le(&absmax),
        ));
    }
    state.push('}');
    out.push((format!("{name}.quant_map"), "F32", vec![16], le(&map)));
    let book_name = if nf4 { "nf4" } else { "fp4" };
    out.push((
        format!("{name}.quant_state.bitsandbytes__{book_name}"),
        "U8",
        vec![state.len()],
        state.into_bytes(),
    ));
    let reference = codes
        .iter()
        .enumerate()
        .map(|(at, c)| rounded(map[*c as usize] * scales[at / BLOCK], dtype))
        .collect();
    (out, reference)
}

/// The stored tensors of the 8-bit projection `stem` of `w`, and the reference's dequantised
/// values.
fn eight_bit(stem: &str, w: &[f32], k: usize) -> (Vec<Stored>, Vec<f32>) {
    let scb: Vec<f32> = w
        .chunks(k)
        .map(|r| r.iter().fold(0f32, |m, v| m.max(v.abs())))
        .collect();
    let codes: Vec<i8> = w
        .chunks(k)
        .zip(&scb)
        .flat_map(|(r, s)| r.iter().map(move |v| (v / s * 127.0).round() as i8))
        .collect();
    let reference = codes
        .iter()
        .enumerate()
        .map(|(at, q)| (*q as f32 * scb[at / k]) * (1.0 / 127.0))
        .collect();
    let out = vec![
        (
            format!("{stem}.weight"),
            "I8",
            vec![w.len() / k, k],
            codes.iter().map(|q| *q as u8).collect(),
        ),
        (format!("{stem}.SCB"), "F32", vec![scb.len()], le(&scb)),
        (format!("{stem}.weight_format"), "U8", vec![], vec![0]),
    ];
    (out, reference)
}

/// A BitsAndBytes checkpoint of `case` in `dir`, and its F32 twin in `twin`.
fn write_bnb(dir: &std::path::Path, twin: &std::path::Path, case: BnbCase) {
    let ck = Checkpoint::plain("LlamaForCausalLM");
    let (mut packed, mut floats): (Vec<Stored>, Vec<Stored>) = (Vec::new(), Vec::new());
    for (i, (name, dims)) in ck.tensors().into_iter().enumerate() {
        let vals = values(&name, &dims, i as u64 + 1);
        let stem = match name.strip_suffix(".weight") {
            Some(stem) if stem.ends_with("_proj") => stem.to_string(),
            _ => {
                packed.push((name.clone(), "F32", dims.clone(), stored(false, &vals)));
                floats.push((name, "F32", dims, stored(false, &vals)));
                continue;
            }
        };
        let (n, k) = (dims[0], dims[1]);
        let (tensors, reference) = match case {
            BnbCase::FourBit { nf4, dtype, nested } => {
                four_bit(&name, &vals, n, k, nf4, dtype, nested)
            }
            BnbCase::EightBit => eight_bit(&stem, &vals, k),
        };
        packed.extend(tensors);
        floats.push((name, "F32", dims, stored(false, &reference)));
    }
    write_stored(&dir.join("model.safetensors"), &packed);
    write_stored(&twin.join("model.safetensors"), &floats);
    let config = ck.config_json();
    let qc = match case {
        BnbCase::FourBit { nf4, dtype, nested } => format!(
            r#"{{"quant_method": "bitsandbytes", "load_in_4bit": true, "load_in_8bit": false,
                "bnb_4bit_quant_type": "{}", "bnb_4bit_compute_dtype": "{}",
                "bnb_4bit_use_double_quant": {nested}}}"#,
            if nf4 { "nf4" } else { "fp4" },
            dtype_name(dtype)
        ),
        BnbCase::EightBit => {
            r#"{"quant_method": "bitsandbytes", "load_in_4bit": false, "load_in_8bit": true}"#
                .to_string()
        }
    };
    let quantised = format!(
        r#"{}, "quantization_config": {qc}}}"#,
        config.trim_end().trim_end_matches('}')
    );
    std::fs::write(dir.join("config.json"), quantised).unwrap();
    std::fs::write(twin.join("config.json"), config).unwrap();
    for d in [dir, twin] {
        std::fs::write(d.join("tokenizer.json"), "{}").unwrap();
    }
}

/// The blocks a checkpoint weighs for placement at `level`, and the bytes its blocks take as
/// the loader lists them.
fn weighed_blocks(
    dir: &std::path::Path,
    cfg: &crate::inference::load::awq_loader::AwqConfigJson,
    ck: &DenseCheckpoint,
    level: Fidelity,
) -> crate::tensor::Result<(u64, u64)> {
    let st = unsafe {
        crate::tensor::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))
    }?;
    let (weighed, _) = crate::inference::generic_transformer::text_bytes(&st, cfg, level)
        .expect("the blocks are weighed");
    let listed = ck
        .content
        .tensor_infos
        .iter()
        .filter(|(name, _)| name.starts_with("blk."))
        .map(|(_, info)| info.size_in_bytes() as u64)
        .sum();
    Ok((weighed, listed))
}

/// A BitsAndBytes checkpoint of `case` resolves as a checkpoint the dense layouts read.
/// At `level` it holds each projection in the format the level gives.
/// At `reference` the held values are the reference's dequantised weights.
/// At a level that narrows, the 4-bit projections stay within the measured error of the held
/// format.
/// Placement weighs the projections as held.
/// The logits stay near those of the float twin loaded at `reference`.
fn bnb_matches_its_twin(tag: &str, case: BnbCase, level: Fidelity) {
    use crate::inference::load::awq_loader as awql;
    let (dir, twin) = (scratch(tag), scratch(&format!("{tag}_twin")));
    write_bnb(&dir, &twin, case);
    let path = dir.to_string_lossy().to_string();
    let twin_path = twin.to_string_lossy().to_string();
    let found = awql::find_dense_model_dir(&path);
    let narrowed = matches!(case, BnbCase::FourBit { .. }) && level.narrows();
    let checked = (|| -> crate::tensor::Result<()> {
        let cfg =
            awql::parse_config_json(&path).map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        let header = awql::synth_gguf_content(&cfg, awql::AwqTensorPresence::default());
        let (_, shards) =
            awql::checkpoint_shards(&dir).map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
        let exact = DenseCheckpoint::open(&header, &shards, &cfg, Fidelity::Reference)?;
        let (exact_blocks, _) = weighed_blocks(&dir, &cfg, &exact, Fidelity::Reference)?;
        let ck = DenseCheckpoint::open(&header, &shards, &cfg, level)?;
        // What placement weighs is the projections as held at the level of the load.
        let (blocks, listed) = weighed_blocks(&dir, &cfg, &ck, level)?;
        assert_eq!(blocks, listed, "{tag}: placement weighs the blocks as held");
        if narrowed {
            assert!(
                blocks < exact_blocks,
                "{tag}: blocks weigh {blocks} held in 4 bits, {exact_blocks} held exact"
            );
        } else {
            assert_eq!(blocks, exact_blocks, "{tag}: the level changes no format");
        }
        let st = unsafe {
            crate::tensor::safetensors::MmapedSafetensors::new(twin.join("model.safetensors"))
        }?;
        for (loader, stored) in [
            (
                "blk.0.attn_q.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ),
            (
                "blk.1.ffn_down.weight",
                "model.layers.1.mlp.down_proj.weight",
            ),
        ] {
            let (dtype, dims, bytes) = ck.assemble(loader)?.expect("an assembled projection");
            assert_eq!(
                dtype,
                case.held(level),
                "{tag}: {loader} is held in {dtype:?}"
            );
            let mut got = vec![0f32; dims.iter().product()];
            crate::tensor::quant_cpu::to_float_bytes(dtype, &bytes, &mut got)
                .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
            let want = st
                .load(stored, &Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(got.len(), want.len(), "{tag}: {loader}");
            if narrowed {
                let (diff, norm) = got.iter().zip(&want).fold((0f64, 0f64), |(d, n), (g, w)| {
                    (d + (*g as f64 - *w as f64).powi(2), n + (*w as f64).powi(2))
                });
                let error = (diff / norm).sqrt() as f32;
                assert!(
                    error <= bnb::FOUR_BIT_HELD_ERROR,
                    "{tag}: {loader} differs by {error}, above {}",
                    bnb::FOUR_BIT_HELD_ERROR
                );
                continue;
            }
            for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                // 4-bit values are held as the reference rounds them; 8-bit rows within the F16
                // rounding of their scale.
                let bound = match case {
                    BnbCase::FourBit { .. } => 0.0,
                    BnbCase::EightBit => w.abs() * 2f32.powi(-11),
                };
                assert!(
                    (g - w).abs() <= bound,
                    "{tag}: {loader} value {j}: {g} against {w}"
                );
            }
        }
        Ok(())
    })();
    let built: Vec<_> = [(&path, level), (&twin_path, Fidelity::Reference)]
        .into_iter()
        .map(|(p, at)| {
            let (_, shards) = awql::checkpoint_shards(std::path::Path::new(p)).unwrap();
            GenericWeights::Awq {
                dir: p.as_str(),
                shards: &shards,
            }
            .build(
                &HashMap::new(),
                &crate::inference::place::layer_executor::HeteroPlan {
                    level: at,
                    ..host_plan(2)
                },
                KvQuant::Off,
                None,
                false,
                false,
            )
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&twin);
    assert_eq!(found.as_deref(), Some(path.as_str()), "{tag}: resolves");
    checked.unwrap_or_else(|e| panic!("{tag}: {e}"));
    let logits: Vec<Vec<f32>> = built
        .into_iter()
        .map(|b| {
            let mut model = b.unwrap_or_else(|e| panic!("{tag}: load failed: {e}"));
            assert_runs(tag, &mut model, VOCAB)
        })
        .collect();
    let scale = logits[1].iter().map(|v| v.abs()).fold(0f32, f32::max);
    let worst = logits[0]
        .iter()
        .zip(&logits[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let tolerance = if narrowed {
        BNB_NARROWED_LOGIT_TOLERANCE
    } else {
        BNB_LOGIT_TOLERANCE
    };
    assert!(
        worst <= tolerance * scale,
        "{tag}: logits differ by {worst} of {scale}"
    );
}

macro_rules! bnb_loads {
    ($($test:ident: $case:expr, $level:expr;)*) => {
        $(
            #[test]
            fn $test() {
                bnb_matches_its_twin(stringify!($test), $case, $level);
            }
        )*
    };
}

bnb_loads! {
    bnb_nf4_bf16_loads_as_its_reference: BnbCase::FourBit { nf4: true, dtype: GgmlDType::BF16, nested: false }, Fidelity::Reference;
    bnb_nf4_double_quantised_loads_as_its_reference: BnbCase::FourBit { nf4: true, dtype: GgmlDType::F16, nested: true }, Fidelity::Reference;
    bnb_fp4_f16_loads_as_its_reference: BnbCase::FourBit { nf4: false, dtype: GgmlDType::F16, nested: false }, Fidelity::Reference;
    bnb_int8_loads_as_its_reference: BnbCase::EightBit, Fidelity::Reference;
    bnb_nf4_bf16_balanced_loads_in_4_bits: BnbCase::FourBit { nf4: true, dtype: GgmlDType::BF16, nested: false }, Fidelity::Balanced;
    bnb_nf4_double_quantised_fast_loads_in_4_bits: BnbCase::FourBit { nf4: true, dtype: GgmlDType::F16, nested: true }, Fidelity::Fast;
    bnb_fp4_f16_balanced_loads_in_4_bits: BnbCase::FourBit { nf4: false, dtype: GgmlDType::F16, nested: false }, Fidelity::Balanced;
    bnb_fp4_f16_fast_loads_in_4_bits: BnbCase::FourBit { nf4: false, dtype: GgmlDType::F16, nested: false }, Fidelity::Fast;
    bnb_int8_balanced_loads_as_its_reference: BnbCase::EightBit, Fidelity::Balanced;
}

/// 2 loads of one checkpoint at 2 levels in one process each give the logits the same load gives
/// alone, whether they load at once or one after the other: a load reads the weights at its own
/// level.
#[test]
fn two_loads_at_two_levels_each_keep_their_own() {
    use crate::inference::load::awq_loader as awql;
    use crate::inference::place::layer_executor::HeteroPlan;
    let case = BnbCase::FourBit {
        nf4: true,
        dtype: GgmlDType::BF16,
        nested: false,
    };
    let (dir, twin) = (scratch("two_levels"), scratch("two_levels_twin"));
    write_bnb(&dir, &twin, case);
    let path = dir.to_string_lossy().to_string();
    let (_, shards) = awql::checkpoint_shards(&dir).unwrap();
    let load = |level: Fidelity| {
        GenericWeights::Awq {
            dir: path.as_str(),
            shards: &shards,
        }
        .build(
            &HashMap::new(),
            &HeteroPlan {
                level,
                ..host_plan(2)
            },
            KvQuant::Off,
            None,
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("a load at {level:?}: {e}"))
    };
    let levels = [Fidelity::Balanced, Fidelity::Reference];
    let alone: Vec<Vec<f32>> = levels
        .iter()
        .map(|&level| assert_runs("alone", &mut load(level), VOCAB))
        .collect();
    assert_ne!(
        alone[0], alone[1],
        "the 2 levels hold the 4-bit projections in 2 formats"
    );
    // Both loads start together on threads of their own, and run once both are loaded.
    let barrier = std::sync::Barrier::new(levels.len());
    let at_once: Vec<Vec<f32>> = std::thread::scope(|s| {
        let (load, barrier) = (&load, &barrier);
        let runs: Vec<_> = levels
            .iter()
            .map(|&level| {
                s.spawn(move || {
                    barrier.wait();
                    let mut model = load(level);
                    barrier.wait();
                    assert_runs("at once", &mut model, VOCAB)
                })
            })
            .collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    assert_eq!(at_once, alone, "loads made at once");
    // One load after the other, the first run after the second load.
    let mut first = load(levels[0]);
    let mut second = load(levels[1]);
    assert_eq!(assert_runs("second", &mut second, VOCAB), alone[1]);
    assert_eq!(assert_runs("first", &mut first, VOCAB), alone[0]);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&twin);
}
