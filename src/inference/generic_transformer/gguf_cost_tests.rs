//! What a GGUF checkpoint would take from a card when the generic transformer loads it and
//! runs one forward on a device that counts the bytes.

/// The blob an ollama tag names, or `None` when the manifest is there and the weights
/// are not - a manifest without its layer is an empty measurement, never a small one.
fn ollama_blob(tag: &str) -> Option<std::path::PathBuf> {
    let dir = loken_base::stores::test_config_stores().0.swap_remove(0);
    let (name, ver) = tag.split_once(':').unwrap_or((tag, "latest"));
    let text = std::fs::read_to_string(
        dir.join("manifests/registry.ollama.ai/library")
            .join(name)
            .join(ver),
    )
    .ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let digest = v["layers"]
        .as_array()?
        .iter()
        .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")?["digest"]
        .as_str()?
        .replace(':', "-");
    let blob = dir.join("blobs").join(digest);
    blob.exists().then_some(blob)
}

/// What a GGUF checkpoint would take from a card, run rather than estimated.
///
/// The load and the forward are the real ones - the same constructor the server calls,
/// the same plan shape, the same tensors in the same order - on a device that hands out
/// nothing and keeps a running total. What comes back is two numbers per model: what is
/// still held once the load is done, and what one forward adds on top of that.
///
/// Ignored by default because it needs the checkpoints on disk. Run it with
/// `cargo test --lib --release costs_a_card -- --ignored --nocapture`.
#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "a measurement: prints what a load and a forward cost"
)]
fn what_a_gguf_load_and_one_forward_would_cost_a_card() {
    if !crate::cpu::hardware_has_avx2() {
        return;
    }
    use crate::inference::engine::llm_engine::KvQuant;
    use crate::inference::generic_transformer::GenericHeteroTransformer;
    use crate::inference::place::layer_executor::HeteroPlan;
    use crate::tensor::{Device, Tensor};
    use std::collections::HashMap;

    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    for tag in [
        "qwen3:1.7b",
        "granite3-moe:1b",
        "olmoe:latest",
        "llama3.2:1b",
    ] {
        let Some(path) = ollama_blob(tag) else {
            eprintln!("{tag:<18} no weights on disk - skipped");
            continue;
        };
        for tokens in [1usize, 512] {
            let file = std::fs::File::open(&path).unwrap();
            let file_size = file.metadata().unwrap().len();
            let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
            let content = crate::tensor::quantized::gguf_file::Content::read_mapped(
                &mut std::io::Cursor::new(&mmap[..]),
                mmap.clone(),
            )
            .unwrap();
            let num_layers = content
                .metadata
                .iter()
                .find(|(k, _)| *k == "block_count" || k.ends_with(".block_count"))
                .and_then(|(_, v)| v.to_u32().ok())
                .unwrap() as usize;

            let dry = Device::dry();
            let led = dry.dry_ledger().unwrap().clone();
            let mut devices: HashMap<usize, Device> = HashMap::new();
            devices.insert(0, dry.clone());
            // One card with room for anything. The question here is what the model
            // holds, not whether it fits - a budget that forced a split would measure a
            // different arrangement from the one the numbers are compared against.
            let plan = HeteroPlan::calculate_with_kv(
                num_layers,
                file_size,
                &[(0usize, 1u64 << 40)],
                &[],
                1.0,
                0,
            );
            let mut model = match GenericHeteroTransformer::from_gguf_with_kv_quant(
                content,
                &mmap[..],
                &devices,
                &plan,
                KvQuant::Off,
                Some(4096),
            ) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("{tag:<18} load refused: {e}");
                    break;
                }
            };
            let weights = led.live_bytes();
            // The load's staging is behind us; what follows is one forward against a
            // card that already holds the weights.
            let resident = led.open_window();
            let ids: Vec<u32> = vec![0; tokens];
            let x = Tensor::from_vec(ids, (1usize, tokens), &Device::Cpu).unwrap();
            match model.forward(&x, 0) {
                Ok(out) => {
                    let peak = led.peak_bytes();
                    drop(out);
                    eprintln!(
                        "{tag:<18} tokens {tokens:<4} file {:>9.1} counted {:>9.1} \
                         forward {:>9.1} MiB  allocations {} blind {}",
                        mib(file_size),
                        mib(weights),
                        mib(peak - resident),
                        led.allocations(),
                        led.read_absent_data(),
                    );
                }
                Err(e) => {
                    eprintln!(
                        "{tag:<18} tokens {tokens:<4} file {:>9.1} counted {:>9.1} MiB  \
                         forward refused: {e}",
                        mib(file_size),
                        mib(weights),
                    );
                }
            }
        }
    }
}
