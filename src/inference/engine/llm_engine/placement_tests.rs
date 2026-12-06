//! The placement preview reports the placement the load builds: the same layers on the same
//! devices, and the same window.

use super::{InferenceConfig, LlmEngine};
use crate::inference::place::preview::{DevicePreview, PlacementPreview};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The tiny checkpoint the tests place.
const CHECKPOINT: &str = "tests/vectors/hf/llama";

/// A scratch directory holding the tiny checkpoint as the hub snapshot of a repository, with a
/// word-level vocabulary of its size.
pub(crate) struct TinyModel {
    /// The directory to remove.
    pub(crate) root: std::path::PathBuf,
    /// The repository's name, as a hub directory under `root` resolves it.
    pub(crate) repo: String,
    /// The snapshot directory, which names the checkpoint by its path.
    pub(crate) snapshot: std::path::PathBuf,
}

impl Drop for TinyModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// The tiny checkpoint copied for the test `tag`.
pub(crate) fn tiny_model(tag: &str) -> TinyModel {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CHECKPOINT);
    let root = crate::test_dir(&format!(
        "loken-placement-{tag}-{}",
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let repo = format!("test/placement-{tag}");
    let snapshot = root
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join("main");
    std::fs::create_dir_all(&snapshot).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), snapshot.join(f)).unwrap();
    }
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let vocab_size = config["vocab_size"].as_u64().unwrap() as u32;
    let vocab: ahash::AHashMap<String, u32> =
        (0..vocab_size).map(|i| (format!("t{i}"), i)).collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".into())
        .build()
        .unwrap();
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer
        .save(snapshot.join("tokenizer.json"), false)
        .unwrap();
    TinyModel {
        root,
        repo,
        snapshot,
    }
}

/// Runs of layers on one device: `(device, ordinal, first, last)`.
pub(super) type Runs = Vec<(String, usize, u32, u32)>;

/// The preview of the engine of `config`, then the placement its load builds: the runs of
/// layers on each device, and the window.
pub(super) async fn previewed_and_loaded(config: InferenceConfig) -> (Runs, usize, Runs, usize) {
    previewed_and_placed(config, |state| state.model.device_layer_distribution()).await
}

/// The preview of the engine of `config`, and the engine once it has loaded the model.
///
/// The preview and the load each read the cards less the demands on the ledger.
/// The tests that declare a demand there wait until the load has placed the model.
async fn preview_then_load(config: InferenceConfig) -> (PlacementPreview, LlmEngine) {
    tokio::task::block_in_place(|| {
        let _turn = crate::inference::place::vram_manager::ledger_turn();
        tokio::runtime::Handle::current().block_on(async {
            let engine = LlmEngine::with_config(config);
            let preview = engine
                .placement_preview()
                .await
                .expect("the model has a plan");
            engine.load_model().await.expect("the model loads");
            (preview, engine)
        })
    })
}

/// The runs of layers of `preview`, as a load reports them, in the order of the layers.
fn preview_runs(preview: &PlacementPreview) -> Runs {
    let mut runs: Runs = preview
        .devices
        .iter()
        .flat_map(|d| {
            d.layers
                .iter()
                .map(|[a, b]| (d.device.clone(), d.index, *a as u32, *b as u32 - 1))
        })
        .collect();
    runs.sort_by_key(|r| r.2);
    runs
}

/// [`previewed_and_loaded`] with the runs of the loaded model read by `placed`.
pub(super) async fn previewed_and_placed(
    config: InferenceConfig,
    placed: impl FnOnce(&mut super::load::LoadedModelState) -> Runs,
) -> (Runs, usize, Runs, usize) {
    let (preview, engine) = preview_then_load(config).await;
    let mut guard = engine.model_state.lock().await;
    let state = guard.as_mut().expect("a loaded model");
    let mut loaded = placed(state);
    loaded.sort_by_key(|r| r.2);
    (
        preview_runs(&preview),
        preview.context_length,
        loaded,
        state.context_length,
    )
}

/// What a preview and a load both say of a placement.
#[derive(Debug, PartialEq)]
struct Placed {
    /// The runs of layers on each device.
    runs: Runs,
    /// Layers the host runs.
    host_layers: usize,
    /// Repeating blocks the plan divides.
    layers: usize,
    /// Bytes of weights the devices and the host place together.
    weight_bytes: u64,
    /// The window a request may open.
    context_length: usize,
    /// The format of the cache.
    kv_quant: super::KvQuant,
}

impl Placed {
    /// What `preview` says.
    fn previewed(preview: &PlacementPreview) -> Self {
        Self {
            runs: preview_runs(preview),
            host_layers: preview.host.layers,
            layers: preview.layers,
            weight_bytes: preview.weight_bytes,
            context_length: preview.context_length,
            kv_quant: match preview.kv_format.as_str() {
                "q8_0" => super::KvQuant::Q8,
                "q4_0" => super::KvQuant::Q4,
                _ => super::KvQuant::Off,
            },
        }
    }

    /// What the load of `state` built.
    fn loaded(state: &mut super::load::LoadedModelState) -> Self {
        let mut runs = state.model.device_layer_distribution();
        runs.sort_by_key(|r| r.2);
        let host_layers = runs
            .iter()
            .filter(|r| r.0 == "CPU")
            .map(|r| (r.3 - r.2 + 1) as usize)
            .sum();
        Self {
            runs,
            host_layers,
            layers: state.num_layers,
            weight_bytes: state.file_size,
            context_length: state.context_length,
            kv_quant: state
                .model
                .generic_mut()
                .expect("the generic route built the model")
                .kv_quant(),
        }
    }
}

/// The preview of the engine of `config`, then what its load built, field by field.
async fn previewed_and_built(config: InferenceConfig) -> (Placed, Placed) {
    let (preview, engine) = preview_then_load(config).await;
    let mut guard = engine.model_state.lock().await;
    let state = guard.as_mut().expect("a loaded model");
    (Placed::previewed(&preview), Placed::loaded(state))
}

/// No card is offered to the engines, whatever cards the machine has.
#[tokio::test(flavor = "multi_thread")]
async fn the_preview_reports_the_layers_and_the_window_the_load_builds() {
    let tiny = tiny_model("agree");
    for context_length in [0, 64] {
        let (previewed, previewed_window, loaded, loaded_window) =
            previewed_and_loaded(InferenceConfig {
                model_id: tiny.snapshot.to_string_lossy().to_string(),
                context_length,
                disable_cuda: true,
                ..InferenceConfig::default()
            })
            .await;
        assert!(!loaded.is_empty(), "the load reports its layers");
        assert_eq!(previewed, loaded, "layers at window {context_length}");
        assert_eq!(
            previewed_window, loaded_window,
            "window at configured {context_length}"
        );
    }
}

/// Writes a word-level tokenizer of `tokens` tokens at `path`.
fn save_tokenizer(path: &std::path::Path, tokens: usize) {
    use tokenizers::models::wordlevel::WordLevel;
    let vocab: ahash::AHashMap<String, u32> =
        (0..tokens as u32).map(|i| (format!("t{i}"), i)).collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".into())
        .build()
        .unwrap();
    tokenizers::Tokenizer::new(model).save(path, false).unwrap();
}

/// A model stored in one of the forms the loader reads.
struct Stored {
    /// The form, for the messages.
    form: &'static str,
    /// The name the configuration asks for.
    model_id: String,
    /// The models directory the configuration names.
    models_dir: std::path::PathBuf,
    /// The directory to remove.
    root: std::path::PathBuf,
    /// The hub checkpoint, removed when dropped.
    _held: Option<TinyModel>,
}

/// The tiny models of the test `tag` in every form the loader reads: a GGUF file, a mixture, a
/// split set, a safetensors checkpoint directory, an Ollama package, a GGUF and a checkpoint
/// in the hub cache.
fn stored_models(tag: &str) -> Vec<Stored> {
    use crate::inference::generic_transformer::tiny_model;
    let file = |form: &'static str, path: std::path::PathBuf| {
        save_tokenizer(
            &path.with_file_name("tokenizer.json"),
            tiny_model::QUANT_VOCAB,
        );
        Stored {
            form,
            model_id: form.to_string(),
            models_dir: path.clone(),
            root: path.parent().unwrap().to_path_buf(),
            _held: None,
        }
    };
    let dense = tiny_model::write(&format!("{tag}-gguf"), 2);
    let checkpoint = tiny_model::write_quant_checkpoint(&format!("{tag}-checkpoint"), 2, 2);
    save_tokenizer(&checkpoint.join("tokenizer.json"), tiny_model::QUANT_VOCAB);
    // An Ollama store holds the dense file as a blob its manifest names.
    // The tokenizer sits beside the blob, where the load looks for it.
    let store = scratch(&format!("{tag}-ollama"));
    let manifest = store.join("manifests/registry.ollama.ai/library/tiny");
    std::fs::create_dir_all(&manifest).unwrap();
    std::fs::create_dir_all(store.join("blobs")).unwrap();
    std::fs::copy(&dense, store.join("blobs/sha256-0123")).unwrap();
    save_tokenizer(&store.join("blobs/tokenizer.json"), tiny_model::QUANT_VOCAB);
    let layers = serde_json::json!({"schemaVersion": 2, "layers": [{
        "mediaType": "application/vnd.ollama.image.model", "digest": "sha256:0123", "size": 1
    }]});
    std::fs::write(manifest.join("latest"), layers.to_string()).unwrap();
    // The hub cache holds the dense file as the snapshot of a repository.
    let hub = scratch(&format!("{tag}-hub"));
    let snapshot = hub.join("models--test--tiny-gguf/snapshots/main");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::copy(&dense, snapshot.join("m.gguf")).unwrap();
    save_tokenizer(&snapshot.join("tokenizer.json"), tiny_model::QUANT_VOCAB);
    let tiny = tiny_model(&format!("{tag}-checkpoint"));
    let checkpoint_hub = Stored {
        form: "hub checkpoint",
        model_id: tiny.repo.clone(),
        models_dir: tiny.root.clone(),
        root: tiny.root.clone(),
        _held: Some(tiny),
    };
    vec![
        file("gguf", dense),
        file(
            "mixture",
            tiny_model::write_moe(&format!("{tag}-mixture"), 2),
        ),
        file(
            "split",
            tiny_model::write_quant_split(&format!("{tag}-split"), 2, 3),
        ),
        Stored {
            form: "checkpoint",
            model_id: "checkpoint".to_string(),
            models_dir: checkpoint.clone(),
            root: checkpoint,
            _held: None,
        },
        Stored {
            form: "ollama",
            model_id: "tiny:latest".to_string(),
            models_dir: store.clone(),
            root: store,
            _held: None,
        },
        Stored {
            form: "hub gguf",
            model_id: "test/tiny-gguf".to_string(),
            models_dir: hub.clone(),
            root: hub,
            _held: None,
        },
        checkpoint_hub,
    ]
}

/// Every form the loader reads is previewed with what its load builds, field by field: the
/// layers on each device, the host's layers, the weights, the window and the cache format.
/// It holds with no card offered, and with the cards the machine has.
#[tokio::test(flavor = "multi_thread")]
async fn every_stored_form_is_previewed_as_its_load_builds_it() {
    let mut differ = Vec::new();
    for stored in stored_models("forms") {
        for disable_cuda in [true, false] {
            let (previewed, loaded) = previewed_and_built(InferenceConfig {
                model_id: stored.model_id.clone(),
                models_dir: Some(stored.models_dir.clone()),
                disable_cuda,
                ..InferenceConfig::default()
            })
            .await;
            assert!(
                !loaded.runs.is_empty(),
                "{}: the load reports its layers",
                stored.form
            );
            if previewed != loaded {
                differ.push(format!(
                    "{} with the cards {}:\n  previewed {previewed:?}\n  loaded {loaded:?}",
                    stored.form,
                    if disable_cuda { "off" } else { "on" }
                ));
            }
        }
        let _ = std::fs::remove_dir_all(&stored.root);
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// A layer accelerator whose stack does not run the tiny model is refused from the header
/// alone: OpenCL for the 8 columns of its matrices, Vulkan for its heads of 4 lanes.
/// A card and the host are refused nothing.
#[test]
fn a_layer_accelerator_is_refused_from_the_header() {
    use crate::inference::generic_transformer::{accelerator_refusal, tiny_model};
    use crate::inference::place::layer_executor::DeviceKind;
    let path = tiny_model::write("header-refusal", 2);
    let len = std::fs::metadata(&path).unwrap().len();
    let opened = super::placement::open(&path, len, Default::default()).unwrap();
    let refused = |kind| accelerator_refusal(kind, &opened.content, "llama");
    assert_eq!(refused(DeviceKind::Cuda(0)), None);
    assert_eq!(refused(DeviceKind::Cpu), None);
    // A build with the backend names what its stack does not run.
    // A build without it names the missing backend.
    let opencl = refused(DeviceKind::OpenCL(0)).expect("an OpenCL device is refused");
    assert_eq!(
        opencl.contains("a f32 matrix of 8 columns"),
        cfg!(feature = "opencl"),
        "{opencl}"
    );
    let vulkan = refused(DeviceKind::Vulkan(0)).expect("a Vulkan device is refused");
    assert_eq!(
        vulkan.contains("heads of 4 lanes"),
        cfg!(feature = "vulkan"),
        "{vulkan}"
    );
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// An encoder-decoder is previewed with the plan its load builds its layers on, the context its
/// decoder's cache holds and the bytes it asks of the devices.
#[tokio::test(flavor = "multi_thread")]
async fn an_encoder_decoder_is_previewed_as_its_load_builds_it() {
    let root = scratch("encoder-decoder");
    let snapshot = root.join("models--test--t5/snapshots/main");
    crate::inference::model::encoder_decoder::tests::write_tiny_checkpoint(&snapshot);
    let config = InferenceConfig {
        model_id: "test/t5".to_string(),
        models_dir: Some(root.clone()),
        ..InferenceConfig::default()
    };
    let narrows = config.fidelity.narrows();
    let (preview, engine) = preview_then_load(config).await;
    let served = engine.text_to_text().expect("the load serves it");
    let (demand, context) =
        crate::inference::model::encoder_decoder::placement_demand(&snapshot, narrows).unwrap();
    assert_eq!(preview.refused, None);
    assert_eq!(preview.architecture, "t5");
    assert_eq!(runs(&preview), plan_runs(served.model.placed()));
    assert_eq!(preview.layers, demand.layers);
    assert_eq!(preview.weight_bytes, served.model.bytes());
    assert_eq!(preview.context_length, context);
    assert_eq!(preview.kv_format, "f32");
    let _ = std::fs::remove_dir_all(&root);
}

/// A scratch directory for the test `tag`.
fn scratch(tag: &str) -> std::path::PathBuf {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let dir = crate::test_dir(&format!(
        "loken-placement-{tag}-{}",
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The runs of layers of a preview, `(device, ordinal, first, end)`.
fn runs(preview: &PlacementPreview) -> Vec<(String, usize, usize, usize)> {
    preview
        .devices
        .iter()
        .flat_map(|d| {
            d.layers
                .iter()
                .map(|[a, b]| (d.device.clone(), d.index, *a, *b))
        })
        .collect()
}

/// The runs of layers of a plan, as a preview names them.
fn plan_runs(
    plan: &crate::inference::place::layer_executor::HeteroPlan,
) -> Vec<(String, usize, usize, usize)> {
    plan.segments
        .iter()
        .map(|s| {
            let (device, index) = crate::inference::place::preview::device_label(s.kind);
            (device.to_string(), index, s.layer_start, s.layer_end)
        })
        .collect()
}

/// A file its own loader places whole is previewed as the block its load places through the
/// ladder: the file's bytes on the device the load builds on.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_placed_whole_is_previewed_on_the_device_its_load_builds_on() {
    use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
    use crate::tensor::quantized::GgmlDType;
    let dir = scratch("whole");
    let model = dir.join("model.gguf");
    let entry = GgufEntry {
        name: "text_model.transformer.embd.wte.weight".to_string(),
        dims: vec![4, 4],
        dtype: GgmlDType::F32,
        data: vec![0u8; 64],
    };
    write_gguf_with_metadata(&model, &[], &[entry]).unwrap();
    let engine = LlmEngine::with_config(InferenceConfig {
        model_id: "whole".to_string(),
        models_dir: Some(model.clone()),
        ..InferenceConfig::default()
    });
    let preview = engine
        .placement_preview()
        .await
        .expect("a file placed whole has a preview");
    let file_len = std::fs::metadata(&model).unwrap().len();
    let built =
        crate::inference::place::ladder::load_whole("whole", preview.weight_bytes, 0, |on| {
            Ok::<_, String>(on.location())
        })
        .unwrap();
    assert_eq!(preview.refused, None);
    assert_eq!(preview.layers, 1);
    assert_eq!(preview.weight_bytes, file_len);
    assert_eq!(preview.kv_format, "f32");
    assert!(preview.context_length > 0);
    let on = &preview.devices[0];
    assert_eq!(on.layers, vec![[0, 1]]);
    assert_eq!(on.weight_bytes, file_len);
    let device = match on.device.as_str() {
        "CPU" => crate::tensor::Device::Cpu.location(),
        _ => crate::inference::place::ladder::device_of(
            crate::inference::place::layer_executor::DeviceKind::Cuda(on.index),
        )
        .location(),
    };
    assert_eq!(device, built);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A text-image pair is previewed from the placement its load runs: one block of its weights,
/// on the plan the ladder builds it on.
#[tokio::test(flavor = "multi_thread")]
async fn a_text_image_pair_is_previewed_from_the_placement_its_load_runs() {
    let dir = scratch("pair");
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type": "clip", "text_config": {}, "vision_config": {}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
    std::fs::write(dir.join("preprocessor_config.json"), "{}").unwrap();
    let bytes = vec![0u8; 16];
    let views: Vec<(String, safetensors::tensor::TensorView)> = [
        "text_model.embeddings.token_embedding.weight",
        "vision_model.embeddings.patch_embedding.weight",
        "text_projection.weight",
        "visual_projection.weight",
    ]
    .iter()
    .map(|name| {
        (
            name.to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &bytes)
                .unwrap(),
        )
    })
    .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    assert!(crate::inference::model::clip::pair::claims_checkpoint_dir(
        &dir
    ));
    let engine = LlmEngine::with_config(InferenceConfig {
        model_id: "pair".to_string(),
        ..InferenceConfig::default()
    });
    let preview = super::placement::preview_file(&dir, &engine.placement_ask()).unwrap();
    let placement = crate::inference::model::clip::pair::placement(&dir);
    let built = placement
        .load(
            "text-image pair",
            || false,
            |plan| Ok::<_, String>(plan.clone()),
        )
        .unwrap();
    let weights = crate::inference::model::clip::pair::weight_bytes(&dir);
    assert_eq!(preview.architecture, "clip");
    assert_eq!(preview.weight_bytes, weights);
    assert_eq!(runs(&preview), plan_runs(&built));
    assert_eq!(runs(&preview), vec![("CPU".to_string(), 0, 0, 1)]);
    assert_eq!(preview.host.weight_bytes, weights);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The routed experts of a wide residual fill the room each card keeps, as the load sizes it:
/// the offer less the weights, the cache and a request's work, plus the cache room the working
/// window leaves, then a card outside the plan.
#[test]
fn the_routed_experts_fill_the_room_the_cards_keep() {
    use super::placement::{card_experts, WideSizing};
    const GB: u64 = 1 << 30;
    let devices = vec![
        DevicePreview {
            device: "CUDA".to_string(),
            index: 0,
            layers: vec![[0, 2]],
            weight_bytes: 4 * GB,
            kv_bytes: GB,
            offered_bytes: Some(10 * GB),
            expert_bytes: 0,
        },
        DevicePreview {
            device: "CPU".to_string(),
            index: 0,
            ..DevicePreview::default()
        },
    ];
    let sizing = WideSizing {
        runtime_reserve: GB,
        working: None,
        experts: 4,
        expert_bytes: vec![GB, GB],
    };
    let outside = [(0, 10 * GB), (1, 3 * GB)];
    assert_eq!(
        card_experts(&devices, &outside, &sizing),
        vec![(0, 10 * GB, 4 * GB), (1, 3 * GB, 2 * GB)]
    );
    // A model that holds its whole stack lends the cache room the working window leaves.
    let lending = WideSizing {
        working: Some(0),
        ..sizing.clone()
    };
    let experts = card_experts(&devices, &outside, &lending);
    assert_eq!(experts, vec![(0, 10 * GB, 5 * GB), (1, 3 * GB, 2 * GB)]);
    // The cards then hold the experts the host would have kept.
    let mut preview = PlacementPreview {
        weight_bytes: 20 * GB,
        devices,
        ..PlacementPreview::default()
    };
    preview.add_card_experts(&experts);
    assert_eq!(preview.devices[0].weight_bytes, 9 * GB);
    assert_eq!(preview.devices[0].expert_bytes, 5 * GB);
    assert_eq!(preview.devices[2].index, 1);
    assert!(preview.devices[2].layers.is_empty());
    assert_eq!(preview.host.weight_bytes, 20 * GB - 11 * GB);
}

/// A model whose blocks run host mixers is placed on the host alone, and the plan's cache
/// there holds what its mixers hold beyond the file: their F32 copies, their states, and each
/// attention's cache at its window.
#[test]
fn a_plan_of_host_mixers_holds_their_states_and_windows_on_the_host() {
    use crate::inference::generic_transformer::olala_model_tests::{
        narrow_mixer_vectors, write_as,
    };
    use crate::tensor::quantized::gguf_file;
    let path = write_as("placement", narrow_mixer_vectors);
    let engine = LlmEngine::with_config(InferenceConfig {
        model_id: "olala".to_string(),
        ..InferenceConfig::default()
    });
    let preview = super::placement::preview_file(&path, &engine.placement_ask()).unwrap();
    let gguf_file::MappedGguf { content, .. } = gguf_file::open_mapped(&path).unwrap();
    let meta = |key: &str| content.metadata[&format!("olala.{key}")].to_u32().unwrap() as usize;
    let layers = meta("block_count");
    let window = meta("attention.sliding_window");
    let counted =
        crate::inference::generic_transformer::HostMixerBytes::read(&content, 0..layers).unwrap();
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    assert_eq!(runs(&preview), vec![("CPU".to_string(), 0, 0, layers)]);
    let host = &preview.devices[0];
    assert!(
        preview.context_length > window + 1,
        "the context passes the window"
    );
    let held = counted.at(preview.context_length);
    assert_eq!(
        held,
        counted.at(window + 1),
        "each attention's cache stops at its window"
    );
    assert!(
        held > counted.at(window),
        "the row read through a step is counted"
    );
    assert_eq!(host.kv_bytes, held.div_ceil(layers as u64) * layers as u64);
}
